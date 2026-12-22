"""Does the choice of output variable decide whether a neural operator gets Darcy fluxes right?

Same FNO, data, split, seeds and epochs; only the predicted quantity changes.
  pressure : predict u on cells, flux = two-point k grad u (the usual surrogate), trained with pressure + flux loss.
  stream   : predict phi = psi / Q on nodes (psi = stream function, 0 on the bottom wall, Q on the top wall) and log Q.
             Face fluxes are differences of psi: no multiplication by k, and discretely divergence-free by construction.
Loss ablations (--arms): pressure_w5 (flux term weighted 5 instead of 0.5), pressure_fluxonly (no pressure term), stream_noflux (no flux term).
Targets are same-grid finite-volume solutions, whose face fluxes are exactly conservative.
  python -m src.redistribution.dual --data spe10|bypass --out DIR [--epochs 100 --seeds 0 1 2 --smoke]"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import drop
from . import core


def psi_from_qx(qx):
    z = np.zeros(qx.shape[:-2] + (1, qx.shape[-1]))
    return np.concatenate([z, np.cumsum(qx, -2)], -2)


def curl(psi):
    return psi[..., 1:, :] - psi[..., :-1, :], -(psi[..., :, 1:] - psi[..., :, :-1])


def maps(data, smoke):
    n = 128
    if data == "spe10":
        kx = core.load_spe10_kx()
        L = {"train": [*range(0, 24), *range(35, 66)], "val": [*range(24, 28), *range(66, 72)], "test": [*range(28, 35), *range(72, 85)]}
        if SPLIT:
            L = {k: [(z + 29 * SPLIT) % 85 for z in v] for k, v in L.items()}
        if smoke:
            L = {k: v[:2] for k, v in L.items()}
        idx = np.floor(np.arange(n) * 60 / n).astype(int)
        out = {}
        for s, zs in L.items():
            ks = []
            for z in zs:
                for y0 in (10, 80, 150):
                    w = np.maximum(kx[z, y0:y0 + 60, :], 1e-3)[np.ix_(idx, idx)]
                    ks.append((w / w.max()) ** ALPHA)   # ALPHA < 1 compresses the contrast
            d = core.build_spe10_pairs({"spe10": ks}, n)
            out[s] = np.concatenate([d["k_base"], d["k_edit"]]).astype(np.float64)
        return out
    if data == "egg":   # second reservoir model: Egg windows split by realisation (44 / 8 / 12)
        k = np.load(Path(__file__).resolve().parents[2] / "data/egg/egg_crops.npz")["k"].astype(np.float64)
        parts = {"train": k[:44], "val": k[44:52], "test": k[52:]}
        if smoke:
            parts = {s: v[:2] for s, v in parts.items()}
        out = {}
        for s, ks in parts.items():
            d = core.build_spe10_pairs({"egg": [np.maximum(w / w.max(), 1e-3) ** ALPHA for w in ks]}, n)
            out[s] = np.concatenate([d["k_base"], d["k_edit"]]).astype(np.float64)
        return out
    spec = {"train": (60, 1001, ("straight", "bent")), "val": (15, 1002, ("straight", "bent")), "test": (12, 2026, ("bypass",))}
    out = {}
    for s, (m, seed, fam) in spec.items():
        d = core.build_channel_split(n, 2 if smoke else m, seed, fam)
        out[s] = np.concatenate([d["k_base"], d["k_edit"]]).astype(np.float64)
    return out


def solve_all(k):
    u = np.stack([core.fv_solve(x) for x in k])
    qx, qy = core.np_faces(u, k)
    psi = psi_from_qx(qx)
    Q = psi[:, -1, :].mean(1)
    return {"k": k, "u": u, "qx": qx, "qy": qy, "phi": psi / Q[:, None, None], "Q": Q}


class StreamFNO(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = core.FNO2d()
        self.q = nn.Sequential(nn.Linear(48, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, k):
        lk = F.pad(torch.log(k)[:, None], (1, 1, 1, 1), mode="replicate")
        lk = F.avg_pool2d(lk, 2, stride=1)[:, 0]                     # cells -> nodes, (b, n+1, n+1)
        x = core.make_input(torch.exp(lk))
        m = self.f
        z = m.fc0(x)
        for i in range(m.n_layers):
            z = F.gelu(m.norms[i](m.sp[i](z) + m.ws[i](z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)))
        g = m.fc2(F.gelu(m.fc1(z))).squeeze(-1)
        y = torch.linspace(0, 1, g.shape[1], device=g.device)[None, :, None]
        return y + 4 * y * (1 - y) * g, self.q(z.mean((1, 2))).squeeze(-1)


class StreamUNet(nn.Module):
    """U-Net on cells; output averaged to nodes, walls imposed as in StreamFNO."""
    def __init__(self):
        super().__init__()
        self.f = core.UNet2d()
        c = self.f.mid[0].out_channels
        self.q = nn.Sequential(nn.Linear(c, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, k):
        m = self.f
        z = core.make_input(k).permute(0, 3, 1, 2)
        skips = []
        for enc in m.enc:
            z = enc(z); skips.append(z); z = F.max_pool2d(z, 2)
        z = m.mid(z)
        qz = self.q(z.mean((2, 3))).squeeze(-1)
        for up, dec in zip(m.up, m.dec):
            z = dec(torch.cat([up(z), skips.pop()], dim=1))
        g = F.avg_pool2d(F.pad(m.out(z), (1, 1, 1, 1), mode="replicate"), 2, stride=1)[:, 0]
        y = torch.linspace(0, 1, g.shape[1], device=g.device)[None, :, None]
        return y + 4 * y * (1 - y) * g, qz


ARCH = "fno"
ALPHA = 1.0
SPLIT = 0   # 0 = original layer split; k > 0 shifts all layer indices cyclically by 29*k (different geology in train/val/test)


def rl2(p, t):
    return ((p - t).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1).clamp_min(1e-30)).mean()


def qrel(px, py, tx, ty):
    p = torch.cat([px.flatten(1), py.flatten(1)], 1); t = torch.cat([tx.flatten(1), ty.flatten(1)], 1)
    return (p - t).norm(dim=1) / t.norm(dim=1).clamp_min(1e-30)


LOSS = {"pressure": (1.0, 0.5), "pressure_w5": (1.0, 5.0), "pressure_fluxonly": (0.0, 1.0), "stream": (1.0, 0.5), "stream_noflux": (1.0, 0.0)}


def train(arm, seed, tr, va, dev, epochs):
    kind, (wf, wq) = arm.split("_")[0], LOSS[arm]
    torch.manual_seed(seed); np.random.seed(seed)
    m = ({"fno": core.FNO2d, "unet": core.UNet2d}[ARCH]() if kind == "pressure" else {"fno": StreamFNO, "unet": StreamUNet}[ARCH]()).to(dev)
    T = lambda d, key: torch.from_numpy(d[key]).float().to(dev)
    k, u, phi = T(tr, "k"), T(tr, "u"), T(tr, "phi")
    lq = torch.from_numpy(np.log(tr["Q"])).float().to(dev)
    mu, sd = lq.mean(), lq.std().clamp_min(1e-6)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state = float("inf"), None
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(len(k)).split(8):
            if kind == "pressure":
                p = core.forward_swap(m, ARCH, core.make_input(k[idx]))
                loss = wf * rl2(p, u[idx]) + wq * core.flux_rel(p, u[idx], k[idx]).mean()
            else:
                p, z = m(k[idx])
                loss = wf * rl2(p, phi[idx]) + wq * qrel(*curl(p), *curl(phi[idx])).mean() + 0.1 * F.mse_loss(z, (lq[idx] - mu) / sd)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sched.step()
        m.eval()
        v = score(kind, m, va, dev, mu, sd, tracer=False)["flux_median"]
        if v < best:
            best, state = v, {a: b.detach().cpu().clone() for a, b in m.state_dict().items()}
    if state is not None:
        m.load_state_dict({a: b.to(dev) for a, b in state.items()})
    return m, mu, sd


def summarise(qx, qy, Qp, d, tracer):
    e = qrel(*(torch.from_numpy(np.ascontiguousarray(a)) for a in (qx, qy, d["qx"], d["qy"]))).numpy()
    s = d["Q"] / Qp                                                  # same prediction rescaled to the true total flow
    eo = qrel(*(torch.from_numpy(np.ascontiguousarray(a)) for a in (qx * s[:, None, None], qy * s[:, None, None], d["qx"], d["qy"]))).numpy()
    div = np.abs(np.diff(qx, axis=-1) + np.diff(qy, axis=-2)).max((1, 2)) / d["Q"]
    r = {"flux_median": float(np.median(e)), "flux_mean": float(e.mean()), "flux_p90": float(np.quantile(e, 0.9)),
         "flux_median_trueQ": float(np.median(eo)), "Q_factor_median": float(np.median(np.exp(np.abs(np.log(np.abs(Qp) / d["Q"]))))),
         "div_median": float(np.median(div))}
    if tracer:
        M = min(len(qx), 24)
        tp = drop.track(None, d["k"][:M], 400, q=(qx[:M], qy[:M])); tt = drop.track(None, d["k"][:M], 400, q=(d["qx"][:M], d["qy"][:M]))
        a = np.quantile(tp, 0.5, axis=1, method="inverted_cdf"); b = np.quantile(tt, 0.5, axis=1, method="inverted_cdf")
        ok = np.isfinite(a) & np.isfinite(b)
        r.update(lost=float(np.isinf(tp).mean()), lost_reference=float(np.isinf(tt).mean()),
                 t50_err_median=float(np.median(np.abs(a[ok] / b[ok] - 1))) if ok.any() else None, t50_maps_finite=int(ok.sum()))
    return r


@torch.no_grad()
def predict_faces(kind, m, k, dev, mu, sd):
    """Face fluxes (and the pressure, for pressure models) predicted for permeability maps k (numpy, b x n x n)."""
    kt = torch.from_numpy(k).float().to(dev)
    if kind == "pressure":
        p = core.forward_swap(m, ARCH, core.make_input(kt)).double().cpu().numpy()
        return (*core.np_faces(p, k), p)
    p, z = m(kt)
    q = np.exp((z * sd + mu).double().cpu().numpy())
    return (*curl(p.double().cpu().numpy() * q[:, None, None]), None)


@torch.no_grad()
def score(kind, m, d, dev, mu, sd, tracer=True):
    qx, qy, Q, U = [], [], [], []
    for i in range(0, len(d["k"]), 8):
        k = torch.from_numpy(d["k"][i:i + 8]).float().to(dev)
        if kind == "pressure":
            p = core.forward_swap(m, ARCH, core.make_input(k)).double().cpu().numpy()
            U.append(p); a, b = core.np_faces(p, d["k"][i:i + 8]); q = a[:, :, -1].sum(1)
        else:
            p, z = m(k)
            q = np.exp((z * sd + mu).double().cpu().numpy())
            a, b = curl(p.double().cpu().numpy() * q[:, None, None])
        qx.append(a); qy.append(b); Q.append(q)
    Qp = np.concatenate(Q); Qp = np.where(np.abs(Qp) < 1e-30, 1e-30, Qp)
    r = summarise(np.concatenate(qx), np.concatenate(qy), Qp, d, tracer)
    if kind == "pressure":                                   # error of the pressure field itself, per map
        P = np.concatenate(U); T = d["u"]
        e = np.linalg.norm((P - T).reshape(len(P), -1), axis=1) / np.linalg.norm(T.reshape(len(T), -1), axis=1)
        r.update(u_rl2_median=float(np.median(e)), u_rl2_mean=float(e.mean()))
    return r


def trivial(tr, d):
    """Baselines with no learning of the map: the mean training phi, scaled by the training geometric-mean Q or the true Q."""
    n = d["k"].shape[-1]
    out = {}
    for name, phi in (("uniform_flow", np.linspace(0, 1, n + 1)[:, None] * np.ones((1, n + 1))), ("mean_train_flow", tr["phi"].mean(0))):
        Q = np.full(len(d["k"]), np.exp(np.log(tr["Q"]).mean()))
        out[name] = summarise(*curl(phi[None] * Q[:, None, None]), Q, d, tracer=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["spe10", "bypass", "egg"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arms", nargs="+", default=["stream", "pressure"], choices=list(LOSS)); ap.add_argument("--tag", default="")
    ap.add_argument("--arch", choices=["fno", "unet"], default="fno")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--transfer_egg", action="store_true", help="also score each model on the Egg test maps")
    ap.add_argument("--alpha", type=float, default=1.0, help="SPE10 only: use (k/kmax)**alpha")
    ap.add_argument("--save_pred", type=int, default=0, help="save predicted face fluxes for the first N test maps (seed of each run)")
    a = ap.parse_args()
    ARCH = a.arch
    ALPHA = a.alpha
    SPLIT = a.split
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    D = {s: solve_all(k) for s, k in maps(a.data, a.smoke).items()}
    out = {"data": a.data, "arch": a.arch, "alpha": a.alpha, "split": a.split, "epochs": a.epochs, "n_maps": {s: len(d["k"]) for s, d in D.items()},
           "trivial": trivial(D["train"], D["test"]), "runs": {x: [] for x in a.arms}}
    if a.transfer_egg:
        D["egg"] = solve_all(maps("egg", a.smoke)["test"])
        out["trivial_egg"] = trivial(D["train"], D["egg"])
    print(json.dumps(out["trivial"], indent=1), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for sd_ in a.seeds:
        for arm in a.arms:
            kind = arm.split("_")[0]
            t1 = time.time()
            m, mu, s_ = train(arm, sd_, D["train"], D["val"], dev, a.epochs)
            r = {"seed": sd_, **score(kind, m, D["test"], dev, mu, s_), "sec": round(time.time() - t1, 1)}
            if a.transfer_egg:
                r["egg"] = score(kind, m, D["egg"], dev, mu, s_)
            if a.save_pred:
                N = a.save_pred; qx, qy, p = predict_faces(kind, m, D["test"]["k"][:N], dev, mu, s_)
                extra = {} if p is None else {"u": p}
                np.savez_compressed(Path(a.out) / f"pred_{a.data}{a.tag}_{arm}_s{sd_}.npz", k=D["test"]["k"][:N], qx=qx, qy=qy,
                                    qx_true=D["test"]["qx"][:N], qy_true=D["test"]["qy"][:N], u_true=D["test"]["u"][:N], **extra)
            out["runs"][arm].append(r); print(arm, r, flush=True)
            out["elapsed_sec"] = round(time.time() - t0, 1)
            (Path(a.out) / f"dual_{a.data}{a.tag}.json").write_text(json.dumps(out, indent=1))
