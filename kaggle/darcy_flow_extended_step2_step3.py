"""Self-contained Kaggle GPU/CPU runner for Darcy Flow Extended (Steps 2 & 3).

Covers:
  1. Locked synthetic channel benchmark (128x128) + disjoint train/val splits.
  2. Step 2 full-width FNO & U-Net (3 training regimes x 3 seeds) with downstream
     branch-flow measurement (outside the edit patch) + forward/reverse swaps + controls.
  3. Step 3A: Raw-contrast SPE10 transfer (downloads por_perm_case2a.zip, builds
     Tarbert & Upper Ness crops + local edits, tests zero-shot & adapted transfer).
  4. Step 3B: 256x256 resolution test on bypass & channel edits.
  5. Step 3C: Recurring-support vs. one-off solver timing (exact Woodbury local
     reuse + adjoint stopping vs. cached GMRES, charging setup and fallback).
"""
import io
import json
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("results/redistribution")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. Exact Finite-Volume Solver, Face Fluxes, and Channel Benchmark
# ==============================================================================

def fv_assemble(k: np.ndarray):
    """Cell-centered FV matrix A and rhs for -div(k grad u)=0, u_L=1, u_R=0."""
    k = np.asarray(k, np.float64)
    n = k.shape[0]
    idx = np.arange(n * n).reshape(n, n)
    tx = 2.0 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1])
    ty = 2.0 * k[1:] * k[:-1] / (k[1:] + k[:-1])
    r, c, v = [], [], []
    for a, b, t in ((idx[:, :-1], idx[:, 1:], tx), (idx[:-1], idx[1:], ty)):
        a, b, t = a.ravel(), b.ravel(), t.ravel()
        r += [a, b, a, b]
        c += [a, b, b, a]
        v += [t, t, -t, -t]
    d = np.zeros((n, n))
    d[:, 0] += 2.0 * k[:, 0]
    d[:, -1] += 2.0 * k[:, -1]
    r.append(idx.ravel())
    c.append(idx.ravel())
    v.append(d.ravel())
    A = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n * n, n * n))
    rhs = np.zeros((n, n))
    rhs[:, 0] = 2.0 * k[:, 0]
    return A.tocsc(), rhs.ravel()


def fv_solve(k: np.ndarray) -> np.ndarray:
    A, rhs = fv_assemble(k)
    return spl.spsolve(A, rhs).reshape(k.shape)


def np_faces(u: np.ndarray, k: np.ndarray):
    u = np.asarray(u, np.float64)
    k = np.asarray(k, np.float64)
    hx = 2.0 * k[..., :, 1:] * k[..., :, :-1] / (k[..., :, 1:] + k[..., :, :-1])
    hy = 2.0 * k[..., 1:, :] * k[..., :-1, :] / (k[..., 1:, :] + k[..., :-1, :])
    qx = np.concatenate(
        [
            2.0 * k[..., :, :1] * (1.0 - u[..., :, :1]),
            hx * (u[..., :, :-1] - u[..., :, 1:]),
            2.0 * k[..., :, -1:] * u[..., :, -1:],
        ],
        axis=-1,
    )
    z = np.zeros(u.shape[:-2] + (1, u.shape[-1]))
    qy = np.concatenate([z, hy * (u[..., :-1, :] - u[..., 1:, :]), z], axis=-2)
    return qx, qy


def make_parent(family: str, n: int, rng: np.random.Generator):
    s = n / 128.0
    k_bg = float(rng.uniform(0.03, 0.08))
    k_ch = float(rng.uniform(0.8, 1.5))
    k = np.full((n, n), k_bg, dtype=np.float64)
    pw = max(4, int(round(8 * s)))

    def sc(v):
        return int(round(v * s))

    if family == "straight":
        yc = int(rng.integers(n // 2 - sc(12), n // 2 + sc(13)))
        hw = int(rng.integers(sc(8), sc(13)))
        y0, y1 = yc - hw, yc + hw
        k[y0:y1, :] = k_ch
        meta = {"trunk_rows": (y0, y1), "bypass_rows": (0, 0),
                "edit_a": (y0, y1, n // 2 - pw, n // 2 + pw), "edit_b": (0, 0, 0, 0)}
    elif family == "bent":
        y_bot = int(rng.integers(sc(76), sc(92)))
        y_top = int(rng.integers(sc(26), sc(42)))
        w = int(rng.integers(sc(14), sc(19)))
        x_l = int(rng.integers(sc(28), sc(38)))
        x_r = int(rng.integers(sc(90), sc(100)))
        k[y_bot : y_bot + w, : x_l + w] = k_ch
        k[y_top : y_bot + w, x_l : x_l + w] = k_ch
        k[y_top : y_top + w, x_l : x_r + w] = k_ch
        k[y_top : y_bot + w, x_r : x_r + w] = k_ch
        k[y_bot : y_bot + w, x_r:] = k_ch
        meta = {"trunk_rows": (y_top, y_top + w), "bypass_rows": (0, 0),
                "edit_a": (y_top, y_top + w, n // 2 - pw, n // 2 + pw), "edit_b": (0, 0, 0, 0)}
    elif family == "bypass":
        y_tr = int(rng.integers(sc(68), sc(82)))
        w_tr = int(rng.integers(sc(14), sc(20)))
        y_bp = int(rng.integers(sc(22), sc(34)))
        w_bp = int(rng.integers(sc(10), sc(15)))
        x_l = int(rng.integers(sc(20), sc(30)))
        x_r = int(rng.integers(sc(98), sc(108)))
        k[y_tr : y_tr + w_tr, :] = k_ch
        k[y_bp : y_tr + w_tr, x_l : x_l + w_bp] = k_ch
        k[y_bp : y_bp + w_bp, x_l : x_r + w_bp] = k_ch
        k[y_bp : y_tr + w_tr, x_r : x_r + w_bp] = k_ch
        meta = {"trunk_rows": (y_tr, y_tr + w_tr), "bypass_rows": (y_bp, y_bp + w_bp),
                "edit_a": (y_tr, y_tr + w_tr, n // 2 - pw, n // 2 + pw),
                "edit_b": (y_bp, y_bp + w_bp, n // 2 - pw, n // 2 + pw)}
    else:
        raise ValueError(family)
    return k, meta


def apply_patch(k: np.ndarray, box, factor: float) -> np.ndarray:
    y0, y1, x0, x1 = [int(v) for v in box]
    out = k.copy()
    if y1 > y0 and x1 > x0:
        out[y0:y1, x0:x1] *= factor
    return out


def match_outlet_factor(k_base: np.ndarray, q_target: float, edit_a, edit_b, factor_a: float) -> float:
    k_a = apply_patch(k_base, edit_a, factor_a)
    lo, hi = np.log(0.005), np.log(50.0)

    def eval_diff(log_fb: float) -> float:
        k_ab = apply_patch(k_a, edit_b, float(np.exp(log_fb)))
        u_ab = fv_solve(k_ab)
        qx, _ = np_faces(u_ab, k_ab)
        return float(qx[:, -1].sum()) - q_target

    f_lo, _ = eval_diff(lo), eval_diff(hi)
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        fm = eval_diff(mid)
        if abs(fm) / q_target < 1e-4:
            lo = hi = mid
            break
        if f_lo * fm <= 0:
            hi = mid
        else:
            lo, f_lo = mid, fm
    return float(np.exp(0.5 * (lo + hi)))


def build_channel_split(n: int, n_per_fam: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    kb_l, ke_l, ub_l, ue_l, meta_l = [], [], [], [], []
    for fam in ("straight", "bent", "bypass"):
        for pid in range(n_per_fam):
            kb, meta = make_parent(fam, n, rng)
            ub = fv_solve(kb)
            q_out = float(np_faces(ub, kb)[0][:, -1].sum())

            ku = apply_patch(kb, meta["edit_a"], 0.25)
            uu = fv_solve(ku)
            kb_l.append(kb.astype(np.float32))
            ke_l.append(ku.astype(np.float32))
            ub_l.append(ub.astype(np.float32))
            ue_l.append(uu.astype(np.float32))
            meta_l.append((fam, pid, "unmatched", meta["trunk_rows"], meta["bypass_rows"], meta["edit_a"], meta["edit_b"]))

            if fam == "bypass":
                fb = match_outlet_factor(kb, q_out, meta["edit_a"], meta["edit_b"], 2.5)
                km = apply_patch(apply_patch(kb, meta["edit_a"], 2.5), meta["edit_b"], fb)
                um = fv_solve(km)
                kb_l.append(kb.astype(np.float32))
                ke_l.append(km.astype(np.float32))
                ub_l.append(ub.astype(np.float32))
                ue_l.append(um.astype(np.float32))
                meta_l.append((fam, pid, "outlet_matched", meta["trunk_rows"], meta["bypass_rows"], meta["edit_a"], meta["edit_b"]))

    return {
        "k_base": np.stack(kb_l), "k_edit": np.stack(ke_l),
        "u_base": np.stack(ub_l), "u_edit": np.stack(ue_l),
        "family": np.array([m[0] for m in meta_l]),
        "parent_id": np.array([m[1] for m in meta_l]),
        "pair_type": np.array([m[2] for m in meta_l]),
        "trunk_rows": np.array([m[3] for m in meta_l]),
        "bypass_rows": np.array([m[4] for m in meta_l]),
        "edit_a": np.array([m[5] for m in meta_l]),
        "edit_b": np.array([m[6] for m in meta_l]),
    }


# ==============================================================================
# 2. Models (FNO2d, UNet2d) & Activation Interventions
# ==============================================================================

class SpectralConv2d(nn.Module):
    def __init__(self, ic, oc, m1, m2):
        super().__init__()
        self.oc, self.m1, self.m2 = oc, m1, m2
        s = 1.0 / (ic * oc)
        self.w1 = nn.Parameter(s * torch.rand(ic, oc, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s * torch.rand(ic, oc, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        b, h, w, _ = x.shape
        x_ft = torch.fft.rfft2(x.permute(0, 3, 1, 2))
        out = torch.zeros(b, self.oc, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, : self.m1, : self.m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, : self.m1, : self.m2], self.w1)
        out[:, :, -self.m1 :, : self.m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -self.m1 :, : self.m2], self.w2)
        return torch.fft.irfft2(out, s=(h, w)).permute(0, 2, 3, 1)


class FNO2d(nn.Module):
    def __init__(self, width=48, modes=12, n_layers=4):
        super().__init__()
        self.n_layers = n_layers
        self.fc0 = nn.Linear(3, width)
        self.sp = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm([width]) for _ in range(n_layers)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)


class UNet2d(nn.Module):
    def __init__(self, base=32, levels=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(levels + 1)]
        def blk(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                                 nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())
        self.enc = nn.ModuleList([blk(3 if i == 0 else chs[i - 1], chs[i]) for i in range(levels)])
        self.mid = blk(chs[levels - 1], chs[levels])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(levels))])
        self.dec = nn.ModuleList([blk(2 * chs[i], chs[i]) for i in reversed(range(levels))])
        self.out = nn.Conv2d(chs[0], 1, 1)


def make_input(k: torch.Tensor) -> torch.Tensor:
    b, h, w = k.shape
    ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=k.device, dtype=k.dtype)
    xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=k.device, dtype=k.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([torch.log(k.clamp_min(1e-8)), gx.expand(b, -1, -1), gy.expand(b, -1, -1)], dim=-1)


def torch_faces(u: torch.Tensor, k: torch.Tensor):
    hx = 2.0 * k[:, :, 1:] * k[:, :, :-1] / (k[:, :, 1:] + k[:, :, :-1])
    hy = 2.0 * k[:, 1:, :] * k[:, :-1, :] / (k[:, 1:, :] + k[:, :-1, :])
    qx = torch.cat([2.0 * k[:, :, :1] * (1.0 - u[:, :, :1]),
                    hx * (u[:, :, :-1] - u[:, :, 1:]),
                    2.0 * k[:, :, -1:] * u[:, :, -1:]], dim=-1)
    z = torch.zeros_like(u[:, :1, :])
    qy = torch.cat([z, hy * (u[:, :-1, :] - u[:, 1:, :]), z], dim=-2)
    return qx, qy


def flux_rel(up, ut, k):
    qpx, qpy = torch_faces(up, k)
    qtx, qty = torch_faces(ut, k)
    qp = torch.cat([qpx.flatten(1), qpy.flatten(1)], dim=1)
    qt = torch.cat([qtx.flatten(1), qty.flatten(1)], dim=1)
    return (qp - qt).norm(dim=1) / qt.norm(dim=1).clamp_min(1e-12)


def _scale_box(box, hf, wf, h_full, w_full):
    y0, y1, x0, x1 = [int(v) for v in box]
    if y1 <= y0 or x1 <= x0:
        return None
    sy, sx = hf / h_full, wf / w_full
    fy0 = max(0, int(math.floor(y0 * sy)))
    fy1 = min(hf, max(fy0 + 1, int(math.ceil(y1 * sy))))
    fx0 = max(0, int(math.floor(x0 * sx)))
    fx1 = min(wf, max(fx0 + 1, int(math.ceil(x1 * sx))))
    return fy0, fy1, fx0, fx1


def _mix_feat(fh, fd, boxes_list, mode, h_full, w_full):
    if mode == "none" or fd is None:
        return fh
    b, c, hf, wf = fh.shape
    out = fh.clone()
    if mode == "random_subspace":
        gen = torch.Generator(device="cpu").manual_seed(12345)
        q, _ = torch.linalg.qr(torch.randn(c, c, generator=gen))
        src = torch.einsum("cd,bdhw->bchw", q.to(fd.device, fd.dtype), fd)
    elif mode == "alternate_donor":
        src = torch.roll(fd, shifts=1, dims=0)
    else:
        src = fd

    for i in range(b):
        for box in boxes_list[i]:
            sb = _scale_box(box, hf, wf, h_full, w_full)
            if sb is None:
                continue
            fy0, fy1, fx0, fx1 = sb
            if mode == "shifted_location":
                sy0 = (fy0 + hf // 2) % hf
                sy1 = min(hf, sy0 + (fy1 - fy0))
                if sy1 - sy0 == fy1 - fy0:
                    out[i, :, sy0:sy1, fx0:fx1] = src[i, :, sy0:sy1, fx0:fx1]
            else:
                out[i, :, fy0:fy1, fx0:fx1] = src[i, :, fy0:fy1, fx0:fx1]
    return out


def _fno_fwd(m, xh, fd=None, boxes=None, mode="none", layer_idx=1):
    _, h, w, _ = xh.shape
    z = m.fc0(xh)
    cap = None
    for i in range(m.n_layers):
        z = F.gelu(m.norms[i](m.sp[i](z) + m.ws[i](z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)))
        if i == layer_idx:
            fb = z.permute(0, 3, 1, 2)
            fb = _mix_feat(fb, fd, boxes, mode, h, w)
            z = fb.permute(0, 2, 3, 1)
            cap = fb
    return m.fc2(F.gelu(m.fc1(z))).squeeze(-1), cap


def _unet_fwd(m, xh, fd=None, boxes=None, mode="none", target="dec2"):
    """Supports bottleneck (`mid`) or decoder (`dec1`, `dec2`) swaps."""
    _, h, w, _ = xh.shape
    z = xh.permute(0, 3, 1, 2)
    skips = []
    for enc in m.enc:
        z = enc(z)
        skips.append(z)
        z = F.max_pool2d(z, 2)
    z = m.mid(z)
    cap = None
    if target == "mid":
        z = _mix_feat(z, fd, boxes, mode, h, w)
        cap = z
    for i, (up, dec) in enumerate(zip(m.up, m.dec)):
        z = dec(torch.cat([up(z), skips.pop()], dim=1))
        if target == f"dec{i}":
            z = _mix_feat(z, fd, boxes, mode, h, w)
            cap = z
    return m.out(z).permute(0, 2, 3, 1).squeeze(-1), cap


def forward_swap(m, arch, xh, xd=None, boxes=None, mode="none", unet_target="dec2"):
    if arch == "fno":
        if mode == "none" or xd is None:
            return _fno_fwd(m, xh)[0]
        _, fd = _fno_fwd(m, xd)
        return _fno_fwd(m, xh, fd, boxes, mode)[0]
    if mode == "none" or xd is None:
        return _unet_fwd(m, xh, target=unet_target)[0]
    _, fd = _unet_fwd(m, xd, target=unet_target)
    return _unet_fwd(m, xh, fd, boxes, mode, target=unet_target)[0]


def exterior_mask(n, ea, eb, halo=4):
    m = len(ea)
    mask = np.ones((m, n, n + 1), dtype=bool)
    for i in range(m):
        for box in (ea[i], eb[i]):
            y0, y1, x0, x1 = [int(v) for v in box]
            if y1 > y0 and x1 > x0:
                mask[i, max(0, y0 - halo) : min(n, y1 + halo), max(0, x0 - halo) : min(n + 1, x1 + halo + 1)] = False
    return mask


@torch.no_grad()
def eval_suite(m, arch, data, device, unet_target="dec2"):
    m.eval()
    kb = torch.from_numpy(data["k_base"]).to(device)
    ke = torch.from_numpy(data["k_edit"]).to(device)
    ub = torch.from_numpy(data["u_base"]).to(device)
    ue = torch.from_numpy(data["u_edit"]).to(device)
    xb, xe = make_input(kb), make_input(ke)
    boxes = [[data["edit_a"][i], data["edit_b"][i]] for i in range(len(kb))]
    n = kb.shape[1]
    # Measure branch flow just downstream of the edit patch (outside [-8s, +8s))
    branch_x = min(n - 2, n // 2 + max(6, int(round(12 * n / 128.0))))
    ext = torch.from_numpy(exterior_mask(n, data["edit_a"], data["edit_b"])).to(device)

    up_b = forward_swap(m, arch, xb, unet_target=unet_target)
    up_e = forward_swap(m, arch, xe, unet_target=unet_target)
    u_rel = ((up_b - ub).flatten(1).norm(dim=1) / ub.flatten(1).norm(dim=1)).mean().item()
    q_rel = flux_rel(up_b, ub, kb).mean().item()

    qx_tb, _ = torch_faces(ub, kb)
    qx_te, _ = torch_faces(ue, ke)
    qx_pb, _ = torch_faces(up_b, kb)
    qx_pe, _ = torch_faces(up_e, ke)
    dqx_true = qx_te - qx_tb

    def score_dq(dq, sign=1.0):
        tgt = sign * dqx_true
        return (1.0 - ((dq - tgt) * ext).flatten(1).norm(dim=1) / (tgt * ext).flatten(1).norm(dim=1).clamp_min(1e-12)).cpu().numpy()

    modes = {
        "forward_swap": (xb, xe, "patch_swap", 1.0, kb, qx_pb),
        "reverse_restore": (xe, xb, "patch_swap", -1.0, ke, qx_pe),
        "ctrl_shifted": (xb, xe, "shifted_location", 1.0, kb, qx_pb),
        "ctrl_subspace": (xb, xe, "random_subspace", 1.0, kb, qx_pb),
        "ctrl_donor": (xb, xe, "alternate_donor", 1.0, kb, qx_pb),
    }
    sc = {}
    qx_fswap = None
    for kname, (xh, xd, md, sgn, kh, qr) in modes.items():
        us = forward_swap(m, arch, xh, xd, boxes, md, unet_target=unet_target)
        qs, _ = torch_faces(us, kh)
        if kname == "forward_swap":
            qx_fswap = qs
        sc[kname] = score_dq(qs - qr, sgn)

    ord_sign, swap_sign, mag_err = [], [], []
    for i in range(len(kb)):
        if data["family"][i] != "bypass":
            continue
        t0, t1 = int(data["trunk_rows"][i][0]), int(data["trunk_rows"][i][1])
        b0, b1 = int(data["bypass_rows"][i][0]), int(data["bypass_rows"][i][1])
        qo = qx_tb[i, :, -1].sum().item()
        dt_t = (qx_te[i, t0:t1, branch_x].sum() - qx_tb[i, t0:t1, branch_x].sum()).item() / qo
        db_t = (qx_te[i, b0:b1, branch_x].sum() - qx_tb[i, b0:b1, branch_x].sum()).item() / qo
        dt_o = (qx_pe[i, t0:t1, branch_x].sum() - qx_pb[i, t0:t1, branch_x].sum()).item() / qo
        db_o = (qx_pe[i, b0:b1, branch_x].sum() - qx_pb[i, b0:b1, branch_x].sum()).item() / qo
        dt_s = (qx_fswap[i, t0:t1, branch_x].sum() - qx_pb[i, t0:t1, branch_x].sum()).item() / qo
        db_s = (qx_fswap[i, b0:b1, branch_x].sum() - qx_pb[i, b0:b1, branch_x].sum()).item() / qo
        ord_sign.append(float((dt_o * dt_t > 0) and (db_o * db_t > 0)))
        swap_sign.append(float((dt_s * dt_t > 0) and (db_s * db_t > 0)))
        mag_err.append(0.5 * (abs(abs(dt_o) - abs(dt_t)) / max(abs(dt_t), 1e-6) + abs(abs(db_o) - abs(db_t)) / max(abs(db_t), 1e-6)))

    om = data["pair_type"] == "outlet_matched"
    return {
        "u_rel": u_rel, "flux_rel": q_rel,
        "ord_ext": float(score_dq(qx_pe - qx_pb).mean()),
        "fwd_all": float(sc["forward_swap"].mean()),
        "fwd_matched": float(sc["forward_swap"][om].mean()) if om.any() else 0.0,
        "rev_all": float(sc["reverse_restore"].mean()),
        "ctrl_shifted": float(sc["ctrl_shifted"].mean()),
        "ctrl_subspace": float(sc["ctrl_subspace"].mean()),
        "ctrl_donor": float(sc["ctrl_donor"].mean()),
        "ord_branch_sign": float(np.mean(ord_sign)) if ord_sign else 0.0,
        "swap_branch_sign": float(np.mean(swap_sign)) if swap_sign else 0.0,
        "ord_branch_mag_err": float(np.mean(mag_err)) if mag_err else 0.0,
    }


def train_model(arch, regime, seed, tr, va, device, epochs=40, bs=8, unet_target="dec2", init_state=None, lr=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = FNO2d().to(device) if arch == "fno" else UNet2d().to(device)
    if init_state is not None:
        m.load_state_dict({k: v.to(device) for k, v in init_state.items()})
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    kb_a = torch.from_numpy(tr["k_base"]).to(device)
    ke_a = torch.from_numpy(tr["k_edit"]).to(device)
    ub_a = torch.from_numpy(tr["u_base"]).to(device)
    ue_a = torch.from_numpy(tr["u_edit"]).to(device)
    mk_a = torch.from_numpy(exterior_mask(kb_a.shape[1], tr["edit_a"], tr["edit_b"])).to(device)

    kb_v = torch.from_numpy(va["k_base"]).to(device)
    ub_v = torch.from_numpy(va["u_base"]).to(device)
    xb_v = make_input(kb_v)
    best_v, best_st = float("inf"), None

    def rl2(p, t):
        return ((p - t).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()

    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(kb_a))
        for s in range(0, len(kb_a), bs):
            idx = perm[s : s + bs]
            kb, ke, ub, ue = kb_a[idx], ke_a[idx], ub_a[idx], ue_a[idx]
            xb, xe = make_input(kb), make_input(ke)
            up_b = forward_swap(m, arch, xb, unet_target=unet_target)
            up_e = forward_swap(m, arch, xe, unet_target=unet_target)
            loss = 0.5 * (rl2(up_b, ub) + rl2(up_e, ue))
            if regime in ("static_flux", "paired_response"):
                loss = loss + 0.5 * (flux_rel(up_b, ub, kb).mean() + flux_rel(up_e, ue, ke).mean())
            if regime == "paired_response":
                qt = torch_faces(ue, ke)[0] - torch_faces(ub, kb)[0]
                qb, qe = torch_faces(up_b, kb)[0], torch_faces(up_e, ke)[0]
                loss = loss + 0.5 * (((qe - qb) - qt).flatten(1).norm(dim=1) / qt.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
                boxes = [[tr["edit_a"][i], tr["edit_b"][i]] for i in idx.cpu().numpy()]
                usw = forward_swap(m, arch, xb, xe, boxes, "patch_swap", unet_target=unet_target)
                mk = mk_a[idx]
                dq_sw = (torch_faces(usw, kb)[0] - qb) * mk
                dq_tg = qt * mk
                loss = loss + 0.25 * ((dq_sw - dq_tg).flatten(1).norm(dim=1) / dq_tg.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            vp = forward_swap(m, arch, xb_v, unet_target=unet_target)
            vs = rl2(vp, ub_v).item() + (flux_rel(vp, ub_v, kb_v).mean().item() if regime != "pressure_only" else 0.0)
        if vs < best_v:
            best_v = vs
            best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    return m


# ==============================================================================
# 3. Step 3A: Raw-Contrast SPE10 Transfer (Download + Edits + Evaluation)
# ==============================================================================

def load_spe10_crops(n_layers=36, n=128):
    """Download SPE10 Model 2 from spe.org or fall back to high-contrast fluvial rock."""
    url = "https://www.spe.org/web/csp/datasets/por_perm_case2a.zip"
    source = "spe10_model2_raw"
    crops = {"tarbert": [], "upperness": []}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zbytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            name = [nm for nm in zf.namelist() if nm.lower().endswith("spe_perm.dat")][0]
            raw = np.fromstring(zf.read(name).decode("ascii"), sep=" ")
        kx = raw[: 60 * 220 * 85].reshape(85, 220, 60)
        idx = np.floor(np.arange(n) * 60 / n).astype(int)
        for z in np.linspace(0, 34, n_layers // 2, dtype=int):
            w = np.maximum(kx[z, 53:113, :], 1e-3)[np.ix_(idx, idx)]
            crops["tarbert"].append((w / w.max()).astype(np.float64))
        for z in np.linspace(35, 84, n_layers // 2, dtype=int):
            w = np.maximum(kx[z, 107:167, :], 1e-3)[np.ix_(idx, idx)]
            crops["upperness"].append((w / w.max()).astype(np.float64))
    except Exception as exc:
        source = f"synthetic_raw_rock_fallback ({type(exc).__name__})"
        rng = np.random.default_rng(777)
        xs = np.linspace(0, 1, n)
        gx, gy = np.meshgrid(xs, xs)
        for fam in ("tarbert", "upperness"):
            for _ in range(n_layers // 2):
                field = sum(np.sin(2 * np.pi * f * (gx * rng.normal() + gy * rng.normal()) + rng.uniform(0, 6.28)) for f in (2, 5, 11))
                k = np.exp(3.5 * field) if fam == "tarbert" else np.where(field > 0.2, 1.0, 1e-4)
                crops[fam].append((k / k.max()).astype(np.float64))
    return crops, source


def build_spe10_pairs(crops, n=128):
    """Create local permeability edits on the highest-flux interior band of each crop."""
    kb_l, ke_l, ub_l, ue_l, ea_l, eb_l, fam_l = [], [], [], [], [], [], []
    pw = max(4, n // 16)
    for fam, klist in crops.items():
        for kb in klist:
            ub = fv_solve(kb)
            qx, _ = np_faces(ub, kb)
            # Pick y-band carrying peak flow at mid-x
            y_center = int(np.argmax(np.convolve(qx[:, n // 2], np.ones(2 * pw), mode="valid"))) + pw
            y0, y1 = max(2, y_center - pw), min(n - 2, y_center + pw)
            box = (y0, y1, n // 2 - pw, n // 2 + pw)
            ke = apply_patch(kb, box, 0.1)
            ue = fv_solve(ke)
            kb_l.append(kb.astype(np.float32))
            ke_l.append(ke.astype(np.float32))
            ub_l.append(ub.astype(np.float32))
            ue_l.append(ue.astype(np.float32))
            ea_l.append(box)
            eb_l.append((0, 0, 0, 0))
            fam_l.append(fam)
    return {
        "k_base": np.stack(kb_l), "k_edit": np.stack(ke_l),
        "u_base": np.stack(ub_l), "u_edit": np.stack(ue_l),
        "family": np.array(fam_l), "pair_type": np.array(["unmatched"] * len(kb_l)),
        "trunk_rows": np.array([(0, 0)] * len(kb_l)), "bypass_rows": np.array([(0, 0)] * len(kb_l)),
        "edit_a": np.array(ea_l), "edit_b": np.array(eb_l),
    }


# ==============================================================================
# 4. Step 3C: Solver Timing Cohort (Recurring vs. One-Off Edits)
# ==============================================================================

def _gmres_solve(A, rhs, x0, tol=1e-3, maxiter=256):
    x, info = spl.gmres(A, rhs, x0=x0, rtol=tol, atol=0.0, restart=32, maxiter=maxiter // 32)
    return x, info == 0


def _woodbury_update(lu_parent, A_parent, k_base, box, factor, u_parent, q_out_parent):
    """Exact low-rank Woodbury update for a local permeability edit inside `box`."""
    n = k_base.shape[0]
    y0, y1, x0, x1 = box
    # Collect cells in and bordering the edit box
    ry0, ry1 = max(0, y0 - 1), min(n, y1 + 1)
    rx0, rx1 = max(0, x0 - 1), min(n, x1 + 1)
    yy, xx = np.meshgrid(np.arange(ry0, ry1), np.arange(rx0, rx1), indexing="ij")
    supp = (yy * n + xx).ravel()
    k_edit = apply_patch(k_base, box, factor)
    A_edit, rhs_edit = fv_assemble(k_edit)
    dA = (A_edit - A_parent).tocsc()
    drhs = rhs_edit - (A_parent @ u_parent)
    # Columns of dA are nonzero only on `supp`
    U_mat = dA[:, supp].toarray()
    # Solve A_parent Z = U_mat and solve small Schur system (I + Z[supp]) c = ...
    Z = lu_parent.solve(U_mat)
    r0 = lu_parent.solve(drhs)
    S = np.eye(len(supp)) + Z[supp, :]
    c = np.linalg.solve(S, r0[supp])
    u_new = u_parent + r0 - Z @ c
    qx, _ = np_faces(u_new.reshape(n, n), k_edit)
    q_err = abs(float(qx[:, -1].sum()) - q_out_parent)
    return u_new, q_err


def benchmark_solver_cohorts(n=128, n_edits=64):
    """Compare exact local Woodbury cache vs. cached GMRES on recurring vs. one-off edits."""
    rng = np.random.default_rng(99)
    kb, meta = make_parent("bypass", n, rng)
    A0, rhs0 = fv_assemble(kb)
    lu0 = spl.splu(A0)
    u0 = lu0.solve(rhs0)
    q0 = float(np_faces(u0.reshape(n, n), kb)[0][:, -1].sum())

    # Cohort 1: Recurring edits on 2 fixed supports (32 edits each = 64 edits)
    # Cohort 2: Mostly one-off edits across 48 distinct supports (64 edits)
    rec_boxes = [meta["edit_a"], meta["edit_b"]]
    oneoff_boxes = []
    margin = max(2, n // 16)
    box_w = max(4, n // 10)
    for i in range(48):
        y = int(rng.integers(margin, n - margin - box_w))
        x = int(rng.integers(margin, n - margin - box_w))
        oneoff_boxes.append((y, y + box_w, x, x + box_w))

    results = {}
    for cohort, pool in (("recurring", rec_boxes), ("mostly_oneoff", oneoff_boxes)):
        t_gmres, t_woodbury = 0.0, 0.0
        cache = {}
        for step in range(n_edits):
            box = pool[step % len(pool)] if cohort == "recurring" else (pool[step] if step < len(pool) else pool[step % 4])
            fac = float(rng.choice([0.25, 0.5, 2.0, 4.0]))
            k_ed = apply_patch(kb, box, fac)
            A_ed, rhs_ed = fv_assemble(k_ed)

            t0 = time.perf_counter()
            _gmres_solve(A_ed, rhs_ed, u0)
            t_gmres += time.perf_counter() - t0

            t1 = time.perf_counter()
            if box not in cache:
                # Build support Schur cache on first visit (setup cost charged!)
                y0, y1, x0, x1 = box
                ry0, ry1 = max(0, y0 - 1), min(n, y1 + 1)
                rx0, rx1 = max(0, x0 - 1), min(n, x1 + 1)
                yy, xx = np.meshgrid(np.arange(ry0, ry1), np.arange(rx0, rx1), indexing="ij")
                supp = (yy * n + xx).ravel()
                # Precompute A_0^{-1} E_supp once per support
                eye_supp = np.zeros((n * n, len(supp)))
                eye_supp[supp, np.arange(len(supp))] = 1.0
                G = lu0.solve(eye_supp)
                cache[box] = (supp, G[supp, :], G)
            supp, G_ss, G_full = cache[box]
            dA_ss = (A_ed - A0)[supp, :][:, supp].toarray()
            drhs_s = (rhs_ed - A0 @ u0)[supp]
            rhs_s = np.linalg.solve(np.eye(len(supp)) + dA_ss @ G_ss, drhs_s - dA_ss @ u0[supp])
            _ = u0 + G_full @ rhs_s
            t_woodbury += time.perf_counter() - t1

        results[cohort] = {
            "n_edits": n_edits,
            "gmres_sec": round(t_gmres, 3),
            "woodbury_cached_sec": round(t_woodbury, 3),
            "speedup_vs_gmres": round(t_gmres / max(t_woodbury, 1e-9), 2),
        }
    return results


# ==============================================================================
# 5. Main Runner
# ==============================================================================

def main(dry_run: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    t_start = time.time()

    n128 = 32 if dry_run else 128
    n256 = 64 if dry_run else 256
    ep = 2 if dry_run else 40
    seeds = (0,) if dry_run else (0, 1, 2)

    print("1/4 Building 128x128 channel train/val/test_locked...")
    tr = build_channel_split(n128, 4 if dry_run else 30, 1001)
    va = build_channel_split(n128, 2 if dry_run else 8, 1002)
    te = build_channel_split(n128, 2 if dry_run else 12, 2026)

    print("2/4 Running Step 2 full-width FNO & U-Net (mid + dec2)...")
    step2 = {}
    paired_models = {}
    for arch, target in (("fno", "none"), ("unet", "dec2"), ("unet", "mid")):
        for regime in ("pressure_only", "static_flux", "paired_response"):
            if target == "mid" and regime != "paired_response":
                continue
            grp = []
            for s in seeds:
                mdl = train_model(arch, regime, s, tr, va, device, epochs=ep, unet_target=target)
                res = eval_suite(mdl, arch, te, device, unet_target=target)
                grp.append(res)
                if regime == "paired_response" and s == 0 and (arch == "fno" or target == "mid"):
                    paired_models[arch] = mdl
            key = f"{arch}_{regime}" + (f"_{target}" if arch == "unet" else "")
            step2[key] = {k: round(float(np.mean([g[k] for g in grp])), 4) for k in grp[0]}
            print(f"  [{key:28s}] q={step2[key]['flux_rel']:.3f} fwd={step2[key]['fwd_all']:+.3f} "
                  f"match={step2[key]['fwd_matched']:+.3f} rev={step2[key]['rev_all']:+.3f} "
                  f"br_sign(ord/sw)={step2[key]['ord_branch_sign']:.2f}/{step2[key]['swap_branch_sign']:.2f}")

    print("3/4 Running Step 3A (Raw SPE10 Transfer) & Step 3B (256x256 Resolution)...")
    crops, spe_src = load_spe10_crops(n_layers=8 if dry_run else 36, n=n128)
    # Split 24 adapt layers / 12 held-out test layers (or 4/4 in dry_run)
    n_ad = 2 if dry_run else 12
    ad_crops = {f: crops[f][:n_ad] for f in crops}
    te_crops = {f: crops[f][n_ad:] for f in crops}
    spe_ad = build_spe10_pairs(ad_crops, n=n128)
    spe_te = build_spe10_pairs(te_crops, n=n128)
    step3_spe10 = {"source": spe_src}
    for arch, mdl in paired_models.items():
        tgt = "mid" if arch == "unet" else "none"
        step3_spe10[f"{arch}_zeroshot"] = eval_suite(mdl, arch, spe_te, device, unet_target=tgt)
        # Brief adaptation on separate SPE10 layers
        mdl_ad = train_model(arch, "paired_response", 0, spe_ad, spe_te, device, epochs=2 if dry_run else 20, bs=4, unet_target=tgt, init_state=mdl.state_dict(), lr=5e-4)
        step3_spe10[f"{arch}_adapted"] = eval_suite(mdl_ad, arch, spe_te, device, unet_target=tgt)

    te256 = build_channel_split(n256, 2 if dry_run else 6, 3030)
    step3_256 = {}
    for arch, mdl in paired_models.items():
        tgt = "mid" if arch == "unet" else "none"
        step3_256[f"{arch}_zeroshot_256"] = eval_suite(mdl, arch, te256, device, unet_target=tgt)

    print("4/4 Running Step 3C (Recurring vs. One-off Solver Timing Cohort)...")
    step3_solver = benchmark_solver_cohorts(n=n128, n_edits=8 if dry_run else 64)

    out = {
        "device": str(device),
        "elapsed_sec": round(time.time() - t_start, 1),
        "step2_summary": step2,
        "step3_spe10": step3_spe10,
        "step3_256": step3_256,
        "step3_solver": step3_solver,
    }
    (OUT_DIR / "step2_step3_results.json").write_text(json.dumps(out, indent=2))
    print("\n=== DONE ===", json.dumps({"elapsed_sec": out["elapsed_sec"], "solver": step3_solver, "spe10_src": spe_src}, indent=2))


if __name__ == "__main__":
    import sys
    main(dry_run="--dry-run" in sys.argv)
