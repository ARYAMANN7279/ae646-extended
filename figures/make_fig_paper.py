"""Figures used only in the full paper (paper/):
  fig_setup.pdf        problem set-up on one SPE10 test window: log permeability, reference pressure, stream function, flux
  fig_sensitivity.pdf  flux error caused by a smooth error in the predicted field, pressure against stream function, by contrast
  fig_fields.pdf       predicted flux magnitude of the pressure and stream-function FNO on SPE10 test windows (needs pred_*.npz)
Run from the repository root:  python figures/make_fig_paper.py [PRED_DIR]
"""
import json, sys, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.redistribution import core
from src.redistribution.dual import psi_from_qx

out = root / "paper"
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})


def window(layer=28, y0=80):
    kx = core.load_spe10_kx(); n = 128; idx = np.floor(np.arange(n) * 60 / n).astype(int)
    w = np.maximum(kx[layer, y0:y0 + 60, :], 1e-3)[np.ix_(idx, idx)]
    return w / w.max()


def cell_speed(qx, qy):
    """Flux magnitude at cell centres from face fluxes (qx: n x (n+1), qy: (n+1) x n)."""
    ux = 0.5 * (qx[:, 1:] + qx[:, :-1]); uy = 0.5 * (qy[1:, :] + qy[:-1, :])
    return np.hypot(ux, uy)


def fig_setup():
    k = window(); u = core.fv_solve(k); qx, qy = core.np_faces(u, k)
    psi = psi_from_qx(qx); Q = psi[-1].mean(); s = cell_speed(qx, qy)
    fig, ax = plt.subplots(1, 4, figsize=(6.3, 1.75))
    panels = [(np.log10(k), "(a) $\\log_{10}\\kappa$", "viridis"), (u, "(b) pressure $u$", "coolwarm"),
              (psi / Q, "(c) stream function $\\psi/Q$", "Greys"), (np.log10(s / s.max() + 1e-12), "(d) $\\log_{10}|q|/|q|_{\\max}$", "magma")]
    for a, (f, t, cm) in zip(ax, panels):
        vmin = max(f.min(), -6) if "q|" in t else None
        im = a.imshow(f, origin="lower", cmap=cm, vmin=vmin, vmax=(1.0 if "stream" in t else None), extent=(0, 1, 0, 1))
        if "stream" in t:
            a.contour(np.linspace(0, 1, f.shape[1]), np.linspace(0, 1, f.shape[0]), f, levels=np.linspace(0.05, 0.95, 10), colors="k", linewidths=0.4)
        a.set_title(t, fontsize=7); a.set_xticks([]); a.set_yticks([])
        cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=5.5)
    ax[0].set_xlabel("inlet $u=1$  $\\rightarrow$  outlet $u=0$", fontsize=6)
    fig.tight_layout(pad=0.3); fig.savefig(out / "fig_setup.pdf", metadata={"Creator": None, "Producer": None}); plt.close(fig)


def fig_sensitivity():
    d = json.load(open(root / "results/redistribution/verified/sensitivity.json"))
    eps = 100 * np.array(d["eps"])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.0))
    shades = {"0.25": "0.7", "0.5": "0.45", "1.0": "0.0"}
    for al, r in d["alpha"].items():
        lab = f"{r['decades_median']:.1f} decades"
        ax[0].loglog(eps, 100 * np.array(r["pressure"]), "o-", color=shades[al], mfc="white", ms=3.5, lw=1, label=lab)
        ax[0].loglog(eps, 100 * np.array(r["stream"]), "s-", color=shades[al], ms=3.5, lw=1)
    ax[0].set_xlabel("Relative error added to the field (%)"); ax[0].set_ylabel("Resulting flux error (%)")
    ax[0].text(0.03, 0.95, "open: pressure\nfilled: stream function", transform=ax[0].transAxes, va="top", fontsize=6)
    ax[0].legend(fontsize=6, frameon=False, loc="lower right"); ax[0].set_title("(a) flux error against field error", fontsize=7)
    dec = [r["decades_median"] for r in d["alpha"].values()]
    amp_p = [r["pressure"][2] / d["eps"][2] for r in d["alpha"].values()]
    amp_s = [r["stream"][2] / d["eps"][2] for r in d["alpha"].values()]
    amp_pq = [r["pressure_trueQ"][2] / d["eps"][2] for r in d["alpha"].values()]
    ax[1].semilogy(dec, amp_p, "o-", color="k", mfc="white", ms=4, lw=1, label="pressure")
    ax[1].semilogy(dec, amp_pq, "o--", color="0.5", mfc="white", ms=3.5, lw=1, label="pressure, exact total flow")
    ax[1].semilogy(dec, amp_s, "s-", color="k", ms=4, lw=1, label="stream function")
    for x, y in zip(dec, amp_p): ax[1].annotate(f"{y:.0f}", (x, y), xytext=(4, -2), textcoords="offset points", fontsize=6)
    for x, y in zip(dec, amp_s): ax[1].annotate(f"{y:.0f}", (x, y), xytext=(4, -8), textcoords="offset points", fontsize=6)
    ax[1].set_xlabel("Median permeability range of the windows (decades)"); ax[1].set_ylabel("Flux error / field error at 1%")
    ax[1].legend(fontsize=6, frameon=False, loc="center left"); ax[1].set_title("(b) amplification factor", fontsize=7)
    fig.tight_layout(pad=0.3); [fig.savefig(d / "fig_sensitivity.pdf", metadata={"Creator": None, "Producer": None}) for d in (out, root / "major_results")]; plt.close(fig)


def fig_fields(pred_dir, maps=(7, 43)):
    P = np.load(pred_dir / "pred_spe10_pressure_s0.npz"); S = np.load(pred_dir / "pred_spe10_stream_s0.npz")
    fig, ax = plt.subplots(len(maps), 4, figsize=(6.3, 1.75 * len(maps) + 0.3), gridspec_kw={"wspace": 0.08, "hspace": 0.35})
    for row, i in enumerate(maps):
        st = cell_speed(P["qx_true"][i], P["qy_true"][i]); top = st.max()
        sp = cell_speed(P["qx"][i], P["qy"][i]); ss = cell_speed(S["qx"][i], S["qy"][i])
        ref = np.r_[P["qx_true"][i].ravel(), P["qy_true"][i].ravel()]
        err = lambda Z: 100 * np.linalg.norm(np.r_[Z["qx"][i].ravel(), Z["qy"][i].ravel()] - ref) / np.linalg.norm(ref)
        f = lambda s: np.log10(np.maximum(s / top, 1e-4))
        lk = np.log10(P["k"][i]); lk = lk - lk.max()
        cols = [(lk, "$\\log_{10}(\\kappa/\\kappa_{\\max})$", "viridis"),
                (f(st), "reference $\\log_{10}|q|$", "magma"),
                (f(sp), f"pressure output\nflux error {err(P):.0f}%", "magma"),
                (f(ss), f"stream-function output\nflux error {err(S):.0f}%", "magma")]
        for j, (a, (fld, t, cm)) in enumerate(zip(ax[row], cols)):
            im = a.imshow(fld, origin="lower", cmap=cm, vmin=(-7 if j == 0 else -4), vmax=0)
            a.set_title(t, fontsize=6.5); a.set_xticks([]); a.set_yticks([])
            if j == 0: k_im = im
        fig.colorbar(k_im, ax=ax[row][0], fraction=0.046, pad=0.02).ax.tick_params(labelsize=5.5)
        fig.colorbar(im, ax=ax[row][1:].tolist(), fraction=0.015, pad=0.01).ax.tick_params(labelsize=5.5)
    fig.savefig(out / "fig_fields.pdf", bbox_inches="tight", metadata={"Creator": None, "Producer": None}); plt.close(fig)


if __name__ == "__main__":
    fig_setup(); fig_sensitivity()
    if len(sys.argv) > 1:
        fig_fields(pathlib.Path(sys.argv[1]))
