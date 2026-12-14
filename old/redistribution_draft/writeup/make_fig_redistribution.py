"""Paired summary figure for Darcy Flow Extended:
  (a) Outlet-matched bypass example from the locked test set (k_base + exact flux shift).
  (b) Step 2 activation-swap scores (forward, outlet-matched, reverse, controls) by loss.
  (c) Step 3 transfer and recurring vs. one-off solver runtime vs. cached GMRES.

Usage:
  python writeup/make_fig_redistribution.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import drop

R = Path(__file__).resolve().parents[1]
INK, MUT, GRID = "#111111", "#555555", "#e5e5e5"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.edgecolor": MUT,
    "axes.labelcolor": INK,
    "xtick.color": MUT,
    "ytick.color": MUT,
    "axes.linewidth": 0.6,
})


def make_figure(out_prefix: str = str(R / "writeup" / "fig_redistribution")) -> None:
    locked = np.load(R / "data" / "redistribution" / "test_locked.npz")
    s2_local = json.loads((R / "results" / "redistribution" / "step2_internal_signals.json").read_text())
    kag_path = R / "results" / "redistribution" / "step2_step3_results.json"
    kag = json.loads(kag_path.read_text()) if kag_path.exists() else None

    # Pick first outlet-matched bypass pair for Panel (a)
    idx_m = int(np.where(locked["pair_type"] == "outlet_matched")[0][0])
    kb = locked["k_base"][idx_m]
    ke = locked["k_edit"][idx_m]
    ub = locked["u_base"][idx_m]
    ue = locked["u_edit"][idx_m]
    dqx = drop.faces(ue, ke)[0] - drop.faces(ub, kb)[0]

    ncols = 3 if kag is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(3.4 * ncols, 2.55), gridspec_kw={"width_ratios": [1.05, 1.25, 1.15][:ncols]})

    # (a) Exact outlet-matched flux redistribution map
    ax_a = axes[0]
    vmax = float(np.percentile(np.abs(dqx), 99))
    im = ax_a.imshow(dqx[:, :-1], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper")
    ax_a.set_xticks([]); ax_a.set_yticks([])
    cb = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=6.5)
    ax_a.set_title("(a) Outlet-matched edit: exact $\\Delta q_x$", fontsize=8, loc="left", color=INK)

    # (b) Step 2 FNO activation-swap scores by training regime
    ax_b = axes[1]
    regimes = [("fno_pressure_only", "Pressure\nonly"), ("fno_static_flux", "Static\nflux"), ("fno_paired_response", "Paired\nresponse")]
    x = np.arange(len(regimes))
    w = 0.21
    src = kag["step2_summary"] if kag else s2_local["summary"]

    def get_val(gkey, mkey):
        val = src[gkey][mkey]
        return val["mean"] if isinstance(val, dict) else val

    fwd = [get_val(k, "fwd_all" if kag else "forward_swap_all") for k, _ in regimes]
    mat = [get_val(k, "fwd_matched" if kag else "forward_swap_matched") for k, _ in regimes]
    rev = [get_val(k, "rev_all" if kag else "reverse_restore_all") for k, _ in regimes]
    ctl = [get_val(k, "ctrl_shifted") for k, _ in regimes]

    ax_b.axhline(0.0, color=MUT, lw=0.7, ls="--", zorder=1)
    ax_b.bar(x - 1.5 * w, fwd, w, label="Forward swap", color="#111111", zorder=3)
    ax_b.bar(x - 0.5 * w, mat, w, label="Outlet-matched", color="#555555", zorder=3)
    ax_b.bar(x + 0.5 * w, rev, w, label="Reverse restore", color="#999999", zorder=3)
    ax_b.bar(x + 1.5 * w, ctl, w, label="Shifted control", color="#dddddd", edgecolor="#444444", lw=0.5, zorder=3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in regimes], fontsize=7)
    ax_b.set_ylim(min(-0.08, min(fwd + mat + rev + ctl) - 0.05), 1.02)
    ax_b.set_ylabel("Exterior signed-flux score")
    ax_b.set_title("(b) FNO local activation swaps", fontsize=8, loc="left", color=INK)
    ax_b.legend(frameon=False, fontsize=6.2, loc="upper left")
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    # (c) Step 3 Solver timing cohort (if Kaggle JSON available)
    if kag is not None:
        ax_c = axes[2]
        sol = kag["step3_solver"]
        cohorts = [("recurring", "Recurring\nedits"), ("mostly_oneoff", "Mostly\none-off")]
        xc = np.arange(len(cohorts))
        rel_times = [sol[c]["woodbury_cached_sec"] / sol[c]["gmres_sec"] for c, _ in cohorts]
        ax_c.axhline(1.0, color=MUT, lw=0.8, ls="--", zorder=1)
        bars = ax_c.bar(xc, rel_times, width=0.45, color=["#222222", "#999999"], edgecolor="#111111", lw=0.6, zorder=3)
        ymax = max(rel_times) * 1.25
        for bar, val in zip(bars, rel_times):
            ax_c.text(bar.get_x() + bar.get_width() / 2, val + 0.03 * ymax, f"{val:.2f}x", ha="center", fontsize=7, color=INK)
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels([lbl for _, lbl in cohorts], fontsize=7.5)
        ax_c.set_ylabel("Wall time relative to GMRES")
        ax_c.set_ylim(0, ymax)
        ax_c.set_title("(c) Local matrix reuse vs. GMRES", fontsize=8, loc="left", color=INK)
        ax_c.spines[["top", "right"]].set_visible(False)
        ax_c.grid(axis="y", color=GRID, lw=0.5, zorder=0)

    fig.tight_layout(pad=0.5)
    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix + ".pdf")
    fig.savefig(out_prefix + ".png", dpi=220)
    print(f"Saved {out_prefix}.pdf and {out_prefix}.png")


if __name__ == "__main__":
    make_figure(*sys.argv[1:2])
