"""Main-result figure for the abstract: three horizontal panels spanning the text width."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = pathlib.Path(__file__).resolve().parent
res = here.parent / "results/redistribution/verified"
load = lambda f: json.load(open(res / f"{f}.json"))
fno, unet = load("dual_spe10"), load("dual_spe10_unet")
_rep = load("dual_spe10_egg_transfer_unet")["runs"]  # repeat U-Net trainings (U-Net training is not deterministic)
unet["runs"]["pressure"] = unet["runs"]["pressure"] + load("dual_spe10_uerr_unet")["runs"]["pressure"] + _rep["pressure"]  # 9 runs
unet["runs"]["stream"] = unet["runs"]["stream"] + _rep["stream"]  # 6 runs
sweep = {0.25: load("dual_spe10_alpha0p25"), 0.5: load("dual_spe10_alpha0p5"), 1.0: fno}
pct = lambda runs, k: [100 * r[k] for r in runs]
def fmt(m):
    return f"{round(m, -1):.0f}%" if m >= 1000 else f"{m:.0f}%"


plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
fig, ax = plt.subplots(1, 3, figsize=(6.3, 1.85), gridspec_kw={"width_ratios": [1.15, 1, 1]})

# (a) flux error on SPE10, both backbones
a = ax[0]
cols = [("FNO", fno), ("U-Net", unet)]
x = 0
ticks, labs = [], []
for name, d in cols:
    for k, mk in (("pressure", "white"), ("stream", "black")):
        v = pct(d["runs"][k], "flux_median")
        a.scatter([x] * len(v), v, s=14, facecolors=mk, edgecolors="black", linewidths=0.8, zorder=3)
        a.annotate(fmt(np.mean(v)), (x, max(v)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=6.5)
        ticks.append(x); labs.append(f"{name}\n{'press.' if k == 'pressure' else 'stream'}")
        x += 1
    x += 0.6
U = lambda d: 100 * d["trivial"]["uniform_flow"]["flux_median_trueQ"]
a.axhline(U(fno), color="0.5", ls="--", lw=0.8)
a.text(-0.65, U(fno) * 0.8, "uniform,\nexact flow", fontsize=5.5, color="0.35", ha="left", va="top")
a.set_yscale("log"); a.set_ylim(30, 9000); a.set_xlim(-0.7, x - 0.2)
a.set_xticks(ticks, labs, fontsize=6); a.set_ylabel("Median flux error (%)")
a.set_title("(a) SPE10 test layers", loc="left", fontsize=7.5)

# (b) contrast sweep (FNO)
b = ax[1]
al = sorted(sweep)
for k, mk, lab in (("pressure", "white", "pressure"), ("stream", "black", "stream function")):
    m = []
    for t in al:
        v = pct(sweep[t]["runs"][k], "flux_median"); m.append(np.mean(v))
        b.scatter([t] * len(v), v, s=12, facecolors=mk, edgecolors="black", linewidths=0.8, zorder=3)
    b.plot(al, m, color="black", lw=0.7, ls="-" if k == "stream" else ":", label=lab, zorder=2)
b.plot(al, [U(sweep[t]) for t in al], color="0.5", ls="--", lw=0.8, label="uniform, exact flow")
for t in al:
    p = np.mean(pct(sweep[t]["runs"]["pressure"], "flux_median")); s_ = np.mean(pct(sweep[t]["runs"]["stream"], "flux_median"))
    b.annotate((f"{p / s_:.0f}x" if p / s_ >= 10 else f"{p / s_:.1f}x"), (t, np.sqrt(p * s_)), xytext=(6, 0), textcoords="offset points", fontsize=6.5, va="center", ha="left", zorder=5, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
b.set_yscale("log"); b.set_ylim(15, 4000); b.set_xticks(al, ["0.25", "0.5", "1"]); b.set_xlim(0.15, 1.35)
b.set_xlabel("share of log-permeability range"); b.legend(frameon=False, fontsize=5.5, loc="upper left", handlelength=1.6, borderaxespad=0.1)
b.set_title("(b) FNO, contrast sweep", loc="left", fontsize=7.5)

# (c) particles that never reach the outlet
c = ax[2]
x = 0; ticks, labs = [], []
for name, d in cols:
    for k, mk in (("pressure", "white"), ("stream", "black")):
        v = pct(d["runs"][k], "lost")
        c.bar(x, np.mean(v), width=0.7, facecolor=mk, edgecolor="black", linewidth=0.8)
        c.scatter([x] * len(v), v, s=8, color="0.45", zorder=3)
        c.annotate(f"{np.mean(v):.1f}%" if np.mean(v) < 10 else f"{np.mean(v):.0f}%", (x, np.mean(v)), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5)
        ticks.append(x); labs.append(f"{name}\n{'press.' if k == 'pressure' else 'stream'}")
        x += 1
    x += 0.6
c.set_ylim(0, 118); c.set_xticks(ticks, labs, fontsize=6); c.set_ylabel("Particles not reaching outlet (%)")
c.set_title("(c) SPE10, particle tracking", loc="left", fontsize=7.5)
for s in ax:
    for sp in ("top", "right"): s.spines[sp].set_visible(False)
fig.tight_layout(pad=0.4, w_pad=0.8)
for out in (here / "fig_main.pdf",):
    fig.savefig(out, metadata={"CreationDate": None}, bbox_inches="tight", pad_inches=0.02)
