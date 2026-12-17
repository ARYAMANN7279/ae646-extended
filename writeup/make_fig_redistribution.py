"""Summary figure of the flow-redistribution study, built only from results/redistribution/verified/.
python writeup/make_fig_redistribution.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parents[1]
V = R / "results" / "redistribution" / "verified"
load = lambda f: json.loads((V / f).read_text())


def runs(files):
    out = {}
    for f in files:
        out.update(load(f)["runs"])
    return out


SETS = [("Seen shapes", ["step2_id.json", "step2_id_sup.json"]),
        ("Bent\n(unseen)", ["step2_ho_bent.json", "step2_ho_bent_sup.json"]),
        ("Bypass\n(unseen)", ["step2_ho_bypass.json", "step2_ho_bypass_sup.json"]),
        ("Straight\n(unseen)", ["step2_ho_straight_all.json"])]
TRAIN = [("fno_paired_response", "Change + insertion", "black"), ("fno_response", "Change loss only", "0.6"),
         ("fno_static_flux", "Flux loss, single maps", "white")]

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]

x = np.arange(len(SETS))
for j, (key, label, color) in enumerate(TRAIN):
    vals = [[r["test"]["fwd_all"] for r in runs(files)[key]] for _, files in SETS]
    mean = [np.mean(v) for v in vals]
    ax[0].bar(x + (j - 1) * 0.27, mean, 0.25, yerr=[np.std(v) for v in vals], color=color, edgecolor="black", lw=0.7,
              error_kw={"lw": 0.8, "capsize": 2, "ecolor": "0.35"}, label=label)
    if j == 0:
        for xi, m in zip(x, mean):
            ax[0].text(xi - 0.27, m + 0.04, f"{m:.2f}", ha="center", va="bottom", fontsize=7)
ax[0].set_xticks(x, [s for s, _ in SETS]); ax[0].set_ylim(0, 1.3); ax[0].set_ylabel("Feature-insertion score (1 = exact)")
ax[0].set_title("(a) FNO feature insertion by training", loc="left")
ax[0].legend(frameon=False, ncol=3, fontsize=6, loc="upper left", columnspacing=0.8, handlelength=1.2)

base = load("baselines.json")["methods"]
m = runs(["step2_id.json", "step2_id_sup.json"])
model = lambda key: float(np.mean([r["test"]["ord_ext"] for r in m[key]]))
rows = [("GMRES, 2 iterations", base["gmres_2"]["ord_ext"], "0.6"), ("FNO, change + insertion", model("fno_paired_response"), "black"),
        ("FNO, flux loss", model("fno_static_flux"), "black"), ("Coarse grid (2x)", base["coarse_2"]["ord_ext"], "0.6"),
        ("U-Net, change + insertion", model("unet_paired_response_mid"), "black"),
        ("U-Net, flux loss", model("unet_static_flux_dec1"), "black"), ("FNO, pressure loss only", model("fno_pressure_only"), "black"),
        ("Jacobi, 1000 sweeps", base["jacobi_1000"]["ord_ext"], "0.6"), ("U-Net, pressure loss only", model("unet_pressure_only_dec1"), "black")]
rows.sort(key=lambda r: r[1])
y = np.arange(len(rows))
ax[1].barh(y, [r[1] for r in rows], 0.7, color=[r[2] for r in rows])
for yi, r in zip(y, rows):
    ax[1].text(r[1] + 0.02, yi, f"{r[1]:.2f}", va="center", fontsize=7)
ax[1].set_yticks(y, [r[0] for r in rows]); ax[1].set_xlim(0, 1.15)
ax[1].set_xlabel("Flux-change score (1 = exact)")
ax[1].set_title("(b) Seen shapes (gray: classical)", loc="left")

# (c) second rock dataset, (d) share of tracer particles lost
egg = load("step2_id_transfer_egg.json")["runs"]
EG = [("fno_paired_response", "FNO\nchange\n+ insertion"), ("unet_paired_response_mid", "U-Net\nchange\n+ insertion"),
      ("fno_response", "FNO\nchange"), ("unet_response_mid", "U-Net\nchange")]
x = np.arange(len(EG))
for j, (blk, lab, col) in enumerate([("egg_zeroshot", "Zero-shot", "white"), ("egg_adapted", "After fine-tuning", "black")]):
    v = [np.mean([r[blk]["fwd_all"] for r in egg[k]]) for k, _ in EG]
    axs[1][0].bar(x + (j - 0.5) * 0.36, v, 0.34, color=col, edgecolor="black", lw=0.7, label=lab)
    for xi, vi in zip(x, v):
        axs[1][0].text(xi + (j - 0.5) * 0.36, max(vi, 0) + 0.015, f"{vi:.2f}", ha="center", fontsize=7)
axs[1][0].set_xticks(x, [l.replace(", ", "\n") for _, l in EG]); axs[1][0].set_ylim(-0.1, 0.5)
axs[1][0].axhline(0, color="0.5", lw=0.6); axs[1][0].set_ylabel("Feature-insertion score")
axs[1][0].set_title("(c) Egg reservoir model", loc="left"); axs[1][0].legend(frameon=False, fontsize=7, loc="upper right")
tid, tby = load("step2_id_all.json")["runs"], load("step2_ho_bypass_all.json")["runs"]
TL = [("fno_paired_response", "FNO\nchange\n+ insertion"), ("unet_paired_response_mid", "U-Net\nchange\n+ insertion"),
      ("fno_pressure_only", "FNO\npressure"), ("unet_pressure_only_mid", "U-Net\npressure")]
x = np.arange(len(TL))
for j, (src, lab, col) in enumerate([(tid, "Seen shapes", "white"), (tby, "Unseen bypass", "black")]):
    v = [100 * np.mean([r["test"]["tracer_lost"] for r in src[k]]) for k, _ in TL]
    axs[1][1].bar(x + (j - 0.5) * 0.36, v, 0.34, color=col, edgecolor="black", lw=0.7, label=lab)
axs[1][1].set_xticks(x, [l for _, l in TL], fontsize=7); axs[1][1].set_ylim(0, 115); axs[1][1].set_ylabel("Particles lost (%)")
axs[1][1].set_title("(d) Particles lost", loc="left"); axs[1][1].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(R / "writeup" / f"fig_redistribution.{ext}", dpi=220)
