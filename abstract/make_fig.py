"""Figure 2 of the major results: median flux error on SPE10, every training run."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = pathlib.Path(__file__).resolve().parent
res = here.parent / "results/redistribution/verified"
runs = {}
for f in ["dual_spe10", "dual_spe10_abl_pressure", "dual_spe10_abl_stream", "dual_spe10_unet"]:
    d = json.load(open(res / f"{f}.json"))
    runs.update({(k + "_unet" if f.endswith("unet") else k): v for k, v in d["runs"].items()})
    uni = 100 * d["trivial"]["uniform_flow"]["flux_median"]
_rep = json.load(open(res / "dual_spe10_egg_transfer_unet.json"))["runs"]  # repeat U-Net trainings
runs["pressure_unet"] = runs["pressure_unet"] + json.load(open(res / "dual_spe10_uerr_unet.json"))["runs"]["pressure"] + _rep["pressure"]
runs["stream_unet"] = runs["stream_unet"] + _rep["stream"]
rows = [("pressure", "FNO, pressure"), ("pressure_fluxonly", "FNO, pressure, flux loss only"), ("stream", "FNO, stream function"),
        ("pressure_unet", "U-Net, pressure"), ("stream_unet", "U-Net, stream function")]
fig, ax = plt.subplots(figsize=(4.4, 1.25))
for i, (k, _) in enumerate(rows):
    v = [100 * r["flux_median"] for r in runs[k]]
    ax.scatter(v, [i] * len(v), s=22, zorder=3, edgecolors="black",
               facecolors="white" if k.startswith("pressure") else "black")
    mv = sum(v) / len(v)
    ax.annotate(f"{float(f'{mv:.3g}'):g}%" if mv >= 100 else f"{mv:.0f}%", (max(v), i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7)
ax.axvline(uni, color="0.5", ls="--", lw=0.8)
ax.axhline(2.5, color="0.8", lw=0.6)
ax.text(uni * 1.06, 0.5, "uniform\nflow", fontsize=6.5, color="0.35", va="center")
ax.set_xscale("log"); ax.set_xlim(40, 9000)
ax.set_xticks([50, 100, 300, 1000, 3000]); ax.set_xticklabels(["50", "100", "300", "1000", "3000"]); ax.minorticks_off()
ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=7.5); ax.invert_yaxis()
ax.tick_params(axis="x", labelsize=7.5)
ax.set_xlabel("Median face-flux error (%), log scale", fontsize=7.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
for out in (here / "fig_variable.pdf", here.parent / "writeup/major_results/fig_variable.pdf", here.parent / "paper/fig_variable.pdf"):  # every copy the documents include
    fig.savefig(out, metadata={"CreationDate": None})
