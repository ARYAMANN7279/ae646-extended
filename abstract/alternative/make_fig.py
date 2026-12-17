"""Figure for the alternative abstract: median flux error on raw SPE10, every seed."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = pathlib.Path(__file__).resolve().parent
res = here.parents[1] / "results/redistribution/verified"
runs = {}
for f in ["dual_spe10", "dual_spe10_abl_pressure", "dual_spe10_abl_stream"]:
    d = json.load(open(res / f"{f}.json"))
    runs.update(d["runs"])
    uni = 100 * d["trivial"]["uniform_flow"]["flux_median"]
rows = [("pressure", "Pressure, standard loss"), ("pressure_w5", "Pressure, 10x flux weight"),
        ("pressure_fluxonly", "Pressure, flux loss only"), ("stream_noflux", "Stream function, no flux loss"),
        ("stream", "Stream function, standard loss")]
fig, ax = plt.subplots(figsize=(6.4, 2.3))
for i, (k, _) in enumerate(rows):
    v = [100 * r["flux_median"] for r in runs[k]]
    ax.scatter(v, [i] * len(v), s=30, zorder=3, edgecolors="black",
               facecolors="white" if k.startswith("pressure") else "black")
    ax.annotate(f"{sum(v)/len(v):.0f}%", (max(v), i), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
ax.axvline(uni, color="0.5", ls="--", lw=0.8)
ax.text(uni * 1.06, 2.45, "uniform-flow\nguess", fontsize=7.5, color="0.35", va="center")
ax.set_xscale("log"); ax.set_xlim(55, 2600)
ax.set_xticks([75, 100, 200, 500, 1000]); ax.set_xticklabels(["75", "100", "200", "500", "1000"]); ax.minorticks_off()
ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=8.5); ax.invert_yaxis()
ax.tick_params(axis="x", labelsize=8.5)
ax.set_xlabel("Median face-flux error on held-out SPE10 rock (%, log scale)", fontsize=8.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(here / "fig_variable.pdf", metadata={"CreationDate": None})
