"""Ranking study on readout-robust quantities. (a) all PDEBench-trained models x seeds: pressure vs face-flux error
(stored per seed). (b) seed 2: pressure vs interior flux, t95 and energy keff."""
import json, glob, itertools
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau
R = Path(__file__).resolve().parents[1]
def study(p, y, names):
    pairs = list(itertools.combinations(range(len(p)), 2))
    best = int(np.argmin(p))
    return {"n": len(p), "tau": float(kendalltau(p, y)[0]), "flip_share": float(np.mean([(p[i]-p[j])*(y[i]-y[j]) < 0 for i, j in pairs])),
            "best_by_pressure": names[best], "its_rank": int((np.array(y) < y[best]).sum()) + 1}
rows = []
for f in sorted(glob.glob(str(R / "results/drop/d_*.json"))):
    g = Path(f).stem
    if "mix" in g: continue
    t = json.load(open(f))["test"]
    rows += [(f"{g}_s{i}", p, q) for i, (p, q) in enumerate(zip(t["per_seed_p"], t["per_seed_q"]))]
out = {}
for tag, rs in (("all", rows), ("no_deeponet", [r for r in rows if "deeponet" not in r[0]])):
    out["faceflux_" + tag] = study([r[1] for r in rs], [r[2] for r in rs], [r[0] for r in rs])
s2 = {g: v for g, v in json.load(open(R / "results/drop/seed2_readout.json")).items() if "mix" not in g}
for tag, gs in (("all", list(s2)), ("no_deeponet", [g for g in s2 if "deeponet" not in g])):
    for m in ("q_interior", "t95", "keff_energy", "keff_section"):
        out[f"seed2_{m}_{tag}"] = study([s2[g]["p"] for g in gs], [s2[g][m] for g in gs], gs)
for k, v in out.items(): print(k, v)
json.dump(out, open(R / "results/drop/rank_study2.json", "w"), indent=1)
