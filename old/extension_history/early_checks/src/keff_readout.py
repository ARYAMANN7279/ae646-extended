"""Does the keff error of a predicted pressure depend on how keff is read off it? Four estimators that agree on the
exact solution: outlet flux, inlet flux, median over interior cross-sections of the x-flux, and dissipated energy
sum(T (du)^2) over all faces (for unit pressure drop, energy = keff). Relative error vs the reference keff."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import drop

def estimators(u, k):
    qx, qy = drop.faces(u, k)
    u = np.asarray(u, np.float64); k = np.asarray(k, np.float64)
    hx = 2 * k[..., :, 1:] * k[..., :, :-1] / (k[..., :, 1:] + k[..., :, :-1]); hy = 2 * k[..., 1:, :] * k[..., :-1, :] / (k[..., 1:, :] + k[..., :-1, :])
    E = (hx * (u[..., :, 1:] - u[..., :, :-1]) ** 2).sum((-1, -2)) + (hy * (u[..., 1:, :] - u[..., :-1, :]) ** 2).sum((-1, -2)) \
        + (2 * k[..., :, 0] * (1 - u[..., :, 0]) ** 2).sum(-1) + (2 * k[..., :, -1] * u[..., :, -1] ** 2).sum(-1)
    sec = qx.sum(-2)                                               # x-flux through every vertical section (..., N+1)
    return {"outlet": sec[..., -1], "inlet": sec[..., 0], "median_section": np.median(sec[..., 1:-1], -1), "energy": E}

z = np.load(ROOT / "data/drop/test.npz"); K, G = z["kappa128"].astype(np.float64), z["u128"].astype(np.float64)
ref = estimators(G, K)["outlet"]
for name, v in estimators(G, K).items():
    print(f"reference {name:15s} vs outlet: max rel diff {np.abs(v / ref - 1).max():.1e}")
out = {}
for g in sys.argv[1:]:
    errs = {}
    for s in range(3):
        p = np.load(ROOT / f"results/ext/runs/{g}_s{s}/preds.npz")["pred"].astype(np.float64)
        for name, v in estimators(p, K).items():
            errs.setdefault(name, []).append(float(np.mean(np.abs(v / ref - 1))))
    out[g] = {k: float(np.mean(v)) for k, v in errs.items()}
    print(f"{g:18s} " + "  ".join(f"{k} {v*100:6.2f}%" for k, v in out[g].items()), flush=True)
json.dump(out, open(ROOT / "results/drop/keff_readout.json", "w"), indent=1)
