"""Model-free checks on the locked test set (finite-volume references only, CPU): outlet matching, branch shifts and
tracer arrival times for the outlet-matched pairs.  python -m src.redistribution.reference_checks OUT.json"""
import json, sys
import numpy as np
from src import drop
from . import core


def main(out):
    te = core.build_channel_split(128, 12, 2026)
    kb, ke, ub, ue = [te[x].astype(np.float64) for x in ("k_base", "k_edit", "u_base", "u_edit")]
    m = np.where(te["pair_type"] == "outlet_matched")[0]
    qb, qe = drop.faces(ub[m], kb[m])[0], drop.faces(ue[m], ke[m])[0]
    bx = 64 + 12  # same section as eval_suite at n = 128
    q0 = qb[:, :, -1].sum(1)
    trunk = [(qe[i, a:b, bx].sum() - qb[i, a:b, bx].sum()) / q0[i] for i, (a, b) in enumerate(te["trunk_rows"][m])]
    byp = [(qe[i, a:b, bx].sum() - qb[i, a:b, bx].sum()) / q0[i] for i, (a, b) in enumerate(te["bypass_rows"][m])]
    tb, te_ = drop.downstream(ub[m], kb[m], 2000), drop.downstream(ue[m], ke[m], 2000)
    dt = {name: te_["t"][:, j] / tb["t"][:, j] - 1 for j, name in enumerate(("t05", "t50", "t95"))}
    res = {"n_pairs": int(len(te["family"])), "n_matched": int(len(m)),
           "max_outlet_change": float(np.abs(qe[:, :, -1].sum(1) / q0 - 1).max()),
           "median_abs_trunk_shift": float(np.median(np.abs(trunk))), "median_abs_bypass_shift": float(np.median(np.abs(byp))),
           "tracer_cases_over_5pct": {k: int((np.abs(v) > 0.05).sum()) for k, v in dt.items()},
           "tracer_median_abs_change": {k: float(np.median(np.abs(v))) for k, v in dt.items()}}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
