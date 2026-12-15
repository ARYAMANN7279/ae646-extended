"""Classical approximate solvers scored like the models on the locked test set (CPU).
  same_grid_direct  exact finite-volume solve on the 128 grid (the references are 2x refined)
  no_change   keep the unedited pressure for the edited map
  coarse_c    finite-volume solve on a grid coarsened by c (geometric-mean k), interpolated back, both maps
  jacobi_m    m Jacobi sweeps on the edited system starting from the unedited solution
  gmres_m     m GMRES iterations preconditioned with the unedited factorisation, starting from the unedited solution
python -m src.redistribution.baselines OUT.json"""
import json, sys, time
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse.linalg as spl
from . import branch, core


def coarse_solve(k, c):
    n = k.shape[0]
    kc = np.exp(np.log(k).reshape(n // c, c, n // c, c).mean((1, 3)))
    return ndi.zoom(core.fv_solve(kc), c, order=1, mode="nearest", grid_mode=True)


def predict(data, method, m=None):
    ub, ue, sec = [], [], []
    for i in range(len(data["family"])):
        kb, ke = data["k_base"][i].astype(np.float64), data["k_edit"][i].astype(np.float64)
        if method == "coarse":
            ub.append(coarse_solve(kb, m))
            t0 = time.perf_counter(); ue.append(coarse_solve(ke, m)); sec.append(time.perf_counter() - t0)
            continue
        u0 = core.fv_solve(kb)  # the method's own unedited solution on the 128 grid
        ub.append(u0)
        if method == "same_grid":
            t0 = time.perf_counter(); ue.append(core.fv_solve(ke)); sec.append(time.perf_counter() - t0)
            continue
        if method == "no_change":
            ue.append(u0); sec.append(0.0); continue
        A0, _ = core.fv_assemble(kb); lu = spl.splu(A0.tocsc())
        A, b = core.fv_assemble(ke); A = A.tocsr(); b = b.ravel(); x = u0.ravel().copy()
        t0 = time.perf_counter()
        if method == "jacobi":
            d = A.diagonal()
            for _ in range(m):
                x = x + (b - A @ x) / d
        else:
            x, _ = spl.gmres(A, b, x0=x, M=spl.LinearOperator(A.shape, matvec=lu.solve), rtol=0.0, atol=0.0, restart=m, maxiter=1)
        sec.append(time.perf_counter() - t0); ue.append(x.reshape(u0.shape))
    return np.stack(ub), np.stack(ue), float(np.median(sec))


def main(out):
    data = core.build_channel_split(128, 12, 2026)
    res = {"test_pairs": int(len(data["family"])), "matched": int((data["pair_type"] == "outlet_matched").sum()), "methods": {}}
    for name, method, m in [("same_grid_direct", "same_grid", None), ("no_change", "no_change", None), ("coarse_2", "coarse", 2), ("coarse_4", "coarse", 4),
                            ("jacobi_100", "jacobi", 100), ("jacobi_1000", "jacobi", 1000),
                            ("gmres_1", "gmres", 1), ("gmres_2", "gmres", 2), ("gmres_4", "gmres", 4), ("gmres_8", "gmres", 8)]:
        ub, ue, sec = predict(data, method, m)
        r = {**branch.branch_scores(data, ub, ue), **branch.tracer_scores(data, ub, ue), "ms_per_edit": round(1e3 * sec, 3)}
        res["methods"][name] = r
        print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    exact = branch.tracer_scores(data, data["u_base"], data["u_edit"])
    res["exact_check"] = {**branch.branch_scores(data, data["u_base"], data["u_edit"]), **exact}
    print("exact", res["exact_check"])
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
