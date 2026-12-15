"""Branch-flow and tracer-time scores for any predicted pair (u_base, u_edit), used for models and classical baselines alike."""
import numpy as np
from src import drop
from . import core


def section(n):
    return min(n - 2, n // 2 + max(6, int(round(12 * n / 128.0))))  # same column as eval_suite


def branch_scores(data, ub, ue):
    """Branch direction, branch size error and exterior flux-change score against the finite-volume reference."""
    kb, ke = data["k_base"].astype(np.float64), data["k_edit"].astype(np.float64)
    qt_b, qt_e = drop.faces(data["u_base"].astype(np.float64), kb)[0], drop.faces(data["u_edit"].astype(np.float64), ke)[0]
    qp_b, qp_e = drop.faces(np.asarray(ub, np.float64), kb)[0], drop.faces(np.asarray(ue, np.float64), ke)[0]
    n = kb.shape[-1]; bx = section(n)
    ext = core.exterior_mask(n, data["edit_a"], data["edit_b"])
    d_true, d_pred = (qt_e - qt_b) * ext, (qp_e - qp_b) * ext
    score = 1 - np.linalg.norm((d_pred - d_true).reshape(len(kb), -1), axis=1) / np.maximum(np.linalg.norm(d_true.reshape(len(kb), -1), axis=1), 1e-12)
    sign, err = [], []
    for i in np.where(data["family"] == "bypass")[0]:
        q0 = qt_b[i, :, -1].sum()
        d = []
        for rows in (data["trunk_rows"][i], data["bypass_rows"][i]):
            a, b = int(rows[0]), int(rows[1])
            d.append(((qt_e[i, a:b, bx].sum() - qt_b[i, a:b, bx].sum()) / q0, (qp_e[i, a:b, bx].sum() - qp_b[i, a:b, bx].sum()) / q0))
        sign.append(float(all(t * p > 0 for t, p in d)))
        err.append(np.mean([abs(abs(p) - abs(t)) / max(abs(t), 1e-6) for t, p in d]))
    return {"ord_ext": float(score.mean()), "ord_branch_sign": float(np.mean(sign)) if sign else float("nan"),
            "ord_branch_mag_err": float(np.mean(err)) if err else float("nan")}


def tracer_scores(data, ub, ue, particles=2000):
    """Median tracer time on the outlet-matched pairs: error of the time itself and of its change under the edit.
    Predicted fluxes are not exactly conservative, so the share of particles that never arrive is reported too."""
    m = np.where(data["pair_type"] == "outlet_matched")[0]
    if not len(m):
        return {}
    kb, ke = data["k_base"][m].astype(np.float64), data["k_edit"][m].astype(np.float64)
    run = lambda u, k: drop.downstream(np.asarray(u, np.float64), k, particles)
    tb, te = run(data["u_base"][m], kb), run(data["u_edit"][m], ke)
    pb, pe = run(np.asarray(ub)[m], kb), run(np.asarray(ue)[m], ke)
    d_true, d_pred = te["t"][:, 1] / tb["t"][:, 1] - 1, pe["t"][:, 1] / pb["t"][:, 1] - 1
    ok = np.isfinite(d_pred)
    return {"t50_rel_err": float(np.median(np.abs(pe["t"][ok, 1] / te["t"][ok, 1] - 1))) if ok.any() else float("nan"),
            "t50_change_sign": float(np.mean(ok & (np.sign(np.where(ok, d_pred, 0)) == np.sign(d_true)))),
            "t50_change_err": float(np.median(np.abs(d_pred[ok] - d_true[ok]) / np.maximum(np.abs(d_true[ok]), 1e-6))) if ok.any() else float("nan"),
            "tracer_lost": float(np.mean(np.concatenate([pb["lost"], pe["lost"]])))}
