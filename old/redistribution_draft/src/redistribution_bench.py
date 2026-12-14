"""Locked benchmark generator for Darcy flow redistribution (Step 1).

Generates deterministic parent permeability maps across three synthetic channel
families (straight, bent, bypass) with both unmatched and exact outlet-matched
local edit pairs. Computes tight finite-volume reference fields, signed branch
fluxes, and Pollock tracer breakthrough times via `src.drop`.

Usage:
  python src/redistribution_bench.py
"""
import json
from pathlib import Path

import numpy as np

from src import drop

ROOT = Path(__file__).resolve().parents[1]
OUT_DATA = ROOT / "data" / "redistribution" / "test_locked.npz"
OUT_SUMMARY = ROOT / "results" / "redistribution" / "benchmark_summary.json"


def _make_parent(family: str, n: int, rng: np.random.Generator):
    """Create a base permeability map and geometry metadata for a channel family."""
    k_bg = float(rng.uniform(0.03, 0.08))
    k_ch = float(rng.uniform(0.8, 1.5))
    k = np.full((n, n), k_bg, dtype=np.float64)

    if family == "straight":
        yc = int(rng.integers(n // 2 - 12, n // 2 + 13))
        hw = int(rng.integers(8, 13))
        y0, y1 = yc - hw, yc + hw
        k[y0:y1, :] = k_ch
        trunk_rows = (y0, y1)
        bypass_rows = (0, 0)
        edit_a = (y0, y1, n // 2 - 8, n // 2 + 8)
        edit_b = (0, 0, 0, 0)
    elif family == "bent":
        y_bot = int(rng.integers(76, 92))
        y_top = int(rng.integers(26, 42))
        w = int(rng.integers(14, 19))
        x_l = int(rng.integers(28, 38))
        x_r = int(rng.integers(90, 100))
        k[y_bot : y_bot + w, : x_l + w] = k_ch
        k[y_top : y_bot + w, x_l : x_l + w] = k_ch
        k[y_top : y_top + w, x_l : x_r + w] = k_ch
        k[y_top : y_bot + w, x_r : x_r + w] = k_ch
        k[y_bot : y_bot + w, x_r:] = k_ch
        trunk_rows = (y_top, y_top + w)
        bypass_rows = (0, 0)
        edit_a = (y_top, y_top + w, n // 2 - 8, n // 2 + 8)
        edit_b = (0, 0, 0, 0)
    elif family == "bypass":
        y_tr = int(rng.integers(68, 82))
        w_tr = int(rng.integers(14, 20))
        y_bp = int(rng.integers(22, 34))
        w_bp = int(rng.integers(10, 15))
        x_l = int(rng.integers(20, 30))
        x_r = int(rng.integers(98, 108))
        # Main trunk
        k[y_tr : y_tr + w_tr, :] = k_ch
        # Parallel bypass loop
        k[y_bp : y_tr + w_tr, x_l : x_l + w_bp] = k_ch
        k[y_bp : y_bp + w_bp, x_l : x_r + w_bp] = k_ch
        k[y_bp : y_tr + w_tr, x_r : x_r + w_bp] = k_ch
        trunk_rows = (y_tr, y_tr + w_tr)
        bypass_rows = (y_bp, y_bp + w_bp)
        edit_a = (y_tr, y_tr + w_tr, n // 2 - 8, n // 2 + 8)
        edit_b = (y_bp, y_bp + w_bp, n // 2 - 8, n // 2 + 8)
    else:
        raise ValueError(f"Unknown family: {family}")

    return k, {
        "trunk_rows": trunk_rows,
        "bypass_rows": bypass_rows,
        "edit_a": edit_a,
        "edit_b": edit_b,
    }


def _apply_patch(k: np.ndarray, box, factor: float) -> np.ndarray:
    """Multiply permeability inside `box = (y0, y1, x0, x1)` by `factor`."""
    y0, y1, x0, x1 = box
    out = k.copy()
    if y1 > y0 and x1 > x0:
        out[y0:y1, x0:x1] *= factor
    return out


def _match_outlet_factor(k_base: np.ndarray, q_target: float, edit_a, edit_b, factor_a: float) -> float:
    """Bisect log(factor_b) on `edit_b` so total outlet flux matches `q_target`."""
    k_a = _apply_patch(k_base, edit_a, factor_a)
    lo, hi = np.log(0.005), np.log(50.0)

    def eval_diff(log_fb: float) -> float:
        k_ab = _apply_patch(k_a, edit_b, float(np.exp(log_fb)))
        u_ab = drop.solve(k_ab)
        q_out, _ = drop.keff(u_ab, k_ab)
        return float(q_out) - q_target

    f_lo, f_hi = eval_diff(lo), eval_diff(hi)
    if f_lo * f_hi > 0:
        raise RuntimeError(f"Bisection bracket failed: f_lo={f_lo:.3e}, f_hi={f_hi:.3e}")

    for _ in range(28):
        mid = 0.5 * (lo + hi)
        f_mid = eval_diff(mid)
        if abs(f_mid) / q_target < 1e-4:
            lo = hi = mid
            break
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid

    return float(np.exp(0.5 * (lo + hi)))


def _measure_endpoints(u: np.ndarray, k: np.ndarray, meta: dict, mid_x: int) -> dict:
    """Compute outlet flux, branch fluxes at `mid_x`, and tracer t50/t95."""
    qx, _ = drop.faces(u, k)
    q_out = float(qx[:, -1].sum())
    t0, t1 = meta["trunk_rows"]
    b0, b1 = meta["bypass_rows"]
    q_trunk = float(qx[t0:t1, mid_x].sum()) if t1 > t0 else 0.0
    q_bypass = float(qx[b0:b1, mid_x].sum()) if b1 > b0 else 0.0
    arr = drop.track(u[None], k[None], P=400)[0]
    fin = arr[np.isfinite(arr)]
    t50 = float(np.median(fin)) if fin.size else float("inf")
    t95 = float(np.percentile(fin, 95)) if fin.size else float("inf")
    return {
        "q_out": q_out,
        "q_trunk": q_trunk,
        "q_bypass": q_bypass,
        "t50": t50,
        "t95": t95,
    }


def _generate_split(n: int, n_per_family: int, seed: int, include_matched: bool = True):
    """Generate a split of channel pairs across straight, bent, and bypass families."""
    rng = np.random.default_rng(seed)
    mid_x = n // 2
    records = []
    k_base_list, k_edit_list = [], []
    u_base_list, u_edit_list = [], []
    meta_list = []

    families = ["straight", "bent", "bypass"]
    for fam in families:
        for pid in range(n_per_family):
            k_base, meta = _make_parent(fam, n, rng)
            u_base = drop.solve(k_base)
            m_base = _measure_endpoints(u_base, k_base, meta, mid_x)

            # Unmatched edit: constrict edit_a by 0.25x
            k_un = _apply_patch(k_base, meta["edit_a"], 0.25)
            u_un = drop.solve(k_un)
            m_un = _measure_endpoints(u_un, k_un, meta, mid_x)

            k_base_list.append(k_base.astype(np.float32))
            k_edit_list.append(k_un.astype(np.float32))
            u_base_list.append(u_base.astype(np.float32))
            u_edit_list.append(u_un.astype(np.float32))
            meta_list.append((fam, pid, "unmatched", meta["trunk_rows"], meta["bypass_rows"], meta["edit_a"], meta["edit_b"]))
            records.append({
                "family": fam,
                "parent_id": pid,
                "pair_type": "unmatched",
                "d_outlet_rel": (m_un["q_out"] - m_base["q_out"]) / m_base["q_out"],
                "d_trunk_rel": (m_un["q_trunk"] - m_base["q_trunk"]) / m_base["q_out"],
                "d_bypass_rel": (m_un["q_bypass"] - m_base["q_bypass"]) / m_base["q_out"],
                "d_t50_rel": (m_un["t50"] - m_base["t50"]) / m_base["t50"],
            })

            # Outlet-matched edit for bypass parents: open trunk (2.5x), constrict bypass to match Q_out
            if include_matched and fam == "bypass":
                fb = _match_outlet_factor(k_base, m_base["q_out"], meta["edit_a"], meta["edit_b"], 2.5)
                k_ma = _apply_patch(_apply_patch(k_base, meta["edit_a"], 2.5), meta["edit_b"], fb)
                u_ma = drop.solve(k_ma)
                m_ma = _measure_endpoints(u_ma, k_ma, meta, mid_x)

                k_base_list.append(k_base.astype(np.float32))
                k_edit_list.append(k_ma.astype(np.float32))
                u_base_list.append(u_base.astype(np.float32))
                u_edit_list.append(u_ma.astype(np.float32))
                meta_list.append((fam, pid, "outlet_matched", meta["trunk_rows"], meta["bypass_rows"], meta["edit_a"], meta["edit_b"]))
                records.append({
                    "family": fam,
                    "parent_id": pid,
                    "pair_type": "outlet_matched",
                    "factor_b": fb,
                    "d_outlet_rel": (m_ma["q_out"] - m_base["q_out"]) / m_base["q_out"],
                    "d_trunk_rel": (m_ma["q_trunk"] - m_base["q_trunk"]) / m_base["q_out"],
                    "d_bypass_rel": (m_ma["q_bypass"] - m_base["q_bypass"]) / m_base["q_out"],
                    "d_t50_rel": (m_ma["t50"] - m_base["t50"]) / m_base["t50"],
                })

    arrays = {
        "k_base": np.stack(k_base_list),
        "k_edit": np.stack(k_edit_list),
        "u_base": np.stack(u_base_list),
        "u_edit": np.stack(u_edit_list),
        "family": np.array([m[0] for m in meta_list]),
        "parent_id": np.array([m[1] for m in meta_list]),
        "pair_type": np.array([m[2] for m in meta_list]),
        "trunk_rows": np.array([m[3] for m in meta_list]),
        "bypass_rows": np.array([m[4] for m in meta_list]),
        "edit_a": np.array([m[5] for m in meta_list]),
        "edit_b": np.array([m[6] for m in meta_list]),
    }
    return arrays, records


def build_locked_benchmark(n: int = 128, n_per_family: int = 12, seed: int = 2026) -> None:
    """Generate and save the locked redistribution test benchmark."""
    arrays, records = _generate_split(n=n, n_per_family=n_per_family, seed=seed)
    OUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DATA, **arrays)

    matched = [r for r in records if r["pair_type"] == "outlet_matched"]
    summary = {
        "n_pairs": len(records),
        "n_unmatched": len(records) - len(matched),
        "n_outlet_matched": len(matched),
        "max_abs_outlet_rel_matched": max(abs(r["d_outlet_rel"]) for r in matched),
        "median_abs_trunk_shift_matched": float(np.median([abs(r["d_trunk_rel"]) for r in matched])),
        "median_abs_bypass_shift_matched": float(np.median([abs(r["d_bypass_rel"]) for r in matched])),
        "records": records,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(f"Saved {len(records)} pairs to {OUT_DATA}")
    print(f"Outlet-matched max |dQ_out/Q_out|: {summary['max_abs_outlet_rel_matched']:.2e}")
    print(f"Outlet-matched median |dQ_trunk/Q_out|: {summary['median_abs_trunk_shift_matched']:.3f}")
    print(f"Outlet-matched median |dQ_bypass/Q_out|: {summary['median_abs_bypass_shift_matched']:.3f}")


def build_train_val(n: int = 128) -> None:
    """Generate disjoint training and validation splits for Step 2."""
    out_dir = ROOT / "data" / "redistribution"
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_arr, _ = _generate_split(n=n, n_per_family=30, seed=1001)
    va_arr, _ = _generate_split(n=n, n_per_family=8, seed=1002)
    np.savez_compressed(out_dir / "train.npz", **tr_arr)
    np.savez_compressed(out_dir / "val.npz", **va_arr)
    print(f"Saved train ({len(tr_arr['k_base'])} pairs) and val ({len(va_arr['k_base'])} pairs)")


if __name__ == "__main__":
    import sys
    if "--train-val" in sys.argv:
        build_train_val()
    else:
        build_locked_benchmark()
