"""Exact local reuse versus cached GMRES for repeated local permeability edits, evaluated on flow targets.

Parent system A0 u0 = b0 (symmetric, factorised once, shared by every method and excluded from the clocks).
An edit multiplies k by a factor inside a box. A0 changes only on the support S (box plus a one-cell ring), so the edited
solution is u0 + A0^{-1} E x with a small system (I + dA_SS G_SS) x = -dA_SS u0_S, G_SS = (A0^{-1})_{SS}.
Flow targets are linear in u (outlet flux, section fluxes), so with adjoints w_j = A0^{-1} c_j the targets follow from x alone
and no full field is formed. G_SS is built once per support and charged to the first visit.

Methods per edit stream (all timed from an assembled edited matrix; assembly is excluded for every method):
  gmres   parent-LU preconditioned GMRES, warm start u0, residual reduced 1e-3 from the initial one, restart 32, at most 8 cycles
  gmres_tight  same with 1e-6 (accuracy-matched baseline; also the fallback inside known/blind)
  reuse   exact local reuse, cache built on a support's first visit
  known   reuse only for supports whose planned visit count reaches the break-even count, else gmres
  blind   gmres on first visits; build the cache once visits so far x (t_gmres - t_reuse) >= setup cost
Accuracy is checked against a direct solve on every `check_every`-th edit: outlet within 1e-3, section fluxes within 1e-2 (relative).
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from .core import apply_patch, fv_assemble, make_parent, np_faces

TOL_OUT, TOL_SEC = 1e-3, 1e-2
FACTORS = (0.25, 0.5, 2.0, 4.0)


def support_of(box, n):
    y0, y1, x0, x1 = box
    yy, xx = np.meshgrid(np.arange(max(0, y0 - 1), min(n, y1 + 1)), np.arange(max(0, x0 - 1), min(n, x1 + 1)), indexing="ij")
    return (yy * n + xx).ravel()


def target_vectors(k, rows_list, col):
    """Linear functionals on u (length n*n): outlet flux and the x-flux through section `col` for each row range."""
    n = k.shape[0]
    cs = []
    c = np.zeros((n, n)); c[:, -1] = 2 * k[:, -1]; cs.append(c.ravel())
    hx = 2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1])
    for r0, r1 in rows_list:
        c = np.zeros((n, n)); c[r0:r1, col] = hx[r0:r1, col]; c[r0:r1, col + 1] = -hx[r0:r1, col]; cs.append(c.ravel())
    return np.stack(cs)  # (T, n*n)


class Parent:
    def __init__(self, k, rows_list, col):
        self.k, self.n = k, k.shape[0]
        self.A0, self.b0 = fv_assemble(k)
        self.A0 = self.A0.tocsc()
        self.lu = spl.splu(self.A0)
        self.u0 = self.lu.solve(self.b0.ravel() if self.b0.ndim > 1 else self.b0)
        self.C = target_vectors(k, rows_list, col)
        self.f0 = self.C @ self.u0
        self.W = np.stack([self.lu.solve(c) for c in self.C])  # A0 symmetric: adjoint = same operator
        self.col = col
        self.precond = spl.LinearOperator(self.A0.shape, matvec=self.lu.solve)


def make_targets_fn(P, rows_list):
    col = P.col

    def fn(k_ed, u):
        return target_vectors(k_ed, rows_list, col) @ u
    return fn


def gmres_edit(P, A_ed, b_ed, tol=1e-3):
    """Parent-LU preconditioned GMRES from the parent solution; stops when the residual has fallen by `tol` relative to the
    INITIAL residual of u0 on the edited system (scipy's rtol is relative to |b|, which would stop immediately)."""
    t0 = time.perf_counter()
    r0 = np.linalg.norm(b_ed - A_ed @ P.u0)
    x, info = spl.gmres(A_ed, b_ed, x0=P.u0, M=P.precond, rtol=0.0, atol=tol * r0, restart=32, maxiter=8)
    return x, time.perf_counter() - t0


def build_cache(P, S):
    t0 = time.perf_counter()
    E = np.zeros((P.n * P.n, len(S))); E[S, np.arange(len(S))] = 1.0
    G = P.lu.solve(E)
    return {"S": S, "G_ss": G[S, :], "W_S": P.W[:, S]}, time.perf_counter() - t0


def reuse_edit(P, cache, A_ed, b_ed):
    t0 = time.perf_counter()
    S = cache["S"]
    dA = (A_ed - P.A0)[S, :][:, S].toarray()
    x = np.linalg.solve(np.eye(len(S)) + dA @ cache["G_ss"], -dA @ P.u0[S])
    f = P.f0 + cache["W_S"] @ x
    return f, time.perf_counter() - t0


def run_stream(P, rows_list, boxes, factors, policy, planned=None, constants=None, check_every=4, rng=None):
    """Run one edit stream under a policy; returns total seconds, pass counts and number of cache builds."""
    n = P.n
    tfn = make_targets_fn(P, rows_list)
    total, builds, falls, ok, checked = 0.0, 0, 0, 0, 0
    cache, seen = {}, {}
    for i, (box, fac) in enumerate(zip(boxes, factors)):
        k_ed = apply_patch(P.k, box, fac)
        A_ed, b_ed = fv_assemble(k_ed)
        A_ed = A_ed.tocsc(); b_ed = b_ed.ravel()
        v_prev = seen.get(box, 0)
        if policy in ("gmres", "gmres_tight"):
            use_reuse = False
        elif policy == "reuse":
            use_reuse = True
        elif policy == "known":
            use_reuse = planned[box] >= constants["break_even"]
        elif policy == "blind":
            use_reuse = box in cache or v_prev * (constants["t_gmres"] - constants["t_reuse"]) >= constants["t_setup"]
        else:
            raise ValueError(policy)
        if use_reuse:
            if box not in cache:
                cache[box], dt = build_cache(P, support_of(box, n)); total += dt; builds += 1
            f, dt = reuse_edit(P, cache[box], A_ed, b_ed); total += dt
        else:
            u, dt = gmres_edit(P, A_ed, b_ed, 1e-3 if policy == "gmres" else 1e-6); total += dt; falls += 1
            f = tfn(k_ed, u)
        seen[box] = v_prev + 1
        if i % check_every == 0:
            ft = tfn(k_ed, spl.spsolve(A_ed, b_ed))
            err = np.abs(f - ft) / np.maximum(np.abs(ft), 1e-12)
            checked += 1; ok += int(err[0] <= TOL_OUT and (len(err) == 1 or err[1:].max() <= TOL_SEC))
    return {"sec": total, "builds": builds, "gmres_edits": falls, "checked": checked, "pass": ok}


def calibrate(P, rows_list, rng, m=6):
    """Per-parent planning constants: setup cost, per-edit cost of reuse and of gmres (medians over a few random supports)."""
    n = P.n; w = max(4, n // 10); marg = max(2, n // 16)
    ts, tr, tg = [], [], []
    for _ in range(m):
        box = random_box(n, rng, P.col)
        k_ed = apply_patch(P.k, box, 2.0); A_ed, b_ed = fv_assemble(k_ed); A_ed = A_ed.tocsc(); b_ed = b_ed.ravel()
        c, dt = build_cache(P, support_of(box, n)); ts.append(dt)
        tr.append(reuse_edit(P, c, A_ed, b_ed)[1]); tg.append(gmres_edit(P, A_ed, b_ed, 1e-6)[1])
    t_s, t_r, t_g = float(np.median(ts)), float(np.median(tr)), float(np.median(tg))
    return {"t_setup": t_s, "t_reuse": t_r, "t_gmres": t_g, "break_even": int(np.ceil(t_s / max(t_g - t_r, 1e-9)))}


def random_box(n, rng, col):
    """Random edit box away from the boundaries and from the measured section (columns col, col+1), so the target
    functionals are unchanged by the edit (an assumption of the adjoint shortcut, asserted by the tests)."""
    w = max(4, n // 10); marg = max(2, n // 16)
    while True:
        y = int(rng.integers(marg, n - marg - w)); x = int(rng.integers(marg, n - marg - w))
        if x + w + 1 < col or x - 1 > col + 1:
            return (y, y + w, x, x + w)


def benchmark(n, n_parents, streams_per_parent, edits_per_stream, kind, seed, check_every=4, one_off_fraction=44 / 64):
    """kind='recurring': each stream edits one fixed support. kind='stress': a share of edits hit supports seen only once."""
    rng = np.random.default_rng(seed)
    out = {"n": n, "kind": kind, "edits": 0, "policies": {}, "parents": []}
    pol = ("gmres", "gmres_tight", "reuse", "known", "blind")
    agg = {p: {"sec": 0.0, "builds": 0, "gmres_edits": 0, "checked": 0, "pass": 0} for p in pol}
    for _ in range(n_parents):
        k, meta = make_parent("bypass", n, rng)
        rows_list = [meta["trunk_rows"], meta["bypass_rows"]]
        col = n // 2 + max(6, int(round(12 * n / 128.0)))
        P = Parent(k, rows_list, col)
        cst = calibrate(P, rows_list, rng)
        out["parents"].append(cst)
        for _ in range(streams_per_parent):
            if kind == "recurring":
                boxes = [random_box(n, rng, col)] * edits_per_stream
            else:
                n_one = int(round(one_off_fraction * edits_per_stream))
                rep = [random_box(n, rng, col) for _ in range(2)]
                boxes = [random_box(n, rng, col) for _ in range(n_one)] + [rep[i % 2] for i in range(edits_per_stream - n_one)]
                rng.shuffle(boxes)
            facs = [float(rng.choice(FACTORS)) for _ in boxes]
            planned = {}
            for b in boxes: planned[b] = planned.get(b, 0) + 1
            out["edits"] += len(boxes)
            for p in pol:
                r = run_stream(P, rows_list, boxes, facs, p, planned, cst, check_every)
                for kk in agg[p]: agg[p][kk] += r[kk]
    for p in pol:
        a = agg[p]; out["policies"][p] = {**{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in a.items()},
                                          "pass_rate": round(a["pass"] / max(a["checked"], 1), 4)}
    for base in ("gmres", "gmres_tight"):
        for p in pol: out["policies"][p]["ratio_vs_" + base] = round(agg[p]["sec"] / agg[base]["sec"], 3)
    return out


# ---- step-by-step (serial) edits: each edit is applied on top of all earlier ones --------------------------------------

def grow_cache(P, cache, S_new):
    """Add the cells of S_new to a union-support cache; only the new columns of A0^{-1} E are solved."""
    t0 = time.perf_counter()
    add = np.setdiff1d(S_new, cache["S"], assume_unique=False)
    if len(add):
        E = np.zeros((P.n * P.n, len(add))); E[add, np.arange(len(add))] = 1.0
        cache["G"] = np.hstack([cache["G"], P.lu.solve(E)])
        cache["S"] = np.concatenate([cache["S"], add])
        cache["G_ss"] = cache["G"][cache["S"], :]
        cache["W_S"] = P.W[:, cache["S"]]
    return time.perf_counter() - t0


def empty_cache(P):
    return {"S": np.zeros(0, dtype=int), "G": np.zeros((P.n * P.n, 0)), "G_ss": None, "W_S": None}


def serial_chain(n, rng, col, steps, mode):
    """Boxes and factors of one chain. 'same': one box whose cumulative multiplier moves within FACTORS and 1.
    'moving': a new box at every step."""
    if mode == "same":
        box, level, out = random_box(n, rng, col), 1.0, []
        for _ in range(steps):
            new = float(rng.choice([f for f in FACTORS + (1.0,) if f != level]))
            out.append((box, new / level)); level = new
        return out
    return [(random_box(n, rng, col), float(rng.choice(FACTORS))) for _ in range(steps)]


def run_chain(P, rows_list, chain):
    """One chain of cumulative edits. GMRES starts from the previous step's solution but stops at the same absolute
    residual as the single-edit baseline (1e-3 of the parent solution's residual). Reuse keeps the union of supports."""
    tfn = make_targets_fn(P, rows_list)
    k, u_prev, cache = P.k, P.u0, empty_cache(P)
    res = {m: {"sec": 0.0, "checked": 0, "pass": 0} for m in ("gmres", "reuse")}
    size = []
    for box, fac in chain:
        k = apply_patch(k, box, fac)
        A_ed, b_ed = fv_assemble(k); A_ed = A_ed.tocsc(); b_ed = b_ed.ravel()
        t0 = time.perf_counter()
        atol = 1e-3 * np.linalg.norm(b_ed - A_ed @ P.u0)
        if atol > 0:
            u_prev, _ = spl.gmres(A_ed, b_ed, x0=u_prev, M=P.precond, rtol=0.0, atol=atol, restart=32, maxiter=8)
        else:
            u_prev = P.u0
        f_gm = tfn(k, u_prev)
        res["gmres"]["sec"] += time.perf_counter() - t0
        res["reuse"]["sec"] += grow_cache(P, cache, support_of(box, P.n))
        f_re, dt = reuse_edit(P, cache, A_ed, b_ed); res["reuse"]["sec"] += dt
        size.append(int(len(cache["S"])))
        ft = tfn(k, spl.spsolve(A_ed, b_ed))
        for m, f in (("gmres", f_gm), ("reuse", f_re)):
            err = np.abs(f - ft) / np.maximum(np.abs(ft), 1e-12)
            res[m]["checked"] += 1; res[m]["pass"] += int(err[0] <= TOL_OUT and err[1:].max() <= TOL_SEC)
    res["support_cells"] = size
    return res


def serial_benchmark(n, n_parents, chains, steps, mode, seed):
    rng = np.random.default_rng(seed)
    agg = {m: {"sec": 0.0, "checked": 0, "pass": 0} for m in ("gmres", "reuse")}
    final = []
    for _ in range(n_parents):
        k, meta = make_parent("bypass", n, rng)
        rows_list = [meta["trunk_rows"], meta["bypass_rows"]]
        col = n // 2 + max(6, int(round(12 * n / 128.0)))
        P = Parent(k, rows_list, col)
        for _ in range(chains):
            r = run_chain(P, rows_list, serial_chain(n, rng, col, steps, mode))
            for m in agg:
                for kk in agg[m]: agg[m][kk] += r[m][kk]
            final.append(r["support_cells"][-1])
    for m in agg:
        agg[m]["sec"] = round(agg[m]["sec"], 3)
        agg[m]["pass_rate"] = round(agg[m]["pass"] / max(agg[m]["checked"], 1), 4)
    return {"n": n, "mode": mode, "steps": steps, "chains": n_parents * chains, "policies": agg,
            "reuse_over_gmres": round(agg["reuse"]["sec"] / agg["gmres"]["sec"], 3),
            "final_support_cells_median": int(np.median(final))}


# ---- long edit streams in one region: setup cost kept separate from per-edit cost --------------------------------------

def stream_length(n, n_parents, edits, seed, marks=(10, 30, 100, 300, 1000, 2000), check_every=50):
    """One region per parent, `edits` edits in it. Reports setup time, median per-edit times and the cumulative
    reuse/GMRES time ratio after each number of edits in `marks` (setup charged to reuse)."""
    rng = np.random.default_rng(seed)
    setup, t_re, t_gm, ok, checked = [], [], [], 0, 0
    for _ in range(n_parents):
        k, meta = make_parent("bypass", n, rng)
        rows_list = [meta["trunk_rows"], meta["bypass_rows"]]
        col = n // 2 + max(6, int(round(12 * n / 128.0)))
        P = Parent(k, rows_list, col)
        tfn = make_targets_fn(P, rows_list)
        box = random_box(n, rng, col)
        cache, ts = build_cache(P, support_of(box, n))
        setup.append(ts)
        re_, gm_ = [], []
        for i in range(edits):
            k_ed = apply_patch(k, box, float(np.exp(rng.uniform(np.log(0.25), np.log(4.0)))))
            A_ed, b_ed = fv_assemble(k_ed); A_ed = A_ed.tocsc(); b_ed = b_ed.ravel()
            f_re, dt = reuse_edit(P, cache, A_ed, b_ed); re_.append(dt)
            u, dt = gmres_edit(P, A_ed, b_ed); t0 = time.perf_counter(); f_gm = tfn(k_ed, u); gm_.append(dt + time.perf_counter() - t0)
            if i % check_every == 0:
                ft = tfn(k_ed, spl.spsolve(A_ed, b_ed))
                for f in (f_re, f_gm):
                    err = np.abs(f - ft) / np.maximum(np.abs(ft), 1e-12)
                    checked += 1; ok += int(err[0] <= TOL_OUT and err[1:].max() <= TOL_SEC)
        t_re.append(re_); t_gm.append(gm_)
    t_re, t_gm = np.array(t_re), np.array(t_gm)
    ratio = {str(m): round(float((np.sum(setup) + t_re[:, :m].sum()) / t_gm[:, :m].sum()), 3) for m in marks if m <= edits}
    return {"n": n, "regions": n_parents, "edits_per_region": edits, "setup_sec_median": round(float(np.median(setup)), 4),
            "reuse_ms_per_edit": round(1e3 * float(np.median(t_re)), 3), "gmres_ms_per_edit": round(1e3 * float(np.median(t_gm)), 3),
            "cumulative_reuse_over_gmres": ratio, "pass": ok, "checked": checked}
