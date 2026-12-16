"""Correctness tests for src/redistribution. Run: python -m pytest tests -q   (CPU, about 1 minute)"""
import os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from src import drop
from src.redistribution import core, solver

N = 32


def _parent(fam="bypass", seed=0, n=N):
    return core.make_parent(fam, n, np.random.default_rng(seed))


def test_solver_matches_drop_and_faces_agree():
    k, _ = _parent()
    u = core.fv_solve(k)
    assert np.allclose(u, drop.solve(k), atol=1e-12)
    qx, qy = core.np_faces(u, k); dqx, dqy = drop.faces(u, k)
    assert np.allclose(qx, dqx) and np.allclose(qy, dqy)
    kt, ut = torch.from_numpy(k), torch.from_numpy(u)
    tx, ty = core.torch_faces(ut[None], kt[None])
    assert np.allclose(tx[0].numpy(), qx) and np.allclose(ty[0].numpy(), qy)


def test_flux_is_conserved_across_columns():
    k, _ = _parent()
    u = core.fv_solve(k); qx, _ = core.np_faces(u, k)
    col = qx.sum(0)
    assert np.allclose(col, col[0], rtol=1e-9)


def test_reference_is_converged_solution():
    k = np.exp(np.random.default_rng(0).normal(size=(16, 16)))
    ref = core.ref_solve(k); direct = drop.solve(np.kron(k, np.ones((2, 2)))).reshape(16, 2, 16, 2).mean((1, 3))
    assert np.allclose(ref, direct, atol=1e-6)


def test_outlet_matched_pair_matches():
    k, meta = _parent("bypass", 1)
    q0 = float(core.np_faces(core.ref_solve(k), k)[0][:, -1].sum())
    f = core.match_outlet_factor(k, q0, meta["edit_a"], meta["edit_b"], 2.5)
    km = core.apply_patch(core.apply_patch(k, meta["edit_a"], 2.5), meta["edit_b"], f)
    q1 = float(core.np_faces(core.ref_solve(km), km)[0][:, -1].sum())
    assert abs(q1 / q0 - 1) < 1e-3
    qx0 = core.np_faces(core.ref_solve(k), k)[0]; qx1 = core.np_faces(core.ref_solve(km), km)[0]
    t0, t1 = meta["trunk_rows"]; b0, b1 = meta["bypass_rows"]; c = N // 2 + 3
    assert qx1[t0:t1, c].sum() > qx0[t0:t1, c].sum() and qx1[b0:b1, c].sum() < qx0[b0:b1, c].sum()  # flow moved to the trunk


def test_split_is_deterministic_and_holds_out_families():
    a = core.build_channel_split(N, 1, 7, families=("straight",)); b = core.build_channel_split(N, 1, 7, families=("straight",))
    assert np.array_equal(a["k_base"], b["k_base"]) and set(a["family"]) == {"straight"}


def test_local_reuse_is_exact():
    n = 48; rng = np.random.default_rng(3)
    k, meta = core.make_parent("bypass", n, rng); col = n // 2 + 8
    rows = [meta["trunk_rows"], meta["bypass_rows"]]
    P = solver.Parent(k, rows, col)
    for fac in (0.25, 4.0):
        box = solver.random_box(n, rng, col)
        k_ed = core.apply_patch(k, box, fac); A, b = core.fv_assemble(k_ed); A = A.tocsc(); b = b.ravel()
        cache, _ = solver.build_cache(P, solver.support_of(box, n))
        f, _ = solver.reuse_edit(P, cache, A, b)
        ft = solver.target_vectors(k_ed, rows, col) @ __import__("scipy.sparse.linalg", fromlist=["spsolve"]).spsolve(A, b)
        assert np.allclose(f, ft, rtol=1e-8, atol=1e-10)


def test_gmres_baseline_actually_iterates():
    n = 48; rng = np.random.default_rng(4); k, meta = core.make_parent("bypass", n, rng); col = n // 2 + 8
    P = solver.Parent(k, [meta["trunk_rows"]], col); box = solver.random_box(n, rng, col)
    A, b = core.fv_assemble(core.apply_patch(k, box, 4.0)); A = A.tocsc(); b = b.ravel()
    u, _ = solver.gmres_edit(P, A, b, 1e-6)
    assert np.linalg.norm(b - A @ u) < 1e-5 * np.linalg.norm(b - A @ P.u0)


def test_swap_identity_and_controls():
    torch.manual_seed(0)
    for arch in ("fno", "unet"):
        m = (core.FNO2d(width=8, modes=4, n_layers=3) if arch == "fno" else core.UNet2d(base=8, levels=2)).eval()
        k1 = torch.from_numpy(_parent("straight", 0)[0])[None].float(); k2 = torch.from_numpy(_parent("bent", 1)[0])[None].float()
        x1, x2 = core.make_input(k1), core.make_input(k2); boxes = [[(8, 16, 8, 16), (0, 0, 0, 0)]]
        tgt = "dec1" if arch == "unet" else "dec2"
        with torch.no_grad():
            base = core.forward_swap(m, arch, x1, unet_target=tgt)
            same = core.forward_swap(m, arch, x1, x1, boxes, "patch_swap", unet_target=tgt)
            other = core.forward_swap(m, arch, x1, x2, boxes, "patch_swap", unet_target=tgt)
        assert torch.allclose(base, same, atol=1e-6)      # donating your own activations changes nothing
        assert not torch.allclose(base, other, atol=1e-6)  # a different donor does


def test_exterior_mask_excludes_edit_patch():
    ea = np.array([[10, 20, 10, 20]]); eb = np.array([[0, 0, 0, 0]])
    m = core.exterior_mask(64, ea, eb, halo=4)
    assert not m[0, 12, 12] and m[0, 40, 40] and m.shape == (1, 64, 65)


def test_serial_edits_reuse_matches_direct():
    """Cumulative edits with a growing union support stay exact."""
    for mode in ("same", "moving"):
        r = solver.serial_benchmark(64, 1, 2, 5, mode, seed=3)
        assert r["policies"]["reuse"]["pass_rate"] == 1.0
        assert r["policies"]["gmres"]["pass_rate"] == 1.0


def test_stream_function_reproduces_fv_fluxes():
    from src.redistribution import dual
    rng = np.random.default_rng(3)
    k = np.exp(rng.normal(0, 2.0, (32, 32)))[None]
    d = dual.solve_all(k)
    qx, qy = dual.curl(d["phi"] * d["Q"][:, None, None])
    scale = np.abs(d["qx"]).max()
    assert np.abs(qx - d["qx"]).max() / scale < 1e-9 and np.abs(qy - d["qy"]).max() / scale < 1e-7
    assert np.abs(np.diff(qx, axis=-1) + np.diff(qy, axis=-2)).max() / scale < 1e-12
