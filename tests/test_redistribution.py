"""Correctness tests for the solver and the stream-function output. Run: python -m pytest tests -q   (CPU, about 1 minute)"""
import os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from src import drop
from src.redistribution import core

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


def test_stream_function_reproduces_fv_fluxes():
    from src.redistribution import dual
    rng = np.random.default_rng(3)
    k = np.exp(rng.normal(0, 2.0, (32, 32)))[None]
    d = dual.solve_all(k)
    qx, qy = dual.curl(d["phi"] * d["Q"][:, None, None])
    scale = np.abs(d["qx"]).max()
    assert np.abs(qx - d["qx"]).max() / scale < 1e-9 and np.abs(qy - d["qy"]).max() / scale < 1e-7
    assert np.abs(np.diff(qx, axis=-1) + np.diff(qy, axis=-2)).max() / scale < 1e-12
