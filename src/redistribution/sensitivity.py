"""How does a small error in the predicted field become a flux error, and how does that depend on contrast?

No learning: take exact finite-volume solutions on SPE10 test windows, add a smooth random perturbation of prescribed
relative L2 size eps to (a) the pressure u, or (b) the normalised stream function phi = psi / Q, and measure the relative
face-flux error that results. Perturbations vanish on the boundaries where each field is prescribed (inlet/outlet for u,
walls for phi), so boundary data stay exact. The stream-function flux is built with the exact total flow Q; for a
like-for-like comparison the perturbed pressure flux is also reported after rescaling to the exact Q (pressure_trueQ). Contrast is varied with k -> (k / k_max)**alpha, as in dual.py.
  python -m src.redistribution.sensitivity --out results/redistribution/verified/sensitivity.json
"""
import argparse, json
from pathlib import Path
import numpy as np

from . import core
from .dual import psi_from_qx, curl


def smooth_noise(shape, rng, cutoff=8):
    """Random field with only the lowest `cutoff` Fourier modes in each direction (smooth on the grid scale)."""
    h, w = shape
    F = np.zeros((h, w), complex)
    F[:cutoff, :cutoff] = rng.normal(size=(cutoff, cutoff)) + 1j * rng.normal(size=(cutoff, cutoff))
    return np.real(np.fft.ifft2(F))


def windows(alpha):
    kx = core.load_spe10_kx()
    test = [*range(28, 35), *range(72, 85)]                       # original test layers of dual.py
    n = 128; idx = np.floor(np.arange(n) * 60 / n).astype(int)
    return [((np.maximum(kx[z, y0:y0 + 60, :], 1e-3)[np.ix_(idx, idx)]) / np.maximum(kx[z, y0:y0 + 60, :], 1e-3).max()) ** alpha
            for z in test for y0 in (10, 80, 150)]


def flux_err(qx, qy, tx, ty):
    p = np.concatenate([qx.ravel(), qy.ravel()]); t = np.concatenate([tx.ravel(), ty.ravel()])
    return np.linalg.norm(p - t) / np.linalg.norm(t)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()
    eps_list = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    out = {"eps": eps_list, "alpha": {}, "note": "median over 60 SPE10 test windows and draws of the relative face-flux error"}
    for alpha in (0.25, 0.5, 1.0):
        rng = np.random.default_rng(0)
        E = {"pressure": {e: [] for e in eps_list}, "pressure_trueQ": {e: [] for e in eps_list}, "stream": {e: [] for e in eps_list}}
        dec = []
        for k in windows(alpha):
            dec.append(float(np.log10(k.max() / k.min())))
            u = core.fv_solve(k); qx, qy = core.np_faces(u, k)
            psi = psi_from_qx(qx); Q = psi[-1].mean(); phi = psi / Q
            n = k.shape[0]
            xc = (np.arange(n) + 0.5) / n; bu = (xc * (1 - xc))[None, :]          # zero at inlet/outlet (u prescribed)
            yn = np.arange(n + 1) / n; bp = (yn * (1 - yn))[:, None]               # zero on walls (phi prescribed)
            for _ in range(a.draws):
                nu = smooth_noise(u.shape, rng) * bu; nu /= np.linalg.norm(nu)
                npf = smooth_noise(phi.shape, rng) * bp; npf /= np.linalg.norm(npf)
                for e in eps_list:
                    up = u + e * np.linalg.norm(u) * nu
                    px, py = core.np_faces(up, k); E["pressure"][e].append(flux_err(px, py, qx, qy))
                    s_ = Q / px[:, -1].sum()                              # same field rescaled to the exact total flow,
                    E["pressure_trueQ"][e].append(flux_err(px * s_, py * s_, qx, qy))   # as the stream case uses exact Q
                    pp = phi + e * np.linalg.norm(phi) * npf
                    E["stream"][e].append(flux_err(*curl(pp * Q), qx, qy))
        out["alpha"][str(alpha)] = {"decades_median": float(np.median(dec)),
                                    **{f: [float(np.median(E[f][e])) for e in eps_list] for f in E}}
        print(alpha, out["alpha"][str(alpha)], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
