"""Second rock dataset: the Egg model (Jansen et al. 2014, 4TU.ResearchData, doi 10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2),
100 channelised permeability realisations on a 60 x 60 x 7 grid with an egg-shaped active region.
Cuts one fully active square window of one layer from each of 64 realisations.
python -m src.redistribution.egg data/egg/raw data/egg/egg_crops.npz"""
import re, sys
from pathlib import Path
import numpy as np


def read_permx(path):
    txt = re.sub(r"--.*", "", Path(path).read_text(errors="replace"))
    body = txt.split("PERMX", 1)[1].split("/", 1)[0]
    vals = []
    for tok in body.split():
        if "*" in tok:
            c, v = tok.split("*"); vals += [float(v)] * int(c)
        else:
            vals.append(float(tok))
    assert len(vals) == 60 * 60 * 7, (path, len(vals))
    return np.array(vals).reshape(7, 60, 60)


def active_square(path):
    a = np.array([int(t) for t in re.sub(r"--.*", "", Path(path).read_text()).split("ACTNUM", 1)[1].split("/", 1)[0].split()
                  for t in ([t.split("*")[1]] * int(t.split("*")[0]) if "*" in t else [t])])
    m = a.reshape(7, 60, 60).all(0)
    for s in range(60, 0, -1):
        hits = [(y, x) for y in range(61 - s) for x in range(61 - s) if m[y:y + s, x:x + s].all()]
        if hits:
            y, x = hits[len(hits) // 2]
            return y, x, s


def main(root, out, n=128, count=64):
    root = next(Path(root).glob("*/Permeability_Realizations")).parent
    y, x, s = active_square(root / "Eclipse" / "ACTIVE.INC")
    idx = np.floor(np.arange(n) * s / n).astype(int)
    order = np.random.default_rng(0).permutation(100)[:count] + 1  # fixed choice of realisations
    crops = []
    for i, r in enumerate(order):
        w = read_permx(root / "Permeability_Realizations" / f"PERM{r}_ECL.INC")[i % 7, y:y + s, x:x + s]
        assert (w > 0).all()
        crops.append((w / w.max())[np.ix_(idx, idx)])
    np.savez_compressed(out, k=np.stack(crops).astype(np.float32), realisation=order, window=np.array([y, x, s]))
    print("window", (y, x, s), "crops", len(crops), "min k/kmax", float(np.min(crops)), "median ln-range", float(np.median([np.ptp(np.log(c)) for c in crops])))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
