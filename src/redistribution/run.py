"""Kaggle / local runner for the flow-redistribution study.
  python -m src.redistribution.run step2 --protocol id|ho_bent|ho_bypass|ho_straight --configs base|sup|all --out DIR [--epochs 100 --per-family 60 --seeds 0 1 2]
      trains pressure_only / static_flux / paired_response FNO and U-Net per seed and scores the locked test set. With
      --protocol id it also runs, per seed, the 256x256 zero-shot test and real-SPE10 transfer (raw and contrast-controlled).
  python -m src.redistribution.run solver --out DIR
      exact local reuse versus cached GMRES (CPU only).
Every result is stored per seed; nothing is averaged before saving."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from . import core, solver

FAMS = ("straight", "bent", "bypass")
PROTOCOLS = {"id": (FAMS, FAMS), "ho_bent": (("straight", "bypass"), ("bent",)), "ho_bypass": (("straight", "bent"), ("bypass",)),
             "ho_straight": (("bent", "bypass"), ("straight",))}


def _pair_counts(d):
    return {"n_pairs": int(len(d["family"])), "families": sorted(set(d["family"].tolist())), "n_matched": int((d["pair_type"] == "outlet_matched").sum())}


def step2(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ftr, fte = PROTOCOLS[a.protocol]
    t0 = time.time()
    tr = core.build_channel_split(128, a.per_family, 1001, ftr)
    va = core.build_channel_split(128, max(4, a.per_family // 4), 1002, ftr)
    te = core.build_channel_split(128, 12, 2026, fte)
    out = {"protocol": a.protocol, "epochs": a.epochs, "per_family": a.per_family, "train": _pair_counts(tr), "test": _pair_counts(te), "runs": {}}
    if a.protocol == "id" and not a.no_transfer:
        crops, src = core.load_spe10_crops(n_layers=36, n=128)
        n_ad = 12
        spe = {}
        for variant in ("raw", "cont"):
            cc = crops if variant == "raw" else {f: [core.contrast_controlled(k) for k in v] for f, v in crops.items()}
            spe[variant] = (core.build_spe10_pairs({f: cc[f][:n_ad] for f in cc}, 128), core.build_spe10_pairs({f: cc[f][n_ad:] for f in cc}, 128))
        te256 = core.build_channel_split(256, 6, 3030)
        out["spe10_source"] = src; out["spe10_n_adapt_test"] = [len(spe["raw"][0]["family"]), len(spe["raw"][1]["family"])]
    base = [("fno", "pressure_only", "none"), ("fno", "static_flux", "none"), ("fno", "paired_response", "none"),
            ("unet", "pressure_only", "dec1"), ("unet", "static_flux", "dec1"), ("unet", "paired_response", "dec1"), ("unet", "paired_response", "mid")]
    # controls: ordinary response loss without the swap term, and U-Nets whose loss has no swap term, swapped at the bottleneck
    sup = [("fno", "response", "none"), ("unet", "response", "mid"), ("unet", "static_flux", "mid"), ("unet", "pressure_only", "mid")]
    transfer = [("fno", "pressure_only", "none"), ("fno", "static_flux", "none"), ("fno", "response", "none"), ("fno", "paired_response", "none"),
                ("unet", "static_flux", "mid"), ("unet", "response", "mid"), ("unet", "paired_response", "mid")]
    configs = {"base": base, "sup": sup, "all": base + sup, "transfer": transfer}[a.configs]
    tag = a.protocol + ("" if a.configs == "base" else "_" + a.configs)
    if a.egg:  # second rock dataset: 24 windows to adapt on, 40 to test on
        assert a.protocol == "id"
        k = np.load(a.egg)["k"].astype(np.float64)
        egg_ad, egg_te = core.build_spe10_pairs({"egg": list(k[:24])}, 128), core.build_spe10_pairs({"egg": list(k[24:])}, 128)
        tag += "_egg"
    for arch, regime, tgt in configs:
        key = f"{arch}_{regime}" + (f"_{tgt}" if arch == "unet" else "")
        out["runs"][key] = []
        for s in a.seeds:
            t1 = time.time()
            m = core.train_model(arch, regime, s, tr, va, dev, epochs=a.epochs, unet_target=tgt)
            r = {"seed": s, "test": core.eval_suite(m, arch, te, dev, unet_target=tgt, tracer=True), "train_sec": round(time.time() - t1, 1)}
            if a.protocol == "id" and not a.no_transfer and regime == "paired_response" and (arch == "fno" or tgt == "mid"):
                r["res256"] = core.eval_suite(m, arch, te256, dev, unet_target=tgt)
                for variant, (ad, tst) in spe.items():
                    r[f"spe10_{variant}_zeroshot"] = core.eval_suite(m, arch, tst, dev, unet_target=tgt)
                    ma = core.train_model(arch, "paired_response", s, ad, tst, dev, epochs=20, bs=4, unet_target=tgt, init_state=m.state_dict(), lr=5e-4)
                    r[f"spe10_{variant}_adapted"] = core.eval_suite(ma, arch, tst, dev, unet_target=tgt)
            if a.egg:
                r["egg_zeroshot"] = core.eval_suite(m, arch, egg_te, dev, unet_target=tgt)
                if regime != "pressure_only":  # adapted with the same loss it was first trained with
                    ma = core.train_model(arch, regime, s, egg_ad, egg_te, dev, epochs=20, bs=4, unet_target=tgt, init_state=m.state_dict(), lr=5e-4)
                    r["egg_adapted"] = core.eval_suite(ma, arch, egg_te, dev, unet_target=tgt)
            out["runs"][key].append(r)
            print(key, s, {k: round(v, 3) for k, v in r["test"].items() if v == v}, flush=True)
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / f"step2_{tag}.json").write_text(json.dumps(out, indent=1))
    out["elapsed_sec"] = round(time.time() - t0, 1)
    (Path(a.out) / f"step2_{tag}.json").write_text(json.dumps(out, indent=1))


def run_solver(a):
    out = {"recurring": [], "stress": []}
    t0 = time.time()
    for n, np_ in ((128, 3), (192, 1)):
        out["recurring"].append(solver.benchmark(n, np_, 4, 256, "recurring", 11 + n))
        print("recurring", n, {p: v["ratio_vs_gmres"] for p, v in out["recurring"][-1]["policies"].items()}, flush=True)
    for n, np_ in ((128, 2), (192, 2)):
        out["stress"].append(solver.benchmark(n, np_, 2, 64, "stress", 21 + n))
        print("stress", n, {p: v["ratio_vs_gmres"] for p, v in out["stress"][-1]["policies"].items()}, flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "solver.json").write_text(json.dumps(out, indent=1))


def spe10_direct(a):
    """Train from scratch on multi-contrast SPE10 pairs and test on held-out blocks of layers (no synthetic pretraining).
    Three windows per layer. Split is by contiguous layer blocks so that neighbouring layers do not leak into the test set."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    layers = {"train": [*range(0, 24), *range(35, 66)], "val": [*range(24, 28), *range(66, 72)], "test": [*range(28, 35), *range(72, 85)]}
    if a.smoke:
        layers = {k: v[:2] for k, v in layers.items()}
    kx = core.load_spe10_kx()
    idx = np.floor(np.arange(128) * 60 / 128).astype(int)
    def pairs(zs):
        ks = []
        for z in zs:
            for y0 in (10, 80, 150):
                w = np.maximum(kx[z, y0:y0 + 60, :], 1e-3)[np.ix_(idx, idx)]
                ks.append(w / w.max())
        return core.build_spe10_pairs({"spe10": ks}, 128)
    tr, va, te = (pairs(layers[k]) for k in ("train", "val", "test"))
    kt = torch.from_numpy(te["k_base"])
    lin = (1 - (torch.arange(128) + 0.5) / 128).expand_as(kt)
    out = {"layers": layers, "epochs": a.epochs, "train": _pair_counts(tr), "test": _pair_counts(te),
           "decades_median": float(np.median(-np.log10(te["k_base"].min((1, 2))))),
           "linear_pressure_flux_rel": float(core.flux_rel(lin, torch.from_numpy(te["u_base"]), kt).mean()), "runs": {}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for regime in ("pressure_only", "static_flux", "response", "paired_response"):
        key = f"{a.arch}_{regime}" + ("_mid" if a.arch == "unet" else "")
        out["runs"][key] = []
        for sd in a.seeds:
            t1 = time.time()
            m = core.train_model(a.arch, regime, sd, tr, va, dev, epochs=a.epochs, unet_target="mid")
            r = {"seed": sd, "test": core.eval_suite(m, a.arch, te, dev, unet_target="mid"), "train_sec": round(time.time() - t1, 1)}
            out["runs"][key].append(r)
            print(key, sd, {k: round(v, 3) for k, v in r["test"].items() if v == v}, flush=True)
            out["elapsed_sec"] = round(time.time() - t0, 1)
            (Path(a.out) / f"spe10_direct_{a.arch}.json").write_text(json.dumps(out, indent=1))


def run_stream_length(a):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out = {"rows": []}
    for n, np_ in ((128, 3), (192, 1)):
        out["rows"].append(solver.stream_length(n, np_, 2000, 41 + n))
        (Path(a.out) / "solver_stream_length.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out["rows"][-1], indent=1), flush=True)


def run_serial(a):
    """Step-by-step edits: every edit is applied on top of the earlier ones. Chains stop at 16 steps (128^2) and 8 (192^2);
    the union-support cache of exact reuse grows with every new location."""
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out = {"rows": []}
    for n, np_, steps in ((128, 3, (4, 8, 16)), (192, 1, (4, 8))):
        for st in steps:
            for mode in ("same", "moving"):
                r = solver.serial_benchmark(n, np_, 4, st, mode, 31 + n + st)
                out["rows"].append(r)
                (Path(a.out) / "solver_serial.json").write_text(json.dumps(out, indent=1))
                print(n, mode, st, "reuse/gmres", r["reuse_over_gmres"], "pass", r["policies"]["reuse"]["pass_rate"],
                      r["policies"]["gmres"]["pass_rate"], "cells", r["final_support_cells_median"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("step2"); p.add_argument("--protocol", choices=list(PROTOCOLS), default="id"); p.add_argument("--configs", choices=["base", "sup", "all", "transfer"], default="base"); p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--per-family", type=int, default=60); p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--no-transfer", action="store_true")
    p.add_argument("--egg", help="egg_crops.npz from src.redistribution.egg")
    p.set_defaults(f=step2)
    p = sub.add_parser("solver"); p.add_argument("--out", required=True); p.set_defaults(f=run_solver)
    p = sub.add_parser("serial"); p.add_argument("--out", required=True); p.set_defaults(f=run_serial)
    p = sub.add_parser("spe10"); p.add_argument("--arch", choices=["fno", "unet"], required=True); p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=100); p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); p.add_argument("--smoke", action="store_true")
    p.set_defaults(f=spe10_direct)
    p = sub.add_parser("stream"); p.add_argument("--out", required=True); p.set_defaults(f=run_stream_length)
    a = ap.parse_args(); a.f(a)
