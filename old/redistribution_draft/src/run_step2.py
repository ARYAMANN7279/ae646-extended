"""Step 2 runner: compare pressure-only, static-flux, and paired-response training
across FNO and U-Net with 3 seeds on the locked redistribution benchmark.

Usage:
  python src/run_step2.py
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.interventions import (
    _exterior_mask,
    evaluate_model,
    flux_rel_loss,
    forward_with_intervention,
    make_input,
    torch_faces,
)
from src.models import FNO2d
from src.stage4_models import UNet2d

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "redistribution"
OUT_JSON = ROOT / "results" / "redistribution" / "step2_internal_signals.json"


def _load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _make_model(arch: str, device: torch.device) -> torch.nn.Module:
    if arch == "fno":
        return FNO2d(input_channels=3, output_channels=1, width=24, modes=10, n_layers=3).to(device)
    if arch == "unet":
        return UNet2d(input_channels=3, output_channels=1, base=16, levels=4).to(device)
    raise ValueError(arch)


def _rel_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()


def train_and_eval_one(arch: str, regime: str, seed: int, tr: dict, va: dict, te: dict,
                       device: torch.device, epochs: int = 35, batch_size: int = 8) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _make_model(arch, device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(tr["k_base"])
    kb_all = torch.from_numpy(tr["k_base"]).to(device)
    ke_all = torch.from_numpy(tr["k_edit"]).to(device)
    ub_all = torch.from_numpy(tr["u_base"]).to(device)
    ue_all = torch.from_numpy(tr["u_edit"]).to(device)
    mask_all = torch.from_numpy(_exterior_mask(kb_all.shape[1], tr["edit_a"], tr["edit_b"])).to(device)

    kb_val = torch.from_numpy(va["k_base"]).to(device)
    ub_val = torch.from_numpy(va["u_base"]).to(device)
    xb_val = make_input(kb_val)

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            kb, ke = kb_all[idx], ke_all[idx]
            ub, ue = ub_all[idx], ue_all[idx]
            xb, xe = make_input(kb), make_input(ke)

            up_b = model(xb).squeeze(-1)
            up_e = model(xe).squeeze(-1)

            loss = 0.5 * (_rel_l2(up_b, ub) + _rel_l2(up_e, ue))
            if regime in ("static_flux", "paired_response"):
                loss = loss + 0.5 * (flux_rel_loss(up_b, ub, kb).mean() + flux_rel_loss(up_e, ue, ke).mean())

            if regime == "paired_response":
                qx_tb, _ = torch_faces(ub, kb)
                qx_te, _ = torch_faces(ue, ke)
                qx_pb, _ = torch_faces(up_b, kb)
                qx_pe, _ = torch_faces(up_e, ke)
                dqx_true = qx_te - qx_tb
                dqx_ord = qx_pe - qx_pb
                diff_loss = (
                    (dqx_ord - dqx_true).flatten(1).norm(dim=1)
                    / dqx_true.flatten(1).norm(dim=1).clamp_min(1e-12)
                ).mean()

                idx_np = idx.cpu().numpy()
                boxes = [[tr["edit_a"][i], tr["edit_b"][i]] for i in idx_np]
                u_sw = forward_with_intervention(model, arch, xb, xe, boxes_list=boxes, mode="patch_swap")
                qx_sw, _ = torch_faces(u_sw, kb)
                m = mask_all[idx]
                dqx_sw = (qx_sw - qx_pb) * m
                dqx_tgt = dqx_true * m
                swap_loss = (
                    (dqx_sw - dqx_tgt).flatten(1).norm(dim=1)
                    / dqx_tgt.flatten(1).norm(dim=1).clamp_min(1e-12)
                ).mean()
                loss = loss + 0.5 * diff_loss + 0.25 * swap_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        model.eval()
        with torch.no_grad():
            vp = model(xb_val).squeeze(-1)
            val_score = _rel_l2(vp, ub_val).item()
            if regime != "pressure_only":
                val_score += flux_rel_loss(vp, ub_val, kb_val).mean().item()
        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    metrics = evaluate_model(model, arch, te, device)
    metrics["train_sec"] = round(time.time() - t0, 1)
    metrics["arch"] = arch
    metrics["regime"] = regime
    metrics["seed"] = seed
    return metrics


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    tr = _load_npz(DATA_DIR / "train.npz")
    va = _load_npz(DATA_DIR / "val.npz")
    te = _load_npz(DATA_DIR / "test_locked.npz")

    runs = []
    summary = {}
    for arch in ("fno", "unet"):
        for regime in ("pressure_only", "static_flux", "paired_response"):
            group = []
            for seed in (0, 1, 2):
                res = train_and_eval_one(arch, regime, seed, tr, va, te, device)
                runs.append(res)
                group.append(res)
                print(
                    f"[{arch:4s} | {regime:15s} | s={seed}] "
                    f"u={res['u_rel_l2']:.4f} q={res['flux_rel_l2']:.4f} "
                    f"fwd={res['forward_swap_all']:+.3f} (match={res['forward_swap_matched']:+.3f}) "
                    f"rev={res['reverse_restore_all']:+.3f} "
                    f"ctrls=({res['ctrl_shifted']:+.3f},{res['ctrl_random_subspace']:+.3f},{res['ctrl_alternate_donor']:+.3f}) "
                    f"sign_acc={res['bypass_ord_sign_acc']:.2f}/{res['bypass_swap_sign_acc']:.2f} "
                    f"({res['train_sec']}s)"
                )

            keys = [k for k in group[0] if isinstance(group[0][k], float) and k != "train_sec"]
            summary[f"{arch}_{regime}"] = {
                k: {
                    "mean": round(float(np.mean([g[k] for g in group])), 4),
                    "std": round(float(np.std([g[k] for g in group])), 4),
                }
                for k in keys
            }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    print(f"\nSaved Step 2 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
