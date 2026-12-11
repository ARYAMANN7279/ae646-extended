"""Activation-swap interventions, controls, and physics scoring for Darcy surrogates (Step 2).

Supports both `FNO2d` (intervening after spectral block 1) and `UNet2d` (intervening
after decoder block 1 at 1/4 spatial resolution) for:
  - Forward activation swaps (edit -> base)
  - Reverse restoration (base -> edit)
  - Matched-location (shifted), random-subspace, and alternate-donor controls
"""
import math
import numpy as np
import torch


def make_input(k: torch.Tensor) -> torch.Tensor:
    """Build (B, H, W, 3) input channels = (log(kappa), x, y) on `k.device`."""
    b, h, w = k.shape
    ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=k.device, dtype=k.dtype)
    xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=k.device, dtype=k.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx = gx.unsqueeze(0).expand(b, -1, -1)
    gy = gy.unsqueeze(0).expand(b, -1, -1)
    return torch.stack([torch.log(k.clamp_min(1e-8)), gx, gy], dim=-1)


def torch_faces(u: torch.Tensor, k: torch.Tensor):
    """Exact two-point harmonic face fluxes (qx, qy) for the pressure-drop problem."""
    hx = 2.0 * k[:, :, 1:] * k[:, :, :-1] / (k[:, :, 1:] + k[:, :, :-1])
    hy = 2.0 * k[:, 1:, :] * k[:, :-1, :] / (k[:, 1:, :] + k[:, :-1, :])
    qx = torch.cat(
        [
            2.0 * k[:, :, :1] * (1.0 - u[:, :, :1]),
            hx * (u[:, :, :-1] - u[:, :, 1:]),
            2.0 * k[:, :, -1:] * u[:, :, -1:],
        ],
        dim=-1,
    )
    z = torch.zeros_like(u[:, :1, :])
    qy = torch.cat([z, hy * (u[:, :-1, :] - u[:, 1:, :]), z], dim=-2)
    return qx, qy


def flux_rel_loss(u_pred: torch.Tensor, u_true: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Per-sample relative L2 error of two-point face fluxes."""
    qpx, qpy = torch_faces(u_pred, k)
    qtx, qty = torch_faces(u_true, k)
    qp = torch.cat([qpx.flatten(1), qpy.flatten(1)], dim=1)
    qt = torch.cat([qtx.flatten(1), qty.flatten(1)], dim=1)
    return (qp - qt).norm(dim=1) / qt.norm(dim=1).clamp_min(1e-12)


def _scale_box(box, h_full: int, w_full: int, h_feat: int, w_feat: int):
    """Map a pixel-grid box (y0, y1, x0, x1) onto feature-map coordinates."""
    y0, y1, x0, x1 = [int(v) for v in box]
    if y1 <= y0 or x1 <= x0:
        return None
    sy, sx = h_feat / h_full, w_feat / w_full
    fy0 = max(0, int(math.floor(y0 * sy)))
    fy1 = min(h_feat, max(fy0 + 1, int(math.ceil(y1 * sy))))
    fx0 = max(0, int(math.floor(x0 * sx)))
    fx1 = min(w_feat, max(fx0 + 1, int(math.ceil(x1 * sx))))
    return fy0, fy1, fx0, fx1


def _build_donor_mix(feat_host: torch.Tensor, feat_donor: torch.Tensor,
                     boxes_list, mode: str, h_full: int, w_full: int) -> torch.Tensor:
    """Apply an activation transplant on `(B, C, Hf, Wf)` feature maps."""
    if mode == "none":
        return feat_host
    b, c, hf, wf = feat_host.shape
    out = feat_host.clone()
    gen = torch.Generator(device="cpu").manual_seed(12345)

    if mode == "random_subspace":
        # Random orthogonal rotation across channels
        q_mat, _ = torch.linalg.qr(torch.randn(c, c, generator=gen))
        q_mat = q_mat.to(device=feat_donor.device, dtype=feat_donor.dtype)
        donor_src = torch.einsum("cd,bdhw->bchw", q_mat, feat_donor)
    elif mode == "alternate_donor":
        donor_src = torch.roll(feat_donor, shifts=1, dims=0)
    else:
        donor_src = feat_donor

    for i in range(b):
        for box in boxes_list[i]:
            sbox = _scale_box(box, h_full, w_full, hf, wf)
            if sbox is None:
                continue
            fy0, fy1, fx0, fx1 = sbox
            if mode == "shifted_location":
                # Shift vertically away from the edit into an unedited region
                shift_y = hf // 2
                sy0 = (fy0 + shift_y) % hf
                sy1 = min(hf, sy0 + (fy1 - fy0))
                h_span = sy1 - sy0
                out[i, :, sy0:sy1, fx0:fx1] = donor_src[i, :, sy0:sy1, fx0:fx1] if h_span == (fy1 - fy0) else out[i, :, sy0:sy1, fx0:fx1]
            else:
                out[i, :, fy0:fy1, fx0:fx1] = donor_src[i, :, fy0:fy1, fx0:fx1]
    return out


def _forward_fno_with_hook(model, x_host: torch.Tensor, feat_donor: torch.Tensor = None,
                           boxes_list=None, mode: str = "none", layer_idx: int = 1):
    """Run `FNO2d` and return `(u, intermediate_feat_BCHW)` with optional intervention."""
    _, h, w, _ = x_host.shape
    z = model.fc0(x_host)
    captured = None
    for i in range(model.n_layers):
        z1 = model.spectral_convs[i](z)
        z2 = model.ws[i](z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        z = torch.nn.functional.gelu(model.norms[i](z1 + z2))
        if i == layer_idx:
            feat_bchw = z.permute(0, 3, 1, 2)
            if mode != "none" and feat_donor is not None:
                feat_bchw = _build_donor_mix(feat_bchw, feat_donor, boxes_list, mode, h, w)
                z = feat_bchw.permute(0, 2, 3, 1)
            captured = feat_bchw
    u = model.fc2(torch.nn.functional.gelu(model.fc1(z)))
    return u.squeeze(-1), captured


def _forward_unet_with_hook(model, x_host: torch.Tensor, feat_donor: torch.Tensor = None,
                            boxes_list=None, mode: str = "none", dec_idx: int = 1):
    """Run `UNet2d` and return `(u, intermediate_feat_BCHW)` with optional intervention."""
    _, h, w, _ = x_host.shape
    z = x_host.permute(0, 3, 1, 2)
    skips = []
    for enc in model.enc:
        z = enc(z)
        skips.append(z)
        z = torch.nn.functional.max_pool2d(z, 2)
    z = model.mid(z)
    captured = None
    for i, (up, dec) in enumerate(zip(model.up, model.dec)):
        z = up(z)
        z = dec(torch.cat([z, skips.pop()], dim=1))
        if i == dec_idx:
            if mode != "none" and feat_donor is not None:
                z = _build_donor_mix(z, feat_donor, boxes_list, mode, h, w)
            captured = z
    u = model.out(z).permute(0, 2, 3, 1)
    return u.squeeze(-1), captured


def forward_with_intervention(model, arch: str, x_host: torch.Tensor, x_donor: torch.Tensor = None,
                              boxes_list=None, mode: str = "none"):
    """Uniform forward wrapper for FNO and U-Net with optional activation swap."""
    fn = _forward_fno_with_hook if arch == "fno" else _forward_unet_with_hook
    if mode == "none" or x_donor is None:
        u, _ = fn(model, x_host, mode="none")
        return u
    _, donor_feat = fn(model, x_donor, mode="none")
    u_swap, _ = fn(model, x_host, feat_donor=donor_feat, boxes_list=boxes_list, mode=mode)
    return u_swap


def _exterior_mask(n: int, edit_a: np.ndarray, edit_b: np.ndarray, halo: int = 4) -> np.ndarray:
    """Boolean mask of shape `(M, N, N+1)` excluding the edit boxes + `halo` cells."""
    m = len(edit_a)
    mask = np.ones((m, n, n + 1), dtype=bool)
    for i in range(m):
        for box in (edit_a[i], edit_b[i]):
            y0, y1, x0, x1 = [int(v) for v in box]
            if y1 > y0 and x1 > x0:
                mask[
                    i,
                    max(0, y0 - halo) : min(n, y1 + halo),
                    max(0, x0 - halo) : min(n + 1, x1 + halo + 1),
                ] = False
    return mask


@torch.no_grad()
def evaluate_model(model, arch: str, data: dict, device: torch.device) -> dict:
    """Evaluate ordinary accuracy, forward swaps, reverse restoration, and controls."""
    model.eval()
    kb = torch.from_numpy(data["k_base"]).to(device)
    ke = torch.from_numpy(data["k_edit"]).to(device)
    ub = torch.from_numpy(data["u_base"]).to(device)
    ue = torch.from_numpy(data["u_edit"]).to(device)
    xb, xe = make_input(kb), make_input(ke)

    boxes_list = [[data["edit_a"][i], data["edit_b"][i]] for i in range(len(kb))]
    n = kb.shape[1]
    mid_x = n // 2
    ext_mask = torch.from_numpy(_exterior_mask(n, data["edit_a"], data["edit_b"])).to(device)

    # Ordinary predictions
    up_b = forward_with_intervention(model, arch, xb)
    up_e = forward_with_intervention(model, arch, xe)

    u_rel = ((up_b - ub).flatten(1).norm(dim=1) / ub.flatten(1).norm(dim=1)).mean().item()
    q_rel = flux_rel_loss(up_b, ub, kb).mean().item()

    qx_tb, _ = torch_faces(ub, kb)
    qx_te, _ = torch_faces(ue, ke)
    qx_pb, _ = torch_faces(up_b, kb)
    qx_pe, _ = torch_faces(up_e, ke)
    dqx_true = qx_te - qx_tb
    dqx_ord = qx_pe - qx_pb

    def _ext_score(dqx_pred: torch.Tensor, sign: float = 1.0) -> np.ndarray:
        target = sign * dqx_true
        diff = ((dqx_pred - target) * ext_mask).flatten(1).norm(dim=1)
        denom = (target * ext_mask).flatten(1).norm(dim=1).clamp_min(1e-12)
        return (1.0 - diff / denom).cpu().numpy()

    modes = {
        "forward_swap": (xb, xe, "patch_swap", 1.0, kb, qx_pb),
        "reverse_restore": (xe, xb, "patch_swap", -1.0, ke, qx_pe),
        "ctrl_shifted": (xb, xe, "shifted_location", 1.0, kb, qx_pb),
        "ctrl_random_subspace": (xb, xe, "random_subspace", 1.0, kb, qx_pb),
        "ctrl_alternate_donor": (xb, xe, "alternate_donor", 1.0, kb, qx_pb),
    }

    scores = {}
    for name, (xh, xd, mode, sign, kh, q_ref) in modes.items():
        u_sw = forward_with_intervention(model, arch, xh, xd, boxes_list=boxes_list, mode=mode)
        qx_sw, _ = torch_faces(u_sw, kh)
        scores[name] = _ext_score(qx_sw - q_ref, sign=sign)

    # Branch-flow evaluation on bypass pairs (unmatched & outlet_matched)
    fam = data["family"]
    ptype = data["pair_type"]
    t_rows = data["trunk_rows"]
    b_rows = data["bypass_rows"]

    branch_sign_ok, branch_mag_err = [], []
    swap_branch_sign_ok = []
    u_fswap = forward_with_intervention(model, arch, xb, xe, boxes_list=boxes_list, mode="patch_swap")
    qx_fswap, _ = torch_faces(u_fswap, kb)

    for i in range(len(kb)):
        if fam[i] != "bypass":
            continue
        t0, t1 = int(t_rows[i][0]), int(t_rows[i][1])
        b0, b1 = int(b_rows[i][0]), int(b_rows[i][1])
        q_out_true = qx_tb[i, :, -1].sum().item()

        dt_true = (qx_te[i, t0:t1, mid_x].sum() - qx_tb[i, t0:t1, mid_x].sum()).item() / q_out_true
        db_true = (qx_te[i, b0:b1, mid_x].sum() - qx_tb[i, b0:b1, mid_x].sum()).item() / q_out_true
        dt_ord = (qx_pe[i, t0:t1, mid_x].sum() - qx_pb[i, t0:t1, mid_x].sum()).item() / q_out_true
        db_ord = (qx_pe[i, b0:b1, mid_x].sum() - qx_pb[i, b0:b1, mid_x].sum()).item() / q_out_true

        dt_sw = (qx_fswap[i, t0:t1, mid_x].sum() - qx_pb[i, t0:t1, mid_x].sum()).item() / q_out_true
        db_sw = (qx_fswap[i, b0:b1, mid_x].sum() - qx_pb[i, b0:b1, mid_x].sum()).item() / q_out_true

        branch_sign_ok.append(float((dt_ord * dt_true > 0) and (db_ord * db_true > 0)))
        swap_branch_sign_ok.append(float((dt_sw * dt_true > 0) and (db_sw * db_true > 0)))
        mag_err = 0.5 * (
            abs(abs(dt_ord) - abs(dt_true)) / max(abs(dt_true), 1e-6)
            + abs(abs(db_ord) - abs(db_true)) / max(abs(db_true), 1e-6)
        )
        branch_mag_err.append(float(mag_err))

    # Aggregate by split
    out_mask = ptype == "outlet_matched"
    return {
        "u_rel_l2": float(u_rel),
        "flux_rel_l2": float(q_rel),
        "ordinary_ext_score": float(_ext_score(dqx_ord).mean()),
        "forward_swap_all": float(scores["forward_swap"].mean()),
        "forward_swap_matched": float(scores["forward_swap"][out_mask].mean()),
        "reverse_restore_all": float(scores["reverse_restore"].mean()),
        "reverse_restore_matched": float(scores["reverse_restore"][out_mask].mean()),
        "ctrl_shifted": float(scores["ctrl_shifted"].mean()),
        "ctrl_random_subspace": float(scores["ctrl_random_subspace"].mean()),
        "ctrl_alternate_donor": float(scores["ctrl_alternate_donor"].mean()),
        "bypass_ord_sign_acc": float(np.mean(branch_sign_ok)),
        "bypass_ord_mag_err": float(np.mean(branch_mag_err)),
        "bypass_swap_sign_acc": float(np.mean(swap_branch_sign_ok)),
    }
