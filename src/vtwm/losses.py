"""VT-WM pretraining losses: reconstruction, masked prediction, and InfoNCE (Section 4.3)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vtwm.config import LossConfig


def _downsample_image(x: torch.Tensor, size: int) -> torch.Tensor:
    """Downsample (B, T, C, H, W) tensor to (B, T, C, size, size)."""
    b, t, c, h, w = x.shape
    if h == size and w == size:
        return x
    y = F.interpolate(
        x.reshape(b * t, c, h, w),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )
    return y.reshape(b, t, c, size, size)


def _masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute MSE optionally restricted to positions where boolean `mask` (B, T) is True."""
    diff = (pred - target) ** 2
    if mask is None:
        return diff.mean()
    if not mask.any():
        return pred.sum() * 0.0
    expand_shape = mask.shape + (1,) * (diff.ndim - mask.ndim)
    weights = mask.view(expand_shape).to(diff.dtype)
    denom = weights.sum() * (diff.numel() // mask.numel())
    return (diff * weights).sum() / denom.clamp(min=1.0)


def compute_reconstruction_loss(
    preds: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    cfg: LossConfig,
    token_mask: torch.Tensor | None = None,
    include_tactile: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute weighted per-modality reconstruction loss (Eq. 4.2).

    If `token_mask` (B, T, 6) is provided, loss is computed only on masked positions
    for each modality (MAE objective).
    """
    out_size = preds["rgb_third"].shape[-1]
    tgt_rgb3 = _downsample_image(targets["rgb_third"], out_size)
    tgt_rgbw = _downsample_image(targets["rgb_wrist"], out_size)
    tgt_depth = torch.log1p(_downsample_image(targets["depth"], out_size).clamp(min=0.0))
    tgt_proprio = targets["proprio"]
    tgt_tactile = targets["tactile"]

    m_rgb3 = token_mask[:, :, 0] if token_mask is not None else None
    m_rgbw = token_mask[:, :, 1] if token_mask is not None else None
    m_depth = token_mask[:, :, 2] if token_mask is not None else None
    m_prop = token_mask[:, :, 3] if token_mask is not None else None
    m_tac = (token_mask[:, :, 4] | token_mask[:, :, 5]) if token_mask is not None else None

    l_rgb3 = _masked_mse(preds["rgb_third"], tgt_rgb3, m_rgb3)
    l_rgbw = _masked_mse(preds["rgb_wrist"], tgt_rgbw, m_rgbw)
    l_depth = _masked_mse(preds["depth"], tgt_depth, m_depth)
    l_prop = _masked_mse(preds["proprio"], tgt_proprio, m_prop)

    total = (
        cfg.weight_rgb_third * l_rgb3
        + cfg.weight_rgb_wrist * l_rgbw
        + cfg.weight_depth * l_depth
        + cfg.weight_proprio * l_prop
    )
    parts: dict[str, torch.Tensor] = {
        "rgb_third": l_rgb3,
        "rgb_wrist": l_rgbw,
        "depth": l_depth,
        "proprio": l_prop,
    }

    if include_tactile:
        l_tac = _masked_mse(preds["tactile"], tgt_tactile, m_tac)
        total = total + cfg.weight_tactile * l_tac
        parts["tactile"] = l_tac

        if "contact_label" in targets and "contact_logits" in preds:
            logits = preds["contact_logits"]
            labels = targets["contact_label"].long()
            if m_tac is not None:
                if m_tac.any():
                    l_contact = F.cross_entropy(logits[m_tac], labels[m_tac])
                else:
                    l_contact = logits.sum() * 0.0
            else:
                l_contact = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            total = total + cfg.weight_contact * l_contact
            parts["contact"] = l_contact
    else:
        zero = total * 0.0
        parts["tactile"] = zero
        parts["contact"] = zero

    return total, parts


def compute_contrastive_loss(
    z_vis: torch.Tensor,
    z_tac: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric CPC-style InfoNCE loss aligning visual and tactile embeddings (Eq. 4.3)."""
    batch_size = z_vis.shape[0]
    if batch_size < 2:
        return (z_vis.sum() + z_tac.sum()) * 0.0
    v = F.normalize(z_vis.float(), dim=-1)
    t = F.normalize(z_tac.float(), dim=-1)
    logits = (v @ t.transpose(0, 1)) / temperature
    labels = torch.arange(batch_size, device=logits.device)
    loss_vt = F.cross_entropy(logits, labels)
    loss_tv = F.cross_entropy(logits.transpose(0, 1), labels)
    return 0.5 * (loss_vt + loss_tv)


def compute_vtwm_loss(
    loss_rec: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_contrast: torch.Tensor,
    cfg: LossConfig,
    rec_parts: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combine total VT-WM loss: lambda_rec * L_rec + lambda_mask * L_mask + lambda_contrast * L_contrast (Eq. 4.1)."""
    total = (
        cfg.lambda_rec * loss_rec
        + cfg.lambda_mask * loss_mask
        + cfg.lambda_contrast * loss_contrast
    )
    metrics: dict[str, torch.Tensor] = {
        "loss": total,
        "loss_rec": loss_rec,
        "loss_mask": loss_mask,
        "loss_contrast": loss_contrast,
    }
    if rec_parts:
        for k, v in rec_parts.items():
            metrics[f"rec_{k}"] = v
    return total, metrics
