"""Top-level Visuo-Tactile World Model (VT-WM) combining encoders, trunk, and decoders."""

from __future__ import annotations

import torch
import torch.nn as nn

from vtwm.config import WorldModelConfig
from vtwm.losses import (
    compute_contrastive_loss,
    compute_reconstruction_loss,
    compute_vtwm_loss,
)
from vtwm.models.decoders import MultiModalDecoders
from vtwm.models.encoders import MultiModalEncoders
from vtwm.models.trunk import build_trunk


class VisuoTactileWorldModel(nn.Module):
    """Continuous-latent visuo-tactile world model with MAE & InfoNCE pretraining."""

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoders = MultiModalEncoders(cfg.encoders)
        self.trunk = build_trunk(cfg.trunk)
        self.decoders = MultiModalDecoders(cfg.decoders)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, cfg.trunk.d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    @property
    def zero_tactile(self) -> bool:
        return self.cfg.tactile_mode == "no_tactile"

    def encode(
        self,
        batch: dict[str, torch.Tensor],
        zero_tactile: bool | None = None,
    ) -> torch.Tensor:
        """Encode observation batch into tokens of shape (B, T, 6, d_model)."""
        use_zero_tac = self.zero_tactile if zero_tactile is None else zero_tactile
        return self.encoders(
            rgb_third=batch["rgb_third"],
            rgb_wrist=batch["rgb_wrist"],
            depth=batch["depth"],
            proprio=batch["proprio"],
            tactile_left=batch["tactile_left_window"],
            tactile_right=batch["tactile_right_window"],
            zero_tactile=use_zero_tac,
        )

    def _slice_time(self, batch: dict[str, torch.Tensor], start: int, end: int | None = None) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "rgb_third": batch["rgb_third"][:, start:end],
            "rgb_wrist": batch["rgb_wrist"][:, start:end],
            "depth": batch["depth"][:, start:end],
            "proprio": batch["proprio"][:, start:end],
            "tactile": batch["tactile_30d"][:, start:end],
        }
        if "contact_label" in batch:
            out["contact_label"] = batch["contact_label"][:, start:end]
        return out

    def forward_pretrain(
        self,
        batch: dict[str, torch.Tensor],
        use_actions: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run VT-WM pretraining step (next-step reconstruction + MAE masking + InfoNCE)."""
        tokens = self.encode(batch)  # (B, T, 6, D)
        b, t, m, d = tokens.shape
        actions = batch.get("actions") if use_actions else None
        include_tactile = not self.zero_tactile

        # 1) Unmasked causal pass for next-step prediction (o_{t+1} from o_{1:t}, a_t).
        trunk_out = self.trunk(tokens, actions=actions)
        if t < 2:
            raise ValueError(f"Pretraining requires context length T >= 2, got T={t}.")

        preds_next = self.decoders(trunk_out[:, :-1])
        targets_next = self._slice_time(batch, start=1, end=None)
        loss_rec, rec_parts = compute_reconstruction_loss(
            preds_next,
            targets_next,
            self.cfg.loss,
            token_mask=None,
            include_tactile=include_tactile,
        )

        # 2) Contrastive loss between pooled visual and tactile streams (Eq. 4.3).
        if self.cfg.loss.lambda_contrast > 0 and include_tactile:
            z_vis = trunk_out[:, :, :3, :].mean(dim=(1, 2))
            z_tac = trunk_out[:, :, 4:6, :].mean(dim=(1, 2))
            loss_contrast = compute_contrastive_loss(
                z_vis, z_tac, temperature=self.cfg.loss.contrastive_temp
            )
        else:
            loss_contrast = loss_rec * 0.0

        # 3) Masked prediction pass (60% per-modality token masking, Section 4.3).
        if self.cfg.loss.lambda_mask > 0:
            mask_ratio = self.cfg.loss.mask_ratio
            token_mask = torch.rand(b, t, m, device=tokens.device) < mask_ratio
            # Guarantee at least one masked token per sample when ratio > 0.
            if mask_ratio > 0:
                empty_rows = ~token_mask.any(dim=(1, 2))
                if empty_rows.any():
                    token_mask[empty_rows, 0, 0] = True

            masked_tokens = torch.where(
                token_mask.unsqueeze(-1),
                self.mask_token.to(tokens.dtype).expand_as(tokens),
                tokens,
            )
            masked_out = self.trunk(masked_tokens, actions=None)
            preds_masked = self.decoders(masked_out)
            targets_curr = self._slice_time(batch, start=0, end=None)
            loss_mask, _ = compute_reconstruction_loss(
                preds_masked,
                targets_curr,
                self.cfg.loss,
                token_mask=token_mask,
                include_tactile=include_tactile,
            )
        else:
            loss_mask = loss_rec * 0.0

        return compute_vtwm_loss(loss_rec, loss_mask, loss_contrast, self.cfg.loss, rec_parts=rec_parts)

    def extract_representation(
        self,
        batch: dict[str, torch.Tensor],
        zero_tactile: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (z_bar, trunk_tokens) where z_bar is pooled (B, D) over modalities and time."""
        tokens = self.encode(batch, zero_tactile=zero_tactile)
        trunk_tokens = self.trunk(tokens, actions=None)
        z_bar = trunk_tokens.mean(dim=(1, 2))
        return z_bar, trunk_tokens

    @torch.no_grad()
    def predict_next_tactile(
        self,
        batch: dict[str, torch.Tensor],
        candidate_actions: torch.Tensor,
        zero_tactile: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized 1-step action-conditioned rollout for K candidate actions.

        Args:
            batch: observation context dict with batch dim B.
            candidate_actions: (B, K, action_dim) first-step action proposals.
        Returns:
            pred_tactile: (B, K, 30) predicted next-step tactile vector.
            pred_energy: (B, K) predicted tactile L2 energy ||o_hat_{t+1}^tac||_2.
        """
        tokens = self.encode(batch, zero_tactile=zero_tactile)  # (B, T, 6, D)
        b, t, m, d = tokens.shape
        k = candidate_actions.shape[1]

        # Repeat encoded context across K candidates so encoders only run once!
        tokens_bk = tokens.unsqueeze(1).expand(b, k, t, m, d).reshape(b * k, t, m, d)

        hist_actions = batch.get("actions")
        if hist_actions is not None and hist_actions.shape[1] == t:
            act_bk = hist_actions.unsqueeze(1).expand(b, k, t, -1).clone()
            act_bk[:, :, -1, :] = candidate_actions
            act_bk = act_bk.reshape(b * k, t, -1)
        else:
            act_bk = torch.zeros(
                b * k, t, self.cfg.trunk.action_dim, device=tokens.device, dtype=tokens.dtype
            )
            act_bk[:, -1, :] = candidate_actions.reshape(b * k, -1)

        trunk_out = self.trunk(tokens_bk, actions=act_bk)
        last_tac_l = trunk_out[:, -1, 4, :]
        last_tac_r = trunk_out[:, -1, 5, :]
        pred_tac, _ = self.decoders.decode_tactile_from_pair(last_tac_l, last_tac_r)
        pred_tac = pred_tac.reshape(b, k, -1)
        pred_energy = torch.linalg.norm(pred_tac, dim=-1)
        return pred_tac, pred_energy
