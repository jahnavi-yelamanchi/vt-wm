"""Per-modality decoders for the Visuo-Tactile World Model (Table A.2)."""

from __future__ import annotations

import torch
import torch.nn as nn

from vtwm.config import DecoderConfig


class RGBDecoder(nn.Module):
    """4-layer transposed CNN, channels 256-128-64-3, outputting 112x112x3 (Table A.2)."""

    def __init__(self, d_model: int = 512, out_size: int = 112) -> None:
        super().__init__()
        if out_size != 112:
            raise ValueError(f"RGBDecoder supports out_size=112 per Table A.2, got {out_size}.")
        self.fc = nn.Linear(d_model, 256 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.GroupNorm(16, 256),
            nn.GELU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # 28x28
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 56x56
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),  # 112x112
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (..., d_model) -> (..., 3, 112, 112)."""
        leading = tokens.shape[:-1]
        x = self.fc(tokens).view(-1, 256, 7, 7)
        y = torch.sigmoid(self.deconv(x))
        return y.view(*leading, 3, 112, 112)


class DepthDecoder(nn.Module):
    """4-layer transposed CNN, channels 128-64-32-1, outputting 112x112x1 log-depth (Table A.2)."""

    def __init__(self, d_model: int = 512, out_size: int = 112) -> None:
        super().__init__()
        if out_size != 112:
            raise ValueError(f"DepthDecoder supports out_size=112 per Table A.2, got {out_size}.")
        self.fc = nn.Linear(d_model, 128 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 28x28
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 56x56
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),  # 112x112
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (..., d_model) -> (..., 1, 112, 112) log-depth."""
        leading = tokens.shape[:-1]
        x = self.fc(tokens).view(-1, 128, 7, 7)
        y = self.deconv(x)
        return y.view(*leading, 1, 112, 112)


class ProprioDecoder(nn.Module):
    """MLP [512 -> 256 -> 21] (Table A.2)."""

    def __init__(self, d_model: int = 512, proprio_dim: int = 21) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, proprio_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.net(tokens)


class TactileDecoder(nn.Module):
    """MLP [512 -> 128 -> 30] plus binary contact head [512 -> 64 -> 2] (Table A.2)."""

    def __init__(
        self,
        d_model: int = 512,
        tactile_out_dim: int = 30,
        contact_num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.signal_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, tactile_out_dim),
        )
        self.contact_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, contact_num_classes),
        )

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (tactile_30d, contact_logits)."""
        return self.signal_head(tokens), self.contact_head(tokens)


class MultiModalDecoders(nn.Module):
    """Bundles per-modality decoders operating on (B, T, 6, d_model) trunk outputs."""

    def __init__(self, cfg: DecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rgb_third = RGBDecoder(d_model=cfg.d_model, out_size=cfg.rgb_out_size)
        self.rgb_wrist = RGBDecoder(d_model=cfg.d_model, out_size=cfg.rgb_out_size)
        self.depth = DepthDecoder(d_model=cfg.d_model, out_size=cfg.depth_out_size)
        self.proprio = ProprioDecoder(d_model=cfg.d_model, proprio_dim=cfg.proprio_dim)
        self.tactile_fuse = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.tactile = TactileDecoder(
            d_model=cfg.d_model,
            tactile_out_dim=cfg.tactile_out_dim,
            contact_num_classes=cfg.contact_num_classes,
        )

    def decode_tactile_from_pair(
        self,
        tac_left_tok: torch.Tensor,
        tac_right_tok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.tactile_fuse(torch.cat([tac_left_tok, tac_right_tok], dim=-1))
        return self.tactile(fused)

    def forward(self, trunk_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Decode all modalities from trunk tokens (B, T, 6, D)."""
        rgb_third = self.rgb_third(trunk_tokens[:, :, 0, :])
        rgb_wrist = self.rgb_wrist(trunk_tokens[:, :, 1, :])
        depth = self.depth(trunk_tokens[:, :, 2, :])
        proprio = self.proprio(trunk_tokens[:, :, 3, :])
        tactile, contact_logits = self.decode_tactile_from_pair(
            trunk_tokens[:, :, 4, :],
            trunk_tokens[:, :, 5, :],
        )
        return {
            "rgb_third": rgb_third,
            "rgb_wrist": rgb_wrist,
            "depth": depth,
            "proprio": proprio,
            "tactile": tactile,
            "contact_logits": contact_logits,
        }
