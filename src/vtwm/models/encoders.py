"""Per-modality encoders for the Visuo-Tactile World Model (Table 4.1 & Table A.1)."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from vtwm.config import EncoderConfig

logger = logging.getLogger(__name__)


def _try_load_r3m_resnet18(model: nn.Module, checkpoint_path: str | None) -> bool:
    """Attempt to load an R3M ResNet-18 checkpoint into `model` (trunk weights only)."""
    candidate_paths: list[Path] = []
    if checkpoint_path:
        candidate_paths.append(Path(checkpoint_path))
    candidate_paths.append(Path.home() / ".r3m" / "r3m_18" / "model.pt")
    candidate_paths.append(Path.home() / ".cache" / "r3m" / "r3m_18" / "model.pt")

    for path in candidate_paths:
        if path.is_file():
            state = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "r3m" in state:
                state = state["r3m"]
            cleaned: dict[str, torch.Tensor] = {}
            for k, v in state.items():
                key = k
                for prefix in ("module.convnet.", "convnet.", "module."):
                    if key.startswith(prefix):
                        key = key[len(prefix) :]
                cleaned[key] = v
            missing, unexpected = model.load_state_dict(cleaned, strict=False)
            logger.info(
                "Loaded R3M ResNet-18 weights from %s (missing=%d, unexpected=%d)",
                path,
                len(missing),
                len(unexpected),
            )
            return True

    # Try the `r3m` python package if installed.
    try:
        from r3m import load_r3m  # type: ignore[import-not-found]

        r3m_model = load_r3m("resnet18")
        convnet = r3m_model.module.convnet if hasattr(r3m_model, "module") else r3m_model.convnet
        model.load_state_dict(convnet.state_dict(), strict=False)
        logger.info("Loaded R3M ResNet-18 weights via r3m package.")
        return True
    except Exception:
        return False


class RGBEncoder(nn.Module):
    """ResNet-18 visual encoder + MLP [512 -> 512] (Table A.1)."""

    def __init__(
        self,
        d_model: int = 512,
        init: str = "r3m",
        r3m_checkpoint_path: str | None = None,
    ) -> None:
        super().__init__()
        self.init_mode = init.lower()
        if self.init_mode == "imagenet":
            try:
                backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
            except Exception as exc:
                logger.warning("Falling back to random ResNet-18 init (ImageNet download failed): %s", exc)
                backbone = resnet18(weights=None)
        elif self.init_mode == "r3m":
            backbone = resnet18(weights=None)
            loaded = _try_load_r3m_resnet18(backbone, r3m_checkpoint_path)
            if not loaded:
                logger.warning(
                    "R3M checkpoint not found locally and `r3m` package unavailable; "
                    "trying ImageNet ResNet-18 fallback (set r3m_checkpoint_path to load exact R3M weights)."
                )
                try:
                    backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
                except Exception as exc:
                    logger.warning("ImageNet download unavailable offline (%s); using random ResNet-18 init.", exc)
                    backbone = resnet18(weights=None)
        elif self.init_mode == "scratch":
            backbone = resnet18(weights=None)
        else:
            raise ValueError(f"Unsupported RGB init mode: {init!r} (expected 'r3m', 'imagenet', or 'scratch').")

        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Linear(512, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode RGB images of shape (B, T, 3, H, W) -> (B, T, d_model)."""
        b, t, c, h, w = x.shape
        x_flat = x.reshape(b * t, c, h, w).to(dtype=self.mean.dtype)
        x_norm = (x_flat - self.mean) / self.std
        feats = self.backbone(x_norm)
        out = self.proj(feats)
        return out.reshape(b, t, -1)


class DepthEncoder(nn.Module):
    """4-conv CNN -> 64-D -> MLP [64 -> 512] (Table A.1)."""

    def __init__(self, d_model: int = 512) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Linear(64, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode depth maps of shape (B, T, 1, H, W) -> (B, T, d_model)."""
        b, t, c, h, w = x.shape
        x_flat = torch.log1p(x.reshape(b * t, c, h, w).clamp(min=0.0))
        feats = self.cnn(x_flat).flatten(1)
        out = self.proj(feats)
        return out.reshape(b, t, -1)


class ProprioEncoder(nn.Module):
    """2-layer MLP [21 -> 256 -> 512] (Table A.1)."""

    def __init__(self, proprio_dim: int = 21, d_model: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(proprio_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode proprioception of shape (B, T, proprio_dim) -> (B, T, d_model)."""
        return self.net(x)


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution with left-only padding."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ChannelLayerNorm1d(nn.Module):
    """Per-timestep LayerNorm across channels for (N, C, L) preserving strict causality."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class TactileEncoder(nn.Module):
    """1D causal CNN (kernel 5, channels 32-64-128) -> MLP [256 -> 512] (Table A.1)."""

    def __init__(
        self,
        in_dim: int = 15,
        d_model: int = 512,
        kernel_size: int = 5,
        channels: tuple[int, ...] = (32, 64, 128),
    ) -> None:
        super().__init__()
        if len(channels) != 3:
            raise ValueError(f"Expected 3 tactile conv channels, got {channels}")
        c1, c2, c3 = channels
        self.conv1 = CausalConv1d(in_dim, c1, kernel_size=kernel_size)
        self.norm1 = ChannelLayerNorm1d(c1)
        self.conv2 = CausalConv1d(c1, c2, kernel_size=kernel_size)
        self.norm2 = ChannelLayerNorm1d(c2)
        self.conv3 = CausalConv1d(c2, c3, kernel_size=kernel_size)
        self.norm3 = ChannelLayerNorm1d(c3)
        self.act = nn.GELU()
        # Concatenate final causal timestep (c3) + temporal mean pool (c3) -> 256-D
        self.proj = nn.Sequential(
            nn.Linear(2 * c3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Apply strictly causal conv stack over (N, C, L) -> (N, 128, L)."""
        h = self.act(self.norm1(self.conv1(x)))
        h = self.act(self.norm2(self.conv2(h)))
        h = self.act(self.norm3(self.conv3(h)))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode raw 100 Hz tactile windows of shape (B, T, L, 15) -> (B, T, d_model)."""
        b, t, hist_len, fdim = x.shape
        x_flat = x.reshape(b * t, hist_len, fdim).transpose(1, 2).contiguous()  # (B*T, 15, L)
        h = self.forward_sequence(x_flat)  # (B*T, 128, L)
        last = h[:, :, -1]
        mean = h.mean(dim=-1)
        feat = torch.cat([last, mean], dim=-1)  # (B*T, 256)
        out = self.proj(feat)
        return out.reshape(b, t, -1)


class MultiModalEncoders(nn.Module):
    """Bundles all six per-modality encoders producing (B, T, 6, d_model) tokens."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rgb_third = RGBEncoder(
            d_model=cfg.d_model,
            init=cfg.rgb_init,
            r3m_checkpoint_path=cfg.r3m_checkpoint_path,
        )
        if cfg.share_rgb_encoders:
            self.rgb_wrist = self.rgb_third
        else:
            self.rgb_wrist = RGBEncoder(
                d_model=cfg.d_model,
                init=cfg.rgb_init,
                r3m_checkpoint_path=cfg.r3m_checkpoint_path,
            )
        self.depth = DepthEncoder(d_model=cfg.d_model)
        self.proprio = ProprioEncoder(proprio_dim=cfg.proprio_dim, d_model=cfg.d_model)
        self.tactile_left = TactileEncoder(
            in_dim=cfg.tactile_dim_per_finger,
            d_model=cfg.d_model,
            kernel_size=cfg.tactile_kernel_size,
            channels=cfg.tactile_channels,
        )
        if cfg.share_tactile_encoders:
            self.tactile_right = self.tactile_left
        else:
            self.tactile_right = TactileEncoder(
                in_dim=cfg.tactile_dim_per_finger,
                d_model=cfg.d_model,
                kernel_size=cfg.tactile_kernel_size,
                channels=cfg.tactile_channels,
            )

    def forward(
        self,
        rgb_third: torch.Tensor,
        rgb_wrist: torch.Tensor,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        tactile_left: torch.Tensor,
        tactile_right: torch.Tensor,
        zero_tactile: bool = False,
    ) -> torch.Tensor:
        """Return modality token tensor of shape (B, T, 6, d_model)."""
        tok_rgb3 = self.rgb_third(rgb_third)
        tok_rgbw = self.rgb_wrist(rgb_wrist)
        tok_depth = self.depth(depth)
        tok_prop = self.proprio(proprio)

        if zero_tactile:
            z = torch.zeros_like(tok_prop)
            tok_tacl = z
            tok_tacr = z
        else:
            tok_tacl = self.tactile_left(tactile_left)
            tok_tacr = self.tactile_right(tactile_right)

        return torch.stack(
            [tok_rgb3, tok_rgbw, tok_depth, tok_prop, tok_tacl, tok_tacr],
            dim=2,
        )
