"""Diffusion Policy head (1D conditional U-Net + DDPM/DDIM) and policy wrappers."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from vtwm.config import DiffusionPolicyConfig, EncoderConfig, RolloutFilterConfig, WorldModelConfig
from vtwm.models.encoders import ProprioEncoder, RGBEncoder
from vtwm.models.rollout_filter import ContactPhaseClassifier, FilterResult, InferenceRolloutFilter
from vtwm.models.world_model import VisuoTactileWorldModel


class SinusoidalTimestepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class FiLMResidualBlock1D(nn.Module):
    """1D temporal residual block with FiLM conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.cond_proj = nn.Linear(cond_dim, 2 * out_ch)
        self.residual_proj = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.mish(self.norm1(self.conv1(x)))
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = F.mish(self.norm2(self.conv2(h)))
        return h + self.residual_proj(x)


class ConditionalUNet1D(nn.Module):
    """Lightweight 1D temporal U-Net predicting diffusion noise over action chunks."""

    def __init__(
        self,
        action_dim: int = 7,
        dims: tuple[int, ...] = (128, 256, 512),
        cond_dim: int = 512,
        timestep_embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(timestep_embed_dim),
            nn.Linear(timestep_embed_dim, timestep_embed_dim * 2),
            nn.Mish(),
            nn.Linear(timestep_embed_dim * 2, timestep_embed_dim),
        )
        global_cond_dim = cond_dim + timestep_embed_dim

        d1, d2, d3 = dims
        self.down1 = FiLMResidualBlock1D(action_dim, d1, global_cond_dim)
        self.downsample1 = nn.Conv1d(d1, d1, kernel_size=3, stride=2, padding=1)
        self.down2 = FiLMResidualBlock1D(d1, d2, global_cond_dim)
        self.downsample2 = nn.Conv1d(d2, d2, kernel_size=3, stride=2, padding=1)

        self.mid = FiLMResidualBlock1D(d2, d3, global_cond_dim)

        self.upsample2 = nn.ConvTranspose1d(d3, d2, kernel_size=4, stride=2, padding=1)
        self.up2 = FiLMResidualBlock1D(d2 * 2, d2, global_cond_dim)
        self.upsample1 = nn.ConvTranspose1d(d2, d1, kernel_size=4, stride=2, padding=1)
        self.up1 = FiLMResidualBlock1D(d1 * 2, d1, global_cond_dim)

        self.final_conv = nn.Conv1d(d1, action_dim, kernel_size=1)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timesteps: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """noisy_actions: (B, H, A), timesteps: (B,), cond: (B, cond_dim) -> (B, H, A)."""
        t_emb = self.time_embed(timesteps)
        g_cond = torch.cat([cond, t_emb], dim=-1)

        x = noisy_actions.transpose(1, 2)  # (B, A, H)
        h_len = x.shape[-1]

        # Pad horizon to multiple of 4 for clean down/upsampling
        pad_len = (4 - (h_len % 4)) % 4
        if pad_len > 0:
            x = F.pad(x, (0, pad_len), mode="replicate")

        h1 = self.down1(x, g_cond)
        h2 = self.down2(self.downsample1(h1), g_cond)
        m = self.mid(self.downsample2(h2), g_cond)

        u2 = self.upsample2(m)
        if u2.shape[-1] != h2.shape[-1]:
            u2 = F.interpolate(u2, size=h2.shape[-1], mode="nearest")
        u2 = self.up2(torch.cat([u2, h2], dim=1), g_cond)

        u1 = self.upsample1(u2)
        if u1.shape[-1] != h1.shape[-1]:
            u1 = F.interpolate(u1, size=h1.shape[-1], mode="nearest")
        u1 = self.up1(torch.cat([u1, h1], dim=1), g_cond)

        out = self.final_conv(u1)[:, :, :h_len]
        return out.transpose(1, 2)


def _cosine_beta_schedule(num_steps: int, s: float = 0.008) -> torch.Tensor:
    steps = num_steps + 1
    x = torch.linspace(0, num_steps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / num_steps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-4, max=0.999).float()


class DiffusionPolicyHead(nn.Module):
    """DDPM epsilon-prediction training + DDIM 16-step inference (Table A.3)."""

    def __init__(self, cfg: DiffusionPolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = ConditionalUNet1D(
            action_dim=cfg.action_dim,
            dims=cfg.unet_dims,
            cond_dim=cfg.cond_dim,
            timestep_embed_dim=cfg.timestep_embed_dim,
        )
        betas = _cosine_beta_schedule(cfg.num_train_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def compute_loss(self, cond: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Standard DDPM epsilon-prediction MSE loss."""
        b = actions.shape[0]
        device = actions.device
        t = torch.randint(0, self.cfg.num_train_steps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(actions)

        sqrt_a = self.sqrt_alphas_cumprod[t].view(b, 1, 1).to(actions.dtype)
        sqrt_oma = self.sqrt_one_minus_alphas_cumprod[t].view(b, 1, 1).to(actions.dtype)
        noisy = sqrt_a * actions + sqrt_oma * noise
        pred_noise = self.net(noisy, t, cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        num_candidates: int = 1,
        num_inference_steps: int | None = None,
    ) -> torch.Tensor:
        """Generate action chunks using deterministic DDIM sampling.

        Returns:
            Tensor of shape (B, num_candidates, H, action_dim).
        """
        b = cond.shape[0]
        k = int(num_candidates)
        steps = num_inference_steps or self.cfg.num_inference_steps
        device = cond.device
        dtype = cond.dtype

        cond_exp = cond.unsqueeze(1).expand(b, k, -1).reshape(b * k, -1)
        x = torch.randn(b * k, self.cfg.action_horizon, self.cfg.action_dim, device=device, dtype=dtype)

        # Build evenly spaced DDIM timestep schedule descending from T-1 to 0
        step_indices = torch.linspace(
            self.cfg.num_train_steps - 1, 0, steps, device=device
        ).long()

        for i in range(steps):
            t_cur = int(step_indices[i].item())
            t_batch = torch.full((b * k,), t_cur, device=device, dtype=torch.long)
            eps = self.net(x, t_batch, cond_exp)

            alpha_bar = self.alphas_cumprod[t_cur].to(dtype)
            sqrt_ab = torch.sqrt(alpha_bar)
            sqrt_omab = torch.sqrt((1.0 - alpha_bar).clamp(min=0.0))
            x0_pred = ((x - sqrt_omab * eps) / sqrt_ab.clamp(min=1e-6)).clamp(-3.0, 3.0)

            if i < steps - 1:
                t_prev = int(step_indices[i + 1].item())
                alpha_bar_prev = self.alphas_cumprod[t_prev].to(dtype)
                x = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt((1.0 - alpha_bar_prev).clamp(min=0.0)) * eps
            else:
                x = x0_pred

        return x.reshape(b, k, self.cfg.action_horizon, self.cfg.action_dim)


class VTWMDPPolicy(nn.Module):
    """Downstream Diffusion Policy head + optional ContactPhaseClassifier on top of VT-WM."""

    def __init__(
        self,
        world_model: VisuoTactileWorldModel,
        policy_cfg: DiffusionPolicyConfig,
        filter_cfg: RolloutFilterConfig | None = None,
    ) -> None:
        super().__init__()
        self.world_model = world_model
        self.policy_cfg = policy_cfg
        self.head = DiffusionPolicyHead(policy_cfg)
        self.contact_classifier = ContactPhaseClassifier(d_model=policy_cfg.cond_dim)
        self.filter_cfg = filter_cfg or RolloutFilterConfig()
        self.rollout_filter = InferenceRolloutFilter(self.filter_cfg)

        if policy_cfg.policy_mode == "vtwm_frozen":
            for p in self.world_model.parameters():
                p.requires_grad = False
        elif policy_cfg.policy_mode == "vtwm_unfrozen":
            for p in self.world_model.parameters():
                p.requires_grad = True
        else:
            raise ValueError(
                f"VTWMDPPolicy supports 'vtwm_frozen' or 'vtwm_unfrozen', got {policy_cfg.policy_mode!r}"
            )

    def _encode_cond(
        self,
        batch: dict[str, torch.Tensor],
        zero_tactile: bool | None = None,
    ) -> torch.Tensor:
        if self.policy_cfg.policy_mode == "vtwm_frozen":
            with torch.no_grad():
                z_bar, _ = self.world_model.extract_representation(batch, zero_tactile=zero_tactile)
            return z_bar.detach()
        z_bar, _ = self.world_model.extract_representation(batch, zero_tactile=zero_tactile)
        return z_bar

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        target_actions: torch.Tensor,
        intended_contact: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        z_bar = self._encode_cond(batch)
        loss_diff = self.head.compute_loss(z_bar, target_actions)
        metrics: dict[str, torch.Tensor] = {"loss_diffusion": loss_diff}
        total = loss_diff

        if intended_contact is not None and self.policy_cfg.contact_loss_weight > 0:
            logits = self.contact_classifier(z_bar)
            loss_contact = F.cross_entropy(logits, intended_contact.long())
            total = total + self.policy_cfg.contact_loss_weight * loss_contact
            metrics["loss_intended_contact"] = loss_contact
        metrics["loss"] = total
        return total, metrics

    @torch.no_grad()
    def predict_action(
        self,
        obs_batch: dict[str, torch.Tensor],
        use_rollout_filter: bool = False,
        energy_threshold: float | None = None,
        zero_tactile: bool | None = None,
    ) -> tuple[torch.Tensor, FilterResult | None]:
        z_bar = self._encode_cond(obs_batch, zero_tactile=zero_tactile)
        if not use_rollout_filter:
            chunks = self.head.sample(z_bar, num_candidates=1)
            return chunks[:, 0], None

        chunks = self.head.sample(z_bar, num_candidates=self.filter_cfg.num_candidates)
        result = self.rollout_filter.select(
            world_model=self.world_model,
            contact_classifier=self.contact_classifier,
            obs_batch=obs_batch,
            z_bar=z_bar,
            candidate_chunks=chunks,
            energy_threshold=energy_threshold,
            zero_tactile=zero_tactile,
        )
        return result.selected_actions, result


class VisionOnlyBCPolicy(nn.Module):
    """Vision-only Diffusion Policy baseline for Scratch BC and R3M BC (Tables 5.1, 5.3)."""

    def __init__(
        self,
        encoder_cfg: EncoderConfig,
        policy_cfg: DiffusionPolicyConfig,
    ) -> None:
        super().__init__()
        self.policy_cfg = policy_cfg
        rgb_init = "scratch" if policy_cfg.policy_mode == "scratch_bc" else "r3m"
        self.rgb_third = RGBEncoder(
            d_model=encoder_cfg.d_model,
            init=rgb_init,
            r3m_checkpoint_path=encoder_cfg.r3m_checkpoint_path,
        )
        self.rgb_wrist = RGBEncoder(
            d_model=encoder_cfg.d_model,
            init=rgb_init,
            r3m_checkpoint_path=encoder_cfg.r3m_checkpoint_path,
        )
        self.proprio = ProprioEncoder(proprio_dim=encoder_cfg.proprio_dim, d_model=encoder_cfg.d_model)
        self.fuse = nn.Sequential(
            nn.Linear(encoder_cfg.d_model * 3, policy_cfg.cond_dim),
            nn.LayerNorm(policy_cfg.cond_dim),
            nn.GELU(),
        )
        self.head = DiffusionPolicyHead(policy_cfg)

    def _encode_cond(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        v3 = self.rgb_third(batch["rgb_third"]).mean(dim=1)
        vw = self.rgb_wrist(batch["rgb_wrist"]).mean(dim=1)
        pr = self.proprio(batch["proprio"]).mean(dim=1)
        return self.fuse(torch.cat([v3, vw, pr], dim=-1))

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        target_actions: torch.Tensor,
        intended_contact: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del intended_contact
        z = self._encode_cond(batch)
        loss_diff = self.head.compute_loss(z, target_actions)
        return loss_diff, {"loss": loss_diff, "loss_diffusion": loss_diff}

    @torch.no_grad()
    def predict_action(
        self,
        obs_batch: dict[str, torch.Tensor],
        use_rollout_filter: bool = False,
        energy_threshold: float | None = None,
        zero_tactile: bool | None = None,
    ) -> tuple[torch.Tensor, FilterResult | None]:
        del use_rollout_filter, energy_threshold, zero_tactile
        z = self._encode_cond(obs_batch)
        chunks = self.head.sample(z, num_candidates=1)
        return chunks[:, 0], None


def build_policy(
    wm_cfg: WorldModelConfig,
    policy_cfg: DiffusionPolicyConfig,
    filter_cfg: RolloutFilterConfig | None = None,
    world_model: VisuoTactileWorldModel | None = None,
) -> nn.Module:
    if policy_cfg.policy_mode in ("scratch_bc", "r3m_bc"):
        return VisionOnlyBCPolicy(wm_cfg.encoders, policy_cfg)
    wm = world_model if world_model is not None else VisuoTactileWorldModel(wm_cfg)
    return VTWMDPPolicy(wm, policy_cfg, filter_cfg=filter_cfg)
