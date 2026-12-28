"""Temporal trunks for VT-WM: block-causal Transformer (6L/12L) and Mamba-12L (Table 5.8)."""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from vtwm.config import TrunkConfig

logger = logging.getLogger(__name__)


def _build_sinusoidal_pos_embed(seq_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def build_block_causal_mask(
    num_timesteps: int,
    num_modalities: int,
    device: torch.device,
) -> torch.Tensor:
    """Boolean mask of shape (T*M, T*M) where True indicates a disallowed attention edge.

    Token (t, m) may attend to all (t', m') with t' <= t, strictly blocking t' > t.
    """
    t_idx = torch.arange(num_timesteps, device=device).repeat_interleave(num_modalities)
    # Disallow when key timestep > query timestep
    mask = t_idx.unsqueeze(0) > t_idx.unsqueeze(1)
    return mask


class PreNormTransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block with GELU MLP and causal self-attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden_dim = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class TactileVisualCrossAttention(nn.Module):
    """Cross-attention querying the visual stream with tactile-derived queries (Section 3.2)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T, 6, D). Visual = [0, 1, 2], tactile = [4, 5]."""
        b, t, m, d = tokens.shape
        if m < 6:
            return tokens
        vis = tokens[:, :, :3, :].reshape(b * t, 3, d)
        tac = tokens[:, :, 4:6, :].reshape(b * t, 2, d)
        q = self.norm_q(tac)
        kv = self.norm_kv(vis)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        updated_tac = (tac + self.drop(out)).reshape(b, t, 2, d)
        result = tokens.clone()
        result[:, :, 4:6, :] = updated_tac
        return result


class _TrunkEmbeddingMixin(nn.Module):
    """Shared modality embeddings, temporal positional embeddings, and action conditioning."""

    def __init__(self, cfg: TrunkConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.context_len = cfg.context_len
        self.num_modalities = cfg.num_modalities
        self.modality_embed = nn.Parameter(torch.zeros(1, 1, cfg.num_modalities, cfg.d_model))
        nn.init.trunc_normal_(self.modality_embed, std=0.02)

        if cfg.pos_embed_type == "learned":
            self.time_embed = nn.Parameter(torch.zeros(1, cfg.context_len, 1, cfg.d_model))
            nn.init.trunc_normal_(self.time_embed, std=0.02)
            self.register_buffer("_sin_pos", None, persistent=False)
        elif cfg.pos_embed_type == "sinusoidal":
            sin = _build_sinusoidal_pos_embed(cfg.context_len, cfg.d_model).view(1, cfg.context_len, 1, cfg.d_model)
            self.register_buffer("_sin_pos", sin, persistent=False)
            self.time_embed = None
        else:
            raise ValueError(f"Unknown pos_embed_type: {cfg.pos_embed_type!r}")

        # Zero-initialized action projection so action-free and action-conditioned passes share weights smoothly.
        self.action_proj = nn.Linear(cfg.action_dim, cfg.d_model)
        nn.init.zeros_(self.action_proj.weight)
        nn.init.zeros_(self.action_proj.bias)

    def _add_embeddings(
        self,
        tokens: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, m, d = tokens.shape
        if t > self.context_len:
            raise ValueError(f"Input sequence length {t} exceeds configured context_len {self.context_len}.")
        if m != self.num_modalities:
            raise ValueError(f"Expected {self.num_modalities} modalities, got {m}.")

        pos = self.time_embed[:, :t] if self.time_embed is not None else self._sin_pos[:, :t].to(tokens.dtype)
        x = tokens + self.modality_embed.to(tokens.dtype) + pos.to(tokens.dtype)
        if actions is not None:
            act_emb = self.action_proj(actions.to(tokens.dtype)).unsqueeze(2)  # (B, T, 1, D)
            x = x + act_emb
        return x


class TemporalTransformerTrunk(_TrunkEmbeddingMixin):
    """12-layer (or 6-layer) block-causal pre-norm Transformer trunk (Appendix A.1.2)."""

    def __init__(self, cfg: TrunkConfig) -> None:
        super().__init__(cfg)
        self.cross_attn = (
            TactileVisualCrossAttention(cfg.d_model, cfg.num_heads, cfg.dropout)
            if cfg.use_tactile_visual_cross_attn
            else None
        )
        self.layers = nn.ModuleList(
            [
                PreNormTransformerBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self._cached_mask: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _get_mask(self, t: int, m: int, device: torch.device) -> torch.Tensor:
        key = (t, m, device)
        mask = self._cached_mask.get(key)
        if mask is None:
            mask = build_block_causal_mask(t, m, device)
            self._cached_mask[key] = mask
        return mask

    def forward(
        self,
        tokens: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Process (B, T, M, D) -> (B, T, M, D) strictly respecting temporal causality."""
        if self.cross_attn is not None:
            tokens = self.cross_attn(tokens)
        x = self._add_embeddings(tokens, actions=actions)
        b, t, m, d = x.shape
        seq = x.reshape(b, t * m, d)
        attn_mask = self._get_mask(t, m, seq.device)
        for layer in self.layers:
            seq = layer(seq, attn_mask=attn_mask)
        seq = self.final_norm(seq)
        return seq.reshape(b, t, m, d)


class CausalSSMBlock(nn.Module):
    """Pure-PyTorch causal selective state-space block fallback for Mamba-12L ablation."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_inner = d_model * expand
        self.d_conv = d_conv
        self.d_state = d_state
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=0,
        )
        # Input-dependent diagonal decay (selective gate)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.b_proj = nn.Linear(self.d_inner, self.d_inner)
        self.c_proj = nn.Linear(self.d_inner, self.d_inner)
        self.a_log = nn.Parameter(torch.log(torch.linspace(0.5, 4.0, self.d_inner)))
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, D) -> strictly causal (B, L, D)."""
        residual = x
        h = self.norm(x)
        u, gate = self.in_proj(h).chunk(2, dim=-1)

        # Causal depthwise conv
        u_t = u.transpose(1, 2)
        u_t = F.pad(u_t, (self.d_conv - 1, 0))
        u = F.silu(self.conv1d(u_t).transpose(1, 2))

        # Selective diagonal recurrence over L
        b, seq_len, d_in = u.shape
        dt = F.softplus(self.dt_proj(u))
        decay = torch.exp(-dt * torch.exp(self.a_log).view(1, 1, -1))
        inp = torch.tanh(self.b_proj(u)) * u
        out_gate = torch.sigmoid(self.c_proj(u))

        state = torch.zeros(b, d_in, device=x.device, dtype=x.dtype)
        ys = []
        for idx in range(seq_len):
            state = decay[:, idx, :] * state + (1.0 - decay[:, idx, :]) * inp[:, idx, :]
            ys.append(state * out_gate[:, idx, :])
        y = torch.stack(ys, dim=1)
        y = y * F.silu(gate)
        return residual + self.drop(self.out_proj(y))


class MambaTrunk(_TrunkEmbeddingMixin):
    """12-layer Mamba SSM trunk (Table 5.8 ablation).

    Uses `mamba_ssm.Mamba` when installed on CUDA, otherwise uses the strictly
    causal pure-PyTorch `CausalSSMBlock` so ablations run on any hardware.
    """

    def __init__(self, cfg: TrunkConfig) -> None:
        super().__init__(cfg)
        self.uses_cuda_mamba = False
        layers: list[nn.Module] = []
        try:
            if torch.cuda.is_available():
                from mamba_ssm import Mamba  # type: ignore[import-not-found]

                for _ in range(cfg.num_layers):
                    layers.append(
                        _CudaMambaWrapper(
                            cfg.d_model,
                            Mamba(
                                d_model=cfg.d_model,
                                d_state=cfg.mamba_d_state,
                                d_conv=cfg.mamba_d_conv,
                                expand=cfg.mamba_expand,
                            ),
                            dropout=cfg.dropout,
                        )
                    )
                self.uses_cuda_mamba = True
                logger.info("Using CUDA mamba_ssm backend for MambaTrunk (%d layers).", cfg.num_layers)
        except Exception:
            layers = []

        if not layers:
            for _ in range(cfg.num_layers):
                layers.append(
                    CausalSSMBlock(
                        d_model=cfg.d_model,
                        d_state=cfg.mamba_d_state,
                        d_conv=cfg.mamba_d_conv,
                        expand=cfg.mamba_expand,
                        dropout=cfg.dropout,
                    )
                )
            logger.info(
                "Using pure-PyTorch CausalSSMBlock fallback for MambaTrunk (%d layers).",
                cfg.num_layers,
            )

        self.layers = nn.ModuleList(layers)
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        tokens: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self._add_embeddings(tokens, actions=actions)
        b, t, m, d = x.shape
        seq = x.reshape(b, t * m, d)
        for layer in self.layers:
            seq = layer(seq)
        seq = self.final_norm(seq)
        return seq.reshape(b, t, m, d)


class _CudaMambaWrapper(nn.Module):
    def __init__(self, d_model: int, mamba_module: nn.Module, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = mamba_module
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.mamba(self.norm(x)))


def build_trunk(cfg: TrunkConfig) -> nn.Module:
    arch = cfg.arch.lower()
    if arch == "transformer":
        return TemporalTransformerTrunk(cfg)
    if arch == "mamba":
        return MambaTrunk(cfg)
    raise ValueError(f"Unsupported trunk arch: {cfg.arch!r} (expected 'transformer' or 'mamba').")
