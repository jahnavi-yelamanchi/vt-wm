"""Tests for VT-WM trunk causality, pretraining losses, Mamba-12L fallback, and 1-step rollout."""

from __future__ import annotations

import torch

from vtwm.config import DecoderConfig, EncoderConfig, LossConfig, TrunkConfig, WorldModelConfig
from vtwm.losses import compute_contrastive_loss
from vtwm.models import VisuoTactileWorldModel, build_trunk


def _make_dummy_batch(b: int = 2, t: int = 6) -> dict[str, torch.Tensor]:
    return {
        "rgb_third": torch.rand(b, t, 3, 224, 224),
        "rgb_wrist": torch.rand(b, t, 3, 224, 224),
        "depth": torch.rand(b, t, 1, 224, 224) + 0.1,
        "proprio": torch.randn(b, t, 21),
        "tactile_left_window": torch.randn(b, t, 32, 15),
        "tactile_right_window": torch.randn(b, t, 32, 15),
        "tactile_30d": torch.randn(b, t, 30),
        "contact_label": torch.randint(0, 2, (b, t)),
        "actions": torch.randn(b, t, 7),
    }


def test_transformer_trunk_block_causal_mask() -> None:
    torch.manual_seed(0)
    cfg = TrunkConfig(arch="transformer", num_layers=2, d_model=64, num_heads=4, dropout=0.0, context_len=8)
    trunk = build_trunk(cfg).eval()
    x1 = torch.randn(2, 6, 6, 64)
    x2 = x1.clone()
    x2[:, 3:, :, :] += 10.0  # Perturb future timesteps t >= 3

    with torch.no_grad():
        y1 = trunk(x1)
        y2 = trunk(x2)
    assert torch.allclose(y1[:, :3], y2[:, :3], atol=1e-5)
    assert not torch.allclose(y1[:, 3:], y2[:, 3:])


def test_mamba_trunk_is_causal_and_runs_cpu() -> None:
    torch.manual_seed(0)
    cfg = TrunkConfig(arch="mamba", num_layers=2, d_model=64, dropout=0.0, context_len=8, mamba_expand=2)
    trunk = build_trunk(cfg).eval()
    x1 = torch.randn(2, 6, 6, 64)
    x2 = x1.clone()
    x2[:, 4:, :, :] -= 7.0

    with torch.no_grad():
        y1 = trunk(x1)
        y2 = trunk(x2)
    assert y1.shape == (2, 6, 6, 64)
    assert torch.allclose(y1[:, :4], y2[:, :4], atol=1e-5)
    assert not torch.allclose(y1[:, 4:], y2[:, 4:])


def test_transformer_6l_and_12l_instantiate() -> None:
    t6 = build_trunk(TrunkConfig(arch="transformer", num_layers=6, d_model=512, num_heads=8))
    t12 = build_trunk(TrunkConfig(arch="transformer", num_layers=12, d_model=512, num_heads=8))
    assert len(t6.layers) == 6
    assert len(t12.layers) == 12


def test_infonce_loss_and_single_sample_handling() -> None:
    z_vis = torch.randn(4, 64)
    z_tac = z_vis + 0.01 * torch.randn(4, 64)
    loss_aligned = compute_contrastive_loss(z_vis, z_tac, temperature=0.07)
    loss_random = compute_contrastive_loss(z_vis, torch.randn(4, 64), temperature=0.07)
    assert loss_aligned.item() < loss_random.item()
    # Single-sample batch returns 0 gracefully
    assert compute_contrastive_loss(z_vis[:1], z_tac[:1]).item() == 0.0


def test_world_model_pretrain_and_action_rollout() -> None:
    cfg = WorldModelConfig(
        encoders=EncoderConfig(d_model=512, rgb_init="scratch", share_rgb_encoders=True),
        trunk=TrunkConfig(arch="transformer", num_layers=2, d_model=512, num_heads=8, context_len=6),
        decoders=DecoderConfig(d_model=512),
        loss=LossConfig(lambda_rec=1.0, lambda_mask=0.5, lambda_contrast=0.1, mask_ratio=0.6),
    )
    wm = VisuoTactileWorldModel(cfg)
    batch = _make_dummy_batch(b=2, t=4)
    loss, metrics = wm.forward_pretrain(batch, use_actions=True)
    assert torch.isfinite(loss)
    assert {"loss", "loss_rec", "loss_mask", "loss_contrast", "rec_tactile", "rec_contact"}.issubset(metrics.keys())
    loss.backward()

    # Vectorized 1-step rollout for K=8 candidate actions
    wm.eval()
    cands = torch.randn(2, 8, 7)
    pred_tac, pred_energy = wm.predict_next_tactile(batch, cands)
    assert pred_tac.shape == (2, 8, 30)
    assert pred_energy.shape == (2, 8)
    assert (pred_energy >= 0).all()
