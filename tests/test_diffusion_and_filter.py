"""Tests for Diffusion Policy head, DDIM K=8 sampling, intended-contact labels, and rollout filter."""

from __future__ import annotations

import numpy as np
import torch

from vtwm.config import DiffusionPolicyConfig, RolloutFilterConfig
from vtwm.models import (
    ContactPhaseClassifier,
    DiffusionPolicyHead,
    InferenceRolloutFilter,
    compute_intended_contact_labels,
)


def test_diffusion_policy_loss_and_ddim_k8_sampling() -> None:
    cfg = DiffusionPolicyConfig(
        action_dim=7,
        action_horizon=8,
        cond_dim=512,
        unet_dims=(64, 128, 256),
        num_train_steps=100,
        num_inference_steps=16,
    )
    head = DiffusionPolicyHead(cfg)
    cond = torch.randn(2, 512)
    actions = torch.randn(2, 8, 7)
    loss = head.compute_loss(cond, actions)
    assert torch.isfinite(loss)
    loss.backward()

    head.eval()
    samples = head.sample(cond, num_candidates=8)
    assert samples.shape == (2, 8, 8, 7)
    assert torch.isfinite(samples).all()
    assert samples.abs().max().item() <= 3.0 + 1e-4


def test_intended_contact_labeling_200ms_rule() -> None:
    fps = 30.0  # 200 ms == 6 frames
    tac = np.zeros((40, 30), dtype=np.float32)
    # Short spike of 3 frames (100 ms) -> should NOT be labeled intended contact
    tac[5:8, 0] = 5.0
    # Sustained contact of 10 frames (333 ms) -> SHOULD be labeled intended contact
    tac[20:30, 0] = 5.0

    labels, threshold = compute_intended_contact_labels(tac, fps=fps, min_duration_s=0.2, threshold=1.0)
    assert threshold == 1.0
    assert labels[5:8].sum() == 0
    assert labels[20:30].sum() == 10


class _MockWorldModel(torch.nn.Module):
    def __init__(self, energies: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("energies", energies)

    @torch.no_grad()
    def predict_next_tactile(self, obs_batch, candidate_actions, zero_tactile=None):
        del obs_batch, candidate_actions, zero_tactile
        b, k = self.energies.shape
        return torch.zeros(b, k, 30), self.energies


class _MockContactClassifier(ContactPhaseClassifier):
    def __init__(self, prob: float) -> None:
        super().__init__(d_model=16, hidden_dim=8, num_classes=2)
        self.prob = prob

    def predict_prob(self, z_bar: torch.Tensor) -> torch.Tensor:
        return torch.full((z_bar.shape[0],), self.prob, device=z_bar.device)


def test_rollout_filter_rejects_and_fallback() -> None:
    flt = InferenceRolloutFilter(RolloutFilterConfig(enabled=True, num_candidates=4, intended_prob_threshold=0.5))
    cands = torch.arange(4, dtype=torch.float32).view(1, 4, 1, 1).expand(1, 4, 8, 7)

    # Unintended phase (p=0.1): energies [3.0, 2.5, 0.4, 1.8] with thresh=1.0 -> rejects 3, selects idx 2
    wm = _MockWorldModel(torch.tensor([[3.0, 2.5, 0.4, 1.8]]))
    clf = _MockContactClassifier(prob=0.1)
    res = flt.select(wm, clf, {}, torch.zeros(1, 16), cands, energy_threshold=1.0)
    assert res.selected_indices.item() == 2
    assert res.num_rejected.item() == 3

    # All candidates above threshold -> rejects all 4, falls back to minimum-energy idx 2
    wm_high = _MockWorldModel(torch.tensor([[3.0, 2.5, 1.2, 4.0]]))
    res_fb = flt.select(wm_high, clf, {}, torch.zeros(1, 16), cands, energy_threshold=1.0)
    assert res_fb.num_rejected.item() == 4
    assert res_fb.selected_indices.item() == 2

    # Intended contact phase (p=0.9): 0 rejections, picks lowest energy idx 2
    clf_intended = _MockContactClassifier(prob=0.9)
    res_int = flt.select(wm_high, clf_intended, {}, torch.zeros(1, 16), cands, energy_threshold=1.0)
    assert res_int.num_rejected.item() == 0
    assert res_int.selected_indices.item() == 2
