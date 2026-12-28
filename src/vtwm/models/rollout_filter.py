"""Inference-time rollout filter and contact-phase classifier (Section 4.5, Appendix A.1.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from vtwm.config import RolloutFilterConfig


def compute_tactile_energy(tactile_30d: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """L2 norm of the calibrated 30-D tactile vector along the last axis."""
    if isinstance(tactile_30d, torch.Tensor):
        return torch.linalg.norm(tactile_30d, dim=-1)
    return np.linalg.norm(tactile_30d, axis=-1)


def compute_intended_contact_labels(
    tactile_30d: np.ndarray,
    fps: float = 30.0,
    min_duration_s: float = 0.2,
    std_multiplier: float = 1.0,
    threshold: float | None = None,
) -> tuple[np.ndarray, float]:
    """Label intended-contact frames per Appendix A.1.5.

    A frame belongs to an "intended contact" phase if the tactile energy exceeds
    the per-task threshold (`median + std_multiplier * std`) continuously for at
    least `min_duration_s` (default 200 ms).
    """
    energy = np.linalg.norm(tactile_30d, axis=-1).astype(np.float32)
    if threshold is None:
        med = float(np.median(energy))
        std = float(np.std(energy))
        threshold = med + std_multiplier * std

    above = energy > threshold
    min_steps = max(1, int(math.ceil(min_duration_s * fps)))
    labels = np.zeros_like(above, dtype=np.int64)

    n = len(above)
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j < n and above[j]:
            j += 1
        if (j - i) >= min_steps:
            labels[i:j] = 1
        i = j

    return labels, float(threshold)


class ContactPhaseClassifier(nn.Module):
    """2-layer MLP [512 -> 64 -> 2] predicting intended-contact probability (Appendix A.1.5)."""

    def __init__(self, d_model: int = 512, hidden_dim: int = 64, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z_bar: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (B, 2)."""
        return self.net(z_bar)

    def predict_prob(self, z_bar: torch.Tensor) -> torch.Tensor:
        """Return P(intended contact) of shape (B,)."""
        logits = self.forward(z_bar)
        return torch.softmax(logits, dim=-1)[:, 1]


@dataclass
class FilterResult:
    selected_actions: torch.Tensor  # (B, H, action_dim)
    selected_indices: torch.Tensor  # (B,)
    rejected_mask: torch.Tensor  # (B, K) bool
    predicted_energies: torch.Tensor  # (B, K)
    p_intended: torch.Tensor  # (B,)
    num_rejected: torch.Tensor  # (B,)


class InferenceRolloutFilter:
    """Rejects candidate action chunks predicted to cause unintended hard contact."""

    def __init__(self, cfg: RolloutFilterConfig) -> None:
        self.cfg = cfg

    @torch.no_grad()
    def select(
        self,
        world_model: nn.Module,
        contact_classifier: ContactPhaseClassifier,
        obs_batch: dict[str, torch.Tensor],
        z_bar: torch.Tensor,
        candidate_chunks: torch.Tensor,
        energy_threshold: float | None = None,
        zero_tactile: bool | None = None,
    ) -> FilterResult:
        """Filter (B, K, H, action_dim) proposals and return lowest-energy survivor.

        If all K candidates are rejected for a sample, falls back to the candidate
        with the lowest predicted tactile energy among all K proposals.
        """
        threshold = (
            self.cfg.default_tactile_threshold
            if energy_threshold is None
            else float(energy_threshold)
        )
        first_actions = candidate_chunks[:, :, 0, :]  # (B, K, action_dim)
        _, pred_energies = world_model.predict_next_tactile(
            obs_batch, first_actions, zero_tactile=zero_tactile
        )  # (B, K)
        p_intended = contact_classifier.predict_prob(z_bar)  # (B,)

        unintended = (p_intended < self.cfg.intended_prob_threshold).unsqueeze(1)  # (B, 1)
        rejected = (pred_energies > threshold) & unintended  # (B, K)

        masked_energies = pred_energies.clone()
        masked_energies[rejected] = float("inf")
        all_rejected = rejected.all(dim=1)
        if all_rejected.any():
            masked_energies[all_rejected] = pred_energies[all_rejected]

        selected_idx = torch.argmin(masked_energies, dim=1)  # (B,)
        b_idx = torch.arange(candidate_chunks.shape[0], device=candidate_chunks.device)
        selected_actions = candidate_chunks[b_idx, selected_idx]  # (B, H, action_dim)

        return FilterResult(
            selected_actions=selected_actions,
            selected_indices=selected_idx,
            rejected_mask=rejected,
            predicted_energies=pred_energies,
            p_intended=p_intended,
            num_rejected=rejected.sum(dim=1),
        )
