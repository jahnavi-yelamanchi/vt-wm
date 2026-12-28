"""PyTorch Dataset for canonical VT-WM HDF5 trajectory corpora."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class WindowIndex:
    file_idx: int
    demo_key: str
    start_t: int
    ep_len: int


class VisuoTactileTrajectoryDataset(Dataset):
    """Loads windows of `(context_len, action_horizon)` from canonical VT-WM HDF5 files.

    Supports:
    - `data_fraction` in (0, 1] for scaling ablations (Table 5.7)
    - `tactile_mode` in {"full", "no_tactile"} (Table 5.1 / 5.5)
    - deterministic episode-level train/val splitting
    - action normalization statistics (mean/std)
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        context_len: int = 16,
        action_horizon: int = 8,
        split: str = "train",
        val_fraction: float = 0.1,
        data_fraction: float = 1.0,
        tactile_mode: str = "full",
        tactile_symlog: bool = False,
        augment_images: bool = False,
        action_stats: dict[str, np.ndarray] | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not paths:
            raise ValueError("At least one HDF5 dataset path is required.")
        if not (0.0 < data_fraction <= 1.0):
            raise ValueError(f"data_fraction must be in (0, 1], got {data_fraction}.")
        if tactile_mode not in ("full", "no_tactile"):
            raise ValueError(f"Unknown tactile_mode: {tactile_mode!r}")

        self.paths = [str(Path(p)) for p in paths]
        self.context_len = int(context_len)
        self.action_horizon = int(action_horizon)
        self.split = split
        self.tactile_mode = tactile_mode
        self.tactile_symlog = tactile_symlog
        self.augment_images = augment_images

        rng = np.random.default_rng(seed)
        episodes: list[tuple[int, str, int]] = []
        self.task_thresholds: dict[str, float] = {}
        self.task_mean_energies: dict[str, float] = {}

        for file_idx, p in enumerate(self.paths):
            with h5py.File(p, "r") as f:
                data_grp = f["data"]
                task_name = str(data_grp.attrs.get("task_name", Path(p).stem))
                if "tactile_threshold" in data_grp.attrs:
                    self.task_thresholds[task_name] = float(data_grp.attrs["tactile_threshold"])
                if "tactile_mean_energy" in data_grp.attrs:
                    self.task_mean_energies[task_name] = float(data_grp.attrs["tactile_mean_energy"])
                for key in sorted(data_grp.keys()):
                    ep_len = int(data_grp[key]["actions"].shape[0])
                    if ep_len >= self.context_len:
                        episodes.append((file_idx, key, ep_len))

        if not episodes:
            raise ValueError(
                f"No episodes with length >= context_len={self.context_len} found in {self.paths}."
            )

        # Deterministic episode-level split
        perm = rng.permutation(len(episodes))
        if val_fraction <= 0.0 or len(episodes) == 1:
            train_indices = perm
            val_indices = perm
        else:
            n_val = max(1, int(round(len(episodes) * val_fraction)))
            n_val = min(n_val, len(episodes) - 1)
            val_indices = perm[:n_val]
            train_indices = perm[n_val:]

        if split == "train":
            selected = train_indices
            if data_fraction < 1.0:
                n_keep = max(1, int(round(len(selected) * data_fraction)))
                selected = selected[:n_keep]
        elif split == "val":
            selected = val_indices
        elif split == "all":
            selected = perm
        else:
            raise ValueError(f"Unknown split: {split!r}")

        self.selected_episodes = [episodes[int(i)] for i in selected]
        self.windows: list[WindowIndex] = []
        for file_idx, key, ep_len in self.selected_episodes:
            max_start = ep_len - self.context_len
            for start_t in range(max_start + 1):
                self.windows.append(WindowIndex(file_idx, key, start_t, ep_len))

        if action_stats is None:
            self.action_stats = self._compute_action_stats()
        else:
            self.action_stats = {
                "mean": np.asarray(action_stats["mean"], dtype=np.float32),
                "std": np.asarray(action_stats["std"], dtype=np.float32),
            }

        # Lazily opened per-worker HDF5 handles (safe with DataLoader multiprocessing)
        self._handles: list[h5py.File] | None = None

    def _compute_action_stats(self) -> dict[str, np.ndarray]:
        all_actions = []
        for file_idx, p in enumerate(self.paths):
            keys = [k for fi, k, _ in self.selected_episodes if fi == file_idx]
            if not keys:
                continue
            with h5py.File(p, "r") as f:
                for key in keys:
                    all_actions.append(f["data"][key]["actions"][:])
        cat = np.concatenate(all_actions, axis=0)
        mean = cat.mean(axis=0).astype(np.float32)
        std = np.maximum(cat.std(axis=0), 1e-4).astype(np.float32)
        return {"mean": mean, "std": std}

    def _get_handle(self, file_idx: int) -> h5py.File:
        if self._handles is None:
            self._handles = [h5py.File(p, "r") for p in self.paths]
        return self._handles[file_idx]

    def __del__(self) -> None:
        if getattr(self, "_handles", None) is not None:
            for h in self._handles:
                try:
                    h.close()
                except Exception:
                    pass

    def __len__(self) -> int:
        return len(self.windows)

    def _augment_rgb(self, img: torch.Tensor) -> torch.Tensor:
        # img: (T, 3, H, W) in [0, 1]
        gain = 1.0 + (torch.rand(1).item() * 0.2 - 0.1)
        bias = torch.rand(1).item() * 0.08 - 0.04
        return (img * gain + bias).clamp(0.0, 1.0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        w = self.windows[idx]
        f = self._get_handle(w.file_idx)
        ep = f["data"][w.demo_key]
        obs = ep["obs"]
        s = w.start_t
        e = s + self.context_len

        rgb3 = torch.from_numpy(obs["rgb_third"][s:e]).permute(0, 3, 1, 2).float() / 255.0
        rgbw = torch.from_numpy(obs["rgb_wrist"][s:e]).permute(0, 3, 1, 2).float() / 255.0
        depth = torch.from_numpy(obs["depth_third"][s:e]).permute(0, 3, 1, 2).float()
        proprio = torch.from_numpy(obs["proprio"][s:e]).float()

        if self.augment_images:
            rgb3 = self._augment_rgb(rgb3)
            rgbw = self._augment_rgb(rgbw)

        if self.tactile_mode == "no_tactile":
            tac_l = torch.zeros_like(torch.from_numpy(obs["tactile_left_window"][s:e]).float())
            tac_r = torch.zeros_like(torch.from_numpy(obs["tactile_right_window"][s:e]).float())
            tac_30 = torch.zeros_like(torch.from_numpy(obs["tactile_30d"][s:e]).float())
        else:
            tac_l = torch.from_numpy(obs["tactile_left_window"][s:e]).float()
            tac_r = torch.from_numpy(obs["tactile_right_window"][s:e]).float()
            tac_30 = torch.from_numpy(obs["tactile_30d"][s:e]).float()
            if self.tactile_symlog:
                tac_l = torch.sign(tac_l) * torch.log1p(torch.abs(tac_l))
                tac_r = torch.sign(tac_r) * torch.log1p(torch.abs(tac_r))
                tac_30 = torch.sign(tac_30) * torch.log1p(torch.abs(tac_30))

        contact = torch.from_numpy(obs["contact_label"][s:e]).long()
        intended_last = int(obs["intended_contact"][e - 1])

        # Context actions (aligned with context timesteps s..e-1)
        ctx_actions_raw = ep["actions"][s:e].astype(np.float32)
        mean = self.action_stats["mean"]
        std = self.action_stats["std"]
        ctx_actions = (ctx_actions_raw - mean) / std

        # Target action chunk for Diffusion Policy head (H=8 starting at last context step e-1)
        act_start = e - 1
        act_end = act_start + self.action_horizon
        raw_chunk = ep["actions"][act_start : min(act_end, w.ep_len)].astype(np.float32)
        if len(raw_chunk) < self.action_horizon:
            pad = np.repeat(raw_chunk[-1:], self.action_horizon - len(raw_chunk), axis=0)
            raw_chunk = np.concatenate([raw_chunk, pad], axis=0)
        target_actions = (raw_chunk - mean) / std

        return {
            "rgb_third": rgb3,
            "rgb_wrist": rgbw,
            "depth": depth,
            "proprio": proprio,
            "tactile_left_window": tac_l,
            "tactile_right_window": tac_r,
            "tactile_30d": tac_30,
            "contact_label": contact,
            "intended_contact": torch.tensor(intended_last, dtype=torch.long),
            "actions": torch.from_numpy(ctx_actions).float(),
            "target_actions": torch.from_numpy(target_actions).float(),
        }
