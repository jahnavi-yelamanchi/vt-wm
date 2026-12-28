"""Canonical HDF5 schema and multi-rate stream alignment helpers (Section 4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np

from vtwm.models.rollout_filter import compute_intended_contact_labels

SCHEMA_VERSION = "1.0"
DEFAULT_CAMERA_FPS = 30.0
DEFAULT_TACTILE_FPS = 100.0
DEFAULT_TACTILE_HISTORY = 32
DEFAULT_PROPRIO_DIM = 21
DEFAULT_ACTION_DIM = 7
DEFAULT_RGB_SIZE = 224


@dataclass
class EpisodeData:
    rgb_third: np.ndarray  # (L, 224, 224, 3) uint8
    rgb_wrist: np.ndarray  # (L, 224, 224, 3) uint8
    depth_third: np.ndarray  # (L, 224, 224, 1) float32
    proprio: np.ndarray  # (L, 21) float32
    tactile_left_window: np.ndarray  # (L, 32, 15) float32
    tactile_right_window: np.ndarray  # (L, 32, 15) float32
    tactile_30d: np.ndarray  # (L, 30) float32
    contact_label: np.ndarray  # (L,) int64
    intended_contact: np.ndarray  # (L,) int64
    actions: np.ndarray  # (L, 7) float32
    task_name: str = "default"
    tactile_threshold: float | None = None


def calibrate_anyskin(
    raw_tactile: np.ndarray,
    baseline: np.ndarray | None = None,
    scale: np.ndarray | float | None = None,
    baseline_frames: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract gripper-open no-contact baseline (Section 4.1) and optionally scale."""
    arr = np.asarray(raw_tactile, dtype=np.float32)
    if baseline is None:
        n_base = min(max(1, baseline_frames), arr.shape[0])
        base = arr[:n_base].mean(axis=0)
    else:
        base = np.asarray(baseline, dtype=np.float32)
    cal = arr - base
    if scale is not None:
        s = np.asarray(scale, dtype=np.float32)
        cal = cal / np.maximum(s, 1e-6)
    return cal, base


def align_streams_to_camera_timestamps(
    stream_values: np.ndarray,
    stream_timestamps: np.ndarray,
    camera_timestamps: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate a higher-rate stream (e.g., 100 Hz proprio/tactile) to 30 Hz camera times."""
    vals = np.asarray(stream_values, dtype=np.float32)
    t_src = np.asarray(stream_timestamps, dtype=np.float64)
    t_dst = np.asarray(camera_timestamps, dtype=np.float64)
    if vals.ndim != 2:
        raise ValueError(f"Expected 2D stream array (N, D), got shape {vals.shape}.")
    out = np.empty((len(t_dst), vals.shape[1]), dtype=np.float32)
    for d in range(vals.shape[1]):
        out[:, d] = np.interp(t_dst, t_src, vals[:, d])
    return out


def build_tactile_windows(
    tactile_highrate: np.ndarray,
    tactile_timestamps: np.ndarray,
    camera_timestamps: np.ndarray,
    history_len: int = DEFAULT_TACTILE_HISTORY,
) -> np.ndarray:
    """Extract the last `history_len` raw 100 Hz tactile samples ending at each camera timestamp.

    Left-pads early frames by repeating the earliest available sample so every
    returned window has shape (len(camera_timestamps), history_len, D).
    """
    tac = np.asarray(tactile_highrate, dtype=np.float32)
    t_tac = np.asarray(tactile_timestamps, dtype=np.float64)
    t_cam = np.asarray(camera_timestamps, dtype=np.float64)
    l_cam = len(t_cam)
    d = tac.shape[-1]
    windows = np.empty((l_cam, history_len, d), dtype=np.float32)

    end_indices = np.searchsorted(t_tac, t_cam, side="right")
    for i, end in enumerate(end_indices):
        end_clamped = max(1, min(int(end), len(tac)))
        start = end_clamped - history_len
        if start >= 0:
            windows[i] = tac[start:end_clamped]
        else:
            pad_count = -start
            windows[i, :pad_count] = tac[0]
            windows[i, pad_count:] = tac[:end_clamped]
    return windows


def write_episode_to_hdf5(
    h5_file: h5py.File,
    demo_key: str,
    ep: EpisodeData,
    compression: str | None = "gzip",
) -> None:
    """Write a canonical EpisodeData record under `data/<demo_key>/`."""
    data_grp = h5_file.require_group("data")
    if demo_key in data_grp:
        del data_grp[demo_key]
    ep_grp = data_grp.create_group(demo_key)
    obs_grp = ep_grp.create_group("obs")

    obs_grp.create_dataset("rgb_third", data=ep.rgb_third.astype(np.uint8), compression=compression)
    obs_grp.create_dataset("rgb_wrist", data=ep.rgb_wrist.astype(np.uint8), compression=compression)
    obs_grp.create_dataset("depth_third", data=ep.depth_third.astype(np.float32), compression=compression)
    obs_grp.create_dataset("proprio", data=ep.proprio.astype(np.float32))
    obs_grp.create_dataset("tactile_left_window", data=ep.tactile_left_window.astype(np.float32))
    obs_grp.create_dataset("tactile_right_window", data=ep.tactile_right_window.astype(np.float32))
    obs_grp.create_dataset("tactile_30d", data=ep.tactile_30d.astype(np.float32))
    obs_grp.create_dataset("contact_label", data=ep.contact_label.astype(np.int64))
    obs_grp.create_dataset("intended_contact", data=ep.intended_contact.astype(np.int64))
    ep_grp.create_dataset("actions", data=ep.actions.astype(np.float32))

    energies = np.linalg.norm(ep.tactile_30d, axis=-1)
    ep_grp.attrs["num_samples"] = int(ep.actions.shape[0])
    ep_grp.attrs["task_name"] = str(ep.task_name)
    ep_grp.attrs["tactile_mean_energy"] = float(energies.mean())
    ep_grp.attrs["tactile_std_energy"] = float(energies.std())
    if ep.tactile_threshold is not None:
        ep_grp.attrs["tactile_threshold"] = float(ep.tactile_threshold)


def finalize_dataset_attributes(
    h5_file: h5py.File,
    task_name: str,
    fps: float = DEFAULT_CAMERA_FPS,
    tactile_fps: float = DEFAULT_TACTILE_FPS,
    extra_attrs: dict[str, Any] | None = None,
    recompute_intended_labels: bool = True,
) -> dict[str, float]:
    """Compute per-task tactile threshold (`median + 1.0 * std`) and write dataset attrs."""
    data_grp = h5_file["data"]
    all_tactile = []
    for key in sorted(data_grp.keys()):
        all_tactile.append(data_grp[key]["obs"]["tactile_30d"][:])
    concat_tac = np.concatenate(all_tactile, axis=0)
    energies = np.linalg.norm(concat_tac, axis=-1)
    med = float(np.median(energies))
    mean = float(np.mean(energies))
    std = float(np.std(energies))
    threshold = med + 1.0 * std

    if recompute_intended_labels:
        for key in sorted(data_grp.keys()):
            tac = data_grp[key]["obs"]["tactile_30d"][:]
            intended, _ = compute_intended_contact_labels(
                tac, fps=fps, min_duration_s=0.2, threshold=threshold
            )
            ds = data_grp[key]["obs"]["intended_contact"]
            ds[...] = intended
            data_grp[key].attrs["tactile_threshold"] = threshold

    data_grp.attrs["schema_version"] = SCHEMA_VERSION
    data_grp.attrs["task_name"] = str(task_name)
    data_grp.attrs["fps"] = float(fps)
    data_grp.attrs["tactile_fps"] = float(tactile_fps)
    data_grp.attrs["tactile_mean_energy"] = mean
    data_grp.attrs["tactile_median_energy"] = med
    data_grp.attrs["tactile_std_energy"] = std
    data_grp.attrs["tactile_threshold"] = threshold
    data_grp.attrs["num_episodes"] = int(len(data_grp.keys()))

    if extra_attrs:
        for k, v in extra_attrs.items():
            data_grp.attrs[k] = v

    return {
        "tactile_mean_energy": mean,
        "tactile_median_energy": med,
        "tactile_std_energy": std,
        "tactile_threshold": threshold,
    }
