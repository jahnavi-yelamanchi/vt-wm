"""Synthetic HDF5 trajectory generator for fast local testing and CI smoke tests."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from vtwm.data.schema import (
    DEFAULT_ACTION_DIM,
    DEFAULT_CAMERA_FPS,
    DEFAULT_PROPRIO_DIM,
    DEFAULT_RGB_SIZE,
    DEFAULT_TACTILE_FPS,
    DEFAULT_TACTILE_HISTORY,
    EpisodeData,
    build_tactile_windows,
    finalize_dataset_attributes,
    write_episode_to_hdf5,
)


def _render_synthetic_frame(
    size: int,
    phase: float,
    contact: float,
    camera_offset: float,
) -> np.ndarray:
    """Render a smooth deterministic RGB frame with a moving object indicator."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    cx = 0.5 + 0.25 * np.sin(phase + camera_offset)
    cy = 0.5 + 0.2 * np.cos(phase * 0.7)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    blob = (dist < 0.12).astype(np.float32)

    r = np.clip(0.15 + 0.65 * blob * (0.6 + 0.4 * contact) + 0.2 * xx, 0.0, 1.0)
    g = np.clip(0.20 + 0.55 * (1.0 - blob) * yy + 0.3 * blob * (1.0 - contact), 0.0, 1.0)
    b = np.clip(0.25 + 0.45 * (1.0 - yy) + 0.25 * blob, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def generate_synthetic_dataset(
    output_path: str | Path,
    num_episodes: int = 8,
    episode_length: int = 40,
    task_name: str = "synthetic_contact_task",
    rgb_size: int = DEFAULT_RGB_SIZE,
    fps: float = DEFAULT_CAMERA_FPS,
    tactile_fps: float = DEFAULT_TACTILE_FPS,
    seed: int = 42,
) -> dict[str, float]:
    """Generate a canonical VT-WM HDF5 dataset with correlated visual, proprio, and tactile streams."""
    rng = np.random.default_rng(seed)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out, "w") as f:
        for ep_idx in range(num_episodes):
            l_cam = episode_length
            t_cam = np.arange(l_cam, dtype=np.float64) / fps
            duration = float(t_cam[-1]) + 1.0 / fps
            n_tac = max(DEFAULT_TACTILE_HISTORY, int(round(duration * tactile_fps)) + 1)
            t_tac = np.linspace(0.0, duration, n_tac, dtype=np.float64)

            # Define a clean contact interval in the middle of the episode (>= 200 ms)
            c_start = 0.30 * duration
            c_end = 0.72 * duration
            contact_hi = ((t_tac >= c_start) & (t_tac <= c_end)).astype(np.float32)

            # Simulate correlated 100 Hz tactile signals for left & right fingertips
            tac_profile = contact_hi[:, None] * (0.8 + 0.4 * np.sin(2.0 * np.pi * 1.5 * t_tac)[:, None])
            tac_left_hi = 0.6 * tac_profile + rng.normal(0.0, 0.04, size=(n_tac, 15))
            tac_right_hi = 0.55 * tac_profile + rng.normal(0.0, 0.04, size=(n_tac, 15))
            tac_left_win = build_tactile_windows(tac_left_hi, t_tac, t_cam, DEFAULT_TACTILE_HISTORY)
            tac_right_win = build_tactile_windows(tac_right_hi, t_tac, t_cam, DEFAULT_TACTILE_HISTORY)

            tac_left_30 = tac_left_win[:, -1, :]
            tac_right_30 = tac_right_win[:, -1, :]
            tac_30d = np.concatenate([tac_left_30, tac_right_30], axis=-1).astype(np.float32)

            contact_cam = ((t_cam >= c_start) & (t_cam <= c_end)).astype(np.int64)

            # Smooth sinusoidal joint/EE proprioception and correlated 7-D actions
            phase0 = float(rng.uniform(0, 2 * np.pi))
            phases = phase0 + 2.0 * np.pi * 0.25 * t_cam
            proprio = np.zeros((l_cam, DEFAULT_PROPRIO_DIM), dtype=np.float32)
            for d in range(DEFAULT_PROPRIO_DIM):
                proprio[:, d] = 0.5 * np.sin(phases * (0.5 + 0.07 * d) + d * 0.3)

            actions = np.zeros((l_cam, DEFAULT_ACTION_DIM), dtype=np.float32)
            actions[:, :6] = np.diff(
                np.vstack([proprio[:, :6], proprio[-1:, :6]]), axis=0
            ) * fps
            actions[:, 6] = np.where(contact_cam > 0, -1.0, 1.0).astype(np.float32)

            rgb3 = np.stack(
                [_render_synthetic_frame(rgb_size, float(phases[t]), float(contact_cam[t]), 0.0) for t in range(l_cam)],
                axis=0,
            )
            rgbw = np.stack(
                [_render_synthetic_frame(rgb_size, float(phases[t]), float(contact_cam[t]), 0.6) for t in range(l_cam)],
                axis=0,
            )
            yy = np.linspace(0.5, 2.0, rgb_size, dtype=np.float32)[:, None]
            depth_base = np.broadcast_to(yy, (rgb_size, rgb_size)).copy()
            depth = np.stack(
                [(depth_base + 0.1 * np.sin(phases[t]))[..., None] for t in range(l_cam)],
                axis=0,
            ).astype(np.float32)

            ep = EpisodeData(
                rgb_third=rgb3,
                rgb_wrist=rgbw,
                depth_third=depth,
                proprio=proprio,
                tactile_left_window=tac_left_win,
                tactile_right_window=tac_right_win,
                tactile_30d=tac_30d,
                contact_label=contact_cam,
                intended_contact=contact_cam.copy(),  # finalized below with threshold rule
                actions=actions,
                task_name=task_name,
            )
            write_episode_to_hdf5(f, f"demo_{ep_idx:04d}", ep, compression=None)

        stats = finalize_dataset_attributes(
            f,
            task_name=task_name,
            fps=fps,
            tactile_fps=tactile_fps,
            extra_attrs={"synthetic": True},
        )
    return stats
