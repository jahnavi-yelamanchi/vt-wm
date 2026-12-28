"""Franka Emika Panda FCI + SpaceMouse 60 Hz teleoperation recorder (Section 5.3, Appendix A.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from vtwm.data.schema import (
    DEFAULT_CAMERA_FPS,
    DEFAULT_TACTILE_FPS,
    EpisodeData,
    align_streams_to_camera_timestamps,
    build_tactile_windows,
    finalize_dataset_attributes,
    write_episode_to_hdf5,
)


@dataclass
class TeleopConfig:
    task_name: str = "peg_in_hole"
    robot_ip: str = "172.16.0.2"
    camera_fps: float = DEFAULT_CAMERA_FPS
    tactile_fps: float = DEFAULT_TACTILE_FPS
    spacemouse_hz: float = 60.0
    proprio_raw_hz: float = 1000.0
    proprio_downsample_hz: float = 100.0
    target_demos: int = 50


def record_aligned_episode(
    output_hdf5: str | Path,
    demo_key: str,
    task_name: str,
    camera_timestamps: np.ndarray,
    rgb_third: np.ndarray,
    rgb_wrist: np.ndarray,
    depth_third: np.ndarray,
    proprio_timestamps: np.ndarray,
    proprio_raw: np.ndarray,
    tactile_timestamps: np.ndarray,
    tactile_left_raw: np.ndarray,
    tactile_right_raw: np.ndarray,
    actions: np.ndarray,
    contact_threshold: float = 0.1,
    finalize: bool = False,
) -> dict[str, Any]:
    """Align asynchronous RealSense (30 Hz), Franka FCI (100 Hz), and AnySkin (100 Hz) streams
    into the canonical VT-WM HDF5 format.
    """
    proprio_30 = align_streams_to_camera_timestamps(proprio_raw, proprio_timestamps, camera_timestamps)
    tac_l_win = build_tactile_windows(tactile_left_raw, tactile_timestamps, camera_timestamps, history_len=32)
    tac_r_win = build_tactile_windows(tactile_right_raw, tactile_timestamps, camera_timestamps, history_len=32)
    tac_l_30 = align_streams_to_camera_timestamps(tactile_left_raw, tactile_timestamps, camera_timestamps)
    tac_r_30 = align_streams_to_camera_timestamps(tactile_right_raw, tactile_timestamps, camera_timestamps)
    tac_30d = np.concatenate([tac_l_30, tac_r_30], axis=-1).astype(np.float32)
    contact_label = (np.linalg.norm(tac_30d, axis=-1) > contact_threshold).astype(np.int64)

    ep = EpisodeData(
        rgb_third=rgb_third,
        rgb_wrist=rgb_wrist,
        depth_third=depth_third,
        proprio=proprio_30,
        tactile_left_window=tac_l_win,
        tactile_right_window=tac_r_win,
        tactile_30d=tac_30d,
        contact_label=contact_label,
        intended_contact=np.zeros_like(contact_label),
        actions=actions.astype(np.float32),
        task_name=task_name,
    )

    out = Path(output_hdf5)
    out.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    with h5py.File(out, "a") as f:
        write_episode_to_hdf5(f, demo_key, ep)
        if finalize:
            stats = finalize_dataset_attributes(f, task_name=task_name)
    return stats
