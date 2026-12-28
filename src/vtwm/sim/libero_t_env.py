"""LIBERO-T environment wrapper exposing canonical VT-WM observations."""

from __future__ import annotations

from typing import Any

import numpy as np

from vtwm.data.schema import DEFAULT_PROPRIO_DIM, DEFAULT_RGB_SIZE
from vtwm.sim.libero_t_sensor import SimulatedTactileSensor


def _extract_proprio_21d(obs: dict[str, Any]) -> np.ndarray:
    """Pack robosuite/LIBERO observations into the canonical 21-D proprioception vector.

    Layout: [7 joint_pos, 7 joint_vel, 3 ee_pos, 4 ee_quat] = 21-D.
    """
    qpos = np.asarray(obs.get("robot0_joint_pos", np.zeros(7)), dtype=np.float32).reshape(-1)[:7]
    qvel = np.asarray(obs.get("robot0_joint_vel", np.zeros(7)), dtype=np.float32).reshape(-1)[:7]
    ee_pos = np.asarray(obs.get("robot0_eef_pos", np.zeros(3)), dtype=np.float32).reshape(-1)[:3]
    ee_quat = np.asarray(obs.get("robot0_eef_quat", np.array([0, 0, 0, 1])), dtype=np.float32).reshape(-1)[:4]
    vec = np.concatenate([qpos, qvel, ee_pos, ee_quat], axis=0)
    if vec.shape[0] < DEFAULT_PROPRIO_DIM:
        vec = np.pad(vec, (0, DEFAULT_PROPRIO_DIM - vec.shape[0]))
    return vec.astype(np.float32)


def _resize_image(img: np.ndarray, size: int = DEFAULT_RGB_SIZE) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    from PIL import Image

    if img.ndim == 3 and img.shape[-1] == 1:
        pil = Image.fromarray(img[..., 0].astype(np.float32), mode="F")
        resized = np.asarray(pil.resize((size, size), Image.BILINEAR), dtype=np.float32)
        return resized[..., None]
    pil = Image.fromarray(img.astype(np.uint8))
    return np.asarray(pil.resize((size, size), Image.BILINEAR), dtype=np.uint8)


class LiberoTEnv:
    """Wraps a LIBERO/robosuite environment with a SimulatedTactileSensor."""

    def __init__(
        self,
        env: Any,
        sensor: SimulatedTactileSensor | None = None,
        rgb_size: int = DEFAULT_RGB_SIZE,
        tactile_substeps_per_step: int = 3,
    ) -> None:
        self.env = env
        self.sensor = sensor or SimulatedTactileSensor()
        self.rgb_size = rgb_size
        self.tactile_substeps_per_step = tactile_substeps_per_step
        self.episode_tactile_energies: list[float] = []

    def _get_sim(self) -> Any:
        raw = self.env
        for attr in ("env", "sim"):
            if hasattr(raw, "sim"):
                return raw.sim
            if hasattr(raw, attr):
                raw = getattr(raw, attr)
        return getattr(raw, "sim", None)

    def _format_obs(self, raw_obs: dict[str, Any]) -> dict[str, np.ndarray]:
        rgb_third = raw_obs.get("agentview_image")
        rgb_wrist = raw_obs.get("robot0_eye_in_hand_image", rgb_third)
        depth_third = raw_obs.get("agentview_depth")

        if rgb_third is None:
            rgb_third = np.zeros((self.rgb_size, self.rgb_size, 3), dtype=np.uint8)
        if rgb_wrist is None:
            rgb_wrist = np.zeros((self.rgb_size, self.rgb_size, 3), dtype=np.uint8)
        if depth_third is None:
            depth_third = np.zeros((self.rgb_size, self.rgb_size, 1), dtype=np.float32)

        # Flip vertically (robosuite/OpenGL renders upside-down relative to standard image convention)
        rgb3_img = _resize_image(np.flipud(rgb_third), self.rgb_size)
        rgbw_img = _resize_image(np.flipud(rgb_wrist), self.rgb_size)
        d3 = np.flipud(depth_third)
        if d3.ndim == 2:
            d3 = d3[..., None]
        d3_img = _resize_image(d3.astype(np.float32), self.rgb_size)

        tac = self.sensor.get_observation()
        self.episode_tactile_energies.append(float(np.linalg.norm(tac["tactile_30d"])))

        return {
            "rgb_third": rgb3_img.astype(np.uint8),
            "rgb_wrist": rgbw_img.astype(np.uint8),
            "depth_third": d3_img.astype(np.float32),
            "proprio": _extract_proprio_21d(raw_obs),
            **tac,
        }

    def reset(self, **kwargs: Any) -> dict[str, np.ndarray]:
        self.sensor.reset()
        self.episode_tactile_energies = []
        raw_obs = self.env.reset(**kwargs)
        if isinstance(raw_obs, tuple):
            raw_obs = raw_obs[0]
        sim = self._get_sim()
        if sim is not None:
            self.sensor.sample_from_mujoco(sim.model._model, sim.data._data, force=True)
        return self._format_obs(raw_obs)

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        res = self.env.step(action)
        if len(res) == 5:
            raw_obs, reward, terminated, truncated, info = res
            done = bool(terminated or truncated)
        else:
            raw_obs, reward, done, info = res
        sim = self._get_sim()
        if sim is not None:
            for s_idx in range(self.tactile_substeps_per_step):
                self.sensor.sample_from_mujoco(
                    sim.model._model,
                    sim.data._data,
                    force=(s_idx == self.tactile_substeps_per_step - 1),
                )
        return self._format_obs(raw_obs), float(reward), bool(done), dict(info)

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()
