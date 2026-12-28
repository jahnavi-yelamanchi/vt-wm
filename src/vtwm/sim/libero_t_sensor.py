"""Simulated 5-patch tactile fingertip sensor for LIBERO-T (Section 5.1).

At each MuJoCo simulation step (500 Hz), active contacts on the left and right
gripper finger geoms are projected onto a 5 x 1 grid of local patches along each
fingertip pad (1 normal + 2 tangential components per patch = 15-D/fingertip).
Zero-mean Gaussian noise with sigma = 0.05 * typical_contact_force is added,
then signals are downsampled to 100 Hz into a 32-sample history buffer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class ContactSample:
    """Single active contact in world frame."""

    pos_world: np.ndarray  # (3,)
    force_world: np.ndarray  # (3,)
    geom_name: str = ""


def aggregate_contacts_to_patches(
    contacts: Sequence[ContactSample],
    pad_center_world: np.ndarray,
    pad_rot_world: np.ndarray,
    pad_length: float = 0.04,
    num_patches: int = 5,
    normal_axis: int = 0,
    length_axis: int = 2,
) -> np.ndarray:
    """Pure-NumPy 5x1 patch force aggregator returning a 15-D (num_patches * 3) vector.

    Args:
        contacts: Active contacts associated with a single fingertip pad.
        pad_center_world: (3,) pad origin in world coordinates.
        pad_rot_world: (3, 3) rotation matrix mapping pad-local -> world frame.
        pad_length: Extent of the fingertip pad along `length_axis` (meters).
        num_patches: Number of patches along the pad (default 5 per Section 5.1).
        normal_axis: Local axis index representing patch outward normal (0, 1, or 2).
        length_axis: Local axis index along which patches are arrayed (0, 1, or 2).
    """
    tangential_axes = [ax for ax in (0, 1, 2) if ax != normal_axis]
    out = np.zeros((num_patches, 3), dtype=np.float32)
    half_len = 0.5 * max(pad_length, 1e-6)
    rot_t = np.asarray(pad_rot_world, dtype=np.float32).T
    center = np.asarray(pad_center_world, dtype=np.float32)

    for c in contacts:
        p_local = rot_t @ (np.asarray(c.pos_world, dtype=np.float32) - center)
        f_local = rot_t @ np.asarray(c.force_world, dtype=np.float32)

        # Map position along `length_axis` in [-half_len, +half_len] -> patch idx [0, num_patches-1]
        u = (p_local[length_axis] + half_len) / (2.0 * half_len)
        patch_idx = int(np.clip(np.floor(u * num_patches), 0, num_patches - 1))

        # Store [f_normal, f_tangent_1, f_tangent_2]
        out[patch_idx, 0] += f_local[normal_axis]
        out[patch_idx, 1] += f_local[tangential_axes[0]]
        out[patch_idx, 2] += f_local[tangential_axes[1]]

    return out.reshape(-1)


class SimulatedTactileSensor:
    """Extracts 15-D per-fingertip tactile readings from MuJoCo at 100 Hz with ring buffer."""

    def __init__(
        self,
        num_patches: int = 5,
        sim_hz: float = 500.0,
        tactile_hz: float = 100.0,
        history_len: int = 32,
        typical_contact_force: float = 5.0,
        noise_scale: float = 0.05,
        contact_force_threshold: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.num_patches = num_patches
        self.dim_per_finger = num_patches * 3
        self.sim_hz = float(sim_hz)
        self.tactile_hz = float(tactile_hz)
        self.downsample_ratio = max(1, int(round(self.sim_hz / self.tactile_hz)))
        self.history_len = int(history_len)
        self.noise_std = float(noise_scale * typical_contact_force)
        self.contact_force_threshold = float(contact_force_threshold)
        self._rng = np.random.default_rng(seed)

        self._left_buf: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._right_buf: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._step_counter = 0
        self._cached_geom_lookup: tuple[int, tuple[list[int], list[int], int | None, int | None]] | None = None
        self.reset()

    def reset(self) -> None:
        zero = np.zeros(self.dim_per_finger, dtype=np.float32)
        self._left_buf.clear()
        self._right_buf.clear()
        for _ in range(self.history_len):
            self._left_buf.append(zero.copy())
            self._right_buf.append(zero.copy())
        self._step_counter = 0
        self._cached_geom_lookup = None

    def push_raw_sample(self, left_15d: np.ndarray, right_15d: np.ndarray, add_noise: bool = True) -> None:
        """Append one 100 Hz reading for each fingertip (adds calibrated Gaussian noise)."""
        l_vec = np.asarray(left_15d, dtype=np.float32).copy()
        r_vec = np.asarray(right_15d, dtype=np.float32).copy()
        if add_noise and self.noise_std > 0:
            l_vec += self._rng.normal(0.0, self.noise_std, size=self.dim_per_finger).astype(np.float32)
            r_vec += self._rng.normal(0.0, self.noise_std, size=self.dim_per_finger).astype(np.float32)
        self._left_buf.append(l_vec)
        self._right_buf.append(r_vec)

    def _find_finger_geom_ids(self, model: object) -> tuple[list[int], list[int], int | None, int | None]:
        """Locate left/right gripper finger geom IDs across robosuite/Franka naming conventions."""
        import mujoco  # type: ignore[import-not-found]

        left_ids: list[int] = []
        right_ids: list[int] = []
        left_pad: int | None = None
        right_pad: int | None = None
        for gid in range(model.ngeom):  # type: ignore[attr-defined]
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            low = name.lower()
            if "left" in low and ("finger" in low or "pad" in low):
                left_ids.append(gid)
                if "pad" in low or "collision" in low:
                    left_pad = gid
            elif "right" in low and ("finger" in low or "pad" in low):
                right_ids.append(gid)
                if "pad" in low or "collision" in low:
                    right_pad = gid
            elif "finger1" in low:
                left_ids.append(gid)
                left_pad = gid if left_pad is None else left_pad
            elif "finger2" in low:
                right_ids.append(gid)
                right_pad = gid if right_pad is None else right_pad
        if left_pad is None and left_ids:
            left_pad = left_ids[0]
        if right_pad is None and right_ids:
            right_pad = right_ids[0]
        return left_ids, right_ids, left_pad, right_pad

    def sample_from_mujoco(self, model: object, data: object, force: bool = False) -> bool:
        """Read MuJoCo contacts; pushes a downsampled 100 Hz sample every `downsample_ratio` calls."""
        should_sample = force or (self._step_counter % self.downsample_ratio == 0)
        self._step_counter += 1
        if not should_sample:
            return False

        import mujoco  # type: ignore[import-not-found]

        if self._cached_geom_lookup is not None and self._cached_geom_lookup[0] == id(model):
            left_ids, right_ids, left_pad, right_pad = self._cached_geom_lookup[1]
        else:
            left_ids, right_ids, left_pad, right_pad = self._find_finger_geom_ids(model)
            self._cached_geom_lookup = (id(model), (left_ids, right_ids, left_pad, right_pad))
        left_set = set(left_ids)
        right_set = set(right_ids)
        left_contacts: list[ContactSample] = []
        right_contacts: list[ContactSample] = []
        c_force = np.zeros(6, dtype=np.float64)

        for i in range(data.ncon):  # type: ignore[attr-defined]
            con = data.contact[i]  # type: ignore[attr-defined]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 not in left_set and g2 not in left_set and g1 not in right_set and g2 not in right_set:
                continue
            mujoco.mj_contactForce(model, data, i, c_force)
            # Contact frame matrix: rows are [normal, tangent1, tangent2]
            frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
            f_world = frame.T @ c_force[:3]
            pos = np.asarray(con.pos, dtype=np.float64)
            if g1 in left_set or g2 in left_set:
                sign = 1.0 if g2 in left_set else -1.0
                left_contacts.append(ContactSample(pos, sign * f_world))
            if g1 in right_set or g2 in right_set:
                sign = 1.0 if g2 in right_set else -1.0
                right_contacts.append(ContactSample(pos, sign * f_world))

        def _extract(contacts: list[ContactSample], pad_gid: int | None) -> np.ndarray:
            if pad_gid is None or not contacts:
                return np.zeros(self.dim_per_finger, dtype=np.float32)
            center = np.asarray(data.geom_xpos[pad_gid], dtype=np.float32)  # type: ignore[attr-defined]
            rot = np.asarray(data.geom_xmat[pad_gid], dtype=np.float32).reshape(3, 3)  # type: ignore[attr-defined]
            pad_size = np.asarray(model.geom_size[pad_gid], dtype=np.float32)  # type: ignore[attr-defined]
            pad_len = float(2.0 * np.max(pad_size)) if pad_size.size else 0.04
            return aggregate_contacts_to_patches(
                contacts, center, rot, pad_length=pad_len, num_patches=self.num_patches
            )

        l_vec = _extract(left_contacts, left_pad)
        r_vec = _extract(right_contacts, right_pad)
        self.push_raw_sample(l_vec, r_vec, add_noise=True)
        return True

    def get_observation(self) -> dict[str, np.ndarray]:
        """Return latest tactile windows `(32, 15)`, current `30-D` vector, and binary contact label."""
        l_win = np.stack(list(self._left_buf), axis=0)
        r_win = np.stack(list(self._right_buf), axis=0)
        t30 = np.concatenate([l_win[-1], r_win[-1]], axis=-1).astype(np.float32)
        in_contact = int(np.linalg.norm(t30) > self.contact_force_threshold)
        return {
            "tactile_left_window": l_win,
            "tactile_right_window": r_win,
            "tactile_30d": t30,
            "contact_label": np.array(in_contact, dtype=np.int64),
        }
