"""Tests for the LIBERO-T 5x1 simulated tactile sensor and stream alignment helpers."""

from __future__ import annotations

import numpy as np

from vtwm.data.schema import (
    align_streams_to_camera_timestamps,
    build_tactile_windows,
    calibrate_anyskin,
)
from vtwm.sim import ContactSample, SimulatedTactileSensor, aggregate_contacts_to_patches


def test_patch_aggregation_normal_and_tangential() -> None:
    center = np.zeros(3, dtype=np.float32)
    rot = np.eye(3, dtype=np.float32)
    # Place contact near bottom patch (z = -0.018 in [-0.02, 0.02] -> patch 0)
    # and near top patch (z = +0.018 -> patch 4)
    c0 = ContactSample(pos_world=np.array([0.0, 0.0, -0.018]), force_world=np.array([2.0, 0.5, -0.3]))
    c4 = ContactSample(pos_world=np.array([0.0, 0.0, +0.018]), force_world=np.array([4.0, -0.2, 0.7]))
    vec = aggregate_contacts_to_patches([c0, c4], center, rot, pad_length=0.04, num_patches=5)
    assert vec.shape == (15,)
    patches = vec.reshape(5, 3)
    assert np.allclose(patches[0], [2.0, 0.5, -0.3])
    assert np.allclose(patches[4], [4.0, -0.2, 0.7])
    assert np.allclose(patches[1:4], 0.0)


def test_sensor_ring_buffer_and_noise_calibration() -> None:
    sensor = SimulatedTactileSensor(
        num_patches=5,
        sim_hz=500.0,
        tactile_hz=100.0,
        history_len=32,
        typical_contact_force=5.0,
        noise_scale=0.05,
        seed=123,
    )
    assert sensor.downsample_ratio == 5
    assert np.isclose(sensor.noise_std, 0.25)

    for i in range(40):
        val = np.full(15, float(i), dtype=np.float32)
        sensor.push_raw_sample(val, -val, add_noise=False)

    obs = sensor.get_observation()
    assert obs["tactile_left_window"].shape == (32, 15)
    assert obs["tactile_right_window"].shape == (32, 15)
    assert obs["tactile_30d"].shape == (30,)
    assert np.isclose(obs["tactile_left_window"][-1, 0], 39.0)
    assert np.isclose(obs["tactile_left_window"][0, 0], 8.0)
    assert int(obs["contact_label"]) == 1


def test_anyskin_calibration_and_stream_alignment() -> None:
    raw = np.ones((50, 15), dtype=np.float32) * 3.0
    raw[25:] += 2.0
    cal, base = calibrate_anyskin(raw, baseline_frames=20)
    assert np.allclose(base, 3.0)
    assert np.allclose(cal[:20], 0.0)
    assert np.allclose(cal[25:], 2.0)

    t_src = np.linspace(0.0, 1.0, 101)
    t_dst = np.linspace(0.0, 1.0, 31)
    vals = np.stack([t_src, 2.0 * t_src], axis=-1)
    aligned = align_streams_to_camera_timestamps(vals, t_src, t_dst)
    assert aligned.shape == (31, 2)
    assert np.allclose(aligned[:, 0], t_dst, atol=1e-4)

    wins = build_tactile_windows(np.tile(t_src[:, None], (1, 15)), t_src, t_dst, history_len=32)
    assert wins.shape == (31, 32, 15)
    assert np.allclose(wins[-1, -1, 0], 1.0)
