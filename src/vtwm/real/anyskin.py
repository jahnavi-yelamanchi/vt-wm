"""AnySkin 100 Hz magnetometer tactile sensor interface & baseline calibration (Section 3.4, 4.1)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class AnySkinConfig:
    port: str = "/dev/ttyACM0"
    baudrate: int = 115200
    num_magnetometers: int = 5
    axes_per_sensor: int = 3
    sample_rate_hz: float = 100.0
    history_len: int = 32
    baseline_samples: int = 50
    mock: bool = False


class AnySkinStream:
    """Streams calibrated 15-D AnySkin readings at 100 Hz with a 32-sample history buffer."""

    def __init__(self, cfg: AnySkinConfig | None = None) -> None:
        self.cfg = cfg or AnySkinConfig()
        self.dim = self.cfg.num_magnetometers * self.cfg.axes_per_sensor
        self.baseline = np.zeros(self.dim, dtype=np.float32)
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=self.cfg.history_len)
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._rng = np.random.default_rng(0)

    def _read_raw_once(self) -> np.ndarray:
        if self.cfg.mock:
            return self._rng.normal(0.0, 0.02, size=self.dim).astype(np.float32)
        raise RuntimeError(
            "Live AnySkin hardware reading requires the `anyskin` SDK / serial connection. "
            "Install `anyskin` and bind your fingertip serial port, or set `mock=True` for dry runs."
        )

    def calibrate_baseline(self) -> np.ndarray:
        """Measure gripper-open, no-contact baseline over `baseline_samples` frames."""
        samples = []
        dt = 1.0 / self.cfg.sample_rate_hz
        for _ in range(self.cfg.baseline_samples):
            samples.append(self._read_raw_once())
            if not self.cfg.mock:
                time.sleep(dt)
        self.baseline = np.mean(np.stack(samples, axis=0), axis=0).astype(np.float32)
        return self.baseline

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        dt = 1.0 / self.cfg.sample_rate_hz
        while self._running:
            t0 = time.monotonic()
            vec = self._read_raw_once() - self.baseline
            with self._lock:
                self._buf.append((t0, vec))
            elapsed = time.monotonic() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

    def get_window(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (timestamps, window) where window has shape (history_len, 15)."""
        with self._lock:
            items = list(self._buf)
        if not items:
            z = np.zeros((self.cfg.history_len, self.dim), dtype=np.float32)
            ts = np.zeros((self.cfg.history_len,), dtype=np.float64)
            return ts, z
        ts = np.array([t for t, _ in items], dtype=np.float64)
        vals = np.stack([v for _, v in items], axis=0)
        if len(vals) < self.cfg.history_len:
            pad = self.cfg.history_len - len(vals)
            vals = np.vstack([np.repeat(vals[:1], pad, axis=0), vals])
            ts = np.concatenate([np.repeat(ts[:1], pad), ts])
        return ts, vals

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
