"""Dual Intel RealSense D435i RGB-D camera interface (640x480 -> 224x224 @ 30 Hz)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RealSenseConfig:
    serial_number: str | None = None
    capture_width: int = 640
    capture_height: int = 480
    output_size: int = 224
    fps: int = 30
    enable_depth: bool = True
    mock: bool = False


class RealSenseCamera:
    """Wrapper around `pyrealsense2` aligned RGB-D capture with mock support."""

    def __init__(self, cfg: RealSenseConfig | None = None) -> None:
        self.cfg = cfg or RealSenseConfig()
        self._pipeline = None
        self._align = None

    def start(self) -> None:
        if self.cfg.mock:
            return
        try:
            import pyrealsense2 as rs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "pyrealsense2 is required for live D435i capture. Install with `pip install 'vtwm[real]'`."
            ) from exc

        pipe = rs.pipeline()
        rs_cfg = rs.config()
        if self.cfg.serial_number:
            rs_cfg.enable_device(self.cfg.serial_number)
        rs_cfg.enable_stream(
            rs.stream.color,
            self.cfg.capture_width,
            self.cfg.capture_height,
            rs.format.rgb8,
            self.cfg.fps,
        )
        if self.cfg.enable_depth:
            rs_cfg.enable_stream(
                rs.stream.depth,
                self.cfg.capture_width,
                self.cfg.capture_height,
                rs.format.z16,
                self.cfg.fps,
            )
        pipe.start(rs_cfg)
        self._pipeline = pipe
        self._align = rs.align(rs.stream.color)

    def read(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Return resized (rgb_224 uint8, depth_224 float32 meters or None)."""
        s = self.cfg.output_size
        if self.cfg.mock:
            rgb = np.zeros((s, s, 3), dtype=np.uint8)
            depth = np.ones((s, s, 1), dtype=np.float32) if self.cfg.enable_depth else None
            return rgb, depth
        if self._pipeline is None or self._align is None:
            raise RuntimeError("Call start() before read().")

        from PIL import Image

        frames = self._align.process(self._pipeline.wait_for_frames())
        color = np.asanyarray(frames.get_color_frame().get_data())
        rgb_224 = np.asarray(Image.fromarray(color).resize((s, s), Image.BILINEAR), dtype=np.uint8)

        depth_224 = None
        if self.cfg.enable_depth:
            depth_raw = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * 0.001
            d_img = Image.fromarray(depth_raw, mode="F").resize((s, s), Image.BILINEAR)
            depth_224 = np.asarray(d_img, dtype=np.float32)[..., None]
        return rgb_224, depth_224

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
