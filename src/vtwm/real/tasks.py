"""Real-world Franka + AnySkin task definitions, perturbation sampler, and failure logger."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class RealWorldTaskSpec:
    name: str
    display_name: str
    description: str
    timeout_s: float
    thesis_mean_len_s: float
    thesis_mean_tactile_norm: float
    thesis_std_tactile_norm: float


REAL_WORLD_TASKS: dict[str, RealWorldTaskSpec] = {
    "peg_in_hole": RealWorldTaskSpec(
        name="peg_in_hole",
        display_name="Peg-in-hole",
        description="Insert an 18 mm cylindrical peg into a 19 mm hole (1 mm tolerance).",
        timeout_s=60.0,
        thesis_mean_len_s=11.2,
        thesis_mean_tactile_norm=0.84,
        thesis_std_tactile_norm=0.31,
    ),
    "usb_insertion": RealWorldTaskSpec(
        name="usb_insertion",
        display_name="USB insertion",
        description="Insert a USB-A connector into a port (correct-first-try and flip-and-retry).",
        timeout_s=75.0,
        thesis_mean_len_s=13.5,
        thesis_mean_tactile_norm=0.62,
        thesis_std_tactile_norm=0.27,
    ),
    "drawer_occluded_handle": RealWorldTaskSpec(
        name="drawer_occluded_handle",
        display_name="Drawer-with-occluded-handle",
        description="Open a drawer whose handle is occluded by a cloth draped over the front face.",
        timeout_s=45.0,
        thesis_mean_len_s=9.8,
        thesis_mean_tactile_norm=0.91,
        thesis_std_tactile_norm=0.42,
    ),
    "cloth_folding": RealWorldTaskSpec(
        name="cloth_folding",
        display_name="Cloth folding",
        description="Fold a 30 cm square cloth in half along a marked midline (within 2 cm).",
        timeout_s=75.0,
        thesis_mean_len_s=14.1,
        thesis_mean_tactile_norm=0.45,
        thesis_std_tactile_norm=0.19,
    ),
    "zipper_closing": RealWorldTaskSpec(
        name="zipper_closing",
        display_name="Zipper closing",
        description="Close a 20 cm zipper on a soft pouch from 2 cm open to fully closed.",
        timeout_s=90.0,
        thesis_mean_len_s=16.3,
        thesis_mean_tactile_norm=0.73,
        thesis_std_tactile_norm=0.33,
    ),
}

FailureMode = Literal[
    "misalignment",
    "premature_grasp_release",
    "failed_initial_contact",
    "tactile_saturation_ood",
    "excess_force",
    "other",
]


def sample_eval_perturbation(
    pos_radius_m: float = 0.02,
    yaw_range_deg: float = 15.0,
    seed: int | None = None,
) -> dict[str, float]:
    """Sample uniform disc (r <= 2 cm) and yaw (±15 deg) perturbation per Appendix A.2.4."""
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    radius = float(pos_radius_m * np.sqrt(rng.uniform(0.0, 1.0)))
    yaw_deg = float(rng.uniform(-yaw_range_deg, yaw_range_deg))
    return {
        "dx_m": radius * float(np.cos(angle)),
        "dy_m": radius * float(np.sin(angle)),
        "dyaw_deg": yaw_deg,
    }


@dataclass
class RolloutLogEntry:
    task: str
    method: str
    trial_idx: int
    success: bool
    duration_s: float
    perturbation: dict[str, float]
    failure_mode: FailureMode | None = None
    notes: str = ""


class FailureModeLogger:
    """Appends real-world evaluation trials and summarizes Table 5.4 failure breakdowns."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: RolloutLogEntry) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry)) + "\n")

    def summarize(self) -> dict[str, object]:
        if not self.log_path.is_file():
            return {"total": 0, "success_rate": 0.0, "failure_counts": {}}
        rows = [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        total = len(rows)
        successes = sum(1 for r in rows if r["success"])
        counts: dict[str, int] = {}
        for r in rows:
            if not r["success"]:
                fm = r.get("failure_mode") or "other"
                counts[fm] = counts.get(fm, 0) + 1
        return {
            "total": total,
            "successes": successes,
            "success_rate": successes / max(1, total),
            "failure_counts": counts,
        }
