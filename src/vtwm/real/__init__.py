"""Real-world Franka + AnySkin + RealSense interfaces (Section 5.3, Appendix A.2)."""

from vtwm.real.anyskin import AnySkinConfig, AnySkinStream
from vtwm.real.franka_teleop import TeleopConfig, record_aligned_episode
from vtwm.real.realsense import RealSenseCamera, RealSenseConfig
from vtwm.real.tasks import (
    REAL_WORLD_TASKS,
    FailureModeLogger,
    RealWorldTaskSpec,
    RolloutLogEntry,
    sample_eval_perturbation,
)

__all__ = [
    "AnySkinConfig",
    "AnySkinStream",
    "RealSenseConfig",
    "RealSenseCamera",
    "TeleopConfig",
    "record_aligned_episode",
    "REAL_WORLD_TASKS",
    "RealWorldTaskSpec",
    "RolloutLogEntry",
    "FailureModeLogger",
    "sample_eval_perturbation",
]
