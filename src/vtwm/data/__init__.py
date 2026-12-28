"""Data schema, dataset, and synthetic trajectory generator."""

from vtwm.data.dataset import VisuoTactileTrajectoryDataset
from vtwm.data.schema import (
    EpisodeData,
    align_streams_to_camera_timestamps,
    build_tactile_windows,
    calibrate_anyskin,
    finalize_dataset_attributes,
    write_episode_to_hdf5,
)
from vtwm.data.synthetic import generate_synthetic_dataset

__all__ = [
    "EpisodeData",
    "VisuoTactileTrajectoryDataset",
    "align_streams_to_camera_timestamps",
    "build_tactile_windows",
    "calibrate_anyskin",
    "finalize_dataset_attributes",
    "write_episode_to_hdf5",
    "generate_synthetic_dataset",
]
