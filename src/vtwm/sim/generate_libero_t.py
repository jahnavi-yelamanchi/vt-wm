"""Replay official LIBERO demonstration HDF5s in MuJoCo to generate LIBERO-T datasets (Section 5.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from tqdm import tqdm

from vtwm.data.schema import (
    DEFAULT_CAMERA_FPS,
    DEFAULT_RGB_SIZE,
    DEFAULT_TACTILE_FPS,
    EpisodeData,
    finalize_dataset_attributes,
    write_episode_to_hdf5,
)
from vtwm.sim.libero_t_env import _extract_proprio_21d, _resize_image
from vtwm.sim.libero_t_sensor import SimulatedTactileSensor


def _find_task_bddl_and_hdf5(
    libero_datasets_root: Path,
    suite: str,
    task_name: str,
) -> tuple[Path, Path]:
    """Locate official LIBERO demo HDF5 for a given suite & task name."""
    suite_dir = libero_datasets_root / suite
    candidates = sorted(suite_dir.glob(f"*{task_name}*.hdf5"))
    if not candidates:
        raise FileNotFoundError(f"No HDF5 demo matching {task_name!r} found under {suite_dir}")
    demo_path = candidates[0]

    # Resolve BDDL path via installed `libero` package
    from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]

    bm = benchmark.get_benchmark_dict()[suite]()
    bddl_root = Path(get_libero_path("bddl_files"))
    for i in range(bm.get_num_tasks()):
        task = bm.get_task(i)
        if task.name == task_name:
            return bddl_root / task.problem_folder / task.bddl_file, demo_path
    raise FileNotFoundError(f"Task {task_name!r} not found in LIBERO suite {suite!r}.")


def convert_suite_to_libero_t(
    suite: str,
    output_dir: str | Path,
    libero_datasets_root: str | Path | None = None,
    max_tasks: int | None = None,
    max_demos_per_task: int | None = None,
    rgb_size: int = DEFAULT_RGB_SIZE,
    tactile_substeps: int = 3,
    compression: str | None = "gzip",
) -> dict[str, Any]:
    """Convert a LIBERO suite into canonical LIBERO-T HDF5 datasets with simulated tactile."""
    from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]

    out_root = Path(output_dir) / suite
    out_root.mkdir(parents=True, exist_ok=True)
    datasets_root = Path(libero_datasets_root or get_libero_path("datasets"))
    bddl_root = Path(get_libero_path("bddl_files"))

    bm = benchmark.get_benchmark_dict()[suite]()
    num_tasks = bm.get_num_tasks()
    if max_tasks is not None:
        num_tasks = min(num_tasks, max_tasks)

    summary: dict[str, Any] = {"suite": suite, "tasks": {}}
    sensor = SimulatedTactileSensor()

    for task_idx in range(num_tasks):
        task = bm.get_task(task_idx)
        task_name = task.name
        bddl_file = bddl_root / task.problem_folder / task.bddl_file
        demo_hdf5 = datasets_root / bm.get_task_demonstration(task_idx)
        if not demo_hdf5.is_file():
            matches = list((datasets_root / suite).glob(f"*{task_name}*.hdf5"))
            if not matches:
                print(f"[skip] Missing demo HDF5 for {suite}/{task_name}: {demo_hdf5}")
                continue
            demo_hdf5 = matches[0]

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_file),
            camera_heights=rgb_size,
            camera_widths=rgb_size,
            camera_depths=True,
        )
        out_hdf5 = out_root / f"{task_name}.hdf5"

        with h5py.File(demo_hdf5, "r") as src, h5py.File(out_hdf5, "w") as dst:
            demo_keys = sorted(src["data"].keys())
            if max_demos_per_task is not None:
                demo_keys = demo_keys[:max_demos_per_task]

            # Reset once per task environment to avoid robosuite/EGL render context leaks.
            env.reset()
            for demo_key in tqdm(demo_keys, desc=f"{suite}/{task_name}"):
                src_ep = src["data"][demo_key]
                states = src_ep["states"][:]
                actions = src_ep["actions"][:].astype(np.float32)

                sensor.reset()
                sim = env.sim

                rgb3_list, rgbw_list, d3_list = [], [], []
                prop_list, tl_list, tr_list, t30_list, cl_list = [], [], [], [], []

                for t_idx in range(len(actions)):
                    sim.set_state_from_flattened(states[t_idx])
                    sim.forward()
                    # Advance sensor ring buffer with contacts at this state
                    for s_i in range(tactile_substeps):
                        sensor.sample_from_mujoco(
                            sim.model._model,
                            sim.data._data,
                            force=(s_i == tactile_substeps - 1),
                        )
                    raw_obs = env.env._get_observations(force_update=True)
                    rgb3_list.append(_resize_image(np.flipud(raw_obs["agentview_image"]), rgb_size))
                    rgbw_list.append(
                        _resize_image(np.flipud(raw_obs["robot0_eye_in_hand_image"]), rgb_size)
                    )
                    depth = np.flipud(raw_obs["agentview_depth"])
                    if depth.ndim == 2:
                        depth = depth[..., None]
                    d3_list.append(_resize_image(depth.astype(np.float32), rgb_size))
                    prop_list.append(_extract_proprio_21d(raw_obs))
                    tac = sensor.get_observation()
                    tl_list.append(tac["tactile_left_window"])
                    tr_list.append(tac["tactile_right_window"])
                    t30_list.append(tac["tactile_30d"])
                    cl_list.append(int(tac["contact_label"]))

                ep = EpisodeData(
                    rgb_third=np.stack(rgb3_list, axis=0),
                    rgb_wrist=np.stack(rgbw_list, axis=0),
                    depth_third=np.stack(d3_list, axis=0),
                    proprio=np.stack(prop_list, axis=0),
                    tactile_left_window=np.stack(tl_list, axis=0),
                    tactile_right_window=np.stack(tr_list, axis=0),
                    tactile_30d=np.stack(t30_list, axis=0),
                    contact_label=np.array(cl_list, dtype=np.int64),
                    intended_contact=np.zeros(len(actions), dtype=np.int64),
                    actions=actions,
                    task_name=task_name,
                )
                write_episode_to_hdf5(dst, demo_key, ep, compression=compression)
                dst.flush()

            stats = finalize_dataset_attributes(
                dst,
                task_name=task_name,
                fps=DEFAULT_CAMERA_FPS,
                tactile_fps=DEFAULT_TACTILE_FPS,
                extra_attrs={"suite": suite, "source_hdf5": str(demo_hdf5)},
            )
            stats["num_episodes"] = len(demo_keys)
            stats["hdf5_path"] = str(out_hdf5)
            summary["tasks"][task_name] = stats

        env.close()

    # Rank tasks by mean tactile energy (for Table 5.2 contact-rich vs contact-light split)
    ranked = sorted(
        summary["tasks"].items(),
        key=lambda kv: kv[1]["tactile_mean_energy"],
        reverse=True,
    )
    summary["ranked_by_tactile_energy"] = [k for k, _ in ranked]

    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LIBERO-T HDF5 datasets from official LIBERO demos.")
    parser.add_argument(
        "--suite",
        type=str,
        default="libero_10",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
    )
    parser.add_argument("--output-dir", type=str, default="data/libero_t")
    parser.add_argument("--libero-datasets-root", type=str, default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-demos-per-task", type=int, default=None)
    parser.add_argument("--rgb-size", type=int, default=DEFAULT_RGB_SIZE)
    parser.add_argument("--compression", type=str, default="lzf", choices=["gzip", "lzf", "none"])
    args = parser.parse_args()

    comp = None if args.compression == "none" else args.compression
    summary = convert_suite_to_libero_t(
        suite=args.suite,
        output_dir=args.output_dir,
        libero_datasets_root=args.libero_datasets_root,
        max_tasks=args.max_tasks,
        max_demos_per_task=args.max_demos_per_task,
        rgb_size=args.rgb_size,
        compression=comp,
    )
    print(f"Saved LIBERO-T summary for {len(summary['tasks'])} tasks.")


if __name__ == "__main__":
    main()
