#!/usr/bin/env python3
"""Evaluate a trained VT-WM policy (or BC baseline) in closed-loop LIBERO-T rollouts."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from vtwm.config import config_from_dict, resolve_device
from vtwm.models import VisuoTactileWorldModel, build_policy
from vtwm.sim import LiberoTEnv
from vtwm.utils import load_checkpoint, set_seed


def _stack_obs_window(
    buf: deque[dict[str, np.ndarray]],
    context_len: int,
    device: torch.device,
    use_symlog: bool = False,
) -> dict[str, torch.Tensor]:
    items = list(buf)
    if len(items) < context_len:
        pad = [items[0]] * (context_len - len(items))
        items = pad + items
    rgb3 = np.stack([o["rgb_third"] for o in items], axis=0)
    rgbw = np.stack([o["rgb_wrist"] for o in items], axis=0)
    depth = np.stack([o["depth_third"] for o in items], axis=0)
    proprio = np.stack([o["proprio"] for o in items], axis=0)
    tl = np.stack([o["tactile_left_window"] for o in items], axis=0)
    tr = np.stack([o["tactile_right_window"] for o in items], axis=0)
    t30 = np.stack([o["tactile_30d"] for o in items], axis=0)
    if use_symlog:
        tl = np.sign(tl) * np.log1p(np.abs(tl))
        tr = np.sign(tr) * np.log1p(np.abs(tr))
        t30 = np.sign(t30) * np.log1p(np.abs(t30))

    return {
        "rgb_third": torch.from_numpy(rgb3).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255.0,
        "rgb_wrist": torch.from_numpy(rgbw).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255.0,
        "depth": torch.from_numpy(depth).permute(0, 3, 1, 2).float().unsqueeze(0).to(device),
        "proprio": torch.from_numpy(proprio).float().unsqueeze(0).to(device),
        "tactile_left_window": torch.from_numpy(tl).float().unsqueeze(0).to(device),
        "tactile_right_window": torch.from_numpy(tr).float().unsqueeze(0).to(device),
        "tactile_30d": torch.from_numpy(t30).float().unsqueeze(0).to(device),
    }


def _save_rollout_video(frames: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
    import cv2

    if not frames:
        return
    h, w = frames[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_mp4 = Path(tmp) / "raw.mp4"
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_mp4),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "27", "-preset", "medium", "-movflags", "+faststart", "-an",
                str(out_path),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _render_hud_frame(
    obs: dict[str, np.ndarray],
    label: str,
    step_idx: int,
    success: bool,
) -> np.ndarray:
    import cv2

    p3 = cv2.resize(obs["rgb_third"], (224, 224))
    pw = cv2.resize(obs["rgb_wrist"], (224, 224))
    canvas = np.zeros((256, 448, 3), dtype=np.uint8)
    canvas[:32, :] = (38, 50, 56)
    canvas[32:, :224] = p3
    canvas[32:, 224:] = pw
    tac_sym = np.sign(obs["tactile_30d"]) * np.log1p(np.abs(obs["tactile_30d"]))
    en = float(np.linalg.norm(tac_sym))
    status = "SUCCESS" if success else f"t={step_idx:03d} |E|={en:.2f}"
    col = (15, 118, 110) if success else (240, 244, 248)
    cv2.putText(canvas, label[:34], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, status, (315, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop evaluation on LIBERO-T.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--num-rollouts", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--task-indices", type=int, nargs="*", default=None)
    parser.add_argument("--execute-steps", type=int, default=4, help="Open-loop steps per predicted chunk.")
    parser.add_argument("--use-rollout-filter", action="store_true")
    parser.add_argument("--zero-tactile-at-inference", action="store_true", help="Ablation 1 setting.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--record-video-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default="outputs/eval_libero_t.json")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(resolve_device("auto"))
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    cfg = config_from_dict(ckpt["config"])
    extra = ckpt.get("extra") or {}
    action_stats = extra.get("action_stats")
    task_thresholds = extra.get("task_thresholds") or {}

    wm = VisuoTactileWorldModel(cfg.model) if cfg.policy.policy_mode in ("vtwm_frozen", "vtwm_unfrozen") else None
    policy = build_policy(cfg.model, cfg.policy, cfg.rollout_filter, world_model=wm).to(device)
    policy.load_state_dict(ckpt["model_state_dict"], strict=True)
    policy.eval()

    from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]

    bm = benchmark.get_benchmark_dict()[args.suite]()
    bddl_root = Path(get_libero_path("bddl_files"))
    all_indices = list(range(bm.get_num_tasks()))
    if args.task_indices is not None:
        task_indices = [i for i in args.task_indices if 0 <= i < len(all_indices)]
    elif args.max_tasks is not None:
        task_indices = all_indices[: args.max_tasks]
    else:
        task_indices = all_indices

    results = {
        "suite": args.suite,
        "checkpoint": args.checkpoint,
        "policy_mode": cfg.policy.policy_mode,
        "use_rollout_filter": args.use_rollout_filter,
        "zero_tactile_at_inference": args.zero_tactile_at_inference,
        "num_rollouts_per_task": args.num_rollouts,
        "tasks": {},
        "errors": {},
    }

    total_success = 0
    total_episodes = 0
    filter_latencies_ms: list[float] = []
    video_dir = Path(args.record_video_dir) if args.record_video_dir else None

    for task_idx in task_indices:
        task = bm.get_task(task_idx)
        bddl_file = bddl_root / task.problem_folder / task.bddl_file
        env = None
        try:
            raw_env = OffScreenRenderEnv(
                bddl_file_name=str(bddl_file),
                camera_heights=cfg.model.encoders.rgb_size,
                camera_widths=cfg.model.encoders.rgb_size,
                camera_depths=True,
            )
            env = LiberoTEnv(raw_env, rgb_size=cfg.model.encoders.rgb_size)
            init_states = bm.get_task_init_states(task_idx)
            task_thresh = task_thresholds.get(task.name, cfg.rollout_filter.default_tactile_threshold)

            task_success = 0
            task_rejected = 0
            task_queries = 0
            best_video_frames: list[np.ndarray] | None = None

            for ep_idx in range(args.num_rollouts):
                obs = env.reset()
                if init_states is not None and len(init_states) > 0:
                    raw_init_obs = env.env.set_init_state(init_states[ep_idx % len(init_states)])
                    if isinstance(raw_init_obs, dict):
                        sim = env._get_sim()
                        if sim is not None:
                            env.sensor.reset()
                            env.sensor.sample_from_mujoco(sim.model._model, sim.data._data, force=True)
                        obs = env._format_obs(raw_init_obs)
                buf: deque[dict[str, np.ndarray]] = deque(maxlen=cfg.data.context_len)
                buf.append(obs)
                action_queue: deque[np.ndarray] = deque()
                done = False
                success = False
                record_this = video_dir is not None and (ep_idx == 0 or best_video_frames is None)
                ep_frames: list[np.ndarray] = []

                for step_idx in range(args.max_steps):
                    if record_this and (step_idx % 2 == 0):
                        ep_frames.append(_render_hud_frame(obs, task.name, step_idx, success))
                    if not action_queue:
                        obs_batch = _stack_obs_window(
                            buf,
                            cfg.data.context_len,
                            device,
                            use_symlog=cfg.data.tactile_symlog,
                        )
                        t0 = time.perf_counter()
                        chunk, filt = policy.predict_action(
                            obs_batch,
                            use_rollout_filter=args.use_rollout_filter,
                            energy_threshold=task_thresh,
                            zero_tactile=args.zero_tactile_at_inference,
                        )
                        if args.use_rollout_filter:
                            filter_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                        chunk_np = chunk[0].cpu().numpy()
                        if action_stats is not None:
                            chunk_np = chunk_np * action_stats["std"] + action_stats["mean"]
                        for a in chunk_np[: args.execute_steps]:
                            action_queue.append(a)
                        if filt is not None:
                            task_rejected += int(filt.num_rejected[0].item())
                            task_queries += 1

                    act = action_queue.popleft()
                    obs, reward, done, info = env.step(act)
                    buf.append(obs)
                    if reward >= 1.0 or info.get("success", False):
                        success = True
                        if record_this:
                            ep_frames.append(_render_hud_frame(obs, task.name, step_idx + 1, True))
                        break
                    if done:
                        break

                if record_this and (success or best_video_frames is None):
                    best_video_frames = ep_frames

                task_success += int(success)
                total_success += int(success)
                total_episodes += 1

            if video_dir is not None and best_video_frames:
                _save_rollout_video(best_video_frames, video_dir / f"{args.suite}_task{task_idx}_{task.name[:32]}.mp4")

            rate = 100.0 * task_success / max(1, args.num_rollouts)
            results["tasks"][task.name] = {
                "task_idx": task_idx,
                "success_count": task_success,
                "num_rollouts": args.num_rollouts,
                "success_rate_pct": round(rate, 2),
                "avg_rejected_per_query": round(task_rejected / max(1, task_queries), 3),
            }
            print(f"[{args.suite}] #{task_idx} {task.name}: {task_success}/{args.num_rollouts} ({rate:.1f}%)")
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[{args.suite}] ERROR on #{task_idx} {task.name}: {msg}")
            results["errors"][task.name] = msg
            if not args.continue_on_error:
                raise
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    results["overall_success_rate_pct"] = round(100.0 * total_success / max(1, total_episodes), 2)
    results["total_success"] = total_success
    results["total_episodes"] = total_episodes
    if filter_latencies_ms:
        results["mean_query_latency_ms"] = round(float(np.mean(filter_latencies_ms)), 2)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {out_path} ({total_success}/{total_episodes} = {results['overall_success_rate_pct']:.2f}%)")


if __name__ == "__main__":
    main()
