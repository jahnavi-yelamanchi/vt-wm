#!/usr/bin/env python3
"""Evaluate a trained VT-WM policy (or BC baseline) in closed-loop LIBERO-T rollouts."""

from __future__ import annotations

import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop evaluation on LIBERO-T.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--num-rollouts", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--execute-steps", type=int, default=4, help="Open-loop steps per predicted chunk.")
    parser.add_argument("--use-rollout-filter", action="store_true")
    parser.add_argument("--zero-tactile-at-inference", action="store_true", help="Ablation 1 setting.")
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
    num_tasks = bm.get_num_tasks()
    if args.max_tasks is not None:
        num_tasks = min(num_tasks, args.max_tasks)

    results = {
        "suite": args.suite,
        "checkpoint": args.checkpoint,
        "policy_mode": cfg.policy.policy_mode,
        "use_rollout_filter": args.use_rollout_filter,
        "zero_tactile_at_inference": args.zero_tactile_at_inference,
        "num_rollouts_per_task": args.num_rollouts,
        "tasks": {},
    }

    total_success = 0
    total_episodes = 0
    filter_latencies_ms: list[float] = []

    for task_idx in range(num_tasks):
        task = bm.get_task(task_idx)
        bddl_file = bddl_root / task.problem_folder / task.bddl_file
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

            for _ in range(args.max_steps):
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
                    break
                if done:
                    break

            task_success += int(success)
            total_success += int(success)
            total_episodes += 1

        env.close()
        rate = 100.0 * task_success / max(1, args.num_rollouts)
        results["tasks"][task.name] = {
            "success_count": task_success,
            "num_rollouts": args.num_rollouts,
            "success_rate_pct": round(rate, 2),
            "avg_rejected_per_query": round(task_rejected / max(1, task_queries), 3),
        }
        print(f"[{args.suite}] {task.name}: {task_success}/{args.num_rollouts} ({rate:.1f}%)")

    results["overall_success_rate_pct"] = round(100.0 * total_success / max(1, total_episodes), 2)
    if filter_latencies_ms:
        results["mean_query_latency_ms"] = round(float(np.mean(filter_latencies_ms)), 2)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {out_path} (overall={results['overall_success_rate_pct']:.2f}%)")


if __name__ == "__main__":
    main()
