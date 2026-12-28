#!/usr/bin/env python3
"""Finetune a Diffusion Policy head (or Scratch/R3M BC baseline) on top of VT-WM."""

from __future__ import annotations

import argparse
import glob
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vtwm.config import load_config, resolve_device
from vtwm.data import VisuoTactileTrajectoryDataset
from vtwm.models import VisuoTactileWorldModel, build_policy
from vtwm.utils import MetricsLogger, load_checkpoint, save_checkpoint, set_seed


def _expand_data_paths(inputs: list[str]) -> list[str]:
    paths: list[str] = []
    for item in inputs:
        matches = sorted(glob.glob(item))
        if matches:
            paths.extend(matches)
        elif Path(item).is_dir():
            paths.extend(sorted(str(p) for p in Path(item).rglob("*.hdf5")))
        else:
            paths.append(item)
    return sorted(set(paths))


def _cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _autocast_ctx(device: torch.device, precision: str):
    if precision == "fp32" or device.type == "cpu":
        return nullcontext()
    if precision == "bf16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def main() -> None:
    parser = argparse.ArgumentParser(description="Finetune VT-WM Diffusion Policy or BC baseline.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data", type=str, nargs="*", default=None)
    parser.add_argument("--pretrain-ckpt", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--override", type=str, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    if args.data:
        cfg.data.paths = _expand_data_paths(args.data)
    if args.output_dir:
        cfg.train.output_dir = args.output_dir
    if not cfg.data.paths:
        raise ValueError("No training data paths provided. Pass --data <hdf5...>.")

    set_seed(cfg.train.seed)
    device = torch.device(resolve_device(cfg.train.device))
    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(output_dir, filename="finetune_metrics.jsonl")

    train_ds = VisuoTactileTrajectoryDataset(
        paths=cfg.data.paths,
        context_len=cfg.data.context_len,
        action_horizon=cfg.policy.action_horizon,
        split="train",
        val_fraction=cfg.data.val_fraction,
        data_fraction=cfg.data.data_fraction,
        tactile_mode=cfg.data.tactile_mode,
        tactile_symlog=cfg.data.tactile_symlog,
        augment_images=cfg.data.augment_images,
        seed=cfg.data.seed,
    )
    val_ds = VisuoTactileTrajectoryDataset(
        paths=cfg.data.paths,
        context_len=cfg.data.context_len,
        action_horizon=cfg.policy.action_horizon,
        split="val",
        val_fraction=cfg.data.val_fraction,
        data_fraction=1.0,
        tactile_mode=cfg.data.tactile_mode,
        tactile_symlog=cfg.data.tactile_symlog,
        augment_images=False,
        action_stats=train_ds.action_stats,
        seed=cfg.data.seed,
    )

    pin = cfg.data.pin_memory and device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.train.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=pin,
        drop_last=len(train_ds) >= cfg.train.batch_size and cfg.train.batch_size > 1,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(cfg.train.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=pin,
    )

    wm = None
    if cfg.policy.policy_mode in ("vtwm_frozen", "vtwm_unfrozen"):
        wm = VisuoTactileWorldModel(cfg.model)
        if args.pretrain_ckpt:
            ckpt = load_checkpoint(args.pretrain_ckpt, model=wm, map_location="cpu", strict=False)
            print(f"Loaded pretrained VT-WM from {args.pretrain_ckpt} (step={ckpt.get('step')})")
    policy = build_policy(cfg.model, cfg.policy, cfg.rollout_filter, world_model=wm).to(device)

    param_groups = []
    head_params = [p for n, p in policy.named_parameters() if p.requires_grad and not n.startswith("world_model.")]
    wm_trunk_params = [
        p
        for n, p in policy.named_parameters()
        if p.requires_grad and n.startswith("world_model.") and ".encoders." not in n
    ]
    wm_enc_params = [
        p for n, p in policy.named_parameters() if p.requires_grad and n.startswith("world_model.encoders.")
    ]
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.train.lr_head, "base_lr": cfg.train.lr_head})
    if wm_trunk_params:
        param_groups.append({"params": wm_trunk_params, "lr": cfg.train.lr_trunk, "base_lr": cfg.train.lr_trunk})
    if wm_enc_params:
        param_groups.append({"params": wm_enc_params, "lr": cfg.train.lr_encoders, "base_lr": cfg.train.lr_encoders})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.train.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.train.mixed_precision == "fp16" and device.type == "cuda"))

    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(
        f"Policy ({cfg.policy.policy_mode}) on {device} | trainable_params={trainable:,} | "
        f"data_fraction={cfg.data.data_fraction} | train_windows={len(train_ds)}"
    )

    train_iter = iter(train_loader)
    policy.train()

    for step in range(cfg.train.total_steps):
        for group in optimizer.param_groups:
            group["lr"] = _cosine_lr(step, cfg.train.warmup_steps, cfg.train.total_steps, group["base_lr"])

        optimizer.zero_grad(set_to_none=True)
        accum_metrics: dict[str, float] = {}

        for _ in range(cfg.train.grad_accum_steps):
            try:
                raw_batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                raw_batch = next(train_iter)

            batch = _move_batch(raw_batch, device)
            with _autocast_ctx(device, cfg.train.mixed_precision):
                loss, metrics = policy.compute_loss(
                    batch,
                    target_actions=batch["target_actions"],
                    intended_contact=batch.get("intended_contact"),
                )
                scaled_loss = loss / cfg.train.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            for k, v in metrics.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + float(v.item()) / cfg.train.grad_accum_steps

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % cfg.train.log_every == 0 or step == 0 or (step + 1) == cfg.train.total_steps:
            accum_metrics["lr_head"] = optimizer.param_groups[0]["lr"]
            logger.log(step + 1, accum_metrics, split="train")

        if (step + 1) % cfg.train.eval_every == 0 or (step + 1) == cfg.train.total_steps:
            policy.eval()
            val_sums: dict[str, float] = {}
            val_count = 0
            with torch.no_grad():
                for b_idx, raw_batch in enumerate(val_loader):
                    if b_idx >= cfg.train.max_val_batches:
                        break
                    batch = _move_batch(raw_batch, device)
                    with _autocast_ctx(device, cfg.train.mixed_precision):
                        _, v_metrics = policy.compute_loss(
                            batch,
                            target_actions=batch["target_actions"],
                            intended_contact=batch.get("intended_contact"),
                        )
                    for k, v in v_metrics.items():
                        val_sums[k] = val_sums.get(k, 0.0) + float(v.item())
                    val_count += 1
            if val_count > 0:
                logger.log(step + 1, {k: v / val_count for k, v in val_sums.items()}, split="val")
            policy.train()

        if (step + 1) % cfg.train.save_every == 0:
            save_checkpoint(
                output_dir / f"policy_step_{step + 1}.pt",
                model=policy,
                optimizer=optimizer,
                step=step + 1,
                config=cfg.to_dict(),
                extra={"action_stats": train_ds.action_stats, "task_thresholds": train_ds.task_thresholds},
            )

    final_path = save_checkpoint(
        output_dir / "policy_final.pt",
        model=policy,
        optimizer=optimizer,
        step=cfg.train.total_steps,
        config=cfg.to_dict(),
        extra={"action_stats": train_ds.action_stats, "task_thresholds": train_ds.task_thresholds},
    )
    print(f"Finetuning complete. Final policy saved to {final_path}")


if __name__ == "__main__":
    main()
