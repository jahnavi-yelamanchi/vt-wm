"""End-to-end integration test: synthetic HDF5 -> Dataset -> pretrain -> finetune -> rollout filter."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vtwm.config import load_config
from vtwm.data import VisuoTactileTrajectoryDataset, generate_synthetic_dataset
from vtwm.models import VisuoTactileWorldModel, build_policy
from vtwm.real import REAL_WORLD_TASKS, FailureModeLogger, RolloutLogEntry, sample_eval_perturbation
from vtwm.utils import load_checkpoint, save_checkpoint


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    h5_path = tmp_path / "synth.hdf5"
    stats = generate_synthetic_dataset(h5_path, num_episodes=4, episode_length=30, seed=7)
    assert "tactile_threshold" in stats

    # Dataset loading with data_fraction & tactile_mode
    ds_full = VisuoTactileTrajectoryDataset([h5_path], context_len=8, action_horizon=8, split="train", data_fraction=1.0)
    ds_half = VisuoTactileTrajectoryDataset([h5_path], context_len=8, action_horizon=8, split="train", data_fraction=0.5)
    ds_notac = VisuoTactileTrajectoryDataset([h5_path], context_len=8, action_horizon=8, split="train", tactile_mode="no_tactile")
    assert len(ds_half) < len(ds_full)
    assert torch.count_nonzero(ds_notac[0]["tactile_left_window"]) == 0

    loader = DataLoader(ds_full, batch_size=2, shuffle=True)
    batch = next(iter(loader))

    # Load config with inheritance + overrides
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(
        repo_root / "configs" / "pretrain_fast_gpu.yaml",
        overrides=[
            "model.encoders.rgb_init=scratch",
            "model.encoders.share_rgb_encoders=true",
            "model.trunk.num_layers=2",
            "model.trunk.context_len=8",
        ],
    )
    wm = VisuoTactileWorldModel(cfg.model)
    opt = torch.optim.AdamW(wm.parameters(), lr=1e-4)
    for _ in range(2):
        opt.zero_grad()
        loss, _ = wm.forward_pretrain(batch, use_actions=True)
        loss.backward()
        opt.step()

    ckpt_path = tmp_path / "wm.pt"
    save_checkpoint(ckpt_path, wm, step=2, config=cfg.to_dict(), extra={"action_stats": ds_full.action_stats})

    # Reload into VTWMDPPolicy + Diffusion head + rollout filter
    cfg_ft = load_config(
        repo_root / "configs" / "finetune_fast_gpu.yaml",
        overrides=[
            "model.encoders.rgb_init=scratch",
            "model.encoders.share_rgb_encoders=true",
            "model.trunk.num_layers=2",
            "model.trunk.context_len=8",
            "policy.unet_dims=[64,128,256]",
            "policy.num_inference_steps=4",
            "rollout_filter.num_candidates=4",
        ],
    )
    wm_reloaded = VisuoTactileWorldModel(cfg_ft.model)
    load_checkpoint(ckpt_path, model=wm_reloaded)
    policy = build_policy(cfg_ft.model, cfg_ft.policy, cfg_ft.rollout_filter, world_model=wm_reloaded)

    p_opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-4)
    for _ in range(2):
        p_opt.zero_grad()
        p_loss, _ = policy.compute_loss(
            batch,
            target_actions=batch["target_actions"],
            intended_contact=batch["intended_contact"],
        )
        p_loss.backward()
        p_opt.step()

    policy.eval()
    chosen, filt = policy.predict_action(
        batch,
        use_rollout_filter=True,
        energy_threshold=stats["tactile_threshold"],
    )
    assert chosen.shape == (2, 8, 7)
    assert filt is not None and filt.predicted_energies.shape == (2, 4)

    # Real-world task spec & failure logger sanity
    assert len(REAL_WORLD_TASKS) == 5
    pert = sample_eval_perturbation(seed=0)
    assert (pert["dx_m"] ** 2 + pert["dy_m"] ** 2) ** 0.5 <= 0.02 + 1e-6
    flog = FailureModeLogger(tmp_path / "real_eval.jsonl")
    flog.record(RolloutLogEntry("peg_in_hole", "vtwm_full", 0, False, 12.0, pert, "misalignment"))
    summary = flog.summarize()
    assert summary["total"] == 1
    assert summary["failure_counts"]["misalignment"] == 1
