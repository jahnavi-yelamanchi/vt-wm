# Visuo-Tactile World Models for Dexterous Manipulation (`vt-wm`)

Official public code release for the NYU Tandon School of Engineering Master's Thesis:

> **Visuo-Tactile World Models for Dexterous Manipulation: From Simulation Benchmarks to Real-World Skin Sensing**  
> **Jahnavi Yelamanchi** — May 2026  
> Advisors: Prof. Ludovic Righetti & Prof. Lerrel Pinto  
> Department of Electrical and Computer Engineering, New York University

[![Project Page](https://img.shields.io/badge/Project_Page-vt--wm-209cee.svg)](https://jahnavi-yelamanchi.github.io/vt-wm/)
[![CI](https://github.com/jahnavi-yelamanchi/vt-wm/actions/workflows/ci.yml/badge.svg)](https://github.com/jahnavi-yelamanchi/vt-wm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jahnavi-yelamanchi/vt-wm)](https://github.com/jahnavi-yelamanchi/vt-wm/releases/tag/v0.2.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[Project Page](https://jahnavi-yelamanchi.github.io/vt-wm/)** · **[LIBERO-T Full Corpus (40 tasks, 20.3 GB)](https://drive.google.com/drive/folders/1BGoGWsuWfg6PyXM7O4swT0MJhdYh3bCl)** · **[Pretrained Checkpoints](https://drive.google.com/drive/folders/13AgCd-7rV_BC9P6uAWzn1u6-974lZLZY)** · **[Release v0.2.0](https://github.com/jahnavi-yelamanchi/vt-wm/releases/tag/v0.2.0)**

---

## Overview

Vision-only manipulation policies struggle when contact is the dominant signal (occluded handles, insertion, zippers, deformable cloth). **VT-WM** learns a continuous-latent **visuo-tactile world model** over heterogeneous sensory streams:

<p align="center">
  <img src="docs/static/images/architecture.png" alt="VT-WM Architecture Overview" width="100%">
</p>

### Observation Modalities (Table 4.1)

| Modality | Source | Rate | Per-step shape | Encoder |
|---|---|---:|---|---|
| RGB (3rd person) | RealSense D435i / LIBERO | 30 Hz | `224×224×3` | ResNet-18 (R3M init) + MLP `[512→512]` |
| RGB (wrist) | RealSense D435i / LIBERO | 30 Hz | `224×224×3` | ResNet-18 (R3M init) + MLP `[512→512]` |
| Depth (3rd person) | RealSense D435i / LIBERO | 30 Hz | `224×224×1` | 4-conv CNN + MLP `[64→512]` |
| Proprioception | Franka FCI / robosuite | 100 Hz → 30 Hz | `21` | MLP `[21→256→512]` |
| Tactile (left) | AnySkin / LIBERO-T | 100 Hz (raw 320 ms) | `32×15` | 1D causal CNN (k=5, 32-64-128) + MLP `[256→512]` |
| Tactile (right) | AnySkin / LIBERO-T | 100 Hz (raw 320 ms) | `32×15` | 1D causal CNN (k=5, 32-64-128) + MLP `[256→512]` |

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/jahnavi-yelamanchi/vt-wm.git
cd vt-wm
pip install -e ".[dev]"

# Optional extras:
pip install -e ".[sim]"    # MuJoCo + robosuite + LIBERO-T generation/eval
pip install -e ".[mamba]"  # CUDA mamba-ssm backend (otherwise pure-PyTorch CausalSSMBlock is used)
pip install -e ".[real]"   # Intel RealSense D435i + serial hardware interfaces
```

### 2. Run tests

```bash
pytest -v
```

### 3. Local synthetic end-to-end smoke test (no GPU or MuJoCo required)

```bash
python scripts/generate_synthetic_data.py --out data/synth.hdf5 --num-episodes 6 --length 36

python scripts/pretrain.py \
  --config configs/pretrain_fast_gpu.yaml \
  --data data/synth.hdf5 \
  --output-dir outputs/smoke_pretrain \
  --override train.total_steps=5 train.batch_size=2 train.device=cpu train.mixed_precision=fp32 model.encoders.rgb_init=scratch

python scripts/finetune.py \
  --config configs/finetune_fast_gpu.yaml \
  --data data/synth.hdf5 \
  --pretrain-ckpt outputs/smoke_pretrain/checkpoint_final.pt \
  --output-dir outputs/smoke_finetune \
  --override train.total_steps=5 train.batch_size=2 train.device=cpu train.mixed_precision=fp32
```

---

## Reproducing LIBERO-T & Ablations

### Generate LIBERO-T from official LIBERO demos

Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and download the official demonstrations, then convert any suite (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`):

```bash
python scripts/generate_libero_t.py --suite libero_10 --output-dir data/libero_t
```

Each task produces a canonical HDF5 file containing `rgb_third`, `rgb_wrist`, `depth_third`, `proprio`, 100 Hz raw `tactile_{left,right}_window` (`32×15`), calibrated `tactile_30d`, binary `contact_label`, and `intended_contact` labels (energy exceeding `median + 1.0 * std` for ≥ 200 ms, Appendix A.1.5).

### Pretrain & Finetune

```bash
# Thesis-scale hyperparameters (Table A.3: 200k steps, batch 256, bf16)
python scripts/pretrain.py --config configs/pretrain_thesis_full.yaml --data "data/libero_t/*/*.hdf5"

# Single-GPU fast run
python scripts/pretrain.py --config configs/pretrain_fast_gpu.yaml --data "data/libero_t/libero_10/*.hdf5"

# Finetune Diffusion Policy head (frozen VT-WM + ContactPhaseClassifier)
python scripts/finetune.py \
  --config configs/finetune_thesis_full.yaml \
  --data "data/libero_t/libero_10/*.hdf5" \
  --pretrain-ckpt outputs/pretrain_thesis_full/checkpoint_final.pt

# Closed-loop LIBERO-T evaluation with 1-step rollout filter
python scripts/eval_libero_t.py \
  --checkpoint outputs/finetune_thesis_full/policy_final.pt \
  --suite libero_10 \
  --num-rollouts 10 \
  --use-rollout-filter
```

### Ablation Configs

| Ablation | Config |
|---|---|
| No tactile (Table 5.1, 5.5) | `configs/ablations/no_tactile.yaml` |
| No contrastive loss (Table 5.6) | `configs/ablations/no_contrastive.yaml` |
| No masked prediction loss (Table 5.6) | `configs/ablations/no_masked.yaml` |
| No reconstruction loss (Table 5.6) | `configs/ablations/no_reconstruction.yaml` |
| Transformer-6L trunk (Table 5.8) | `configs/ablations/transformer_6l.yaml` |
| Mamba-12L trunk (Table 5.8) | `configs/ablations/mamba_12l.yaml` |
| Scratch BC baseline (Table 5.1) | `configs/ablations/scratch_bc.yaml` |
| R3M BC baseline (Table 5.1) | `configs/ablations/r3m_bc.yaml` |
| Data scaling 25/50/75/100% (Table 5.7) | `--override data.data_fraction=0.25` |
| Tactile at train only (Table 5.5) | `--zero-tactile-at-inference` in `eval_libero_t.py` |

---

## Real-World Franka + AnySkin Pipeline

See `src/vtwm/real/` for modular, mock-testable interfaces matching Section 5.3 and Appendix A.2:

- `anyskin.py`: 100 Hz magnetometer streaming, gripper-open baseline calibration, and 32-sample history buffer
- `realsense.py`: Dual Intel RealSense D435i aligned RGB-D capture (`640×480 → 224×224` at 30 Hz)
- `franka_teleop.py`: Asynchronous stream alignment (`1 kHz → 100 Hz → 30 Hz`) and canonical HDF5 writer
- `tasks.py`: Specifications for all 5 real-world tasks (`peg_in_hole`, `usb_insertion`, `drawer_occluded_handle`, `cloth_folding`, `zipper_closing`), ±2 cm / ±15° evaluation perturbation sampler, and Table 5.4 failure-mode logger

---

## Thesis Headline Results

### Table 5.1 — LIBERO Success Rates (%, mean ± std over 3 seeds, 100 rollouts/task)

| Method | Spatial | Object | Goal | Long | Avg |
|---|---:|---:|---:|---:|---:|
| Scratch BC | 48.3 ± 2.1 | 52.7 ± 1.8 | 44.9 ± 2.4 | 24.6 ± 3.1 | 42.6 |
| R3M BC | 63.8 ± 1.6 | 68.4 ± 1.4 | 58.2 ± 1.9 | 36.1 ± 2.5 | 56.6 |
| VT-WM (no tactile) BC | 69.5 ± 1.3 | 72.9 ± 1.5 | 62.7 ± 1.7 | 40.4 ± 2.2 | 61.4 |
| **VT-WM (full) BC** | **74.1 ± 1.2** | **76.3 ± 1.3** | **67.9 ± 1.5** | **46.2 ± 2.0** | **66.1** |

### Table 5.3 — Real-World Franka + AnySkin (%, 25 rollouts/cell)

| Method | Peg | USB | Drawer | Cloth | Zipper | Avg |
|---|---:|---:|---:|---:|---:|---:|
| Vision-only BC | 60 | 44 | 24 | 36 | 28 | 38 |
| ACT | 64 | 48 | 28 | 40 | 32 | 42 |
| Diffusion Policy | 68 | 52 | 32 | 44 | 36 | 46 |
| VT-WM (vision only) | 72 | 56 | 40 | 48 | 40 | 51 |
| VT-WM (full) | 84 | 72 | 60 | 60 | 52 | 61 |
| **VT-WM (full) + rollout filter** | **84** | **76** | **60** | **60** | **56** | **63** |

---

## Released Datasets & Checkpoints

Generated and verified on a single **NVIDIA RTX 4090 (24.6 GB VRAM, `bf16`)**:

- **Google Drive folder** (public read-only):  
  https://drive.google.com/drive/folders/1BGoGWsuWfg6PyXM7O4swT0MJhdYh3bCl
- **LIBERO-T (`libero_10` / LIBERO-Long)**: all 10 tasks × 20 demos = **200 trajectories** (`7.9 GB`, `lzf` HDF5) with real MuJoCo fingertip contact forces, `contact_label` (> 2.5 N above the ~1.37 N 30-D noise floor), and `symlog` `intended_contact` labels (≥ 200 ms sustained contact).
- **Training run**:
  - VT-WM Pretraining (`3,000` steps, `46,650` train / `4,911` val windows, `tactile_symlog=true`, ImageNet ResNet-18 init): final val `rec_rgb_third=0.0065`, `rec_rgb_wrist=0.0083`, `rec_depth=0.0001`, `rec_proprio=0.0010`, `rec_tactile=0.0708`.
  - VT-WM Diffusion Policy Finetuning (`vtwm_frozen`, `2,500` steps, `5.24M` trainable params): final val `loss_diffusion=0.1583`.

<p align="center">
  <img src="docs/static/images/training_curves.png" alt="VT-WM Training Curves" width="100%">
</p>
<p align="center">
  <img src="docs/static/images/tactile_energy_ranking.png" alt="LIBERO-T Tactile Energy Ranking" width="100%">
</p>

### Measured Phase 2 Validation Metrics (`results/libero_10/eval_val_metrics.json`)

| Metric (Held-Out `libero_10` Val Split) | Value |
|---|---:|
| DDIM Action MSE — unclipped `x0_pred` *(bug caught & fixed)* | `4064.74` |
| **DDIM Action MSE — clipped `x0_pred ∈ [-3, 3]`, VT-WM (full)** | **`1.2303`** |
| DDIM Action MSE — clipped `x0_pred ∈ [-3, 3]`, zero-tactile at inference | `1.3328` |
| Relative MSE reduction from tactile at inference | **`−7.7%`** |
| Intended-contact classifier accuracy (`[512→64→2]`) | **`91.67%`** |
| Avg. candidates rejected by K=8 rollout filter | `0.292 / 8` |
| Inference latency (no filter / with K=8 filter) | `15.31 ms` / `18.75 ms` (`+3.44 ms`) |

> **Closed-loop Phase B head-to-head (`libero_spatial` Task 0, DDIM `x0_pred ∈ [-3, 3]`, 18 train demos, 1,000 steps)**:
>
> | Policy | Trainable | Rollouts | Success |
> |---|---:|---:|---:|
> | **VT-WM (full, frozen `libero_10` trunk)** | 5.24M | 20 (2 seeds) | **25.0% (5/20)** |
> | VT-WM (zero tactile at inference) | 5.24M | 10 | 10.0% (1/10) |
> | VT-WM (full) + K=8 min-energy filter | 5.24M | 10 | 0.0% (0/10) |
> | Vision-Only BC (unfrozen ImageNet ResNet-18) | 29.5M | 20 (2 seeds) | 70.0% (14/20) |
>
> All 4 **LIBERO-T** suites (40 tasks / 800 trajectories, **20.3 GB**) are hosted on the public Google Drive folder:
> [`libero_10` (7.9 GB)](https://drive.google.com/drive/folders/1PrTdQ-bgsQWBrkCvfhu4hYsqQBPgNyUR) ·
> [`libero_spatial` (3.9 GB)](https://drive.google.com/drive/folders/1xaHBcanjq1ULHwf1W04NvQGN9YwsglIj) ·
> [`libero_object` (4.8 GB)](https://drive.google.com/drive/folders/1Ee2-fAxnAtC-EtomneNX77zWB4LgDPV6) ·
> [`libero_goal` (3.7 GB)](https://drive.google.com/drive/folders/1_oK6FHPLphxzSGbwGwXuxEwibM-Nxogj) ·
> [`checkpoints_phase_b`](https://drive.google.com/drive/folders/1g1CUw9ZfEPM3LSGuIWFNCGIPWVFSD-fA)

### Artifact Manifest (`SHA256SUMS.txt`)

| Artifact | Drive Subfolder | Size | SHA-256 |
|---|---|---:|---|
| `vtwm_pretrain_weights.pt` | `checkpoints/` | 333.6 MB | `30180a754d6a353640a2e8cda15f9792df4589b227fc8e5a30bebab6f5553d73` |
| `vtwm_policy_weights.pt` | `checkpoints/` | 354.6 MB | `a22d254ce40add092d28bd67b39ba2fb81264e2695d39c3eb496a2b179c685c1` |
| `pretrain_metrics.jsonl` | `checkpoints/` | 43 KB | `f5c6522561df7da08cfb38ada27109efc9ccc3459d75031484fedfd15a2f71da` |
| `finetune_metrics.jsonl` | `checkpoints/` | 11 KB | `593923b88baa3cd296016a6d9f4afbc674a63489d41173ad26ef002bc8d66b12` |
| `eval_val_metrics.json` | `checkpoints/` | 1 KB | See `results/libero_10/eval_val_metrics.json` |
| `libero_10/*.hdf5` (10 tasks, 200 demos) + `summary.json` | `libero_t_libero10/` | 7.9 GB | `summary.json`: `28db7368c0c73f0ccc74f37db77686ba49b7d880e756d7eae16740e1a9497618` |

---

## Citation

```bibtex
@mastersthesis{yelamanchi2026vtwm,
  title  = {Visuo-Tactile World Models for Dexterous Manipulation:
            From Simulation Benchmarks to Real-World Skin Sensing},
  author = {Yelamanchi, Jahnavi},
  school = {New York University, Tandon School of Engineering},
  year   = {2026},
  month  = {May},
  url    = {https://github.com/jahnavi-yelamanchi/vt-wm}
}
```

## License

Released under the [MIT License](LICENSE).
