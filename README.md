# Visuo-Tactile World Models for Dexterous Manipulation (`vt-wm`)

Official public code release for the NYU Tandon School of Engineering Master's Thesis:

> **Visuo-Tactile World Models for Dexterous Manipulation: From Simulation Benchmarks to Real-World Skin Sensing**  
> **Jahnavi Yelamanchi** — May 2026  
> Advisors: Prof. Ludovic Righetti & Prof. Lerrel Pinto  
> Department of Electrical and Computer Engineering, New York University

[![CI](https://github.com/jahnavi-yelamanchi/vt-wm/actions/workflows/ci.yml/badge.svg)](https://github.com/jahnavi-yelamanchi/vt-wm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Overview

Vision-only manipulation policies struggle when contact is the dominant signal (occluded handles, insertion, zippers, deformable cloth). **VT-WM** learns a continuous-latent **visuo-tactile world model** over heterogeneous sensory streams:

```text
  RGB (3rd person, 30 Hz, 224x224x3) ─► ResNet-18 (R3M) + MLP ─┐
  RGB (wrist,      30 Hz, 224x224x3) ─► ResNet-18 (R3M) + MLP ─┤
  Depth (3rd,      30 Hz, 224x224x1) ─► 4-conv CNN + MLP      ─┼─► 6 tokens/step (D=512)
  Proprio (1k→100→30 Hz, 21-D)       ─► MLP [21→256→512]      ─┤    × T=16 timesteps
  Tactile Left  (100 Hz, 32×15)      ─► 1D Causal CNN + MLP   ─┤         │
  Tactile Right (100 Hz, 32×15)      ─► 1D Causal CNN + MLP   ─┘         ▼
                                                            Block-Causal Transformer
                                                            (12L, D=512, H=8, Pre-Norm)
                                                            [or Mamba-12L ablation]
                                                                 │            │
                                  ┌──────────────────────────────┘            └──────────────────────────┐
                                  ▼                                                                      ▼
                Pretraining Decoders & Losses                                     Downstream Policy & Filter
         • Next-step reconstruction (L_rec, λ=1.0)                       • Frozen (or unfrozen) pooled z̄_1:t
         • 60% per-modality masked prediction (L_mask, λ=0.5)            • Diffusion Policy head (H=8, 16-step DDIM)
         • Cross-modal InfoNCE (L_contrast, λ=0.1, τ=0.07)               • Contact-Phase Classifier [512→64→2]
                                                                         • K=8 1-step rollout filter
```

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

> **Status**: Phase 2 GPU generation and training on Vast.ai pending user approval. Google Drive links to the generated **LIBERO-T** dataset, verified **VT-WM** pretrained checkpoint, finetuned **Diffusion Policy** checkpoint, and closed-loop evaluation JSONs will be added here after Phase 2 completes.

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
