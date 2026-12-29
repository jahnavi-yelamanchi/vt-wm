#!/usr/bin/env python3
"""Generate publication-quality figures and real LIBERO-T multimodal videos for README & GitHub Pages."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "libero_10"
DATA_DIR = REPO_ROOT / "data" / "libero_t" / "libero_10"
IMG_OUT = REPO_ROOT / "docs" / "static" / "images"
VID_OUT = REPO_ROOT / "docs" / "static" / "videos"

# Clean academic palette
C_DARK = "#263238"
C_TEXT = "#363636"
C_MUTED = "#607D8B"
C_BLUE = "#2B6CB0"
C_BLUE_BG = "#EBF4FF"
C_TEAL = "#0F766E"
C_TEAL_BG = "#E6FFFA"
C_AMBER = "#B45309"
C_AMBER_BG = "#FFFBEB"
C_SLATE_BG = "#F4F6F8"
C_ROSE = "#BE123C"
C_ROSE_BG = "#FFF1F2"
C_BORDER = "#CBD5E1"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = C_SLATE_BG,
    edgecolor: str = C_MUTED,
    title_color: str = C_DARK,
    fontsize: float = 8.5,
    sub_fontsize: float = 6.9,
    lw: float = 1.2,
    radius: float = 0.08,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fontsize,
            color="#475569",
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#475569",
    lw: float = 1.3,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
        mutation_scale=1.0,
    )
    ax.add_patch(arr)


def build_architecture_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(13.2, 5.1), dpi=300)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Section panel backgrounds
    panels = [
        (0.15, 0.25, 4.35, 4.55, "(A) Heterogeneous Multi-Rate Encoders", "#F8FAFC", C_BORDER),
        (4.70, 0.25, 4.05, 4.55, "(B) Block-Causal World Model & Pretraining", "#F8FAFC", C_BORDER),
        (8.95, 0.25, 4.10, 4.55, "(C) Policy Learning & Rollout Filter", "#F8FAFC", C_BORDER),
    ]
    for px, py, pw, ph, label, bg, ec in panels:
        rect = FancyBboxPatch(
            (px, py), pw, ph,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=bg, edgecolor=ec, linewidth=1.1, zorder=1,
        )
        ax.add_patch(rect)
        ax.text(px + pw / 2, py + ph - 0.24, label, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=C_TEXT, zorder=4)

    # Panel A: inputs -> encoders
    rows = [
        (3.65, "RGB 3rd-Person", "30 Hz · 224×224×3", "ResNet-18 (R3M)\n+ MLP [512→512]", C_BLUE_BG, C_BLUE),
        (2.96, "RGB Wrist", "30 Hz · 224×224×3", "ResNet-18 (R3M)\n+ MLP [512→512]", C_BLUE_BG, C_BLUE),
        (2.27, "Depth (3rd-Person)", "30 Hz · 224×224×1", "4-Conv CNN\n+ MLP [64→512]", C_BLUE_BG, C_BLUE),
        (1.58, "Proprioception", "1 kHz→30 Hz · 21-D", "MLP [21→256→512]", C_SLATE_BG, C_MUTED),
        (0.89, "Tactile Left (Raw)", "100 Hz · 32×15", "1D Causal CNN (k=5)\n32-64-128 → 512", C_TEAL_BG, C_TEAL),
        (0.20 + 0.20, "Tactile Right (Raw)", "100 Hz · 32×15", "1D Causal CNN (k=5)\n32-64-128 → 512", C_TEAL_BG, C_TEAL),
    ]
    ys = [3.72, 3.05, 2.38, 1.71, 1.04, 0.37]
    for y, inp_title, inp_sub, enc_txt, bg, ec in zip(ys, [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows], [r[4] for r in rows], [r[5] for r in rows]):
        _box(ax, 0.32, y, 1.82, 0.56, inp_title, inp_sub, facecolor="white", edgecolor=ec, fontsize=7.6, sub_fontsize=6.4)
        _arrow(ax, 2.16, y + 0.28, 2.40, y + 0.28, color=ec, lw=1.15)
        lines = enc_txt.split("\n")
        _box(ax, 2.42, y, 1.88, 0.56, lines[0], lines[1] if len(lines) > 1 else "", facecolor=bg, edgecolor=ec, fontsize=7.2, sub_fontsize=6.2)
        _arrow(ax, 4.32, y + 0.28, 4.92, 2.86, color=C_MUTED, lw=0.95)

    # Panel B: Token sequence -> Transformer -> Decoders & Losses
    _box(ax, 4.92, 3.45, 3.60, 0.62, "6 Modality Tokens / Step × T=16", "Learned modality + time embeddings  (96 tokens, D=512)", facecolor="white", edgecolor=C_MUTED, fontsize=8.0, sub_fontsize=6.5)
    _arrow(ax, 6.72, 3.43, 6.72, 3.16, color=C_DARK, lw=1.3)
    _box(ax, 4.92, 2.12, 3.60, 1.02, "Block-Causal Temporal Transformer", "12 layers · Pre-Norm · GELU · H=8 · FFN 2048\nCausal mask: (t, m) attends only to t' ≤ t\n[Ablation: Transformer-6L or Mamba-12L]", facecolor=C_BLUE_BG, edgecolor=C_BLUE, fontsize=8.2, sub_fontsize=6.5, lw=1.4)

    _arrow(ax, 5.80, 2.10, 5.80, 1.69, color=C_TEAL, lw=1.25)
    _arrow(ax, 7.64, 2.10, 7.64, 1.69, color=C_AMBER, lw=1.25)
    _box(ax, 4.92, 1.06, 1.72, 0.62, "Per-Modality Decoders", "RGB/Depth 112² · Prop 21\nTactile 30-D + Contact 2", facecolor=C_TEAL_BG, edgecolor=C_TEAL, fontsize=7.0, sub_fontsize=6.0)
    _box(ax, 6.80, 1.06, 1.72, 0.62, "Cross-Modal InfoNCE", "Visual ↔ Tactile pooled\nτ = 0.07  (λ = 0.1)", facecolor=C_AMBER_BG, edgecolor=C_AMBER, fontsize=7.0, sub_fontsize=6.0)

    _arrow(ax, 5.78, 1.04, 6.30, 0.80, color=C_TEAL, lw=1.05)
    _arrow(ax, 7.66, 1.04, 7.14, 0.80, color=C_AMBER, lw=1.05)
    _box(ax, 4.92, 0.37, 3.60, 0.50, "L_VT-WM = 1.0 L_rec + 0.5 L_mask + 0.1 L_contrast", "(60% per-modality masking · InfoNCE τ = 0.07)", facecolor="#1E293B", edgecolor="#1E293B", title_color="white", fontsize=6.4, sub_fontsize=5.6, lw=1.0)
    # Recolor subtitle on dark bar to light slate
    ax.texts[-1].set_color("#CBD5E1")

    # Connection B -> C (pooled z_bar)
    _arrow(ax, 8.54, 2.62, 9.18, 3.55, color=C_BLUE, lw=1.5)
    ax.text(8.85, 3.24, "z̄₁:ₜ", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_BLUE, lw=0.8), zorder=5)

    # Panel C: Policy & Rollout Filter
    _box(ax, 9.20, 3.30, 3.60, 0.72, "Diffusion Policy Head (Frozen Trunk)", "1D Conditional U-Net · H=8 action chunks\nDDPM 100 train steps · 16-step DDIM (x₀∈[-3,3])", facecolor=C_BLUE_BG, edgecolor=C_BLUE, fontsize=7.9, sub_fontsize=6.3, lw=1.35)
    _box(ax, 9.20, 2.38, 1.72, 0.66, "K=8 Action Proposals", "a⁽¹⁾ … a⁽⁸⁾", facecolor="white", edgecolor=C_MUTED, fontsize=7.3, sub_fontsize=6.5)
    _box(ax, 11.08, 2.38, 1.72, 0.66, "Contact Classifier", "MLP [512→64→2]\np_intended ≥ 0.5", facecolor=C_ROSE_BG, edgecolor=C_ROSE, fontsize=7.2, sub_fontsize=6.2)

    _arrow(ax, 10.06, 3.28, 10.06, 3.06, color=C_DARK, lw=1.2)
    _arrow(ax, 11.94, 3.28, 11.94, 3.06, color=C_ROSE, lw=1.2)
    _arrow(ax, 10.06, 2.36, 10.60, 1.98, color=C_TEAL, lw=1.2)
    _arrow(ax, 11.94, 2.36, 11.40, 1.98, color=C_ROSE, lw=1.2)

    # 1-step rollout filter arrow from Panel B tactile prediction
    _arrow(ax, 8.54, 1.37, 9.18, 1.56, color=C_TEAL, lw=1.2, ls="--")
    ax.text(8.84, 1.62, "ô_tac", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec=C_TEAL, lw=0.7), zorder=5)

    _box(ax, 9.20, 1.18, 3.60, 0.78, "1-Step Tactile Rollout Filter", "Predict ||ôᵗ⁺¹_tac||₂ per candidate via VT-WM;\nreject if > τ_task and p_intended < 0.5;\nselect min-energy survivor (+3.4 ms batched)", facecolor=C_TEAL_BG, edgecolor=C_TEAL, fontsize=7.8, sub_fontsize=6.2, lw=1.35)
    _arrow(ax, 11.00, 1.16, 11.00, 0.90, color=C_DARK, lw=1.3)
    _box(ax, 9.20, 0.37, 3.60, 0.50, "Execute Safe Action Chunk on Robot (30 Hz)", "", facecolor="#1E293B", edgecolor="#1E293B", title_color="white", fontsize=7.6, lw=1.0)

    out_path = IMG_OUT / "architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")
    return out_path


def _load_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Deduplicate by (split, step), keeping the latest record (handles resumed runs cleanly)
    dedup: dict[tuple[str, int], dict] = {}
    for r in rows:
        dedup[(r.get("split", "train"), int(r["step"]))] = r
    return sorted(dedup.values(), key=lambda r: (r.get("split", "train"), int(r["step"])))


def build_training_curves() -> Path:
    pre = _load_jsonl(RESULTS_DIR / "pretrain_metrics.jsonl")
    fin = _load_jsonl(RESULTS_DIR / "finetune_metrics.jsonl")

    pre_tr = [r for r in pre if r["split"] == "train"]
    pre_va = [r for r in pre if r["split"] == "val"]
    fin_tr = [r for r in fin if r["split"] == "train"]
    fin_va = [r for r in fin if r["split"] == "val"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: VT-WM Pretraining
    ax = axes[0]
    s = [r["step"] for r in pre_tr]
    ax.plot(s, [r["loss"] for r in pre_tr], color=C_BLUE, lw=1.5, alpha=0.85, label="Total Train Loss")
    ax.plot(s, [r["loss_rec"] for r in pre_tr], color=C_TEAL, lw=1.2, alpha=0.8, label="Reconstruction (L_rec)")
    ax.plot(s, [r["loss_mask"] for r in pre_tr], color=C_AMBER, lw=1.1, alpha=0.75, label="Masked Pred. (L_mask)")
    ax.plot(
        [r["step"] for r in pre_va],
        [r["loss_rec"] for r in pre_va],
        "o--", color="#0B4F4A", markersize=4.5, lw=1.2, label="Val L_rec",
    )
    ax.set_title("VT-WM Pretraining (LIBERO-T libero_10, 3,000 steps)", fontsize=10.5, fontweight="bold", color=C_TEXT, pad=10)
    ax.set_xlabel("Training Step", fontsize=9.2, color=C_TEXT)
    ax.set_ylabel("Loss", fontsize=9.2, color=C_TEXT)
    ax.set_ylim(bottom=0, top=min(3.5, max(r["loss"] for r in pre_tr) * 1.05))
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Right: Diffusion Policy Finetuning
    ax = axes[1]
    sf = [r["step"] for r in fin_tr]
    ax.plot(sf, [r["loss_diffusion"] for r in fin_tr], color=C_BLUE, lw=1.6, alpha=0.85, label="Diffusion ε-MSE (Train)")
    ax.plot(
        [r["step"] for r in fin_va],
        [r["loss_diffusion"] for r in fin_va],
        "o--", color="#1E3A8A", markersize=5.0, lw=1.3, label="Diffusion ε-MSE (Val)",
    )
    ax.plot(sf, [r["loss_intended_contact"] for r in fin_tr], color=C_ROSE, lw=1.2, alpha=0.8, label="Intended-Contact CE (Train)")
    ax.set_title("Diffusion Policy + Contact Classifier (vtwm_frozen)", fontsize=10.5, fontweight="bold", color=C_TEXT, pad=10)
    ax.set_xlabel("Training Step", fontsize=9.2, color=C_TEXT)
    ax.set_ylabel("Loss", fontsize=9.2, color=C_TEXT)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    plt.tight_layout(w_pad=2.4)
    out_path = IMG_OUT / "training_curves.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")
    return out_path


def _short_task_label(name: str) -> str:
    mappings = {
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy": "Book in caddy (Study 1)",
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it": "Stove & moka pot (Kitchen 3)",
        "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket": "Cheese & butter in basket (LR 2)",
        "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket": "Soup & cheese in basket (LR 1)",
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket": "Soup & sauce in basket (LR 2)",
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it": "Bowl in drawer & close (Kitchen 4)",
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate": "Mug & pudding (LR 6)",
        "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove": "Both moka pots on stove (Kitchen 8)",
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it": "Mug in microwave & close (Kitchen 6)",
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate": "Two mugs on plates (LR 5)",
    }
    return mappings.get(name, name)


def build_tactile_ranking_chart() -> Path:
    summary = json.loads((RESULTS_DIR / "libero_10_summary.json").read_text(encoding="utf-8"))
    items = [
        (k, v["tactile_symlog_threshold"], v["contact_positive_rate"])
        for k, v in summary["tasks"].items()
    ]
    items.sort(key=lambda x: x[1])

    labels = [_short_task_label(x[0]) for x in items]
    thrs = [x[1] for x in items]
    rates = [x[2] * 100.0 for x in items]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")
    y = np.arange(len(labels))
    colors = [C_TEAL if t >= 5.0 else "#64748B" for t in thrs]

    axes[0].barh(y, thrs, color=colors, height=0.66, edgecolor="none")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.3, color=C_TEXT)
    axes[0].set_xlabel("Symlog Tactile Energy Threshold (median + 1.0·std)", fontsize=8.8, color=C_TEXT)
    axes[0].set_title("Per-Task Contact Threshold (τ_task)", fontsize=10.2, fontweight="bold", color=C_TEXT, pad=8)
    axes[0].grid(axis="x", linestyle="--", alpha=0.6)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for yi, v in zip(y, thrs):
        axes[0].text(v + 0.12, yi, f"{v:.2f}", va="center", fontsize=7.6, color=C_DARK)
    axes[0].set_xlim(0, max(thrs) * 1.18)

    bar_colors_r = [C_BLUE if r >= 45.0 else "#94A3B8" for r in rates]
    axes[1].barh(y, rates, color=bar_colors_r, height=0.66, edgecolor="none")
    axes[1].set_xlabel("Contact-Positive Frames (% > 2.5 N)", fontsize=8.8, color=C_TEXT)
    axes[1].set_title("Active Gripper Contact Rate", fontsize=10.2, fontweight="bold", color=C_TEXT, pad=8)
    axes[1].grid(axis="x", linestyle="--", alpha=0.6)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for yi, r in zip(y, rates):
        axes[1].text(r + 1.0, yi, f"{r:.1f}%", va="center", fontsize=7.6, color=C_DARK)
    axes[1].set_xlim(0, 82)

    legend_handles = [
        patches.Patch(color=C_TEAL, label="High contact energy (τ ≥ 5.0)"),
        patches.Patch(color="#64748B", label="Lower contact energy (τ < 5.0)"),
    ]
    axes[0].legend(handles=legend_handles, loc="lower right", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    plt.tight_layout(w_pad=1.6)
    out_path = IMG_OUT / "tactile_energy_ranking.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")
    return out_path


def _colorize_depth(depth_2d: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    norm = np.clip((depth_2d - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)
    rgba = plt.cm.inferno(1.0 - norm)
    return (rgba[..., :3] * 255).astype(np.uint8)


def _render_multimodal_video(
    h5_path: Path,
    out_mp4: Path,
    title: str,
    max_frames: int = 240,
    fps: int = 20,
    stride: int = 2,
    crf: int = 27,
) -> None:
    """Render a crisp 4-panel multimodal video (3rd RGB, Wrist RGB, Depth, Live Tactile Trace)."""
    import cv2

    with h5py.File(h5_path, "r") as f:
        ep = f["data"][sorted(f["data"].keys())[0]]
        obs = ep["obs"]
        rgb3_all = obs["rgb_third"][::stride][:max_frames]
        rgbw_all = obs["rgb_wrist"][::stride][:max_frames]
        depth_all = obs["depth_third"][::stride, ..., 0][:max_frames]
        tac30_all = obs["tactile_30d"][::stride][:max_frames]
        contact_all = obs["contact_label"][::stride][:max_frames]
        thr = float(ep.attrs.get("tactile_threshold", 4.0))

    # Symlog energy for readable trace across force spikes
    tac_sym = np.sign(tac30_all) * np.log1p(np.abs(tac30_all))
    energy = np.linalg.norm(tac_sym, axis=-1)
    l_energy = np.linalg.norm(tac_sym[:, :15], axis=-1)
    r_energy = np.linalg.norm(tac_sym[:, 15:], axis=-1)
    d_min, d_max = float(np.percentile(depth_all, 2)), float(np.percentile(depth_all, 98))
    n = len(rgb3_all)

    # Canvas: 640x360 (top row: 3rd RGB, wrist RGB, depth; bottom row: live tactile plot)
    panel_s = 200
    w, h = 640, 360
    y_max = max(thr * 1.4, float(np.percentile(energy, 99)) * 1.15, 3.0)

    with tempfile.TemporaryDirectory() as tmp:
        raw_mp4 = Path(tmp) / "raw.mp4"
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))

        for t in range(n):
            canvas = np.full((h, w, 3), 255, dtype=np.uint8)

            # Header bar
            cv2.rectangle(canvas, (0, 0), (w, 28), (38, 50, 56), -1)
            cv2.putText(canvas, title, (12, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            badge_col = (15, 118, 110) if int(contact_all[t]) == 1 else (100, 116, 139)
            badge_txt = "CONTACT" if int(contact_all[t]) == 1 else "FREE"
            cv2.rectangle(canvas, (w - 92, 5), (w - 10, 23), badge_col, -1)
            cv2.putText(canvas, badge_txt, (w - 83, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

            # Top 3 visual panels
            p3 = cv2.resize(rgb3_all[t], (panel_s, panel_s))
            pw = cv2.resize(rgbw_all[t], (panel_s, panel_s))
            pd = cv2.resize(_colorize_depth(depth_all[t], d_min, d_max), (panel_s, panel_s))

            y0 = 34
            xs = [10, 220, 430]
            labels = ["RGB 3rd-Person (30 Hz)", "RGB Wrist (30 Hz)", "Depth Map (30 Hz)"]
            for x0, img, lbl in zip(xs, [p3, pw, pd], labels):
                canvas[y0 : y0 + panel_s, x0 : x0 + panel_s] = img
                cv2.rectangle(canvas, (x0, y0 + panel_s - 20), (x0 + panel_s, y0 + panel_s), (20, 24, 30), -1)
                cv2.putText(canvas, lbl, (x0 + 6, y0 + panel_s - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 244, 248), 1, cv2.LINE_AA)

            # Bottom scrolling tactile waveform plot
            px0, py0, pw_p, ph_p = 44, 248, 582, 92
            cv2.rectangle(canvas, (px0, py0), (px0 + pw_p, py0 + ph_p), (248, 250, 252), -1)
            cv2.rectangle(canvas, (px0, py0), (px0 + pw_p, py0 + ph_p), (203, 213, 225), 1)
            cv2.putText(canvas, "Tactile Symlog Energy (100 Hz sim)", (px0 + 6, py0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (54, 54, 54), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{y_max:.1f}", (8, py0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (96, 125, 139), 1, cv2.LINE_AA)
            cv2.putText(canvas, "0", (26, py0 + ph_p), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (96, 125, 139), 1, cv2.LINE_AA)

            # Threshold dashed line
            ty = int(py0 + ph_p - np.clip(thr / y_max, 0, 1) * (ph_p - 16))
            for xx in range(px0, px0 + pw_p, 10):
                cv2.line(canvas, (xx, ty), (min(xx + 5, px0 + pw_p), ty), (190, 18, 60), 1)

            # Plot left, right, total energy up to t
            def _polyline(series: np.ndarray, color: tuple[int, int, int], thick: int) -> None:
                pts = []
                for i in range(t + 1):
                    xi = int(px0 + (i / max(1, n - 1)) * pw_p)
                    yi = int(py0 + ph_p - np.clip(series[i] / y_max, 0, 1) * (ph_p - 16))
                    pts.append([xi, yi])
                if len(pts) >= 2:
                    cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, color, thick, cv2.LINE_AA)

            _polyline(l_energy, (15, 118, 110), 1)
            _polyline(r_energy, (180, 83, 9), 1)
            _polyline(energy, (43, 108, 176), 2)

            # Legend at top-right of plot
            cv2.putText(canvas, "Total", (px0 + pw_p - 132, py0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (43, 108, 176), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Left", (px0 + pw_p - 86, py0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (15, 118, 110), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Right", (px0 + pw_p - 48, py0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 83, 9), 1, cv2.LINE_AA)

            # Current time cursor
            cx = int(px0 + (t / max(1, n - 1)) * pw_p)
            cv2.line(canvas, (cx, py0), (cx, py0 + ph_p), (100, 116, 139), 1)

            writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

        writer.release()
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_mp4),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", str(crf), "-preset", "medium",
                "-movflags", "+faststart",
                "-an", str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Wrote {out_mp4} ({out_mp4.stat().st_size / 1e3:.1f} KB)")


def build_videos() -> None:
    tasks = [
        ("KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.hdf5", "task_stove_moka.mp4", "Stove & Moka Pot (Kitchen 3)"),
        ("KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.hdf5", "task_bowl_drawer.mp4", "Bowl in Bottom Drawer (Kitchen 4)"),
        ("STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.hdf5", "task_book_caddy.mp4", "Book in Caddy (Study 1)"),
        ("LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.hdf5", "task_soup_basket.mp4", "Soup & Cheese in Basket (LR 1)"),
    ]
    vid_paths: list[Path] = []
    for fname, out_name, title in tasks:
        p = DATA_DIR / fname
        out = VID_OUT / out_name
        if p.is_file():
            _render_multimodal_video(p, out, title, max_frames=220, fps=20, stride=2, crf=27)
            vid_paths.append(out)
        else:
            print(f"[skip] Missing {p}")

    # Stitch a crisp 2x2 teaser reel from the 4 multimodal task clips
    if len(vid_paths) == 4:
        teaser = VID_OUT / "vtwm_teaser.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(vid_paths[0]), "-i", str(vid_paths[1]),
                "-i", str(vid_paths[2]), "-i", str(vid_paths[3]),
                "-filter_complex",
                "[0:v]scale=480:270,setsar=1[v0];"
                "[1:v]scale=480:270,setsar=1[v1];"
                "[2:v]scale=480:270,setsar=1[v2];"
                "[3:v]scale=480:270,setsar=1[v3];"
                "[v0][v1]hstack=inputs=2[top];"
                "[v2][v3]hstack=inputs=2[bot];"
                "[top][bot]vstack=inputs=2[out]",
                "-map", "[out]", "-shortest",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "27", "-preset", "medium",
                "-movflags", "+faststart", "-an",
                str(teaser),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Wrote {teaser} ({teaser.stat().st_size / 1e3:.1f} KB)")


def main() -> None:
    build_architecture_diagram()
    build_training_curves()
    build_tactile_ranking_chart()
    build_videos()
    print("All release media generated successfully.")


if __name__ == "__main__":
    main()
