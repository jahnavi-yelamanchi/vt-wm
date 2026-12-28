"""Typed configuration dataclasses with YAML inheritance and CLI overrides."""

from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml


@dataclass
class EncoderConfig:
    d_model: int = 512
    rgb_init: str = "r3m"  # "r3m" | "imagenet" | "scratch"
    r3m_checkpoint_path: str | None = None
    share_rgb_encoders: bool = False
    rgb_size: int = 224
    depth_size: int = 224
    proprio_dim: int = 21
    tactile_dim_per_finger: int = 15
    tactile_history_len: int = 32  # 320 ms at 100 Hz
    tactile_kernel_size: int = 5
    tactile_channels: tuple[int, ...] = (32, 64, 128)
    share_tactile_encoders: bool = False


@dataclass
class TrunkConfig:
    arch: str = "transformer"  # "transformer" | "mamba"
    num_layers: int = 12
    d_model: int = 512
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    context_len: int = 16  # 533 ms at 30 Hz
    num_modalities: int = 6
    pos_embed_type: str = "learned"  # "learned" | "sinusoidal"
    use_tactile_visual_cross_attn: bool = False
    action_dim: int = 7
    # Mamba-specific knobs (Table 5.8 ablation)
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 2


@dataclass
class DecoderConfig:
    d_model: int = 512
    rgb_out_size: int = 112
    depth_out_size: int = 112
    proprio_dim: int = 21
    tactile_out_dim: int = 30
    contact_num_classes: int = 2


@dataclass
class LossConfig:
    lambda_rec: float = 1.0
    lambda_mask: float = 0.5
    lambda_contrast: float = 0.1
    mask_ratio: float = 0.6
    contrastive_temp: float = 0.07
    weight_rgb_third: float = 1.0
    weight_rgb_wrist: float = 1.0
    weight_depth: float = 0.5
    weight_proprio: float = 1.0
    weight_tactile: float = 1.0
    weight_contact: float = 0.2


@dataclass
class WorldModelConfig:
    encoders: EncoderConfig = field(default_factory=EncoderConfig)
    trunk: TrunkConfig = field(default_factory=TrunkConfig)
    decoders: DecoderConfig = field(default_factory=DecoderConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    tactile_mode: str = "full"  # "full" | "no_tactile"


@dataclass
class DiffusionPolicyConfig:
    action_dim: int = 7
    action_horizon: int = 8
    cond_dim: int = 512
    unet_dims: tuple[int, ...] = (128, 256, 512)
    timestep_embed_dim: int = 128
    num_train_steps: int = 100
    num_inference_steps: int = 16
    beta_schedule: str = "cosine"
    policy_mode: str = "vtwm_frozen"  # "vtwm_frozen" | "vtwm_unfrozen" | "scratch_bc" | "r3m_bc"
    contact_loss_weight: float = 0.1


@dataclass
class RolloutFilterConfig:
    enabled: bool = True
    num_candidates: int = 8  # K = 8
    intended_prob_threshold: float = 0.5
    min_intended_duration_s: float = 0.2  # 200 ms (Appendix A.1.5)
    threshold_std_multiplier: float = 1.0  # median + 1.0 * std
    default_tactile_threshold: float = 1.0


@dataclass
class DataConfig:
    paths: list[str] = field(default_factory=list)
    context_len: int = 16
    action_horizon: int = 8
    fps: float = 30.0
    tactile_fps: float = 100.0
    data_fraction: float = 1.0
    val_fraction: float = 0.1
    tactile_mode: str = "full"  # "full" | "no_tactile"
    tactile_symlog: bool = False
    augment_images: bool = False
    normalize_actions: bool = True
    num_workers: int = 0
    pin_memory: bool = True
    seed: int = 42


@dataclass
class TrainConfig:
    seed: int = 42
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    mixed_precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    batch_size: int = 256
    grad_accum_steps: int = 1
    lr_trunk: float = 1e-4
    lr_encoders: float = 5e-5
    lr_head: float = 1e-4
    weight_decay: float = 0.05
    warmup_steps: int = 2000
    total_steps: int = 200_000
    grad_clip_norm: float = 1.0
    log_every: int = 10
    eval_every: int = 1000
    save_every: int = 5000
    max_val_batches: int = 20
    use_actions_in_pretrain: bool = True
    output_dir: str = "outputs/default"


@dataclass
class ExperimentConfig:
    name: str = "vtwm_experiment"
    model: WorldModelConfig = field(default_factory=WorldModelConfig)
    policy: DiffusionPolicyConfig = field(default_factory=DiffusionPolicyConfig)
    rollout_filter: RolloutFilterConfig = field(default_factory=RolloutFilterConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable_dict(asdict(self))


def _to_serializable_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_serializable_dict(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_to_serializable_dict(v) for v in obj]
    if isinstance(obj, list):
        return [_to_serializable_dict(v) for v in obj]
    return obj


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _load_raw_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping.")
    base_ref = data.pop("base_config", None)
    if base_ref:
        base_path = Path(base_ref)
        if not base_path.is_absolute():
            base_path = (path.parent / base_path).resolve()
        base_data = _load_raw_yaml(base_path)
        data = _deep_merge(base_data, data)
    return data


def _parse_scalar(raw: str) -> Any:
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("none", "null"):
        return None
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def apply_overrides(cfg_dict: dict[str, Any], overrides: Sequence[str] | None) -> dict[str, Any]:
    if not overrides:
        return cfg_dict
    result = copy.deepcopy(cfg_dict)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item!r}")
        key_path, raw_value = item.split("=", 1)
        keys = key_path.strip().split(".")
        cursor = result
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = _parse_scalar(raw_value)
    return result


def _dict_to_dataclass(cls: type, data: dict[str, Any]) -> Any:
    valid_fields = {f.name: f for f in fields(cls)}
    unknown = set(data.keys()) - set(valid_fields.keys())
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, f in valid_fields.items():
        if name not in data:
            continue
        val = data[name]
        nested_type = _get_nested_dataclass_type(cls, name)
        if nested_type is not None and isinstance(val, dict):
            kwargs[name] = _dict_to_dataclass(nested_type, val)
        elif _is_tuple_field(cls, name) and isinstance(val, list):
            kwargs[name] = tuple(val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def _get_nested_dataclass_type(cls: type, field_name: str) -> type | None:
    sample = getattr(cls(), field_name)
    return type(sample) if is_dataclass(sample) else None


def _is_tuple_field(cls: type, field_name: str) -> bool:
    sample = getattr(cls(), field_name)
    return isinstance(sample, tuple)


def load_config(
    path: str | Path,
    overrides: Sequence[str] | None = None,
) -> ExperimentConfig:
    """Load an ExperimentConfig from YAML (supporting `base_config`) with CLI overrides."""
    raw = _load_raw_yaml(Path(path).resolve())
    raw = apply_overrides(raw, overrides)
    return _dict_to_dataclass(ExperimentConfig, raw)


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    return _dict_to_dataclass(ExperimentConfig, data)


def resolve_device(device_spec: str = "auto") -> str:
    import torch

    spec = device_spec.lower()
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
