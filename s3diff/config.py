"""Configuration loading and conversion helpers."""

from __future__ import annotations

import os
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional

import yaml


def _expand_strings(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    if isinstance(value, list):
        return [_expand_strings(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_strings(item) for key, item in value.items()}
    return value


def _deep_merge(base: Dict[str, Any], update: Mapping[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def _load_yaml(config_path: Path, stack: tuple[Path, ...]) -> Dict[str, Any]:
    if config_path in stack:
        raise ValueError(f"Cyclic config inheritance: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Top-level YAML value must be a mapping: {config_path}")
    parent = payload.pop("extends", None)
    if parent:
        parent_path = Path(parent).expanduser()
        if not parent_path.is_absolute():
            parent_path = config_path.parent / parent_path
        payload = _deep_merge(_load_yaml(parent_path.resolve(), stack + (config_path,)), payload)
    return payload


def load_config(path: str | os.PathLike[str]) -> Dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    payload = _load_yaml(config_path, ())
    payload = _expand_strings(payload)
    payload["_config_path"] = str(config_path)
    return payload


def data_section(config: Mapping[str, Any]) -> Dict[str, Any]:
    value = config.get("data", config.get("data_loader", {}))
    if not isinstance(value, Mapping):
        raise ValueError("The data section must be a mapping")
    return dict(value)


def anchor_section(config: Mapping[str, Any]) -> Dict[str, Any]:
    value = config.get("anchors")
    if value is None:
        sr = config.get("sr", {})
        value = sr.get("disc", {}) if isinstance(sr, Mapping) else {}
    if not isinstance(value, Mapping):
        raise ValueError("The anchors section must be a mapping")
    return dict(value)


def build_trainer_config(
    config: Mapping[str, Any],
    overrides: Optional[Mapping[str, Any]] = None,
):
    """Convert release YAML into :class:`SRTrainConfig`."""
    from .trainer import SRTrainConfig

    sr = dict(config.get("sr", {}))
    vfm = dict(sr.pop("vfm", {}))
    allowed = {field.name for field in fields(SRTrainConfig)}
    kwargs: Dict[str, Any] = {key: value for key, value in sr.items() if key in allowed}

    mapping = {
        "name": "vfm_name",
        "variant": "vfm_variant",
        "backend": "vfm_backend",
        "local_dir": "local_dir",
        "repo_dir": "repo_dir",
        "image_size": "vfm_image_size",
        "patch_size": "vfm_patch_size",
        "control_mode": "vfm_control_mode",
        "normalize": "vfm_normalize",
        "timm_model_name": "vfm_timm_model_name",
        "pretrained": "vfm_pretrained",
        "num_prefix_tokens": "vfm_num_prefix_tokens",
        "unfreeze_last_blocks": "vfm_unfreeze_last_blocks",
        "vfm_unfreeze_last_blocks": "vfm_unfreeze_last_blocks",
        "warmup_steps": "vfm_warmup_steps",
        "vfm_warmup_steps": "vfm_warmup_steps",
        "lr": "vfm_lr",
        "vfm_lr": "vfm_lr",
    }
    for source, target in mapping.items():
        if source in vfm:
            kwargs[target] = vfm[source]

    data = data_section(config)
    kwargs.setdefault("seed", int(data.get("seed", 2025)))
    kwargs.setdefault("checkpoint", str(config.get("name", "s3diff")))
    training_datasets = data.get("training_datasets", data.get("dataset_name", ""))
    if isinstance(training_datasets, (list, tuple)):
        training_datasets = ",".join(str(item) for item in training_datasets)
    kwargs.setdefault("training_datasets", str(training_datasets))
    token = kwargs.get("token")
    if token in {None, "", "null", "none"}:
        kwargs["token"] = os.environ.get("HF_TOKEN") or None

    for key, value in dict(overrides or {}).items():
        if value is not None:
            if key not in allowed:
                raise KeyError(f"Unknown SRTrainConfig override: {key}")
            kwargs[key] = value
    return SRTrainConfig(**kwargs)


def apply_override(config: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    """Set a dotted YAML key, creating intermediate mappings as needed."""
    parts = dotted_key.split(".")
    node: MutableMapping[str, Any] = config
    for part in parts[:-1]:
        current = node.get(part)
        if not isinstance(current, MutableMapping):
            current = {}
            node[part] = current
        node = current
    node[parts[-1]] = value
