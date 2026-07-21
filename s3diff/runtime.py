"""Shared runtime helpers for release command-line entry points."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .config import anchor_section, data_section


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def data_root(config: Mapping[str, Any]) -> str:
    data = data_section(config)
    root = data.get("root", data.get("out_img_dir"))
    if not root:
        raise ValueError("data.root is required")
    return str(Path(root).expanduser())


def anchor_root(config: Mapping[str, Any]) -> str:
    anchors = anchor_section(config)
    root = anchors.get("root", anchors.get("disc_root"))
    return str(Path(root).expanduser()) if root else str(Path(data_root(config)) / "disc_maps")


def generate_anchors_from_config(config: Mapping[str, Any], overwrite: bool | None = None) -> str:
    from .sam_anchors import generate_sam_disc_maps

    data = data_section(config)
    anchors = anchor_section(config)
    checkpoint = anchors.get("sam_checkpoint", anchors.get("sam_ckpt"))
    if not checkpoint:
        raise ValueError("anchors.sam_checkpoint is required")
    return generate_sam_disc_maps(
        out_img_dir=data_root(config),
        sam_ckpt=str(checkpoint),
        sam_model_type=str(anchors.get("model_type", anchors.get("sam_model_type", "vit_b"))),
        device=str(anchors.get("device", config.get("sr", {}).get("device", "cuda"))),
        patch_num=int(data.get("patch_num", 300)),
        require_done=bool(data.get("require_done", True)),
        disc_root=anchor_root(config),
        max_items=int(anchors.get("max_items", -1)),
        overwrite=bool(anchors.get("overwrite", False) if overwrite is None else overwrite),
        log_every=int(anchors.get("log_every", 50)),
        allow_missing_clinical=bool(data.get("allow_missing_clinical", False)),
        case_id_mode=str(data.get("case_id_mode", "auto")),
        id_col=str(data.get("id_col", "case_submitter_id")),
    )


def build_dataloaders(config: Mapping[str, Any]):
    from .data import build_case_split_dataloaders

    data = data_section(config)
    return build_case_split_dataloaders(
        out_img_dir=data_root(config),
        batch_size=int(data.get("batch_size", config.get("trainer", {}).get("batch_size", 1))),
        train_ratio=float(data.get("train_ratio", 0.7)),
        val_ratio=float(data.get("val_ratio", 0.1)),
        test_ratio=float(data.get("test_ratio", 0.2)),
        split_seed=int(data.get("seed", 2025)),
        patch_num=int(data.get("patch_num", 300)),
        num_workers=int(data.get("num_workers", 4)),
        pin_memory=bool(data.get("pin_memory", True)),
        drop_last=bool(data.get("drop_last", False)),
        require_done=bool(data.get("require_done", True)),
        id_col=str(data.get("id_col", "case_submitter_id")),
        death_col=str(data.get("death_col", "days_to_death")),
        follow_col=str(data.get("follow_col", "days_to_last_follow_up")),
        disc_root=anchor_root(config),
        allow_missing_clinical=bool(data.get("allow_missing_clinical", False)),
        default_time=float(data.get("default_time", 1.0)),
        default_event=int(data.get("default_event", 0)),
        dataset_name=str(data.get("dataset_name", "")),
        case_id_mode=str(data.get("case_id_mode", "auto")),
        persistent_workers=bool(data.get("persistent_workers", True)),
        prefetch_factor=data.get("prefetch_factor", 2),
        require_disc_maps=bool(data.get("require_anchors", True)),
    )
