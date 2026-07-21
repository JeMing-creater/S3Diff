"""Dataset selection and aggregation for external paired validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from .image_io import index_images


@dataclass(frozen=True)
class ExternalPair:
    key: Path
    slide_id: str
    lr_path: Path
    hr_path: Path


def checkpoint_provenance(checkpoint: str | Path) -> Dict[str, object]:
    """Reject explicit SurGen checkpoints and report recorded train datasets."""
    path = Path(checkpoint).expanduser().resolve()
    if "surgen" in str(path).lower():
        raise ValueError("External validation rejects checkpoints whose path indicates SurGen training")
    meta_path = path / "meta.json"
    training_datasets = ""
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as handle:
            training_datasets = str((json.load(handle) or {}).get("training_datasets", ""))
    if "surgen" in training_datasets.lower():
        raise ValueError("External validation rejects checkpoints trained on SurGen")
    return {
        "training_datasets": training_datasets or "not recorded in historical checkpoint metadata",
        "verified_from_checkpoint_metadata": bool(training_datasets),
    }


def _slide_id(key: Path) -> str:
    if len(key.parts) < 2:
        return "default"
    return key.parts[-2]


def select_external_pairs(
    data_root: str | Path,
    max_patches_per_slide: int = 300,
    slide_ids: Optional[Sequence[str]] = None,
) -> tuple[List[ExternalPair], Dict[str, object]]:
    """Select matched LR/HR pairs without creating train/validation splits."""
    root = Path(data_root).expanduser().resolve()
    hr_index = index_images(root / "hr_png")
    lr_index = index_images(root / "lr_png")
    common = sorted(set(hr_index) & set(lr_index))
    requested = set(slide_ids or [])

    grouped: Dict[str, List[Path]] = {}
    for key in common:
        slide = _slide_id(key)
        if requested and slide not in requested:
            continue
        grouped.setdefault(slide, []).append(key)

    missing_slides = sorted(requested - set(grouped))
    if missing_slides:
        raise FileNotFoundError(f"Requested SurGen slides were not found: {missing_slides}")

    pairs: List[ExternalPair] = []
    counts: Dict[str, int] = {}
    for slide in sorted(grouped):
        keys = sorted(grouped[slide])
        if int(max_patches_per_slide) > 0:
            keys = keys[: int(max_patches_per_slide)]
        counts[slide] = len(keys)
        pairs.extend(
            ExternalPair(
                key=key,
                slide_id=slide,
                lr_path=lr_index[key],
                hr_path=hr_index[key],
            )
            for key in keys
        )

    if not pairs:
        raise RuntimeError(f"No matched LR/HR pairs found under {root}")
    unmatched_hr = sorted(set(hr_index) - set(lr_index))
    unmatched_lr = sorted(set(lr_index) - set(hr_index))
    report: Dict[str, object] = {
        "data_root": str(root),
        "slides": len(grouped),
        "selected_pairs": len(pairs),
        "max_patches_per_slide": int(max_patches_per_slide),
        "selection": "lexicographically sorted relative paths",
        "unmatched_hr": len(unmatched_hr),
        "unmatched_lr": len(unmatched_lr),
        "unmatched_hr_examples": [str(key) for key in unmatched_hr[:10]],
        "unmatched_lr_examples": [str(key) for key in unmatched_lr[:10]],
        "patches_by_slide": counts,
    }
    return pairs, report


def aggregate_external_metrics(
    rows: Sequence[Mapping[str, object]],
    metric_names: Iterable[str],
) -> Dict[str, object]:
    """Return patch-micro, per-slide, and equal-slide macro averages."""
    names = list(metric_names)
    by_slide_rows: Dict[str, List[Mapping[str, object]]] = {}
    for row in rows:
        by_slide_rows.setdefault(str(row["slide_id"]), []).append(row)

    per_slide: Dict[str, Dict[str, float]] = {}
    for slide, slide_rows in sorted(by_slide_rows.items()):
        per_slide[slide] = {
            "samples": len(slide_rows),
            **{
                name: mean(float(row[name]) for row in slide_rows)
                for name in names
            },
        }

    return {
        "samples": len(rows),
        "slides": len(per_slide),
        "patch_micro": {
            name: mean(float(row[name]) for row in rows)
            for name in names
        },
        "slide_macro": {
            name: mean(float(values[name]) for values in per_slide.values())
            for name in names
        },
        "per_slide": per_slide,
    }
