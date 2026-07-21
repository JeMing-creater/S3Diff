"""Preparation utilities for paired pathology SR patches."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, Optional

from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


def iter_images(root: Path) -> Iterable[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _relative_key(path: Path, root: Path) -> Path:
    rel = path.relative_to(root)
    parts = rel.parts
    if len(parts) == 1:
        return Path("default") / f"{path.stem}.png"
    if len(parts) in {2, 3}:
        return Path(*parts[:-1]) / f"{path.stem}.png"
    raise ValueError(
        f"Unsupported nesting for {path}. Use images directly under the root, "
        "<slide>/<patch>, or <case>/<slide>/<patch>."
    )


def _index_by_relative_stem(root: Path) -> Dict[Path, Path]:
    index: Dict[Path, Path] = {}
    for path in iter_images(root):
        rel = path.relative_to(root).with_suffix("")
        if rel in index:
            raise ValueError(f"Duplicate image key under {root}: {rel}")
        index[rel] = path
    return index


def _normalize_hr(image: Image.Image, size: int, mode: str) -> Image.Image:
    image = image.convert("RGB")
    target = (int(size), int(size))
    if size <= 0 or image.size == target:
        return image
    mode = str(mode).lower()
    if mode == "error":
        raise ValueError(f"Expected HR size {target}, found {image.size}")
    if mode == "fit":
        return ImageOps.fit(image, target, method=_BICUBIC)
    if mode == "resize":
        return image.resize(target, _BICUBIC)
    raise ValueError(f"Unsupported resize mode: {mode}")


def prepare_paired_dataset(
    hr_root: str | Path,
    output_root: str | Path,
    lr_root: Optional[str | Path] = None,
    clinical_path: Optional[str | Path] = None,
    scale: int = 4,
    hr_size: int = 512,
    resize_mode: str = "error",
    overwrite: bool = False,
) -> Dict[str, object]:
    """Normalize paired images or synthesize x4 LR images from HR patches."""
    hr_root = Path(hr_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    lr_root_path = Path(lr_root).expanduser().resolve() if lr_root else None
    if not hr_root.is_dir():
        raise FileNotFoundError(f"HR root not found: {hr_root}")
    if lr_root_path is not None and not lr_root_path.is_dir():
        raise FileNotFoundError(f"LR root not found: {lr_root_path}")
    if int(scale) <= 1:
        raise ValueError("scale must be greater than one")

    hr_paths = list(iter_images(hr_root))
    if not hr_paths:
        raise RuntimeError(f"No images found under {hr_root}")
    lr_index = _index_by_relative_stem(lr_root_path) if lr_root_path else {}
    written = 0
    skipped = 0
    done_dirs = set()

    for hr_path in hr_paths:
        rel = _relative_key(hr_path, hr_root)
        out_hr = output_root / "hr_png" / rel
        out_lr = output_root / "lr_png" / rel
        if not overwrite and out_hr.is_file() and out_lr.is_file():
            skipped += 1
            done_dirs.add(out_hr.parent)
            continue

        hr_image = _normalize_hr(Image.open(hr_path), hr_size, resize_mode)
        lr_size = (hr_image.width // int(scale), hr_image.height // int(scale))
        if min(lr_size) <= 0:
            raise ValueError(f"Image is too small for x{scale}: {hr_path}")

        if lr_root_path is None:
            lr_image = hr_image.resize(lr_size, _BICUBIC)
        else:
            source_key = hr_path.relative_to(hr_root).with_suffix("")
            lr_path = lr_index.get(source_key)
            if lr_path is None:
                raise FileNotFoundError(f"No paired LR image for {hr_path}")
            lr_image = Image.open(lr_path).convert("RGB")
            if lr_image.size != lr_size:
                if resize_mode == "error":
                    raise ValueError(
                        f"Expected LR size {lr_size}, found {lr_image.size}: {lr_path}"
                    )
                lr_image = lr_image.resize(lr_size, _BICUBIC)

        out_hr.parent.mkdir(parents=True, exist_ok=True)
        out_lr.parent.mkdir(parents=True, exist_ok=True)
        hr_image.save(out_hr)
        lr_image.save(out_lr)
        done_dirs.add(out_hr.parent)
        written += 1

    for directory in done_dirs:
        (directory / ".DONE").touch()

    if clinical_path:
        source = Path(clinical_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Clinical TSV not found: {source}")
        output_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, output_root / "clinical.tsv")

    manifest: Dict[str, object] = {
        "format": "s3diff-paired-png-v1",
        "hr_source": str(hr_root),
        "lr_source": str(lr_root_path) if lr_root_path else None,
        "scale": int(scale),
        "hr_size": int(hr_size),
        "written": written,
        "skipped": skipped,
        "total": len(hr_paths),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "dataset_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest
