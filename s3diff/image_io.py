"""Image loading helpers shared by inference and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np
from PIL import Image
import torch

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def image_paths(root: str | Path) -> Iterable[Path]:
    root = Path(root)
    if root.is_file():
        if root.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image suffix: {root}")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Image path not found: {root}")
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def index_images(root: str | Path) -> Dict[Path, Path]:
    root = Path(root)
    index: Dict[Path, Path] = {}
    for path in image_paths(root):
        key = Path(path.name).with_suffix("") if root.is_file() else path.relative_to(root).with_suffix("")
        if key in index:
            raise ValueError(f"Duplicate relative image key: {key}")
        index[key] = path
    return index


def load_tensor(path: str | Path, device: torch.device | str = "cpu") -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def save_tensor(image: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = image.detach().float().clamp(0.0, 1.0)
    if value.ndim == 4:
        value = value[0]
    array = value.permute(1, 2, 0).cpu().numpy()
    Image.fromarray((array * 255.0 + 0.5).astype(np.uint8)).save(path)

