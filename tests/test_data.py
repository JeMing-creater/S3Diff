from pathlib import Path

import numpy as np
from PIL import Image
import torch

from s3diff.data import PathologySRSurvivalDataset
from s3diff.prepare import prepare_paired_dataset


def _write_image(path: Path, size: int, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), value, dtype=np.uint8)).save(path)


def test_case_level_anchor_lookup(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_image(raw / "case-a" / "slide-a" / "p0.png", 512, 100)
    prepared = tmp_path / "prepared"
    prepare_paired_dataset(raw, prepared)

    anchor = prepared / "disc_maps" / "case-a" / "slide-a" / "p0.pt"
    anchor.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.ones((1, 512, 512)), anchor)

    dataset = PathologySRSurvivalDataset(
        out_img_dir=str(prepared),
        patch_num=-1,
        allow_missing_clinical=True,
        case_id_mode="auto",
        require_disc_maps=True,
    )
    item = dataset[0]
    assert tuple(item["lr"].shape) == (3, 128, 128)
    assert tuple(item["hr"].shape) == (3, 512, 512)
    assert tuple(item["disc_map"].shape) == (1, 512, 512)

