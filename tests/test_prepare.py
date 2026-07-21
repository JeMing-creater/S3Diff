from pathlib import Path

import numpy as np
from PIL import Image

from s3diff.prepare import prepare_paired_dataset


def _write_image(path: Path, size: int, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.full((size, size, 3), value, dtype=np.uint8)
    Image.fromarray(array).save(path)


def test_prepare_hr_only_dataset(tmp_path: Path) -> None:
    hr_root = tmp_path / "raw_hr"
    _write_image(hr_root / "case-a" / "slide-a" / "patch.png", 512, 128)
    output = tmp_path / "prepared"

    manifest = prepare_paired_dataset(hr_root, output, scale=4, hr_size=512)

    assert manifest["written"] == 1
    assert (output / "hr_png" / "case-a" / "slide-a" / "patch.png").is_file()
    lr_path = output / "lr_png" / "case-a" / "slide-a" / "patch.png"
    assert Image.open(lr_path).size == (128, 128)
    assert (output / "hr_png" / "case-a" / "slide-a" / ".DONE").is_file()

