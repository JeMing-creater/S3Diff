from pathlib import Path

import numpy as np
from PIL import Image

from s3diff.config import load_config
from s3diff.external import (
    aggregate_external_metrics,
    checkpoint_provenance,
    select_external_pairs,
)


ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)


def test_surgen_config_is_external_only() -> None:
    config = load_config(ROOT / "configs" / "eval_surgen_external.yml")
    assert config["data"]["require_anchors"] is False
    assert config["anchors"]["generate_before_train"] is False
    assert config["external_validation"]["max_patches_per_slide"] == 300
    assert config["external_validation"]["sample_steps"] == 30


def test_external_selection_and_slide_macro(tmp_path: Path) -> None:
    for slide in ["slide-a", "slide-b"]:
        for index in range(3):
            relative = Path(slide) / f"p{index}.png"
            _write(tmp_path / "hr_png" / relative, 100 + index)
            _write(tmp_path / "lr_png" / relative, 90 + index)

    pairs, report = select_external_pairs(tmp_path, max_patches_per_slide=2)
    assert len(pairs) == 4
    assert report["slides"] == 2
    assert report["patches_by_slide"] == {"slide-a": 2, "slide-b": 2}

    rows = [
        {"slide_id": "slide-a", "PSNR": 10.0},
        {"slide_id": "slide-a", "PSNR": 20.0},
        {"slide_id": "slide-b", "PSNR": 30.0},
    ]
    summary = aggregate_external_metrics(rows, ["PSNR"])
    assert summary["patch_micro"]["PSNR"] == 20.0
    assert summary["slide_macro"]["PSNR"] == 22.5


def test_external_checkpoint_provenance(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tcga_checkpoint"
    checkpoint.mkdir()
    (checkpoint / "meta.json").write_text(
        '{"training_datasets": "TCGA-LUAD,TCGA-KIRC,TCGA-LIHC"}',
        encoding="utf-8",
    )
    provenance = checkpoint_provenance(checkpoint)
    assert provenance["verified_from_checkpoint_metadata"] is True

    surgen_checkpoint = tmp_path / "surgen_checkpoint"
    surgen_checkpoint.mkdir()
    try:
        checkpoint_provenance(surgen_checkpoint)
    except ValueError as error:
        assert "SurGen" in str(error)
    else:
        raise AssertionError("SurGen checkpoint should be rejected")
