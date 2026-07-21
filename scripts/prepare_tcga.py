#!/usr/bin/env python3
"""Extract paired HR/LR patches from TCGA WSIs through CLAM."""

from __future__ import annotations

import argparse

from s3diff.config import data_section, load_config
from s3diff.runtime import data_root
from s3diff.tcga_clam import run_clam_and_export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_tcga.yml")
    parser.add_argument("--patches-per-slide", type=int, help="Override the per-slide patch cap")
    parser.add_argument("--seed", type=int, help="Override case-selection seed")
    args = parser.parse_args()

    config = load_config(args.config)
    data = data_section(config)
    tcga = config.get("tcga", {})
    datasets = tcga.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError("tcga.datasets must define at least one WSI cohort")

    run_clam_and_export(
        data_cfg=datasets,
        out_img_dir=data_root(config),
        patch_size=int(tcga.get("patch_size", 512)),
        step_size=int(tcga.get("step_size", 512)),
        patch_level=int(tcga.get("patch_level", 0)),
        down_scale=int(tcga.get("down_scale", 4)),
        min_tissue_ratio=float(tcga.get("min_tissue_ratio", 0.8)),
        id_col=str(data.get("id_col", "case_submitter_id")),
        seed=int(args.seed if args.seed is not None else data.get("seed", 2025)),
        limit_samples=int(
            args.patches_per_slide
            if args.patches_per_slide is not None
            else data.get("patch_num", 300)
        ),
    )


if __name__ == "__main__":
    main()
