#!/usr/bin/env python3
"""Precompute prognosis-aware SAM structural reference maps."""

from __future__ import annotations

import argparse

from s3diff.config import apply_override, load_config
from s3diff.runtime import generate_anchors_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_tcga.yml")
    parser.add_argument("--data-root")
    parser.add_argument("--sam-checkpoint")
    parser.add_argument("--device")
    parser.add_argument("--max-items", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    overrides = {
        "data.root": args.data_root,
        "anchors.sam_checkpoint": args.sam_checkpoint,
        "anchors.device": args.device,
        "anchors.max_items": args.max_items,
    }
    for key, value in overrides.items():
        if value is not None:
            apply_override(config, key, value)
    root = generate_anchors_from_config(config, overwrite=args.overwrite)
    print(f"SAM structural anchors: {root}")


if __name__ == "__main__":
    main()
