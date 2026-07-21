#!/usr/bin/env python3
"""Prepare SurGen, generic paired PNG, or HR-only patch datasets."""

from __future__ import annotations

import argparse
import json

from s3diff.prepare import prepare_paired_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hr-root", required=True, help="HR images in flat, slide, or case/slide layout")
    parser.add_argument("--lr-root", help="Optional paired LR root; omitted to synthesize bicubic LR")
    parser.add_argument("--output", required=True, help="Prepared S3-Diff data root")
    parser.add_argument("--clinical", help="Optional clinical.tsv to copy into the prepared root")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--hr-size", type=int, default=512)
    parser.add_argument("--resize-mode", choices=["error", "fit", "resize"], default="error")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = prepare_paired_dataset(
        hr_root=args.hr_root,
        lr_root=args.lr_root,
        output_root=args.output,
        clinical_path=args.clinical,
        scale=args.scale,
        hr_size=args.hr_size,
        resize_mode=args.resize_mode,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
