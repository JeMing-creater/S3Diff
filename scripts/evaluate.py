#!/usr/bin/env python3
"""Evaluate paired SR/HR folders with the released reconstruction metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from s3diff.image_io import index_images, load_tensor
from s3diff.metrics import SRMetrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sr-dir", required=True)
    parser.add_argument("--hr-dir", required=True)
    parser.add_argument("--lr-dir", help="Optional LR folder for a bicubic baseline")
    parser.add_argument("--output", default="evaluation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-shift", type=int, default=4)
    args = parser.parse_args()

    sr_index = index_images(args.sr_dir)
    hr_index = index_images(args.hr_dir)
    lr_index = index_images(args.lr_dir) if args.lr_dir else None
    keys = sorted(set(sr_index) & set(hr_index))
    if not keys:
        raise RuntimeError("No matching SR/HR relative image paths were found")
    missing = sorted(set(hr_index) - set(sr_index))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} SR images; first key: {missing[0]}")

    device = torch.device(args.device)
    metrics = SRMetrics(device=device)
    rows = []
    for index, key in enumerate(keys, start=1):
        sr = load_tensor(sr_index[key], device=device)
        hr = load_tensor(hr_index[key], device=device)
        if sr.shape[-2:] != hr.shape[-2:]:
            raise ValueError(f"Shape mismatch for {key}: SR={sr.shape[-2:]}, HR={hr.shape[-2:]}")
        row = {
            "image": str(key.with_suffix(".png")),
            "PSNR": metrics.psnr(sr, hr),
            "SSIM": metrics.ssim(sr, hr),
            "LPIPS": metrics.lpips(sr, hr),
            "ST_LPIPS": metrics.shift_tolerant_lpips(sr, hr, max_shift=args.max_shift),
            "Grad_L1": metrics.gradient_l1(sr, hr),
        }
        if lr_index is not None:
            if key not in lr_index:
                raise FileNotFoundError(f"Missing LR image for {key}")
            lr = load_tensor(lr_index[key], device=device)
            bicubic = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
            row.update(
                {
                    "Bicubic_PSNR": metrics.psnr(bicubic, hr),
                    "Bicubic_SSIM": metrics.ssim(bicubic, hr),
                    "Bicubic_LPIPS": metrics.lpips(bicubic, hr),
                    "Bicubic_ST_LPIPS": metrics.shift_tolerant_lpips(
                        bicubic, hr, max_shift=args.max_shift
                    ),
                    "Bicubic_Grad_L1": metrics.gradient_l1(bicubic, hr),
                }
            )
        rows.append(row)
        print(f"[{index}/{len(keys)}] {key}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_image_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "count": len(rows),
        **{
            key: mean(float(row[key]) for row in rows)
            for key in rows[0]
            if key != "image"
        },
    }
    with (output / "metrics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
