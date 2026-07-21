#!/usr/bin/env python3
"""Run frozen-checkpoint external validation on paired SurGen patches."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from s3diff.config import apply_override, build_trainer_config, data_section, load_config
from s3diff.external import (
    aggregate_external_metrics,
    checkpoint_provenance,
    select_external_pairs,
)
from s3diff.image_io import load_tensor, save_tensor
from s3diff.metrics import SRMetrics
from s3diff.runtime import seed_everything

METRICS = [
    "PSNR",
    "SSIM",
    "LPIPS",
    "ST_LPIPS",
    "Grad_L1",
    "Bicubic_PSNR",
    "Bicubic_SSIM",
    "Bicubic_LPIPS",
    "Bicubic_ST_LPIPS",
    "Bicubic_Grad_L1",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval_surgen_external.yml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--data-root")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-patches-per-slide", type=int)
    parser.add_argument("--slide-id", action="append", help="Repeat to evaluate selected slides only")
    parser.add_argument("--limit", type=int, default=-1, help="Debug-only global pair limit")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    external = dict(config.get("external_validation", {}))
    if args.data_root:
        apply_override(config, "data.root", args.data_root)
    data = data_section(config)
    output = Path(args.output or external.get("output_dir", "./outputs/surgen_external"))
    max_per_slide = int(
        args.max_patches_per_slide
        if args.max_patches_per_slide is not None
        else external.get("max_patches_per_slide", 300)
    )
    pairs, selection = select_external_pairs(
        data["root"],
        max_patches_per_slide=max_per_slide,
        slide_ids=args.slide_id,
    )
    if args.limit > 0:
        pairs = pairs[: args.limit]
        selection["debug_global_limit"] = args.limit
        selection["selected_pairs"] = len(pairs)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "selection.json").open("w", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
    print(json.dumps(selection, indent=2))
    if args.dry_run:
        return

    checkpoint = args.checkpoint or external.get("checkpoint")
    if not checkpoint:
        raise ValueError("A TCGA-trained --checkpoint is required")
    provenance = checkpoint_provenance(checkpoint)
    if not provenance["verified_from_checkpoint_metadata"]:
        print("[warning] checkpoint training datasets are absent from historical meta.json")
    sample_steps = int(external.get("sample_steps", 30))
    seed_everything(int(external.get("seed", 2025)))
    apply_override(config, "sr.device", args.device)
    apply_override(config, "sr.sample_steps", sample_steps)
    apply_override(config, "sr.output_dir", str(output))

    from s3diff.trainer import DiffusionSRControlNetTrainer

    trainer_config = build_trainer_config(config)
    trainer = DiffusionSRControlNetTrainer(trainer_config, token=trainer_config.token)
    trainer.load_checkpoint(str(checkpoint), strict_full=False)
    metrics = SRMetrics(device=torch.device(args.device))
    max_shift = int(external.get("max_shift", 4))
    rows = []

    for index, pair in enumerate(pairs, start=1):
        lr = load_tensor(pair.lr_path, device=args.device)
        hr = load_tensor(pair.hr_path, device=args.device)
        sr = trainer.sample_sr(lr, num_steps=sample_steps).clamp(0, 1)
        bicubic = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
        save_tensor(sr, output / "sr_png" / pair.key.with_suffix(".png"))

        row = {
            "image": str(pair.key.with_suffix(".png")),
            "slide_id": pair.slide_id,
            "PSNR": metrics.psnr(sr, hr),
            "SSIM": metrics.ssim(sr, hr),
            "LPIPS": metrics.lpips(sr, hr),
            "ST_LPIPS": metrics.shift_tolerant_lpips(sr, hr, max_shift=max_shift),
            "Grad_L1": metrics.gradient_l1(sr, hr),
            "Bicubic_PSNR": metrics.psnr(bicubic, hr),
            "Bicubic_SSIM": metrics.ssim(bicubic, hr),
            "Bicubic_LPIPS": metrics.lpips(bicubic, hr),
            "Bicubic_ST_LPIPS": metrics.shift_tolerant_lpips(
                bicubic, hr, max_shift=max_shift
            ),
            "Bicubic_Grad_L1": metrics.gradient_l1(bicubic, hr),
        }
        rows.append(row)
        print(f"[{index}/{len(pairs)}] {pair.key}")

    with (output / "per_patch_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "protocol": {
            "dataset": "SurGen",
            "checkpoint": str(Path(checkpoint).expanduser().resolve()),
            "expected_checkpoint_training_data": "TCGA-LUAD + TCGA-KIRC + TCGA-LIHC",
            "checkpoint_provenance": provenance,
            "surgen_finetuning": False,
            "inference_inputs": "LR only",
            "sample_steps": sample_steps,
            "seed": int(external.get("seed", 2025)),
            **selection,
        },
        "metrics": aggregate_external_metrics(rows, METRICS),
    }
    with (output / "metrics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
