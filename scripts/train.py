#!/usr/bin/env python3
"""Train the released S3-Diff configuration."""

from __future__ import annotations

import argparse

from s3diff.config import anchor_section, apply_override, build_trainer_config, load_config
from s3diff.runtime import build_dataloaders, generate_anchors_from_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_tcga.yml")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume")
    parser.add_argument("--device")
    parser.add_argument("--skip-anchor-generation", action="store_true")
    parser.add_argument("--dry-run", choices=["data", "trainer"])
    args = parser.parse_args()

    config = load_config(args.config)
    if args.data_root:
        apply_override(config, "data.root", args.data_root)
    if args.output_dir:
        apply_override(config, "sr.output_dir", args.output_dir)
    if args.device:
        apply_override(config, "sr.device", args.device)

    seed_everything(int(config.get("data", {}).get("seed", 2025)))
    anchors = anchor_section(config)
    if (
        bool(anchors.get("generate_before_train", False))
        and not args.skip_anchor_generation
        and args.dry_run is None
    ):
        generate_anchors_from_config(config)

    train_loader, val_loader, test_loader = build_dataloaders(config)
    print(
        "Dataset ready: "
        f"train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} "
        f"test={len(test_loader.dataset)}"
    )
    if args.dry_run == "data":
        return

    from s3diff.trainer import DiffusionSRControlNetTrainer

    trainer_config = build_trainer_config(config)
    trainer = DiffusionSRControlNetTrainer(trainer_config, token=trainer_config.token)
    if args.dry_run == "trainer":
        print("Trainer initialization passed.")
        return
    resume = args.resume or config.get("sr", {}).get("resume_ckpt") or None
    trainer.train(train_loader, val_loader=val_loader, resume_ckpt=resume)


if __name__ == "__main__":
    main()
