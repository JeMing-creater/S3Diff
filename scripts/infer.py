#!/usr/bin/env python3
"""Run S3-Diff on one LR image or a recursive LR image folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from s3diff.config import apply_override, build_trainer_config, load_config
from s3diff.image_io import image_paths, load_tensor, save_tensor
from s3diff.runtime import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_paired.yml")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory containing controlnet/")
    parser.add_argument("--input", required=True, help="LR image or folder")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()

    config = load_config(args.config)
    apply_override(config, "sr.device", args.device)
    apply_override(config, "sr.sample_steps", args.steps)
    apply_override(config, "sr.output_dir", args.output)
    trainer_config = build_trainer_config(config)

    from s3diff.trainer import DiffusionSRControlNetTrainer

    seed_everything(args.seed)
    trainer = DiffusionSRControlNetTrainer(trainer_config, token=trainer_config.token)
    trainer.load_checkpoint(args.checkpoint, strict_full=False)

    input_path = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    paths = list(image_paths(input_path))
    if args.limit > 0:
        paths = paths[: args.limit]
    if not paths:
        raise RuntimeError(f"No LR images found: {input_path}")

    device = torch.device(args.device)
    for index, path in enumerate(paths, start=1):
        relative = Path(path.name) if input_path.is_file() else path.relative_to(input_path)
        save_path = (output_root / relative).with_suffix(".png")
        lr = load_tensor(path, device=device)
        sr = trainer.sample_sr(lr, num_steps=args.steps)
        save_tensor(sr, save_path)
        print(f"[{index}/{len(paths)}] {save_path}")


if __name__ == "__main__":
    main()
