#!/usr/bin/env python3
"""Download public dependencies and model checkpoints used by S3-Diff."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.request
from pathlib import Path

SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
DINO_REPO = "https://github.com/facebookresearch/dinov3.git"
DINO_HF_REPO = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_FILENAME = "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        print(f"[skip] {destination}")
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"[download] {url} -> {destination}")
    urllib.request.urlretrieve(url, temporary)
    temporary.replace(destination)


def clone_repository(url: str, destination: Path) -> None:
    if (destination / "hubconf.py").is_file():
        print(f"[skip] {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(destination)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--third-party-dir", default="third_party")
    parser.add_argument("--skip-sam", action="store_true")
    parser.add_argument("--skip-dinov3", action="store_true")
    parser.add_argument("--skip-dinov3-repo", action="store_true")
    parser.add_argument("--download-sd15", action="store_true")
    parser.add_argument("--hf-token", help="Defaults to the HF_TOKEN environment variable")
    parser.add_argument("--dinov3-hf-repo", default=DINO_HF_REPO)
    parser.add_argument("--dinov3-filename", default=DINO_FILENAME)
    args = parser.parse_args()

    weights = Path(args.weights_dir).expanduser().resolve()
    third_party = Path(args.third_party_dir).expanduser().resolve()
    if not args.skip_sam:
        download(SAM_URL, weights / "sam_vit_b_01ec64.pth")
    if not args.skip_dinov3_repo:
        clone_repository(DINO_REPO, third_party / "dinov3")

    if not args.skip_dinov3:
        from huggingface_hub import hf_hub_download

        try:
            cached = hf_hub_download(
                repo_id=args.dinov3_hf_repo,
                filename=args.dinov3_filename,
                token=args.hf_token,
            )
        except Exception as exc:
            raise RuntimeError(
                "DINOv3 checkpoint download failed. Accept the model license on "
                "Hugging Face, run `huggingface-cli login`, or pass --hf-token."
            ) from exc
        destination = weights / args.dinov3_filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            try:
                destination.symlink_to(Path(cached).resolve())
            except OSError:
                shutil.copy2(cached, destination)
        print(f"[ready] {destination}")

    if args.download_sd15:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id="runwayml/stable-diffusion-v1-5", token=args.hf_token)
        print("[ready] Stable Diffusion v1.5 is available in the Hugging Face cache")


if __name__ == "__main__":
    main()
