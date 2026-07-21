# S3-Diff: Structural Semantic Synergy Diffusion Model

Official implementation of **S3-Diff**, a latent-diffusion framework for x4
pathology image super-resolution. The release combines prognosis-aware SAM
structural anchoring, partially adapted DINOv3 semantic control, a trainable
ControlNet, and bounded LR-anchored high-frequency reconstruction.

![S3-Diff method overview](assets/method_overview.png)

## Released pipeline

The repository fixes the default path to the best verified configuration:

1. Offline SSA uses a frozen SAM ViT-B and optional survival metadata to build
   structural reference maps from HR patches.
2. SSFT converts DINOv3 ViT-B/16 patch features into a semantic energy map and
   concatenates it with LR-derived edge and grayscale cues.
3. A trainable ControlNet conditions a frozen Stable Diffusion v1.5 U-Net.
4. Training combines structure-weighted diffusion, image-fidelity, and
   semantic-energy losses.
5. Inference starts from a noised bicubic-LR latent and applies the two-stage
   `lr_hf_cascade` reconstruction.

Trainable parameters are restricted to ControlNet, the Energy Head, the final
DINOv3 Transformer block, and all DINOv3 LayerNorm parameters. SAM, VAE,
U-Net, text encoder, LPIPS, and the remaining DINOv3 backbone are frozen.

## Installation

```bash
conda env create -f environment.yml
conda activate s3diff
pip install -e .
pip install git+https://github.com/facebookresearch/segment-anything.git
python scripts/download_weights.py
```

DINOv3 weights may require accepting the upstream Hugging Face license and
running `huggingface-cli login`. TCGA WSI preparation additionally requires
OpenSlide and CLAM. See [docs/DATASETS.md](docs/DATASETS.md).

## Data preparation

Every training configuration consumes the same directory contract:

```text
data_root/
  hr_png/<slide>/<patch>.png
  lr_png/<slide>/<patch>.png
  disc_maps/<slide>/<patch>.pt
  clinical.tsv                         # optional
```

`<case>/<slide>/<patch>` nesting is also supported. Prepare already paired
SurGen or generic patches with:

```bash
python scripts/prepare_paired.py \
  --hr-root /path/to/hr \
  --lr-root /path/to/lr \
  --output data/surgen
```

When `--lr-root` is omitted, x4 LR patches are generated with bicubic
downsampling. TCGA-LUAD, TCGA-KIRC, and TCGA-LIHC use the CLAM workflow:

```bash
python scripts/prepare_tcga.py --config configs/train_tcga.yml
```

Generate structural anchors independently, or let training generate missing
maps according to the configuration:

```bash
python scripts/generate_anchors.py --config configs/train_tcga.yml
```

## Training

```bash
python scripts/train.py --config configs/train_tcga.yml
python scripts/train.py --config configs/train_paired.yml
```

Use `--dry-run data` to validate case splits and anchor coverage without loading
the diffusion models. Checkpoints are written to `checkpoints/latest` and
`checkpoints/best`; the best checkpoint minimizes raw LPIPS. SurGen is reserved
for external validation and must not be passed to the training entry point.

## Inference and evaluation

Inference requires only LR patches:

```bash
python scripts/infer.py \
  --config configs/train_paired.yml \
  --checkpoint outputs/s3diff_paired/checkpoints/best \
  --input /path/to/lr_png \
  --output outputs/inference
```

Evaluate SR and an optional bicubic baseline on matched relative paths:

```bash
python scripts/evaluate.py \
  --sr-dir outputs/inference \
  --hr-dir data/paired/hr_png \
  --lr-dir data/paired/lr_png \
  --output outputs/evaluation
```

The formal SurGen external-validation entry point loads the TCGA-trained best
checkpoint without fine-tuning. It evaluates every SurGen slide with at most
300 sorted paired patches per slide and reports both patch-micro and slide-macro
metrics:

```bash
python scripts/evaluate_external.py \
  --config configs/eval_surgen_external.yml \
  --checkpoint outputs/s3diff_tcga/checkpoints/best
```

Use `--dry-run` first to record slide and pair coverage without loading any
model. During external inference, only SurGen LR patches enter S3-Diff; HR
patches are opened after generation solely for metric computation.

## Reference configuration

The released cascade-clip configuration was checked on a fixed 150-patch
validation subset containing 50 patches from each TCGA cohort:

| Method | PSNR | SSIM | LPIPS | Grad-L1 |
|---|---:|---:|---:|---:|
| Bicubic | 26.2233 | 0.7329 | 0.3105 | 0.033788 |
| S3-Diff | 25.2219 | 0.7395 | 0.1619 | 0.007953 |

These values document the release checkpoint-selection setting rather than a
replacement for the complete paper evaluation. Exact optimization and
inference settings are listed in
[docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## License and upstream models

Project code is released under the MIT License. Stable Diffusion v1.5, DINOv3,
SAM, CLAM, and their checkpoints retain their original licenses. No patient
data or pretrained checkpoints are included in this repository.
