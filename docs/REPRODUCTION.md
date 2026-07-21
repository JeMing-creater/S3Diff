# Reproducing the released S3-Diff scheme

## Fixed method configuration

| Component | Released setting |
|---|---|
| Diffusion backbone | Stable Diffusion v1.5 latent diffusion |
| Semantic encoder | DINOv3 ViT-B/16, LVD-1689M pretraining |
| Structural encoder | SAM ViT-B, offline only |
| Trainable modules | ControlNet, Energy Head, final DINOv3 block, all DINOv3 LayerNorms |
| ControlNet learning rate | `3e-6` |
| DINOv3 adapter learning rate | `6e-7` |
| Training steps | `60000` |
| Gradient accumulation | `2` with patch batch size `1` |
| Checkpoint selection | Minimum raw LPIPS |
| Sampling | 30 DDPM steps from LR latent, strength `0.20` |

The three top-level training terms use weights `1.0`, `0.12`, and `0.04` for
diffusion, image fidelity, and semantic alignment. Image fidelity contains
pixel, gradient, low-frequency color, and LPIPS terms weighted by `0.70`,
`0.90`, `0.05`, and `0.35`. The semantic target combines SAM structure, HR
edges, and UP edges with weights `0.60`, `0.30`, and `0.10` in the implementation.

## Structural anchors

For an observed event at survival time `T`, the risk value is
`1 / (1 + 0.01*T)`; censored cases use zero. The risk linearly changes the SAM
prompt count from 4 to 32 and the confidence threshold from 0.90 to 0.55. The
union of accepted HR masks is dilated by three pixels and multiplied by the
min-max-normalized Sobel discrepancy between HR and bicubic UP images.

The resulting `.pt` map is smoothed by a 7 x 7 mean filter during training. It
weights latent diffusion and contributes to image and semantic supervision.
It is not concatenated into the inference control image.

## From-scratch procedure

```bash
conda env create -f environment.yml
conda activate s3diff
pip install -e .
pip install git+https://github.com/facebookresearch/segment-anything.git
python scripts/download_weights.py
python scripts/prepare_tcga.py --config configs/train_tcga.yml
python scripts/generate_anchors.py --config configs/train_tcga.yml
python scripts/train.py --config configs/train_tcga.yml --skip-anchor-generation
```

Before a full run, verify indexing and complete anchor coverage:

```bash
python scripts/train.py \
  --config configs/train_tcga.yml \
  --skip-anchor-generation \
  --dry-run data
```

Resume from the overwrite-style latest checkpoint with:

```bash
python scripts/train.py \
  --config configs/train_tcga.yml \
  --skip-anchor-generation \
  --resume outputs/s3diff_tcga/checkpoints/latest
```

## Inference refinement

The default `lr_hf_cascade` first extracts diffusion high frequencies with a
5 x 5 mean low-pass filter and gain 2.10. A second 7 x 7 stage uses gain 1.15,
hard-clips its high-frequency residual to 0.12, and anchors the result to the
bicubic LR image again. Color correction is disabled.

Inference is stochastic. Use the released default seed `2025`, fixed image
ordering, the same dependency versions, and the same GPU precision to reproduce
the reference visualization most closely.

## Checkpoint contents

```text
checkpoints/best/
  controlnet/          # Diffusers ControlNet checkpoint
  vfm_control.pt       # Energy Head and adapted DINOv3 parameters
  trainer_state.pt     # Optimizer, scaler, step, and best-score state
  meta.json
```

The external Stable Diffusion, DINOv3, and SAM base checkpoints are not copied
into S3-Diff checkpoints.

## SurGen external validation

SurGen is held completely outside TCGA training and checkpoint selection. The
external protocol freezes the best checkpoint trained on TCGA-LUAD,
TCGA-KIRC, and TCGA-LIHC, then performs LR-only inference on all available
SurGen slides. No SurGen fine-tuning, SAM preprocessing, clinical metadata, or
HR-guided generation is permitted.

```bash
python scripts/evaluate_external.py \
  --config configs/eval_surgen_external.yml \
  --checkpoint outputs/s3diff_tcga/checkpoints/best \
  --dry-run

python scripts/evaluate_external.py \
  --config configs/eval_surgen_external.yml \
  --checkpoint outputs/s3diff_tcga/checkpoints/best
```

The default selection uses up to 300 sorted paired patches per slide with seed
2025, 30 DDPM steps, LR-latent strength 0.20, and the released cascade-clip
refinement. Outputs include `selection.json`, per-patch metrics, per-slide
metrics, patch-micro averages, and equal-slide macro averages. Bicubic is
evaluated on the exact same patch set. Newly trained checkpoints record their
training datasets in `meta.json`; the external evaluator rejects checkpoints
whose path or metadata indicates SurGen training.
