# Dataset preparation

## Canonical layout

S3-Diff indexes PNG pairs by relative path and splits data by case identifier:

```text
<root>/
  hr_png/<slide>/<patch>.png
  lr_png/<slide>/<patch>.png
  disc_maps/<slide>/<patch>.pt
  clinical.tsv
```

The case-aware form `hr_png/<case>/<slide>/<patch>.png` is supported as well.
Each HR slide directory contains a `.DONE` marker. `prepare_paired.py` and the
CLAM exporter create this marker automatically.

HR patches are 512 x 512 and LR patches are 128 x 128 for the released x4
model. Filenames must match between `hr_png` and `lr_png`. Structural anchor
files use the same stem with a `.pt` extension.

## Clinical metadata

`clinical.tsv` is optional for generic data and is not required for SurGen
external validation. When present for training data, it uses one row per case
and the following columns:

| Column | Meaning |
|---|---|
| `case_submitter_id` | Case identifier used by the directory or TCGA slide ID |
| `days_to_death` | Survival time for observed events |
| `days_to_last_follow_up` | Follow-up time for censored cases |
| `vital_status` | `Dead` or `Alive` when available |

SAM prompt scheduling uses higher prompt density and a lower mask-confidence
threshold for observed short-survival cases. Without metadata, the risk value
defaults to zero and the base SAM schedule is used. Clinical data never enters
inference.

## SurGen external validation

SurGen is treated as an external paired-PNG dataset. It does not contribute to
training, checkpoint selection, SAM anchor generation, or hyperparameter
tuning. The released protocol consumes all available slides, selects at most
300 lexicographically sorted LR/HR pairs from each slide, and evaluates the
frozen TCGA-trained checkpoint. This preserves the original per-slide patch
cap while removing the old 70/10/20 SurGen training split.

Prepare exported SurGen pairs with:

```bash
python scripts/prepare_paired.py \
  --hr-root /path/to/hr \
  --lr-root /path/to/lr \
  --output data/surgen
```

No `clinical.tsv` or `disc_maps` directory is needed. Validate pair coverage
before GPU inference:

```bash
python scripts/evaluate_external.py \
  --config configs/eval_surgen_external.yml \
  --dry-run
```

The protocol reports patch-weighted micro averages, equal-slide macro
averages, and per-slide metrics. HR patches are evaluation references only.

## Generic paired patches

Use the same preparation command for another paired patch dataset and select
`configs/train_paired.yml` only when that dataset is intentionally part of a
separate training experiment.

Accepted input layouts are flat images, `<slide>/<patch>`, and
`<case>/<slide>/<patch>`. Flat images are placed under a `default` slide. The
default behavior rejects unexpected image sizes. Add `--resize-mode fit` only
when center-crop resizing is part of the intended preprocessing protocol.

For generic HR-only data, omit `--lr-root`:

```bash
python scripts/prepare_paired.py \
  --hr-root /path/to/hr \
  --output data/paired
```

## TCGA-LUAD, TCGA-KIRC, and TCGA-LIHC

1. Install OpenSlide and WSI dependencies:

   ```bash
   pip install -r requirements-wsi.txt
   git clone https://github.com/mahmoodlab/CLAM.git third_party/CLAM
   ```

2. Organize each cohort as shown below, or edit the paths in
   `configs/train_tcga.yml`:

   ```text
   raw/TCGA-LUAD/
     img/*.svs
     clinical.tsv
   ```

3. Export tissue patches and bicubic LR pairs:

   ```bash
   python scripts/prepare_tcga.py --config configs/train_tcga.yml
   ```

The default export uses 512-pixel, non-overlapping patches, retains patches
with at least 80% estimated tissue, and selects up to 300 patches per slide.
The exporter records selected cases in `selection_manifest.json` and resumes
from `.PROGRESS` files.

4. Precompute SAM structural reference maps:

   ```bash
   python scripts/generate_anchors.py --config configs/train_tcga.yml
   ```

Anchor generation is offline and requires HR data. Training requires complete
anchor coverage by default, whereas inference uses neither SAM, HR images, nor
clinical metadata.
