# Third-party source trees

The repository does not vendor third-party projects. Expected optional trees:

- `dinov3/`: official `facebookresearch/dinov3` repository, required by the
  default local-hub DINOv3 backend.
- `CLAM/`: official `mahmoodlab/CLAM` repository, required only for WSI patch
  extraction.

`scripts/download_weights.py` clones DINOv3. Clone CLAM manually when preparing
TCGA whole-slide images:

```bash
git clone https://github.com/mahmoodlab/CLAM.git third_party/CLAM
```

