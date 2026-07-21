"""Inference-time LR-anchored high-frequency reconstruction."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _odd_kernel(value: int) -> int:
    value = int(value)
    if value <= 1:
        return 1
    return value if value % 2 == 1 else value + 1


def _mean_lowpass(image: torch.Tensor, kernel_size: int) -> torch.Tensor:
    kernel_size = _odd_kernel(kernel_size)
    if kernel_size == 1:
        return image
    pad = kernel_size // 2
    padded = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    return F.avg_pool2d(padded, kernel_size=kernel_size, stride=1)


def refine_lr_hf_cascade(
    sr: torch.Tensor,
    lr_up: torch.Tensor,
    stage1_kernel: int = 5,
    stage1_gain: float = 2.10,
    stage2_kernel: int = 7,
    stage2_gain: float = 1.15,
    highpass_clip: float = 0.12,
    clip_mode: str = "hard",
) -> torch.Tensor:
    """Apply the two-stage refinement used by the released S3-Diff model.

    Both inputs must be BCHW tensors in [0, 1] with identical shapes. Stage 1
    transfers diffusion-derived high frequencies to the bicubic LR anchor.
    Stage 2 extracts a bounded residual from that reconstruction and anchors it
    to the LR image again.
    """
    if sr.ndim != 4 or lr_up.ndim != 4 or sr.shape != lr_up.shape:
        raise ValueError("sr and lr_up must be equally shaped BCHW tensors")

    sr_high = sr - _mean_lowpass(sr, stage1_kernel)
    stage1 = (lr_up + float(stage1_gain) * sr_high).clamp(0.0, 1.0)

    if int(stage2_kernel) <= 1 or abs(float(stage2_gain)) < 1e-8:
        return stage1

    stage1_high = stage1 - _mean_lowpass(stage1, stage2_kernel)
    clip = float(highpass_clip)
    if clip > 0.0:
        mode = str(clip_mode).lower()
        if mode in {"hard", "clamp"}:
            stage1_high = stage1_high.clamp(-clip, clip)
        elif mode in {"soft", "tanh"}:
            stage1_high = torch.tanh(stage1_high / max(clip, 1e-6)) * clip
        else:
            raise ValueError(f"Unsupported clip_mode: {clip_mode}")

    return (lr_up + float(stage2_gain) * stage1_high).clamp(0.0, 1.0)

