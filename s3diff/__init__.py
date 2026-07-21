"""S3-Diff: Structural Semantic Synergy Diffusion Model."""

from __future__ import annotations

from importlib import import_module

__version__ = "0.1.0"

__all__ = [
    "DiffusionSRControlNetTrainer",
    "SRTrainConfig",
    "VFMConfig",
    "VFMControlGenerator",
    "refine_lr_hf_cascade",
]


def __getattr__(name: str):
    if name in {"DiffusionSRControlNetTrainer", "SRTrainConfig"}:
        module = import_module(".trainer", __name__)
        return getattr(module, name)
    if name in {"VFMConfig", "VFMControlGenerator"}:
        module = import_module(".vfm_control", __name__)
        return getattr(module, name)
    if name == "refine_lr_hf_cascade":
        module = import_module(".refinement", __name__)
        return getattr(module, name)
    raise AttributeError(name)

