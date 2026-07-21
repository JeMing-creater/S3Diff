import torch

from s3diff.refinement import refine_lr_hf_cascade


def test_refinement_is_bounded_and_shape_preserving() -> None:
    generator = torch.Generator().manual_seed(7)
    sr = torch.rand((2, 3, 32, 32), generator=generator)
    lr_up = torch.rand((2, 3, 32, 32), generator=generator)
    result = refine_lr_hf_cascade(sr, lr_up)
    assert result.shape == sr.shape
    assert float(result.min()) >= 0.0
    assert float(result.max()) <= 1.0


def test_constant_diffusion_image_returns_lr_anchor() -> None:
    sr = torch.full((1, 3, 32, 32), 0.4)
    lr_up = torch.full((1, 3, 32, 32), 0.7)
    result = refine_lr_hf_cascade(sr, lr_up)
    assert torch.allclose(result, lr_up, atol=1e-6)

