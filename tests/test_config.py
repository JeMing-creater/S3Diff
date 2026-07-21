from pathlib import Path

from s3diff.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_best_config_inheritance() -> None:
    config = load_config(ROOT / "configs" / "train_tcga.yml")
    assert config["data"]["root"] == "./data/tcga"
    assert config["data"]["training_datasets"] == ["TCGA-LUAD", "TCGA-KIRC", "TCGA-LIHC"]
    assert config["sr"]["vfm"]["name"] == "dinov3"
    assert config["sr"]["vfm"]["unfreeze_last_blocks"] == 1
    assert config["sr"]["lr"] == 3.0e-6
    assert config["sr"]["vfm"]["lr"] == 6.0e-7
    assert config["sr"]["train_steps"] == 60000
    assert config["sr"]["grad_accum"] == 2
    assert config["sr"]["loss_mode"] == "s3_final"
    assert config["sr"]["image_loss_weight"] == 0.12
    assert config["sr"]["semantic_energy_weight"] == 0.04
    assert config["sr"]["sample_steps"] == 30
    assert config["sr"]["lr_latent_strength"] == 0.20
    assert config["sr"]["output_refine_mode"] == "lr_hf_cascade"
    assert config["sr"]["freq_highpass_scale"] == 2.10
    assert config["sr"]["cascade_highpass_scale"] == 1.15
    assert config["sr"]["cascade_highpass_clip"] == 0.12
    assert config["sr"]["cascade_highpass_clip_mode"] == "hard"
