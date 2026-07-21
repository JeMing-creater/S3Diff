import os
import re
import shutil
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from PIL import Image, ImageFilter
import numpy as np

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from diffusers import AutoencoderKL, UNet2DConditionModel, ControlNetModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

from .metrics import SRMetrics
from .refinement import refine_lr_hf_cascade
from .vfm_control import VFMConfig, VFMControlGenerator


@dataclass
class SRTrainConfig:
    # -------------------------
    # basic / io
    # -------------------------
    output_dir: str = "./outputs"
    checkpoint: str = "s3diff"
    training_datasets: str = ""
    device: str = "cuda"
    seed: int = 42

    # -------------------------
    # pretrained weights
    # -------------------------
    pretrained_sd15: str = "runwayml/stable-diffusion-v1-5"
    token: Optional[str] = None          # HuggingFace token（可选）
    hf_endpoint: str = ""
    sd_variant: str = "fp16"
    sd_use_safetensors: bool = True
    hf_local_files_only: bool = False
    local_dir: str = "./weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    repo_dir: Optional[str] = "./third_party/dinov3"
    vfm_name: str = "dinov3"
    vfm_variant: str = "dinov3_vitb16_lvd1689m"
    vfm_backend: str = "dinov3_hub"
    vfm_image_size: int = 256
    vfm_patch_size: int = 16
    vfm_control_mode: str = "energy_edge_gray"
    vfm_normalize: bool = True
    vfm_timm_model_name: str = "vit_base_patch16_dinov3"
    vfm_pretrained: bool = True
    vfm_num_prefix_tokens: Optional[int] = 5
    allow_control_fallback: bool = False

    # -------------------------
    # training
    # -------------------------
    lr: float = 3e-6
    train_steps: int = 60000
    grad_accum: int = 2
    mixed_precision: str = "fp16"        # "fp16" | "bf16" | "no"
    save_every: int = 1000               # 覆盖式 latest 保存频率
    val_every: int = 1000
    val_batches: int = 8
    sample_steps: int = 30
    val_vis_keep: int = 8

    # -------------------------
    # checkpoint behavior
    # -------------------------
    save_full_ckpt: bool = True
    resume_ckpt: Optional[str] = None    # 手动指定恢复路径（可选）

    # -------------------------
    # DINOv3 adaptation
    # -------------------------
    vfm_unfreeze_last_blocks: int = 1
    vfm_warmup_steps: int = 0
    vfm_lr: Optional[float] = 6e-7
    ssa_disc_scale: float = 1.0
    ssa_w_min: float = 1.0
    ssa_w_max: float = 1.8
    ssa_w_gamma: float = 0.7
    ssa_disc_smooth_ksize: float = 7
    ssa_warmup_steps: float = 500
    ssa_ramp_steps: float = 2500
    ssa_alpha_up: float = 0.65

    # -------------------------
    # Image-domain positive feedback losses
    # -------------------------
    # These losses decode the predicted clean latent x0 during training and
    # directly optimize metric-aligned image properties. Defaults are disabled
    # to keep old configs reproducible.
    image_loss_weight: float = 0.12
    image_l1_weight: float = 0.70
    image_grad_weight: float = 0.90
    image_color_weight: float = 0.05
    image_perceptual_weight: float = 0.35
    image_perceptual_size: int = 512
    semantic_energy_weight: float = 0.04
    image_disc_scale: float = 1.20
    image_loss_warmup_steps: int = 0
    image_color_ksize: int = 17
    loss_mode: str = "s3_final"

    # Diffusion sampling anchor for SR. Training remains unchanged; inference can
    # start from a noised LR-up latent instead of pure random noise to preserve
    # spatial alignment.
    init_from_lr_latent: bool = True
    lr_latent_strength: float = 0.20
    enable_frequency_consistency: bool = True
    output_refine_mode: str = "lr_hf_cascade"
    freq_lowpass_ksize: int = 5
    freq_highpass_scale: float = 2.10
    freq_lowmix_alpha: float = 0.0
    cascade_lowpass_ksize: int = 7
    cascade_highpass_scale: float = 1.15
    cascade_highpass_clip: float = 0.12
    cascade_highpass_clip_mode: str = "hard"
    


    # -------------------------
    # bookkeeping (optional)
    # -------------------------
    init_best_psnr: float = -1e9         # 用于 resume 后 best tracking
    init_best_score: Optional[float] = None
    best_metric: str = "LPIPS_raw"
    best_mode: str = "min"
    init_best_step: int = 0

    # -------------------------
    # ✅ Color correction (inference-time, used in validate metrics)
    # -------------------------
    enable_color_correction: bool = False
    color_correction_method: str = "gain"   # currently: reinhard
    color_correction_ref: str = "lr"            # ✅ "lr" (recommended), or "template"
    color_template_path: str = ""               # used when ref="template"
    color_lowpass_ksize: int = 51              # ✅ blur LR_up reference to stabilize stain (odd >=1)

    # 强约束：防止爆色
    color_gain_min: float = 0.9
    color_gain_max: float = 1.1

    # 组织mask
    color_use_tissue_mask: bool = True
    tissue_s_thr: float = 0.10
    tissue_v_thr: float = 0.92
    bg_v_thr: float = 0.97
    bg_s_thr: float = 0.06
    
    
def make_control_image_from_lr_fallback(lr_up: torch.Tensor) -> torch.Tensor:
    """
    兜底控制图（不依赖 SAM，不依赖 VFM）。
    lr_up: [B,3,512,512] in [0,1]
    return: [B,3,512,512] => (gray, edge, gray)
    """
    gray = lr_up.mean(dim=1, keepdim=True)  # [B,1,H,W]
    dx = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1])
    dy = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :])
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    edge = torch.clamp(dx + dy, 0.0, 1.0)
    ctrl = torch.cat([gray, edge, gray], dim=1)
    return ctrl


class DiffusionSRControlNetTrainer:
    def __init__(self, cfg: SRTrainConfig, token: Optional[str] = None):
        self.cfg = cfg
        loss_mode = str(getattr(cfg, "loss_mode", "s3_final") or "s3_final").lower()
        if loss_mode not in {"s3", "s3_final", "s3diff", "s3_diff"}:
            raise ValueError("The release supports only the S3-Diff three-term objective")
        os.makedirs(cfg.output_dir, exist_ok=True)
        self.is_distributed = False
        self.rank = 0
        self.world_size = 1
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                self.is_distributed = True
                self.rank = int(dist.get_rank())
                self.world_size = int(dist.get_world_size())
        except Exception:
            pass
        self.is_main_process = self.rank == 0

        endpoint = str(getattr(cfg, "hf_endpoint", "") or "").strip()
        if endpoint:
            endpoint = endpoint.rstrip("/")
            os.environ["HF_ENDPOINT"] = endpoint
            try:
                import huggingface_hub.constants as hf_constants

                hf_constants.ENDPOINT = endpoint
            except Exception:
                pass

        if token is not None and str(token).strip().lower() in {"", "none", "null", "hf_token", "your_token"}:
            token = None
        variant = str(getattr(cfg, "sd_variant", "") or "").strip() or None
        use_safetensors = bool(getattr(cfg, "sd_use_safetensors", True))
        local_files_only = bool(getattr(cfg, "hf_local_files_only", False))
        sd_kwargs = {
            "token": token,
            "variant": variant,
            "use_safetensors": use_safetensors,
            "local_files_only": local_files_only,
        }
        hf_kwargs = {"token": token, "local_files_only": local_files_only}

        self.device = torch.device(cfg.device)
        self.metrics = SRMetrics(device=self.device)

        # DINOv3 semantic control generator.
        self.vfm_cfg = VFMConfig(
            name=str(getattr(cfg, "vfm_name", "dinov3")),
            variant=str(getattr(cfg, "vfm_variant", "dinov3_vitb16_lvd1689m")),
            local_dir=cfg.local_dir,
            repo_dir=getattr(cfg, "repo_dir", None),
            image_size=int(getattr(cfg, "vfm_image_size", 256)),
            patch_size=int(getattr(cfg, "vfm_patch_size", 16)),
            control_mode=str(getattr(cfg, "vfm_control_mode", "energy_edge_gray")),
            normalize=bool(getattr(cfg, "vfm_normalize", True)),
            backend=str(getattr(cfg, "vfm_backend", "auto")),
            timm_model_name=str(getattr(cfg, "vfm_timm_model_name", "vit_base_patch16_dinov3")),
            pretrained=bool(getattr(cfg, "vfm_pretrained", True)),
            num_prefix_tokens=getattr(cfg, "vfm_num_prefix_tokens", None),
        )
        self.ctrl_gen = VFMControlGenerator(self.vfm_cfg, device=self.device)
        self._warned_control_fallback = False

        self.vfm_unfreeze_last_blocks = int(getattr(cfg, "vfm_unfreeze_last_blocks", 1) or 0)
        self.ctrl_gen.set_trainable(unfreeze_last_n_blocks=self.vfm_unfreeze_last_blocks, train_ln=True)

        print(
            f"[VFM] enabled: {self.vfm_cfg.variant} | local_dir={self.vfm_cfg.local_dir} | "
            f"unfreeze_last_blocks={self.vfm_unfreeze_last_blocks}"
        )

        # best tracking. Default keeps legacy best-PSNR behavior; LPIPS-focused
        # runs can set best_metric=LPIPS and best_mode=min.
        self.best_metric = str(getattr(cfg, "best_metric", "PSNR") or "PSNR")
        self.best_mode = str(getattr(cfg, "best_mode", "max") or "max").lower()
        if self.best_mode not in {"min", "max"}:
            metric_l = self.best_metric.lower()
            self.best_mode = "min" if ("lpips" in metric_l or "l1" in metric_l) else "max"
        self.best_psnr = float(getattr(cfg, "init_best_psnr", -1e9))
        init_best_score = getattr(cfg, "init_best_score", None)
        if init_best_score is None:
            init_best_score = self.best_psnr if self.best_metric.upper() == "PSNR" else (float("inf") if self.best_mode == "min" else -float("inf"))
        self.best_score = float(init_best_score)
        self.best_step = int(getattr(cfg, "init_best_step", 0))

        # ----------------------------
        # SD1.5 components
        # ----------------------------
        self.tokenizer = CLIPTokenizer.from_pretrained(
            cfg.pretrained_sd15, subfolder="tokenizer", **hf_kwargs
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            cfg.pretrained_sd15, subfolder="text_encoder", **sd_kwargs
        ).to(self.device)
        self.vae = AutoencoderKL.from_pretrained(
            cfg.pretrained_sd15, subfolder="vae", **sd_kwargs
        ).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(
            cfg.pretrained_sd15, subfolder="unet", **sd_kwargs
        ).to(self.device)

        # ControlNet init from UNet
        self.controlnet = ControlNetModel.from_unet(self.unet).to(self.device)

        self.noise_scheduler = DDPMScheduler.from_pretrained(
            cfg.pretrained_sd15, subfolder="scheduler", **hf_kwargs
        )

        # freeze base
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.vae.eval()
        self.unet.eval()
        self.text_encoder.eval()

        # train ControlNet + EnergyHead + optional VFM blocks
        self.controlnet.train()
        self._build_optimizer()

        # AMP
        self.use_amp = (cfg.mixed_precision in ("fp16", "bf16"))
        self.autocast_dtype = torch.float16 if cfg.mixed_precision == "fp16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(cfg.mixed_precision == "fp16"))

        # cache empty prompt
        self.empty_prompt_embeds = self._encode_text([""]) 

    @staticmethod
    def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
        return model.module if hasattr(model, "module") else model

    def _build_optimizer(self) -> None:
        main_params = list(self.controlnet.parameters())
        if hasattr(self, "ctrl_gen") and self.ctrl_gen is not None and hasattr(self.ctrl_gen, "energy_head"):
            main_params += [p for p in self.ctrl_gen.energy_head.parameters() if p.requires_grad]

        param_groups = [{"params": main_params, "lr": float(self.cfg.lr)}]
        vfm_params = []
        if hasattr(self, "ctrl_gen") and self.ctrl_gen is not None and hasattr(self.ctrl_gen, "trainable_vfm_named_parameters"):
            vfm_params = [p for _name, p in self.ctrl_gen.trainable_vfm_named_parameters()]
        if vfm_params:
            vfm_lr = getattr(self.cfg, "vfm_lr", None)
            if vfm_lr is None:
                vfm_lr = float(self.cfg.lr)
            param_groups.append({"params": vfm_params, "lr": float(vfm_lr)})
            num_vfm = sum(int(p.numel()) for p in vfm_params)
            print(f"[VFM] trainable backbone params={num_vfm} lr={float(vfm_lr):.3e}")

        self.optimizer = AdamW(param_groups)
        
        
        
    # ----------------------------
    # helpers
    # ----------------------------
    @torch.no_grad()
    def _encode_text(self, prompts):
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).to(self.device)
        return self.text_encoder(**tokens).last_hidden_state  # [B,77,768]

    @torch.no_grad()
    def _vae_encode(self, x_01: torch.Tensor) -> torch.Tensor:
        x = x_01 * 2.0 - 1.0
        latents = self.vae.encode(x).latent_dist.mode()
        return latents * 0.18215

    @torch.no_grad()
    def _vae_decode(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents / 0.18215
        img = self.vae.decode(latents).sample
        img = (img + 1.0) / 2.0
        return img.clamp(0, 1)

    def _vae_decode_train(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Differentiable VAE decode for image-domain training losses.
        VAE parameters are frozen, but gradients can flow through the decoder
        to the predicted latent and therefore to ControlNet.
        """
        latents = latents / 0.18215
        img = self.vae.decode(latents).sample
        img = (img + 1.0) / 2.0
        return img.clamp(0, 1)

    def _predict_x0_from_noise(
        self,
        noisy_latents: torch.Tensor,
        noise_pred: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Recover predicted clean latent x0 from epsilon/v-prediction output.
        This mirrors DDPM math and is used only for auxiliary image losses.
        """
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
            device=noisy_latents.device,
            dtype=noisy_latents.dtype,
        )
        alpha_prod_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1)
        beta_prod_t = 1.0 - alpha_prod_t
        prediction_type = str(getattr(self.noise_scheduler.config, "prediction_type", "epsilon"))

        if prediction_type == "epsilon":
            pred_x0 = (noisy_latents - beta_prod_t.sqrt() * noise_pred) / alpha_prod_t.sqrt().clamp_min(1e-6)
        elif prediction_type == "v_prediction":
            pred_x0 = alpha_prod_t.sqrt() * noisy_latents - beta_prod_t.sqrt() * noise_pred
        elif prediction_type == "sample":
            pred_x0 = noise_pred
        else:
            raise ValueError(f"Unsupported scheduler prediction_type={prediction_type}")
        return pred_x0

    @staticmethod
    def _edge_map_01(x_01: torch.Tensor) -> torch.Tensor:
        gray = x_01.mean(dim=1, keepdim=True)
        dx = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1])
        dy = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :])
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        edge = dx + dy
        b = edge.shape[0]
        flat = edge.view(b, -1)
        lo = flat.min(dim=1).values.view(b, 1, 1, 1)
        hi = flat.max(dim=1).values.view(b, 1, 1, 1)
        return ((edge - lo) / (hi - lo + 1e-6)).clamp(0, 1)

    @staticmethod
    def _weighted_l1(x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if weight.shape[1] == 1 and x.shape[1] != 1:
            weight = weight.expand(-1, x.shape[1], -1, -1)
        weight = weight / weight.mean().detach().clamp_min(1e-6)
        return (weight * (x - y).abs()).mean()

    def _s3_final_feedback_loss(
        self,
        sr_pred: Optional[torch.Tensor],
        hr: torch.Tensor,
        lr_up: torch.Tensor,
        disc_map: torch.Tensor,
        energy_up: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Final S^3-Diff feedback keeps the training objective to three losses:
        1) SAM-weighted diffusion loss, computed in the main loop.
        2) SAM-weighted image fidelity loss.
        3) DINOv3 semantic-energy alignment to SAM/edge structure.
        """
        hr_edge = self._edge_map_01(hr)
        lr_edge = self._edge_map_01(lr_up)
        disc = disc_map.float().clamp(0, 1)
        target_structure = (0.60 * disc + 0.30 * hr_edge + 0.10 * lr_edge).clamp(0, 1)

        if sr_pred is not None:
            img_w = (1.0 + float(getattr(self.cfg, "image_disc_scale", 1.0)) * target_structure).clamp(1.0, 3.0)
            loss_l1 = self._weighted_l1(sr_pred, hr, img_w)

            sr_edge = self._edge_map_01(sr_pred)
            loss_grad = self._weighted_l1(sr_edge, hr_edge, img_w[:, :1])

            k = int(getattr(self.cfg, "image_color_ksize", 17) or 0)
            if k > 1:
                if k % 2 == 0:
                    k += 1
                pad = k // 2
                sr_low = F.avg_pool2d(F.pad(sr_pred, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)
                hr_low = F.avg_pool2d(F.pad(hr, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)
            else:
                sr_low, hr_low = sr_pred, hr
            loss_color = F.l1_loss(sr_low, hr_low)

            perceptual_weight = float(getattr(self.cfg, "image_perceptual_weight", 0.0) or 0.0)
            if perceptual_weight > 0.0:
                p_size = int(getattr(self.cfg, "image_perceptual_size", 256) or 256)
                sr_p = sr_pred.clamp(0, 1)
                hr_p = hr.clamp(0, 1)
                if p_size > 0 and sr_p.shape[-1] != p_size:
                    sr_p = F.interpolate(sr_p, size=(p_size, p_size), mode="bilinear", align_corners=False)
                    hr_p = F.interpolate(hr_p, size=(p_size, p_size), mode="bilinear", align_corners=False)
                with torch.amp.autocast("cuda", enabled=False):
                    loss_perceptual = self.metrics.lpips_fn(
                        sr_p.float() * 2.0 - 1.0,
                        hr_p.float() * 2.0 - 1.0,
                    ).mean()
            else:
                loss_perceptual = hr.new_tensor(0.0)

            loss_image = (
                float(getattr(self.cfg, "image_l1_weight", 1.0)) * loss_l1
                + float(getattr(self.cfg, "image_grad_weight", 0.25)) * loss_grad
                + float(getattr(self.cfg, "image_color_weight", 0.10)) * loss_color
                + perceptual_weight * loss_perceptual
            )
        else:
            loss_image = hr.new_tensor(0.0)
            loss_l1 = loss_grad = loss_color = loss_perceptual = hr.new_tensor(0.0)

        if energy_up is not None:
            loss_semantic = F.l1_loss(energy_up.float().clamp(0, 1), target_structure.detach())
        else:
            loss_semantic = hr.new_tensor(0.0)

        return {
            "image": loss_image,
            "semantic": loss_semantic,
            "image_l1": loss_l1.detach(),
            "image_grad": loss_grad.detach(),
            "image_color": loss_color.detach(),
            "image_perceptual": loss_perceptual.detach(),
            "structure_mean": target_structure.detach().mean(),
        }

    def _build_control(self, lr_up_512: torch.Tensor) -> torch.Tensor:
        """
        lr_up_512: [B,3,512,512] in [0,1]
        return: [B,3,512,512] in [0,1]
        """
        try:
            return self.ctrl_gen(lr_up_512)
        except Exception as e:
            if not bool(getattr(self.cfg, "allow_control_fallback", False)):
                raise RuntimeError("DINOv3 control generation failed") from e
            if not self._warned_control_fallback:
                print(f"[WARN] VFM control failed once, fallback to lr-edge control. err={e}")
                self._warned_control_fallback = True
            return make_control_image_from_lr_fallback(lr_up_512)

    def _build_control_train(self, lr_up_512: torch.Tensor) -> torch.Tensor:
        """
        Training control path with gradients through selected DINOv3 layers.
        """
        try:
            return self.ctrl_gen.forward_train(lr_up_512)
        except Exception as e:
            if not bool(getattr(self.cfg, "allow_control_fallback", False)):
                raise RuntimeError("DINOv3 training control generation failed") from e
            if not self._warned_control_fallback:
                print(f"[WARN] VFM control failed once, fallback to lr-edge control. err={e}")
                self._warned_control_fallback = True
            return make_control_image_from_lr_fallback(lr_up_512)

    @torch.no_grad()
    def _build_control_eval(self, lr_up_512: torch.Tensor) -> torch.Tensor:
        """
        验证/采样用 control：no_grad，保证速度与确定性
        """
        try:
            return self.ctrl_gen(lr_up_512)
        except Exception as e:
            if not bool(getattr(self.cfg, "allow_control_fallback", False)):
                raise RuntimeError("DINOv3 evaluation control generation failed") from e
            if not self._warned_control_fallback:
                print(f"[WARN] VFM control failed once, fallback to lr-edge control. err={e}")
                self._warned_control_fallback = True
            return make_control_image_from_lr_fallback(lr_up_512)

    @torch.no_grad()
    def _init_sampling_latents(
        self,
        lr_up_512: torch.Tensor,
        num_steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return initial latents and the timesteps used for reverse diffusion.
        Default behavior matches the original code: pure random latents.
        Optional SR-oriented behavior starts from a noised LR-up latent, which
        keeps the process generative while anchoring global structure.
        """
        bsz = lr_up_512.shape[0]
        self.noise_scheduler.set_timesteps(int(num_steps), device=self.device)
        timesteps = self.noise_scheduler.timesteps

        if not bool(getattr(self.cfg, "init_from_lr_latent", False)):
            latents = torch.randn((bsz, 4, 64, 64), device=self.device)
            return latents, timesteps

        strength = float(getattr(self.cfg, "lr_latent_strength", 0.55) or 0.55)
        strength = max(1.0 / float(max(int(num_steps), 1)), min(strength, 1.0))
        init_timestep = min(int(round(int(num_steps) * strength)), int(num_steps))
        init_timestep = max(init_timestep, 1)
        t_start = max(int(num_steps) - init_timestep, 0)
        timesteps = timesteps[t_start:]

        lr_latents = self._vae_encode(lr_up_512)
        noise = torch.randn_like(lr_latents)
        latent_timestep = timesteps[:1].repeat(bsz)
        latents = self.noise_scheduler.add_noise(lr_latents, noise, latent_timestep)
        return latents, timesteps

    def _apply_frequency_consistency_batch(
        self,
        sr: torch.Tensor,
        lr_up: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(getattr(self.cfg, "enable_frequency_consistency", False)):
            return sr
        mode = str(getattr(self.cfg, "output_refine_mode", "frequency") or "frequency").lower()
        k = int(getattr(self.cfg, "freq_lowpass_ksize", 31) or 0)
        if k <= 1:
            return sr
        if k % 2 == 0:
            k += 1
        pad = k // 2
        scale = float(getattr(self.cfg, "freq_highpass_scale", 1.0))
        sr_low = F.avg_pool2d(F.pad(sr, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)
        lr_low = F.avg_pool2d(F.pad(lr_up, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)
        sr_high = sr - sr_low
        if mode in {"sr_unsharp", "self_hf", "self_unsharp"}:
            return (sr + scale * sr_high).clamp(0, 1)
        if mode in {"lr_hf", "hf"}:
            return (lr_up + scale * sr_high).clamp(0, 1)
        if mode in {"lr_hf_cascade", "cascade_hf", "hf_polish"}:
            return refine_lr_hf_cascade(
                sr,
                lr_up,
                stage1_kernel=k,
                stage1_gain=scale,
                stage2_kernel=int(getattr(self.cfg, "cascade_lowpass_ksize", 7) or 0),
                stage2_gain=float(getattr(self.cfg, "cascade_highpass_scale", 1.15) or 0.0),
                highpass_clip=float(getattr(self.cfg, "cascade_highpass_clip", 0.12) or 0.0),
                clip_mode=str(getattr(self.cfg, "cascade_highpass_clip_mode", "hard") or "hard"),
            )
        if mode in {"s3_twoterm", "s3_final", "s3_synergy"}:
            alpha = float(getattr(self.cfg, "freq_lowmix_alpha", 0.0) or 0.0)
            low_delta = sr_low - lr_low
            return (lr_up + scale * sr_high + alpha * low_delta).clamp(0, 1)
        return (lr_low + scale * sr_high).clamp(0, 1)
    
    
    def _reinhard_color_match_u8(self, src_rgb_u8: np.ndarray, ref_rgb_u8: np.ndarray) -> np.ndarray:
        """
        Reinhard color transfer in LAB space (8-bit).
        src_rgb_u8/ref_rgb_u8: [H,W,3] uint8 RGB
        return: corrected RGB uint8 [H,W,3]
        """
        src_lab = Image.fromarray(src_rgb_u8, mode="RGB").convert("LAB")
        ref_lab = Image.fromarray(ref_rgb_u8, mode="RGB").convert("LAB")

        src = np.array(src_lab).astype(np.float32)  # [H,W,3]
        ref = np.array(ref_lab).astype(np.float32)

        src_flat = src.reshape(-1, 3)
        ref_flat = ref.reshape(-1, 3)

        src_mu = src_flat.mean(axis=0)
        src_std = src_flat.std(axis=0)
        ref_mu = ref_flat.mean(axis=0)
        ref_std = ref_flat.std(axis=0)

        # avoid divide-by-zero / over-amplification
        src_std = np.maximum(src_std, 1.0)
        ref_std = np.maximum(ref_std, 1.0)

        out = (src - src_mu) / src_std
        out = out * ref_std + ref_mu
        out = np.clip(out, 0, 255).astype(np.uint8)

        out_rgb = Image.fromarray(out, mode="LAB").convert("RGB")
        return np.array(out_rgb, dtype=np.uint8)

    
    def _gaussian_blur_u8(self, rgb_u8: np.ndarray, ksize: int = 51) -> np.ndarray:
        """
        Low-pass filtering (Gaussian blur) for uint8 RGB image.
        ksize: odd int, larger => more global/low-frequency only.
        """
        k = int(ksize)
        if k < 1:
            return rgb_u8
        if k % 2 == 0:
            k += 1

        # radius mapping: ksize≈6*radius (heuristic)
        radius = max(1, k // 6)
        return np.array(
            Image.fromarray(rgb_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=radius)),
            dtype=np.uint8,
        )
    
    def _apply_color_correction_batch(self, sr_01: torch.Tensor, lr_up_01: torch.Tensor) -> torch.Tensor:
        """
        Safe color correction:
        - method="gain": bounded per-channel gain matching (LR_up as reference)
        ✅ tissue mask computed from LR_up (more stable than SR)
        ✅ optional low-pass on LR_up to stabilize stain bias (color_lowpass_ksize)
        """
        if not bool(getattr(self.cfg, "enable_color_correction", True)):
            return sr_01

        method = str(getattr(self.cfg, "color_correction_method", "gain")).lower()
        if method not in ["gain", "wb", "white_balance"]:
            # keep other methods as no-op for now
            return sr_01

        gain_min = float(getattr(self.cfg, "color_gain_min", 0.9))
        gain_max = float(getattr(self.cfg, "color_gain_max", 1.1))
        eps = 1e-6

        use_mask = bool(getattr(self.cfg, "color_use_tissue_mask", True))
        s_thr = float(getattr(self.cfg, "tissue_s_thr", 0.10))
        v_thr = float(getattr(self.cfg, "tissue_v_thr", 0.92))
        bg_v_thr = float(getattr(self.cfg, "bg_v_thr", 0.97))
        bg_s_thr = float(getattr(self.cfg, "bg_s_thr", 0.06))

        # -------------------------
        # 1) build tissue mask (✅ from LR_up, not SR)
        # -------------------------
        if use_mask:
            x = lr_up_01.clamp(0, 1)  # ✅ key change: use LR_up
            r, g, b = x[:, 0], x[:, 1], x[:, 2]
            mx = torch.maximum(torch.maximum(r, g), b)
            mn = torch.minimum(torch.minimum(r, g), b)
            diff = mx - mn
            v = mx
            s = torch.zeros_like(v)
            s = torch.where(mx > eps, diff / (mx + eps), s)

            tissue = (s > s_thr) | (v < v_thr)
            bg = (v > bg_v_thr) & (s < bg_s_thr)
            tissue = tissue & (~bg)
            mask = tissue.float().unsqueeze(1)  # [B,1,H,W]
        else:
            mask = torch.ones((sr_01.shape[0], 1, sr_01.shape[2], sr_01.shape[3]),
                            device=sr_01.device, dtype=sr_01.dtype)

        # -------------------------
        # 2) low-pass on LR_up reference (✅ enable color_lowpass_ksize)
        # -------------------------
        k = int(getattr(self.cfg, "color_lowpass_ksize", 0) or 0)
        ref = lr_up_01
        if k and k > 1:
            if k % 2 == 0:
                k += 1
            # avg_pool2d as a fast low-pass approximation
            pad = k // 2
            ref = torch.nn.functional.avg_pool2d(
                torch.nn.functional.pad(ref, (pad, pad, pad, pad), mode="reflect"),
                kernel_size=k,
                stride=1,
            )

        # -------------------------
        # 3) masked per-channel mean + bounded gain
        # -------------------------
        def masked_mean(img, m):
            w = m.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
            return (img * m).sum(dim=(2, 3), keepdim=True) / w  # [B,3,1,1]

        src = sr_01
        mu_src = masked_mean(src, mask)
        mu_ref = masked_mean(ref, mask)

        gain = (mu_ref / (mu_src + eps)).clamp(gain_min, gain_max)  # [B,3,1,1]
        out = src * (1.0 - mask) + (src * gain) * mask
        return out.clamp(0, 1)

    # ----------------------------
    # checkpoint utils
    # ----------------------------
    def _ckpt_root_dir(self) -> str:
        return os.path.join(self.cfg.output_dir, getattr(self.cfg, "ckpt_root", "checkpoints"))

    def _ckpt_dir(self, step: int) -> str:
        return os.path.join(self._ckpt_root_dir(), f"step_{step:08d}")

    def _find_latest_checkpoint(self) -> Optional[str]:
        ckpt_root = self._ckpt_root_dir()
        if not os.path.isdir(ckpt_root):
            return None

        # ✅ New: prefer "latest" dir (single latest checkpoint)
        latest_dir = os.path.join(ckpt_root, "latest")
        if os.path.isdir(os.path.join(latest_dir, "controlnet")):
            # if full ckpt required, check trainer_state.pt
            if getattr(self.cfg, "save_full_ckpt", False):
                if os.path.isfile(os.path.join(latest_dir, "trainer_state.pt")):
                    return latest_dir
            else:
                return latest_dir

        # Fallback: legacy step_XXXXXXXX dirs (keep for backward compatibility)
        step_re = re.compile(r"^step_(\d+)$")
        best_step = -1
        best_dir = None

        for name in os.listdir(ckpt_root):
            m = step_re.match(name)
            if not m:
                continue
            step = int(m.group(1))
            d = os.path.join(ckpt_root, name)

            if not os.path.isdir(os.path.join(d, "controlnet")):
                continue

            if getattr(self.cfg, "save_full_ckpt", False):
                if not os.path.isfile(os.path.join(d, "trainer_state.pt")):
                    continue

            if step > best_step:
                best_step = step
                best_dir = d

        return best_dir


    def _prune_val_vis(self):
        keep = int(getattr(self.cfg, "val_vis_keep", 0) or 0)
        if keep <= 0:
            return

        vis_base = os.path.join(self.cfg.output_dir, "val_vis")
        if not os.path.isdir(vis_base):
            return

        step_re = re.compile(r"^step_(\d+)$")
        items = []
        for name in os.listdir(vis_base):
            m = step_re.match(name)
            if not m:
                continue
            step = int(m.group(1))
            d = os.path.join(vis_base, name)
            if os.path.isdir(d):
                items.append((step, d))

        # 少于等于 keep，无需清理
        if len(items) <= keep:
            return

        # 按 step 从小到大排序，删最旧的
        items.sort(key=lambda x: x[0])
        to_delete = items[: max(0, len(items) - keep)]

        for step, d in to_delete:
            try:
                shutil.rmtree(d)
                print(f"[val_vis] pruned old vis: step={step} dir={d}")
            except Exception as e:
                print(f"[WARN] failed to prune val_vis dir={d}: {e}")
    
    def save_checkpoint(self, step: int, is_best: bool = False):
        """
        Save checkpoint in an overwrite manner:
        - latest  -> <output_dir>/checkpoints/latest
        - best    -> <output_dir>/checkpoints/best

        Contents:
        - controlnet/ (diffusers save_pretrained)
        - trainer_state.pt
        - vfm_control.pt   (EnergyHead etc. in VFMControlGenerator)  [Option A]
        - meta.json
        """
        if not getattr(self, "is_main_process", True):
            return
        import os
        import json
        import shutil
        import time

        ckpt_root = self._ckpt_root_dir()
        os.makedirs(ckpt_root, exist_ok=True)

        tag = "best" if is_best else "latest"
        dst_dir = os.path.join(ckpt_root, tag)
        tmp_dir = os.path.join(ckpt_root, f"._tmp_{tag}_{int(time.time())}_{int(step)}")

        # start clean tmp
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)

        # -------------------------
        # 1) save controlnet weights (diffusers format)
        # -------------------------
        ctrl_dir = os.path.join(tmp_dir, "controlnet")
        os.makedirs(ctrl_dir, exist_ok=True)
        try:
            self._unwrap_model(self.controlnet).save_pretrained(ctrl_dir)
        except Exception as e:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(f"controlnet.save_pretrained failed: {e}")

        # -------------------------
        # 2) save trainer state  (IMPORTANT: keep both keys)
        # -------------------------
        trainer_state = {
            "step": int(step),
            "global_step": int(step),  # forward/backward compatible
            "best_psnr": float(getattr(self, "best_psnr", 0.0)),
            "best_metric": str(getattr(self, "best_metric", "PSNR")),
            "best_mode": str(getattr(self, "best_mode", "max")),
            "best_score": float(getattr(self, "best_score", getattr(self, "best_psnr", 0.0))),
            "best_step": int(getattr(self, "best_step", 0)),
            "training_datasets": str(getattr(self.cfg, "training_datasets", "")),
            "optimizer": self.optimizer.state_dict() if getattr(self, "optimizer", None) is not None else None,
            "scaler": self.scaler.state_dict() if getattr(self, "scaler", None) is not None else None,
        }
        torch.save(trainer_state, os.path.join(tmp_dir, "trainer_state.pt"))

        # -------------------------
        # 3) save VFM control (EnergyHead only)  [Option A]
        # -------------------------
        if hasattr(self, "ctrl_gen") and self.ctrl_gen is not None:
            vfm_path = os.path.join(tmp_dir, "vfm_control.pt")
            # requires VFMControlGenerator.save_ckpt()
            self.ctrl_gen.save_ckpt(vfm_path)

        # -------------------------
        # 4) meta.json
        # -------------------------
        meta = {
            "step": int(step),
            "global_step": int(step),
            "is_best": bool(is_best),
            "best_psnr": float(getattr(self, "best_psnr", 0.0)),
            "best_metric": str(getattr(self, "best_metric", "PSNR")),
            "best_mode": str(getattr(self, "best_mode", "max")),
            "best_score": float(getattr(self, "best_score", getattr(self, "best_psnr", 0.0))),
            "best_step": int(getattr(self, "best_step", 0)),
            "output_dir": str(getattr(self.cfg, "output_dir", "")),
            "training_datasets": str(getattr(self.cfg, "training_datasets", "")),
            "note": "overwrite checkpoint (only keep latest/best)",
        }
        with open(os.path.join(tmp_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        # -------------------------
        # 5) atomic replace dst_dir
        # -------------------------
        if os.path.isdir(dst_dir):
            shutil.rmtree(dst_dir, ignore_errors=True)

        os.replace(tmp_dir, dst_dir)

        print(f"[ckpt] saved {tag} -> {dst_dir} (step={step})", flush=True)


    def load_checkpoint(self, ckpt_dir: str, strict_full: bool = True) -> int:
        """
        ckpt_dir:
        - recommended: .../checkpoints/latest  or .../checkpoints/best
        - also supports legacy: .../step_XXXXXXXX

        strict_full:
        - True: if cfg.save_full_ckpt=True, require trainer_state.pt
        - False: weights-only load allowed

        return: global_step
        """
        import os
        import json
        import re

        if not ckpt_dir or (not os.path.isdir(ckpt_dir)):
            raise FileNotFoundError(f"ckpt_dir not found: {ckpt_dir}")

        controlnet_dir = os.path.join(ckpt_dir, "controlnet")
        if not os.path.isdir(controlnet_dir):
            raise FileNotFoundError(f"controlnet dir missing: {controlnet_dir}")

        # -------------------------
        # 1) load controlnet weights (replace module)
        # -------------------------
        self.controlnet = ControlNetModel.from_pretrained(controlnet_dir).to(self.device)
        self.controlnet.train()

        # -------------------------
        # 2) load ctrl_gen EnergyHead  [Option A]
        # -------------------------
        vfm_path = os.path.join(ckpt_dir, "vfm_control.pt")
        if os.path.isfile(vfm_path):
            if hasattr(self, "ctrl_gen") and self.ctrl_gen is not None:
                missing, unexpected = self.ctrl_gen.load_ckpt(vfm_path, strict=False)
                if missing or unexpected:
                    print(f"[ckpt] vfm_control loaded strict=False | missing={len(missing)} unexpected={len(unexpected)}")
            else:
                print("[WARN] ctrl_gen is None; skip loading vfm_control.pt")
        else:
            print("[ckpt] vfm_control.pt not found; EnergyHead remains random-init (NOT recommended).")

        # -------------------------
        # 3) rebuild optimizer to bind new params
        # -------------------------
        self._build_optimizer()

        # -------------------------
        # 4) determine global_step (priority: trainer_state.pt > meta.json > folder name)
        # -------------------------
        global_step = 0

        state_path = os.path.join(ckpt_dir, "trainer_state.pt")
        if os.path.exists(state_path):
            payload = torch.load(state_path, map_location="cpu")
            if isinstance(payload, dict):
                if "global_step" in payload:
                    global_step = int(payload.get("global_step", 0))
                elif "step" in payload:
                    global_step = int(payload.get("step", 0))

                # restore best tracking
                if "best_psnr" in payload:
                    self.best_psnr = float(payload.get("best_psnr", 0.0))
                if "best_metric" in payload:
                    self.best_metric = str(payload.get("best_metric", self.best_metric))
                if "best_mode" in payload:
                    self.best_mode = str(payload.get("best_mode", self.best_mode)).lower()
                if "best_score" in payload:
                    self.best_score = float(payload.get("best_score", self.best_score))
                elif self.best_metric.upper() == "PSNR":
                    self.best_score = float(self.best_psnr)
                if "best_step" in payload:
                    self.best_step = int(payload.get("best_step", 0))

                # optimizer/scaler (safe load)
                if payload.get("optimizer", None) is not None:
                    try:
                        self.optimizer.load_state_dict(payload["optimizer"])
                    except Exception as e:
                        print(f"[WARN] optimizer state load failed (param groups changed). Reset optimizer. err={e}")

                if payload.get("scaler", None) is not None and getattr(self, "scaler", None) is not None:
                    try:
                        self.scaler.load_state_dict(payload["scaler"])
                    except Exception as e:
                        print(f"[WARN] scaler state load failed, reset scaler. err={e}")
        else:
            if getattr(self.cfg, "save_full_ckpt", False) and strict_full:
                raise FileNotFoundError(f"trainer_state.pt missing: {state_path}")
            print("[ckpt] trainer_state.pt not found, loaded weights only (optimizer/scaler reset).")

        # fallback: meta.json
        if global_step <= 0:
            meta_path = os.path.join(ckpt_dir, "meta.json")
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    if "global_step" in meta:
                        global_step = int(meta.get("global_step", 0))
                    elif "step" in meta:
                        global_step = int(meta.get("step", 0))
                except Exception:
                    pass

        # legacy: folder name step_XXXXXXXX
        if global_step <= 0:
            m = re.search(r"step_(\d+)", os.path.basename(ckpt_dir))
            global_step = int(m.group(1)) if m else 0

        print(f"[ckpt] loaded from {ckpt_dir}, resume global_step={global_step}")
        return global_step

    # ----------------------------
    # training
    # ----------------------------
    def train(self, train_loader, val_loader=None, resume_ckpt: Optional[str] = None):
        cfg = self.cfg

        # -------------------------
        # resume (user-specified > auto-latest > none)
        # -------------------------
        global_step = 0
        ckpt_used = None

        if resume_ckpt:
            ckpt_used = resume_ckpt
        else:
            ckpt_root = self._ckpt_root_dir()
            latest_dir = os.path.join(ckpt_root, "latest")
            ckpt_used = latest_dir if os.path.isdir(latest_dir) else self._find_latest_checkpoint()

        if ckpt_used:
            try:
                strict_full = bool(getattr(cfg, "save_full_ckpt", False))
                global_step = int(self.load_checkpoint(ckpt_used, strict_full=strict_full))
            except Exception as e:
                print(f"[WARN] resume failed from {ckpt_used}. Start from scratch. err={e}")
                global_step = 0
        else:
            print("[ckpt] no checkpoint found. Start from scratch.")

        if global_step >= int(cfg.train_steps):
            print(f"[WARN] global_step({global_step}) >= train_steps({cfg.train_steps}). Nothing to train.")
            return

        # -------------------------
        # validation schedule
        # -------------------------
        val_every = int(getattr(cfg, "val_every", 0) or 0)
        val_batches = int(getattr(cfg, "val_batches", 10) or 10)
        do_val = (val_loader is not None) and (val_every > 0)

        # -------------------------
        # Option B: disc_map gated diffusion loss
        # -------------------------
        # weight map: w = 1 + disc_scale * D, then clamp
        disc_scale = float(getattr(cfg, "ssa_disc_scale", 1.0))   # e.g., 0.5~2.0
        w_min = float(getattr(cfg, "ssa_w_min", 1.0))             # e.g., 1.0
        w_max = float(getattr(cfg, "ssa_w_max", 3.0))             # e.g., 2.0~4.0
        # optional: soften weights (gamma < 1 reduces aggressiveness)
        w_gamma = float(getattr(cfg, "ssa_w_gamma", 1.0))         # e.g., 0.5 or 1.0
        # optional: smooth disc_map to avoid noisy over-weighting
        disc_smooth_ks = int(getattr(cfg, "ssa_disc_smooth_ksize", 0))  # 0 disables, else 3/5/7
        
        ssa_alpha_up = float(getattr(cfg, "ssa_alpha_up", 0.5))  # optional alpha upweighting

        def _smooth_disc(d: torch.Tensor) -> torch.Tensor:
            # d: [B,1,H,W] in [0,1]
            ks = int(disc_smooth_ks)
            if ks is None or ks <= 1:
                return d
            if ks % 2 == 0:
                ks += 1
            pad = ks // 2
            # avg blur (simple + stable)
            return F.avg_pool2d(d, kernel_size=ks, stride=1, padding=pad)

        # -------------------------
        # progress bar
        # -------------------------
        pbar = tqdm(
            total=int(cfg.train_steps),
            desc="train",
            unit="step",
            initial=int(global_step),
            disable=not getattr(self, "is_main_process", True),
        )

        data_iter = iter(train_loader)

        # -------------------------
        # main loop
        # -------------------------
        while global_step < int(cfg.train_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            lr = batch["lr"].to(self.device, non_blocking=True)  # [B,3,128,128]
            hr = batch["hr"].to(self.device, non_blocking=True)  # [B,3,512,512]

            disc_map = batch.get("disc_map", None)
            if disc_map is None:
                disc_map = torch.zeros((lr.shape[0], 1, 512, 512), dtype=torch.float32)
            disc_map = disc_map.to(self.device, non_blocking=True).float().clamp(0, 1)  # [B,1,512,512]

            # optional smoothing to reduce noisy weight spikes
            disc_map = _smooth_disc(disc_map).clamp(0, 1)

            # LR_up to 512
            lr_up = F.interpolate(lr, size=(512, 512), mode="bicubic", align_corners=False)

            # build control (DINO backbone frozen, EnergyHead trainable)
            # Use your existing safe fallback in _build_control_train if you prefer.
            energy_up = None
            try:
                control_image, energy_up = self.ctrl_gen.forward_train_with_energy(lr_up)
            except Exception as e:
                if not bool(getattr(self.cfg, "allow_control_fallback", False)):
                    raise RuntimeError("DINOv3 training control generation failed") from e
                if not getattr(self, "_warned_control_fallback_optb", False):
                    print(f"[WARN] VFM control failed once, fallback to lr-edge control. err={e}")
                    self._warned_control_fallback_optb = True
                control_image = make_control_image_from_lr_fallback(lr_up)

            # target latents
            with torch.no_grad():
                latents = self._vae_encode(hr)

            bsz = latents.shape[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                self.noise_scheduler.config.num_train_timesteps,
                (bsz,),
                device=self.device,
                dtype=torch.long,
            )
            noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

            encoder_hidden_states = self.empty_prompt_embeds.repeat(bsz, 1, 1)

            # --------- forward & loss ---------
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.autocast_dtype):
                down_samples, mid_sample = self.controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=control_image,
                    return_dict=False,
                )

                noise_pred = self.unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_samples,
                    mid_block_additional_residual=mid_sample,
                    return_dict=False,
                )[0]

                # ---- Option B: weighted diffusion loss ----
                # noise_pred/noise: [B,4,h,w] where h=w=512/8=64 (SD VAE)
                # disc_map: [B,1,512,512] -> downsample to [B,1,h,w]
                h, w = noise_pred.shape[-2], noise_pred.shape[-1]
                disc_lat = F.interpolate(disc_map, size=(h, w), mode="bilinear", align_corners=False).clamp(0, 1)

                
                weight = (1.0 + disc_scale * disc_lat).clamp(w_min, w_max)
                if w_gamma != 1.0:
                    weight = torch.pow(weight, w_gamma)

                # --- warmup + ramp ---
                warm = int(getattr(cfg, "ssa_warmup_steps", 3000))
                ramp = int(getattr(cfg, "ssa_ramp_steps", 3000))

                if global_step < warm:
                    alpha = 0.0
                elif global_step < warm + ramp:
                    alpha = float(global_step - warm) / float(max(ramp, 1)) * ssa_alpha_up
                else:
                    alpha = ssa_alpha_up

                # blend with uniform weight=1 (prevents early collapse)
                weight = (1.0 - alpha) + alpha * weight

                # expand to 4 latent channels
                weight = weight.expand(-1, noise_pred.shape[1], -1, -1)

                # --- mean normalize (critical!) ---
                w_mean = weight.mean().detach()
                weight = weight / torch.clamp(w_mean, min=1e-6)

                diff2 = (noise_pred.float() - noise.float()) ** 2
                loss_diff = (weight * diff2).mean()

                image_loss_weight = float(getattr(cfg, "image_loss_weight", 0.0) or 0.0)
                semantic_energy_weight = float(getattr(cfg, "semantic_energy_weight", 0.0) or 0.0)
                loss_img = noise_pred.new_tensor(0.0)
                loss_sem = noise_pred.new_tensor(0.0)
                img_terms = None
                img_alpha = 0.0
                sem_alpha = semantic_energy_weight
                if image_loss_weight > 0.0 or sem_alpha > 0.0:
                    img_warm = int(getattr(cfg, "image_loss_warmup_steps", 0) or 0)
                    img_alpha = 0.0 if global_step < img_warm else image_loss_weight
                    if img_alpha > 0.0 or sem_alpha > 0.0:
                        pred_x0 = self._predict_x0_from_noise(
                            noisy_latents.float(),
                            noise_pred.float(),
                            timesteps,
                        )
                        sr_pred = self._vae_decode_train(pred_x0) if img_alpha > 0.0 else None
                        img_terms = self._s3_final_feedback_loss(
                            sr_pred=sr_pred,
                            hr=hr,
                            lr_up=lr_up,
                            disc_map=disc_map,
                            energy_up=energy_up,
                        )
                        loss_img = img_terms["image"]
                        loss_sem = img_terms["semantic"]

                loss_total = loss_diff + img_alpha * loss_img + sem_alpha * loss_sem
                loss = loss_total / int(cfg.grad_accum)

            
                
            
            # backward
            if cfg.mixed_precision == "fp16":
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # optimizer step (grad accum)
            if (global_step + 1) % int(cfg.grad_accum) == 0:
                if cfg.mixed_precision == "fp16":
                    self.scaler.unscale_(self.optimizer)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)

            # step update
            global_step += 1
            pbar.update(1)

            # postfix
            if global_step % 1 == 0:
                postfix = {
                    "loss": float(loss.detach().cpu()),
                    "diff_w": float(loss_diff.detach().cpu()),
                    "img": float(loss_img.detach().cpu()),
                    "sem": float(loss_sem.detach().cpu()),
                    "disc_m": float(disc_lat.mean().detach().cpu()),
                    "w_mean": float(w_mean.detach().cpu()),
                    "alpha": float(alpha),
                    "img_a": float(img_alpha),
                    "sem_a": float(sem_alpha),
                    "disc_s": float(disc_scale),
                    "w": f"[{w_min:.1f},{w_max:.1f}]",
                    "g": float(w_gamma),
                }
                if isinstance(img_terms, dict):
                    for src_key, dst_key in (
                        ("image_l1", "img_l1"),
                        ("image_grad", "img_g"),
                        ("image_color", "img_c"),
                        ("image_perceptual", "img_p"),
                    ):
                        term = img_terms.get(src_key)
                        if term is not None:
                            postfix[dst_key] = float(term.detach().cpu())
                pbar.set_postfix(postfix)

            # validation + best ckpt
            if do_val and (global_step % val_every == 0):
                if getattr(self, "is_distributed", False):
                    import torch.distributed as dist
                    dist.barrier()
                try:
                    metrics = self.validate(val_loader, step=global_step, max_batches=val_batches)
                    if isinstance(metrics, dict) and metrics:
                        show = {f"val_{k}": float(v) for k, v in metrics.items()}

                        cur = pbar.postfix if isinstance(pbar.postfix, dict) else {}
                        pbar.set_postfix({**cur, **show})

                        cur_psnr = float(metrics.get("PSNR", 0.0))
                        metric_name = str(getattr(self, "best_metric", "PSNR"))
                        cur_score = metrics.get(metric_name)
                        if cur_score is None:
                            cur_score = metrics.get(metric_name.upper(), metrics.get(metric_name.lower(), cur_psnr))
                        cur_score = float(cur_score)
                        best_score = float(getattr(self, "best_score", -float("inf")))
                        best_mode = str(getattr(self, "best_mode", "max")).lower()
                        improved = cur_score < best_score if best_mode == "min" else cur_score > best_score
                        if getattr(self, "is_main_process", True) and improved:
                            self.best_psnr = cur_psnr
                            self.best_score = cur_score
                            self.best_step = int(global_step)
                            arrow = "decreased" if best_mode == "min" else "improved"
                            print(
                                f"[best] {metric_name} {arrow} to {cur_score:.6f} "
                                f"(PSNR={cur_psnr:.6f}) @ step {self.best_step}, saving best..."
                            )
                            self.save_checkpoint(global_step, is_best=True)
                except Exception as e:
                    if getattr(self, "is_main_process", True):
                        print(f"[WARN] validate failed at step={global_step}: {e}")
                finally:
                    if getattr(self, "is_distributed", False):
                        import torch.distributed as dist
                        dist.barrier()

            
            

            # latest checkpoint
            if (global_step % int(cfg.save_every) == 0):
                self.save_checkpoint(global_step, is_best=False)

        pbar.close()
        self.save_checkpoint(global_step, is_best=False)


    # ----------------------------
    # sampling
    # ----------------------------
    @torch.no_grad()
    def sample_sr(self, lr: torch.Tensor, num_steps: Optional[int] = None) -> torch.Tensor:
        self.controlnet.eval()
        self.ctrl_gen.eval()

        num_steps = int(num_steps or getattr(self.cfg, "sample_steps", 20))
        lr_up = F.interpolate(lr, size=(512, 512), mode="bicubic", align_corners=False)

        # ✅ use eval control path
        control = self._build_control_eval(lr_up)

        B = lr.shape[0]
        latents, timesteps = self._init_sampling_latents(lr_up, num_steps)

        for t in timesteps:
            encoder_hidden_states = self.empty_prompt_embeds.repeat(B, 1, 1)
            down, mid = self.controlnet(
                latents,
                t,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=control,
                return_dict=False,
            )
            noise_pred = self.unet(
                latents,
                t,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid,
                return_dict=False,
            )[0]
            latents = self.noise_scheduler.step(noise_pred, t, latents).prev_sample

        sr = self._vae_decode(latents)
        sr = self._apply_frequency_consistency_batch(sr, lr_up)

        # back to train
        self.controlnet.train()
        self.ctrl_gen.train()
        return sr


    # ----------------------------
    # validation + save SR/GT/control
    # ----------------------------
    @torch.no_grad()
    def validate(self, val_loader, step: int = 0, max_batches: int = 10) -> Dict[str, float]:
        """
        Validation protocol:
        - Generate SR from LR
        - Apply color correction to SR using ONLY LR_up as reference (no HR used in correction)
        - Compute metrics against HR GT (evaluation only)
        - Save a small set of visuals (raw SR, corrected SR, GT, LR_up, CONTROL)
        """
        self.controlnet.eval()
        self.ctrl_gen.eval()
        self.unet.eval()

        # raw metrics (before color correction)
        psnr_raw_list, ssim_raw_list = [], []
        lpips_raw_list, stlpips_raw_list = [], []
        # corrected metrics (after color correction)
        psnr_list, ssim_list = [], []
        lpips_list, stlpips_list = [], []

        num_steps = int(getattr(self.cfg, "sample_steps", 20))

        # save one random example per validate() call
        save_vis = bool(getattr(self, "is_main_process", True))
        vis_saved = False
        vis_batch_idx = int(np.random.randint(0, max(1, int(max_batches))))

        vis_root = os.path.join(self.cfg.output_dir, "val_vis", f"step_{step:07d}")
        os.makedirs(vis_root, exist_ok=True)

        def to_u8(img_3chw: torch.Tensor) -> np.ndarray:
            x = img_3chw.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            return (x * 255.0 + 0.5).astype(np.uint8)

        for i, batch in enumerate(val_loader):
            if i >= int(max_batches):
                break

            lr = batch["lr"].to(self.device, non_blocking=True)  # [B,3,128,128]
            hr = batch["hr"].to(self.device, non_blocking=True)  # [B,3,512,512]

            # build control from LR_up
            lr_up = F.interpolate(lr, size=(512, 512), mode="bicubic", align_corners=False)  # [B,3,512,512]
            control = self._build_control_eval(lr_up)  # [B,3,512,512] (or your control channels)

            # diffusion sampling
            B = lr.shape[0]
            latents, timesteps = self._init_sampling_latents(lr_up, num_steps)

            encoder_hidden_states = self.empty_prompt_embeds.repeat(B, 1, 1)

            for t in timesteps:
                down, mid = self.controlnet(
                    latents,
                    t,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=control,
                    return_dict=False,
                )
                noise_pred = self.unet(
                    latents,
                    t,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down,
                    mid_block_additional_residual=mid,
                    return_dict=False,
                )[0]
                latents = self.noise_scheduler.step(noise_pred, t, latents).prev_sample

            sr = self._vae_decode(latents)  # [B,3,512,512] in [0,1]
            sr = self._apply_frequency_consistency_batch(sr, lr_up)

            # ✅ color correction using ONLY LR (LR_up as reference), no HR involved in correction
            sr_cc = self._apply_color_correction_batch(sr, lr_up)

            # ---- metrics: raw & corrected (computed against HR GT for evaluation) ----
            psnr_raw_list.append(float(self.metrics.psnr(sr, hr)))
            ssim_raw_list.append(float(self.metrics.ssim(sr, hr)))
            lpips_raw_list.append(float(self.metrics.lpips(sr, hr)))
            stlpips_raw_list.append(float(self.metrics.shift_tolerant_lpips(sr, hr)))

            psnr_list.append(float(self.metrics.psnr(sr_cc, hr)))
            ssim_list.append(float(self.metrics.ssim(sr_cc, hr)))
            lpips_list.append(float(self.metrics.lpips(sr_cc, hr)))
            stlpips_list.append(float(self.metrics.shift_tolerant_lpips(sr_cc, hr)))

            # ---- save one example ----
            if save_vis and (not vis_saved) and (i == vis_batch_idx):
                j = int(np.random.randint(0, B))

                Image.fromarray(to_u8(sr[j])).save(os.path.join(vis_root, "SR_raw.png"))
                Image.fromarray(to_u8(sr_cc[j])).save(os.path.join(vis_root, "SR_cc.png"))
                Image.fromarray(to_u8(hr[j])).save(os.path.join(vis_root, "GT.png"))
                Image.fromarray(to_u8(lr_up[j])).save(os.path.join(vis_root, "LR_up.png"))

                # CONTROL might not be RGB; try best-effort save if it is 3ch
                try:
                    c = control[j]
                    if c.ndim == 3 and c.shape[0] == 3:
                        Image.fromarray(to_u8(c)).save(os.path.join(vis_root, "CONTROL.png"))
                except Exception:
                    pass

                with open(os.path.join(vis_root, "metrics.txt"), "w") as f:
                    f.write(f"step: {step}\n")
                    f.write(f"batch_idx: {i}\n")
                    f.write(f"sample_idx: {j}\n")
                    f.write(f"sample_steps: {num_steps}\n")
                    f.write("\n# Color correction\n")
                    f.write(f"enable_color_correction: {bool(getattr(self.cfg, 'enable_color_correction', True))}\n")
                    f.write(f"color_correction_method: {getattr(self.cfg, 'color_correction_method', 'reinhard')}\n")
                    f.write(f"color_correction_ref: {getattr(self.cfg, 'color_correction_ref', 'lr')} (LR_up)\n")
                    f.write(f"color_lowpass_ksize: {getattr(self.cfg, 'color_lowpass_ksize', 0)}\n")

                    f.write("\n# RAW (before color correction)\n")
                    f.write(f"PSNR_raw: {psnr_raw_list[-1]:.6f}\n")
                    f.write(f"SSIM_raw: {ssim_raw_list[-1]:.6f}\n")
                    f.write(f"LPIPS_raw: {lpips_raw_list[-1]:.6f}\n")
                    f.write(f"ST-LPIPS_raw: {stlpips_raw_list[-1]:.6f}\n")

                    f.write("\n# CC (after color correction; ref=LR_up)\n")
                    f.write(f"PSNR: {psnr_list[-1]:.6f}\n")
                    f.write(f"SSIM: {ssim_list[-1]:.6f}\n")
                    f.write(f"LPIPS: {lpips_list[-1]:.6f}\n")
                    f.write(f"ST-LPIPS: {stlpips_list[-1]:.6f}\n")

                vis_saved = True
                if getattr(self, "is_main_process", True):
                    print(f"[val] saved SR_raw/SR_cc/GT/LR_up to: {vis_root}")
                self._prune_val_vis()

        # restore training modes (keep unet state consistent with training loop)
        self.controlnet.train()
        self.ctrl_gen.train()
        self.unet.train()

        results = {
            # ✅ main metrics use corrected SR (after color correction w/ LR reference)
            "PSNR": float(np.mean(psnr_list)) if psnr_list else 0.0,
            "SSIM": float(np.mean(ssim_list)) if ssim_list else 0.0,
            "LPIPS": float(np.mean(lpips_list)) if lpips_list else 0.0,
            "ST-LPIPS": float(np.mean(stlpips_list)) if stlpips_list else 0.0,

            # extra: raw metrics
            "PSNR_raw": float(np.mean(psnr_raw_list)) if psnr_raw_list else 0.0,
            "SSIM_raw": float(np.mean(ssim_raw_list)) if ssim_raw_list else 0.0,
            "LPIPS_raw": float(np.mean(lpips_raw_list)) if lpips_raw_list else 0.0,
            "ST-LPIPS_raw": float(np.mean(stlpips_raw_list)) if stlpips_raw_list else 0.0,
        }

        if getattr(self, "is_main_process", True):
            print(
                f"[val @ step {step}] "
                f"PSNR(raw)={results['PSNR_raw']:.3f} -> PSNR(cc|ref=LR)={results['PSNR']:.3f} | "
                f"SSIM(raw)={results['SSIM_raw']:.4f} -> SSIM(cc|ref=LR)={results['SSIM']:.4f}"
            )
        return results
