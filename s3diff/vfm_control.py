import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

try:
    from transformers import AutoModel
except Exception:
    AutoModel = None

try:
    import timm
except Exception:
    timm = None


@dataclass
class VFMConfig:
    name: str = "dinov3"
    variant: str = "dinov3_vitb16_lvd1689m"
    local_dir: str = "./weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    repo_dir: Optional[str] = "./third_party/dinov3"
    image_size: int = 256
    patch_size: int = 16
    control_mode: str = "energy_edge_gray"
    normalize: bool = True
    backend: str = "dinov3_hub"
    timm_model_name: str = "vit_base_patch16_dinov3"
    pretrained: bool = True
    num_prefix_tokens: Optional[int] = 5


def _make_edge_from_gray(gray_1ch: torch.Tensor) -> torch.Tensor:
    # gray_1ch: [B,1,H,W] in [0,1]
    dx = torch.abs(gray_1ch[:, :, :, 1:] - gray_1ch[:, :, :, :-1])
    dy = torch.abs(gray_1ch[:, :, 1:, :] - gray_1ch[:, :, :-1, :])
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    edge = torch.clamp(dx + dy, 0.0, 1.0)
    return edge


class EnergyHead(torch.nn.Module):
    """
    Maps DINOv3 patch features [B,C,h,w] to one normalized energy channel.
    """
    def __init__(self, in_ch: int, mid_ch: int = 64):
        super().__init__()
        self.proj1 = torch.nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=True)
        self.proj2 = torch.nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=True)
        self.proj3 = torch.nn.Conv2d(mid_ch, 1, kernel_size=1, bias=True)
        self.act = torch.nn.GELU()

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.act(self.proj1(feat))
        x = self.act(self.proj2(x))
        x = self.proj3(x)
        x = torch.sigmoid(x)
        return x



class VFMControlGenerator(torch.nn.Module):
    """
    Builds the three-channel semantic, edge, and grayscale control image.
    """
    def __init__(self, cfg: VFMConfig, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.device = device

        self.backend = self._resolve_backend()
        self.vfm = self._load_backbone().to(device)
        self.patch_size = self._infer_patch_size()
        self.num_prefix_tokens = self._infer_num_prefix_tokens()

        hidden = getattr(getattr(self.vfm, "config", None), "hidden_size", None)
        if hidden is None:
            hidden = getattr(self.vfm, "embed_dim", None)
        if hidden is None:
            hidden = 768
        self.energy_head = EnergyHead(in_ch=int(hidden), mid_ch=64).to(device)

        self.freeze_all()

    def _resolve_backend(self) -> str:
        backend = str(getattr(self.cfg, "backend", "auto") or "auto").lower()
        name = str(getattr(self.cfg, "name", "") or "").lower()
        variant = str(getattr(self.cfg, "variant", "") or "").lower()
        if backend != "auto":
            return backend
        if name == "dinov3" or "dinov3" in variant:
            repo_dir = str(getattr(self.cfg, "repo_dir", "") or "")
            local_dir = str(getattr(self.cfg, "local_dir", "") or "")
            if repo_dir or (local_dir and (
                os.path.isfile(local_dir) or local_dir.lower().endswith((".pth", ".pt", ".bin", ".safetensors"))
            )):
                return "dinov3_hub"
            return "timm"
        return "transformers"

    def _resolve_dinov3_repo_dir(self) -> str:
        repo_dir = str(getattr(self.cfg, "repo_dir", "") or "").strip()
        env_repo = str(os.environ.get("DINOV3_REPO", "") or "").strip()
        candidates = [repo_dir, env_repo]
        candidates.extend(
            [
                str(Path(__file__).resolve().parents[1] / "third_party" / "dinov3"),
            ]
        )
        for candidate in candidates:
            if candidate and os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "hubconf.py")):
                return candidate
        raise FileNotFoundError(
            "DINOv3 repo_dir not found. Set cfg.repo_dir to the official dinov3 repo "
            "(the directory containing hubconf.py)."
        )

    def _resolve_dinov3_weights_path(self) -> str:
        raw = str(getattr(self.cfg, "local_dir", "") or "").strip()
        if not raw:
            raise FileNotFoundError(
                "DINOv3 weights path not set. Point cfg.local_dir to the local .pth checkpoint "
                "or to a directory containing it."
            )
        if os.path.isfile(raw):
            return raw
        if not os.path.isdir(raw):
            raise FileNotFoundError(f"DINOv3 weights path not found: {raw}")

        variant = str(getattr(self.cfg, "variant", "") or "").lower()
        patterns = [
            ("vits16plus", "dinov3_vits16plus_pretrain_lvd1689m"),
            ("vitl16plus", "dinov3_vitl16plus_pretrain_lvd1689m"),
            ("vith16plus", "dinov3_vith16plus_pretrain_lvd1689m"),
            ("vit7b16", "dinov3_vit7b16_pretrain_lvd1689m"),
            ("vits16", "dinov3_vits16_pretrain_lvd1689m"),
            ("vitl16", "dinov3_vitl16_pretrain_lvd1689m"),
            ("vitb16", "dinov3_vitb16_pretrain_lvd1689m"),
        ]
        for key, prefix in patterns:
            if key in variant:
                candidates = sorted(Path(raw).glob(f"{prefix}*.pth"))
                if candidates:
                    return str(candidates[0])

        candidates = sorted(Path(raw).glob("dinov3_*_pretrain_*.pth"))
        if len(candidates) == 1:
            return str(candidates[0])
        if len(candidates) > 1:
            return str(candidates[0])
        raise FileNotFoundError(
            f"No DINOv3 .pth checkpoint found under {raw}. "
            "Expected a file like dinov3_vitb16_pretrain_lvd1689m-*.pth"
        )

    def _resolve_dinov3_hub_model_name(self) -> str:
        variant = str(getattr(self.cfg, "variant", "") or "").lower()
        mapping = [
            ("vits16plus", "dinov3_vits16plus"),
            ("vitl16plus", "dinov3_vitl16plus"),
            ("vith16plus", "dinov3_vith16plus"),
            ("vit7b16", "dinov3_vit7b16"),
            ("vits16", "dinov3_vits16"),
            ("vitl16", "dinov3_vitl16"),
            ("vitb16", "dinov3_vitb16"),
        ]
        for key, name in mapping:
            if key in variant:
                return name
        raise ValueError(
            f"Cannot infer official DINOv3 hub model name from variant={self.cfg.variant!r}. "
            "Set cfg.variant to one of the official DINOv3 names or extend the mapping."
        )

    def _load_backbone(self) -> torch.nn.Module:
        if self.backend == "dinov3_hub":
            repo_dir = self._resolve_dinov3_repo_dir()
            model_name = self._resolve_dinov3_hub_model_name()
            weights_path = self._resolve_dinov3_weights_path()
            pretrained = True
            return torch.hub.load(
                repo_dir,
                model_name,
                source="local",
                weights=weights_path,
                pretrained=pretrained,
            )

        if self.backend == "timm":
            if timm is None:
                raise RuntimeError("timm is required for DINOv3 backend. Install timm>=1.0.27.")
            model_name = str(getattr(self.cfg, "timm_model_name", "") or getattr(self.cfg, "variant", ""))
            if not model_name:
                model_name = "vit_base_patch16_dinov3"
            checkpoint_path = str(getattr(self.cfg, "local_dir", "") or "")
            pretrained = bool(getattr(self.cfg, "pretrained", True))
            if checkpoint_path and os.path.isfile(checkpoint_path):
                return timm.create_model(model_name, pretrained=False, checkpoint_path=checkpoint_path)
            return timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        if self.backend == "transformers":
            if AutoModel is None:
                raise RuntimeError("transformers.AutoModel is not available.")
            if not self.cfg.local_dir or (not os.path.isdir(self.cfg.local_dir)):
                raise FileNotFoundError(f"VFM local_dir not found: {self.cfg.local_dir}")
            return AutoModel.from_pretrained(self.cfg.local_dir, local_files_only=True)

        raise ValueError(f"Unsupported VFM backend: {self.backend}")

    def _infer_patch_size(self) -> int:
        patch_embed = getattr(self.vfm, "patch_embed", None)
        patch_size = getattr(patch_embed, "patch_size", None)
        if isinstance(patch_size, tuple):
            return int(patch_size[0])
        if patch_size is not None:
            return int(patch_size)
        cfg_patch = getattr(getattr(self.vfm, "config", None), "patch_size", None)
        return int(cfg_patch or getattr(self.cfg, "patch_size", 16))

    def _infer_num_prefix_tokens(self) -> int:
        manual = getattr(self.cfg, "num_prefix_tokens", None)
        if manual is not None:
            return int(manual)
        n_storage = int(getattr(self.vfm, "n_storage_tokens", 0) or 0)
        if n_storage > 0:
            return 1 + n_storage
        n = getattr(self.vfm, "num_prefix_tokens", None)
        if n is not None:
            return int(n)
        cfg = getattr(self.vfm, "config", None)
        num_register = int(getattr(cfg, "num_register_tokens", 0) or 0)
        return 1 + num_register

    def freeze_all(self):
        """
        Freeze the VFM backbone; keep EnergyHead trainable.
        """
        self.vfm.eval()
        for p in self.vfm.parameters():
            p.requires_grad_(False)

        self.energy_head.train()
        for p in self.energy_head.parameters():
            p.requires_grad_(True)

    def _last_blocks(self, n: int):
        blocks = getattr(self.vfm, "blocks", None)
        if blocks is None:
            encoder = getattr(self.vfm, "encoder", None)
            blocks = getattr(encoder, "layer", None) or getattr(encoder, "layers", None)
        if blocks is None:
            blocks = getattr(self.vfm, "layers", None)
        if blocks is None or not hasattr(blocks, "__len__"):
            return []
        n = max(0, min(int(n), len(blocks)))
        if n <= 0:
            return []
        return list(blocks)[-n:]

    def _set_layernorm_trainable(self):
        for module in self.vfm.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.train()
                for p in module.parameters(recurse=False):
                    p.requires_grad_(True)

    def trainable_vfm_named_parameters(self):
        for name, param in self.vfm.named_parameters():
            if param.requires_grad:
                yield name, param

    def trainable_parameters(self):
        for p in self.energy_head.parameters():
            if p.requires_grad:
                yield p
        for _name, p in self.trainable_vfm_named_parameters():
            yield p

    def save_ckpt(self, path: str):
        """
        Save ONLY trainable parts (EnergyHead) + minimal meta.
        The base DINOv3 checkpoint is external, so only adapted parameters are saved.
        """
        import os
        import torch

        os.makedirs(os.path.dirname(path), exist_ok=True)
        energy_head = self.energy_head.module if hasattr(self.energy_head, "module") else self.energy_head

        vfm_trainable = {
            name: param.detach().cpu()
            for name, param in self.trainable_vfm_named_parameters()
        }

        payload = {
            "type": "VFMControlGenerator",
            "version": 1,
            "cfg": {
                # keep minimal fields for sanity/debug; not strictly required for loading
                "name": getattr(self.cfg, "name", None),
                "variant": getattr(self.cfg, "variant", None),
                "local_dir": getattr(self.cfg, "local_dir", None),
                "image_size": int(getattr(self.cfg, "image_size", 0) or 0),
                "patch_size": int(getattr(self, "patch_size", 0) or 0),
                "control_mode": getattr(self.cfg, "control_mode", None),
                "normalize": bool(getattr(self.cfg, "normalize", False)),
                "backend": getattr(self, "backend", None),
            },
            "energy_head": energy_head.state_dict(),
            "vfm_trainable": vfm_trainable,
        }
        torch.save(payload, path)


    def load_ckpt(self, path: str, strict: bool = True):
        """
        Load ONLY EnergyHead weights.
        Returns (missing_keys, unexpected_keys) like load_state_dict.
        """
        import torch

        obj = torch.load(path, map_location="cpu")

        # Accept both:
        # 1) payload dict with key "energy_head"
        # 2) raw state_dict (backward compatible)
        if isinstance(obj, dict) and "energy_head" in obj and isinstance(obj["energy_head"], dict):
            sd = obj["energy_head"]
        else:
            sd = obj

        energy_head = self.energy_head.module if hasattr(self.energy_head, "module") else self.energy_head
        missing, unexpected = energy_head.load_state_dict(sd, strict=strict)
        if isinstance(obj, dict) and isinstance(obj.get("vfm_trainable"), dict) and obj["vfm_trainable"]:
            vfm_missing, vfm_unexpected = self.vfm.load_state_dict(obj["vfm_trainable"], strict=False)
            if vfm_unexpected:
                unexpected = list(unexpected) + [f"vfm.{k}" for k in vfm_unexpected]
        return missing, unexpected


    def forward_train_with_energy(self, lr_up: torch.Tensor):
        """
        训练用：返回 (control, energy_up)
        - lr_up: [B,3,512,512] in [0,1]
        - control: [B,3,512,512]
        - energy_up: [B,1,512,512]
        """
        feat = self._extract_feature_map_impl(lr_up)          # backbone frozen
        energy = self._feat_to_energy_impl(feat)              # head trainable
        ctrl = self._compose_control_impl(lr_up, energy)

        energy_up = F.interpolate(
            energy, size=(lr_up.shape[2], lr_up.shape[3]),
            mode="bilinear", align_corners=False
        ).clamp(0, 1)
        return ctrl, energy_up

    
    
    def set_trainable(self, unfreeze_last_n_blocks: int = 0, train_ln: bool = True):
        """
        Keep EnergyHead trainable and optionally unfreeze the final VFM blocks.
        """
        self.freeze_all()
        blocks = self._last_blocks(int(unfreeze_last_n_blocks))
        if blocks:
            self.vfm.train()
            for block in blocks:
                block.train()
                for p in block.parameters():
                    p.requires_grad_(True)
        if train_ln and int(unfreeze_last_n_blocks) > 0:
            self._set_layernorm_trainable()


    def _extract_feature_map_impl(self, lr_up: torch.Tensor) -> torch.Tensor:
        """
        lr_up: [B,3,512,512] in [0,1]
        return feat_map: [B,C,h,w]
        """
        B, C, H, W = lr_up.shape

        x = lr_up
        x = F.interpolate(x, size=(self.cfg.image_size, self.cfg.image_size), mode="bicubic", align_corners=False)

        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std

        if self.backend == "dinov3_hub":
            features = self.vfm.forward_features(x)
            if not isinstance(features, dict):
                raise RuntimeError("DINOv3 hub backbone should return a feature dict.")
            tokens = features.get("x_norm_patchtokens")
            if tokens is None:
                tokens = features.get("last_hidden_state", features.get("x"))
        elif self.backend == "timm":
            tokens = self.vfm.forward_features(x)
            if isinstance(tokens, dict):
                tokens = tokens.get("x_norm_patchtokens", tokens.get("x", tokens.get("last_hidden_state")))
        else:
            out = self.vfm(pixel_values=x, output_hidden_states=False, return_dict=True)
            tokens = out.last_hidden_state
        if tokens is None or not torch.is_tensor(tokens):
            raise RuntimeError("VFM backbone did not return token features.")

        prefix = 0 if self.backend == "dinov3_hub" else int(getattr(self, "num_prefix_tokens", 1))
        if prefix > 0 and tokens.shape[1] > prefix:
            tokens = tokens[:, prefix:, :]

        gh = self.cfg.image_size // self.patch_size
        gw = self.cfg.image_size // self.patch_size
        N = tokens.shape[1]
        if gh * gw != N:
            g = int((N) ** 0.5)
            gh, gw = g, g
            tokens = tokens[:, : gh * gw, :]

        feat = tokens.transpose(1, 2).contiguous().view(B, -1, gh, gw)  # [B,C,gh,gw]
        return feat

    def _feat_to_energy_impl(self, feat_map: torch.Tensor) -> torch.Tensor:
        """
        feat_map: [B,C,h,w]
        return energy: [B,1,h,w] in [0,1]
        """
        energy = self.energy_head(feat_map)

        if self.cfg.normalize:
            # per-image min-max 归一化（可选；更利于可视化/数值稳定）
            B = energy.shape[0]
            e = energy.view(B, -1)
            e_min = e.min(dim=1, keepdim=True).values.view(B, 1, 1, 1)
            e_max = e.max(dim=1, keepdim=True).values.view(B, 1, 1, 1)
            energy = (energy - e_min) / torch.clamp(e_max - e_min, min=1e-6)
            energy = energy.clamp(0, 1)

        return energy


    def _compose_control_impl(self, lr_up: torch.Tensor, energy_1ch: torch.Tensor) -> torch.Tensor:
        """
        lr_up: [B,3,512,512] in [0,1]
        energy_1ch: [B,1,h,w] in [0,1]
        return: control [B,3,512,512] in [0,1]
        """
        gray = lr_up.mean(dim=1, keepdim=True)
        edge = _make_edge_from_gray(gray)

        energy = F.interpolate(energy_1ch, size=(lr_up.shape[2], lr_up.shape[3]), mode="bilinear", align_corners=False)
        energy = energy.clamp(0, 1)

        mode = self.cfg.control_mode.lower()
        if mode == "energy_edge_gray":
            ctrl = torch.cat([energy, edge, gray], dim=1)
        elif mode == "energy_only":
            ctrl = energy.repeat(1, 3, 1, 1)
        else:
            ctrl = torch.cat([gray, edge, gray], dim=1)

        return ctrl.clamp(0, 1)

    def forward_train(self, lr_up: torch.Tensor) -> torch.Tensor:
        """
        Training path with gradients through the selected DINOv3 adapters.
        """
        feat = self._extract_feature_map_impl(lr_up)
        energy = self._feat_to_energy_impl(feat)
        ctrl = self._compose_control_impl(lr_up, energy)
        return ctrl

    @torch.no_grad()
    def forward(self, lr_up: torch.Tensor) -> torch.Tensor:
        """
        推理/验证用：强制 no_grad
        """
        feat = self._extract_feature_map_impl(lr_up)
        energy = self._feat_to_energy_impl(feat)
        ctrl = self._compose_control_impl(lr_up, energy)
        return ctrl
