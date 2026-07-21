import os
import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, PngImagePlugin
import cv2

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024




def slide_to_case_id(slide_id: str) -> str:
    slide_id = Path(slide_id).stem
    parts = slide_id.split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else slide_id


def infer_case_id(
    slide_id: str,
    case_id_mode: str = "auto",
    parent_case_id: Optional[str] = None,
) -> str:
    slide_id = Path(slide_id).stem
    mode = str(case_id_mode).lower()

    if mode == "parent_dir":
        if parent_case_id is None:
            raise ValueError("case_id_mode='parent_dir' requires a parent case directory")
        return str(parent_case_id)
    if mode == "slide_id":
        return slide_id
    if mode == "tcga":
        return slide_to_case_id(slide_id)
    if mode != "auto":
        raise ValueError(f"Unsupported case_id_mode: {case_id_mode}")

    if parent_case_id is not None:
        return str(parent_case_id)
    if slide_id.startswith("TCGA-"):
        return slide_to_case_id(slide_id)
    return slide_id


def _safe_float(x) -> Optional[float]:
    try:
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    except Exception:
        return None


@dataclass
class SurvivalInfo:
    time: float
    event: int  # 1 if days_to_death used, else 0


class ClinicalSurvivalIndex:
    def __init__(
        self,
        clin_path: str,
        id_col: str = "case_submitter_id",
        death_col: str = "days_to_death",
        follow_col: str = "days_to_last_follow_up",
    ):
        if not os.path.exists(clin_path):
            raise FileNotFoundError(f"clinical.tsv not found: {clin_path}")

        self.id_col = id_col
        self.death_col = death_col
        self.follow_col = follow_col

        df = pd.read_csv(clin_path, sep="\t")
        if id_col not in df.columns:
            raise ValueError(f"clinical.tsv missing column: {id_col}")
        if death_col not in df.columns and follow_col not in df.columns:
            raise ValueError(f"clinical.tsv missing both: {death_col}, {follow_col}")

        df[id_col] = df[id_col].astype(str)
        self.df = df.set_index(id_col, drop=False)

    def get(self, case_id: str) -> Optional[SurvivalInfo]:
        if case_id not in self.df.index:
            return None

        row = self.df.loc[case_id]

        # Prefer vital_status when available
        vital = None
        if "vital_status" in self.df.columns:
            vital = str(row.get("vital_status", "")).strip().lower()

        if vital in ("dead", "deceased"):
            t = _safe_float(row.get(self.death_col, None))
            if t is not None:
                return SurvivalInfo(time=t, event=1)
            return None

        if vital in ("alive", "living"):
            t = _safe_float(row.get(self.follow_col, None))
            if t is not None:
                return SurvivalInfo(time=t, event=0)
            return None

        # Fallback: old behavior
        t = _safe_float(row.get(self.death_col, None)) if self.death_col in self.df.columns else None
        if t is not None:
            return SurvivalInfo(time=t, event=1)

        t = _safe_float(row.get(self.follow_col, None)) if self.follow_col in self.df.columns else None
        if t is not None:
            return SurvivalInfo(time=t, event=0)

        return None



def build_survival_map(
    df: pd.DataFrame,
    id_col: str = "case_submitter_id",
    death_col: str = "days_to_death",
    follow_col: str = "days_to_last_follow_up",
) -> Dict[str, SurvivalInfo]:
    """
    Build {case_id -> SurvivalInfo(time, event)} from clinical.tsv DataFrame.

    - If vital_status exists:
        dead/deceased -> use days_to_death, event=1
        alive/living  -> use days_to_last_follow_up, event=0
    - Else fallback:
        if days_to_death valid -> event=1
        elif days_to_last_follow_up valid -> event=0
    """
    if id_col not in df.columns:
        raise ValueError(f"clinical.tsv missing column: {id_col}")
    if (death_col not in df.columns) and (follow_col not in df.columns):
        raise ValueError(f"clinical.tsv missing both: {death_col}, {follow_col}")

    out: Dict[str, SurvivalInfo] = {}

    has_vital = "vital_status" in df.columns
    for _, row in df.iterrows():
        case_id = str(row[id_col])

        vital = None
        if has_vital:
            vital = str(row.get("vital_status", "")).strip().lower()

        # preferred branch if vital_status available
        if vital in ("dead", "deceased"):
            t = _safe_float(row.get(death_col, None))
            if t is not None:
                out[case_id] = SurvivalInfo(time=t, event=1)
            continue

        if vital in ("alive", "living"):
            t = _safe_float(row.get(follow_col, None))
            if t is not None:
                out[case_id] = SurvivalInfo(time=t, event=0)
            continue

        # fallback
        t = _safe_float(row.get(death_col, None)) if death_col in df.columns else None
        if t is not None:
            out[case_id] = SurvivalInfo(time=t, event=1)
            continue

        t = _safe_float(row.get(follow_col, None)) if follow_col in df.columns else None
        if t is not None:
            out[case_id] = SurvivalInfo(time=t, event=0)
            continue

    return out



def _list_pngs(folder: str) -> List[str]:
    return sorted(glob.glob(os.path.join(folder, "*.png")))


def _has_done_flag(hr_slide_dir: str) -> bool:
    return os.path.exists(os.path.join(hr_slide_dir, ".DONE"))


class PathologySRSurvivalDataset(Dataset):
    """
    Patch-level dataset for SR + survival:
      - Reads paired (lr, hr) PNG patches + cached tissue mask PNG
      - Filters cases without valid survival time
      - Filters slides without .DONE if require_done=True
      - Ensures lr/hr/mask are aligned by patch filename
      - patch_num: per-slide cap (take first N patches sorted by name)

    Return dict:
      {
        "lr": Tensor[3,128,128],
        "hr": Tensor[3,512,512],
        "time": Tensor[],
        "event": Tensor[],
        "meta": {...}
      }
    """

    def __init__(
        self,
        out_img_dir: str,
        id_col: str = "case_submitter_id",
        death_col: str = "days_to_death",
        follow_col: str = "days_to_last_follow_up",
        require_done: bool = True,
        patch_num: int = 200,
        transform_lr=None,
        transform_hr=None,
        disc_root: Optional[str] = None,  # discrepancy map root
        allow_missing_clinical: bool = False,
        default_time: float = 1.0,
        default_event: int = 0,
        dataset_name: str = "",
        case_id_mode: str = "auto",
        use_sr_png: bool = False,
        sr_root_name: str = "sr_png",
        require_disc_maps: bool = False,
    ):
        self.out_img_dir = out_img_dir
        self.hr_root = os.path.join(out_img_dir, "hr_png")
        self.lr_root = os.path.join(out_img_dir, "lr_png")
        self.sr_root = os.path.join(out_img_dir, sr_root_name)
        self.clin_path = os.path.join(out_img_dir, "clinical.tsv")

        self.disc_root = disc_root or os.path.join(out_img_dir, "disc_maps")
        self.allow_missing_clinical = bool(allow_missing_clinical)
        self.default_time = float(default_time)
        self.default_event = int(default_event)
        self.dataset_name = str(dataset_name or Path(os.path.abspath(out_img_dir)).name)
        self.case_id_mode = str(case_id_mode).lower()
        self.use_sr_png = bool(use_sr_png)
        self.sr_root_name = str(sr_root_name)
        self.require_disc_maps = bool(require_disc_maps)

        if not os.path.isdir(self.hr_root):
            raise FileNotFoundError(f"hr_png not found: {self.hr_root}")
        if not os.path.isdir(self.lr_root):
            raise FileNotFoundError(f"lr_png not found: {self.lr_root}")
        if self.use_sr_png and not os.path.isdir(self.sr_root):
            raise FileNotFoundError(f"{self.sr_root_name} not found: {self.sr_root}")

        self.require_done = bool(require_done)
        self.patch_num = int(patch_num)

        if transform_lr is None:
            self.transform_lr = transforms.Compose([transforms.ToTensor()])
        else:
            self.transform_lr = transform_lr

        if transform_hr is None:
            self.transform_hr = transforms.Compose([transforms.ToTensor()])
        else:
            self.transform_hr = transform_hr

        self.project_map: Dict[str, str] = {}
        surv_map: Dict[str, SurvivalInfo] = {}
        self.has_clinical = os.path.exists(self.clin_path)
        if self.has_clinical:
            df = pd.read_csv(self.clin_path, sep="\t")
            if id_col not in df.columns:
                raise ValueError(f"clinical.tsv missing column: {id_col}")
            df[id_col] = df[id_col].astype(str)

            try:
                surv_map = build_survival_map(df, id_col=id_col, death_col=death_col, follow_col=follow_col)
            except ValueError:
                if not self.allow_missing_clinical:
                    raise

            if "project_id" in df.columns:
                self.project_map = dict(zip(df[id_col].tolist(), df["project_id"].astype(str).tolist()))
            elif "dataset_name" in df.columns:
                self.project_map = dict(zip(df[id_col].tolist(), df["dataset_name"].astype(str).tolist()))
        elif not self.allow_missing_clinical:
            raise FileNotFoundError(
                f"clinical.tsv not found: {self.clin_path}. "
                "Set allow_missing_clinical=True for paired-png datasets without survival labels."
            )

        # placeholders; will be filled after self.items is built
        self._time_min: float = 0.0
        self._time_max: float = 0.0
        self._time_edges: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        
        
        
        
        # --- detect folder layout ---
        # Layout A: hr_png/<case>/<slide>/*.png
        # Layout B: hr_png/<slide>/*.png
        first_level = sorted([d for d in os.listdir(self.hr_root) if os.path.isdir(os.path.join(self.hr_root, d))])
        if not first_level:
            raise RuntimeError(f"No slide folders found under {self.hr_root}")

        def _dir_has_pngs(d: str) -> bool:
            try:
                for f in os.listdir(d):
                    if f.lower().endswith(".png"):
                        return True
            except Exception:
                return False
            return False

        layout_is_slide_level = False
        # heuristic: if any first-level dir directly contains png => slide-level
        for name in first_level[: min(20, len(first_level))]:
            if _dir_has_pngs(os.path.join(self.hr_root, name)):
                layout_is_slide_level = True
                break

        self.items = []
        skipped_no_surv = 0
        skipped_no_hr_slide = 0
        skipped_no_lr_slide = 0
        skipped_missing_lr = 0
        skipped_missing_sr = 0
        skipped_no_done = 0

        if layout_is_slide_level:
            # ---------- Layout B: hr_png/<slide_id>/*.png ----------
            hr_slides = first_level
            if len(hr_slides) == 0:
                skipped_no_hr_slide = 1  # just a marker
            for slide_id in hr_slides:
                hr_slide_dir = os.path.join(self.hr_root, slide_id)
                lr_slide_dir = os.path.join(self.lr_root, slide_id)

                if not os.path.isdir(lr_slide_dir):
                    skipped_no_lr_slide += 1
                    continue

                if self.require_done and (not _has_done_flag(hr_slide_dir)):
                    skipped_no_done += 1
                    continue

                case_id = infer_case_id(slide_id, case_id_mode=self.case_id_mode)
                surv = surv_map.get(case_id, None)
                if surv is None and self.allow_missing_clinical:
                    surv = SurvivalInfo(time=self.default_time, event=self.default_event)
                if surv is None or surv.time is None:
                    skipped_no_surv += 1
                    continue

                hr_pngs = sorted([p for p in os.listdir(hr_slide_dir) if p.lower().endswith(".png")])
                if not hr_pngs:
                    skipped_no_hr_slide += 1
                    continue
                if self.patch_num > 0:
                    hr_pngs = hr_pngs[: self.patch_num]

                for patch_name in hr_pngs:
                    hr_path = os.path.join(hr_slide_dir, patch_name)
                    lr_path = os.path.join(lr_slide_dir, patch_name)
                    sr_path = os.path.join(self.sr_root, slide_id, patch_name)
                    if not os.path.exists(lr_path):
                        skipped_missing_lr += 1
                        continue
                    if self.use_sr_png and not os.path.exists(sr_path):
                        skipped_missing_sr += 1
                        continue

                    disc_path = os.path.join(self.disc_root, slide_id, Path(patch_name).stem + ".pt")

                    self.items.append(
                        {
                            "case_id": case_id,
                            "slide_id": slide_id,
                            "hr_path": hr_path,
                            "lr_path": lr_path,
                            "sr_path": sr_path if os.path.exists(sr_path) else None,
                            "disc_path": disc_path,
                            "time": float(surv.time),
                            "event": int(surv.event),
                            "project": self.project_map.get(case_id, self.dataset_name),
                        }
                    )
        else:
            # ---------- Layout A: hr_png/<case_id>/<slide_id>/*.png ----------
            hr_cases = first_level
            for case_id in hr_cases:
                case_dir = os.path.join(self.hr_root, case_id)
                if not os.path.isdir(case_dir):
                    continue

                case_surv = surv_map.get(case_id, None)
                if case_surv is None and self.allow_missing_clinical:
                    case_surv = SurvivalInfo(time=self.default_time, event=self.default_event)

                slides = sorted([d for d in os.listdir(case_dir) if os.path.isdir(os.path.join(case_dir, d))])
                if len(slides) == 0:
                    skipped_no_hr_slide += 1
                    continue

                for slide_id in slides:
                    hr_slide_dir = os.path.join(self.hr_root, case_id, slide_id)
                    lr_slide_dir = os.path.join(self.lr_root, case_id, slide_id)

                    if not os.path.isdir(lr_slide_dir):
                        skipped_no_lr_slide += 1
                        continue

                    if self.require_done and (not _has_done_flag(hr_slide_dir)):
                        skipped_no_done += 1
                        continue

                    item_case_id = infer_case_id(
                        slide_id,
                        case_id_mode=self.case_id_mode,
                        parent_case_id=case_id,
                    )
                    surv = surv_map.get(item_case_id, case_surv)
                    if surv is None and self.allow_missing_clinical:
                        surv = SurvivalInfo(time=self.default_time, event=self.default_event)
                    if surv is None or surv.time is None:
                        skipped_no_surv += 1
                        continue

                    hr_pngs = sorted([p for p in os.listdir(hr_slide_dir) if p.lower().endswith(".png")])
                    if self.patch_num > 0:
                        hr_pngs = hr_pngs[: self.patch_num]

                    for patch_name in hr_pngs:
                        hr_path = os.path.join(hr_slide_dir, patch_name)
                        lr_path = os.path.join(lr_slide_dir, patch_name)
                        sr_path = os.path.join(self.sr_root, case_id, slide_id, patch_name)
                        if not os.path.exists(lr_path):
                            skipped_missing_lr += 1
                            continue
                        if self.use_sr_png and not os.path.exists(sr_path):
                            skipped_missing_sr += 1
                            continue

                        disc_candidates = [
                            os.path.join(self.disc_root, case_id, slide_id, Path(patch_name).stem + ".pt"),
                            os.path.join(self.disc_root, slide_id, Path(patch_name).stem + ".pt"),
                        ]
                        disc_path = next((p for p in disc_candidates if os.path.isfile(p)), disc_candidates[0])

                        self.items.append(
                            {
                                "case_id": item_case_id,
                                "slide_id": slide_id,
                                "hr_path": hr_path,
                                "lr_path": lr_path,
                                "sr_path": sr_path if os.path.exists(sr_path) else None,
                                "disc_path": disc_path,
                                "time": float(surv.time),
                                "event": int(surv.event),
                                "project": self.project_map.get(
                                    item_case_id,
                                    self.project_map.get(case_id, self.dataset_name),
                                ),
                            }
                        )

        print(
            f"[dataset] layout={'slide_level' if layout_is_slide_level else 'case_level'} | "
            f"clinical={'yes' if self.has_clinical else 'no'} | "
            f"items={len(self.items)} | "
            f"skipped(no_surv)={skipped_no_surv} | "
            f"skipped(no_hr_slide)={skipped_no_hr_slide} | "
            f"skipped(no_lr_slide)={skipped_no_lr_slide} | "
            f"skipped(no_done)={skipped_no_done} | "
            f"skipped(missing lr)={skipped_missing_lr} | "
            f"skipped(missing sr)={skipped_missing_sr} | "
            f"use_sr_png={self.use_sr_png} | "
            f"disc_root={self.disc_root}"
        )

        if self.require_disc_maps:
            missing = [it["disc_path"] for it in self.items if not os.path.isfile(it["disc_path"])]
            if missing:
                examples = "\n".join(f"  - {path}" for path in missing[:5])
                raise FileNotFoundError(
                    f"Missing {len(missing)} SAM structural anchor maps. "
                    f"Run scripts/generate_anchors.py before training. Examples:\n{examples}"
                )
        
        
        
        case_to_time: Dict[str, float] = {}
        
        for it in self.items:
            cid = it["case_id"]
            if cid not in case_to_time:
                # ensure float
                case_to_time[cid] = float(it["time"])

        if len(case_to_time) == 0:
            # Dataset filtering removed every case.
            self._time_min = 0.0
            self._time_max = 0.0
            self._time_edges = (0.0, 0.0, 0.0)
        else:
            times = np.array(list(case_to_time.values()), dtype=np.float64)
            self._time_min = float(times.min())
            self._time_max = float(times.max())

            if self._time_max <= self._time_min:
                # degenerate: all same time
                self._time_edges = (self._time_min, self._time_min, self._time_min)
            else:
                step = (self._time_max - self._time_min) / 4.0
                e1 = self._time_min + step
                e2 = self._time_min + 2.0 * step
                e3 = self._time_min + 3.0 * step
                self._time_edges = (float(e1), float(e2), float(e3))

        # optional: print for sanity
        print(f"[time_Y] min={self._time_min:.2f} max={self._time_max:.2f} edges={self._time_edges}", flush=True)
    
    
    # -------- robust readers --------
    @staticmethod
    def _read_rgb_pil_or_cv2(path: str) -> Image.Image:
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read RGB image: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return Image.fromarray(img)


    def _calculate_discrete_time_bin(self, survival_times, bins=4):
        sorted_times = np.sort(survival_times)
        split_points_indices = [int(len(sorted_times) * p / bins) for p in range(1, bins)]
        split_points = sorted_times[split_points_indices]

        times = []
        for time in survival_times:
            for i in range(len(split_points)):
                if time < split_points[i]:
                    times.append(i)
                    break
            else:
                times.append(len(split_points))
        return times
    
    
    def _time_to_timeY_equal_range(self, t: float) -> int:
        """
        Map survival time t to {0,1,2,3} using equal-width bins in [min,max].
        edges = (e1,e2,e3) where:
          0: [min, e1)
          1: [e1, e2)
          2: [e2, e3)
          3: [e3, max]
        """
        e1, e2, e3 = self._time_edges
        if self._time_max <= self._time_min:
            return 0
        if t < e1:
            return 0
        elif t < e2:
            return 1
        elif t < e3:
            return 2
        else:
            return 3
    
    # -------- dataset API --------
    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]

        lr_img = self._read_rgb_pil_or_cv2(it["lr_path"])  # 128x128 RGB
        image_path = it["hr_path"]
        if self.use_sr_png:
            sr_path = it.get("sr_path", None)
            if not sr_path or (not os.path.isfile(sr_path)):
                raise RuntimeError(f"SR png missing for indexed item: {sr_path}")
            image_path = sr_path
        hr_img = self._read_rgb_pil_or_cv2(image_path)  # 512x512 RGB

        lr = self.transform_lr(lr_img)  # [3,128,128] in [0,1]
        hr = self.transform_hr(hr_img)  # [3,512,512] in [0,1]

        disc_path = it.get("disc_path", None)
        disc_map = None
        if disc_path is not None and os.path.isfile(disc_path):
            try:
                disc_map = torch.load(disc_path, map_location="cpu")
                if not torch.is_tensor(disc_map):
                    disc_map = None
                else:
                    disc_map = disc_map.float()

                    # ensure [1,H,W]
                    if disc_map.dim() == 2:
                        disc_map = disc_map.unsqueeze(0)
                    elif disc_map.dim() == 3 and disc_map.shape[0] != 1:
                        disc_map = disc_map[:1]

                    target_size = tuple(hr.shape[-2:])
                    if disc_map is not None and disc_map.shape[-2:] != target_size:
                        disc_map = torch.nn.functional.interpolate(
                            disc_map.unsqueeze(0),
                            size=target_size,
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)

                    # clamp and contiguous for safe GPU transfer/multiply
                    if disc_map is not None:
                        disc_map = disc_map.clamp(0, 1).contiguous()
            except Exception:
                disc_map = None

        if disc_map is None:
            if self.require_disc_maps:
                raise FileNotFoundError(f"Invalid or missing SAM structural anchor: {disc_path}")
            disc_map = torch.zeros((1, *hr.shape[-2:]), dtype=torch.float32)

        time_val = float(it["time"])
        time_y = self._time_to_timeY_equal_range(time_val)

        out = {
            "lr": lr,
            "hr": hr,
            "disc_map": disc_map,
            "time": torch.tensor(time_val, dtype=torch.float32),
            "event": torch.tensor(int(it["event"]), dtype=torch.long),

            "time_Y": torch.tensor(time_y, dtype=torch.long),
            "project": it.get("project", self.dataset_name),

            "meta": {
                "case_id": it["case_id"],
                "slide_id": it["slide_id"],
                "lr_path": it["lr_path"],
                "hr_path": it["hr_path"],
                "sr_path": it.get("sr_path", "") or "",
                "image_path": image_path,
                "disc_path": disc_path,
                "project": it.get("project", self.dataset_name),
            },
        }
        return out

        
def _split_cases(
    cases: List[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if np.any(ratios < 0):
        raise ValueError("ratios must be non-negative")
    s = float(ratios.sum())
    if s <= 0:
        raise ValueError("sum of ratios must be > 0")
    ratios = ratios / s

    rng = np.random.default_rng(seed)
    cases = list(cases)
    rng.shuffle(cases)

    n = len(cases)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    # ensure total = n
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    train_cases = cases[:n_train]
    val_cases = cases[n_train:n_train + n_val]
    test_cases = cases[n_train + n_val:]

    return train_cases, val_cases, test_cases


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)


def _build_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool,
    split_seed: int,
    persistent_workers: bool,
    prefetch_factor: Optional[int],
) -> DataLoader:
    loader_kwargs: Dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
        "worker_init_fn": _seed_worker,
    }
    generator = torch.Generator()
    generator.manual_seed(int(split_seed))
    loader_kwargs["generator"] = generator

    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(persistent_workers)
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = int(prefetch_factor)

    return DataLoader(**loader_kwargs)


def build_case_split_dataloaders(
    out_img_dir: str,
    batch_size: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    split_seed: int = 2025,
    patch_num: int = 200,
    num_workers: int = 8,
    pin_memory: bool = True,
    drop_last: bool = False,
    require_done: bool = True,
    id_col: str = "case_submitter_id",
    death_col: str = "days_to_death",
    follow_col: str = "days_to_last_follow_up",
    shuffle_train: bool = True,
    disc_root: Optional[str] = None,
    allow_missing_clinical: bool = False,
    default_time: float = 1.0,
    default_event: int = 0,
    dataset_name: str = "",
    case_id_mode: str = "auto",
    use_sr_png: bool = False,
    sr_root_name: str = "sr_png",
    persistent_workers: bool = True,
    prefetch_factor: Optional[int] = 2,
    require_disc_maps: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns: train_loader, val_loader, test_loader
    Split is by case_id to avoid leakage.
    """
    ds = PathologySRSurvivalDataset(
        out_img_dir=out_img_dir,
        id_col=id_col,
        death_col=death_col,
        follow_col=follow_col,
        require_done=require_done,
        patch_num=patch_num,
        disc_root=disc_root,
        allow_missing_clinical=allow_missing_clinical,
        default_time=default_time,
        default_event=default_event,
        dataset_name=dataset_name,
        case_id_mode=case_id_mode,
        use_sr_png=use_sr_png,
        sr_root_name=sr_root_name,
        require_disc_maps=require_disc_maps,
    )

    cases = sorted({it["case_id"] for it in ds.items})
    if len(cases) == 0:
        raise RuntimeError("No valid cases found after filtering clinical + png pairs.")
    

    train_cases, val_cases, test_cases = _split_cases(
        cases=cases,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=split_seed,
    )

    train_set = set(train_cases)
    val_set = set(val_cases)
    test_set = set(test_cases)

    train_idx = [i for i, it in enumerate(ds.items) if it["case_id"] in train_set]
    val_idx   = [i for i, it in enumerate(ds.items) if it["case_id"] in val_set]
    test_idx  = [i for i, it in enumerate(ds.items) if it["case_id"] in test_set]

    print(f"[split] cases: total={len(cases)} | train={len(train_cases)} | val={len(val_cases)} | test={len(test_cases)}")
    print(f"[split] patches: train={len(train_idx)} | val={len(val_idx)} | test={len(test_idx)}")

    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)
    test_ds = Subset(ds, test_idx)

    train_loader = _build_loader(
        dataset=train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        split_seed=split_seed,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    val_loader = _build_loader(
        dataset=val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        split_seed=split_seed + 1,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )
    test_loader = _build_loader(
        dataset=test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        split_seed=split_seed + 2,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )

    return train_loader, val_loader, test_loader




if __name__ == "__main__":
    import argparse
    import yaml
    from easydict import EasyDict

    parser = argparse.ArgumentParser(description="Smoke-test S3_Diff case-split dataloaders.")
    parser.add_argument("--config", default="config.yml")
    parser.add_argument("--patch-num", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--split-batches", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))
    
    train_loader, val_loader, test_loader = build_case_split_dataloaders(
        out_img_dir=config.data_loader.out_img_dir,
        batch_size=args.batch_size,
        patch_num=args.patch_num,
        train_ratio=config.data_loader.train_ratio,
        val_ratio=config.data_loader.val_ratio,
        test_ratio=config.data_loader.test_ratio,
        split_seed=getattr(config.data_loader, "seed", 2025),
        num_workers=args.num_workers,
        pin_memory=config.data_loader.pin_memory,
        require_done=bool(getattr(config.data_loader, "require_done", True)),
        id_col=str(getattr(config.data_loader, "id_col", "case_submitter_id")),
        allow_missing_clinical=bool(getattr(config.data_loader, "allow_missing_clinical", False)),
        default_time=float(getattr(config.data_loader, "default_time", 1.0)),
        default_event=int(getattr(config.data_loader, "default_event", 0)),
        dataset_name=str(getattr(config.data_loader, "dataset_name", "")),
        case_id_mode=str(getattr(config.data_loader, "case_id_mode", "auto")),
        persistent_workers=False,
        prefetch_factor=getattr(config.data_loader, "prefetch_factor", 2),
    )  

    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        for i, batch in enumerate(loader):
            print(
                f"[{split_name}] batch={i} "
                f"lr={tuple(batch['lr'].shape)} hr={tuple(batch['hr'].shape)} "
                f"time_Y={batch['time_Y'].tolist()} project={batch['project']}"
            )
            if i + 1 >= int(args.split_batches):
                break
    
