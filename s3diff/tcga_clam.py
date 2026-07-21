import os
import re
import sys
from PIL import Image
import numpy as np
import random
import pandas as pd
import json
import glob
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple


DEFAULT_WSI_EXTS = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".svslide", ".bif")


def _load_clam_seg_and_patch():
    configured = str(os.environ.get("CLAM_ROOT", "") or "").strip()
    candidates = [
        configured,
        str(Path(__file__).resolve().parents[1] / "third_party" / "CLAM"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        root = os.path.abspath(candidate)
        if os.path.isfile(os.path.join(root, "create_patches_fp.py")):
            if root not in sys.path:
                sys.path.insert(0, root)
            from create_patches_fp import seg_and_patch

            return seg_and_patch
    raise RuntimeError(
        "CLAM was not found. Clone it to third_party/CLAM or set CLAM_ROOT "
        "to the directory containing create_patches_fp.py."
    )


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _resolve_under_root(root: str, value: Optional[str], default_rel: Optional[str] = None) -> str:
    if value is None or str(value).strip() == "":
        if default_rel is None:
            return ""
        value = default_rel
    path = str(value)
    if os.path.isabs(path):
        return path
    return os.path.join(root, path)


def _normalize_exts(value: Any, default: Tuple[str, ...]) -> Tuple[str, ...]:
    if value is None:
        raw = list(default)
    elif isinstance(value, str):
        raw = [x.strip() for x in value.split(",") if x.strip()]
    else:
        raw = list(value)
    exts = []
    for ext in raw:
        ext = str(ext).strip().lower()
        if not ext:
            continue
        exts.append(ext if ext.startswith(".") else "." + ext)
    return tuple(exts or default)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


def slide_to_case_id(
    slide_name: str,
    case_id_mode: str = "tcga",
    case_regex: Optional[str] = None,
) -> str:
    """
    Convert a slide filename to a case id.

    - tcga: first three dash-separated tokens, e.g. TCGA-S2-AA1A.
    - slide_id/filename: whole filename stem.
    - auto: TCGA rule for TCGA slides, otherwise filename stem.
    - case_regex: optional regex; first capture group wins, otherwise whole match.
    """
    base = os.path.basename(slide_name)
    stem = os.path.splitext(base)[0]

    if case_regex:
        match = re.search(case_regex, stem)
        if not match:
            raise ValueError(f"case_regex did not match slide id: {stem}")
        return match.group(1) if match.groups() else match.group(0)

    mode = str(case_id_mode or "tcga").lower()
    if mode in ("slide_id", "filename", "stem"):
        return stem
    if mode == "auto" and not stem.startswith("TCGA-"):
        return stem
    if mode not in ("tcga", "auto"):
        raise ValueError(f"Unsupported CLAM case_id_mode: {case_id_mode}")

    parts = stem.split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else stem


def slide_id_from_path(svs_path: str) -> str:
    return os.path.splitext(os.path.basename(svs_path))[0]


def _list_slide_files(slide_dir: str, slide_exts: Tuple[str, ...]) -> List[str]:
    if not os.path.isdir(slide_dir):
        return []
    return sorted(
        f
        for f in os.listdir(slide_dir)
        if os.path.isfile(os.path.join(slide_dir, f))
        and os.path.splitext(f)[1].lower() in slide_exts
    )


def _normalize_dataset_cfg(data_name: str, cfg: Any, global_id_col: str) -> Dict[str, Any]:
    if isinstance(cfg, (list, tuple)):
        if len(cfg) != 2:
            raise ValueError(f"data_cfg[{data_name}] must be [root, choose_WSI].")
        root, choose_wsi = cfg
        root = str(root)
        return {
            "name": data_name,
            "root": root,
            "slide_dir": os.path.join(root, "img"),
            "clam_dir": os.path.join(root, "clam_results"),
            "clinical_path": os.path.join(root, "clinical.tsv"),
            "choose_WSI": int(choose_wsi),
            "id_col": global_id_col,
            "case_id_mode": "tcga" if str(data_name).startswith("TCGA") else "auto",
            "case_regex": None,
            "slide_exts": (".svs",),
            "allow_missing_clinical": False,
        }

    root = str(_cfg_get(cfg, "root", _cfg_get(cfg, "image_root", "")))
    if not root:
        raise ValueError(f"data_cfg[{data_name}] missing root/image_root.")

    choose_wsi = _cfg_get(cfg, "choose_WSI", _cfg_get(cfg, "choose_wsi", _cfg_get(cfg, "limit_cases", -1)))
    choose_wsi = int(choose_wsi) if choose_wsi is not None else -1
    default_mode = "tcga" if str(data_name).startswith("TCGA") else "slide_id"

    return {
        "name": data_name,
        "root": root,
        "slide_dir": _resolve_under_root(root, _cfg_get(cfg, "slide_dir", _cfg_get(cfg, "img_dir", None)), "img"),
        "clam_dir": _resolve_under_root(root, _cfg_get(cfg, "clam_dir", None), "clam_results"),
        "clinical_path": _resolve_under_root(root, _cfg_get(cfg, "clinical_path", _cfg_get(cfg, "clinical", None)), "clinical.tsv"),
        "choose_WSI": choose_wsi,
        "id_col": str(_cfg_get(cfg, "id_col", global_id_col)),
        "case_id_mode": str(_cfg_get(cfg, "case_id_mode", default_mode)),
        "case_regex": _cfg_get(cfg, "case_regex", None),
        "slide_exts": _normalize_exts(_cfg_get(cfg, "slide_exts", None), DEFAULT_WSI_EXTS),
        "allow_missing_clinical": _as_bool(_cfg_get(cfg, "allow_missing_clinical", False)),
    }


def build_clam_data_cfg_from_config(config: Any) -> Dict[str, Any]:
    data_loader = _cfg_get(config, "data_loader", {})
    configured = _cfg_get(data_loader, "clam_datasets", None)
    if configured is None:
        configured = _cfg_get(config, "clam_datasets", None)

    if configured:
        if isinstance(configured, list):
            out = {}
            for entry in configured:
                name = _cfg_get(entry, "name", _cfg_get(entry, "dataset_name", None))
                if not name:
                    raise ValueError("Every clam_datasets list item must define name or dataset_name.")
                out[str(name)] = entry
            return out
        if isinstance(configured, dict):
            return dict(configured)
        raise ValueError("clam_datasets must be a mapping or a list of mappings.")

    return {
        "TCGA-LUAD": [_cfg_get(_cfg_get(config, "TCGA_LUAD"), "root"), _cfg_get(_cfg_get(config, "TCGA_LUAD"), "choose_WSI")],
        "TCGA-KIRC": [_cfg_get(_cfg_get(config, "TCGA_KIRC"), "root"), _cfg_get(_cfg_get(config, "TCGA_KIRC"), "choose_WSI")],
        "TCGA-LIHC": [_cfg_get(_cfg_get(config, "TCGA_LIHC"), "root"), _cfg_get(_cfg_get(config, "TCGA_LIHC"), "choose_WSI")],
    }


def compute_tissue_ratio(
    patch: Image.Image,
    white_thr: float = 0.9,
) -> float:
    """
    粗略估计组织占比：认为 “灰度 < white_thr” 的像素是组织（或非纯白背景）。
    返回 [0,1] 之间的比例。
    """
    arr = np.asarray(patch).astype(np.float32) / 255.0  # [H,W,3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        return 0.0
    gray = arr.mean(axis=2)  # [H,W]
    tissue_mask = gray < white_thr  # 非白背景
    ratio = tissue_mask.mean().item()
    return float(ratio)


def export_h5_to_pngs(
    h5_path: str,
    svs_path: str,
    hr_dir: str,
    lr_dir: str,
    scale: int = 4,
    min_tissue_ratio: float = 0.7,  # 至少 70% 组织
    white_thr: float = 0.9,         # 灰度 > 0.9 视作近白背景
    limit_samples: Optional[int] = None,  # ✅ NEW: 每个 slide 最多保存多少张（达到后中止并视为 DONE）
):
    """
    用 h5 里的 coords + 对应 svs，从原始 WSI 裁 patch，并保存 HR/LR png。
    特性：
      - 只保存组织占比 >= min_tissue_ratio 的 patch；
      - 使用 .PROGRESS 记录当前处理到的 coord 索引，实现断点续切；
      - 处理完所有 coords 后写 .DONE，自检时可直接跳过该样本；
      - ✅ 若 limit_samples 设定：保存到上限即中止，并写 .DONE（下次直接跳过）
    """
    try:
        import h5py
        import openslide
        import tqdm
    except ImportError as exc:
        raise RuntimeError(
            "TCGA WSI export requires h5py, openslide-python, tqdm, and the "
            "system OpenSlide library."
        ) from exc

    os.makedirs(hr_dir, exist_ok=True)
    os.makedirs(lr_dir, exist_ok=True)

    done_flag = os.path.join(hr_dir, ".DONE")
    progress_file = os.path.join(hr_dir, ".PROGRESS")

    # 0) 如果已经有 .DONE，说明整个 sample 已经处理完（或已达到 limit），直接跳过
    if os.path.exists(done_flag):
        print(f"[SKIP] {os.path.basename(svs_path)} already DONE.")
        return

    # 0.5) 如果已有 PNG 达到 limit_samples：直接标记 DONE 并跳过
    existing_hr = [
        fn for fn in os.listdir(hr_dir)
        if fn.startswith("patch_") and fn.endswith(".png")
    ]
    kept_count = len(existing_hr)

    if (limit_samples is not None) and (int(limit_samples) > 0) and (kept_count >= int(limit_samples)):
        print(
            f"[SKIP] {os.path.basename(svs_path)} reached limit_samples={int(limit_samples)} "
            f"(existing_png={kept_count}). Mark DONE."
        )
        with open(done_flag, "w") as f:
            f.write("done")
        if os.path.exists(progress_file):
            os.remove(progress_file)
        return

    # 1) 读取 coords & patch 属性
    with h5py.File(h5_path, "r") as f:
        if "coords" not in f:
            raise KeyError(
                f"{h5_path} 中不存在 'coords' dataset，"
                "请确认 create_patches_fp.py 是否成功运行。"
            )
        dset = f["coords"]
        coords = dset[:]  # [N, 2] (x, y)
        patch_level = int(dset.attrs["patch_level"])
        patch_size = int(dset.attrs["patch_size"])

    N = coords.shape[0]

    # 2) 读取上一次处理进度（最后处理到的 coord 索引）
    last_idx = -1
    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r") as f:
                line = f.read().strip()
                if line:
                    last_idx = int(line)
        except Exception:
            last_idx = -1  # 损坏就从头来

    # 如果已经处理到最后一个索引，直接认定 DONE
    if last_idx >= N - 1:
        print(f"[INFO] {os.path.basename(svs_path)} already fully processed, marking DONE.")
        with open(done_flag, "w") as f:
            f.write("done")
        if os.path.exists(progress_file):
            os.remove(progress_file)
        return

    start_idx = last_idx + 1

    # 3) 打开对应的 WSI
    if not os.path.exists(svs_path):
        raise FileNotFoundError(f"找不到对应的 svs 文件：{svs_path}")

    wsi = openslide.OpenSlide(svs_path)
    slide_name = os.path.basename(svs_path)

    print(
        f"[RESUME] slide={slide_name}, total_coords={N}, "
        f"last_idx={last_idx}, start_idx={start_idx}, "
        f"existing_png={kept_count}, limit_samples={limit_samples}"
    )

    # 4) 从 start_idx 开始处理，tqdm 显示进度
    stopped_by_limit = False
    for idx in tqdm.tqdm(
        range(start_idx, N),
        desc=f"{slide_name} patches",
        unit="patch",
    ):
        # ✅ 达到上限：直接停止该 slide 的导出
        if (limit_samples is not None) and (int(limit_samples) > 0) and (kept_count >= int(limit_samples)):
            stopped_by_limit = True
            print(f"[STOP] {slide_name}: reached limit_samples={int(limit_samples)}, stop exporting.")
            break

        xy = coords[idx]
        x, y = int(xy[0]), int(xy[1])

        patch = wsi.read_region(
            (x, y),
            patch_level,
            (patch_size, patch_size),
        ).convert("RGB")

        # 计算组织占比
        ratio = compute_tissue_ratio(patch, white_thr=white_thr)

        # 不满足阈值：认为该 coord 已处理，但不保存 png
        if ratio < min_tissue_ratio:
            # 仍然更新 progress，表示这个 coord 已经访问过
            with open(progress_file, "w") as f:
                f.write(str(idx))
            continue

        # 命名：对“真正保存的 patch”单独编号，避免因过滤造成大量空号
        hr_name = f"patch_{kept_count:06d}.png"
        hr_path = os.path.join(hr_dir, hr_name)
        patch.save(hr_path)

        w, h = patch.size
        lr_img = patch.resize(
            (w // scale, h // scale),
            resample=Image.BICUBIC,
        )
        lr_path = os.path.join(lr_dir, hr_name)
        lr_img.save(lr_path)

        kept_count += 1

        # 每处理一个 coord 都更新 progress（你也可以改成每隔 K 次更新一次）
        with open(progress_file, "w") as f:
            f.write(str(idx))

        # ✅ 刚好达到上限：立刻结束
        if (limit_samples is not None) and (int(limit_samples) > 0) and (kept_count >= int(limit_samples)):
            stopped_by_limit = True
            print(f"[STOP] {slide_name}: reached limit_samples={int(limit_samples)} after save, stop exporting.")
            break

    # 5) 无论是否提前 stop，都标记 DONE（达到上限也视作完成，便于下次直接跳过）
    wsi.close()
    with open(done_flag, "w") as f:
        f.write("done")
    if os.path.exists(progress_file):
        os.remove(progress_file)

    print(
        f"[DONE] {slide_name}: "
        f"{kept_count} patches saved "
        f"(coords_total={N}, min_tissue_ratio={min_tissue_ratio}, limit_samples={limit_samples}, stopped_by_limit={stopped_by_limit})"
    )


def _load_json(path: str):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def _save_json(path: str, obj: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _case_has_done_slide(out_hr_root: str, case_id: str, case_to_slides: Optional[Dict[str, List[str]]] = None) -> bool:
    if case_to_slides and case_id in case_to_slides:
        for slide_file in case_to_slides[case_id]:
            slide_dir = os.path.join(out_hr_root, slide_id_from_path(slide_file))
            if os.path.isdir(slide_dir) and os.path.exists(os.path.join(slide_dir, ".DONE")):
                return True

    exact_dir = os.path.join(out_hr_root, str(case_id))
    if os.path.isdir(exact_dir) and os.path.exists(os.path.join(exact_dir, ".DONE")):
        return True

    # TCGA slide_id directories usually look like TCGA-S2-AA1A-01Z-00-DX1.
    pattern = os.path.join(out_hr_root, f"{case_id}-*")
    for slide_dir in glob.glob(pattern):
        if os.path.isdir(slide_dir) and os.path.exists(os.path.join(slide_dir, ".DONE")):
            return True
    return False


def _get_cases_in_out_clin(out_clin_path: str, data_name: str, id_col: str) -> set:
    if not os.path.exists(out_clin_path):
        return set()
    df = pd.read_csv(out_clin_path, sep="\t")
    if id_col not in df.columns:
        return set()
    if "project_id" in df.columns:
        sub = df[df["project_id"].astype(str) == str(data_name)]
    elif "dataset_name" in df.columns:
        sub = df[df["dataset_name"].astype(str) == str(data_name)]
    else:
        return set()
    return set(sub[id_col].astype(str).tolist())


def _append_to_out_clin(out_clin_path: str, rows, id_col: str):
    if not rows:
        return
    add_df = pd.DataFrame(rows)
    if id_col not in add_df.columns:
        raise ValueError(f"clinical rows missing output id column: {id_col}")

    if os.path.exists(out_clin_path):
        base = pd.read_csv(out_clin_path, sep="\t")
        merged = pd.concat([base, add_df], axis=0, ignore_index=True)
    else:
        merged = add_df

    if "project_id" in merged.columns:
        merged = merged.drop_duplicates(subset=[id_col, "project_id"], keep="first")
    else:
        merged = merged.drop_duplicates(subset=[id_col], keep="first")

    merged.to_csv(out_clin_path, sep="\t", index=False)


def _clinical_rows_for_cases(
    clin_df: Optional[pd.DataFrame],
    case_ids: List[str],
    source_id_col: str,
    data_name: str,
    output_id_col: str,
) -> List[pd.Series]:
    if clin_df is None or not case_ids:
        return []
    rows = []
    for cid in case_ids:
        sub = clin_df[clin_df[source_id_col] == cid]
        if sub.empty:
            continue
        row = sub.iloc[0].copy()
        row[output_id_col] = cid
        row["project_id"] = data_name
        rows.append(row)
    return rows


def run_clam_and_export(
    data_cfg: Dict[str, list],
    out_img_dir: str,
    patch_size: int = 512,
    step_size: int = 512,
    patch_level: int = 0,
    down_scale: int = 4,
    min_tissue_ratio: float = 0.7,
    id_col: str = "case_submitter_id",
    seed: int = 0,
    limit_samples: Optional[int] = None,  # ✅ NEW: 每个 slide 的最多导出 PNG 数
):
    """
    支持 choose_WSI 递增：
      - 每次以 data_cfg 当前 choose_WSI 为目标；
      - 若 out_img_dir 已有部分结果，则在原基础上补齐；
      - 优先补完 manifest 中“已选未完成”的病例，再新增未选病例。
    """
    seg_and_patch = _load_clam_seg_and_patch()
    random.seed(seed)

    os.makedirs(out_img_dir, exist_ok=True)
    out_hr_root = os.path.join(out_img_dir, "hr_png")
    out_lr_root = os.path.join(out_img_dir, "lr_png")
    os.makedirs(out_hr_root, exist_ok=True)
    os.makedirs(out_lr_root, exist_ok=True)

    out_clin_path = os.path.join(out_img_dir, "clinical.tsv")
    manifest_path = os.path.join(out_img_dir, "selection_manifest.json")
    manifest = _load_json(manifest_path)
    # manifest 结构：{ data_name: {"cases": [...]} }

    for data_name, cfg in data_cfg.items():
        try:
            ds_cfg = _normalize_dataset_cfg(data_name, cfg, global_id_col=id_col)
        except Exception as exc:
            print(f"[WARN] data_cfg[{data_name}] invalid: {exc}")
            continue

        image_root = ds_cfg["root"]
        svs_dir = ds_cfg["slide_dir"]
        clam_dir = ds_cfg["clam_dir"]
        clin_path = ds_cfg["clinical_path"]
        ds_id_col = ds_cfg["id_col"]
        case_id_mode = ds_cfg["case_id_mode"]
        case_regex = ds_cfg["case_regex"]
        slide_exts = ds_cfg["slide_exts"]
        allow_missing_clinical = bool(ds_cfg["allow_missing_clinical"])

        print(f"\n========== DATASET: {data_name} ==========")
        print(f"image_root={image_root}, slide_dir={svs_dir}")
        print(f"case_id_mode={case_id_mode}, slide_exts={slide_exts}, allow_missing_clinical={allow_missing_clinical}")
        print(f"limit_samples(per-slide)={limit_samples}")

        patch_save_dir = os.path.join(clam_dir, "patches")
        mask_save_dir = os.path.join(clam_dir, "masks")
        stitch_save_dir = os.path.join(clam_dir, "stitches")
        os.makedirs(patch_save_dir, exist_ok=True)
        os.makedirs(mask_save_dir, exist_ok=True)
        os.makedirs(stitch_save_dir, exist_ok=True)

        clin_df = None
        id_set = None
        if clin_path and os.path.exists(clin_path):
            clin_df = pd.read_csv(clin_path, sep="\t")
            if ds_id_col not in clin_df.columns:
                msg = f"{data_name}: clinical.tsv missing column {ds_id_col}"
                if not allow_missing_clinical:
                    print(f"[WARN] {msg}, skip.")
                    continue
                print(f"[WARN] {msg}; continue without survival labels.")
                clin_df = None
            else:
                clin_df[ds_id_col] = clin_df[ds_id_col].astype(str)
                id_set = set(clin_df[ds_id_col].tolist())
        elif not allow_missing_clinical:
            print(f"[WARN] {data_name}: clinical.tsv 不存在，跳过。")
            continue
        else:
            print(f"[WARN] {data_name}: clinical.tsv not found; export patches without survival labels.")

        if not os.path.exists(svs_dir):
            print(f"[WARN] {data_name}: svs_dir 不存在，跳过。")
            continue

        # case -> slides
        all_svs_files = _list_slide_files(svs_dir, slide_exts)
        case_to_slides = {}
        for fname in all_svs_files:
            try:
                case_id = slide_to_case_id(fname, case_id_mode=case_id_mode, case_regex=case_regex)
            except Exception as exc:
                print(f"[WARN] {data_name}: cannot infer case id for {fname}: {exc}")
                continue
            if id_set is None or case_id in id_set:
                case_to_slides.setdefault(case_id, []).append(fname)
        all_case_ids = sorted(case_to_slides.keys())
        if not all_case_ids:
            print(f"[WARN] {data_name}: 找不到匹配病例，跳过。")
            continue

        choose_WSI = int(ds_cfg["choose_WSI"])
        if choose_WSI <= 0:
            choose_WSI = len(all_case_ids)
        print(f"target choose_WSI={choose_WSI} (available_cases={len(all_case_ids)})")

        # --- 关键：自检“已完成病例数” ---
        out_cases_in_clin = _get_cases_in_out_clin(out_clin_path, data_name, id_col)
        done_cases = sorted([cid for cid in all_case_ids if _case_has_done_slide(out_hr_root, cid, case_to_slides)])
        done_set = set(done_cases)

        if clin_df is not None:
            missing_done_clin = [cid for cid in done_cases if cid not in out_cases_in_clin]
            if missing_done_clin:
                _append_to_out_clin(
                    out_clin_path,
                    _clinical_rows_for_cases(clin_df, missing_done_clin, ds_id_col, data_name, id_col),
                    id_col,
                )
                out_cases_in_clin |= set(missing_done_clin)

        # manifest 初始化
        if data_name not in manifest:
            manifest[data_name] = {"cases": []}
        chosen_set = set(map(str, manifest[data_name].get("cases", [])))

        # 把 out_clin 里已有的病例也并入 chosen_set（兼容旧结果无 manifest）
        chosen_set |= set(map(str, out_cases_in_clin))
        chosen_set |= done_set
        manifest[data_name]["cases"] = sorted(chosen_set)

        # 目标缺口
        need = max(0, choose_WSI - len(done_set))
        print(f"[CHECK] {data_name}: done={len(done_set)}, target={choose_WSI}, need_more={need}")

        if need == 0:
            _save_json(manifest_path, manifest)
            print(f"[OK] {data_name}: 已满足目标，不需要补齐。")
            continue

        # --- 新增：优先补完“已选但未完成”的病例 ---
        selected_not_done = sorted([cid for cid in chosen_set if cid in all_case_ids and cid not in done_set])
        fix_cases = selected_not_done[:need]

        remain = need - len(fix_cases)
        add_cases = []
        if remain > 0:
            candidates = [cid for cid in all_case_ids if cid not in chosen_set]
            if candidates:
                add_k = min(remain, len(candidates))
                add_cases = sorted(random.sample(candidates, add_k))
                chosen_set |= set(add_cases)
                manifest[data_name]["cases"] = sorted(chosen_set)

        target_cases = sorted(set(fix_cases + add_cases))
        if not target_cases:
            print(f"[WARN] {data_name}: 无法补齐（没有可用病例）。")
            _save_json(manifest_path, manifest)
            continue

        print(f"[PLAN] {data_name}: fix_cases={fix_cases}, add_cases={add_cases}")

        # 这些病例对应的 slides
        target_slides = []
        for cid in target_cases:
            target_slides.extend(case_to_slides.get(cid, []))
        target_slides = sorted(set(target_slides))
        if not target_slides:
            print(f"[WARN] {data_name}: 目标病例无 slide，跳过。")
            _save_json(manifest_path, manifest)
            continue

        # 生成 process_list（增量）
        safe_data_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(data_name))
        process_list_path = os.path.join(clam_dir, f"process_list_{safe_data_name}_increment.csv")
        pd.DataFrame({"slide_id": target_slides, "process": [1] * len(target_slides)}).to_csv(process_list_path, index=False)

        # seg_and_patch 参数（保持你原样）
        seg_params = {
            "seg_level": -1,
            "sthresh": 8,
            "mthresh": 7,
            "close": 4,
            "use_otsu": False,
            "keep_ids": "none",
            "exclude_ids": "none",
        }
        filter_params = {"a_t": 100, "a_h": 16, "max_n_holes": 8}
        vis_params = {"vis_level": -1, "line_thickness": 250}
        patch_params = {"use_padding": True, "contour_fn": "four_pt"}

        print(f">>> [CLAM] {data_name}: seg_and_patch increment slides={len(target_slides)}")
        seg_and_patch(
            source=svs_dir,
            save_dir=clam_dir,
            patch_save_dir=patch_save_dir,
            mask_save_dir=mask_save_dir,
            stitch_save_dir=stitch_save_dir,
            patch_size=patch_size,
            step_size=step_size,
            seg_params=seg_params,
            filter_params=filter_params,
            vis_params=vis_params,
            patch_params=patch_params,
            patch_level=patch_level,
            use_default_params=False,
            seg=True,
            save_mask=True,
            stitch=False,
            patch=True,
            auto_skip=True,
            process_list=process_list_path,
        )

        # 导出到统一 out_img_dir
        for slide_file in target_slides:
            slide_id = slide_id_from_path(slide_file)
            h5_path = os.path.join(patch_save_dir, slide_id + ".h5")
            if not os.path.exists(h5_path):
                print(f"[WARN] {data_name}: h5 缺失 {h5_path}，跳过。")
                continue

            hr_dir = os.path.join(out_hr_root, slide_id)
            lr_dir = os.path.join(out_lr_root, slide_id)

            export_h5_to_pngs(
                h5_path=h5_path,
                svs_path=os.path.join(svs_dir, slide_file),
                hr_dir=hr_dir,
                lr_dir=lr_dir,
                scale=down_scale,
                min_tissue_ratio=min_tissue_ratio,
                limit_samples=limit_samples,  # ✅ NEW
            )

        # 补 clinical：对 fix_cases/add_cases 都确保写入
        _append_to_out_clin(
            out_clin_path,
            _clinical_rows_for_cases(clin_df, target_cases, ds_id_col, data_name, id_col),
            id_col,
        )

        _save_json(manifest_path, manifest)

    print(f"\n[INFO] manifest saved: {manifest_path}")
    print(f"[INFO] out clinical: {out_clin_path}")
