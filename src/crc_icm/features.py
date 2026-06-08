from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from .csv_utils import read_csv, write_csv


BASE_IMAGE_FEATURES = [
    "tissue_fraction",
    "hematoxylin_mean",
    "dab_mean",
    "dab_p90",
    "dab_positive_fraction",
    "dab_positive_mean",
    "dab_pos_tile_std",
    "dab_pos_tile_max",
]


def _resize_image(image: Image.Image, max_side: int) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size
    side = max(w, h)
    if side <= max_side:
        return image
    scale = max_side / float(side)
    return image.resize((int(round(w * scale)), int(round(h * scale))))


def _quantile(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return 0.0
    return float(torch.quantile(values, q).item())


def _safe_mean(values: torch.Tensor) -> float:
    if values.numel() == 0:
        return 0.0
    return float(values.mean().item())


def _tile_stats(pos_mask: torch.Tensor, tissue_mask: torch.Tensor, grid: int) -> tuple[float, float]:
    h, w = tissue_mask.shape
    h_trim = (h // grid) * grid
    w_trim = (w // grid) * grid
    if h_trim == 0 or w_trim == 0:
        return 0.0, 0.0
    pos = pos_mask[:h_trim, :w_trim].float().reshape(grid, h_trim // grid, grid, w_trim // grid)
    tissue = tissue_mask[:h_trim, :w_trim].float().reshape(grid, h_trim // grid, grid, w_trim // grid)
    pos_counts = pos.sum(dim=(1, 3))
    tissue_counts = tissue.sum(dim=(1, 3)).clamp_min(1.0)
    fractions = (pos_counts / tissue_counts).flatten()
    valid = tissue.sum(dim=(1, 3)).flatten() > 20
    fractions = fractions[valid]
    if fractions.numel() == 0:
        return 0.0, 0.0
    return float(fractions.std(unbiased=False).item()), float(fractions.max().item())


def extract_dab_features(image_path: str | Path, max_side: int, dab_threshold: float, tile_grid: int) -> dict[str, float]:
    image = Image.open(image_path)
    original_w, original_h = image.size
    image = _resize_image(image, max_side)
    resized_w, resized_h = image.size

    rgb_byte = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
    rgb = rgb_byte.reshape(resized_h, resized_w, 3).float() / 255.0
    rgb = rgb.clamp(1.0 / 255.0, 1.0)
    od = -torch.log(rgb)

    h_vec = torch.tensor([0.650, 0.704, 0.286], dtype=torch.float32)
    e_vec = torch.tensor([0.072, 0.990, 0.105], dtype=torch.float32)
    dab_vec = torch.tensor([0.268, 0.570, 0.776], dtype=torch.float32)
    stains = torch.stack(
        [h_vec / h_vec.norm(), e_vec / e_vec.norm(), dab_vec / dab_vec.norm()],
        dim=1,
    )
    inv_stains = torch.linalg.inv(stains)
    concentrations = od.reshape(-1, 3) @ inv_stains.T
    concentrations = concentrations.clamp_min(0.0).reshape(resized_h, resized_w, 3)

    hematoxylin = concentrations[:, :, 0]
    dab = concentrations[:, :, 2]
    tissue = (od.sum(dim=2) > 0.20) & (rgb.mean(dim=2) < 0.92)
    tissue_values = dab[tissue]
    pos = tissue & (dab > dab_threshold)
    pos_values = dab[pos]

    n_pixels = tissue.numel()
    n_tissue = int(tissue.sum().item())
    n_pos = int(pos.sum().item())
    tile_std, tile_max = _tile_stats(pos, tissue, tile_grid)

    return {
        "original_width": float(original_w),
        "original_height": float(original_h),
        "resized_width": float(resized_w),
        "resized_height": float(resized_h),
        "tissue_pixels": float(n_tissue),
        "positive_pixels": float(n_pos),
        "tissue_fraction": n_tissue / max(n_pixels, 1),
        "hematoxylin_mean": _safe_mean(hematoxylin[tissue]),
        "dab_mean": _safe_mean(tissue_values),
        "dab_p90": _quantile(tissue_values, 0.90),
        "dab_positive_fraction": n_pos / max(n_tissue, 1),
        "dab_positive_mean": _safe_mean(pos_values),
        "dab_pos_tile_std": tile_std,
        "dab_pos_tile_max": tile_max,
    }


def extract_image_features(cfg: dict[str, Any], logger: Any) -> None:
    out_dir = Path(cfg["output_dir"])
    manifest_path = out_dir / "manifests" / "image_manifest.csv"
    rows = read_csv(manifest_path)
    max_side = int(cfg["image"]["max_side"])
    threshold = float(cfg["image"]["dab_threshold"])
    tile_grid = int(cfg["image"]["tile_grid"])

    feature_rows = []
    use_markers = set(cfg["markers"])
    use_regions = set(cfg["regions"])
    selected = [r for r in rows if r["marker"] in use_markers and r["region"] in use_regions]
    logger.info("Extracting image features for %d model images", len(selected))
    for i, row in enumerate(selected, start=1):
        try:
            feats = extract_dab_features(row["file_path"], max_side, threshold, tile_grid)
            out = dict(row)
            out.update({k: f"{v:.8g}" for k, v in feats.items()})
            out["feature_status"] = "ok"
        except Exception as exc:  # pragma: no cover - defensive logging for corrupt images
            out = dict(row)
            out["feature_status"] = f"error:{type(exc).__name__}:{exc}"
        feature_rows.append(out)
        if i % 100 == 0 or i == len(selected):
            logger.info("Image features: %d/%d", i, len(selected))

    feature_path = out_dir / "features" / "image_features.csv"
    write_csv(feature_path, feature_rows)
    logger.info("Saved image features to %s", feature_path)


def _float_or_nan(value: str) -> float:
    try:
        if value == "":
            return math.nan
        return float(value)
    except ValueError:
        return math.nan


def build_patient_feature_table(cfg: dict[str, Any], logger: Any) -> None:
    out_dir = Path(cfg["output_dir"])
    patient_rows = read_csv(out_dir / "manifests" / "patient_manifest.csv")
    image_features = read_csv(out_dir / "features" / "image_features.csv")
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in image_features:
        if row.get("feature_status") == "ok":
            grouped[(row["patient_id"], row["marker"], row["region"])].append(row)

    markers = cfg["markers"]
    regions = cfg["regions"]
    model_rows = []
    for patient in patient_rows:
        row = dict(patient)
        for marker in markers:
            for region in regions:
                items = grouped.get((patient["patient_id"], marker, region), [])
                prefix = f"{marker.lower()}_{region.lower()}"
                row[f"{prefix}_available"] = str(bool(items))
                row[f"{prefix}_image_count"] = str(len(items))
                for feat in BASE_IMAGE_FEATURES:
                    values = [_float_or_nan(item.get(feat, "")) for item in items]
                    values = [v for v in values if not math.isnan(v)]
                    row[f"{prefix}_{feat}"] = "" if not values else f"{sum(values) / len(values):.8g}"
        for marker in markers:
            for feat in BASE_IMAGE_FEATURES:
                ct_key = f"{marker.lower()}_ct_{feat}"
                im_key = f"{marker.lower()}_im_{feat}"
                ct = _float_or_nan(row.get(ct_key, ""))
                im = _float_or_nan(row.get(im_key, ""))
                if math.isnan(ct) or math.isnan(im):
                    row[f"{marker.lower()}_ct_minus_im_{feat}"] = ""
                    row[f"{marker.lower()}_ct_div_im_{feat}"] = ""
                else:
                    row[f"{marker.lower()}_ct_minus_im_{feat}"] = f"{ct - im:.8g}"
                    row[f"{marker.lower()}_ct_div_im_{feat}"] = f"{ct / (im + 1e-6):.8g}"
        model_rows.append(row)

    out_path = out_dir / "features" / "patient_features.csv"
    write_csv(out_path, model_rows)
    logger.info("Saved patient feature table to %s", out_path)
