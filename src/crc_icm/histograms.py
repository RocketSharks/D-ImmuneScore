from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from .csv_utils import read_csv
from .features import _resize_image


def _dab_channel(image_path: str | Path, max_side: int) -> tuple[torch.Tensor, torch.Tensor]:
    image = Image.open(image_path)
    image = _resize_image(image, max_side)
    w, h = image.size
    rgb_byte = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
    rgb = rgb_byte.reshape(h, w, 3).float() / 255.0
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
    dab = concentrations[:, 2].clamp_min(0.0).reshape(h, w)
    tissue = (od.sum(dim=2) > 0.20) & (rgb.mean(dim=2) < 0.92)
    return dab, tissue


def _histogram(values: torch.Tensor, bins: int, max_value: float) -> torch.Tensor:
    if values.numel() == 0:
        hist = torch.zeros(bins, dtype=torch.float32)
        hist[0] = 1.0
        return hist
    values = values.clamp(0.0, max_value - 1e-6)
    idx = torch.floor(values / max_value * bins).long().clamp(0, bins - 1)
    hist = torch.bincount(idx, minlength=bins).float()
    return hist / hist.sum().clamp_min(1.0)


def build_patient_histograms(cfg: dict[str, Any], logger: Any) -> None:
    out_dir = Path(cfg["output_dir"])
    image_rows = read_csv(out_dir / "manifests" / "image_manifest.csv")
    patient_rows = read_csv(out_dir / "manifests" / "patient_manifest.csv")
    patient_ids = [r["patient_id"] for r in patient_rows if r.get("has_image_dir") == "True"]

    markers = list(cfg["markers"])
    regions = list(cfg["regions"])
    marker_to_i = {m: i for i, m in enumerate(markers)}
    region_to_i = {r: i for i, r in enumerate(regions)}
    patient_to_i = {p: i for i, p in enumerate(patient_ids)}

    bins = int(cfg.get("histogram", {}).get("bins", 64))
    max_value = float(cfg.get("histogram", {}).get("max_value", 2.5))
    max_side = int(cfg.get("histogram", {}).get("max_side", 512))

    hist_sum = torch.zeros(len(patient_ids), len(markers), len(regions), bins)
    tissue_sum = torch.zeros(len(patient_ids), len(markers), len(regions))
    image_count = torch.zeros(len(patient_ids), len(markers), len(regions))
    failures: list[dict[str, str]] = []

    selected = [
        r
        for r in image_rows
        if r["patient_id"] in patient_to_i and r["marker"] in marker_to_i and r["region"] in region_to_i
    ]
    logger.info("Building DAB histograms for %d images", len(selected))
    for idx, row in enumerate(selected, start=1):
        p = patient_to_i[row["patient_id"]]
        m = marker_to_i[row["marker"]]
        r = region_to_i[row["region"]]
        try:
            dab, tissue = _dab_channel(row["file_path"], max_side)
            values = dab[tissue]
            hist_sum[p, m, r] += _histogram(values, bins, max_value)
            tissue_sum[p, m, r] += float(tissue.float().mean().item())
            image_count[p, m, r] += 1.0
        except Exception as exc:  # pragma: no cover
            failures.append({"file_path": row["file_path"], "error": repr(exc)})
        if idx % 100 == 0 or idx == len(selected):
            logger.info("DAB histograms: %d/%d", idx, len(selected))

    denom = image_count.clamp_min(1.0).unsqueeze(-1)
    hist = hist_sum / denom
    mask = image_count > 0
    tissue_fraction = tissue_sum / image_count.clamp_min(1.0)
    centers = (torch.arange(bins).float() + 0.5) / bins * max_value

    payload = {
        "patient_ids": patient_ids,
        "markers": markers,
        "regions": regions,
        "hist": hist,
        "mask": mask.float(),
        "image_count": image_count,
        "tissue_fraction": tissue_fraction,
        "bin_centers": centers,
        "bins": bins,
        "max_value": max_value,
        "failures": failures,
    }
    out_path = out_dir / "features" / "patient_dab_histograms.pt"
    torch.save(payload, out_path)
    logger.info("Saved patient DAB histograms to %s", out_path)
    if failures:
        logger.info("Histogram failures: %d", len(failures))
