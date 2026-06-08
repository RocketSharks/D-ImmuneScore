from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import openpyxl

from .csv_utils import write_csv


IMAGE_STATUS_BY_COLOR = {
    "FF92D050": "all_images",
    "FFFFC000": "he_checkpoint_only",
    "FFFFFF00": "tcell_only",
    "FFFF0000": "without_image",
}

MARKER_ALIASES = [
    ("CD45RO", "CD45RO"),
    ("CDRO45", "CD45RO"),
    ("HE_20x", "HE"),
    ("TIM3", "TIM3"),
    ("LAG3", "LAG3"),
    ("LAG1", "LAG3"),
    ("PD1", "PD1"),
    ("CD3", "CD3"),
    ("CD8", "CD8"),
    ("HE", "HE"),
]


def _slug(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("\n", " ")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _fill_rgb(cell: Any) -> str:
    rgb = cell.fill.fgColor.rgb
    return str(rgb) if rgb else ""


def read_clinical(clinical_path: Path) -> list[dict[str, str]]:
    wb = openpyxl.load_workbook(clinical_path, data_only=True)
    ws = wb["CRC ICM v1 Clinical Data"]
    header_values = [ws.cell(1, c).value for c in range(1, 32)]
    headers = [_slug(v) for v in header_values]
    rows: list[dict[str, str]] = []
    for r in range(2, ws.max_row + 1):
        patient_id = _clean(ws.cell(r, 2).value)
        if not patient_id:
            continue
        row = {headers[c - 1]: _clean(ws.cell(r, c).value) for c in range(1, 32)}
        fill = _fill_rgb(ws.cell(r, 2))
        row["patient_id"] = patient_id
        row["excel_image_status"] = IMAGE_STATUS_BY_COLOR.get(fill, "unknown")
        row["excel_fill_rgb"] = fill
        rows.append(row)
    return rows


def parse_image_name(file_name: str) -> tuple[str, str, str]:
    stem = Path(file_name).stem
    marker = "UNKNOWN"
    for alias, normalized in MARKER_ALIASES:
        if alias in stem:
            marker = normalized
            break

    parts = stem.split("_")
    region = "UNKNOWN"
    if "CT" in parts:
        region = "CT"
    elif "IM" in parts:
        region = "IM"
    elif "N" in parts:
        region = "N"
    elif re.search(r"_(0[1-9]|[1-9])$", stem):
        region = "NUMBERED_EXTRA"
    return stem.split("_")[0], marker, region


def scan_images(image_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for patient_dir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        for file_path in sorted(patient_dir.iterdir()):
            if file_path.suffix.lower() != ".jpg":
                continue
            parsed_patient, marker, region = parse_image_name(file_path.name)
            rows.append(
                {
                    "patient_id": patient_dir.name,
                    "parsed_patient_id": parsed_patient,
                    "file_name": file_path.name,
                    "file_path": str(file_path),
                    "marker": marker,
                    "region": region,
                    "is_core_marker": str(marker in {"CD3", "CD8", "CD45RO", "PD1", "LAG3", "TIM3"}),
                    "is_model_region": str(region in {"CT", "IM"}),
                }
            )
    return rows


def build_patient_manifest(
    clinical_rows: list[dict[str, str]],
    image_rows: list[dict[str, str]],
    markers: list[str],
    regions: list[str],
) -> list[dict[str, str]]:
    images_by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in image_rows:
        images_by_patient[row["patient_id"]].append(row)

    out_rows: list[dict[str, str]] = []
    for clinical in clinical_rows:
        patient_id = clinical["patient_id"]
        images = images_by_patient.get(patient_id, [])
        marker_region = Counter((img["marker"], img["region"]) for img in images)
        row = dict(clinical)
        row["has_image_dir"] = str(bool(images))
        row["n_images"] = str(len(images))
        row["n_core_model_images"] = str(
            sum(1 for img in images if img["marker"] in markers and img["region"] in regions)
        )
        row["n_markers"] = str(len({img["marker"] for img in images if img["marker"] in markers}))
        for marker in markers:
            for region in regions:
                key = f"has_{marker.lower()}_{region.lower()}"
                row[key] = str(marker_region[(marker, region)] > 0)
                row[f"n_{marker.lower()}_{region.lower()}"] = str(marker_region[(marker, region)])
        out_rows.append(row)
    return out_rows


def build_manifest(cfg: dict[str, Any], logger: Any) -> None:
    data_root = Path(cfg["data_root"])
    clinical_path = data_root / cfg["clinical_file"]
    image_root = data_root / cfg["image_dir"]
    out_dir = Path(cfg["output_dir"]) / "manifests"

    clinical_rows = read_clinical(clinical_path)
    image_rows = scan_images(image_root)
    patient_rows = build_patient_manifest(clinical_rows, image_rows, cfg["markers"], cfg["regions"])

    write_csv(out_dir / "clinical_patients.csv", clinical_rows)
    write_csv(out_dir / "image_manifest.csv", image_rows)
    write_csv(out_dir / "patient_manifest.csv", patient_rows)

    clinical_ids = {r["patient_id"] for r in clinical_rows}
    image_ids = {r["patient_id"] for r in image_rows}
    status_counts = Counter(r["excel_image_status"] for r in clinical_rows)
    marker_counts = Counter(r["marker"] for r in image_rows)
    region_counts = Counter(r["region"] for r in image_rows)
    qc = {
        "n_clinical_patients": len(clinical_rows),
        "n_image_patients": len(image_ids),
        "n_images": len(image_rows),
        "excel_image_status_counts": dict(status_counts),
        "marker_counts": dict(marker_counts),
        "region_counts": dict(region_counts),
        "clinical_without_image_dir": sorted(clinical_ids - image_ids),
        "image_dir_without_clinical": sorted(image_ids - clinical_ids),
    }
    with open(out_dir / "qc_report.json", "w", encoding="utf-8") as f:
        json.dump(qc, f, ensure_ascii=False, indent=2)

    logger.info("Clinical patients: %d", len(clinical_rows))
    logger.info("Image patients: %d", len(image_ids))
    logger.info("Images: %d", len(image_rows))
    logger.info("Clinical without image dir: %s", qc["clinical_without_image_dir"])
    logger.info("Image dir without clinical: %s", qc["image_dir_without_clinical"])
