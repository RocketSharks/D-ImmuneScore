from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .csv_utils import read_csv, write_csv
from .features import BASE_IMAGE_FEATURES
from .models import LinearRiskModel, binary_metrics, concordance_index, cox_ph_loss


def _num(value: str) -> float:
    try:
        if value in {"", "N/A", "Unknown"}:
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _yes(value: str) -> float:
    value = str(value).strip().lower()
    if value in {"yes", "present", "posetive", "positive"}:
        return 1.0
    if value in {"no", "absent", "negative"}:
        return 0.0
    return math.nan


def _stage_num(value: str) -> float:
    value = str(value)
    if "IV" in value:
        return 4.0
    if "III" in value:
        return 3.0
    if "II" in value:
        return 2.0
    if "I" in value:
        return 1.0
    if "0" in value:
        return 0.0
    return math.nan


def _t_stage_num(value: str) -> float:
    value = str(value).lower()
    if "t4" in value:
        return 4.0
    if "t3" in value:
        return 3.0
    if "t2" in value:
        return 2.0
    if "t1" in value:
        return 1.0
    if "tis" in value:
        return 0.5
    return math.nan


def _n_stage_num(value: str) -> float:
    value = str(value).upper()
    if "N2" in value:
        return 2.0
    if "N1" in value:
        return 1.0
    if "N0" in value:
        return 0.0
    return math.nan


def _m_stage_num(value: str) -> float:
    value = str(value).upper()
    if "M1" in value:
        return 1.0
    if "M0" in value:
        return 0.0
    return math.nan


def _clinical_features(row: dict[str, str]) -> dict[str, float]:
    side = row.get("tumor_side", "")
    sex = row.get("sex", "")
    grade = row.get("histological_grade", "")
    return {
        "clinical_age": _num(row.get("age", "")),
        "clinical_sex_male": 1.0 if sex == "Male" else 0.0 if sex == "Female" else math.nan,
        "clinical_tumor_size": _num(row.get("tumor_size_cm", "")),
        "clinical_side_right": 1.0 if side == "Right" else 0.0 if side else math.nan,
        "clinical_side_left_rectum": 1.0 if side == "Left/Rectum" else 0.0 if side else math.nan,
        "clinical_grade_poor": 1.0 if "Poorly" in grade else 0.0 if grade else math.nan,
        "clinical_t_stage": _t_stage_num(row.get("t_stage", "")),
        "clinical_n_stage": _n_stage_num(row.get("n_stage", "")),
        "clinical_m_stage": _m_stage_num(row.get("m_stage", "")),
        "clinical_tnm_stage": _stage_num(row.get("tnm_stage", "")),
        "clinical_lymph_node": _yes(row.get("lymph_node_involvement", "")),
        "clinical_lvi": _yes(row.get("lvi_lymphovascular_invasion", "")),
        "clinical_perineural": _yes(row.get("perineural_invasion", "")),
        "clinical_margin_involved": 0.0 if "free" in row.get("margine_involvement", "").lower() else 1.0,
        "clinical_budding_high": 1.0 if "High" in row.get("tumor_budding", "") else 0.0,
        "clinical_metastasis": _yes(row.get("metastasis", "")),
        "clinical_tls": _yes(row.get("tls", "")),
        "clinical_tils_tumor": _num(row.get("total_tils_tumor", "")),
        "clinical_tils_normal": _num(row.get("total_tils_normal", "")),
    }


def _immune_features(row: dict[str, str], markers: list[str], regions: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for marker in markers:
        for region in regions:
            prefix = f"{marker.lower()}_{region.lower()}"
            out[f"avail_{prefix}"] = 1.0 if row.get(f"{prefix}_available") == "True" else 0.0
            out[f"count_{prefix}"] = _num(row.get(f"{prefix}_image_count", ""))
            for feat in BASE_IMAGE_FEATURES:
                out[f"{prefix}_{feat}"] = _num(row.get(f"{prefix}_{feat}", ""))
    for marker in markers:
        for feat in BASE_IMAGE_FEATURES:
            out[f"{marker.lower()}_ct_minus_im_{feat}"] = _num(row.get(f"{marker.lower()}_ct_minus_im_{feat}", ""))
            out[f"{marker.lower()}_ct_div_im_{feat}"] = _num(row.get(f"{marker.lower()}_ct_div_im_{feat}", ""))
    return out


def _score_features(row: dict[str, str]) -> dict[str, float]:
    keys = {
        "score_cd3_ct": "cd3_ct_dab_positive_fraction",
        "score_cd3_im": "cd3_im_dab_positive_fraction",
        "score_cd8_ct": "cd8_ct_dab_positive_fraction",
        "score_cd8_im": "cd8_im_dab_positive_fraction",
        "score_cd45ro_ct": "cd45ro_ct_dab_positive_fraction",
        "score_cd45ro_im": "cd45ro_im_dab_positive_fraction",
        "score_pd1_ct": "pd1_ct_dab_positive_fraction",
        "score_pd1_im": "pd1_im_dab_positive_fraction",
        "score_lag3_ct": "lag3_ct_dab_positive_fraction",
        "score_lag3_im": "lag3_im_dab_positive_fraction",
        "score_tim3_ct": "tim3_ct_dab_positive_fraction",
        "score_tim3_im": "tim3_im_dab_positive_fraction",
    }
    out = {name: _num(row.get(source, "")) for name, source in keys.items()}
    out["score_cd8_ct_minus_im"] = _num(row.get("cd8_ct_minus_im_dab_positive_fraction", ""))
    out["score_tim3_ct_minus_im"] = _num(row.get("tim3_ct_minus_im_dab_positive_fraction", ""))
    return out


def _nanmean(row: dict[str, Any], keys: list[str]) -> float:
    values = [float(row[k]) for k in keys if k in row and not math.isnan(float(row[k]))]
    return sum(values) / len(values) if values else math.nan


def _bio_features(row: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for region in ["ct", "im"]:
        out[f"bio_cytotoxic_{region}"] = _nanmean(row, [f"score_cd3_{region}", f"score_cd8_{region}"])
        out[f"bio_memory_{region}"] = _nanmean(row, [f"score_cd45ro_{region}"])
        out[f"bio_checkpoint_{region}"] = _nanmean(row, [f"score_pd1_{region}", f"score_lag3_{region}", f"score_tim3_{region}"])
        checkpoint = out[f"bio_checkpoint_{region}"]
        cytotoxic = out[f"bio_cytotoxic_{region}"]
        out[f"bio_exhaustion_{region}"] = checkpoint - cytotoxic if not math.isnan(checkpoint) and not math.isnan(cytotoxic) else math.nan
    out["bio_immunoscore_like"] = _nanmean(row, ["score_cd3_ct", "score_cd3_im", "score_cd8_ct", "score_cd8_im"])
    out["bio_checkpoint_mean"] = _nanmean(row, ["bio_checkpoint_ct", "bio_checkpoint_im"])
    out["bio_exhaustion_mean"] = _nanmean(row, ["bio_exhaustion_ct", "bio_exhaustion_im"])
    for stem in ["cytotoxic", "memory", "checkpoint", "exhaustion"]:
        ct = out.get(f"bio_{stem}_ct", math.nan)
        im = out.get(f"bio_{stem}_im", math.nan)
        out[f"bio_{stem}_ct_minus_im"] = ct - im if not math.isnan(ct) and not math.isnan(im) else math.nan

    left = row.get("clinical_side_left_rectum", math.nan)
    right = row.get("clinical_side_right", math.nan)
    for key in ["bio_checkpoint_ct", "bio_checkpoint_im", "bio_exhaustion_ct", "bio_exhaustion_im", "score_tim3_ct", "score_pd1_im"]:
        value = row.get(key, math.nan)
        out[f"bio_left_x_{key}"] = value * left if not math.isnan(value) and not math.isnan(left) else math.nan
        out[f"bio_right_x_{key}"] = value * right if not math.isnan(value) and not math.isnan(right) else math.nan
    return out


def _outcomes(row: dict[str, str]) -> dict[str, float]:
    recurrence = row.get("recurrence", "")
    rec_event = 1.0 if recurrence == "Yes" else 0.0 if recurrence == "No" else math.nan
    survival_status = row.get("survival_status", "")
    os_event = 1.0 if survival_status == "Dead" else 0.0 if survival_status == "Alive" else math.nan
    return {
        "os_time": max(_num(row.get("survival_days", "")), 1.0),
        "os_event": os_event,
        "dfs_time": max(_num(row.get("disease_free_survival_days", "")), 1.0),
        "recurrence_event": rec_event,
    }


def _build_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows = read_csv(Path(cfg["output_dir"]) / "features" / "patient_features.csv")
    built: list[dict[str, Any]] = []
    for row in rows:
        data: dict[str, Any] = {"patient_id": row["patient_id"]}
        data.update(_outcomes(row))
        data.update(_clinical_features(row))
        data.update(_score_features(row))
        data.update(_immune_features(row, cfg["markers"], cfg["regions"]))
        data.update(_bio_features(data))
        data["has_any_model_image"] = 1.0 if _num(row.get("n_core_model_images", "")) > 0 else 0.0
        built.append(data)
    return built


def _feature_sets(columns: list[str]) -> dict[str, list[str]]:
    clinical = [c for c in columns if c.startswith("clinical_")]
    score = [c for c in columns if c.startswith("score_")]
    bio = [c for c in columns if c.startswith("bio_")]
    compact_suffixes = ("_dab_positive_fraction", "_dab_mean", "_dab_p90", "_dab_pos_tile_std")
    compact_prefixes = ("cd3_", "cd8_", "cd45ro_", "pd1_", "lag3_", "tim3_")
    compact = [
        c
        for c in columns
        if c.startswith(compact_prefixes)
        and c.endswith(compact_suffixes)
        and "div_im" not in c
        and "hematoxylin" not in c
        and "tissue_fraction" not in c
    ]
    immune = [
        c
        for c in columns
        if c.startswith(("avail_", "count_", "cd3_", "cd8_", "cd45ro_", "pd1_", "lag3_", "tim3_"))
    ]
    return {
        "clinical_only": clinical,
        "bio_score_only": bio + score,
        "immune_compact": bio + score + compact,
        "immune_clinical_compact": clinical + bio + score + compact,
        "immune_full": bio + score + immune,
        "immune_clinical_full": clinical + bio + score + immune,
    }


def _make_folds(labels: list[int], k: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    buckets: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        buckets[int(label)].append(idx)
    folds = [[] for _ in range(k)]
    for _, indices in buckets.items():
        rng.shuffle(indices)
        for i, idx in enumerate(indices):
            folds[i % k].append(idx)
    for fold in folds:
        fold.sort()
    return folds


def _matrix(rows: list[dict[str, Any]], features: list[str]) -> torch.Tensor:
    vals = []
    for row in rows:
        vals.append([float(row.get(f, math.nan)) for f in features])
    return torch.tensor(vals, dtype=torch.float32)


def _standardize(train_x: torch.Tensor, test_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    finite = torch.isfinite(train_x)
    sums = torch.where(finite, train_x, torch.zeros_like(train_x)).sum(dim=0)
    counts = finite.sum(dim=0).clamp_min(1)
    mean = sums / counts
    centered = torch.where(finite, train_x - mean, torch.zeros_like(train_x))
    std = torch.sqrt((centered.pow(2).sum(dim=0) / counts).clamp_min(1e-6))
    train = torch.where(torch.isfinite(train_x), train_x, mean)
    test = torch.where(torch.isfinite(test_x), test_x, mean)
    return (train - mean) / std, (test - mean) / std


def _train_survival(
    train_x: torch.Tensor,
    train_time: torch.Tensor,
    train_event: torch.Tensor,
    test_x: torch.Tensor,
    cfg: dict[str, Any],
) -> torch.Tensor:
    model = LinearRiskModel(train_x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for _ in range(cfg["epochs"]):
        opt.zero_grad()
        risk = model(train_x)
        l1 = sum(p.abs().sum() for p in model.parameters())
        loss = cox_ph_loss(risk, train_time, train_event) + cfg["l1_lambda"] * l1
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(test_x)


def _train_binary(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    cfg: dict[str, Any],
) -> torch.Tensor:
    model = LinearRiskModel(train_x.shape[1])
    pos = train_y.sum().clamp_min(1.0)
    neg = (1.0 - train_y).sum().clamp_min(1.0)
    pos_weight = neg / pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    for _ in range(cfg["epochs"]):
        opt.zero_grad()
        logits = model(train_x)
        l1 = sum(p.abs().sum() for p in model.parameters())
        loss = loss_fn(logits, train_y) + cfg["l1_lambda"] * l1
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(test_x)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    x = torch.tensor(values, dtype=torch.float32)
    return float(x.mean().item()), float(x.std(unbiased=False).item())


def run_experiment(cfg: dict[str, Any], logger: Any) -> None:
    exp_cfg = cfg["experiment"]
    rows = _build_rows(cfg)
    all_columns = sorted({k for row in rows for k in row if k not in {"patient_id"}})
    feature_sets = _feature_sets(all_columns)
    out_dir = Path(cfg["output_dir"]) / "results"

    model_table = []
    for row in rows:
        out = {"patient_id": row["patient_id"]}
        for key, value in row.items():
            if key != "patient_id":
                out[key] = "" if isinstance(value, float) and math.isnan(value) else value
        model_table.append(out)
    write_csv(out_dir / "model_input_table.csv", model_table)

    summary_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for task in ["os_survival", "recurrence_binary"]:
        if task == "os_survival":
            eligible = [
                row
                for row in rows
                if row["has_any_model_image"] == 1.0
                and not math.isnan(row["os_time"])
                and not math.isnan(row["os_event"])
            ]
            labels = [int(row["os_event"]) for row in eligible]
            logger.info("Task %s eligible=%d events=%s", task, len(eligible), dict(Counter(labels)))
        else:
            eligible = [
                row
                for row in rows
                if row["has_any_model_image"] == 1.0 and not math.isnan(row["recurrence_event"])
            ]
            labels = [int(row["recurrence_event"]) for row in eligible]
            logger.info("Task %s eligible=%d events=%s", task, len(eligible), dict(Counter(labels)))

        folds = _make_folds(labels, int(exp_cfg["folds"]), int(cfg["seed"]))
        for set_name, features in feature_sets.items():
            if not features:
                continue
            fold_metrics: list[float] = []
            for fold_id, test_idx in enumerate(folds, start=1):
                train_idx = [i for i in range(len(eligible)) if i not in set(test_idx)]
                if len(train_idx) < int(exp_cfg["min_train_size"]) or not test_idx:
                    continue
                train_rows = [eligible[i] for i in train_idx]
                test_rows = [eligible[i] for i in test_idx]
                train_x = _matrix(train_rows, features)
                test_x = _matrix(test_rows, features)
                train_x, test_x = _standardize(train_x, test_x)

                if task == "os_survival":
                    train_time = torch.tensor([r["os_time"] for r in train_rows], dtype=torch.float32)
                    train_event = torch.tensor([r["os_event"] for r in train_rows], dtype=torch.float32)
                    test_time = torch.tensor([r["os_time"] for r in test_rows], dtype=torch.float32)
                    test_event = torch.tensor([r["os_event"] for r in test_rows], dtype=torch.float32)
                    risk = _train_survival(train_x, train_time, train_event, test_x, exp_cfg)
                    metric = concordance_index(test_time, test_event, risk)
                    fold_metrics.append(metric)
                    for row, pred in zip(test_rows, risk.tolist()):
                        prediction_rows.append(
                            {
                                "task": task,
                                "feature_set": set_name,
                                "fold": fold_id,
                                "patient_id": row["patient_id"],
                                "target_time": row["os_time"],
                                "target_event": row["os_event"],
                                "prediction": pred,
                            }
                        )
                else:
                    train_y = torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32)
                    test_y = torch.tensor([r["recurrence_event"] for r in test_rows], dtype=torch.float32)
                    logits = _train_binary(train_x, train_y, test_x, exp_cfg)
                    metrics = binary_metrics(test_y, logits)
                    metric = metrics["auc"]
                    fold_metrics.append(metric)
                    for row, pred in zip(test_rows, logits.tolist()):
                        prediction_rows.append(
                            {
                                "task": task,
                                "feature_set": set_name,
                                "fold": fold_id,
                                "patient_id": row["patient_id"],
                                "target_event": row["recurrence_event"],
                                "prediction": pred,
                            }
                        )

            mean, std = _mean_std(fold_metrics)
            metric_name = "c_index" if task == "os_survival" else "auc"
            summary_rows.append(
                {
                    "task": task,
                    "feature_set": set_name,
                    "n_patients": len(eligible),
                    "n_features": len(features),
                    "metric": metric_name,
                    "mean": f"{mean:.4f}",
                    "std": f"{std:.4f}",
                    "fold_values": json.dumps([round(v, 4) for v in fold_metrics]),
                }
            )
            logger.info("%s | %s | %s %.4f +/- %.4f", task, set_name, metric_name, mean, std)

    write_csv(out_dir / "cv_summary.csv", summary_rows)
    write_csv(out_dir / "fold_predictions.csv", prediction_rows)
    logger.info("Saved CV summary to %s", out_dir / "cv_summary.csv")
