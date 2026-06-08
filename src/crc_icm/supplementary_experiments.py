from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from .advanced_validation import (
    _advanced_cfg,
    _auc,
    _brier,
    _ece,
    _fit_platt,
    _hist_batch,
    _mean_std,
    _score,
    _selected_grid,
    _subset_rows,
    _train_linear_binary,
    _train_linear_survival,
)
from .config import ensure_dirs
from .csv_utils import read_csv, write_csv
from .end_to_end import _train_one
from .experiment import _feature_sets, _make_folds, _standardize
from .validation_suite import _load_validation_rows


CLINICAL_CORE_FEATURES = [
    "clinical_age",
    "clinical_sex_male",
    "clinical_side_right",
    "clinical_side_left_rectum",
    "clinical_tumor_size",
    "clinical_t_stage",
    "clinical_n_stage",
    "clinical_m_stage",
    "clinical_tnm_stage",
    "clinical_lymph_node",
    "clinical_metastasis",
    "clinical_grade_poor",
    "clinical_lvi",
    "clinical_perineural",
    "clinical_margin_involved",
    "clinical_budding_high",
]

FUSION_CLINICAL = "Clinical-Core"
FUSION_FIXED = "Clinical-Core + Fixed-Image"
FUSION_FULL = "Clinical-Core + D-ImmuneScore-Full"
FUSION_CT = "Clinical-Core + D-ImmuneScore-CT-Fusion"
FUSION_IM = "Clinical-Core + D-ImmuneScore-IM-Fusion"
FUSION_BEST = "Clinical-Core + D-ImmuneScore-BestRegion-Fusion"

FUSION_MODEL_ORDER = [
    FUSION_CLINICAL,
    FUSION_FIXED,
    FUSION_FULL,
    FUSION_CT,
    FUSION_IM,
    FUSION_BEST,
]


def _clinical_full_features(rows: list[dict[str, Any]]) -> list[str]:
    return sorted({k for row in rows for k in row if k.startswith("clinical_")})


def _clinical_tnm_features(rows: list[dict[str, Any]]) -> list[str]:
    wanted = ["clinical_t_stage", "clinical_n_stage", "clinical_m_stage", "clinical_tnm_stage"]
    available = _clinical_full_features(rows)
    return [x for x in wanted if x in available]


def _matrix(rows: list[dict[str, Any]], features: list[str]) -> torch.Tensor:
    return torch.tensor([[float(row.get(feat, math.nan)) for feat in features] for row in rows], dtype=torch.float32)


def _availability_matrix(rows: list[dict[str, Any]], payload: dict[str, Any]) -> torch.Tensor:
    ids = [int(row["hist_index"]) for row in rows]
    return payload["mask"][ids].flatten(start_dim=1).float()


def _availability_feature_names(payload: dict[str, Any]) -> list[str]:
    return [f"avail_{m}_{r}" for m in payload["markers"] for r in payload["regions"]]


def _linear_grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    unique: dict[tuple[float, float, float, int], dict[str, Any]] = {}
    for i, params in enumerate(_selected_grid(cfg)):
        row = {
            "lr": float(params["lr"]),
            "weight_decay": float(params["weight_decay"]),
            "l1_lambda": float(params["l1_lambda"]),
            "epochs": int(params["epochs"]),
            "_grid_id": i,
        }
        key = (row["lr"], row["weight_decay"], row["l1_lambda"], row["epochs"])
        unique.setdefault(key, row)
    return list(unique.values())


def _params_for_output(params: dict[str, Any]) -> dict[str, Any]:
    return {k: params[k] for k in ["lr", "weight_decay", "l1_lambda", "epochs"] if k in params}


def _fit_predict_linear(
    model: str,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    payload: dict[str, Any],
    params: dict[str, Any],
    task: str,
    fit_seed: int | None = None,
) -> list[float]:
    if fit_seed is not None:
        torch.manual_seed(int(fit_seed))
    if model == "clinical_core":
        train_x = _matrix(train_rows, CLINICAL_CORE_FEATURES)
        test_x = _matrix(test_rows, CLINICAL_CORE_FEATURES)
    elif model == "availability_only":
        train_x = _availability_matrix(train_rows, payload)
        test_x = _availability_matrix(test_rows, payload)
    else:
        raise ValueError(f"Unknown supplementary model: {model}")
    train_x, test_x = _standardize(train_x, test_x)
    if task == "dfs_survival":
        pred = _train_linear_survival(
            train_x,
            torch.tensor([r["dfs_time"] for r in train_rows], dtype=torch.float32),
            torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32),
            test_x,
            params,
        )
    else:
        pred = _train_linear_binary(
            train_x,
            torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32),
            test_x,
            params,
        )
    return [float(x) for x in pred.tolist()]


def _inner_score(
    model: str,
    train_rows: list[dict[str, Any]],
    payload: dict[str, Any],
    params: dict[str, Any],
    task: str,
    inner_folds: int,
    seed: int,
) -> tuple[float, list[float]]:
    labels = [int(row["recurrence_event"]) for row in train_rows]
    folds = _make_folds(labels, inner_folds, seed)
    scores: list[float] = []
    grid_id = int(params.get("_grid_id", 0))
    for fold_id, val_idx in enumerate(folds, start=1):
        fit_idx = [i for i in range(len(train_rows)) if i not in set(val_idx)]
        fit_rows = [train_rows[i] for i in fit_idx]
        val_rows = [train_rows[i] for i in val_idx]
        pred = _fit_predict_linear(model, fit_rows, val_rows, payload, params, task, fit_seed=seed + fold_id * 1009 + grid_id * 37)
        scores.append(_score(task, val_rows, pred))
    return _mean_std(scores)[0], scores


def _run_model_nested(
    cfg: dict[str, Any],
    model: str,
    subsets: list[str],
    task: str,
    seeds: list[int],
    logger: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows, payload, _ = _load_validation_rows(cfg)
    adv = _advanced_cfg(cfg)
    outer_folds = int(adv.get("outer_folds", 5))
    inner_folds = int(adv.get("inner_folds", 3))
    grid = _linear_grid(cfg)
    summaries: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for subset in subsets:
        for seed in seeds:
            eligible = _subset_rows(rows, subset, task)
            labels = [int(row["recurrence_event"]) for row in eligible]
            folds = _make_folds(labels, outer_folds, seed)
            fold_scores: list[float] = []
            logger.info("Supplementary %s task=%s subset=%s seed=%d n=%d events=%s", model, task, subset, seed, len(eligible), dict(Counter(labels)))
            for outer_fold, test_idx in enumerate(folds, start=1):
                train_idx = [i for i in range(len(eligible)) if i not in set(test_idx)]
                train_rows = [eligible[i] for i in train_idx]
                test_rows = [eligible[i] for i in test_idx]
                best_score = -1.0
                best_params = grid[0]
                best_param_id = 0
                best_inner: list[float] = []
                for param_id, params in enumerate(grid):
                    inner_score, inner_values = _inner_score(
                        model,
                        train_rows,
                        payload,
                        params,
                        task,
                        inner_folds,
                        seed + outer_fold * 137,
                    )
                    if inner_score > best_score:
                        best_score = inner_score
                        best_params = params
                        best_param_id = param_id
                        best_inner = inner_values
                pred = _fit_predict_linear(model, train_rows, test_rows, payload, best_params, task, fit_seed=seed + outer_fold * 2003 + int(best_params.get("_grid_id", 0)) * 37)
                outer_score = _score(task, test_rows, pred)
                fold_scores.append(outer_score)
                selected.append(
                    {
                        "task": task,
                        "subset": subset,
                        "seed": seed,
                        "model": model,
                        "outer_fold": outer_fold,
                        "outer_metric": f"{outer_score:.6f}",
                        "inner_metric": f"{best_score:.6f}",
                        "inner_values": json.dumps([round(x, 6) for x in best_inner]),
                        "best_param_id": best_param_id,
                        "best_params": json.dumps(_params_for_output(best_params)),
                    }
                )
                for row, value in zip(test_rows, pred):
                    out = {
                        "task": task,
                        "subset": subset,
                        "seed": seed,
                        "model": model,
                        "outer_fold": outer_fold,
                        "patient_id": row["patient_id"],
                        "prediction": f"{value:.8g}",
                        "target_event": int(row["recurrence_event"]),
                        "tnm_stage": row.get("tnm_stage_raw", ""),
                        "tumor_side": row.get("tumor_side", ""),
                        "excel_image_status": row.get("excel_image_status", ""),
                    }
                    if task == "dfs_survival":
                        out["target_time"] = f"{row['dfs_time']:.8g}"
                    else:
                        out["probability"] = f"{torch.sigmoid(torch.tensor(value)).item():.8g}"
                    predictions.append(out)
                logger.info("Supplementary %s %s %s seed %d fold %d metric %.4f", model, task, subset, seed, outer_fold, outer_score)
            mean, std = _mean_std(fold_scores)
            summaries.append(
                {
                    "task": task,
                    "subset": subset,
                    "seed": seed,
                    "model": model,
                    "n_patients": len(eligible),
                    "n_events": int(sum(labels)),
                    "outer_folds": outer_folds,
                    "inner_folds": inner_folds,
                    "metric": "c_index" if task == "dfs_survival" else "auc",
                    "mean": f"{mean:.6f}",
                    "std": f"{std:.6f}",
                    "fold_values": json.dumps([round(x, 6) for x in fold_scores]),
                }
            )
    return summaries, predictions, selected


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    meta: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["task"], row["subset"], row["model"], row["metric"])
        grouped[key].append(float(row["mean"]))
        meta[key] = row
    out: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        mean, std = _mean_std(values)
        row = meta[key]
        out.append(
            {
                "task": key[0],
                "subset": key[1],
                "model": key[2],
                "metric": key[3],
                "n_seed_runs": len(values),
                "mean_of_seed_means": f"{mean:.6f}",
                "std_of_seed_means": f"{std:.6f}",
                "seed_values": json.dumps([round(v, 6) for v in values]),
                "n_patients": row["n_patients"],
                "n_events": row["n_events"],
            }
        )
    return out


def _prediction_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (str(row["subset"]), str(row["seed"]), str(row["outer_fold"]), str(row["patient_id"]))


def _paired_stats(y: list[int], a: list[float], b: list[float], seed: int, n_boot: int, n_perm: int) -> dict[str, float]:
    observed = _auc(y, a) - _auc(y, b)
    rng = random.Random(seed)
    boot: list[float] = []
    n = len(y)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yy = [y[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        boot.append(_auc(yy, [a[i] for i in idx]) - _auc(yy, [b[i] for i in idx]))
    boot.sort()
    lo = boot[int(0.025 * (len(boot) - 1))] if boot else math.nan
    hi = boot[int(0.975 * (len(boot) - 1))] if boot else math.nan
    extreme = 0
    for _ in range(n_perm):
        aa = list(a)
        bb = list(b)
        for i in range(n):
            if rng.random() < 0.5:
                aa[i], bb[i] = bb[i], aa[i]
        delta = _auc(y, aa) - _auc(y, bb)
        if abs(delta) >= abs(observed):
            extreme += 1
    return {
        "auc_a": _auc(y, a),
        "auc_b": _auc(y, b),
        "auc_diff_a_minus_b": observed,
        "bootstrap_ci_low": lo,
        "bootstrap_ci_high": hi,
        "permutation_p": (extreme + 1) / (n_perm + 1),
    }


def _load_prediction_sources(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in ["advanced_repeated_cv_predictions.csv", "advanced_ablation_predictions.csv"]:
        path = out_dir / name
        if path.exists():
            rows.extend(read_csv(path))
    return rows


def _paired_comparisons(
    out_dir: Path,
    new_predictions: list[dict[str, Any]],
    new_model: str,
    comparators: list[str],
    output_name: str,
    stats_seed: int,
    n_boot: int,
    n_perm: int,
) -> list[dict[str, Any]]:
    source_rows = [r for r in _load_prediction_sources(out_dir) if r.get("task") == "recurrence_binary"]
    source_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        source_by_model[row["model"]].append(row)
    new_by_key = {_prediction_key(r): r for r in new_predictions if r.get("task") == "recurrence_binary"}
    out: list[dict[str, Any]] = []
    for comparator in comparators:
        comp_by_key = {_prediction_key(r): r for r in source_by_model.get(comparator, [])}
        grouped: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for key, row in new_by_key.items():
            if key in comp_by_key:
                grouped[(key[0], key[1])].append((row, comp_by_key[key]))
        for (subset, seed), pairs in sorted(grouped.items()):
            if len(pairs) < 10:
                continue
            y = [int(float(a["target_event"])) for a, _ in pairs]
            if len(set(y)) < 2:
                continue
            a_scores = [float(a["prediction"]) for a, _ in pairs]
            b_scores = [float(b["prediction"]) for _, b in pairs]
            stats = _paired_stats(y, a_scores, b_scores, stats_seed + int(seed), n_boot, n_perm)
            out.append(
                {
                    "task": "recurrence_binary",
                    "subset": subset,
                    "seed": seed,
                    "model_a": new_model,
                    "model_b": comparator,
                    "n_pairs": len(pairs),
                    "n_events": int(sum(y)),
                    **{k: f"{v:.6f}" for k, v in stats.items()},
                }
            )
    write_csv(out_dir / output_name, out)
    return out


def _calibration_for_model(
    cfg: dict[str, Any],
    model: str,
    subsets: list[str],
    logger: Any,
) -> list[dict[str, Any]]:
    rows, payload, _ = _load_validation_rows(cfg)
    adv = _advanced_cfg(cfg)
    outer_folds = int(adv.get("outer_folds", 5))
    inner_folds = int(adv.get("inner_folds", 3))
    grid = _linear_grid(cfg)
    seed = int(adv.get("calibration_seed", cfg["seed"]))
    pred_rows: list[dict[str, Any]] = []
    for subset in subsets:
        eligible = _subset_rows(rows, subset, "recurrence_binary")
        labels = [int(r["recurrence_event"]) for r in eligible]
        folds = _make_folds(labels, outer_folds, seed)
        for outer_fold, test_idx in enumerate(folds, start=1):
            train_idx = [i for i in range(len(eligible)) if i not in set(test_idx)]
            train_rows = [eligible[i] for i in train_idx]
            test_rows = [eligible[i] for i in test_idx]
            best_score = -1.0
            best_params = grid[0]
            for params in grid:
                inner_score, _ = _inner_score(model, train_rows, payload, params, "recurrence_binary", inner_folds, seed + outer_fold * 173)
                if inner_score > best_score:
                    best_score = inner_score
                    best_params = params
            cal_scores: list[float] = []
            cal_y: list[float] = []
            inner_labels = [int(r["recurrence_event"]) for r in train_rows]
            inner_split = _make_folds(inner_labels, inner_folds, seed + outer_fold * 191)
            for val_idx in inner_split:
                fit_idx = [i for i in range(len(train_rows)) if i not in set(val_idx)]
                fit_rows = [train_rows[i] for i in fit_idx]
                val_rows = [train_rows[i] for i in val_idx]
                pred = _fit_predict_linear(model, fit_rows, val_rows, payload, best_params, "recurrence_binary", fit_seed=seed + outer_fold * 211 + len(cal_scores) * 17 + int(best_params.get("_grid_id", 0)) * 37)
                cal_scores.extend(pred)
                cal_y.extend([r["recurrence_event"] for r in val_rows])
            a, b = _fit_platt(cal_scores, cal_y)
            raw_pred = _fit_predict_linear(model, train_rows, test_rows, payload, best_params, "recurrence_binary", fit_seed=seed + outer_fold * 3001 + int(best_params.get("_grid_id", 0)) * 37)
            for row, raw in zip(test_rows, raw_pred):
                calibrated = a * raw + b
                pred_rows.append(
                    {
                        "model": model,
                        "subset": subset,
                        "outer_fold": outer_fold,
                        "patient_id": row["patient_id"],
                        "target": int(row["recurrence_event"]),
                        "raw_logit": f"{raw:.8g}",
                        "raw_probability": f"{torch.sigmoid(torch.tensor(raw)).item():.8g}",
                        "calibrated_logit": f"{calibrated:.8g}",
                        "calibrated_probability": f"{torch.sigmoid(torch.tensor(calibrated)).item():.8g}",
                        "platt_a": f"{a:.8g}",
                        "platt_b": f"{b:.8g}",
                    }
                )
            logger.info("Supplementary calibration %s %s fold %d inner %.4f", model, subset, outer_fold, best_score)
    return pred_rows


def _calibration_metrics(pred_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in pred_rows:
        grouped[(row["subset"], row["model"])].append(row)
    out: list[dict[str, Any]] = []
    for (subset, model), rows in sorted(grouped.items()):
        y = [float(r["target"]) for r in rows]
        for variant, prob_key, score_key in [
            ("raw", "raw_probability", "raw_logit"),
            ("platt", "calibrated_probability", "calibrated_logit"),
        ]:
            prob = [float(r[prob_key]) for r in rows]
            score = [float(r[score_key]) for r in rows]
            out.append(
                {
                    "task": "recurrence_binary",
                    "subset": subset,
                    "model": model,
                    "variant": variant,
                    "n": len(rows),
                    "events": int(sum(y)),
                    "auc": f"{_auc(y, score):.6f}",
                    "brier": f"{_brier(y, prob):.6f}",
                    "ece_10": f"{_ece(y, prob):.6f}",
                    "mean_predicted_risk": f"{sum(prob) / len(prob):.6f}",
                    "observed_event_rate": f"{sum(y) / len(y):.6f}",
                }
            )
    return out



def _fusion_grid(cfg: dict[str, Any], model: str) -> list[dict[str, Any]]:
    if model in {FUSION_CLINICAL, FUSION_FIXED}:
        return _linear_grid(cfg)
    out: list[dict[str, Any]] = []
    for i, params in enumerate(_selected_grid(cfg)):
        row = dict(params)
        row["_grid_id"] = i
        out.append(row)
    return out


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if not str(k).startswith("_")}


def _fixed_image_core_features(fixed_rows: dict[str, dict[str, Any]]) -> list[str]:
    fixed_columns = sorted({k for row in fixed_rows.values() for k in row if k != "patient_id"})
    image_features = _feature_sets(fixed_columns)["immune_compact"]
    seen = set()
    out: list[str] = []
    for feature in CLINICAL_CORE_FEATURES + image_features:
        if feature not in seen:
            seen.add(feature)
            out.append(feature)
    return out


def _fusion_value(row: dict[str, Any], fixed_row: dict[str, Any], feature: str) -> float:
    value = fixed_row.get(feature, row.get(feature, math.nan))
    try:
        if value in {"", "N/A", "Unknown", None}:
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _fusion_fixed_matrix(
    rows: list[dict[str, Any]],
    fixed_rows: dict[str, dict[str, Any]],
    features: list[str],
) -> torch.Tensor:
    vals: list[list[float]] = []
    for row in rows:
        fixed_row = fixed_rows[row["patient_id"]]
        vals.append([_fusion_value(row, fixed_row, feature) for feature in features])
    return torch.tensor(vals, dtype=torch.float32)


def _fusion_region_for_model(model: str) -> list[str] | None:
    if model == FUSION_CT:
        return ["CT"]
    if model == FUSION_IM:
        return ["IM"]
    return None


def _fusion_region_label(model: str) -> str:
    if model == FUSION_CT:
        return "CT"
    if model == FUSION_IM:
        return "IM"
    if model == FUSION_FULL:
        return "CT+IM"
    return ""


def _fit_predict_fusion(
    model: str,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    params: dict[str, Any],
    task: str,
    fit_seed: int | None = None,
) -> tuple[list[float], dict[str, Any]]:
    if fit_seed is not None:
        torch.manual_seed(int(fit_seed))

    if model in {FUSION_CLINICAL, FUSION_FIXED}:
        if model == FUSION_CLINICAL:
            train_x = _matrix(train_rows, CLINICAL_CORE_FEATURES)
            test_x = _matrix(test_rows, CLINICAL_CORE_FEATURES)
        else:
            features = _fixed_image_core_features(fixed_rows)
            train_x = _fusion_fixed_matrix(train_rows, fixed_rows, features)
            test_x = _fusion_fixed_matrix(test_rows, fixed_rows, features)
        train_x, test_x = _standardize(train_x, test_x)
        if task == "dfs_survival":
            pred = _train_linear_survival(
                train_x,
                torch.tensor([r["dfs_time"] for r in train_rows], dtype=torch.float32),
                torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32),
                test_x,
                params,
            )
        else:
            pred = _train_linear_binary(
                train_x,
                torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32),
                test_x,
                params,
            )
        return [float(x) for x in pred.tolist()], {}

    spec = {"regions": _fusion_region_for_model(model)}
    train_hist, train_mask, markers, regions, centers = _hist_batch(spec, train_rows, payload)
    test_hist, test_mask, _, _, _ = _hist_batch(spec, test_rows, payload)
    train: dict[str, torch.Tensor] = {"hist": train_hist, "mask": train_mask}
    test: dict[str, torch.Tensor] = {"hist": test_hist, "mask": test_mask}
    train_c = _matrix(train_rows, CLINICAL_CORE_FEATURES)
    test_c = _matrix(test_rows, CLINICAL_CORE_FEATURES)
    train["clinical"], test["clinical"] = _standardize(train_c, test_c)
    train["event"] = torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32)
    test["event"] = torch.tensor([r["recurrence_event"] for r in test_rows], dtype=torch.float32)
    train_task = "recurrence_binary"
    if task == "dfs_survival":
        train_task = "os_survival"
        train["time"] = torch.tensor([r["dfs_time"] for r in train_rows], dtype=torch.float32)
        test["time"] = torch.tensor([r["dfs_time"] for r in test_rows], dtype=torch.float32)
    pred, export = _train_one(train_task, train, test, markers, regions, centers, len(CLINICAL_CORE_FEATURES), params)
    return [float(x) for x in pred.tolist()], export


def _fusion_inner_score(
    model: str,
    train_rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    params: dict[str, Any],
    task: str,
    inner_folds: int,
    seed: int,
) -> tuple[float, list[float]]:
    labels = [int(row["recurrence_event"]) for row in train_rows]
    folds = _make_folds(labels, inner_folds, seed)
    scores: list[float] = []
    grid_id = int(params.get("_grid_id", 0))
    for fold_id, val_idx in enumerate(folds, start=1):
        fit_idx = [i for i in range(len(train_rows)) if i not in set(val_idx)]
        fit_rows = [train_rows[i] for i in fit_idx]
        val_rows = [train_rows[i] for i in val_idx]
        pred, _ = _fit_predict_fusion(
            model,
            fit_rows,
            val_rows,
            payload,
            fixed_rows,
            params,
            task,
            fit_seed=seed + fold_id * 1009 + grid_id * 37,
        )
        scores.append(_score(task, val_rows, pred))
    return _mean_std(scores)[0], scores


def _prediction_rows_for_fusion(
    task: str,
    subset: str,
    seed: int,
    model: str,
    outer_fold: int,
    test_rows: list[dict[str, Any]],
    pred: list[float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row, value in zip(test_rows, pred):
        item = {
            "task": task,
            "subset": subset,
            "seed": seed,
            "model": model,
            "outer_fold": outer_fold,
            "patient_id": row["patient_id"],
            "prediction": f"{value:.8g}",
            "target_event": int(row["recurrence_event"]),
            "tnm_stage": row.get("tnm_stage_raw", ""),
            "tumor_side": row.get("tumor_side", ""),
            "excel_image_status": row.get("excel_image_status", ""),
        }
        if task == "dfs_survival":
            item["target_time"] = "{:.8g}".format(row["dfs_time"])
        else:
            item["probability"] = f"{torch.sigmoid(torch.tensor(value)).item():.8g}"
        out.append(item)
    return out


def _run_fusion_cohort(
    cfg: dict[str, Any],
    rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    task: str,
    subset: str,
    seed: int,
    logger: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    adv = _advanced_cfg(cfg)
    outer_folds = int(adv.get("outer_folds", 5))
    inner_folds = int(adv.get("inner_folds", 3))
    eligible = _subset_rows(rows, subset, task)
    patient_ids = [row["patient_id"] for row in eligible]
    if len(patient_ids) != len(set(patient_ids)):
        raise ValueError("Fusion suite requires one row per patient before splitting.")
    labels = [int(row["recurrence_event"]) for row in eligible]
    folds = _make_folds(labels, outer_folds, seed)
    logger.info(
        "Clinical-core D-ImmuneScore fusion task=%s subset=%s seed=%d n=%d events=%s",
        task,
        subset,
        seed,
        len(eligible),
        dict(Counter(labels)),
    )

    result_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    region_rows: list[dict[str, Any]] = []
    fold_cache: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    trained_models = [FUSION_CLINICAL, FUSION_FIXED, FUSION_FULL, FUSION_CT, FUSION_IM]

    for model in trained_models:
        fold_scores: list[float] = []
        grid = _fusion_grid(cfg, model)
        for outer_fold, test_idx in enumerate(folds, start=1):
            train_idx = [i for i in range(len(eligible)) if i not in set(test_idx)]
            train_rows = [eligible[i] for i in train_idx]
            test_rows = [eligible[i] for i in test_idx]
            best_score = -1.0
            best_params = grid[0]
            best_param_id = 0
            best_inner: list[float] = []
            for param_id, params in enumerate(grid):
                inner_score, inner_values = _fusion_inner_score(
                    model,
                    train_rows,
                    payload,
                    fixed_rows,
                    params,
                    task,
                    inner_folds,
                    seed + outer_fold * 137,
                )
                if inner_score > best_score:
                    best_score = inner_score
                    best_params = params
                    best_param_id = param_id
                    best_inner = inner_values
            pred, export = _fit_predict_fusion(
                model,
                train_rows,
                test_rows,
                payload,
                fixed_rows,
                best_params,
                task,
                fit_seed=seed + outer_fold * 2003 + int(best_params.get("_grid_id", 0)) * 37,
            )
            outer_score = _score(task, test_rows, pred)
            fold_scores.append(outer_score)
            fold_cache[model][outer_fold] = {
                "pred": pred,
                "test_rows": test_rows,
                "outer_score": outer_score,
                "inner_metric": best_score,
                "inner_values": best_inner,
                "best_param_id": best_param_id,
                "best_params": best_params,
                "encoder_export": export,
                "selected_region": _fusion_region_label(model),
            }
            selected_rows.append(
                {
                    "task": task,
                    "subset": subset,
                    "seed": seed,
                    "model": model,
                    "outer_fold": outer_fold,
                    "outer_metric": f"{outer_score:.6f}",
                    "inner_metric": f"{best_score:.6f}",
                    "inner_values": json.dumps([round(x, 6) for x in best_inner]),
                    "best_param_id": best_param_id,
                    "best_params": json.dumps(_clean_params(best_params)),
                    "selected_region": _fusion_region_label(model),
                    "encoder_export": json.dumps(export),
                }
            )
            prediction_rows.extend(_prediction_rows_for_fusion(task, subset, seed, model, outer_fold, test_rows, pred))
            logger.info(
                "Fusion %s %s %s seed %d fold %d metric %.4f inner %.4f",
                task,
                subset,
                model,
                seed,
                outer_fold,
                outer_score,
                best_score,
            )
        mean, std = _mean_std(fold_scores)
        result_rows.append(
            {
                "task": task,
                "subset": subset,
                "seed": seed,
                "model": model,
                "n_patients": len(eligible),
                "n_events": int(sum(labels)),
                "outer_folds": outer_folds,
                "inner_folds": inner_folds,
                "metric": "c_index" if task == "dfs_survival" else "auc",
                "mean": f"{mean:.6f}",
                "std": f"{std:.6f}",
                "mean_pm_sd": f"{mean:.3f} +/- {std:.3f}",
                "fold_values": json.dumps([round(x, 6) for x in fold_scores]),
            }
        )

    best_scores: list[float] = []
    for outer_fold in range(1, outer_folds + 1):
        ct = fold_cache[FUSION_CT][outer_fold]
        im = fold_cache[FUSION_IM][outer_fold]
        if float(ct["inner_metric"]) >= float(im["inner_metric"]):
            chosen = ct
            selected_region = "CT"
            selected_source = FUSION_CT
        else:
            chosen = im
            selected_region = "IM"
            selected_source = FUSION_IM
        best_scores.append(float(chosen["outer_score"]))
        test_rows = chosen["test_rows"]
        pred = chosen["pred"]
        selected_rows.append(
            {
                "task": task,
                "subset": subset,
                "seed": seed,
                "model": FUSION_BEST,
                "outer_fold": outer_fold,
                "outer_metric": "{:.6f}".format(float(chosen["outer_score"])),
                "inner_metric": "{:.6f}".format(float(chosen["inner_metric"])),
                "inner_values": json.dumps([round(x, 6) for x in chosen["inner_values"]]),
                "best_param_id": int(chosen["best_param_id"]),
                "best_params": json.dumps(_clean_params(chosen["best_params"])),
                "selected_region": selected_region,
                "selected_source_model": selected_source,
                "ct_inner_metric": "{:.6f}".format(float(ct["inner_metric"])),
                "im_inner_metric": "{:.6f}".format(float(im["inner_metric"])),
                "encoder_export": json.dumps(chosen["encoder_export"]),
            }
        )
        prediction_rows.extend(_prediction_rows_for_fusion(task, subset, seed, FUSION_BEST, outer_fold, test_rows, pred))
        region_rows.append(
            {
                "task": task,
                "subset": subset,
                "seed": seed,
                "outer_fold": outer_fold,
                "selected_region": selected_region,
                "selected_source_model": selected_source,
                "ct_inner_metric": "{:.6f}".format(float(ct["inner_metric"])),
                "im_inner_metric": "{:.6f}".format(float(im["inner_metric"])),
                "selected_outer_metric": "{:.6f}".format(float(chosen["outer_score"])),
                "ct_outer_metric": "{:.6f}".format(float(ct["outer_score"])),
                "im_outer_metric": "{:.6f}".format(float(im["outer_score"])),
                "selected_best_param_id": int(chosen["best_param_id"]),
                "selected_best_params": json.dumps(_clean_params(chosen["best_params"])),
            }
        )
        logger.info(
            "Fusion BestRegion %s %s seed %d fold %d selected %s metric %.4f",
            task,
            subset,
            seed,
            outer_fold,
            selected_region,
            float(chosen["outer_score"]),
        )
    mean, std = _mean_std(best_scores)
    result_rows.append(
        {
            "task": task,
            "subset": subset,
            "seed": seed,
            "model": FUSION_BEST,
            "n_patients": len(eligible),
            "n_events": int(sum(labels)),
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "metric": "c_index" if task == "dfs_survival" else "auc",
            "mean": f"{mean:.6f}",
            "std": f"{std:.6f}",
            "mean_pm_sd": f"{mean:.3f} +/- {std:.3f}",
            "fold_values": json.dumps([round(x, 6) for x in best_scores]),
        }
    )
    return result_rows, prediction_rows, selected_rows, region_rows


def _fusion_metric(task: str, events: list[int], scores: list[float], times: list[float] | None = None) -> float:
    if task == "dfs_survival":
        if times is None:
            return 0.0
        t = torch.tensor(times, dtype=torch.float32)
        e = torch.tensor(events, dtype=torch.float32)
        r = torch.tensor(scores, dtype=torch.float32)
        comparable = (e[:, None] > 0) & (t[:, None] < t[None, :])
        if not bool(comparable.any()):
            return 0.0
        concord = (r[:, None] > r[None, :]).float() + 0.5 * (r[:, None] == r[None, :]).float()
        return float(concord[comparable].sum() / comparable.float().sum())
    return _auc(events, scores)


def _fusion_valid_sample(task: str, events: list[int], times: list[float] | None = None) -> bool:
    if task == "dfs_survival":
        return sum(events) > 0 and len(events) > 1 and len(set(times or [])) > 1
    return len(set(events)) > 1


def _fusion_paired_stats(
    task: str,
    events: list[int],
    scores_a: list[float],
    scores_b: list[float],
    times: list[float] | None,
    seed: int,
    n_boot: int,
    n_perm: int,
) -> dict[str, float]:
    metric_a = _fusion_metric(task, events, scores_a, times)
    metric_b = _fusion_metric(task, events, scores_b, times)
    observed = metric_a - metric_b
    rng = random.Random(seed)
    boot: list[float] = []
    n = len(events)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yy = [events[i] for i in idx]
        tt = [times[i] for i in idx] if times is not None else None
        if not _fusion_valid_sample(task, yy, tt):
            continue
        aa = [scores_a[i] for i in idx]
        bb = [scores_b[i] for i in idx]
        boot.append(_fusion_metric(task, yy, aa, tt) - _fusion_metric(task, yy, bb, tt))
    boot.sort()
    lo = boot[int(0.025 * (len(boot) - 1))] if boot else math.nan
    hi = boot[int(0.975 * (len(boot) - 1))] if boot else math.nan
    extreme = 0
    for _ in range(n_perm):
        aa = list(scores_a)
        bb = list(scores_b)
        for i in range(n):
            if rng.random() < 0.5:
                aa[i], bb[i] = bb[i], aa[i]
        delta = _fusion_metric(task, events, aa, times) - _fusion_metric(task, events, bb, times)
        if abs(delta) >= abs(observed):
            extreme += 1
    return {
        "metric_a": metric_a,
        "metric_b": metric_b,
        "metric_diff_a_minus_b": observed,
        "bootstrap_ci_low": lo,
        "bootstrap_ci_high": hi,
        "permutation_p": (extreme + 1) / (n_perm + 1),
    }


def _stable_gain_label(diff: float, ci_low: float, positive_folds: int, n_folds: int) -> str:
    if diff > 0 and ci_low > 0 and positive_folds >= math.ceil(0.8 * n_folds):
        return "yes"
    if diff > 0 and positive_folds >= math.ceil(0.6 * n_folds):
        return "trend"
    return "no"


def _fusion_comparison_pairs() -> list[tuple[str, str, str]]:
    return [
        (FUSION_FULL, FUSION_CLINICAL, "D-ImmuneScore-Full over Clinical-Core"),
        (FUSION_CT, FUSION_CLINICAL, "D-ImmuneScore-CT over Clinical-Core"),
        (FUSION_IM, FUSION_CLINICAL, "D-ImmuneScore-IM over Clinical-Core"),
        (FUSION_BEST, FUSION_CLINICAL, "D-ImmuneScore-BestRegion over Clinical-Core"),
        (FUSION_CT, FUSION_FIXED, "D-ImmuneScore-CT over Fixed-Image"),
        (FUSION_IM, FUSION_FIXED, "D-ImmuneScore-IM over Fixed-Image"),
        (FUSION_BEST, FUSION_FIXED, "D-ImmuneScore-BestRegion over Fixed-Image"),
        (FUSION_FULL, FUSION_FIXED, "D-ImmuneScore-Full over Fixed-Image"),
        (FUSION_CT, FUSION_FULL, "CT region-specific over all-region fusion"),
        (FUSION_IM, FUSION_FULL, "IM region-specific over all-region fusion"),
        (FUSION_BEST, FUSION_FULL, "BestRegion over all-region fusion"),
    ]


def _fusion_paired_comparisons(
    predictions: list[dict[str, Any]],
    stats_seed: int,
    n_boot: int,
    n_perm: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        grouped[(row["task"], row["subset"], str(row["seed"]), row["model"])].append(row)
    out: list[dict[str, Any]] = []
    for model_a, model_b, label in _fusion_comparison_pairs():
        cohort_keys = sorted({key[:3] for key in grouped if key[3] == model_a} & {key[:3] for key in grouped if key[3] == model_b})
        for task, subset, seed_text in cohort_keys:
            rows_a = grouped[(task, subset, seed_text, model_a)]
            rows_b = grouped[(task, subset, seed_text, model_b)]
            by_a = {row["patient_id"]: row for row in rows_a}
            by_b = {row["patient_id"]: row for row in rows_b}
            ids = sorted(set(by_a) & set(by_b))
            if len(ids) < 10:
                continue
            events = [int(float(by_a[pid]["target_event"])) for pid in ids]
            times = [float(by_a[pid]["target_time"]) for pid in ids] if task == "dfs_survival" else None
            if not _fusion_valid_sample(task, events, times):
                continue
            scores_a = [float(by_a[pid]["prediction"]) for pid in ids]
            scores_b = [float(by_b[pid]["prediction"]) for pid in ids]
            stats = _fusion_paired_stats(task, events, scores_a, scores_b, times, stats_seed + int(seed_text), n_boot, n_perm)
            fold_diffs: list[float] = []
            for fold in sorted({row["outer_fold"] for row in rows_a} & {row["outer_fold"] for row in rows_b}, key=lambda x: int(x)):
                fold_a = {row["patient_id"]: row for row in rows_a if row["outer_fold"] == fold}
                fold_b = {row["patient_id"]: row for row in rows_b if row["outer_fold"] == fold}
                fold_ids = sorted(set(fold_a) & set(fold_b))
                fold_events = [int(float(fold_a[pid]["target_event"])) for pid in fold_ids]
                fold_times = [float(fold_a[pid]["target_time"]) for pid in fold_ids] if task == "dfs_survival" else None
                if not _fusion_valid_sample(task, fold_events, fold_times):
                    continue
                fa = [float(fold_a[pid]["prediction"]) for pid in fold_ids]
                fb = [float(fold_b[pid]["prediction"]) for pid in fold_ids]
                fold_diffs.append(_fusion_metric(task, fold_events, fa, fold_times) - _fusion_metric(task, fold_events, fb, fold_times))
            positive_folds = sum(1 for x in fold_diffs if x > 0)
            stable = _stable_gain_label(float(stats["metric_diff_a_minus_b"]), float(stats["bootstrap_ci_low"]), positive_folds, len(fold_diffs)) if fold_diffs else "no"
            metric_name = "c_index" if task == "dfs_survival" else "auc"
            row = {
                "task": task,
                "subset": subset,
                "seed": seed_text,
                "comparison": label,
                "model_a": model_a,
                "model_b": model_b,
                "n_pairs": len(ids),
                "n_events": int(sum(events)),
                "metric": metric_name,
                f"{metric_name}_a": "{:.6f}".format(float(stats["metric_a"])),
                f"{metric_name}_b": "{:.6f}".format(float(stats["metric_b"])),
                "metric_diff_a_minus_b": "{:.6f}".format(float(stats["metric_diff_a_minus_b"])),
                "bootstrap_ci_low": "{:.6f}".format(float(stats["bootstrap_ci_low"])),
                "bootstrap_ci_high": "{:.6f}".format(float(stats["bootstrap_ci_high"])),
                "permutation_p": "{:.6f}".format(float(stats["permutation_p"])),
                "fold_diffs": json.dumps([round(x, 6) for x in fold_diffs]),
                "positive_folds": positive_folds,
                "n_metric_folds": len(fold_diffs),
                "stable_gain_over_comparator": stable,
                "stable_gain_over_clinical_core": stable if model_b == FUSION_CLINICAL else "",
            }
            out.append(row)
    return out


def _fusion_aggregate_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    meta: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in results:
        key = (row["task"], row["subset"], row["model"], row["metric"])
        grouped[key].append(float(row["mean"]))
        meta[key] = row
    out: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        mean, std = _mean_std(values)
        row = meta[key]
        out.append(
            {
                "row_type": "model_aggregate",
                "task": key[0],
                "subset": key[1],
                "model": key[2],
                "metric": key[3],
                "n_seed_runs": len(values),
                "mean_of_seed_means": f"{mean:.6f}",
                "std_of_seed_means": f"{std:.6f}",
                "mean_pm_sd": f"{mean:.3f} +/- {std:.3f}",
                "seed_values": json.dumps([round(v, 6) for v in values]),
                "n_patients": row["n_patients"],
                "n_events": row["n_events"],
            }
        )
    return out


def _fusion_summary(
    results: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    region_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    summary = _fusion_aggregate_results(results)
    aggregate = {(r["task"], r["subset"], r["model"]): r for r in summary if r.get("row_type") == "model_aggregate"}
    fusion_models = [FUSION_FULL, FUSION_CT, FUSION_IM, FUSION_BEST]
    cohorts = sorted({(r["task"], r["subset"]) for r in results})
    for task, subset in cohorts:
        candidates = [aggregate[(task, subset, model)] for model in fusion_models if (task, subset, model) in aggregate]
        if candidates:
            best = max(candidates, key=lambda r: float(r["mean_of_seed_means"]))
            full = aggregate.get((task, subset, FUSION_FULL))
            region_candidates = [r for r in candidates if r["model"] in {FUSION_CT, FUSION_IM, FUSION_BEST}]
            best_region = max(region_candidates, key=lambda r: float(r["mean_of_seed_means"])) if region_candidates else None
            region_minus_full = ""
            if full is not None and best_region is not None:
                region_minus_full = "{:.6f}".format(float(best_region["mean_of_seed_means"]) - float(full["mean_of_seed_means"]))
            summary.append(
                {
                    "row_type": "cohort_interpretation",
                    "task": task,
                    "subset": subset,
                    "best_fusion_model": best["model"],
                    "best_fusion_mean": best["mean_of_seed_means"],
                    "best_region_specific_model": best_region["model"] if best_region else "",
                    "best_region_specific_minus_full": region_minus_full,
                    "region_specific_better_than_full": "yes" if region_minus_full and float(region_minus_full) > 0 else "no",
                }
            )
    comp_grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in comparisons:
        comp_grouped[(row["task"], row["subset"], row["model_a"], row["model_b"])].append(row)
    for key, rows in sorted(comp_grouped.items()):
        diffs = [float(r["metric_diff_a_minus_b"]) for r in rows]
        mean, std = _mean_std(diffs)
        stable_yes = sum(1 for r in rows if r["stable_gain_over_comparator"] == "yes")
        stable_trend = sum(1 for r in rows if r["stable_gain_over_comparator"] in {"yes", "trend"})
        summary.append(
            {
                "row_type": "comparison_aggregate",
                "task": key[0],
                "subset": key[1],
                "model_a": key[2],
                "model_b": key[3],
                "metric_diff_mean": f"{mean:.6f}",
                "metric_diff_std": f"{std:.6f}",
                "positive_seed_runs": sum(1 for x in diffs if x > 0),
                "n_seed_runs": len(rows),
                "stable_yes_seed_runs": stable_yes,
                "stable_yes_or_trend_seed_runs": stable_trend,
                "stable_gain_over_comparator": "yes" if stable_yes == len(rows) and rows else "trend" if stable_trend == len(rows) and rows else "no",
            }
        )
    region_grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in region_rows:
        region_grouped[(row["task"], row["subset"])].append(row["selected_region"])
    for key, values in sorted(region_grouped.items()):
        counts = Counter(values)
        summary.append(
            {
                "row_type": "best_region_selection_counts",
                "task": key[0],
                "subset": key[1],
                "ct_selected": counts.get("CT", 0),
                "im_selected": counts.get("IM", 0),
                "n_outer_folds_total": len(values),
            }
        )
    return summary


def run_clinical_core_dimmune_fusion(cfg: dict[str, Any], logger: Any) -> None:
    ensure_dirs(cfg)
    rows, payload, fixed_rows = _load_validation_rows(cfg)
    adv = _advanced_cfg(cfg)
    fusion_cfg = cfg.get("clinical_core_dimmune_fusion", {})
    subsets = fusion_cfg.get("subsets", ["full", "stage_0_III"])
    recurrence_seeds = [int(s) for s in fusion_cfg.get("recurrence_seeds", fusion_cfg.get("seeds", adv.get("seeds", [cfg["seed"]])))]
    dfs_seeds = [int(s) for s in fusion_cfg.get("dfs_seeds", [adv.get("dfs_seed", cfg["seed"])])]
    n_boot = int(fusion_cfg.get("bootstrap", cfg.get("statistics", {}).get("bootstrap", 2000)))
    n_perm = int(fusion_cfg.get("permutations", cfg.get("statistics", {}).get("permutations", 2000)))

    all_results: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    all_selected: list[dict[str, Any]] = []
    all_regions: list[dict[str, Any]] = []
    for subset in subsets:
        for seed in recurrence_seeds:
            result, pred, selected, regions = _run_fusion_cohort(cfg, rows, payload, fixed_rows, "recurrence_binary", subset, seed, logger)
            all_results.extend(result)
            all_predictions.extend(pred)
            all_selected.extend(selected)
            all_regions.extend(regions)
        for seed in dfs_seeds:
            result, pred, selected, regions = _run_fusion_cohort(cfg, rows, payload, fixed_rows, "dfs_survival", subset, seed, logger)
            all_results.extend(result)
            all_predictions.extend(pred)
            all_selected.extend(selected)
            all_regions.extend(regions)

    out_dir = Path(cfg["output_dir"]) / "results"
    write_csv(out_dir / "clinical_core_dimmune_fusion_results.csv", all_results)
    write_csv(out_dir / "clinical_core_dimmune_fusion_predictions.csv", all_predictions)
    write_csv(out_dir / "clinical_core_dimmune_fusion_selected_params.csv", all_selected)
    write_csv(out_dir / "clinical_core_dimmune_fusion_region_selection.csv", all_regions)
    comparisons = _fusion_paired_comparisons(all_predictions, int(cfg["seed"]) + 4000, n_boot, n_perm)
    write_csv(out_dir / "clinical_core_dimmune_fusion_paired_comparison.csv", comparisons)
    summary = _fusion_summary(all_results, comparisons, all_regions)
    write_csv(out_dir / "clinical_core_dimmune_fusion_summary.csv", summary)
    logger.info("Clinical-core D-ImmuneScore fusion suite finished with %d result rows and %d paired comparisons", len(all_results), len(comparisons))


def run_supplementary_experiments(cfg: dict[str, Any], logger: Any) -> None:
    ensure_dirs(cfg)
    out_dir = Path(cfg["output_dir"]) / "results"
    adv = _advanced_cfg(cfg)
    seeds = [int(s) for s in adv.get("seeds", [42, 52, 62])]
    subsets = ["full", "stage_0_III"]
    dfs_seed = int(adv.get("dfs_seed", cfg["seed"]))
    n_boot = int(cfg.get("statistics", {}).get("bootstrap", 2000))
    n_perm = int(cfg.get("statistics", {}).get("permutations", 2000))

    rows, payload, _ = _load_validation_rows(cfg)
    metadata_rows = [
        {"model": "clinical_core", "feature": feat, "source": "routine_clinicopathological"}
        for feat in CLINICAL_CORE_FEATURES
    ]
    metadata_rows.extend(
        {"model": "availability_only", "feature": feat, "source": "marker_region_availability_mask"}
        for feat in _availability_feature_names(payload)
    )
    write_csv(out_dir / "supplementary_feature_definitions.csv", metadata_rows)

    clinical_rec, clinical_pred, clinical_sel = _run_model_nested(cfg, "clinical_core", subsets, "recurrence_binary", seeds, logger)
    clinical_dfs, clinical_dfs_pred, clinical_dfs_sel = _run_model_nested(cfg, "clinical_core", subsets, "dfs_survival", [dfs_seed], logger)
    clinical_cal_pred = _calibration_for_model(cfg, "clinical_core", subsets, logger)
    clinical_cal = _calibration_metrics(clinical_cal_pred)
    clinical_results = clinical_rec + clinical_dfs + clinical_cal
    write_csv(out_dir / "clinical_core_results.csv", clinical_results)
    write_csv(out_dir / "clinical_core_aggregate.csv", _aggregate(clinical_rec + clinical_dfs))
    write_csv(out_dir / "clinical_core_predictions.csv", clinical_pred + clinical_dfs_pred)
    write_csv(out_dir / "clinical_core_selected_params.csv", clinical_sel + clinical_dfs_sel)
    write_csv(out_dir / "clinical_core_calibrated_predictions.csv", clinical_cal_pred)
    clinical_pairs = _paired_comparisons(
        out_dir,
        clinical_pred,
        "clinical_core",
        ["e2e_full", "clinical_tnm", "clinical_full"],
        "clinical_core_paired_comparison.csv",
        int(cfg["seed"]),
        n_boot,
        n_perm,
    )

    avail_rec, avail_pred, avail_sel = _run_model_nested(cfg, "availability_only", subsets, "recurrence_binary", seeds, logger)
    avail_dfs, avail_dfs_pred, avail_dfs_sel = _run_model_nested(cfg, "availability_only", subsets, "dfs_survival", [dfs_seed], logger)
    avail_cal_pred = _calibration_for_model(cfg, "availability_only", subsets, logger)
    avail_cal = _calibration_metrics(avail_cal_pred)
    availability_results = avail_rec + avail_dfs + avail_cal
    write_csv(out_dir / "availability_only_results.csv", availability_results)
    write_csv(out_dir / "availability_only_aggregate.csv", _aggregate(avail_rec + avail_dfs))
    write_csv(out_dir / "availability_only_predictions.csv", avail_pred + avail_dfs_pred)
    write_csv(out_dir / "availability_only_selected_params.csv", avail_sel + avail_dfs_sel)
    write_csv(out_dir / "availability_only_calibrated_predictions.csv", avail_cal_pred)
    availability_pairs = _paired_comparisons(
        out_dir,
        avail_pred,
        "availability_only",
        ["e2e_full", "e2e_image_all", "fixed_image_compact"],
        "availability_only_paired_comparison.csv",
        int(cfg["seed"]) + 1000,
        n_boot,
        n_perm,
    )

    summary_rows = []
    for row in _aggregate(clinical_rec + clinical_dfs) + _aggregate(avail_rec + avail_dfs):
        summary_rows.append(row)
    for row in clinical_cal + avail_cal:
        summary_rows.append(row)
    write_csv(out_dir / "supplementary_experiment_summary.csv", summary_rows)
    logger.info("Supplementary experiments finished: %d clinical pairs, %d availability pairs", len(clinical_pairs), len(availability_pairs))
