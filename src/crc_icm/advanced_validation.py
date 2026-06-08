from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .csv_utils import read_csv, write_csv
from .end_to_end import _clinical_feature_sets, _grid, _train_one
from .experiment import _feature_sets, _make_folds, _outcomes, _standardize
from .models import LinearRiskModel, binary_auc, concordance_index, cox_ph_loss
from .validation_suite import _clinical_or_fixed_matrix, _load_validation_rows, _safe_float


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    x = torch.tensor(values, dtype=torch.float32)
    return float(x.mean()), float(x.std(unbiased=False))


def _auc(y: list[float] | torch.Tensor, scores: list[float] | torch.Tensor) -> float:
    return binary_auc(torch.tensor(y, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32))


def _sigmoid(values: list[float]) -> list[float]:
    return torch.sigmoid(torch.tensor(values, dtype=torch.float32)).tolist()


def _brier(y: list[float], prob: list[float]) -> float:
    yt = torch.tensor(y, dtype=torch.float32)
    pt = torch.tensor(prob, dtype=torch.float32)
    return float(torch.mean((pt - yt).pow(2)))


def _ece(y: list[float], prob: list[float], n_bins: int = 10) -> float:
    yt = torch.tensor(y, dtype=torch.float32)
    pt = torch.tensor(prob, dtype=torch.float32)
    ece = 0.0
    n = max(len(y), 1)
    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        mask = (pt >= low) & (pt <= high if b == n_bins - 1 else pt < high)
        if mask.any():
            ece += float(mask.float().sum()) / n * abs(float(pt[mask].mean()) - float(yt[mask].mean()))
    return ece


def _net_benefit(y: list[float], prob: list[float], threshold: float) -> float:
    yt = torch.tensor(y, dtype=torch.float32)
    pt = torch.tensor(prob, dtype=torch.float32)
    pred = pt >= threshold
    tp = float(((yt == 1) & pred).sum())
    fp = float(((yt == 0) & pred).sum())
    n = max(len(y), 1)
    return tp / n - fp / n * threshold / (1.0 - threshold)


def _advanced_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get(
        "advanced",
        {
            "seeds": [42, 52, 62],
            "outer_folds": 5,
            "inner_folds": 3,
            "grid_param_ids": [0, 6, 11, 13, 14],
            "epochs": 300,
        },
    )


def _selected_grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    grid = _grid(cfg)
    adv = _advanced_cfg(cfg)
    ids = adv.get("grid_param_ids", list(range(len(grid))))
    selected: list[dict[str, Any]] = []
    for idx in ids:
        if 0 <= int(idx) < len(grid):
            params = dict(grid[int(idx)])
            if adv.get("epochs"):
                params["epochs"] = int(adv["epochs"])
            selected.append(params)
    return selected or grid


def _subset_rows(rows: list[dict[str, Any]], subset: str, task: str) -> list[dict[str, Any]]:
    if task == "dfs_survival":
        eligible = [
            r
            for r in rows
            if not _is_nan(r.get("dfs_time", math.nan)) and not _is_nan(r.get("recurrence_event", math.nan))
        ]
    else:
        eligible = [r for r in rows if not _is_nan(r.get("recurrence_event", math.nan))]
    if subset == "stage_0_III":
        eligible = [r for r in eligible if r.get("tnm_stage_raw", "") != "Stage IV"]
    elif subset == "all_images":
        eligible = [r for r in eligible if r.get("excel_image_status", "") == "all_images"]
    return eligible


def _marker_indices(payload: dict[str, Any], markers: list[str] | None) -> tuple[list[int], list[str]]:
    all_markers = list(payload["markers"])
    if markers is None:
        return list(range(len(all_markers))), all_markers
    keep = [m for m in markers if m in all_markers]
    return [all_markers.index(m) for m in keep], keep


def _region_indices(payload: dict[str, Any], regions: list[str] | None) -> tuple[list[int], list[str]]:
    all_regions = list(payload["regions"])
    if regions is None:
        return list(range(len(all_regions))), all_regions
    keep = [r for r in regions if r in all_regions]
    return [all_regions.index(r) for r in keep], keep


def _hist_batch(
    spec: dict[str, Any],
    rows: list[dict[str, Any]],
    payload: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str], torch.Tensor]:
    ids = [int(row["hist_index"]) for row in rows]
    marker_idx, markers = _marker_indices(payload, spec.get("markers"))
    region_idx, regions = _region_indices(payload, spec.get("regions"))
    hist = payload["hist"][ids][:, marker_idx, :, :][:, :, region_idx, :]
    mask = payload["mask"][ids][:, marker_idx, :][:, :, region_idx]
    return hist, mask, markers, regions, payload["bin_centers"]


def _advanced_specs(
    cfg: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    fixed_columns = sorted({k for row in fixed_rows.values() for k in row if k != "patient_id"})
    fixed_sets = _feature_sets(fixed_columns)
    clinical_columns = sorted({k for row in rows for k in row if k.startswith("clinical_")})
    clinical_sets = _clinical_feature_sets(clinical_columns)
    clinical_full = clinical_sets["full"]
    return {
        "clinical_full": {"kind": "linear", "source": "clinical", "features": clinical_full},
        "clinical_tnm": {"kind": "linear", "source": "clinical", "features": clinical_sets["tnm"]},
        "fixed_compact": {"kind": "linear", "source": "fixed", "features": fixed_sets["immune_clinical_compact"]},
        "fixed_image_compact": {"kind": "linear", "source": "fixed", "features": fixed_sets["immune_compact"]},
        "e2e_full": {"kind": "e2e", "features": clinical_full},
        "e2e_image_all": {"kind": "e2e", "features": []},
        "e2e_fixed_threshold": {
            "kind": "e2e",
            "features": clinical_full,
            "param_overrides": {"freeze_thresholds": True},
        },
        "e2e_uniform_attention": {
            "kind": "e2e",
            "features": clinical_full,
            "param_overrides": {"freeze_attention": True},
        },
        "e2e_tcell_full": {"kind": "e2e", "features": clinical_full, "markers": ["CD3", "CD8", "CD45RO"]},
        "e2e_checkpoint_full": {"kind": "e2e", "features": clinical_full, "markers": ["PD1", "LAG3", "TIM3"]},
        "e2e_ct_full": {"kind": "e2e", "features": clinical_full, "regions": ["CT"]},
        "e2e_im_full": {"kind": "e2e", "features": clinical_full, "regions": ["IM"]},
        "e2e_image_tcell": {"kind": "e2e", "features": [], "markers": ["CD3", "CD8", "CD45RO"]},
        "e2e_image_checkpoint": {"kind": "e2e", "features": [], "markers": ["PD1", "LAG3", "TIM3"]},
    }


def _train_linear_binary(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    params: dict[str, Any],
) -> torch.Tensor:
    model = LinearRiskModel(train_x.shape[1])
    pos = train_y.sum().clamp_min(1.0)
    neg = (1.0 - train_y).sum().clamp_min(1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=neg / pos)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    for _ in range(int(params["epochs"])):
        opt.zero_grad()
        logits = model(train_x)
        loss = loss_fn(logits, train_y) + float(params["l1_lambda"]) * sum(p.abs().sum() for p in model.parameters())
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(test_x)


def _train_linear_survival(
    train_x: torch.Tensor,
    train_time: torch.Tensor,
    train_event: torch.Tensor,
    test_x: torch.Tensor,
    params: dict[str, Any],
) -> torch.Tensor:
    model = LinearRiskModel(train_x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    for _ in range(int(params["epochs"])):
        opt.zero_grad()
        risk = model(train_x)
        loss = cox_ph_loss(risk, train_time, train_event)
        loss = loss + float(params["l1_lambda"]) * sum(p.abs().sum() for p in model.parameters())
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(test_x)


def _fit_predict(
    spec: dict[str, Any],
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    params: dict[str, Any],
    task: str,
) -> tuple[list[float], dict[str, Any]]:
    params = dict(params)
    params.update(spec.get("param_overrides", {}))
    if spec["kind"] == "e2e":
        train_hist, train_mask, markers, regions, centers = _hist_batch(spec, train_rows, payload)
        test_hist, test_mask, _, _, _ = _hist_batch(spec, test_rows, payload)
        train: dict[str, torch.Tensor] = {"hist": train_hist, "mask": train_mask}
        test: dict[str, torch.Tensor] = {"hist": test_hist, "mask": test_mask}
        features = spec.get("features", [])
        if features:
            train_c = _clinical_or_fixed_matrix({"source": "clinical", "features": features}, train_rows, fixed_rows)
            test_c = _clinical_or_fixed_matrix({"source": "clinical", "features": features}, test_rows, fixed_rows)
            train["clinical"], test["clinical"] = _standardize(train_c, test_c)
        if task == "dfs_survival":
            train["time"] = torch.tensor([r["dfs_time"] for r in train_rows], dtype=torch.float32)
            train["event"] = torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32)
            test["time"] = torch.tensor([r["dfs_time"] for r in test_rows], dtype=torch.float32)
            test["event"] = torch.tensor([r["recurrence_event"] for r in test_rows], dtype=torch.float32)
            pred, export = _train_one("os_survival", train, test, markers, regions, centers, len(features), params)
        else:
            train["event"] = torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32)
            test["event"] = torch.tensor([r["recurrence_event"] for r in test_rows], dtype=torch.float32)
            pred, export = _train_one("recurrence_binary", train, test, markers, regions, centers, len(features), params)
        return [float(x) for x in pred.tolist()], export

    train_x = _clinical_or_fixed_matrix(spec, train_rows, fixed_rows)
    test_x = _clinical_or_fixed_matrix(spec, test_rows, fixed_rows)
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


def _score(task: str, rows: list[dict[str, Any]], pred: list[float]) -> float:
    if task == "dfs_survival":
        return concordance_index(
            torch.tensor([r["dfs_time"] for r in rows], dtype=torch.float32),
            torch.tensor([r["recurrence_event"] for r in rows], dtype=torch.float32),
            torch.tensor(pred, dtype=torch.float32),
        )
    return _auc([r["recurrence_event"] for r in rows], pred)


def _inner_score(
    spec: dict[str, Any],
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
    for test_idx in folds:
        train_idx = [i for i in range(len(train_rows)) if i not in set(test_idx)]
        inner_train = [train_rows[i] for i in train_idx]
        inner_test = [train_rows[i] for i in test_idx]
        pred, _ = _fit_predict(spec, inner_train, inner_test, payload, fixed_rows, params, task)
        scores.append(_score(task, inner_test, pred))
    return _mean_std(scores)[0], scores


def _nested_cv(
    cfg: dict[str, Any],
    rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    model_names: list[str],
    seed: int,
    subset: str,
    task: str,
    logger: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    adv = _advanced_cfg(cfg)
    outer_folds = int(adv.get("outer_folds", 5))
    inner_folds = int(adv.get("inner_folds", 3))
    grid = _selected_grid(cfg)
    eligible = _subset_rows(rows, subset, task)
    labels = [int(row["recurrence_event"]) for row in eligible]
    folds = _make_folds(labels, outer_folds, seed)
    specs = _advanced_specs(cfg, fixed_rows, eligible)
    summary_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    logger.info("Advanced nested task=%s subset=%s seed=%d n=%d events=%s", task, subset, seed, len(eligible), dict(Counter(labels)))

    for model_name in model_names:
        spec = specs[model_name]
        fold_scores: list[float] = []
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
                    spec,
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
            pred, export = _fit_predict(spec, train_rows, test_rows, payload, fixed_rows, best_params, task)
            outer_score = _score(task, test_rows, pred)
            fold_scores.append(outer_score)
            selected_rows.append(
                {
                    "task": task,
                    "subset": subset,
                    "seed": seed,
                    "model": model_name,
                    "outer_fold": outer_fold,
                    "outer_metric": f"{outer_score:.6f}",
                    "inner_metric": f"{best_score:.6f}",
                    "inner_values": json.dumps([round(x, 6) for x in best_inner]),
                    "best_param_id": best_param_id,
                    "best_params": json.dumps(best_params),
                    "encoder_export": json.dumps(export),
                }
            )
            for row, value in zip(test_rows, pred):
                out = {
                    "task": task,
                    "subset": subset,
                    "seed": seed,
                    "model": model_name,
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
                pred_rows.append(out)
            logger.info("Advanced %s %s %s seed %d fold %d metric %.4f", task, subset, model_name, seed, outer_fold, outer_score)
        mean, std = _mean_std(fold_scores)
        summary_rows.append(
            {
                "task": task,
                "subset": subset,
                "seed": seed,
                "model": model_name,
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
        logger.info("Advanced summary %s %s %s seed %d %.4f +/- %.4f", task, subset, model_name, seed, mean, std)
    return summary_rows, pred_rows, selected_rows


def _aggregate_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
                "seed_values": json.dumps([round(x, 6) for x in values]),
                "n_patients": row["n_patients"],
                "n_events": row["n_events"],
            }
        )
    return out


def run_repeated_nested_cv(cfg: dict[str, Any], logger: Any) -> None:
    rows, payload, fixed_rows = _load_validation_rows(cfg)
    adv = _advanced_cfg(cfg)
    seeds = [int(s) for s in adv.get("seeds", [42, 52, 62])]
    subsets = adv.get("repeated_subsets", ["full", "stage_0_III"])
    models = adv.get("repeated_models", ["clinical_full", "clinical_tnm", "fixed_compact", "e2e_full"])
    all_summary: list[dict[str, Any]] = []
    all_pred: list[dict[str, Any]] = []
    all_selected: list[dict[str, Any]] = []
    for subset in subsets:
        for seed in seeds:
            summary, pred, selected = _nested_cv(cfg, rows, payload, fixed_rows, models, seed, subset, "recurrence_binary", logger)
            all_summary.extend(summary)
            all_pred.extend(pred)
            all_selected.extend(selected)
    out_dir = Path(cfg["output_dir"]) / "results"
    write_csv(out_dir / "advanced_repeated_cv_summary.csv", all_summary)
    write_csv(out_dir / "advanced_repeated_cv_predictions.csv", all_pred)
    write_csv(out_dir / "advanced_repeated_cv_selected_params.csv", all_selected)
    write_csv(out_dir / "advanced_repeated_cv_aggregate.csv", _aggregate_summary(all_summary))


def run_ablation_study(cfg: dict[str, Any], logger: Any) -> None:
    rows, payload, fixed_rows = _load_validation_rows(cfg)
    adv = _advanced_cfg(cfg)
    subsets = adv.get("ablation_subsets", ["full", "stage_0_III"])
    models = adv.get(
        "ablation_models",
        [
            "clinical_full",
            "clinical_tnm",
            "fixed_image_compact",
            "fixed_compact",
            "e2e_image_all",
            "e2e_image_tcell",
            "e2e_image_checkpoint",
            "e2e_full",
            "e2e_fixed_threshold",
            "e2e_uniform_attention",
            "e2e_tcell_full",
            "e2e_checkpoint_full",
            "e2e_ct_full",
            "e2e_im_full",
        ],
    )
    seed = int(adv.get("ablation_seed", cfg["seed"]))
    all_summary: list[dict[str, Any]] = []
    all_pred: list[dict[str, Any]] = []
    all_selected: list[dict[str, Any]] = []
    for subset in subsets:
        summary, pred, selected = _nested_cv(cfg, rows, payload, fixed_rows, models, seed, subset, "recurrence_binary", logger)
        all_summary.extend(summary)
        all_pred.extend(pred)
        all_selected.extend(selected)
    out_dir = Path(cfg["output_dir"]) / "results"
    write_csv(out_dir / "advanced_ablation_summary.csv", all_summary)
    write_csv(out_dir / "advanced_ablation_predictions.csv", all_pred)
    write_csv(out_dir / "advanced_ablation_selected_params.csv", all_selected)


def _fit_platt(scores: list[float], y: list[float]) -> tuple[float, float]:
    x = torch.tensor(scores, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    raw_slope = nn.Parameter(torch.tensor(0.0))
    bias = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.AdamW([raw_slope, bias], lr=0.05, weight_decay=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(600):
        opt.zero_grad()
        slope = torch.nn.functional.softplus(raw_slope) + 1e-4
        logits = slope * x + bias
        loss = loss_fn(logits, target)
        loss.backward()
        opt.step()
    with torch.no_grad():
        slope = float((torch.nn.functional.softplus(raw_slope) + 1e-4).item())
        intercept = float(bias.item())
    return slope, intercept


def run_nested_calibration(cfg: dict[str, Any], logger: Any) -> None:
    rows, payload, fixed_rows = _load_validation_rows(cfg)
    adv = _advanced_cfg(cfg)
    models = adv.get("calibration_models", ["clinical_full", "clinical_tnm", "fixed_compact", "e2e_full"])
    seed = int(adv.get("calibration_seed", cfg["seed"]))
    subset = adv.get("calibration_subset", "full")
    outer_folds = int(adv.get("outer_folds", 5))
    inner_folds = int(adv.get("inner_folds", 3))
    grid = _selected_grid(cfg)
    eligible = _subset_rows(rows, subset, "recurrence_binary")
    labels = [int(r["recurrence_event"]) for r in eligible]
    folds = _make_folds(labels, outer_folds, seed)
    specs = _advanced_specs(cfg, fixed_rows, eligible)
    pred_rows: list[dict[str, Any]] = []
    for model_name in models:
        spec = specs[model_name]
        for outer_fold, test_idx in enumerate(folds, start=1):
            train_idx = [i for i in range(len(eligible)) if i not in set(test_idx)]
            train_rows = [eligible[i] for i in train_idx]
            test_rows = [eligible[i] for i in test_idx]
            best_score = -1.0
            best_params = grid[0]
            for params in grid:
                inner_score, _ = _inner_score(spec, train_rows, payload, fixed_rows, params, "recurrence_binary", inner_folds, seed + outer_fold * 173)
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
                pred, _ = _fit_predict(spec, fit_rows, val_rows, payload, fixed_rows, best_params, "recurrence_binary")
                cal_scores.extend(pred)
                cal_y.extend([r["recurrence_event"] for r in val_rows])
            a, b = _fit_platt(cal_scores, cal_y)
            outer_pred, _ = _fit_predict(spec, train_rows, test_rows, payload, fixed_rows, best_params, "recurrence_binary")
            for row, raw in zip(test_rows, outer_pred):
                calibrated_logit = a * raw + b
                pred_rows.append(
                    {
                        "model": model_name,
                        "subset": subset,
                        "outer_fold": outer_fold,
                        "patient_id": row["patient_id"],
                        "target": int(row["recurrence_event"]),
                        "raw_logit": f"{raw:.8g}",
                        "raw_probability": f"{torch.sigmoid(torch.tensor(raw)).item():.8g}",
                        "calibrated_logit": f"{calibrated_logit:.8g}",
                        "calibrated_probability": f"{torch.sigmoid(torch.tensor(calibrated_logit)).item():.8g}",
                        "platt_a": f"{a:.8g}",
                        "platt_b": f"{b:.8g}",
                    }
                )
            logger.info("Calibrated %s fold %d best inner %.4f a %.3f b %.3f", model_name, outer_fold, best_score, a, b)
    out_dir = Path(cfg["output_dir"]) / "results"
    write_csv(out_dir / "advanced_calibrated_predictions.csv", pred_rows)
    _write_calibration_outputs(out_dir, pred_rows)


def _write_calibration_outputs(out_dir: Path, pred_rows: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pred_rows:
        grouped[row["model"]].append(row)
    metric_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    dca_rows: list[dict[str, Any]] = []
    for model, rows in grouped.items():
        y = [float(r["target"]) for r in rows]
        for variant, prob_key, score_key in [
            ("raw", "raw_probability", "raw_logit"),
            ("platt", "calibrated_probability", "calibrated_logit"),
        ]:
            prob = [float(r[prob_key]) for r in rows]
            score = [float(r[score_key]) for r in rows]
            metric_rows.append(
                {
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
            for b in range(10):
                low = b / 10
                high = (b + 1) / 10
                idx = [i for i, p in enumerate(prob) if p >= low and (p < high or b == 9)]
                if idx:
                    bin_rows.append(
                        {
                            "model": model,
                            "variant": variant,
                            "bin": b + 1,
                            "n": len(idx),
                            "mean_predicted": f"{sum(prob[i] for i in idx) / len(idx):.6f}",
                            "observed": f"{sum(y[i] for i in idx) / len(idx):.6f}",
                        }
                    )
            for threshold in [round(x / 100, 2) for x in range(5, 61, 5)]:
                dca_rows.append(
                    {
                        "model": model,
                        "variant": variant,
                        "threshold": threshold,
                        "net_benefit": f"{_net_benefit(y, prob, threshold):.6f}",
                    }
                )
    write_csv(out_dir / "advanced_calibration_metrics.csv", metric_rows)
    write_csv(out_dir / "advanced_calibration_bins.csv", bin_rows)
    write_csv(out_dir / "advanced_calibration_dca.csv", dca_rows)
    _plot_advanced_calibration(out_dir, bin_rows, dca_rows)


def _plot_advanced_calibration(out_dir: Path, bin_rows: list[dict[str, Any]], dca_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for variant in ["raw", "platt"]:
        plt.figure(figsize=(5.5, 5))
        plt.plot([0, 1], [0, 1], "k--", linewidth=1)
        for model in sorted({r["model"] for r in bin_rows if r["variant"] == variant}):
            rows = [r for r in bin_rows if r["variant"] == variant and r["model"] == model]
            plt.plot([float(r["mean_predicted"]) for r in rows], [float(r["observed"]) for r in rows], marker="o", label=model)
        plt.xlabel("Mean predicted recurrence risk")
        plt.ylabel("Observed recurrence rate")
        plt.title(f"Calibration curve ({variant})")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"advanced_calibration_curve_{variant}.png", dpi=220)
        plt.close()

    plt.figure(figsize=(6.4, 4.6))
    for model in sorted({r["model"] for r in dca_rows}):
        for variant, style in [("raw", "--"), ("platt", "-")]:
            rows = [r for r in dca_rows if r["model"] == model and r["variant"] == variant]
            if rows:
                plt.plot([float(r["threshold"]) for r in rows], [float(r["net_benefit"]) for r in rows], style, label=f"{model}_{variant}")
    plt.xlabel("Threshold probability")
    plt.ylabel("Net benefit")
    plt.title("Decision curve before/after nested Platt calibration")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "advanced_calibration_dca.png", dpi=220)
    plt.close()


def run_dfs_survival(cfg: dict[str, Any], logger: Any) -> None:
    rows, payload, fixed_rows = _load_validation_rows(cfg)
    adv = _advanced_cfg(cfg)
    seed = int(adv.get("dfs_seed", cfg["seed"]))
    subsets = adv.get("dfs_subsets", ["full", "stage_0_III"])
    models = adv.get("dfs_models", ["clinical_full", "clinical_tnm", "fixed_compact", "e2e_full", "e2e_image_all"])
    all_summary: list[dict[str, Any]] = []
    all_pred: list[dict[str, Any]] = []
    all_selected: list[dict[str, Any]] = []
    for subset in subsets:
        summary, pred, selected = _nested_cv(cfg, rows, payload, fixed_rows, models, seed, subset, "dfs_survival", logger)
        all_summary.extend(summary)
        all_pred.extend(pred)
        all_selected.extend(selected)
    out_dir = Path(cfg["output_dir"]) / "results"
    write_csv(out_dir / "advanced_dfs_summary.csv", all_summary)
    write_csv(out_dir / "advanced_dfs_predictions.csv", all_pred)
    write_csv(out_dir / "advanced_dfs_selected_params.csv", all_selected)
    _write_dfs_risk_outputs(out_dir, all_pred)


def _km_curve(times: list[float], events: list[int]) -> list[tuple[float, float, int, int]]:
    surv = 1.0
    out = [(0.0, surv, len(times), 0)]
    for t in sorted({times[i] for i, e in enumerate(events) if e == 1}):
        at_risk = sum(1 for x in times if x >= t)
        d = sum(1 for x, e in zip(times, events) if x == t and e == 1)
        if at_risk > 0:
            surv *= 1.0 - d / at_risk
        out.append((t, surv, at_risk, d))
    return out


def _logrank_p(times: list[float], events: list[int], group: list[int]) -> tuple[float, float]:
    obs = exp = var = 0.0
    event_times = sorted({times[i] for i, e in enumerate(events) if e == 1})
    for t in event_times:
        n1 = sum(1 for x, g in zip(times, group) if x >= t and g == 1)
        n0 = sum(1 for x, g in zip(times, group) if x >= t and g == 0)
        d1 = sum(1 for x, e, g in zip(times, events, group) if x == t and e == 1 and g == 1)
        d = sum(1 for x, e in zip(times, events) if x == t and e == 1)
        n = n1 + n0
        if n <= 1:
            continue
        obs += d1
        exp += d * n1 / n
        var += n1 * n0 * d * (n - d) / (n * n * (n - 1))
    chi2 = (obs - exp) ** 2 / var if var > 0 else 0.0
    return chi2, math.erfc(math.sqrt(chi2 / 2.0))


def _write_dfs_risk_outputs(out_dir: Path, pred_rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in pred_rows:
        grouped[(row["subset"], row["model"])].append(row)
    risk_rows: list[dict[str, Any]] = []
    km_rows: list[dict[str, Any]] = []
    for (subset, model), rows in grouped.items():
        times = [float(r["target_time"]) for r in rows]
        events = [int(float(r["target_event"])) for r in rows]
        risk = [float(r["prediction"]) for r in rows]
        cutoff = sorted(risk)[int(0.5 * (len(risk) - 1))]
        group = [1 if x >= cutoff else 0 for x in risk]
        chi2, p = _logrank_p(times, events, group)
        for label, g in [("low", 0), ("high", 1)]:
            idx = [i for i, value in enumerate(group) if value == g]
            gt = [times[i] for i in idx]
            ge = [events[i] for i in idx]
            risk_rows.append(
                {
                    "subset": subset,
                    "model": model,
                    "group": label,
                    "n": len(idx),
                    "events": int(sum(ge)),
                    "event_rate": f"{sum(ge) / max(len(idx), 1):.6f}",
                    "median_risk_cutoff": f"{cutoff:.6f}",
                    "logrank_chi2": f"{chi2:.6f}",
                    "logrank_p": f"{p:.6f}",
                }
            )
            for t, surv, at_risk, d in _km_curve(gt, ge):
                km_rows.append(
                    {
                        "subset": subset,
                        "model": model,
                        "group": label,
                        "time": f"{t:.6f}",
                        "survival": f"{surv:.6f}",
                        "at_risk": at_risk,
                        "events_at_time": d,
                    }
                )
    write_csv(out_dir / "advanced_dfs_risk_groups.csv", risk_rows)
    write_csv(out_dir / "advanced_dfs_km_curve.csv", km_rows)
    _plot_km(out_dir, km_rows)


def _plot_km(out_dir: Path, km_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for subset in sorted({r["subset"] for r in km_rows}):
        for model in ["clinical_full", "clinical_tnm", "fixed_compact", "e2e_full", "e2e_image_all"]:
            rows = [r for r in km_rows if r["subset"] == subset and r["model"] == model]
            if not rows:
                continue
            plt.figure(figsize=(5.8, 4.4))
            for group, style in [("low", "-"), ("high", "--")]:
                gr = [r for r in rows if r["group"] == group]
                plt.step([float(r["time"]) for r in gr], [float(r["survival"]) for r in gr], where="post", linestyle=style, label=group)
            plt.xlabel("Disease-free survival time (days)")
            plt.ylabel("Recurrence-free survival")
            plt.title(f"DFS risk groups: {model}, {subset}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / f"advanced_dfs_km_{subset}_{model}.png", dpi=220)
            plt.close()


def run_image_signal_evidence(cfg: dict[str, Any], logger: Any) -> None:
    rows, payload, _ = _load_validation_rows(cfg)
    eligible = _subset_rows(rows, "full", "recurrence_binary")
    centers = payload["bin_centers"]
    threshold = float(cfg.get("image", {}).get("dab_threshold", 0.18))
    marker_rows: list[dict[str, Any]] = []
    hist_curves: list[dict[str, Any]] = []
    for mi, marker in enumerate(payload["markers"]):
        for ri, region in enumerate(payload["regions"]):
            values: list[float] = []
            labels: list[int] = []
            h_event = torch.zeros_like(centers)
            h_nonevent = torch.zeros_like(centers)
            n_event = n_nonevent = 0
            for row in eligible:
                idx = int(row["hist_index"])
                if float(payload["mask"][idx, mi, ri]) <= 0:
                    continue
                hist = payload["hist"][idx, mi, ri]
                positive = float(hist[centers >= threshold].sum())
                values.append(positive)
                label = int(row["recurrence_event"])
                labels.append(label)
                if label == 1:
                    h_event += hist
                    n_event += 1
                else:
                    h_nonevent += hist
                    n_nonevent += 1
            if len(set(labels)) < 2:
                continue
            event_values = [v for v, y in zip(values, labels) if y == 1]
            nonevent_values = [v for v, y in zip(values, labels) if y == 0]
            me, se = _mean_std(event_values)
            mn, sn = _mean_std(nonevent_values)
            pooled = math.sqrt((se * se + sn * sn) / 2.0) if se > 0 or sn > 0 else 0.0
            effect = (me - mn) / pooled if pooled > 0 else 0.0
            marker_rows.append(
                {
                    "marker": marker,
                    "region": region,
                    "n": len(values),
                    "events": int(sum(labels)),
                    "positive_fraction_event_mean": f"{me:.6f}",
                    "positive_fraction_nonevent_mean": f"{mn:.6f}",
                    "cohen_d_event_minus_nonevent": f"{effect:.6f}",
                    "single_feature_auc": f"{_auc(labels, values):.6f}",
                }
            )
            if n_event and n_nonevent:
                h_event = h_event / n_event
                h_nonevent = h_nonevent / n_nonevent
                for c, he, hn in zip(centers.tolist(), h_event.tolist(), h_nonevent.tolist()):
                    hist_curves.append(
                        {
                            "marker": marker,
                            "region": region,
                            "bin_center": f"{c:.6f}",
                            "event_hist_mean": f"{he:.8f}",
                            "nonevent_hist_mean": f"{hn:.8f}",
                            "difference": f"{he - hn:.8f}",
                        }
                    )
    out_dir = Path(cfg["output_dir"]) / "results"
    marker_rows.sort(key=lambda r: abs(float(r["cohen_d_event_minus_nonevent"])), reverse=True)
    write_csv(out_dir / "advanced_image_signal_summary.csv", marker_rows)
    write_csv(out_dir / "advanced_image_histogram_contrast.csv", hist_curves)
    _plot_image_signal(out_dir, marker_rows, hist_curves)
    logger.info("Saved image-signal evidence for %d marker-region pairs", len(marker_rows))


def _plot_image_signal(out_dir: Path, marker_rows: list[dict[str, Any]], hist_curves: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    top = marker_rows[:12]
    plt.figure(figsize=(7.2, 4.6))
    labels = [f"{r['marker']}_{r['region']}" for r in top]
    values = [float(r["cohen_d_event_minus_nonevent"]) for r in top]
    plt.bar(labels, values)
    plt.axhline(0, color="black", linewidth=1)
    plt.ylabel("Cohen d: recurrence minus non-recurrence")
    plt.title("Image-only DAB positive-fraction signal")
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "advanced_image_signal_effects.png", dpi=220)
    plt.close()

    if top:
        best = top[0]
        rows = [r for r in hist_curves if r["marker"] == best["marker"] and r["region"] == best["region"]]
        plt.figure(figsize=(6.0, 4.2))
        plt.plot([float(r["bin_center"]) for r in rows], [float(r["event_hist_mean"]) for r in rows], label="recurrence")
        plt.plot([float(r["bin_center"]) for r in rows], [float(r["nonevent_hist_mean"]) for r in rows], label="no recurrence")
        plt.xlabel("DAB optical-density bin")
        plt.ylabel("Mean normalized histogram")
        plt.title(f"Top histogram contrast: {best['marker']}_{best['region']}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "advanced_top_histogram_contrast.png", dpi=220)
        plt.close()


def run_all_advanced_validation(cfg: dict[str, Any], logger: Any) -> None:
    run_repeated_nested_cv(cfg, logger)
    run_ablation_study(cfg, logger)
    run_nested_calibration(cfg, logger)
    run_dfs_survival(cfg, logger)
    run_image_signal_evidence(cfg, logger)

