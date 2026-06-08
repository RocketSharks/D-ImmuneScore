from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .csv_utils import read_csv, write_csv
from .end_to_end import _clinical_feature_sets, _clinical_matrix, _grid, _train_one
from .experiment import _build_rows as build_fixed_rows
from .experiment import _clinical_features, _feature_sets, _make_folds, _outcomes, _standardize
from .models import LinearRiskModel, binary_auc, binary_metrics


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    x = torch.tensor(values, dtype=torch.float32)
    return float(x.mean()), float(x.std(unbiased=False))


def _safe_float(value: Any) -> float:
    try:
        if value in {"", "N/A", "Unknown", None}:
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _auc(y: list[float] | torch.Tensor, scores: list[float] | torch.Tensor) -> float:
    return binary_auc(torch.tensor(y, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32))


def _sigmoid(values: list[float]) -> list[float]:
    x = torch.tensor(values, dtype=torch.float32)
    return torch.sigmoid(x).tolist()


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
        if b == n_bins - 1:
            mask = (pt >= low) & (pt <= high)
        else:
            mask = (pt >= low) & (pt < high)
        if mask.any():
            conf = float(pt[mask].mean())
            obs = float(yt[mask].mean())
            ece += float(mask.float().sum()) / n * abs(conf - obs)
    return ece


def _net_benefit(y: list[float], prob: list[float], threshold: float) -> float:
    yt = torch.tensor(y, dtype=torch.float32)
    pt = torch.tensor(prob, dtype=torch.float32)
    pred = pt >= threshold
    tp = float(((yt == 1) & pred).sum())
    fp = float(((yt == 0) & pred).sum())
    n = max(len(y), 1)
    return tp / n - fp / n * threshold / (1.0 - threshold)


def _train_linear_binary(train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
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


def _load_validation_rows(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    out_dir = Path(cfg["output_dir"])
    payload = torch.load(out_dir / "features" / "patient_dab_histograms.pt", map_location="cpu")
    hist_index = {pid: i for i, pid in enumerate(payload["patient_ids"])}

    fixed_rows = {row["patient_id"]: row for row in build_fixed_rows(cfg)}
    raw_rows = read_csv(out_dir / "features" / "patient_features.csv")
    rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        pid = raw["patient_id"]
        if pid not in hist_index or pid not in fixed_rows:
            continue
        if float(payload["mask"][hist_index[pid]].sum()) <= 0:
            continue
        row: dict[str, Any] = {"patient_id": pid, "hist_index": hist_index[pid]}
        row.update(_outcomes(raw))
        row.update(_clinical_features(raw))
        row["recurrence_event"] = row["recurrence_event"]
        row["tumor_side"] = raw.get("tumor_side", "")
        row["tnm_stage_raw"] = raw.get("tnm_stage", "")
        row["stage_group"] = "stage_0_II" if raw.get("tnm_stage", "") in {"Stage 0", "Stage I", "Stage II"} else "stage_III_IV"
        row["excel_image_status"] = raw.get("excel_image_status", "")
        rows.append(row)
    return rows, payload, fixed_rows


def _model_specs(cfg: dict[str, Any], fixed_rows: dict[str, dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    fixed_columns = sorted({k for row in fixed_rows.values() for k in row if k != "patient_id"})
    fixed_sets = _feature_sets(fixed_columns)
    clinical_columns = sorted({k for row in rows for k in row if k.startswith("clinical_")})
    clinical_sets = _clinical_feature_sets(clinical_columns)
    return {
        "clinical_full": {"kind": "linear", "features": clinical_sets["full"], "source": "clinical"},
        "clinical_tnm": {"kind": "linear", "features": clinical_sets["tnm"], "source": "clinical"},
        "fixed_compact": {"kind": "linear", "features": fixed_sets["immune_clinical_compact"], "source": "fixed"},
        "fixed_bio_score": {"kind": "linear", "features": fixed_sets["bio_score_only"], "source": "fixed"},
        "e2e_none": {"kind": "e2e", "features": [], "source": "hist"},
        "e2e_full": {"kind": "e2e", "features": clinical_sets["full"], "source": "hist"},
        "e2e_demographics": {"kind": "e2e", "features": clinical_sets["demographics"], "source": "hist"},
    }


def _clinical_or_fixed_matrix(
    spec: dict[str, Any],
    rows: list[dict[str, Any]],
    fixed_rows: dict[str, dict[str, Any]],
) -> torch.Tensor:
    features = spec["features"]
    if spec["source"] == "clinical":
        vals = [[float(row.get(feat, math.nan)) for feat in features] for row in rows]
    else:
        vals = [[_safe_float(fixed_rows[row["patient_id"]].get(feat, "")) for feat in features] for row in rows]
    return torch.tensor(vals, dtype=torch.float32)


def _make_batch(
    spec: dict[str, Any],
    rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    train_ref: list[dict[str, Any]] | None = None,
    train_x_ref: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    if spec["kind"] == "e2e":
        ids = [int(row["hist_index"]) for row in rows]
        batch["hist"] = payload["hist"][ids]
        batch["mask"] = payload["mask"][ids]
        if spec["features"]:
            x = _clinical_or_fixed_matrix({"source": "clinical", "features": spec["features"]}, rows, fixed_rows)
            if train_ref is not None and train_x_ref is not None:
                _, x = _standardize(train_x_ref, x)
            batch["clinical"] = x
    else:
        x = _clinical_or_fixed_matrix(spec, rows, fixed_rows)
        if train_ref is not None and train_x_ref is not None:
            _, x = _standardize(train_x_ref, x)
        batch["x"] = x
    batch["event"] = torch.tensor([row["recurrence_event"] for row in rows], dtype=torch.float32)
    return batch


def _fit_predict(
    spec: dict[str, Any],
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    params: dict[str, Any],
) -> tuple[list[float], dict[str, Any]]:
    train_x_ref = None
    if spec["kind"] == "e2e" and spec["features"]:
        train_x_ref = _clinical_or_fixed_matrix({"source": "clinical", "features": spec["features"]}, train_rows, fixed_rows)
        train_c, test_c = _standardize(
            train_x_ref,
            _clinical_or_fixed_matrix({"source": "clinical", "features": spec["features"]}, test_rows, fixed_rows),
        )
        train = _make_batch(spec, train_rows, payload, fixed_rows)
        test = _make_batch(spec, test_rows, payload, fixed_rows)
        train["clinical"] = train_c
        test["clinical"] = test_c
    elif spec["kind"] == "e2e":
        train = _make_batch(spec, train_rows, payload, fixed_rows)
        test = _make_batch(spec, test_rows, payload, fixed_rows)
    else:
        train_x = _clinical_or_fixed_matrix(spec, train_rows, fixed_rows)
        test_x = _clinical_or_fixed_matrix(spec, test_rows, fixed_rows)
        train_x, test_x = _standardize(train_x, test_x)
        train = {"x": train_x, "event": torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32)}
        test = {"x": test_x, "event": torch.tensor([r["recurrence_event"] for r in test_rows], dtype=torch.float32)}

    if spec["kind"] == "e2e":
        logits, export = _train_one(
            "recurrence_binary",
            train,
            test,
            payload["markers"],
            payload["regions"],
            payload["bin_centers"],
            clinical_dim=len(spec["features"]),
            params=params,
        )
    else:
        logits = _train_linear_binary(train["x"], train["event"], test["x"], params)
        export = {}
    return [float(x) for x in logits.tolist()], export


def _inner_score(
    spec: dict[str, Any],
    train_rows: list[dict[str, Any]],
    payload: dict[str, Any],
    fixed_rows: dict[str, dict[str, Any]],
    params: dict[str, Any],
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
        logits, _ = _fit_predict(spec, inner_train, inner_test, payload, fixed_rows, params)
        y = [row["recurrence_event"] for row in inner_test]
        scores.append(_auc(y, logits))
    return _mean_std(scores)[0], scores


def run_nested_cv(cfg: dict[str, Any], logger: Any) -> None:
    rows, payload, fixed_rows = _load_validation_rows(cfg)
    eligible = [row for row in rows if not _is_nan(row["recurrence_event"])]
    labels = [int(row["recurrence_event"]) for row in eligible]
    nested_cfg = cfg.get("nested", {})
    outer_folds = int(nested_cfg.get("outer_folds", 5))
    inner_folds = int(nested_cfg.get("inner_folds", 3))
    model_names = nested_cfg.get(
        "models",
        ["clinical_full", "clinical_tnm", "fixed_bio_score", "fixed_compact", "e2e_none", "e2e_demographics", "e2e_full"],
    )
    folds = _make_folds(labels, outer_folds, int(cfg["seed"]))
    grid = _grid(cfg)
    specs = _model_specs(cfg, fixed_rows, eligible)

    prediction_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    logger.info("Nested CV recurrence eligible=%d events=%s", len(eligible), dict(Counter(labels)))

    for model_name in model_names:
        spec = specs[model_name]
        outer_scores: list[float] = []
        for outer_fold, test_idx in enumerate(folds, start=1):
            train_idx = [i for i in range(len(eligible)) if i not in set(test_idx)]
            train_rows = [eligible[i] for i in train_idx]
            test_rows = [eligible[i] for i in test_idx]

            best_score = -1.0
            best_params = grid[0]
            best_inner_scores: list[float] = []
            for param_id, params in enumerate(grid):
                mean_score, inner_scores = _inner_score(
                    spec,
                    train_rows,
                    payload,
                    fixed_rows,
                    params,
                    inner_folds,
                    seed=int(cfg["seed"]) + outer_fold * 101,
                )
                if mean_score > best_score:
                    best_score = mean_score
                    best_params = params
                    best_inner_scores = inner_scores
                    best_param_id = param_id

            logits, export = _fit_predict(spec, train_rows, test_rows, payload, fixed_rows, best_params)
            y = [row["recurrence_event"] for row in test_rows]
            outer_auc = _auc(y, logits)
            outer_scores.append(outer_auc)
            selected_rows.append(
                {
                    "model": model_name,
                    "outer_fold": outer_fold,
                    "outer_auc": f"{outer_auc:.6f}",
                    "inner_auc": f"{best_score:.6f}",
                    "inner_values": json.dumps([round(x, 6) for x in best_inner_scores]),
                    "best_param_id": best_param_id,
                    "best_params": json.dumps(best_params),
                    "encoder_export": json.dumps(export),
                }
            )
            for row, logit in zip(test_rows, logits):
                prediction_rows.append(
                    {
                        "task": "recurrence_binary",
                        "model": model_name,
                        "outer_fold": outer_fold,
                        "patient_id": row["patient_id"],
                        "target": int(row["recurrence_event"]),
                        "logit": f"{logit:.8g}",
                        "probability": f"{torch.sigmoid(torch.tensor(logit)).item():.8g}",
                        "tumor_side": row.get("tumor_side", ""),
                        "stage_group": row.get("stage_group", ""),
                        "tnm_stage": row.get("tnm_stage_raw", ""),
                        "excel_image_status": row.get("excel_image_status", ""),
                    }
                )
            logger.info("%s outer fold %d AUC %.4f selected inner %.4f", model_name, outer_fold, outer_auc, best_score)

        mean, std = _mean_std(outer_scores)
        summary_rows.append(
            {
                "task": "recurrence_binary",
                "model": model_name,
                "n_patients": len(eligible),
                "n_events": int(sum(labels)),
                "outer_folds": outer_folds,
                "inner_folds": inner_folds,
                "metric": "auc",
                "mean": f"{mean:.6f}",
                "std": f"{std:.6f}",
                "fold_values": json.dumps([round(x, 6) for x in outer_scores]),
            }
        )
        logger.info("Nested %s mean AUC %.4f +/- %.4f", model_name, mean, std)

    out_dir = Path(cfg["output_dir"]) / "results"
    write_csv(out_dir / "nested_cv_summary.csv", summary_rows)
    write_csv(out_dir / "nested_cv_predictions.csv", prediction_rows)
    write_csv(out_dir / "nested_cv_selected_params.csv", selected_rows)
    logger.info("Saved nested CV outputs to %s", out_dir)


def run_subset_nested_cv(cfg: dict[str, Any], logger: Any) -> None:
    rows, payload, fixed_rows = _load_validation_rows(cfg)
    subset_cfg = cfg.get("subset_nested", {})
    subsets = subset_cfg.get(
        "subsets",
        {
            "stage_0_III": {"exclude_stage": ["Stage IV"]},
            "all_images": {"excel_image_status": ["all_images"]},
        },
    )
    model_names = subset_cfg.get("models", ["clinical_full", "clinical_tnm", "fixed_compact", "e2e_full"])
    outer_folds = int(subset_cfg.get("outer_folds", cfg.get("nested", {}).get("outer_folds", 5)))
    inner_folds = int(subset_cfg.get("inner_folds", cfg.get("nested", {}).get("inner_folds", 3)))
    grid = _grid(cfg)

    summary_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    for subset_name, rule in subsets.items():
        subset_rows = [row for row in rows if not _is_nan(row["recurrence_event"])]
        if rule.get("exclude_stage"):
            excluded = set(rule["exclude_stage"])
            subset_rows = [row for row in subset_rows if row.get("tnm_stage_raw", "") not in excluded]
        if rule.get("excel_image_status"):
            allowed = set(rule["excel_image_status"])
            subset_rows = [row for row in subset_rows if row.get("excel_image_status", "") in allowed]
        labels = [int(row["recurrence_event"]) for row in subset_rows]
        if len(subset_rows) < 40 or len(set(labels)) < 2:
            logger.info("Skipping subset %s because n/events are insufficient", subset_name)
            continue
        specs = _model_specs(cfg, fixed_rows, subset_rows)
        folds = _make_folds(labels, outer_folds, int(cfg["seed"]) + 777)
        logger.info("Subset nested %s eligible=%d events=%s", subset_name, len(subset_rows), dict(Counter(labels)))

        for model_name in model_names:
            spec = specs[model_name]
            outer_scores: list[float] = []
            for outer_fold, test_idx in enumerate(folds, start=1):
                train_idx = [i for i in range(len(subset_rows)) if i not in set(test_idx)]
                train_rows = [subset_rows[i] for i in train_idx]
                test_rows = [subset_rows[i] for i in test_idx]
                best_score = -1.0
                best_params = grid[0]
                best_param_id = 0
                best_inner_scores: list[float] = []
                for param_id, params in enumerate(grid):
                    mean_score, inner_scores = _inner_score(
                        spec,
                        train_rows,
                        payload,
                        fixed_rows,
                        params,
                        inner_folds,
                        seed=int(cfg["seed"]) + outer_fold * 131,
                    )
                    if mean_score > best_score:
                        best_score = mean_score
                        best_params = params
                        best_param_id = param_id
                        best_inner_scores = inner_scores
                logits, export = _fit_predict(spec, train_rows, test_rows, payload, fixed_rows, best_params)
                y = [row["recurrence_event"] for row in test_rows]
                outer_auc = _auc(y, logits)
                outer_scores.append(outer_auc)
                selected_rows.append(
                    {
                        "subset": subset_name,
                        "model": model_name,
                        "outer_fold": outer_fold,
                        "outer_auc": f"{outer_auc:.6f}",
                        "inner_auc": f"{best_score:.6f}",
                        "inner_values": json.dumps([round(x, 6) for x in best_inner_scores]),
                        "best_param_id": best_param_id,
                        "best_params": json.dumps(best_params),
                        "encoder_export": json.dumps(export),
                    }
                )
                for row, logit in zip(test_rows, logits):
                    prediction_rows.append(
                        {
                            "subset": subset_name,
                            "task": "recurrence_binary",
                            "model": model_name,
                            "outer_fold": outer_fold,
                            "patient_id": row["patient_id"],
                            "target": int(row["recurrence_event"]),
                            "logit": f"{logit:.8g}",
                            "probability": f"{torch.sigmoid(torch.tensor(logit)).item():.8g}",
                            "tumor_side": row.get("tumor_side", ""),
                            "stage_group": row.get("stage_group", ""),
                            "tnm_stage": row.get("tnm_stage_raw", ""),
                            "excel_image_status": row.get("excel_image_status", ""),
                        }
                    )
                logger.info(
                    "Subset %s %s outer fold %d AUC %.4f selected inner %.4f",
                    subset_name,
                    model_name,
                    outer_fold,
                    outer_auc,
                    best_score,
                )
            mean, std = _mean_std(outer_scores)
            summary_rows.append(
                {
                    "subset": subset_name,
                    "task": "recurrence_binary",
                    "model": model_name,
                    "n_patients": len(subset_rows),
                    "n_events": int(sum(labels)),
                    "outer_folds": outer_folds,
                    "inner_folds": inner_folds,
                    "metric": "auc",
                    "mean": f"{mean:.6f}",
                    "std": f"{std:.6f}",
                    "fold_values": json.dumps([round(x, 6) for x in outer_scores]),
                }
            )
            logger.info("Subset nested %s %s mean AUC %.4f +/- %.4f", subset_name, model_name, mean, std)

    out_dir = Path(cfg["output_dir"]) / "results"
    write_csv(out_dir / "subset_nested_cv_summary.csv", summary_rows)
    write_csv(out_dir / "subset_nested_cv_predictions.csv", prediction_rows)
    write_csv(out_dir / "subset_nested_cv_selected_params.csv", selected_rows)
    logger.info("Saved subset nested CV outputs")


def _predictions_by_model(path: Path) -> dict[str, list[dict[str, Any]]]:
    rows = read_csv(path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(row)
    for model_rows in grouped.values():
        model_rows.sort(key=lambda r: r["patient_id"])
    return grouped


def _paired_rows(grouped: dict[str, list[dict[str, Any]]], model_a: str, model_b: str) -> tuple[list[float], list[float], list[float]]:
    a = {row["patient_id"]: row for row in grouped[model_a]}
    b = {row["patient_id"]: row for row in grouped[model_b]}
    ids = sorted(set(a) & set(b))
    y = [float(a[i]["target"]) for i in ids]
    score_a = [float(a[i]["logit"]) for i in ids]
    score_b = [float(b[i]["logit"]) for i in ids]
    return y, score_a, score_b


def run_statistical_validation(cfg: dict[str, Any], logger: Any) -> None:
    out_dir = Path(cfg["output_dir"]) / "results"
    grouped = _predictions_by_model(out_dir / "nested_cv_predictions.csv")
    rng = random.Random(int(cfg["seed"]))
    n_perm = int(cfg.get("statistics", {}).get("permutations", 2000))
    n_boot = int(cfg.get("statistics", {}).get("bootstrap", 2000))
    comparisons = cfg.get(
        "statistics",
        {},
    ).get(
        "comparisons",
        [["e2e_full", "clinical_full"], ["e2e_full", "fixed_compact"], ["e2e_demographics", "clinical_full"]],
    )

    perm_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    for model_a, model_b in comparisons:
        if model_a not in grouped or model_b not in grouped:
            continue
        y, score_a, score_b = _paired_rows(grouped, model_a, model_b)
        obs_a = _auc(y, score_a)
        obs_b = _auc(y, score_b)
        obs_diff = obs_a - obs_b
        diffs = []
        for _ in range(n_perm):
            pa, pb = [], []
            for sa, sb in zip(score_a, score_b):
                if rng.random() < 0.5:
                    pa.append(sa)
                    pb.append(sb)
                else:
                    pa.append(sb)
                    pb.append(sa)
            diffs.append(_auc(y, pa) - _auc(y, pb))
        p_two = (sum(1 for d in diffs if abs(d) >= abs(obs_diff)) + 1) / (n_perm + 1)
        perm_rows.append(
            {
                "test": "paired_model_permutation",
                "model_a": model_a,
                "model_b": model_b,
                "auc_a": f"{obs_a:.6f}",
                "auc_b": f"{obs_b:.6f}",
                "auc_diff": f"{obs_diff:.6f}",
                "n_permutations": n_perm,
                "p_two_sided": f"{p_two:.6f}",
            }
        )

        boot = []
        n = len(y)
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            by = [y[i] for i in idx]
            if len(set(by)) < 2:
                continue
            boot.append(_auc(by, [score_a[i] for i in idx]) - _auc(by, [score_b[i] for i in idx]))
        if boot:
            boot_sorted = sorted(boot)
            lo = boot_sorted[int(0.025 * (len(boot_sorted) - 1))]
            hi = boot_sorted[int(0.975 * (len(boot_sorted) - 1))]
            boot_rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "auc_diff": f"{obs_diff:.6f}",
                    "ci_lower": f"{lo:.6f}",
                    "ci_upper": f"{hi:.6f}",
                    "n_bootstrap": len(boot_sorted),
                }
            )

    label_rows: list[dict[str, Any]] = []
    for model, rows in grouped.items():
        y = [float(r["target"]) for r in rows]
        score = [float(r["logit"]) for r in rows]
        obs = _auc(y, score)
        null = []
        for _ in range(n_perm):
            py = list(y)
            rng.shuffle(py)
            null.append(_auc(py, score))
        p_right = (sum(1 for x in null if x >= obs) + 1) / (n_perm + 1)
        label_rows.append(
            {
                "test": "label_permutation_above_chance",
                "model": model,
                "auc": f"{obs:.6f}",
                "n_permutations": n_perm,
                "p_right": f"{p_right:.6f}",
                "null_mean": f"{sum(null) / len(null):.6f}",
            }
        )

    write_csv(out_dir / "permutation_tests.csv", perm_rows + label_rows)
    write_csv(out_dir / "bootstrap_auc_differences.csv", boot_rows)
    logger.info("Saved permutation and bootstrap tests")


def run_calibration_dca(cfg: dict[str, Any], logger: Any) -> None:
    out_dir = Path(cfg["output_dir"]) / "results"
    grouped = _predictions_by_model(out_dir / "nested_cv_predictions.csv")
    model_order = cfg.get("statistics", {}).get("calibration_models", ["clinical_full", "fixed_compact", "e2e_full", "e2e_demographics"])
    thresholds = [round(x / 100, 2) for x in range(5, 61, 5)]

    metric_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    dca_rows: list[dict[str, Any]] = []
    subgroup_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []

    for model in model_order:
        if model not in grouped:
            continue
        rows = grouped[model]
        y = [float(r["target"]) for r in rows]
        logits = [float(r["logit"]) for r in rows]
        prob = _sigmoid(logits)
        auc = _auc(y, logits)
        metric_rows.append(
            {
                "model": model,
                "n": len(y),
                "events": int(sum(y)),
                "auc": f"{auc:.6f}",
                "brier": f"{_brier(y, prob):.6f}",
                "ece_10": f"{_ece(y, prob, 10):.6f}",
                "mean_predicted_risk": f"{sum(prob) / len(prob):.6f}",
                "observed_event_rate": f"{sum(y) / len(y):.6f}",
            }
        )

        for b in range(10):
            low = b / 10
            high = (b + 1) / 10
            idx = [i for i, p in enumerate(prob) if (p >= low and (p < high or b == 9))]
            if not idx:
                continue
            bin_rows.append(
                {
                    "model": model,
                    "bin": b + 1,
                    "low": low,
                    "high": high,
                    "n": len(idx),
                    "mean_predicted": f"{sum(prob[i] for i in idx) / len(idx):.6f}",
                    "observed": f"{sum(y[i] for i in idx) / len(idx):.6f}",
                }
            )

        prevalence = sum(y) / len(y)
        for threshold in thresholds:
            treat_all = prevalence - (1 - prevalence) * threshold / (1 - threshold)
            dca_rows.append(
                {
                    "model": model,
                    "threshold": threshold,
                    "net_benefit": f"{_net_benefit(y, prob, threshold):.6f}",
                    "treat_all": f"{treat_all:.6f}",
                    "treat_none": "0.000000",
                }
            )

        sorted_prob = sorted(prob)
        cut1 = sorted_prob[int(0.50 * (len(sorted_prob) - 1))]
        high_idx = [i for i, p in enumerate(prob) if p >= cut1]
        low_idx = [i for i, p in enumerate(prob) if p < cut1]
        a = sum(y[i] for i in high_idx)
        b = len(high_idx) - a
        c = sum(y[i] for i in low_idx)
        d = len(low_idx) - c
        odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
        risk_rows.append(
            {
                "model": model,
                "cut": "median",
                "threshold": f"{cut1:.6f}",
                "low_n": len(low_idx),
                "low_events": int(c),
                "low_event_rate": f"{c / max(len(low_idx), 1):.6f}",
                "high_n": len(high_idx),
                "high_events": int(a),
                "high_event_rate": f"{a / max(len(high_idx), 1):.6f}",
                "odds_ratio_high_vs_low": f"{odds_ratio:.6f}",
            }
        )

        for field in ["tumor_side", "stage_group", "excel_image_status"]:
            groups = sorted({r.get(field, "") for r in rows if r.get(field, "")})
            for group in groups:
                idx = [i for i, r in enumerate(rows) if r.get(field, "") == group]
                gy = [y[i] for i in idx]
                if len(idx) < 8 or len(set(gy)) < 2:
                    continue
                subgroup_rows.append(
                    {
                        "model": model,
                        "subgroup_type": field,
                        "subgroup": group,
                        "n": len(idx),
                        "events": int(sum(gy)),
                        "auc": f"{_auc(gy, [logits[i] for i in idx]):.6f}",
                    }
                )

    write_csv(out_dir / "calibration_metrics.csv", metric_rows)
    write_csv(out_dir / "calibration_bins.csv", bin_rows)
    write_csv(out_dir / "decision_curve.csv", dca_rows)
    write_csv(out_dir / "risk_group_analysis.csv", risk_rows)
    write_csv(out_dir / "subgroup_auc.csv", subgroup_rows)
    _make_plots(out_dir, metric_rows, bin_rows, dca_rows, logger)
    logger.info("Saved calibration, DCA, risk-group, and subgroup outputs")


def _make_plots(out_dir: Path, metric_rows: list[dict[str, Any]], bin_rows: list[dict[str, Any]], dca_rows: list[dict[str, Any]], logger: Any) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        logger.info("Skipping plots because matplotlib is unavailable: %s", exc)
        return

    models = [row["model"] for row in metric_rows]
    plt.figure(figsize=(5.5, 5))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    for model in models:
        rows = [r for r in bin_rows if r["model"] == model]
        if not rows:
            continue
        x = [float(r["mean_predicted"]) for r in rows]
        y = [float(r["observed"]) for r in rows]
        plt.plot(x, y, marker="o", label=model)
    plt.xlabel("Mean predicted recurrence risk")
    plt.ylabel("Observed recurrence rate")
    plt.title("Calibration curve")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "calibration_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6.5, 4.5))
    for model in models:
        rows = [r for r in dca_rows if r["model"] == model]
        if not rows:
            continue
        plt.plot([float(r["threshold"]) for r in rows], [float(r["net_benefit"]) for r in rows], label=model)
    if dca_rows:
        first_model = dca_rows[0]["model"]
        rows = [r for r in dca_rows if r["model"] == first_model]
        plt.plot([float(r["threshold"]) for r in rows], [float(r["treat_all"]) for r in rows], "k--", label="treat_all")
        plt.plot([float(r["threshold"]) for r in rows], [0.0 for _ in rows], "k:", label="treat_none")
    plt.xlabel("Threshold probability")
    plt.ylabel("Net benefit")
    plt.title("Decision curve analysis")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "decision_curve.png", dpi=200)
    plt.close()


def write_cmpb_results_plan(cfg: dict[str, Any]) -> None:
    out = Path(cfg["output_dir"]) / "results" / "cmpb_results_plan.md"
    text = """# CMPB Results Plan

## Completed core results

1. Dataset/QC table: patient counts, image counts, missing-image patterns, and patient ID mismatches.
2. Fixed-threshold interpretable baseline: DAB-positive immune features with linear recurrence/Cox heads.
3. End-to-end differentiable immune score: learnable marker thresholds and marker-region attention.
4. Nested cross-validation: outer-loop unbiased recurrence predictions with inner-loop hyperparameter selection.
5. Statistical validation: paired permutation tests, label permutation tests, and bootstrap AUC-difference intervals.
6. Clinical utility: calibration metrics, calibration curves, decision-curve analysis, and risk-group analysis.
7. Robustness slices: subgroup AUC by tumor side, stage group, and image-completeness category.

## Recommended paper figures/tables

- Figure 1: workflow schematic from CT/IM IHC images to DAB histograms, learned immune score, and recurrence risk.
- Figure 2: learned marker thresholds and marker-region attention stability across outer folds.
- Figure 3: nested-CV recurrence ROC or AUC comparison across clinical_full, fixed_compact, and e2e_full.
- Figure 4: calibration curve and decision-curve analysis for recurrence.
- Table 1: cohort and image-QC characteristics.
- Table 2: nested-CV model comparison with AUC, bootstrap CI, and permutation p-values.
- Table 3: risk-group and subgroup analysis.

## Still useful if time allows

- Repeat nested CV across 5 random seeds for stability.
- Manual pathology review of failure cases and top high-risk false positives/false negatives.
- External validation or TCGA transcriptomic proxy validation if an external cohort can be obtained.
- Sensitivity to DAB histogram bin count, max image size, and missing marker subsets.
"""
    out.write_text(text, encoding="utf-8")
