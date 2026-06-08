from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .csv_utils import read_csv, write_csv
from .end_to_end import _clinical_feature_sets, _clinical_matrix, _grid
from .experiment import _clinical_features, _make_folds, _mean_std, _outcomes, _standardize
from .models import LinearRiskModel, binary_metrics, concordance_index, cox_ph_loss


def _build_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    payload = torch.load(Path(cfg["output_dir"]) / "features" / "patient_dab_histograms.pt", map_location="cpu")
    id_to_i = {pid: i for i, pid in enumerate(payload["patient_ids"])}
    patient_rows = read_csv(Path(cfg["output_dir"]) / "features" / "patient_features.csv")
    rows: list[dict[str, Any]] = []
    for row in patient_rows:
        if row["patient_id"] not in id_to_i:
            continue
        if float(payload["mask"][id_to_i[row["patient_id"]]].sum().item()) <= 0:
            continue
        data: dict[str, Any] = {"patient_id": row["patient_id"]}
        data.update(_outcomes(row))
        data.update(_clinical_features(row))
        rows.append(data)
    return rows


def _train(
    task: str,
    train_x: torch.Tensor,
    train_time: torch.Tensor | None,
    train_event: torch.Tensor,
    test_x: torch.Tensor,
    params: dict[str, Any],
) -> torch.Tensor:
    model = LinearRiskModel(train_x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    if task == "recurrence_binary":
        pos = train_event.sum().clamp_min(1.0)
        neg = (1.0 - train_event).sum().clamp_min(1.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=neg / pos)
    for _ in range(int(params["epochs"])):
        opt.zero_grad()
        pred = model(train_x)
        if task == "os_survival":
            loss = cox_ph_loss(pred, train_time, train_event)
        else:
            loss = loss_fn(pred, train_event)
        loss = loss + float(params["l1_lambda"]) * sum(p.abs().sum() for p in model.parameters())
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(test_x)


def run_clinical_set_baselines(cfg: dict[str, Any], logger: Any) -> None:
    rows = _build_rows(cfg)
    all_cols = sorted({k for r in rows for k in r if k.startswith("clinical_")})
    clinical_sets = {k: v for k, v in _clinical_feature_sets(all_cols).items() if v}
    param_grid = _grid(cfg)
    summary: list[dict[str, Any]] = []

    for task in ["os_survival", "recurrence_binary"]:
        if task == "os_survival":
            eligible = [r for r in rows if not math.isnan(r["os_time"]) and not math.isnan(r["os_event"])]
            labels = [int(r["os_event"]) for r in eligible]
        else:
            eligible = [r for r in rows if not math.isnan(r["recurrence_event"])]
            labels = [int(r["recurrence_event"]) for r in eligible]
        folds = _make_folds(labels, int(cfg["experiment"]["folds"]), int(cfg["seed"]))
        logger.info("Clinical-set task %s eligible=%d events=%s", task, len(eligible), dict(Counter(labels)))

        for name, features in clinical_sets.items():
            best_mean = -1.0
            best_std = 0.0
            best_values: list[float] = []
            best_params: dict[str, Any] = {}
            for params in param_grid:
                scores: list[float] = []
                for fold_id, test_idx in enumerate(folds, start=1):
                    test_set = set(test_idx)
                    train_rows = [eligible[i] for i in range(len(eligible)) if i not in test_set]
                    test_rows = [eligible[i] for i in test_idx]
                    train_x = _clinical_matrix(train_rows, features)
                    test_x = _clinical_matrix(test_rows, features)
                    train_x, test_x = _standardize(train_x, test_x)
                    if task == "os_survival":
                        train_time = torch.tensor([r["os_time"] for r in train_rows], dtype=torch.float32)
                        train_event = torch.tensor([r["os_event"] for r in train_rows], dtype=torch.float32)
                        test_time = torch.tensor([r["os_time"] for r in test_rows], dtype=torch.float32)
                        test_event = torch.tensor([r["os_event"] for r in test_rows], dtype=torch.float32)
                        pred = _train(task, train_x, train_time, train_event, test_x, params)
                        scores.append(concordance_index(test_time, test_event, pred))
                    else:
                        train_event = torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32)
                        test_event = torch.tensor([r["recurrence_event"] for r in test_rows], dtype=torch.float32)
                        pred = _train(task, train_x, None, train_event, test_x, params)
                        scores.append(binary_metrics(test_event, pred)["auc"])
                mean, std = _mean_std(scores)
                if mean > best_mean:
                    best_mean, best_std, best_values, best_params = mean, std, scores, params
            metric = "c_index" if task == "os_survival" else "auc"
            summary.append(
                {
                    "task": task,
                    "model": "clinical_set_baseline",
                    "clinical_set": name,
                    "n_patients": len(eligible),
                    "n_clinical_features": len(features),
                    "metric": metric,
                    "mean": f"{best_mean:.4f}",
                    "std": f"{best_std:.4f}",
                    "fold_values": json.dumps([round(v, 4) for v in best_values]),
                    "best_params": json.dumps(best_params),
                }
            )
            logger.info("Clinical-set %s | %s | %s %.4f +/- %.4f", task, name, metric, best_mean, best_std)

    out_path = Path(cfg["output_dir"]) / "results" / "clinical_set_cv_summary.csv"
    write_csv(out_path, summary)
    logger.info("Saved clinical-set summary to %s", out_path)
