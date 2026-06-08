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
from .experiment import (
    _clinical_features,
    _make_folds,
    _mean_std,
    _num,
    _outcomes,
    _standardize,
)
from .models import LinearRiskModel, binary_metrics, concordance_index, cox_ph_loss


class DifferentiableImmuneEncoder(nn.Module):
    def __init__(
        self,
        markers: list[str],
        regions: list[str],
        bin_centers: torch.Tensor,
        temperature: float = 0.05,
        init_threshold: float = 0.18,
    ) -> None:
        super().__init__()
        self.markers = markers
        self.regions = regions
        self.register_buffer("bin_centers", bin_centers.float())
        max_value = float(bin_centers.max().item())
        init_ratio = min(max(init_threshold / max_value, 1e-4), 1.0 - 1e-4)
        init_raw = math.log(init_ratio / (1.0 - init_ratio))
        self.threshold_raw = nn.Parameter(torch.full((len(markers),), init_raw))
        self.temperature_raw = nn.Parameter(torch.tensor(math.log(math.exp(temperature) - 1.0)))
        self.marker_region_logits = nn.Parameter(torch.zeros(len(markers), len(regions)))

    def forward(self, hist: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        max_value = float(self.bin_centers.max().item())
        thresholds = torch.sigmoid(self.threshold_raw) * max_value
        temp = torch.nn.functional.softplus(self.temperature_raw) + 1e-4
        centers = self.bin_centers.view(1, 1, 1, -1)
        gate = torch.sigmoid((centers - thresholds.view(1, -1, 1, 1)) / temp)
        positive = (hist * gate).sum(dim=-1)
        intensity = (hist * gate * centers).sum(dim=-1) / positive.clamp_min(1e-6)
        positive = positive * mask
        intensity = intensity * mask

        ct = positive[:, :, 0]
        if positive.shape[2] > 1:
            im = positive[:, :, 1]
            both_regions = mask[:, :, 0] * mask[:, :, 1]
            diff = (ct - im) * both_regions
            ratio = ct / (im + 1e-4)
        else:
            diff = torch.zeros_like(ct)
            ratio = torch.zeros_like(ct)

        attention = torch.softmax(self.marker_region_logits.flatten(), dim=0).view_as(self.marker_region_logits)
        weighted_score = (positive * attention.unsqueeze(0) * mask).sum(dim=(1, 2))

        feats = torch.cat(
            [
                positive.flatten(start_dim=1),
                intensity.flatten(start_dim=1),
                diff,
                ratio,
                mask.flatten(start_dim=1),
                weighted_score.unsqueeze(1),
            ],
            dim=1,
        )
        return feats, positive

    def export_parameters(self) -> dict[str, Any]:
        max_value = float(self.bin_centers.max().item())
        thresholds = (torch.sigmoid(self.threshold_raw.detach().cpu()) * max_value).tolist()
        attention = torch.softmax(self.marker_region_logits.detach().cpu().flatten(), dim=0).view(
            len(self.markers), len(self.regions)
        )
        return {
            "thresholds": {m: round(thresholds[i], 5) for i, m in enumerate(self.markers)},
            "temperature": round(float(torch.nn.functional.softplus(self.temperature_raw.detach()).item()), 5),
            "attention": {
                f"{m}_{r}": round(float(attention[i, j].item()), 5)
                for i, m in enumerate(self.markers)
                for j, r in enumerate(self.regions)
            },
        }


class EndToEndRiskModel(nn.Module):
    def __init__(
        self,
        markers: list[str],
        regions: list[str],
        bin_centers: torch.Tensor,
        clinical_dim: int,
        use_clinical: bool,
        hidden_dim: int,
        dropout: float,
        temperature: float,
        init_threshold: float,
    ) -> None:
        super().__init__()
        self.encoder = DifferentiableImmuneEncoder(markers, regions, bin_centers, temperature=temperature, init_threshold=init_threshold)
        self.use_clinical = use_clinical
        immune_dim = len(markers) * len(regions) * 3 + len(markers) * 2 + 1
        in_dim = immune_dim + (clinical_dim if use_clinical else 0)
        if hidden_dim > 0:
            self.head = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.head = nn.Linear(in_dim, 1)

    def forward(self, hist: torch.Tensor, mask: torch.Tensor, clinical: torch.Tensor | None = None) -> torch.Tensor:
        immune, _ = self.encoder(hist, mask)
        if self.use_clinical:
            if clinical is None:
                raise ValueError("Clinical input is required for this model.")
            x = torch.cat([immune, clinical], dim=1)
        else:
            x = immune
        return self.head(x).squeeze(-1)


def _clinical_matrix(rows: list[dict[str, Any]], feature_names: list[str]) -> torch.Tensor:
    vals = [[float(r.get(name, math.nan)) for name in feature_names] for r in rows]
    return torch.tensor(vals, dtype=torch.float32)


def _clinical_feature_sets(columns: list[str]) -> dict[str, list[str]]:
    full = [c for c in columns if c.startswith("clinical_")]
    demographics = ["clinical_age", "clinical_sex_male", "clinical_side_right", "clinical_side_left_rectum"]
    tnm = ["clinical_t_stage", "clinical_n_stage", "clinical_m_stage", "clinical_tnm_stage"]
    basic = [
        "clinical_age",
        "clinical_sex_male",
        "clinical_side_right",
        "clinical_side_left_rectum",
        "clinical_tumor_size",
        "clinical_grade_poor",
        "clinical_t_stage",
        "clinical_n_stage",
        "clinical_m_stage",
        "clinical_tnm_stage",
    ]
    return {
        "none": [],
        "demographics": [c for c in demographics if c in full],
        "tnm": [c for c in tnm if c in full],
        "basic": [c for c in basic if c in full],
        "full": full,
    }


def _build_patient_rows(cfg: dict[str, Any], hist_payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = read_csv(Path(cfg["output_dir"]) / "features" / "patient_features.csv")
    ids_with_hist = set(hist_payload["patient_ids"])
    id_to_i = {pid: i for i, pid in enumerate(hist_payload["patient_ids"])}
    built: list[dict[str, Any]] = []
    for row in rows:
        if row["patient_id"] not in ids_with_hist:
            continue
        data: dict[str, Any] = {"patient_id": row["patient_id"]}
        data["has_hist_core"] = 1.0 if float(hist_payload["mask"][id_to_i[row["patient_id"]]].sum().item()) > 0 else 0.0
        data.update(_outcomes(row))
        data.update(_clinical_features(row))
        built.append(data)
    return built


def _train_one(
    task: str,
    train: dict[str, torch.Tensor],
    test: dict[str, torch.Tensor],
    markers: list[str],
    regions: list[str],
    bin_centers: torch.Tensor,
    clinical_dim: int,
    params: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    model = EndToEndRiskModel(
        markers,
        regions,
        bin_centers,
        clinical_dim=clinical_dim,
        use_clinical=clinical_dim > 0,
        hidden_dim=int(params["hidden_dim"]),
        dropout=float(params["dropout"]),
        temperature=float(params.get("temperature", 0.05)),
        init_threshold=float(params.get("init_threshold", 0.18)),
    )
    if params.get("freeze_thresholds", False):
        model.encoder.threshold_raw.requires_grad_(False)
    if params.get("freeze_attention", False):
        model.encoder.marker_region_logits.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    if task == "recurrence_binary":
        y = train["event"]
        pos = y.sum().clamp_min(1.0)
        neg = (1.0 - y).sum().clamp_min(1.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=neg / pos)

    for _ in range(int(params["epochs"])):
        opt.zero_grad()
        pred = model(train["hist"], train["mask"], train.get("clinical"))
        if task == "os_survival":
            loss = cox_ph_loss(pred, train["time"], train["event"])
        else:
            loss = loss_fn(pred, train["event"])
        l1 = sum(p.abs().sum() for p in (model.parameters() if params.get("l1_scope", "head") == "all" else model.head.parameters()))
        loss = loss + float(params["l1_lambda"]) * l1
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = model(test["hist"], test["mask"], test.get("clinical"))
    return pred, model.encoder.export_parameters()


def _train_clinical_baseline(
    task: str,
    train: dict[str, torch.Tensor],
    test: dict[str, torch.Tensor],
    params: dict[str, Any],
) -> torch.Tensor:
    model = LinearRiskModel(train["clinical"].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    if task == "recurrence_binary":
        y = train["event"]
        pos = y.sum().clamp_min(1.0)
        neg = (1.0 - y).sum().clamp_min(1.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=neg / pos)
    for _ in range(int(params["epochs"])):
        opt.zero_grad()
        pred = model(train["clinical"])
        if task == "os_survival":
            loss = cox_ph_loss(pred, train["time"], train["event"])
        else:
            loss = loss_fn(pred, train["event"])
        l1 = sum(p.abs().sum() for p in model.parameters())
        loss = loss + float(params["l1_lambda"]) * l1
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(test["clinical"])


def _grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = cfg.get("end_to_end", {})
    return [
        {
            "lr": lr,
            "weight_decay": wd,
            "l1_lambda": l1,
            "hidden_dim": hidden,
            "dropout": dropout,
            "epochs": int(defaults.get("epochs", 600)),
            "temperature": temperature,
            "init_threshold": init_threshold,
            "l1_scope": l1_scope,
        }
        for lr in defaults.get("lr", [0.01, 0.005])
        for wd in defaults.get("weight_decay", [0.001])
        for l1 in defaults.get("l1_lambda", [0.0001, 0.001])
        for hidden in defaults.get("hidden_dim", [0, 8])
        for dropout in defaults.get("dropout", [0.0])
        for temperature in defaults.get("temperature", [0.05])
        for init_threshold in defaults.get("init_threshold", [0.18])
        for l1_scope in defaults.get("l1_scope", ["head"])
    ]


def run_end_to_end_experiment(cfg: dict[str, Any], logger: Any) -> None:
    out_dir = Path(cfg["output_dir"])
    payload = torch.load(out_dir / "features" / "patient_dab_histograms.pt", map_location="cpu")
    patient_ids = payload["patient_ids"]
    id_to_i = {pid: i for i, pid in enumerate(patient_ids)}
    rows = _build_patient_rows(cfg, payload)
    all_clinical_columns = sorted({k for r in rows for k in r if k.startswith("clinical_")})
    clinical_sets = _clinical_feature_sets(all_clinical_columns)
    param_grid = _grid(cfg)

    summary_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    best_params_rows: list[dict[str, Any]] = []

    for task in ["os_survival", "recurrence_binary"]:
        if task == "os_survival":
            eligible = [r for r in rows if r["has_hist_core"] == 1.0 and not math.isnan(r["os_time"]) and not math.isnan(r["os_event"])]
            labels = [int(r["os_event"]) for r in eligible]
        else:
            eligible = [r for r in rows if r["has_hist_core"] == 1.0 and not math.isnan(r["recurrence_event"])]
            labels = [int(r["recurrence_event"]) for r in eligible]
        folds = _make_folds(labels, int(cfg["experiment"]["folds"]), int(cfg["seed"]))
        logger.info("E2E task %s eligible=%d events=%s", task, len(eligible), dict(Counter(labels)))

        for clinical_name, clinical_features in clinical_sets.items():
            setting_scores: list[tuple[float, dict[str, Any], list[float]]] = []
            setting_predictions: dict[str, list[dict[str, Any]]] = {}
            setting_exports: dict[str, dict[str, Any]] = {}
            for param_i, params in enumerate(param_grid):
                fold_scores: list[float] = []
                pred_rows: list[dict[str, Any]] = []
                exports: list[dict[str, Any]] = []
                for fold_id, test_idx in enumerate(folds, start=1):
                    test_set = set(test_idx)
                    train_idx = [i for i in range(len(eligible)) if i not in test_set]
                    train_rows = [eligible[i] for i in train_idx]
                    test_rows = [eligible[i] for i in test_idx]
                    train_ids = [id_to_i[r["patient_id"]] for r in train_rows]
                    test_ids = [id_to_i[r["patient_id"]] for r in test_rows]
                    train: dict[str, torch.Tensor] = {
                        "hist": payload["hist"][train_ids],
                        "mask": payload["mask"][train_ids],
                    }
                    test: dict[str, torch.Tensor] = {
                        "hist": payload["hist"][test_ids],
                        "mask": payload["mask"][test_ids],
                    }
                    if clinical_features:
                        train_c = _clinical_matrix(train_rows, clinical_features)
                        test_c = _clinical_matrix(test_rows, clinical_features)
                        train["clinical"], test["clinical"] = _standardize(train_c, test_c)
                    if task == "os_survival":
                        train["time"] = torch.tensor([r["os_time"] for r in train_rows], dtype=torch.float32)
                        train["event"] = torch.tensor([r["os_event"] for r in train_rows], dtype=torch.float32)
                        test["time"] = torch.tensor([r["os_time"] for r in test_rows], dtype=torch.float32)
                        test["event"] = torch.tensor([r["os_event"] for r in test_rows], dtype=torch.float32)
                    else:
                        train["event"] = torch.tensor([r["recurrence_event"] for r in train_rows], dtype=torch.float32)
                        test["event"] = torch.tensor([r["recurrence_event"] for r in test_rows], dtype=torch.float32)

                    pred, export = _train_one(
                        task,
                        train,
                        test,
                        payload["markers"],
                        payload["regions"],
                        payload["bin_centers"],
                        clinical_dim=len(clinical_features),
                        params=params,
                    )
                    exports.append(export)
                    if task == "os_survival":
                        score = concordance_index(test["time"], test["event"], pred)
                        for row, p in zip(test_rows, pred.tolist()):
                            pred_rows.append(
                                {
                                    "task": task,
                                    "clinical_set": clinical_name,
                                    "param_id": param_i,
                                    "fold": fold_id,
                                    "patient_id": row["patient_id"],
                                    "target_time": row["os_time"],
                                    "target_event": row["os_event"],
                                    "prediction": p,
                                }
                            )
                    else:
                        metrics = binary_metrics(test["event"], pred)
                        score = metrics["auc"]
                        for row, p in zip(test_rows, pred.tolist()):
                            pred_rows.append(
                                {
                                    "task": task,
                                    "clinical_set": clinical_name,
                                    "param_id": param_i,
                                    "fold": fold_id,
                                    "patient_id": row["patient_id"],
                                    "target_event": row["recurrence_event"],
                                    "prediction": p,
                                }
                            )
                    fold_scores.append(score)
                mean, _ = _mean_std(fold_scores)
                setting_scores.append((mean, params, fold_scores))
                key = f"{param_i}"
                setting_predictions[key] = pred_rows
                setting_exports[key] = {"exports": exports, "params": params}

            best_i, (best_mean, best_params, best_folds) = max(enumerate(setting_scores), key=lambda x: x[1][0])
            mean, std = _mean_std(best_folds)
            metric = "c_index" if task == "os_survival" else "auc"
            summary_rows.append(
                {
                    "task": task,
                    "model": "end_to_end_learned_immunoscore",
                    "clinical_set": clinical_name,
                    "n_patients": len(eligible),
                    "n_clinical_features": len(clinical_features),
                    "metric": metric,
                    "mean": f"{mean:.4f}",
                    "std": f"{std:.4f}",
                    "fold_values": json.dumps([round(v, 4) for v in best_folds]),
                    "best_param_id": best_i,
                    "best_params": json.dumps(best_params),
                }
            )
            prediction_rows.extend(setting_predictions[str(best_i)])
            best_params_rows.append(
                {
                    "task": task,
                    "clinical_set": clinical_name,
                    "best_param_id": best_i,
                    "best_mean": f"{best_mean:.4f}",
                    "params": json.dumps(best_params),
                    "encoder_exports": json.dumps(setting_exports[str(best_i)]["exports"]),
                }
            )
            logger.info("E2E %s | %s | %s %.4f +/- %.4f", task, clinical_name, metric, mean, std)

    write_csv(out_dir / "results" / "e2e_cv_summary.csv", summary_rows)
    write_csv(out_dir / "results" / "e2e_fold_predictions.csv", prediction_rows)
    write_csv(out_dir / "results" / "e2e_best_params.csv", best_params_rows)
    logger.info("Saved E2E summaries to %s", out_dir / "results" / "e2e_cv_summary.csv")
