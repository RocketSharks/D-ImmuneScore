from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from .csv_utils import read_csv, write_csv


def _float(value: Any) -> float:
    try:
        if value in {"", "N/A", "Unknown", None}:
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    x = torch.tensor(values, dtype=torch.float32)
    return float(x.mean()), float(x.std(unbiased=False))


def _sigmoid(values: list[float]) -> list[float]:
    return torch.sigmoid(torch.tensor(values, dtype=torch.float32)).tolist()


def _roc_curve(y: list[int], scores: list[float]) -> tuple[list[dict[str, Any]], float]:
    pairs = sorted(zip(scores, y), key=lambda x: x[0], reverse=True)
    pos = sum(y)
    neg = len(y) - pos
    tp = 0
    fp = 0
    points = [{"threshold": "inf", "fpr": 0.0, "tpr": 0.0}]
    last_score = None
    for score, label in pairs:
        if last_score is not None and score != last_score:
            points.append({"threshold": last_score, "fpr": fp / max(neg, 1), "tpr": tp / max(pos, 1)})
        tp += int(label == 1)
        fp += int(label == 0)
        last_score = score
    if last_score is not None:
        points.append({"threshold": last_score, "fpr": fp / max(neg, 1), "tpr": tp / max(pos, 1)})
    points.append({"threshold": "-inf", "fpr": 1.0, "tpr": 1.0})

    auc = 0.0
    for a, b in zip(points, points[1:]):
        auc += (b["fpr"] - a["fpr"]) * (a["tpr"] + b["tpr"]) / 2
    return points, auc


def _pr_curve(y: list[int], scores: list[float]) -> tuple[list[dict[str, Any]], float]:
    pairs = sorted(zip(scores, y), key=lambda x: x[0], reverse=True)
    pos = sum(y)
    tp = 0
    fp = 0
    points = [{"threshold": "inf", "recall": 0.0, "precision": 1.0}]
    for score, label in pairs:
        tp += int(label == 1)
        fp += int(label == 0)
        recall = tp / max(pos, 1)
        precision = tp / max(tp + fp, 1)
        points.append({"threshold": score, "recall": recall, "precision": precision})

    auprc = 0.0
    prev_recall = 0.0
    for p in points[1:]:
        auprc += (p["recall"] - prev_recall) * p["precision"]
        prev_recall = p["recall"]
    return points, auprc


def _model_predictions(out_dir: Path) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(out_dir / "nested_cv_predictions.csv"):
        grouped[row["model"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["patient_id"])
    return dict(grouped)


def _plot_curves(out_dir: Path, roc_rows: list[dict[str, Any]], pr_rows: list[dict[str, Any]], models: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    plt.figure(figsize=(5.8, 5.2))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
    for model in models:
        rows = [r for r in roc_rows if r["model"] == model]
        if not rows:
            continue
        plt.plot([float(r["fpr"]) for r in rows], [float(r["tpr"]) for r in rows], label=model)
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title("Nested-CV ROC curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve_nested.png", dpi=220)
    plt.close()

    plt.figure(figsize=(5.8, 5.2))
    for model in models:
        rows = [r for r in pr_rows if r["model"] == model]
        if not rows:
            continue
        plt.plot([float(r["recall"]) for r in rows], [float(r["precision"]) for r in rows], label=model)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Nested-CV precision-recall curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "precision_recall_curve_nested.png", dpi=220)
    plt.close()


def make_curve_outputs(cfg: dict[str, Any]) -> None:
    out_dir = Path(cfg["output_dir"]) / "results"
    models = ["clinical_full", "clinical_tnm", "fixed_compact", "e2e_full"]
    grouped = _model_predictions(out_dir)
    roc_rows: list[dict[str, Any]] = []
    pr_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for model in models:
        rows = grouped.get(model, [])
        if not rows:
            continue
        y = [int(float(r["target"])) for r in rows]
        scores = [float(r["logit"]) for r in rows]
        probs = _sigmoid(scores)
        roc, auc = _roc_curve(y, scores)
        pr, auprc = _pr_curve(y, scores)
        prevalence = sum(y) / max(len(y), 1)
        for row in roc:
            roc_rows.append({"model": model, **row})
        for row in pr:
            pr_rows.append({"model": model, **row})
        summary_rows.append(
            {
                "model": model,
                "n": len(y),
                "events": sum(y),
                "prevalence": f"{prevalence:.6f}",
                "auc": f"{auc:.6f}",
                "auprc": f"{auprc:.6f}",
                "mean_probability": f"{sum(probs) / len(probs):.6f}",
            }
        )
    write_csv(out_dir / "curve_metrics.csv", summary_rows)
    write_csv(out_dir / "roc_curve_nested.csv", roc_rows)
    write_csv(out_dir / "precision_recall_curve_nested.csv", pr_rows)
    _plot_curves(out_dir, roc_rows, pr_rows, models)


def _parse_encoder_table(path: Path, cohort_name: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = read_csv(path)
    values: list[dict[str, Any]] = []
    for row in rows:
        if row.get("model") != "e2e_full":
            continue
        export_text = row.get("encoder_export", "")
        if not export_text or export_text == "{}":
            continue
        try:
            export = json.loads(export_text)
        except json.JSONDecodeError:
            continue
        fold = int(row["outer_fold"])
        scope = row.get("subset", cohort_name)
        cohort = scope if scope else cohort_name
        for marker, value in export.get("thresholds", {}).items():
            values.append(
                {
                    "cohort": cohort,
                    "quantity": "threshold",
                    "name": marker,
                    "outer_fold": fold,
                    "value": float(value),
                }
            )
        for name, value in export.get("attention", {}).items():
            values.append(
                {
                    "cohort": cohort,
                    "quantity": "attention",
                    "name": name,
                    "outer_fold": fold,
                    "value": float(value),
                }
            )
        if "temperature" in export:
            values.append(
                {
                    "cohort": cohort,
                    "quantity": "temperature",
                    "name": "soft_gate_temperature",
                    "outer_fold": fold,
                    "value": float(export["temperature"]),
                }
            )
    return values


def _plot_encoder_summary(out_dir: Path, summary_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    for cohort in sorted({r["cohort"] for r in summary_rows}):
        threshold = [r for r in summary_rows if r["cohort"] == cohort and r["quantity"] == "threshold"]
        attention = [r for r in summary_rows if r["cohort"] == cohort and r["quantity"] == "attention"]
        if not threshold and not attention:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        threshold.sort(key=lambda r: float(r["mean"]), reverse=True)
        axes[0].bar([r["name"] for r in threshold], [float(r["mean"]) for r in threshold])
        axes[0].errorbar(
            [r["name"] for r in threshold],
            [float(r["mean"]) for r in threshold],
            yerr=[float(r["std"]) for r in threshold],
            fmt="none",
            ecolor="black",
            linewidth=1,
        )
        axes[0].set_ylabel("DAB threshold")
        axes[0].set_title("Learned thresholds")
        axes[0].tick_params(axis="x", rotation=45)

        attention.sort(key=lambda r: float(r["mean"]), reverse=True)
        top = attention[:12]
        axes[1].bar([r["name"] for r in top], [float(r["mean"]) for r in top])
        axes[1].errorbar(
            [r["name"] for r in top],
            [float(r["mean"]) for r in top],
            yerr=[float(r["std"]) for r in top],
            fmt="none",
            ecolor="black",
            linewidth=1,
        )
        axes[1].set_ylabel("Attention weight")
        axes[1].set_title("Marker-region attention")
        axes[1].tick_params(axis="x", rotation=60)
        fig.suptitle(f"Encoder stability: {cohort}")
        fig.tight_layout()
        fig.savefig(out_dir / f"encoder_stability_{cohort}.png", dpi=220)
        plt.close(fig)


def make_encoder_outputs(cfg: dict[str, Any]) -> None:
    out_dir = Path(cfg["output_dir"]) / "results"
    values = _parse_encoder_table(out_dir / "nested_cv_selected_params.csv", "full_cohort")
    values.extend(_parse_encoder_table(out_dir / "subset_nested_cv_selected_params.csv", "subset"))
    write_csv(out_dir / "learned_encoder_values.csv", values)

    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in values:
        grouped[(row["cohort"], row["quantity"], row["name"])].append(float(row["value"]))

    summary_rows: list[dict[str, Any]] = []
    for (cohort, quantity, name), vals in sorted(grouped.items()):
        mean, std = _mean_std(vals)
        summary_rows.append(
            {
                "cohort": cohort,
                "quantity": quantity,
                "name": name,
                "n_folds": len(vals),
                "mean": f"{mean:.6f}",
                "std": f"{std:.6f}",
                "min": f"{min(vals):.6f}",
                "max": f"{max(vals):.6f}",
            }
        )
    write_csv(out_dir / "learned_encoder_summary.csv", summary_rows)
    _plot_encoder_summary(out_dir, summary_rows)


def make_failure_case_outputs(cfg: dict[str, Any]) -> None:
    out_dir = Path(cfg["output_dir"]) / "results"
    grouped = _model_predictions(out_dir)
    clinical = {r["patient_id"]: r for r in grouped.get("clinical_full", [])}
    e2e = {r["patient_id"]: r for r in grouped.get("e2e_full", [])}
    manifest = {r["patient_id"]: r for r in read_csv(Path(cfg["output_dir"]) / "features" / "patient_features.csv")}
    rows: list[dict[str, Any]] = []
    for pid in sorted(set(clinical) & set(e2e)):
        c = clinical[pid]
        e = e2e[pid]
        target = int(float(c["target"]))
        c_prob = float(c["probability"])
        e_prob = float(e["probability"])
        row = manifest.get(pid, {})
        rows.append(
            {
                "patient_id": pid,
                "target_recurrence": target,
                "clinical_probability": f"{c_prob:.6f}",
                "e2e_probability": f"{e_prob:.6f}",
                "absolute_probability_gap": f"{abs(e_prob - c_prob):.6f}",
                "e2e_rank_error_score": f"{e_prob if target == 0 else 1.0 - e_prob:.6f}",
                "clinical_rank_error_score": f"{c_prob if target == 0 else 1.0 - c_prob:.6f}",
                "age": row.get("age", ""),
                "sex": row.get("sex", ""),
                "tnm_stage": row.get("tnm_stage", ""),
                "tumor_side": row.get("tumor_side", ""),
                "tumor_size_cm": row.get("tumor_size_cm", ""),
                "histological_grade": row.get("histological_grade", ""),
                "excel_image_status": row.get("excel_image_status", ""),
                "n_core_model_images": row.get("n_core_model_images", ""),
                "n_markers": row.get("n_markers", ""),
            }
        )
    rows.sort(key=lambda r: float(r["e2e_rank_error_score"]), reverse=True)
    write_csv(out_dir / "e2e_failure_case_review.csv", rows)


def make_cohort_outputs(cfg: dict[str, Any]) -> None:
    out_dir = Path(cfg["output_dir"]) / "results"
    rows = read_csv(Path(cfg["output_dir"]) / "features" / "patient_features.csv")
    primary_ids = {
        r["patient_id"]
        for r in read_csv(out_dir / "nested_cv_predictions.csv")
        if r.get("model") == "clinical_full"
    }
    recurrence_rows = [r for r in rows if r.get("patient_id") in primary_ids]
    image_rows = [r for r in rows if r.get("has_image_dir") == "True"]

    def count(field: str, source: list[dict[str, str]]) -> list[dict[str, Any]]:
        return [
            {"section": field, "level": k, "n": v, "percent": f"{100 * v / max(len(source), 1):.2f}"}
            for k, v in sorted(Counter(r.get(field, "") for r in source).items())
        ]

    ages = [_float(r.get("age")) for r in recurrence_rows]
    ages = [a for a in ages if not math.isnan(a)]
    sizes = [_float(r.get("tumor_size_cm")) for r in recurrence_rows]
    sizes = [s for s in sizes if not math.isnan(s)]
    age_mean, age_std = _mean_std(ages)
    size_mean, size_std = _mean_std(sizes)

    summary_rows: list[dict[str, Any]] = [
        {"section": "cohort", "level": "clinical_patients", "n": len(rows), "percent": ""},
        {"section": "cohort", "level": "patients_with_image_directory", "n": len(image_rows), "percent": ""},
        {"section": "cohort", "level": "recurrence_model_patients", "n": len(recurrence_rows), "percent": ""},
        {
            "section": "cohort",
            "level": "recurrence_events",
            "n": sum(1 for r in recurrence_rows if r.get("recurrence") == "Yes"),
            "percent": f"{100 * sum(1 for r in recurrence_rows if r.get('recurrence') == 'Yes') / max(len(recurrence_rows), 1):.2f}",
        },
        {"section": "continuous", "level": "age_mean_sd", "n": f"{age_mean:.2f} +/- {age_std:.2f}", "percent": ""},
        {"section": "continuous", "level": "tumor_size_mean_sd", "n": f"{size_mean:.2f} +/- {size_std:.2f}", "percent": ""},
    ]
    for field in ["sex", "tumor_side", "tnm_stage", "histological_grade", "excel_image_status"]:
        summary_rows.extend(count(field, recurrence_rows))
    for marker in ["cd3", "cd8", "cd45ro", "pd1", "lag3", "tim3"]:
        available = sum(1 for r in recurrence_rows if r.get(f"has_{marker}_ct") == "True" and r.get(f"has_{marker}_im") == "True")
        summary_rows.append(
            {
                "section": "marker_ct_im_available",
                "level": marker.upper(),
                "n": available,
                "percent": f"{100 * available / max(len(recurrence_rows), 1):.2f}",
            }
        )
    write_csv(out_dir / "cohort_characteristics.csv", summary_rows)


def make_all_paper_outputs(cfg: dict[str, Any]) -> None:
    make_curve_outputs(cfg)
    make_encoder_outputs(cfg)
    make_failure_case_outputs(cfg)
    make_cohort_outputs(cfg)
