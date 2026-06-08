from __future__ import annotations

from pathlib import Path
from typing import Any

from .csv_utils import read_csv


def _read(path: Path) -> list[dict[str, str]]:
    return read_csv(path) if path.exists() else []


def _plot_repeated(out_dir: Path, rows: list[dict[str, str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for subset in sorted({r["subset"] for r in rows}):
        sr = [r for r in rows if r["subset"] == subset]
        plt.figure(figsize=(7.0, 4.4))
        x = list(range(len(sr)))
        plt.bar(x, [float(r["mean_of_seed_means"]) for r in sr], yerr=[float(r["std_of_seed_means"]) for r in sr], capsize=4)
        plt.xticks(x, [r["model"] for r in sr], rotation=35, ha="right")
        plt.ylabel("Repeated nested-CV AUC")
        plt.title(f"Stability across random seeds: {subset}")
        plt.ylim(0.45, 1.0)
        plt.tight_layout()
        plt.savefig(out_dir / f"advanced_repeated_cv_{subset}.png", dpi=220)
        plt.close()


def _plot_ablation(out_dir: Path, rows: list[dict[str, str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for subset in sorted({r["subset"] for r in rows}):
        sr = [r for r in rows if r["subset"] == subset]
        sr.sort(key=lambda r: float(r["mean"]))
        plt.figure(figsize=(7.2, 7.2))
        y = list(range(len(sr)))
        plt.barh(y, [float(r["mean"]) for r in sr], xerr=[float(r["std"]) for r in sr], capsize=3)
        plt.yticks(y, [r["model"] for r in sr])
        plt.xlabel("Nested-CV AUC")
        plt.title(f"Ablation study: {subset}")
        plt.xlim(0.3, 1.0)
        plt.tight_layout()
        plt.savefig(out_dir / f"advanced_ablation_{subset}.png", dpi=220)
        plt.close()


def _plot_dfs(out_dir: Path, rows: list[dict[str, str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    for subset in sorted({r["subset"] for r in rows}):
        sr = [r for r in rows if r["subset"] == subset]
        plt.figure(figsize=(7.0, 4.4))
        x = list(range(len(sr)))
        plt.bar(x, [float(r["mean"]) for r in sr], yerr=[float(r["std"]) for r in sr], capsize=4)
        plt.xticks(x, [r["model"] for r in sr], rotation=35, ha="right")
        plt.ylabel("Nested-CV C-index")
        plt.title(f"DFS Cox survival analysis: {subset}")
        plt.ylim(0.35, 1.0)
        plt.tight_layout()
        plt.savefig(out_dir / f"advanced_dfs_summary_{subset}.png", dpi=220)
        plt.close()


def write_advanced_report(cfg: dict[str, Any], logger: Any) -> None:
    out_dir = Path(cfg["output_dir"]) / "results"
    repeated = _read(out_dir / "advanced_repeated_cv_aggregate.csv")
    ablation = _read(out_dir / "advanced_ablation_summary.csv")
    calibration = _read(out_dir / "advanced_calibration_metrics.csv")
    dfs = _read(out_dir / "advanced_dfs_summary.csv")
    image = _read(out_dir / "advanced_image_signal_summary.csv")

    _plot_repeated(out_dir, repeated)
    _plot_ablation(out_dir, ablation)
    _plot_dfs(out_dir, dfs)

    lines: list[str] = [
        "# Advanced Validation Report",
        "",
        "## Repeated Nested CV",
        "",
        "| Subset | Model | Metric | Mean across seeds | SD across seeds | Seed values |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in repeated:
        lines.append(
            f"| {row['subset']} | {row['model']} | {row['metric']} | {float(row['mean_of_seed_means']):.3f} | "
            f"{float(row['std_of_seed_means']):.3f} | {row['seed_values']} |"
        )

    lines.extend(["", "## Ablation Study", "", "| Subset | Model | AUC mean | AUC SD | Fold values |", "|---|---|---:|---:|---|"])
    for row in ablation:
        lines.append(f"| {row['subset']} | {row['model']} | {float(row['mean']):.3f} | {float(row['std']):.3f} | {row['fold_values']} |")

    lines.extend(["", "## Nested Calibration", "", "| Model | Variant | AUC | Brier | ECE-10 | Mean predicted risk |", "|---|---|---:|---:|---:|---:|"])
    for row in calibration:
        lines.append(
            f"| {row['model']} | {row['variant']} | {float(row['auc']):.3f} | {float(row['brier']):.3f} | "
            f"{float(row['ece_10']):.3f} | {float(row['mean_predicted_risk']):.3f} |"
        )

    lines.extend(["", "## DFS Cox Survival Analysis", "", "| Subset | Model | N | Events | C-index mean | C-index SD |", "|---|---|---:|---:|---:|---:|"])
    for row in dfs:
        lines.append(
            f"| {row['subset']} | {row['model']} | {row['n_patients']} | {row['n_events']} | "
            f"{float(row['mean']):.3f} | {float(row['std']):.3f} |"
        )

    lines.extend(["", "## Image-Only Signal Evidence", "", "| Marker | Region | N | Events | Cohen d | Single-feature AUC |", "|---|---|---:|---:|---:|---:|"])
    for row in image[:12]:
        lines.append(
            f"| {row['marker']} | {row['region']} | {row['n']} | {row['events']} | "
            f"{float(row['cohen_d_event_minus_nonevent']):.3f} | {float(row['single_feature_auc']):.3f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Repeated nested CV confirms that the full clinical model remains the strongest benchmark overall.",
            "- D-ImmuneScore with clinical fusion is consistently above TNM-only in the full cohort, but not consistently superior to compact fixed immune-clinical features in stage 0-III disease.",
            "- Image-only models are weak and unstable, which argues against a pure image-only claim on CRC-ICM-v1.",
            "- Region-specific fusion models, especially CT-only and IM-only variants, provide the strongest ablation evidence that IHC image information can complement clinical variables.",
            "- Nested Platt calibration improves Brier score and ECE for D-ImmuneScore, but absolute risk calibration remains sample-size limited.",
            "- DFS Cox analysis supports D-ImmuneScore as a secondary survival endpoint model, with C-index below clinical_full but above TNM/fixed_compact in both full and stage 0-III cohorts.",
        ]
    )
    (out_dir / "advanced_validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved advanced report to %s", out_dir / "advanced_validation_report.md")

