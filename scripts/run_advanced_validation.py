from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.advanced_validation import (
    run_ablation_study,
    run_dfs_survival,
    run_image_signal_evidence,
    run_nested_calibration,
    run_repeated_nested_cv,
)
from crc_icm.config import ensure_dirs, load_config, set_seed
from crc_icm.logging_utils import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--only", choices=["all", "repeated", "ablation", "calibration", "dfs", "image"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    logger = setup_logger("advanced_validation", Path(cfg["output_dir"]) / "logs" / "advanced_validation.log")
    if args.only in {"all", "repeated"}:
        run_repeated_nested_cv(cfg, logger)
    if args.only in {"all", "ablation"}:
        run_ablation_study(cfg, logger)
    if args.only in {"all", "calibration"}:
        run_nested_calibration(cfg, logger)
    if args.only in {"all", "dfs"}:
        run_dfs_survival(cfg, logger)
    if args.only in {"all", "image"}:
        run_image_signal_evidence(cfg, logger)
    logger.info("Advanced validation finished")


if __name__ == "__main__":
    main()

