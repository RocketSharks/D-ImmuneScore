from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.config import ensure_dirs, load_config, set_seed
from crc_icm.logging_utils import setup_logger
from crc_icm.validation_suite import (
    run_calibration_dca,
    run_nested_cv,
    run_statistical_validation,
    run_subset_nested_cv,
    write_cmpb_results_plan,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--skip-nested", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    logger = setup_logger("validation_suite", Path(cfg["output_dir"]) / "logs" / "validation_suite.log")
    if not args.skip_nested:
        run_nested_cv(cfg, logger)
        run_subset_nested_cv(cfg, logger)
    run_statistical_validation(cfg, logger)
    run_calibration_dca(cfg, logger)
    write_cmpb_results_plan(cfg)
    logger.info("Validation suite finished")


if __name__ == "__main__":
    main()
