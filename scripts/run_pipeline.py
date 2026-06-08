from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.config import ensure_dirs, load_config, set_seed
from crc_icm.features import build_patient_feature_table, extract_image_features
from crc_icm.logging_utils import setup_logger
from crc_icm.manifest import build_manifest
from crc_icm.experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    logger = setup_logger("pipeline", Path(cfg["output_dir"]) / "logs" / "pipeline.log")
    logger.info("Starting CRC-ICM direction-1 pipeline")
    build_manifest(cfg, logger)
    extract_image_features(cfg, logger)
    build_patient_feature_table(cfg, logger)
    run_experiment(cfg, logger)
    logger.info("Pipeline finished")


if __name__ == "__main__":
    main()
