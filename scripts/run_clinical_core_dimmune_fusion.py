from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.config import ensure_dirs, load_config, set_seed
from crc_icm.logging_utils import setup_logger
from crc_icm.supplementary_experiments import run_clinical_core_dimmune_fusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    logger = setup_logger("clinical_core_dimmune_fusion", Path(cfg["output_dir"]) / "logs" / "clinical_core_dimmune_fusion.log")
    run_clinical_core_dimmune_fusion(cfg, logger)
    logger.info("Clinical-core D-ImmuneScore fusion experiments complete")


if __name__ == "__main__":
    main()
