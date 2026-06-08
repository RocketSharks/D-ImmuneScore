from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.clinical_sets import run_clinical_set_baselines
from crc_icm.config import ensure_dirs, load_config, set_seed
from crc_icm.logging_utils import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    logger = setup_logger("run_clinical_sets", Path(cfg["output_dir"]) / "logs" / "run_clinical_sets.log")
    run_clinical_set_baselines(cfg, logger)


if __name__ == "__main__":
    main()
