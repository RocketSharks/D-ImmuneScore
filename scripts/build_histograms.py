from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.config import ensure_dirs, load_config
from crc_icm.histograms import build_patient_histograms
from crc_icm.logging_utils import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    logger = setup_logger("build_histograms", Path(cfg["output_dir"]) / "logs" / "build_histograms.log")
    build_patient_histograms(cfg, logger)


if __name__ == "__main__":
    main()
