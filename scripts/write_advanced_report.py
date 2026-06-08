from __future__ import annotations

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.advanced_report import write_advanced_report
from crc_icm.config import load_config
from crc_icm.logging_utils import setup_logger


def main() -> None:
    cfg = load_config("configs/default.json")
    logger = setup_logger("advanced_report", Path(cfg["output_dir"]) / "logs" / "advanced_report.log")
    write_advanced_report(cfg, logger)


if __name__ == "__main__":
    main()

