from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from crc_icm.config import load_config
from crc_icm.logging_utils import setup_logger
from crc_icm.paper_outputs import make_all_paper_outputs


def main() -> None:
    cfg = load_config(Path("configs/default.json"))
    logger = setup_logger("paper_outputs", Path(cfg["output_dir"]) / "logs" / "paper_outputs.log")
    logger.info("Generating manuscript-oriented secondary outputs")
    make_all_paper_outputs(cfg)
    logger.info("Done")


if __name__ == "__main__":
    main()
