from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg_path = Path(path).resolve()
    data_root = Path(cfg.get("data_root", "."))
    if not data_root.is_absolute():
        data_root = (cfg_path.parent.parent / data_root).resolve()
    cfg["data_root"] = str(data_root)
    output_dir = Path(cfg.get("output_dir", "outputs"))
    if not output_dir.is_absolute():
        output_dir = (data_root / output_dir).resolve()
    cfg["output_dir"] = str(output_dir)
    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    root = Path(cfg["output_dir"])
    for name in ["logs", "manifests", "features", "results"]:
        (root / name).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
