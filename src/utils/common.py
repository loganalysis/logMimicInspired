import random
import numpy as np
import torch
import yaml
from pathlib import Path


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str = "src/config/config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        fallback = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
        if fallback.exists():
            path = fallback
        else:
            raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
