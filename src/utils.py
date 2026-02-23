"""
utils.py — Shared utilities: logging, seed control, config, metadata.
"""

import os
import json
import logging
import random
import time
from datetime import datetime, timezone

import numpy as np

# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------

def get_logger(name: str = "thinkcheck", level: int = logging.INFO) -> logging.Logger:
    """Return a consistently-formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------

def generate_run_id() -> str:
    """Create a timestamped run identifier."""
    return datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")


def save_json(data: dict, path: str) -> None:
    """Write a dict to a JSON file, creating parent dirs if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def save_run_metadata(config: dict, output_dir: str) -> dict:
    """Persist run-level metadata to outputs/run_metadata.json."""
    metadata = {
        "run_id": config.get("run_id"),
        "model_name": config.get("model_name"),
        "dataset_size": config.get("dataset_size", "unknown"),
        "device": config.get("device", "unknown"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config_snapshot": config,
    }
    save_json(metadata, os.path.join(output_dir, "run_metadata.json"))
    return metadata


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def detect_device() -> str:
    """Auto-detect best available device: TPU → CUDA → CPU."""
    try:
        import torch_xla.core.xla_model as xm  # type: ignore
        return "tpu"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def get_torch_device():
    """Return an actual torch device object for the best backend."""
    device_name = detect_device()
    if device_name == "tpu":
        import torch_xla.core.xla_model as xm  # type: ignore
        return xm.xla_device()
    import torch
    return torch.device("cuda" if device_name == "cuda" else "cpu")


# ---------------------------------------------------------------------------
# Default pipeline config
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "model_name": "google/gemma-2b-it",
    "max_length": 1024,
    "batch_size": 4,
    "learning_rate": 2e-5,
    "epochs": 1,
    "gradient_accumulation_steps": 2,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "seed": 42,
    "train_data_path": "data/train.jsonl",
    "test_data_path": "data/test.jsonl",
    "output_dir": "outputs",
}
