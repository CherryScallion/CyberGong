"""
Utility functions module: path checking, config loading, logging setup, etc
"""

import os
import glob
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import yaml


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Setup logging system, avoid duplicate handlers.
    """
    logger = logging.getLogger()
    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)

        file_handler = logging.FileHandler("model_train.log", encoding="utf-8")
        file_handler.setFormatter(formatter)

        logger.addHandler(stream_handler)
        logger.addHandler(file_handler)

    return logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load YAML config file.
    """
    logger = logging.getLogger(__name__)

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if config is None:
            config = {}
        logger.info(f"Config file loaded successfully: {config_path}")
        return config
    except yaml.YAMLError as e:
        raise ValueError(f"Config file format error: {e}")


def check_file_exists(file_path: str, name: str = "") -> bool:
    logger = logging.getLogger(__name__)
    exists = os.path.isfile(file_path)

    if not exists:
        logger.warning(f"File not found ({name}): {file_path}")
    else:
        logger.debug(f"File found ({name}): {file_path}")

    return exists


def check_dir_exists(dir_path: str, name: str = "") -> bool:
    logger = logging.getLogger(__name__)
    exists = os.path.isdir(dir_path)

    if not exists:
        logger.warning(f"Directory not found ({name}): {dir_path}")
    else:
        logger.debug(f"Directory found ({name}): {dir_path}")

    return exists


def get_adapter_config_path(adapter_dir: str) -> Optional[str]:
    config_path = os.path.join(adapter_dir, "adapter_config.json")
    if os.path.isfile(config_path):
        return config_path
    return None


def has_adapter(adapter_dir: str) -> bool:
    """
    Check if directory contains valid LoRA adapter.
    Compatible with both safetensors and bin formats.
    """
    if not os.path.isdir(adapter_dir):
        return False

    config_exists = os.path.isfile(os.path.join(adapter_dir, "adapter_config.json"))
    safetensors_exists = os.path.isfile(os.path.join(adapter_dir, "adapter_model.safetensors"))
    bin_exists = os.path.isfile(os.path.join(adapter_dir, "adapter_model.bin"))

    return config_exists and (safetensors_exists or bin_exists)


def ensure_dir_exists(dir_path: str) -> None:
    logger = logging.getLogger(__name__)
    Path(dir_path).mkdir(parents=True, exist_ok=True)
    logger.debug(f"Directory ensured to exist: {dir_path}")


def get_model_size_gb(model_dir: str) -> float:
    total_size = 0
    for dirpath, _, filenames in os.walk(model_dir):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.isfile(filepath):
                total_size += os.path.getsize(filepath)
    return total_size / (1024 ** 3)


def format_bytes(bytes_size: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


def _has_any(files: list[str]) -> bool:
    return any(os.path.isfile(f) for f in files)


def validate_model_structure(model_dir: str) -> bool:
    """
    Validate model directory structure integrity.
    For Qwen / Transformers local directory, typically requires:
    - config.json
    - tokenizer.json or tokenizer.model
    - weight files (single file or shards)
    """
    logger = logging.getLogger(__name__)

    if not os.path.isdir(model_dir):
        logger.error(f"Model directory does not exist: {model_dir}")
        return False

    ok = True

    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        logger.error(f"Missing config.json: {model_dir}")
        ok = False

    tokenizer_candidates = [
        os.path.join(model_dir, "tokenizer.json"),
        os.path.join(model_dir, "tokenizer.model"),
    ]
    if not _has_any(tokenizer_candidates):
        logger.error(f"Missing tokenizer file (tokenizer.json / tokenizer.model): {model_dir}")
        ok = False

    weight_candidates = [
        os.path.join(model_dir, "model.safetensors"),
        os.path.join(model_dir, "pytorch_model.bin"),
        os.path.join(model_dir, "model.safetensors.index.json"),
        os.path.join(model_dir, "pytorch_model.bin.index.json"),
    ]
    shard_safetensors = glob.glob(os.path.join(model_dir, "model-*.safetensors"))
    shard_bins = glob.glob(os.path.join(model_dir, "pytorch_model-*.bin"))

    if not (_has_any(weight_candidates) or len(shard_safetensors) > 0 or len(shard_bins) > 0):
        logger.error(f"Missing model weight files: {model_dir}")
        ok = False

    if ok:
        logger.info(f"Model structure validation passed: {model_dir}")
    else:
        logger.warning(f"Model structure validation failed: {model_dir}")

    return ok