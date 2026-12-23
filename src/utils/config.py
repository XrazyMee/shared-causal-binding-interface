from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a Python dict."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_models_config(path: str | Path = "configs/models.yaml") -> dict[str, list[dict[str, Any]]]:
    """Load model matrix definitions."""
    return load_yaml(path)


def load_experiment_config(path: str | Path = "configs/experiment.yaml") -> dict[str, Any]:
    """Load experiment hyperparameters and paths."""
    return load_yaml(path)


def configure_hf_env(hf_home: str | None = None) -> str | None:
    """Configure HF_TOKEN and HF_HOME safely for Colab CLI, Notebook, and Linux servers.

    In headless `colab exec`, `huggingface_hub` tries to query the Colab UI secret vault
    and blocks ~10s per call if HF_TOKEN is absent unless `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`.
    """
    if hf_home:
        os.environ.setdefault("HF_HOME", hf_home)
    elif os.path.isdir("/content") and "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = "/content/hf_cache"

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            # Only query userdata if running inside an interactive Colab notebook kernel
            if os.environ.get("COLAB_RELEASE_TAG") and os.environ.get("JPY_PARENT_PID"):
                try:
                    secret = userdata.get("HF_TOKEN")
                    if secret:
                        token = secret
                        os.environ["HF_TOKEN"] = secret
                except Exception:
                    pass
        except ImportError:
            pass

    if not token:
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    return token
