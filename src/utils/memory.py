from __future__ import annotations

import gc
from typing import Any

import torch


def detect_hardware() -> dict[str, Any]:
    """Detect CUDA device, A100 40GB/80GB tier, and native BF16 support."""
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "device_name": "cpu",
            "vram_gb": 0.0,
            "bf16_supported": False,
            "a100_tier": None,
        }

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    name = props.name
    a100_tier: str | None = None
    if "A100" in name:
        a100_tier = "80GB" if vram_gb >= 70.0 else "40GB"
    return {
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "device_name": name,
        "vram_gb": vram_gb,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "a100_tier": a100_tier,
    }


def reset_peak_vram() -> None:
    """Reset CUDA peak memory stats on all visible GPUs."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for idx in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(idx)


def get_vram_stats() -> dict[str, float]:
    """Return current and peak allocated/reserved VRAM in GB on device 0."""
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "peak_allocated_gb": 0.0}
    gb = 1024**3
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(0) / gb, 3),
        "reserved_gb": round(torch.cuda.memory_reserved(0) / gb, 3),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / gb, 3),
    }


def release_model(model: Any) -> None:
    """Explicitly release a model and reclaim CUDA memory."""
    if model is not None:
        if hasattr(model, "unload") and callable(model.unload):
            model.unload()
        else:
            del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
