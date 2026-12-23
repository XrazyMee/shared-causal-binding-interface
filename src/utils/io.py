from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Atomically write bytes via temporary file in the same directory."""
    p = ensure_parent(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, p)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return p


def save_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    payload = json.dumps(obj, ensure_ascii=False, indent=indent).encode("utf-8")
    return atomic_write_bytes(path, payload)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    if lines:
        lines += "\n"
    return atomic_write_bytes(path, lines.encode("utf-8"))


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_activation_cache(
    tensors_by_layer: dict[int, torch.Tensor],
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save layer activation tensors as float32 safetensors with atomic sidecar metadata."""
    p = ensure_parent(path)
    tensor_dict = {
        f"layer_{layer}": tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
        for layer, tensor in sorted(tensors_by_layer.items())
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".safetensors", dir=str(p.parent))
    os.close(fd)
    try:
        safetensors_save_file(tensor_dict, tmp_name)
        os.replace(tmp_name, p)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise

    if metadata is not None:
        meta_path = Path(str(p) + ".meta.json")
        save_json(metadata, meta_path)
    return p


def load_activation_cache(
    path: str | Path,
) -> tuple[dict[int, torch.Tensor], dict[str, Any] | None]:
    """Load cached layer activations from safetensors and optional sidecar metadata."""
    raw = safetensors_load_file(str(path), device="cpu")
    out: dict[int, torch.Tensor] = {}
    for key, val in raw.items():
        if key.startswith("layer_"):
            layer_idx = int(key.split("_", 1)[1])
            out[layer_idx] = val.to(torch.float32)
    meta_path = Path(str(path) + ".meta.json")
    meta = load_json(meta_path) if meta_path.exists() else None
    return out, meta
