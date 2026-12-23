from __future__ import annotations

import gc
import os
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import transformers
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from src.utils.config import configure_hf_env

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _resolve_layers_module_list(model: nn.Module, num_layers: int | None = None) -> tuple[str, nn.ModuleList]:
    """Locate the transformer decoder ModuleList across dense, hybrid, and VLM-backbone architectures."""
    candidate_paths = [
        "model.language_model.layers",
        "model.model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "layers",
    ]
    for path in candidate_paths:
        cur: Any = model
        ok = True
        for part in path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and (num_layers is None or len(cur) == num_layers):
            return path, cur

    # Fallback: search named_modules for a ModuleList matching num_layers
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and (num_layers is None or len(mod) == num_layers):
            if len(mod) > 0:
                return name, mod

    raise RuntimeError(f"Could not locate decoder ModuleList (expected num_layers={num_layers}) in {type(model).__name__}")


def _classify_layer_types(
    layers_module_list: nn.ModuleList,
    text_config: Any,
) -> tuple[list[str], list[str]]:
    """Classify each layer as 'attention', 'gated_deltanet', or 'moe'."""
    n = len(layers_module_list)
    raw = getattr(text_config, "layer_types", None)
    raw_types = list(raw) if isinstance(raw, (list, tuple)) and len(raw) == n else ["unknown"] * n

    normalized: list[str] = []
    for i, layer in enumerate(layers_module_list):
        rt = str(raw_types[i]).lower()
        child_names = {name.lower() for name, _ in layer.named_modules()}
        has_deltanet = any(
            kw in rt for kw in ("linear", "deltanet", "ssm", "mamba")
        ) or any(
            any(kw in cn for kw in ("linear_attn", "deltanet", "mamba", "ssm"))
            for cn in child_names
        )
        has_moe = any(
            any(kw in cn for kw in ("experts", "block_sparse_moe", "moe"))
            for cn in child_names
        )
        if has_deltanet and has_moe:
            normalized.append("moe_gated_deltanet")
        elif has_deltanet:
            normalized.append("gated_deltanet")
        elif has_moe:
            normalized.append("moe")
        else:
            normalized.append("attention")
    return normalized, raw_types


@dataclass
class LoadedModel:
    """Unified wrapper around causal LMs, hybrid DeltaNet LMs, and VLM text backbones."""

    model_id: str
    alias: str
    model: nn.Module
    tokenizer: Any
    config: Any
    text_config: Any
    num_layers: int
    hidden_size: int
    layer_types: list[str]
    raw_layer_types: list[str]
    layers_path: str
    layers_module_list: nn.ModuleList

    @property
    def device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def get_layer_module(self, idx: int) -> nn.Module:
        if idx < 0 or idx >= self.num_layers:
            raise IndexError(f"Layer index {idx} out of range [0, {self.num_layers})")
        return self.layers_module_list[idx]

    def unload(self) -> None:
        self.layers_module_list = nn.ModuleList()
        if self.model is not None:
            del self.model
            self.model = None  # type: ignore[assignment]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def wrap_loaded_model(
    model: nn.Module,
    tokenizer: Any,
    model_id: str = "synthetic",
    alias: str = "synthetic",
) -> LoadedModel:
    """Wrap an already-instantiated PyTorch model and tokenizer into LoadedModel."""
    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", cfg) if cfg is not None else None
    n_layers_hint = getattr(tc, "num_hidden_layers", None) if tc is not None else None
    layers_path, layers_ml = _resolve_layers_module_list(model, num_layers=n_layers_hint)
    num_layers = len(layers_ml)
    hidden_size = int(getattr(tc, "hidden_size", 0)) if tc is not None else 0
    layer_types, raw_types = _classify_layer_types(layers_ml, tc)
    if tokenizer is not None:
        tokenizer.padding_side = "right"
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token

    return LoadedModel(
        model_id=model_id,
        alias=alias,
        model=model,
        tokenizer=tokenizer,
        config=cfg,
        text_config=tc,
        num_layers=num_layers,
        hidden_size=hidden_size,
        layer_types=layer_types,
        raw_layer_types=raw_types,
        layers_path=layers_path,
        layers_module_list=layers_ml,
    )


def _resolve_model_path(model_id: str) -> str:
    """Resolve model_id via ModelScope when MODEL_SOURCE=modelscope, falling back to HF/mirror."""
    if os.environ.get("MODEL_SOURCE", "").strip().lower() == "modelscope" and not os.path.exists(model_id):
        try:
            from modelscope.hub.snapshot_download import snapshot_download

            cache_dir = os.environ.get("MODELSCOPE_CACHE")
            local_dir = snapshot_download(model_id, cache_dir=cache_dir)
            return str(local_dir)
        except Exception as exc:
            warnings.warn(
                f"ModelScope download failed for {model_id!r} ({exc}); falling back to HuggingFace/mirror.",
                RuntimeWarning,
                stacklevel=2,
            )
    return model_id


def load_model(
    model_id: str,
    dtype: str | torch.dtype = "bfloat16",
    device_map: str | dict[str, Any] | None = None,
    alias: str | None = None,
    trust_remote_code: bool = False,
) -> LoadedModel:
    """Load a HuggingFace model in native bfloat16 (no quantization) and expose unified metadata."""
    configure_hf_env()
    torch_dtype = _DTYPE_MAP[dtype] if isinstance(dtype, str) else dtype
    resolved_id = _resolve_model_path(model_id)

    cfg = AutoConfig.from_pretrained(resolved_id, trust_remote_code=trust_remote_code)
    arch_list = getattr(cfg, "architectures", None) or []
    model_cls = None
    for arch in arch_list:
        candidate = getattr(transformers, arch, None)
        if candidate is not None:
            model_cls = candidate
            break

    if device_map is None:
        device_map = "auto" if torch.cuda.is_available() else None

    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    try:
        if int(transformers.__version__.split(".")[0]) >= 5:
            load_kwargs["use_kernels"] = False
    except Exception:
        pass

    if model_cls is not None:
        model = model_cls.from_pretrained(resolved_id, **load_kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(resolved_id, **load_kwargs)
        except Exception:
            auto_img_txt = getattr(transformers, "AutoModelForImageTextToText", None)
            if auto_img_txt is not None:
                model = auto_img_txt.from_pretrained(resolved_id, **load_kwargs)
            else:
                model = AutoModel.from_pretrained(resolved_id, **load_kwargs)

    model.eval()
    model.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(resolved_id, use_fast=True, trust_remote_code=trust_remote_code)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return wrap_loaded_model(
        model=model,
        tokenizer=tokenizer,
        model_id=model_id,
        alias=alias or model_id.split("/")[-1],
    )
