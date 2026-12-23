from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models.loader import LoadedModel
from src.utils.io import load_activation_cache, save_activation_cache


def _unpack_hidden(output: Any) -> torch.Tensor:
    """Extract hidden_states tensor whether a decoder block returns a Tensor or a tuple."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        return output[0]
    raise TypeError(f"Unsupported layer output type: {type(output)}")


def _repack_hidden(output: Any, new_hidden: torch.Tensor) -> Any:
    """Repack modified hidden_states into the original return structure."""
    if isinstance(output, torch.Tensor):
        return new_hidden
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    if isinstance(output, list):
        return [new_hidden] + output[1:]
    raise TypeError(f"Unsupported layer output type: {type(output)}")


def build_slot_permutation(num_slots: int, mode: str = "cyclic") -> list[int]:
    """Construct slot permutation pi(k) for k in 0..num_slots-1.

    - 'cyclic': pi(k) = (k + 1) mod K
    - 'local_swap': swap only slots 0 and 1 (1-based slots 1 & 2); slots k >= 2 remain fixed.
    - 'swap_03': swap only slots 0 and 3 (requires num_slots >= 4); slots 1, 2, >=4 remain fixed.
    """
    if num_slots < 2:
        raise ValueError(f"num_slots must be >= 2, got {num_slots}")
    if mode == "cyclic":
        return [(k + 1) % num_slots for k in range(num_slots)]
    if mode == "local_swap":
        return [1, 0] + list(range(2, num_slots))
    if mode == "swap_03":
        if num_slots < 4:
            raise ValueError(f"mode='swap_03' requires num_slots >= 4, got {num_slots}")
        return [3, 1, 2, 0] + list(range(4, num_slots))
    raise ValueError(f"Unknown permutation mode: {mode!r}. Expected 'cyclic', 'local_swap', or 'swap_03'.")


def extract_resid_post(
    loaded_model: LoadedModel,
    prompts: Sequence[str],
    positions_per_prompt: Sequence[int | Sequence[int]],
    layers: Sequence[int],
    batch_size: int = 8,
    cache_path: str | Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[int, torch.Tensor]:
    """Extract resid_post activations at specified token positions in float32, with optional caching.

    Returns a dict mapping layer_idx -> Tensor of shape (N, d) if each prompt has 1 position,
    or (N, M, d) if each prompt has M positions (or flattened if ragged, though fixed M is standard).
    """
    if len(prompts) != len(positions_per_prompt):
        raise ValueError("prompts and positions_per_prompt must have equal length")

    if cache_path is not None and Path(cache_path).exists():
        cached, _ = load_activation_cache(cache_path)
        if all(int(l) in cached for l in layers):
            return {int(l): cached[int(l)] for l in layers}

    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "right"
    device = loaded_model.device
    layers = [int(l) for l in layers]
    buffers: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    handles: list[Any] = []

    is_scalar_pos = isinstance(positions_per_prompt[0], int) if len(positions_per_prompt) > 0 else True
    batch_slice_pos: list[Sequence[int]] = []

    def _make_hook(layer_idx: int):
        def _hook(_module: nn.Module, _inp: Any, out: Any) -> None:
            hidden = _unpack_hidden(out)  # (B, T, d)
            gathered: list[torch.Tensor] = []
            for b_idx, pos_list in enumerate(batch_slice_pos):
                idx_tensor = torch.tensor(pos_list, dtype=torch.long, device=hidden.device)
                vec = hidden[b_idx, idx_tensor, :].detach().to(dtype=torch.float32, device="cpu")
                if is_scalar_pos:
                    vec = vec.squeeze(0)
                gathered.append(vec)
            buffers[layer_idx].append(torch.stack(gathered, dim=0))

        return _hook

    try:
        for l_idx in layers:
            mod = loaded_model.get_layer_module(l_idx)
            handles.append(mod.register_forward_hook(_make_hook(l_idx)))

        with torch.inference_mode():
            starts = range(0, len(prompts), batch_size)
            it = tqdm(starts, desc=f"extract[{loaded_model.alias}]", mininterval=5.0, file=sys.stdout) if len(prompts) >= 200 else starts
            for start in it:
                end = min(start + batch_size, len(prompts))
                batch_prompts = list(prompts[start:end])
                raw_pos = positions_per_prompt[start:end]
                batch_slice_pos = [[p] if isinstance(p, int) else list(p) for p in raw_pos]

                enc = tok(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=True)
                model_inputs = {
                    "input_ids": enc["input_ids"].to(device),
                    "attention_mask": enc["attention_mask"].to(device),
                }
                loaded_model.model(**model_inputs, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        tok.padding_side = orig_side

    result = {l: torch.cat(buffers[l], dim=0) for l in layers}
    if cache_path is not None:
        save_activation_cache(result, cache_path, metadata=metadata)
    return result


_VALID_SITE_MODES = {
    "entity_only",
    "entity_and_attr",
    "attr_only",
    "context_entity_only",
    "context_entity_and_attr",
    "context_entity_and_attr_joint",
    "context_attr_only",
    "query_entity_only",
}


class AdditiveBindingHook:
    """Exact additive binding-ID intervention hook at resid_post of layer ell_B^bind.

    Supports:
    - mode: 'cyclic' (pi(k) = (k + 1) % K) or 'local_swap' (swap slots 0 & 1, keep k >= 2 untouched)
    - site_mode:
        * 'entity_only' / 'context_entity_only': +alpha * delta_ent(k -> pi(k)) at context entity pos[k]
        * 'entity_and_attr' / 'context_entity_and_attr_joint': +alpha on both entity & attr pos[k]
        * 'context_entity_and_attr': push-pull (+alpha * delta_ent at ent_pos[k], -alpha * delta_attr at attr_pos[k])
        * 'attr_only' / 'context_attr_only': +alpha * delta_attr(j -> inv_pi(j)) at context attr pos[j]
        * 'query_entity_only': +alpha * delta_ent(q -> pi(q)) at query entity token positions
    """

    def __init__(
        self,
        loaded_model: LoadedModel,
        layer_idx: int,
        deltas: dict[tuple[int, int], torch.Tensor | np.ndarray],
        alpha: float = 1.0,
        mode: str = "cyclic",
        site_mode: str = "entity_only",
        attr_deltas: dict[tuple[int, int], torch.Tensor | np.ndarray] | None = None,
    ) -> None:
        if site_mode not in _VALID_SITE_MODES:
            raise ValueError(f"Unsupported site_mode: {site_mode!r}")
        self.loaded_model = loaded_model
        self.layer_idx = int(layer_idx)
        self.alpha = float(alpha)
        self.mode = mode
        self.site_mode = site_mode
        self.deltas = {
            k: torch.as_tensor(v, dtype=torch.float32) for k, v in deltas.items()
        }
        self.attr_deltas = (
            {k: torch.as_tensor(v, dtype=torch.float32) for k, v in attr_deltas.items()}
            if attr_deltas is not None
            else self.deltas
        )
        self._batch_entity_pos: list[list[int]] = []
        self._batch_attr_pos: list[list[int]] = []
        self._batch_query_pos: list[list[int]] = []
        self._batch_query_slots: list[int] = []
        self._batch_num_slots: list[int] = []
        self._handle: Any = None

    def set_batch_positions(
        self,
        entity_positions: Sequence[Sequence[int]],
        attr_positions: Sequence[Sequence[int]] | None = None,
        query_positions: Sequence[Sequence[int]] | None = None,
        query_slots: Sequence[int] | None = None,
        num_slots: Sequence[int] | None = None,
    ) -> None:
        self._batch_entity_pos = [list(p) for p in entity_positions]
        self._batch_attr_pos = [list(p) for p in attr_positions] if attr_positions is not None else []
        self._batch_query_pos = [list(p) for p in query_positions] if query_positions is not None else []
        self._batch_query_slots = [int(q) for q in query_slots] if query_slots is not None else []
        self._batch_num_slots = [int(k) for k in num_slots] if num_slots is not None else []

    def _hook_fn(self, _module: nn.Module, _inp: Any, out: Any) -> Any:
        if not self._batch_entity_pos and not self._batch_attr_pos and not self._batch_query_pos:
            return out
        hidden_in = _unpack_hidden(out)
        # Skip 1-token autoregressive decode steps when using KV cache (intervention already applied on prefill)
        if hidden_in.shape[1] <= 1:
            return out
        hidden = hidden_in.clone()
        bsz, seq_len = hidden.shape[0], hidden.shape[1]
        device = hidden.device
        dtype = hidden.dtype

        ent_active = self.site_mode in {
            "entity_only",
            "context_entity_only",
            "entity_and_attr",
            "context_entity_and_attr",
            "context_entity_and_attr_joint",
        }
        attr_active = self.site_mode in {
            "entity_and_attr",
            "context_entity_and_attr",
            "context_entity_and_attr_joint",
            "attr_only",
            "context_attr_only",
        }
        attr_sign = -1.0 if self.site_mode == "context_entity_and_attr" else 1.0
        use_inv_pi_for_attr = self.site_mode in {"attr_only", "context_attr_only"}

        for b in range(bsz):
            if ent_active and b < len(self._batch_entity_pos):
                ent_pos = self._batch_entity_pos[b]
                k_slots = len(ent_pos)
                pi = build_slot_permutation(k_slots, self.mode)
                for k in range(k_slots):
                    tgt = pi[k]
                    if tgt == k:
                        continue
                    delta = self.deltas[(k, tgt)].to(device=device, dtype=dtype)
                    pos = ent_pos[k]
                    if 0 <= pos < seq_len:
                        hidden[b, pos, :] = hidden[b, pos, :] + self.alpha * delta

            if attr_active and b < len(self._batch_attr_pos):
                attr_pos = self._batch_attr_pos[b]
                k_slots = len(attr_pos)
                pi = build_slot_permutation(k_slots, self.mode)
                inv_pi = [0] * k_slots
                for k, tgt in enumerate(pi):
                    inv_pi[tgt] = k
                for k in range(k_slots):
                    tgt = inv_pi[k] if use_inv_pi_for_attr else pi[k]
                    if tgt == k:
                        continue
                    delta = self.attr_deltas[(k, tgt)].to(device=device, dtype=dtype)
                    pos = attr_pos[k]
                    if 0 <= pos < seq_len:
                        hidden[b, pos, :] = hidden[b, pos, :] + (attr_sign * self.alpha) * delta

            if self.site_mode == "query_entity_only" and b < len(self._batch_query_pos):
                q_pos_list = self._batch_query_pos[b]
                if not q_pos_list:
                    continue
                k_slots = (
                    self._batch_num_slots[b]
                    if b < len(self._batch_num_slots)
                    else len(self._batch_entity_pos[b])
                )
                q_slot = self._batch_query_slots[b]
                pi = build_slot_permutation(k_slots, self.mode)
                tgt = pi[q_slot]
                if tgt != q_slot:
                    delta = self.deltas[(q_slot, tgt)].to(device=device, dtype=dtype)
                    for q_pos in q_pos_list:
                        if 0 <= q_pos < seq_len:
                            hidden[b, q_pos, :] = hidden[b, q_pos, :] + self.alpha * delta

        return _repack_hidden(out, hidden)

    def __enter__(self) -> AdditiveBindingHook:
        mod = self.loaded_model.get_layer_module(self.layer_idx)
        self._handle = mod.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class MultiLayerAdditiveBindingHook:
    """Apply AdditiveBindingHook across a contiguous or selected set of layers simultaneously."""

    def __init__(
        self,
        loaded_model: LoadedModel,
        layers: Sequence[int],
        deltas_by_layer: dict[int, dict[tuple[int, int], torch.Tensor | np.ndarray]],
        alpha: float = 1.0,
        layer_scale_mode: str = "per_layer",
        mode: str = "cyclic",
        site_mode: str = "context_entity_only",
        attr_deltas_by_layer: dict[int, dict[tuple[int, int], torch.Tensor | np.ndarray]] | None = None,
    ) -> None:
        if layer_scale_mode not in {"per_layer", "scaled"}:
            raise ValueError(f"Unsupported layer_scale_mode: {layer_scale_mode!r}")
        if not layers:
            raise ValueError("layers must be non-empty")
        eff_alpha = float(alpha) if layer_scale_mode == "per_layer" else float(alpha) / float(len(layers))
        self.hooks = [
            AdditiveBindingHook(
                loaded_model=loaded_model,
                layer_idx=int(l_idx),
                deltas=deltas_by_layer[int(l_idx)],
                alpha=eff_alpha,
                mode=mode,
                site_mode=site_mode,
                attr_deltas=attr_deltas_by_layer[int(l_idx)] if attr_deltas_by_layer is not None else None,
            )
            for l_idx in layers
        ]

    def set_batch_positions(
        self,
        entity_positions: Sequence[Sequence[int]],
        attr_positions: Sequence[Sequence[int]] | None = None,
        query_positions: Sequence[Sequence[int]] | None = None,
        query_slots: Sequence[int] | None = None,
        num_slots: Sequence[int] | None = None,
    ) -> None:
        for h in self.hooks:
            h.set_batch_positions(
                entity_positions=entity_positions,
                attr_positions=attr_positions,
                query_positions=query_positions,
                query_slots=query_slots,
                num_slots=num_slots,
            )

    def __enter__(self) -> MultiLayerAdditiveBindingHook:
        for h in self.hooks:
            h.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in reversed(self.hooks):
            h.__exit__(exc_type, exc_val, exc_tb)


class ReplacementBridgeHook:
    """Exact or norm-matched soft-blend replacement hook at resid_post of layer ell_B^inj."""

    def __init__(
        self,
        loaded_model: LoadedModel,
        layer_idx: int,
        alpha: float = 1.0,
        norm_match: bool = False,
    ) -> None:
        self.loaded_model = loaded_model
        self.layer_idx = int(layer_idx)
        self.alpha = float(alpha)
        self.norm_match = bool(norm_match)
        self._batch_target_pos: list[int] = []
        self._batch_vectors: torch.Tensor | None = None
        self._handle: Any = None

    def set_batch(
        self,
        target_positions: Sequence[int],
        replacement_vectors: torch.Tensor | np.ndarray,
    ) -> None:
        self._batch_target_pos = [int(p) for p in target_positions]
        self._batch_vectors = torch.as_tensor(replacement_vectors, dtype=torch.float32)

    def _hook_fn(self, _module: nn.Module, _inp: Any, out: Any) -> Any:
        if self._batch_vectors is None or not self._batch_target_pos:
            return out
        hidden_in = _unpack_hidden(out)
        if hidden_in.shape[1] <= 1:
            return out
        hidden = hidden_in.clone()
        bsz, seq_len = hidden.shape[0], hidden.shape[1]
        device = hidden.device
        dtype = hidden.dtype
        vecs = self._batch_vectors.to(device=device, dtype=dtype)
        for b in range(bsz):
            pos = self._batch_target_pos[b]
            if not (0 <= pos < seq_len):
                continue
            v = vecs[b]
            if self.norm_match:
                orig_norm = torch.linalg.norm(hidden[b, pos, :].float())
                vec_norm = torch.linalg.norm(v.float())
                if vec_norm > 1e-8:
                    v = (v.float() * (orig_norm / vec_norm)).to(dtype=dtype)
            if self.alpha == 1.0:
                hidden[b, pos, :] = v
            else:
                hidden[b, pos, :] = (1.0 - self.alpha) * hidden[b, pos, :] + self.alpha * v
        return _repack_hidden(out, hidden)

    def __enter__(self) -> ReplacementBridgeHook:
        mod = self.loaded_model.get_layer_module(self.layer_idx)
        self._handle = mod.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class MultiLayerBridgeHook:
    """Apply ReplacementBridgeHook across multiple layers simultaneously."""

    def __init__(
        self,
        loaded_model: LoadedModel,
        layers: Sequence[int],
        alpha: float = 1.0,
        norm_match: bool = False,
    ) -> None:
        self.layers = [int(l) for l in layers]
        self.hooks = [
            ReplacementBridgeHook(loaded_model, layer_idx=l, alpha=alpha, norm_match=norm_match)
            for l in self.layers
        ]

    def set_batch(
        self,
        target_positions: Sequence[int],
        vectors_by_layer: dict[int, torch.Tensor | np.ndarray],
    ) -> None:
        for h in self.hooks:
            h.set_batch(target_positions, vectors_by_layer[h.layer_idx])

    def __enter__(self) -> MultiLayerBridgeHook:
        for h in self.hooks:
            h.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in reversed(self.hooks):
            h.__exit__(exc_type, exc_val, exc_tb)
