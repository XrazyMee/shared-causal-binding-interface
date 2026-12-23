from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.alignment.procrustes import compute_empirical_binding_diffs, merge_binding_diffs_3_and_4
from src.data.vocab_filter import find_entity_last_token_pos
from src.eval.metrics import (
    compute_clean_acc_and_tfr,
    compute_cvr,
    compute_delta_ld,
    compute_kl_divergence,
    compute_ntp,
    compute_relative_retention,
)
from src.models.hooks import (
    AdditiveBindingHook,
    MultiLayerAdditiveBindingHook,
    MultiLayerBridgeHook,
    ReplacementBridgeHook,
    build_slot_permutation,
    extract_resid_post,
)
from src.models.loader import LoadedModel


def resolve_depth_layers(num_layers: int, depth_grid: Sequence[float]) -> list[tuple[float, int]]:
    """Map relative depth grid [0.1..0.9] to unique (rel_depth, layer_idx) pairs."""
    seen: set[int] = set()
    pairs: list[tuple[float, int]] = []
    for d in depth_grid:
        idx = min(num_layers - 1, max(0, int(round(d * (num_layers - 1)))))
        if idx not in seen:
            seen.add(idx)
            pairs.append((float(d), idx))
    return pairs


def _first_token_id(tokenizer: Any, word: str) -> int:
    ids = tokenizer.encode(" " + word, add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(word, add_special_tokens=False)
    return int(ids[0])


def find_query_entity_positions(
    prompt: str,
    query_entity_text: str,
    tokenizer: Any,
) -> list[int]:
    """Locate all last-token positions of query_entity_text inside the Question/Answer suffix."""
    q_idx = prompt.find("Question:")
    if q_idx < 0:
        q_idx = max(0, len(prompt) // 2)
    suffix = prompt[q_idx:]
    pattern = re.compile(r"\b" + re.escape(query_entity_text) + r"\b")
    positions: list[int] = []
    for m in pattern.finditer(suffix):
        c_start = q_idx + m.start()
        c_end = q_idx + m.end()
        t_last, _ = find_entity_last_token_pos(prompt, c_start, c_end, tokenizer)
        positions.append(t_last)
    return positions


def prepare_binding_eval(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    mode: str = "cyclic",
) -> dict[str, Any]:
    """Precompute exact token positions, gold/target token IDs, and candidate sets for a binding dataset."""
    entity_positions: list[list[int]] = []
    attr_positions: list[list[int]] = []
    query_positions: list[list[int]] = []
    query_slots: list[int] = []
    num_slots_list: list[int] = []
    orig_token_ids: list[int] = []
    target_token_ids: list[int] = []
    gold_answers: list[str] = []
    target_answers: list[str] = []
    candidate_token_sets: list[set[int]] = []

    for rec in records:
        prompt = rec["prompt"]
        sorted_ent_spans = sorted(rec["entity_spans"], key=lambda x: x["slot"])
        ent_pos = [
            find_entity_last_token_pos(prompt, sp["char_start"], sp["char_end"], tokenizer)[0]
            for sp in sorted_ent_spans
        ]
        attr_pos = [
            find_entity_last_token_pos(prompt, sp["char_start"], sp["char_end"], tokenizer)[0]
            for sp in sorted(rec["attr_spans"], key=lambda x: x["slot"])
        ]
        q_slot = int(rec["query_slot"])
        q_ent_text = sorted_ent_spans[q_slot]["text"]
        q_pos = find_query_entity_positions(prompt, q_ent_text, tokenizer)

        entity_positions.append(ent_pos)
        attr_positions.append(attr_pos)
        query_positions.append(q_pos)
        query_slots.append(q_slot)
        num_slots_list.append(len(rec["slot_answers"]))

        slot_ans = rec["slot_answers"]
        pi = build_slot_permutation(len(slot_ans), mode=mode)
        tgt_slot = pi[q_slot]
        gold_w = slot_ans[q_slot]
        tgt_w = slot_ans[tgt_slot]

        gold_answers.append(gold_w)
        target_answers.append(tgt_w)
        orig_token_ids.append(_first_token_id(tokenizer, gold_w))
        target_token_ids.append(_first_token_id(tokenizer, tgt_w))
        candidate_token_sets.append({_first_token_id(tokenizer, a) for a in slot_ans})

    return {
        "entity_positions": entity_positions,
        "attr_positions": attr_positions,
        "query_positions": query_positions,
        "query_slots": query_slots,
        "num_slots": num_slots_list,
        "orig_token_ids": orig_token_ids,
        "target_token_ids": target_token_ids,
        "gold_answers": gold_answers,
        "target_answers": target_answers,
        "candidate_token_sets": candidate_token_sets,
    }


def _decode_first_tokens(tokenizer: Any, token_ids: Sequence[int]) -> list[str]:
    return [tokenizer.decode([int(tid)], skip_special_tokens=True).strip() for tid in token_ids]


def run_clean_forward(
    loaded_model: LoadedModel,
    prompts: Sequence[str],
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run clean forward pass and return next-token logits (float32 CPU), token IDs, and decoded strings."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "right"
    device = loaded_model.device

    all_logits: list[torch.Tensor] = []
    all_pred_ids: list[int] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = list(prompts[start : start + batch_size])
                enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                out = loaded_model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
                last_pos = attn.sum(dim=1) - 1
                rows = torch.arange(input_ids.shape[0], device=device)
                next_logits = out.logits[rows, last_pos, :].detach().to(dtype=torch.float32, device="cpu")
                pred_ids = torch.argmax(next_logits, dim=-1).tolist()
                all_logits.append(next_logits)
                all_pred_ids.extend(int(x) for x in pred_ids)
    finally:
        tok.padding_side = orig_side

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0), dtype=torch.float32)
    return {
        "logits": logits_cat,
        "pred_ids": all_pred_ids,
        "pred_strings": _decode_first_tokens(tok, all_pred_ids),
    }


def run_multilayer_binding_forward(
    loaded_model: LoadedModel,
    layers: Sequence[int],
    deltas_by_layer: dict[int, dict[tuple[int, int], Any]],
    records: Sequence[dict[str, Any]],
    prepared: dict[str, Any],
    alpha: float = 1.0,
    layer_scale_mode: str = "per_layer",
    mode: str = "cyclic",
    site_mode: str = "context_entity_only",
    attr_deltas_by_layer: dict[int, dict[tuple[int, int], Any]] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run intervened forward pass with MultiLayerAdditiveBindingHook."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "right"
    device = loaded_model.device
    prompts = [r["prompt"] for r in records]
    ent_pos = prepared["entity_positions"]
    attr_pos = prepared["attr_positions"]
    q_pos = prepared.get("query_positions", [[] for _ in records])
    q_slots = prepared.get("query_slots", [int(r["query_slot"]) for r in records])
    n_slots = prepared.get("num_slots", [int(r["num_slots"]) for r in records])

    all_logits: list[torch.Tensor] = []
    all_pred_ids: list[int] = []
    hook = MultiLayerAdditiveBindingHook(
        loaded_model=loaded_model,
        layers=layers,
        deltas_by_layer=deltas_by_layer,
        alpha=alpha,
        layer_scale_mode=layer_scale_mode,
        mode=mode,
        site_mode=site_mode,
        attr_deltas_by_layer=attr_deltas_by_layer,
    )
    try:
        with hook, torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                end = min(start + batch_size, len(prompts))
                hook.set_batch_positions(
                    ent_pos[start:end],
                    attr_pos[start:end],
                    q_pos[start:end],
                    q_slots[start:end],
                    n_slots[start:end],
                )
                enc = tok(prompts[start:end], return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                out = loaded_model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
                last_pos = attn.sum(dim=1) - 1
                rows = torch.arange(input_ids.shape[0], device=device)
                next_logits = out.logits[rows, last_pos, :].detach().to(dtype=torch.float32, device="cpu")
                pred_ids = torch.argmax(next_logits, dim=-1).tolist()
                all_logits.append(next_logits)
                all_pred_ids.extend(int(x) for x in pred_ids)
    finally:
        tok.padding_side = orig_side

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0), dtype=torch.float32)
    return {
        "logits": logits_cat,
        "pred_ids": all_pred_ids,
        "pred_strings": _decode_first_tokens(tok, all_pred_ids),
    }


def run_intervened_binding_forward(
    loaded_model: LoadedModel,
    layer_idx: int,
    deltas: dict[tuple[int, int], Any],
    records: Sequence[dict[str, Any]],
    prepared: dict[str, Any],
    alpha: float = 1.0,
    mode: str = "cyclic",
    site_mode: str = "entity_only",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run intervened forward pass with AdditiveBindingHook and collect next-token logits/predictions."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "right"
    device = loaded_model.device
    prompts = [r["prompt"] for r in records]
    ent_pos = prepared["entity_positions"]
    attr_pos = prepared["attr_positions"]

    all_logits: list[torch.Tensor] = []
    all_pred_ids: list[int] = []
    hook = AdditiveBindingHook(
        loaded_model=loaded_model,
        layer_idx=layer_idx,
        deltas=deltas,
        alpha=alpha,
        mode=mode,
        site_mode=site_mode,
    )
    try:
        with hook, torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                end = min(start + batch_size, len(prompts))
                hook.set_batch_positions(ent_pos[start:end], attr_pos[start:end])
                enc = tok(prompts[start:end], return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                out = loaded_model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
                last_pos = attn.sum(dim=1) - 1
                rows = torch.arange(input_ids.shape[0], device=device)
                next_logits = out.logits[rows, last_pos, :].detach().to(dtype=torch.float32, device="cpu")
                pred_ids = torch.argmax(next_logits, dim=-1).tolist()
                all_logits.append(next_logits)
                all_pred_ids.extend(int(x) for x in pred_ids)
    finally:
        tok.padding_side = orig_side

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0), dtype=torch.float32)
    return {
        "logits": logits_cat,
        "pred_ids": all_pred_ids,
        "pred_strings": _decode_first_tokens(tok, all_pred_ids),
    }


def extract_anchor_sem_acts(
    loaded_model: LoadedModel,
    anchor_sem_records: Sequence[dict[str, Any]],
    layers: Sequence[int],
    batch_size: int = 16,
    cache_path: str | Path | None = None,
) -> dict[int, torch.Tensor]:
    """Extract and optionally cache Anchor-Sem entity last-token activations."""
    tok = loaded_model.tokenizer
    prompts = [r["prompt"] for r in anchor_sem_records]
    positions = [
        find_entity_last_token_pos(r["prompt"], r["entity_spans"][0]["char_start"], r["entity_spans"][0]["char_end"], tok)[0]
        for r in anchor_sem_records
    ]
    return extract_resid_post(
        loaded_model,
        prompts=prompts,
        positions_per_prompt=positions,
        layers=layers,
        batch_size=batch_size,
        cache_path=cache_path,
        metadata={"model_id": loaded_model.model_id, "dataset": "Anchor-Sem", "n": len(prompts)},
    )


def extract_anchor_bind_acts(
    loaded_model: LoadedModel,
    anchor_bind_records: Sequence[dict[str, Any]],
    layers: Sequence[int],
    batch_size: int = 16,
    cache_path: str | Path | None = None,
) -> dict[int, torch.Tensor]:
    """Extract and optionally cache Anchor-Bind slot entity activations (N, K, d)."""
    tok = loaded_model.tokenizer
    prompts = [r["prompt"] for r in anchor_bind_records]
    positions = [
        [
            find_entity_last_token_pos(r["prompt"], sp["char_start"], sp["char_end"], tok)[0]
            for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])
        ]
        for r in anchor_bind_records
    ]
    return extract_resid_post(
        loaded_model,
        prompts=prompts,
        positions_per_prompt=positions,
        layers=layers,
        batch_size=batch_size,
        cache_path=cache_path,
        metadata={"model_id": loaded_model.model_id, "dataset": "Anchor-Bind", "n": len(prompts)},
    )


def extract_anchor_bind_attr_acts(
    loaded_model: LoadedModel,
    anchor_bind_records: Sequence[dict[str, Any]],
    layers: Sequence[int],
    batch_size: int = 16,
    cache_path: str | Path | None = None,
) -> dict[int, torch.Tensor]:
    """Extract and optionally cache Anchor-Bind slot attribute activations (N, K, d)."""
    tok = loaded_model.tokenizer
    prompts = [r["prompt"] for r in anchor_bind_records]
    positions = [
        [
            find_entity_last_token_pos(r["prompt"], sp["char_start"], sp["char_end"], tok)[0]
            for sp in sorted(r["attr_spans"], key=lambda x: x["slot"])
        ]
        for r in anchor_bind_records
    ]
    return extract_resid_post(
        loaded_model,
        prompts=prompts,
        positions_per_prompt=positions,
        layers=layers,
        batch_size=batch_size,
        cache_path=cache_path,
        metadata={"model_id": loaded_model.model_id, "dataset": "Anchor-Bind-Attr", "n": len(prompts)},
    )


def evaluate_binding_intervention(
    clean_out: dict[str, Any],
    int_out: dict[str, Any],
    prepared: dict[str, Any],
    self_swap_tfr: float | None = None,
    ntp_int_out: dict[str, Any] | None = None,
    ntp_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute causal + validity + KL metrics for a binding intervention."""
    # Match either exact decoded first token OR exact first-token ID (handles multi-token answers)
    clean_match_preds = [
        prepared["gold_answers"][i]
        if int(clean_out["pred_ids"][i]) == int(prepared["orig_token_ids"][i])
        else clean_out["pred_strings"][i]
        for i in range(len(prepared["gold_answers"]))
    ]
    int_match_preds = [
        prepared["target_answers"][i]
        if int(int_out["pred_ids"][i]) == int(prepared["target_token_ids"][i])
        else int_out["pred_strings"][i]
        for i in range(len(prepared["target_answers"]))
    ]
    tfr_res = compute_clean_acc_and_tfr(
        clean_preds=clean_match_preds,
        gold_answers=prepared["gold_answers"],
        int_preds=int_match_preds,
        target_answers=prepared["target_answers"],
    )
    clean_mask = tfr_res["clean_mask"]
    rr_res = (
        compute_relative_retention(tfr_res["tfr"], self_swap_tfr)
        if self_swap_tfr is not None
        else {"rr": 1.0, "zero_denom": False}
    )

    if int(clean_mask.sum()) > 0:
        idx_clean = np.where(clean_mask)[0]
        dld_res = compute_delta_ld(
            clean_out["logits"][idx_clean],
            int_out["logits"][idx_clean],
            [prepared["orig_token_ids"][i] for i in idx_clean],
            [prepared["target_token_ids"][i] for i in idx_clean],
        )
        kl_res = compute_kl_divergence(clean_out["logits"][idx_clean], int_out["logits"][idx_clean])
    else:
        dld_res = {"mean": float("nan"), "median": float("nan"), "per_sample": np.array([], dtype=np.float64)}
        kl_res = {"mean": float("nan"), "median": float("nan"), "per_sample": np.array([], dtype=np.float64)}

    cvr_res = compute_cvr(int_out["pred_ids"], prepared["candidate_token_sets"], clean_mask=clean_mask)

    ntp_val = float("nan")
    ntp_hits = np.array([], dtype=bool)
    if ntp_int_out is not None and ntp_mask is not None:
        m_arr = np.asarray(ntp_mask, dtype=bool)
        if m_arr.sum() > 0:
            ntp_res = compute_ntp(
                [clean_out["pred_strings"][i] for i in np.where(m_arr)[0]],
                [prepared["gold_answers"][i] for i in np.where(m_arr)[0]],
                [ntp_int_out["pred_strings"][i] for i in np.where(m_arr)[0]],
            )
            ntp_val = ntp_res["ntp"]
            ntp_hits = ntp_res["preserved_hits"]

    return {
        "clean_acc": tfr_res["clean_acc"],
        "n_clean": tfr_res["n_clean"],
        "n_total": tfr_res["n_total"],
        "tfr": tfr_res["tfr"],
        "rr": rr_res["rr"],
        "delta_ld_mean": dld_res["mean"],
        "delta_ld_median": dld_res["median"],
        "cvr": cvr_res["cvr"],
        "kl_mean": kl_res["mean"],
        "kl_median": kl_res["median"],
        "ntp": ntp_val,
        "tfr_hits": tfr_res["tfr_hits"],
        "clean_mask": clean_mask,
        "delta_ld_per_sample": dld_res["per_sample"],
        "kl_per_sample": kl_res["per_sample"],
        "ntp_hits": ntp_hits,
    }


def lock_peak_layers_on_val(
    loaded_model: LoadedModel,
    val_records: Sequence[dict[str, Any]],
    anchor_bind_records: Sequence[dict[str, Any]],
    anchor_bind_acts: dict[int, torch.Tensor],
    depth_layers: Sequence[tuple[float, int]],
    alpha: float = 1.0,
    batch_size: int = 16,
    anchor_bind_4_records: Sequence[dict[str, Any]] | None = None,
    anchor_bind_4_acts: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Sweep depth_layers with Self-Swap on validation split to lock ell^bind, ell^read, ell^inj."""
    prepared_val = prepare_binding_eval(val_records, loaded_model.tokenizer, mode="cyclic")
    clean_val = run_clean_forward(loaded_model, [r["prompt"] for r in val_records], batch_size=batch_size)

    triple_ids = [r["triple_id"] for r in anchor_bind_records]
    slot_ents = [[sp["text"] for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])] for r in anchor_bind_records]
    quad_ids = [r["triple_id"] for r in anchor_bind_4_records] if anchor_bind_4_records else None
    quad_ents = (
        [[sp["text"] for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])] for r in anchor_bind_4_records]
        if anchor_bind_4_records
        else None
    )

    sweep_rows: list[dict[str, Any]] = []
    for rel_d, layer_idx in depth_layers:
        means, _ = compute_empirical_binding_diffs(anchor_bind_acts[layer_idx], triple_ids, slot_ents)
        if anchor_bind_4_acts is not None and layer_idx in anchor_bind_4_acts:
            means_4, _ = compute_empirical_binding_diffs(anchor_bind_4_acts[layer_idx], quad_ids, quad_ents)
            means = merge_binding_diffs_3_and_4(means, means_4)
        int_val = run_intervened_binding_forward(
            loaded_model=loaded_model,
            layer_idx=layer_idx,
            deltas=means,
            records=val_records,
            prepared=prepared_val,
            alpha=alpha,
            mode="cyclic",
            site_mode="entity_only",
            batch_size=batch_size,
        )
        metrics = evaluate_binding_intervention(clean_val, int_val, prepared_val, self_swap_tfr=None)
        sweep_rows.append(
            {
                "rel_depth": rel_d,
                "layer_idx": int(layer_idx),
                "tfr": metrics["tfr"],
                "delta_ld_mean": metrics["delta_ld_mean"],
                "clean_acc": metrics["clean_acc"],
                "cvr": metrics["cvr"],
                "kl_mean": metrics["kl_mean"],
            }
        )

    best_bind = max(sweep_rows, key=lambda r: (np.nan_to_num(r["tfr"], nan=-1.0), np.nan_to_num(r["delta_ld_mean"], nan=-999.0)))
    best_read = max(sweep_rows, key=lambda r: (np.nan_to_num(r["delta_ld_mean"], nan=-999.0), np.nan_to_num(r["tfr"], nan=-1.0)))
    # Injection layer for multi-hop bridge: peak in middle-to-upper half (0.4..0.7) or best_bind
    mid_rows = [r for r in sweep_rows if 0.35 <= r["rel_depth"] <= 0.75] or sweep_rows
    best_inj = max(mid_rows, key=lambda r: (np.nan_to_num(r["tfr"], nan=-1.0), np.nan_to_num(r["delta_ld_mean"], nan=-999.0)))

    return {
        "l_bind": int(best_bind["layer_idx"]),
        "l_bind_rel": float(best_bind["rel_depth"]),
        "l_read": int(best_read["layer_idx"]),
        "l_read_rel": float(best_read["rel_depth"]),
        "l_inj": int(best_inj["layer_idx"]),
        "l_inj_rel": float(best_inj["rel_depth"]),
        "sweep": sweep_rows,
    }


def run_bridge_replacement_eval(
    loaded_model: LoadedModel,
    layer_idx: int,
    prompts: Sequence[str],
    target_positions: Sequence[int],
    replacement_vectors: torch.Tensor | np.ndarray,
    batch_size: int = 16,
    max_new_tokens: int = 5,
) -> list[str]:
    """Run ReplacementBridgeHook at layer_idx and greedy-decode continuation strings."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "right"
    device = loaded_model.device
    hook = ReplacementBridgeHook(loaded_model, layer_idx=layer_idx, alpha=1.0)
    preds: list[str] = []

    try:
        with hook, torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                end = min(start + batch_size, len(prompts))
                batch_p = list(prompts[start:end])
                hook.set_batch(target_positions[start:end], replacement_vectors[start:end])
                enc = tok(batch_p, return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                # First forward pass applies replacement at target_positions;
                # subsequent greedy steps decode up to max_new_tokens without re-hook distortion
                out = loaded_model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
                last_pos = attn.sum(dim=1) - 1
                rows = torch.arange(input_ids.shape[0], device=device)
                first_ids = torch.argmax(out.logits[rows, last_pos, :], dim=-1)
                preds.extend(_decode_first_tokens(tok, first_ids.tolist()))
    finally:
        tok.padding_side = orig_side
    return preds


def _truncate_at_stops(text: str, stop_strings: Sequence[str]) -> str:
    cut = len(text)
    for st in stop_strings:
        idx = text.find(st)
        if 0 <= idx < cut:
            cut = idx
    return text[:cut].strip()


def _shift_positions_for_left_pad(
    positions: Sequence[Sequence[int]],
    attention_mask: torch.Tensor,
) -> list[list[int]]:
    """Shift right-padded/unpadded token positions for left-padded batched generate()."""
    seq_len = int(attention_mask.shape[1])
    shifted: list[list[int]] = []
    for b, pos_list in enumerate(positions):
        real_len = int(attention_mask[b].sum().item())
        pad_offset = seq_len - real_len
        shifted.append([int(p) + pad_offset for p in pos_list])
    return shifted


def _build_stop_criteria(tokenizer: Any, stop_strings: Sequence[str], prompt_len: int) -> Any:
    from transformers import StoppingCriteria, StoppingCriteriaList

    stop_set = set(stop_strings)

    class _StopOnSubstrings(StoppingCriteria):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
            for b in range(input_ids.shape[0]):
                txt = tokenizer.decode(input_ids[b, prompt_len:], skip_special_tokens=True)
                if not any(st in txt for st in stop_set):
                    return False
            return True

    return StoppingCriteriaList([_StopOnSubstrings()])


def run_clean_generation(
    loaded_model: LoadedModel,
    prompts: Sequence[str],
    max_new_tokens: int = 8,
    stop_strings: Sequence[str] = ("\n", ".", ","),
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run clean greedy generation returning BOTH Step-0 logits and multi-token gen_texts."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "left"
    device = loaded_model.device

    all_logits: list[torch.Tensor] = []
    all_pred_ids: list[int] = []
    all_gen_texts: list[str] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = list(prompts[start : start + batch_size])
                enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                prompt_len = int(input_ids.shape[1])
                stop_crit = _build_stop_criteria(tok, stop_strings, prompt_len)
                gen_out = loaded_model.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    stopping_criteria=stop_crit,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                step0_logits = gen_out.scores[0].detach().to(dtype=torch.float32, device="cpu")
                pred_ids = torch.argmax(step0_logits, dim=-1).tolist()
                all_logits.append(step0_logits)
                all_pred_ids.extend(int(x) for x in pred_ids)
                seqs = gen_out.sequences[:, prompt_len:]
                for b in range(seqs.shape[0]):
                    raw_txt = tok.decode(seqs[b], skip_special_tokens=True)
                    all_gen_texts.append(_truncate_at_stops(raw_txt, stop_strings))
    finally:
        tok.padding_side = orig_side

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0), dtype=torch.float32)
    return {
        "logits": logits_cat,
        "pred_ids": all_pred_ids,
        "pred_strings": _decode_first_tokens(tok, all_pred_ids),
        "gen_texts": all_gen_texts,
    }


def run_multilayer_bridge_generation(
    loaded_model: LoadedModel,
    layers: Sequence[int],
    prompts: Sequence[str],
    target_positions: Sequence[int],
    vectors_by_layer: dict[int, torch.Tensor | np.ndarray],
    alpha: float = 0.75,
    norm_match: bool = True,
    max_new_tokens: int = 16,
    stop_strings: Sequence[str] = ("\n", "."),
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run MultiLayerBridgeHook with KV-cached greedy generation (Step-0 logits + gen_texts)."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "left"
    device = loaded_model.device
    hook = MultiLayerBridgeHook(loaded_model, layers=layers, alpha=alpha, norm_match=norm_match)

    all_logits: list[torch.Tensor] = []
    all_pred_ids: list[int] = []
    all_gen_texts: list[str] = []
    try:
        with hook, torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                end = min(start + batch_size, len(prompts))
                enc = tok(list(prompts[start:end]), return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                shifted = [p[0] for p in _shift_positions_for_left_pad([[int(x)] for x in target_positions[start:end]], attn)]
                batch_vecs = {l: vectors_by_layer[l][start:end] for l in layers}
                hook.set_batch(shifted, batch_vecs)
                prompt_len = int(input_ids.shape[1])
                stop_crit = _build_stop_criteria(tok, stop_strings, prompt_len)
                gen_out = loaded_model.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    stopping_criteria=stop_crit,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                step0_logits = gen_out.scores[0].detach().to(dtype=torch.float32, device="cpu")
                pred_ids = torch.argmax(step0_logits, dim=-1).tolist()
                all_logits.append(step0_logits)
                all_pred_ids.extend(int(x) for x in pred_ids)
                seqs = gen_out.sequences[:, prompt_len:]
                for b in range(seqs.shape[0]):
                    raw_txt = tok.decode(seqs[b], skip_special_tokens=True)
                    all_gen_texts.append(_truncate_at_stops(raw_txt, stop_strings))
    finally:
        tok.padding_side = orig_side

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0), dtype=torch.float32)
    return {
        "logits": logits_cat,
        "pred_ids": all_pred_ids,
        "pred_strings": _decode_first_tokens(tok, all_pred_ids),
        "gen_texts": all_gen_texts,
    }


def run_multilayer_binding_generation(
    loaded_model: LoadedModel,
    layers: Sequence[int],
    deltas_by_layer: dict[int, dict[tuple[int, int], Any]],
    records: Sequence[dict[str, Any]],
    prepared: dict[str, Any],
    alpha: float = 1.0,
    layer_scale_mode: str = "scaled",
    mode: str = "cyclic",
    site_mode: str = "context_attr_only",
    attr_deltas_by_layer: dict[int, dict[tuple[int, int], Any]] | None = None,
    max_new_tokens: int = 8,
    stop_strings: Sequence[str] = ("\n", ".", ","),
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run MultiLayerAdditiveBindingHook with KV-cached greedy generation (Step-0 logits + gen_texts)."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "left"
    device = loaded_model.device
    prompts = [r["prompt"] for r in records]
    ent_pos = prepared["entity_positions"]
    attr_pos = prepared["attr_positions"]
    q_pos = prepared.get("query_positions", [[] for _ in records])
    q_slots = prepared.get("query_slots", [int(r["query_slot"]) for r in records])
    n_slots = prepared.get("num_slots", [int(r["num_slots"]) for r in records])

    all_logits: list[torch.Tensor] = []
    all_pred_ids: list[int] = []
    all_gen_texts: list[str] = []
    hook = MultiLayerAdditiveBindingHook(
        loaded_model=loaded_model,
        layers=layers,
        deltas_by_layer=deltas_by_layer,
        alpha=alpha,
        layer_scale_mode=layer_scale_mode,
        mode=mode,
        site_mode=site_mode,
        attr_deltas_by_layer=attr_deltas_by_layer,
    )
    try:
        with hook, torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                end = min(start + batch_size, len(prompts))
                enc = tok(prompts[start:end], return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                hook.set_batch_positions(
                    _shift_positions_for_left_pad(ent_pos[start:end], attn),
                    _shift_positions_for_left_pad(attr_pos[start:end], attn),
                    _shift_positions_for_left_pad(q_pos[start:end], attn),
                    q_slots[start:end],
                    n_slots[start:end],
                )
                prompt_len = int(input_ids.shape[1])
                stop_crit = _build_stop_criteria(tok, stop_strings, prompt_len)
                gen_out = loaded_model.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    stopping_criteria=stop_crit,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                step0_logits = gen_out.scores[0].detach().to(dtype=torch.float32, device="cpu")
                pred_ids = torch.argmax(step0_logits, dim=-1).tolist()
                all_logits.append(step0_logits)
                all_pred_ids.extend(int(x) for x in pred_ids)
                seqs = gen_out.sequences[:, prompt_len:]
                for b in range(seqs.shape[0]):
                    raw_txt = tok.decode(seqs[b], skip_special_tokens=True)
                    all_gen_texts.append(_truncate_at_stops(raw_txt, stop_strings))
    finally:
        tok.padding_side = orig_side

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0), dtype=torch.float32)
    return {
        "logits": logits_cat,
        "pred_ids": all_pred_ids,
        "pred_strings": _decode_first_tokens(tok, all_pred_ids),
        "gen_texts": all_gen_texts,
    }


def run_bridge_replacement_generation(
    loaded_model: LoadedModel,
    layer_idx: int,
    prompts: Sequence[str],
    target_positions: Sequence[int],
    replacement_vectors: torch.Tensor | np.ndarray,
    alpha: float = 1.0,
    norm_match: bool = False,
    max_new_tokens: int = 16,
    stop_strings: Sequence[str] = ("\n", "."),
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run ReplacementBridgeHook with KV-cached greedy generation (Step-0 logits + gen_texts)."""
    tok = loaded_model.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "left"
    device = loaded_model.device
    hook = ReplacementBridgeHook(loaded_model, layer_idx=layer_idx, alpha=alpha, norm_match=norm_match)

    all_logits: list[torch.Tensor] = []
    all_pred_ids: list[int] = []
    all_gen_texts: list[str] = []
    try:
        with hook, torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                end = min(start + batch_size, len(prompts))
                enc = tok(list(prompts[start:end]), return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                shifted = [p[0] for p in _shift_positions_for_left_pad([[int(x)] for x in target_positions[start:end]], attn)]
                hook.set_batch(shifted, replacement_vectors[start:end])
                prompt_len = int(input_ids.shape[1])
                stop_crit = _build_stop_criteria(tok, stop_strings, prompt_len)
                gen_out = loaded_model.model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    stopping_criteria=stop_crit,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                step0_logits = gen_out.scores[0].detach().to(dtype=torch.float32, device="cpu")
                pred_ids = torch.argmax(step0_logits, dim=-1).tolist()
                all_logits.append(step0_logits)
                all_pred_ids.extend(int(x) for x in pred_ids)
                seqs = gen_out.sequences[:, prompt_len:]
                for b in range(seqs.shape[0]):
                    raw_txt = tok.decode(seqs[b], skip_special_tokens=True)
                    all_gen_texts.append(_truncate_at_stops(raw_txt, stop_strings))
    finally:
        tok.padding_side = orig_side

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 0), dtype=torch.float32)
    return {
        "logits": logits_cat,
        "pred_ids": all_pred_ids,
        "pred_strings": _decode_first_tokens(tok, all_pred_ids),
        "gen_texts": all_gen_texts,
    }
