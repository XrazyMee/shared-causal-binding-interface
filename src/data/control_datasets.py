#!/usr/bin/env python3
"""Control datasets for mechanism verification: D4-BoxSwap/NoSwap, D2-DistractorPad, D1-4Slot-ZeroShot."""
from __future__ import annotations

import random
from typing import Any, Sequence

from src.data.binding_datasets import (
    EVAL_CITIES,
    EVAL_CONTAINERS,
    EVAL_ITEMS,
    EVAL_NAMES,
    EVAL_OBJECTS,
    _append_span,
)
from src.data.vocab_filter import assert_disjoint_vocab, filter_shared_single_token_words


def _load_anchor_records_if_exists(anchor_records: Sequence[dict[str, Any]] | None) -> Sequence[dict[str, Any]] | None:
    return anchor_records


def build_d4_box_swap_control(
    n: int = 200,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    anchor_records: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build N=200 paired 3-box state-tracking records (box_noswap vs box_swap).

    For box_swap: appends 'Then, the contents of the <box_0> and the <box_1> are swapped.'
    In both conditions, entity_spans are the 3 containers and attr_spans are the 3 initial items.
    For box_swap, gold_answer is the post-swap logical item in box_q;
    order_target_answer is the cyclic-shifted initial item (slot (q+1)%3);
    logical_target_answer is the cyclic-shifted logical item after swapping boxes 0 and 1.
    """
    rng = random.Random(seed + 4040)
    boxes = filter_shared_single_token_words(EVAL_CONTAINERS, tokenizers) if tokenizers else list(EVAL_CONTAINERS)
    items = filter_shared_single_token_words(EVAL_ITEMS, tokenizers) if tokenizers else list(EVAL_ITEMS)
    if len(boxes) < 3:
        boxes = list(EVAL_CONTAINERS)
    if len(items) < 3:
        items = list(EVAL_ITEMS)

    records: list[dict[str, Any]] = []
    for i in range(n):
        c_boxes = rng.sample(boxes, 3)
        c_items = rng.sample(items, 3)
        q_slot = i % 2  # query box 0 or box 1 so box_swap flips logical vs order target!

        parts: list[str] = []
        ent_sp: list[dict[str, Any]] = []
        attr_sp: list[dict[str, Any]] = []
        for k in range(3):
            if k > 0:
                parts.append(" ")
            parts.append("The ")
            _append_span(parts, ent_sp, c_boxes[k], k, "entity")
            parts.append(" initially contains the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        base_ctx = "".join(parts)

        # 1. BoxNoSwap
        noswap_q = f" Question: What is inside the {c_boxes[q_slot]}? Answer: Inside the {c_boxes[q_slot]} is the"
        noswap_order_tgt = c_items[(q_slot + 1) % 3]
        records.append(
            {
                "id": f"d4_boxnoswap_{i:04d}",
                "pair_id": i,
                "condition": "box_noswap",
                "prompt": base_ctx + noswap_q,
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_items[q_slot],
                "order_target_answer": noswap_order_tgt,
                "logical_target_answer": noswap_order_tgt,
                "slot_answers": c_items,
                "num_slots": 3,
                "domain": "D4-BoxNoSwap",
                "split": "test",
            }
        )

        # 2. BoxSwap: swap box 0 and box 1
        swap_ctx = base_ctx + f" Then, the contents of the {c_boxes[0]} and the {c_boxes[1]} are swapped."
        swap_q = f" Question: What is inside the {c_boxes[q_slot]} now? Answer: Inside the {c_boxes[q_slot]} is the"
        # After swapping box 0 and box 1: logical contents are [c_items[1], c_items[0], c_items[2]]
        logical_items = [c_items[1], c_items[0], c_items[2]]
        # Under cyclic item rotation pi(k) = (k+1)%3: c_items[k] -> c_items[(k+1)%3]
        # So box q_slot (which holds c_items[1 - q_slot]) gets c_items[((1 - q_slot) + 1) % 3]
        logical_tgt = c_items[((1 - q_slot) + 1) % 3]
        order_tgt = c_items[(q_slot + 1) % 3]
        records.append(
            {
                "id": f"d4_boxswap_{i:04d}",
                "pair_id": i,
                "condition": "box_swap",
                "prompt": swap_ctx + swap_q,
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": logical_items[q_slot],
                "order_target_answer": order_tgt,
                "logical_target_answer": logical_tgt,
                "slot_answers": logical_items,
                "num_slots": 3,
                "domain": "D4-BoxSwap",
                "split": "test",
            }
        )

    if anchor_records is not None:
        assert_disjoint_vocab(anchor_records, records)
    return records


def build_d1_4slot_unseen_extrapolation(
    n: int = 200,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    anchor_records: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build N=200 4-slot binding records testing unseen slot-3 extrapolation under mode='swap_03'.

    - query_slot alternates between 3 (half) and 0 (half), so swapping slot 0 <-> slot 3 flips it.
    - Slots 1 and 2 remain untouched for joint NTP evaluation.
    """
    rng = random.Random(seed + 4030)
    names = filter_shared_single_token_words(EVAL_NAMES, tokenizers) if tokenizers else list(EVAL_NAMES)
    cities = filter_shared_single_token_words(EVAL_CITIES, tokenizers) if tokenizers else list(EVAL_CITIES)
    if len(names) < 4:
        names = list(EVAL_NAMES)
    if len(cities) < 4:
        cities = list(EVAL_CITIES)

    records: list[dict[str, Any]] = []
    for i in range(n):
        c_names = rng.sample(names, 4)
        c_cities = rng.sample(cities, 4)
        q_slot = 3 if (i % 2 == 0) else 0
        parts: list[str] = []
        ent_sp: list[dict[str, Any]] = []
        attr_sp: list[dict[str, Any]] = []
        for k in range(4):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        records.append(
            {
                "id": f"d1_4slot_unseen_{i:04d}",
                "condition": "4slot_unseen_slot3",
                "prompt": ctx + f" Question: Where does {c_names[q_slot]} live? Answer: {c_names[q_slot]} lives in",
                "ntp_prompt_slot1": ctx + f" Question: Where does {c_names[1]} live? Answer: {c_names[1]} lives in",
                "ntp_gold_slot1": c_cities[1],
                "ntp_prompt_slot2": ctx + f" Question: Where does {c_names[2]} live? Answer: {c_names[2]} lives in",
                "ntp_gold_slot2": c_cities[2],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 4,
                "domain": "D1-4Slot-UnseenSlot3",
                "split": "test",
            }
        )

    if anchor_records is not None:
        assert_disjoint_vocab(anchor_records, records)
    return records


def build_d2_distractor_pad(
    n: int = 200,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    anchor_records: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build N=200 x 3 conditions (pad_0, pad_2, pad_5) with unequal-length neutral distractors."""
    rng = random.Random(seed + 2020)
    names = filter_shared_single_token_words(EVAL_NAMES, tokenizers) if tokenizers else list(EVAL_NAMES)
    cities = filter_shared_single_token_words(EVAL_CITIES, tokenizers) if tokenizers else list(EVAL_CITIES)
    if len(names) < 3:
        names = list(EVAL_NAMES)
    if len(cities) < 3:
        cities = list(EVAL_CITIES)

    distractors = [
        "The morning train arrived right on schedule at platform four.",
        "A mild breeze drifted across the quiet courtyard near the fountain.",
        "Several librarians sorted archival newspapers into wooden folders.",
        "The weather forecast predicted clear skies for the entire weekend.",
        "An old brass clock chimed softly from the corner of the hallway.",
        "Green leaves rustled gently above the stone bench outside.",
        "Two cyclists paused briefly by the bridge to check their map.",
        "Fresh coffee brewed in the small kitchen down the corridor.",
        "A distant bell echoed across the valley before sunset.",
        "Printed schedules hung neatly beside the main entrance door.",
    ]

    records: list[dict[str, Any]] = []
    for i in range(n):
        c_names = rng.sample(names, 3)
        c_cities = rng.sample(cities, 3)
        q_slot = i % 2
        for pad_k in (0, 2, 5):
            parts: list[str] = []
            ent_sp: list[dict[str, Any]] = []
            attr_sp: list[dict[str, Any]] = []
            for k in range(3):
                if k > 0:
                    parts.append(" ")
                    for _ in range(pad_k):
                        parts.append(rng.choice(distractors) + " ")
                _append_span(parts, ent_sp, c_names[k], k, "entity")
                parts.append(" lives in ")
                _append_span(parts, attr_sp, c_cities[k], k, "attr")
                parts.append(".")
            ctx = "".join(parts)
            records.append(
                {
                    "id": f"d2_pad{pad_k}_{i:04d}",
                    "condition": f"pad_{pad_k}",
                    "pad_sentences": pad_k,
                    "prompt": ctx + f" Question: Where does {c_names[q_slot]} live? Answer: {c_names[q_slot]} lives in",
                    "ntp_prompt": ctx + f" Question: Where does {c_names[2]} live? Answer: {c_names[2]} lives in",
                    "ntp_query_slot": 2,
                    "ntp_gold_answer": c_cities[2],
                    "entity_spans": ent_sp,
                    "attr_spans": attr_sp,
                    "query_slot": q_slot,
                    "gold_answer": c_cities[q_slot],
                    "slot_answers": c_cities,
                    "num_slots": 3,
                    "domain": f"D2-DistractorPad-{pad_k}",
                    "split": "test",
                }
            )

    if anchor_records is not None:
        assert_disjoint_vocab(anchor_records, records)
    return records


def build_d1_4slot_zeroshot(
    n: int = 200,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
    anchor_records: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build N=200 4-slot binding records for zero-shot 3-slot -> 4-slot local_swap generalization."""
    rng = random.Random(seed + 4004)
    names = filter_shared_single_token_words(EVAL_NAMES, tokenizers) if tokenizers else list(EVAL_NAMES)
    cities = filter_shared_single_token_words(EVAL_CITIES, tokenizers) if tokenizers else list(EVAL_CITIES)
    if len(names) < 4:
        names = list(EVAL_NAMES)
    if len(cities) < 4:
        cities = list(EVAL_CITIES)

    records: list[dict[str, Any]] = []
    for i in range(n):
        c_names = rng.sample(names, 4)
        c_cities = rng.sample(cities, 4)
        q_slot = i % 2  # local_swap swaps slots 0 and 1; slots 2 and 3 remain unperturbed
        parts: list[str] = []
        ent_sp: list[dict[str, Any]] = []
        attr_sp: list[dict[str, Any]] = []
        for k in range(4):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(" lives in ")
            _append_span(parts, attr_sp, c_cities[k], k, "attr")
            parts.append(".")
        ctx = "".join(parts)
        records.append(
            {
                "id": f"d1_4slot_{i:04d}",
                "condition": "4slot_zeroshot",
                "prompt": ctx + f" Question: Where does {c_names[q_slot]} live? Answer: {c_names[q_slot]} lives in",
                "ntp_prompt_slot2": ctx + f" Question: Where does {c_names[2]} live? Answer: {c_names[2]} lives in",
                "ntp_gold_slot2": c_cities[2],
                "ntp_prompt_slot3": ctx + f" Question: Where does {c_names[3]} live? Answer: {c_names[3]} lives in",
                "ntp_gold_slot3": c_cities[3],
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_cities[q_slot],
                "slot_answers": c_cities,
                "num_slots": 4,
                "domain": "D1-4Slot-ZeroShot",
                "split": "test",
            }
        )

    if anchor_records is not None:
        assert_disjoint_vocab(anchor_records, records)
    return records
