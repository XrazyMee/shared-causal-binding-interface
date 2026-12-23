from __future__ import annotations

from typing import Any, Iterable, Sequence


def filter_shared_single_token_words(
    words: Sequence[str],
    tokenizers: Sequence[Any],
    prefix: str = " ",
) -> list[str]:
    """Keep only words whose prefixed form (' ' + w) encodes to a single token in all tokenizers."""
    if not tokenizers:
        return list(words)
    valid: list[str] = []
    seen: set[str] = set()
    for word in words:
        if word in seen:
            continue
        is_single = True
        for tok in tokenizers:
            ids = tok.encode(prefix + word, add_special_tokens=False)
            if len(ids) != 1:
                is_single = False
                break
        if is_single:
            valid.append(word)
            seen.add(word)
    return valid


def find_entity_last_token_pos(
    prompt: str,
    char_start: int,
    char_end: int,
    tokenizer: Any,
) -> tuple[int, int]:
    """Locate the exact last subword token index covering [char_start, char_end) and subword length L(e)."""
    if not (0 <= char_start < char_end <= len(prompt)):
        raise ValueError(f"Invalid character span [{char_start}, {char_end}) for prompt length {len(prompt)}")

    offsets: list[tuple[int, int]] | None = None
    try:
        enc = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
        input_ids: list[int] = enc["input_ids"]
        if "offset_mapping" in enc and enc["offset_mapping"] is not None:
            offsets = enc["offset_mapping"]
    except (NotImplementedError, TypeError, ValueError):
        input_ids = tokenizer.encode(prompt, add_special_tokens=True)

    if offsets is None:
        # Fallback for slow tokenizers (e.g., RWKV-7 World tokenizer) via cumulative prefix decoding
        offsets = []
        prev_len = 0
        for i in range(len(input_ids)):
            cur_text = tokenizer.decode(input_ids[: i + 1], skip_special_tokens=True)
            cur_len = len(cur_text)
            offsets.append((prev_len, cur_len))
            prev_len = cur_len

    overlapping: list[int] = []
    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            # Special tokens (BOS/EOS/PAD) have (0, 0)
            continue
        if tok_start < char_end and tok_end > char_start:
            overlapping.append(idx)

    if not overlapping:
        raise ValueError(
            f"No subword token overlaps span [{char_start}, {char_end}) = {prompt[char_start:char_end]!r}"
        )

    # Keep contiguous token span (handles multi-byte UTF-8 chars split across byte-BPE tokens in slow tokenizers)
    start_idx, end_idx = overlapping[0], overlapping[-1]
    while end_idx + 1 < len(input_ids) and "\ufffd" in tokenizer.decode(
        input_ids[start_idx : end_idx + 1], skip_special_tokens=False
    ):
        end_idx += 1
    overlapping = list(range(start_idx, end_idx + 1))

    target_text = prompt[char_start:char_end]
    span_ids = [input_ids[i] for i in overlapping]
    decoded = tokenizer.decode(span_ids, skip_special_tokens=False)

    norm_target = " ".join(target_text.split())
    norm_decoded = " ".join(decoded.split())
    if target_text not in decoded and norm_target not in norm_decoded:
        raise AssertionError(
            f"Decoded token span {decoded!r} does not contain target span {target_text!r} "
            f"(indices={overlapping}, prompt_slice={prompt[max(0, char_start - 15):char_end + 15]!r})"
        )

    return overlapping[-1], len(overlapping)


def _normalize_term(term: str) -> str:
    return " ".join(term.strip().lower().split())


def extract_vocab_terms(records: Iterable[dict[str, Any]]) -> set[str]:
    """Extract normalized entity and attribute terms from dataset records."""
    terms: set[str] = set()
    for rec in records:
        for span in rec.get("entity_spans", []):
            txt = span.get("text")
            if txt:
                terms.add(_normalize_term(str(txt)))
        for span in rec.get("attr_spans", []):
            txt = span.get("text")
            if txt:
                terms.add(_normalize_term(str(txt)))
        for span in rec.get("secondary_attr_spans", []):
            txt = span.get("text")
            if txt:
                terms.add(_normalize_term(str(txt)))
        for ans in rec.get("slot_answers", []):
            if ans:
                terms.add(_normalize_term(str(ans)))
        for key in ("gold_answer", "e1", "e2", "entity", "attribute"):
            val = rec.get(key)
            if val:
                terms.add(_normalize_term(str(val)))
    return terms


def assert_disjoint_vocab(
    anchor_records: Iterable[dict[str, Any]],
    eval_records: Iterable[dict[str, Any]],
    context: str = "anchor vs eval",
) -> None:
    """Assert zero overlap between anchor and evaluation entity/attribute vocabularies."""
    anchor_terms = extract_vocab_terms(anchor_records)
    eval_terms = extract_vocab_terms(eval_records)
    overlap = sorted(anchor_terms.intersection(eval_terms))
    if overlap:
        sample = ", ".join(overlap[:15])
        raise AssertionError(
            f"Vocabulary leakage detected ({context}): {len(overlap)} overlapping terms: [{sample}]"
        )
