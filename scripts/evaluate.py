"""Cross-architecture counterfactual binding evaluation CLI (exact paper protocol).

Protocol:
  - Uses 3-slot + 4-slot merged role contrasts (10,800 three-slot + four-slot directions).
  - Applies attribute-site multi-layer scaled injection: +(alpha*_B / |W_B|) * Phi(Delta b).
  - Reads per-recipient calibrated gain alpha*_B and window W_B from calibration.json (overridable via CLI).
  - Evaluates Basic & Shuffled-order via first-token forward, and Multi-token & Natural-context via 8-token greedy generation.
  - Compares Within-model, Phi_bind, Entity (Phi_sem), Shuffled roles, Random orthogonal, and optional Phi_iKey.
  - Computes paired McNemar & Wilcoxon tests with Holm-Bonferroni correction and 95% bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.alignment.ikey_unpaired import fit_ikey_unpaired
from src.alignment.procrustes import (
    compute_empirical_binding_diffs,
    fit_binding_procrustes,
    fit_random_orthogonal_mapper,
    fit_semantic_procrustes,
    fit_shuffled_slot_procrustes,
    merge_binding_diffs_3_and_4,
)
from src.eval.metrics import compute_delta_ld, compute_generation_metrics, compute_ntp
from src.eval.runner import (
    evaluate_binding_intervention,
    prepare_binding_eval,
    run_clean_forward,
    run_clean_generation,
    run_multilayer_binding_forward,
    run_multilayer_binding_generation,
)
from src.eval.stats import bootstrap_ci, holm_bonferroni, mcnemar_test, wilcoxon_test
from src.models.loader import load_model
from src.utils.config import configure_hf_env, load_models_config, set_seed
from src.utils.io import load_activation_cache, load_jsonl
from src.utils.logging_utils import get_logger
from src.utils.memory import release_model

logger = get_logger("evaluate")

CORE_TASKS = {
    "basic": ("benchmarks/basic.jsonl", False),
    "shuffled_order": ("benchmarks/shuffled_order.jsonl", False),
    "multi_token": ("benchmarks/multi_token.jsonl", True),
    "natural_context": ("benchmarks/natural_context.jsonl", True),
}

# Frozen Table 2 operating points (matched single-layer comparison: Basic & Natural-context)
PAPER_TABLE2_PEAKS = {
    "olmo3-7b": 12,
    "ministral3-8b": 11,
    "qwen3-8b": 15,
    "qwen35-9b": 10,
    "gemma4-12b": 24,
}
PAPER_FROZEN_GAINS = {
    "olmo3-7b": 4.0,
    "ministral3-8b": 6.0,
    "qwen3-8b": 6.0,
    "qwen35-9b": 6.0,
    "gemma4-12b": 8.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/activations"))
    parser.add_argument("--calibration-file", type=Path, default=Path("outputs/alignments/calibration.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--source", type=str, default=None, help="Optional single donor model name")
    parser.add_argument("--target", type=str, default=None, help="Optional single recipient model name")
    parser.add_argument("--alpha", type=float, default=None, help="Optional override for recipient gain alpha*")
    parser.add_argument("--window", type=float, nargs=2, default=None, help="Optional override for relative depth window")
    parser.add_argument("--single-layer", action="store_true", help="Evaluate at calibrated recipient peak_layer")
    parser.add_argument("--paper-table2", action="store_true", help="Use frozen paper Table 2 config (per-model peak layers, frozen gains, Basic & Natural-context)")
    parser.add_argument("--include-ikey", action="store_true", help="Include unpaired iKey baseline")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _all_models(models_cfg: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for group in ("core_models", "cross_scale_models", "cross_paradigm_models"):
        for m in models_cfg.get(group, []):
            out.setdefault(m["name"], m)
    return out


def _window_layers(num_layers: int, lo: float, hi: float) -> list[int]:
    return [i for i in range(num_layers) if lo - 1e-6 <= (i / float(max(1, num_layers - 1))) <= hi + 1e-6]


def _nearest_layer(l_b: int, n_a: int, n_b: int, avail_a: list[int]) -> int:
    ideal = int(round((l_b / float(max(1, n_b - 1))) * float(max(1, n_a - 1))))
    return min(avail_a, key=lambda x: abs(x - ideal))


def _map_deltas(deltas: dict[tuple[int, int], np.ndarray], mapper: Any) -> dict[tuple[int, int], np.ndarray]:
    return {k: mapper.transform_delta(v[None, :])[0] for k, v in deltas.items()}


def _first_token_id(tok: Any, text: str) -> int:
    ids = tok.encode(" " + text.strip(), add_special_tokens=False)
    return int(ids[0]) if ids else int(tok.encode(text.strip(), add_special_tokens=False)[0])


def main() -> None:
    args = parse_args()
    configure_hf_env()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models_cfg = load_models_config(args.models_config)
    registry = _all_models(models_cfg)
    core_names = [m["name"] for m in models_cfg.get("core_models", [])]

    sources = [args.source] if args.source else core_names
    targets = [args.target] if args.target else core_names
    cal_meta = json.loads(args.calibration_file.read_text(encoding="utf-8")) if args.calibration_file.exists() else {}

    anchor_bind3 = load_jsonl(args.data_dir / "anchors/role_contrast_3slot.jsonl")
    anchor_bind4 = load_jsonl(args.data_dir / "anchors/role_contrast_4slot.jsonl")
    triple_ids = [r["triple_id"] for r in anchor_bind3]
    slot_ents3 = [[sp["text"] for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])] for r in anchor_bind3]
    quad_ids = [r["triple_id"] for r in anchor_bind4]
    slot_ents4 = [[sp["text"] for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])] for r in anchor_bind4]

    needed_models = sorted(set(sources) | set(targets))
    caches: dict[str, dict[str, Any]] = {}
    for name in needed_models:
        sem_t, _ = load_activation_cache(args.cache_dir / f"{name}_entity_anchors.safetensors")
        e3_t, _ = load_activation_cache(args.cache_dir / f"{name}_bind3_ent.safetensors")
        a3_t, _ = load_activation_cache(args.cache_dir / f"{name}_bind3_attr.safetensors")
        e4_t, _ = load_activation_cache(args.cache_dir / f"{name}_bind4_ent.safetensors")
        a4_t, _ = load_activation_cache(args.cache_dir / f"{name}_bind4_attr.safetensors")
        entry = {"sem": sem_t, "e3": e3_t, "a3": a3_t, "e4": e4_t, "a4": a4_t}
        if args.include_ikey:
            ik_t, _ = load_activation_cache(args.cache_dir / f"{name}_ikey_pool.safetensors")
            entry["ikey"] = ik_t
        caches[name] = entry

    def get_diffs(name: str, l: int):
        c = caches[name]
        m3e, _ = compute_empirical_binding_diffs(c["e3"][l], triple_ids, slot_ents3)
        m4e, _ = compute_empirical_binding_diffs(c["e4"][l], quad_ids, slot_ents4)
        m3a, dma = compute_empirical_binding_diffs(c["a3"][l], triple_ids, slot_ents3)
        m4a, _ = compute_empirical_binding_diffs(c["a4"][l], quad_ids, slot_ents4)
        return merge_binding_diffs_3_and_4(m3e, m4e), merge_binding_diffs_3_and_4(m3a, m4a), dma

    eval_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []

    for tgt in targets:
        m_tgt = registry[tgt]
        logger.info("Loading recipient %s (%s)...", tgt, m_tgt["hf_id"])
        lm_b = load_model(m_tgt["hf_id"], dtype=m_tgt.get("dtype", "bfloat16"), alias=tgt)
        try:
            if args.paper_table2:
                pk_b = int(PAPER_TABLE2_PEAKS[tgt])
                win_b = [pk_b]
                alpha_b = float(args.alpha) if args.alpha is not None else float(PAPER_FROZEN_GAINS[tgt])
                active_tasks = {k: CORE_TASKS[k] for k in ("basic", "natural_context")}
            elif args.single_layer:
                pk_b = int(cal_meta[tgt]["peak_layer"])
                win_b = [pk_b]
                alpha_b = float(args.alpha) if args.alpha is not None else float(cal_meta[tgt]["alpha_star"])
                active_tasks = CORE_TASKS
            else:
                win_b = (
                    _window_layers(lm_b.num_layers, args.window[0], args.window[1])
                    if args.window
                    else list(cal_meta[tgt]["window_layers"])
                )
                alpha_b = float(args.alpha) if args.alpha is not None else float(cal_meta[tgt]["alpha_star"])
                active_tasks = CORE_TASKS
            self_e, self_a, self_dma = {}, {}, {}
            for lb in win_b:
                se, sa, dma = get_diffs(tgt, lb)
                self_e[lb], self_a[lb], self_dma[lb] = se, sa, dma

            # Precompute clean outputs, NTP bundles & Within-model reference per task
            task_bundles: dict[str, Any] = {}
            for task_name, (rel_path, use_gen) in active_tasks.items():
                recs = load_jsonl(args.data_dir / rel_path)
                prep = prepare_binding_eval(recs, lm_b.tokenizer, mode="cyclic")
                ntp_recs = [dict(r, prompt=r["ntp_prompt"], query_slot=r["ntp_query_slot"], gold_answer=r["ntp_gold_answer"]) for r in recs]
                prep_ntp = prepare_binding_eval(ntp_recs, lm_b.tokenizer, mode="local_swap")
                if use_gen:
                    clean_ntp = run_clean_generation(lm_b, [r["prompt"] for r in ntp_recs], max_new_tokens=8, batch_size=args.batch_size)
                    in_ntp_s = run_multilayer_binding_generation(
                        lm_b, win_b, self_e, ntp_recs, prep_ntp,
                        alpha=alpha_b, layer_scale_mode="scaled", mode="local_swap",
                        site_mode="context_attr_only", attr_deltas_by_layer=self_a,
                        max_new_tokens=8, batch_size=args.batch_size,
                    )
                    ntp_self = float(compute_ntp(clean_ntp["gen_texts"], prep_ntp["gold_answers"], in_ntp_s["gen_texts"])["ntp"])
                    clean_out = run_clean_generation(lm_b, [r["prompt"] for r in recs], max_new_tokens=8, batch_size=args.batch_size)
                    int_s = run_multilayer_binding_generation(
                        lm_b, win_b, self_e, recs, prep,
                        alpha=alpha_b, layer_scale_mode="scaled", mode="cyclic",
                        site_mode="context_attr_only", attr_deltas_by_layer=self_a,
                        max_new_tokens=8, batch_size=args.batch_size,
                    )
                    gm_s = compute_generation_metrics(clean_out["gen_texts"], prep["gold_answers"], int_s["gen_texts"], prep["target_answers"], [r["slot_answers"] for r in recs])
                    self_tfr = float(gm_s["tfr_gen"])
                    orig_ids = [_first_token_id(lm_b.tokenizer, g) for g in prep["gold_answers"]]
                    tgt_ids = [_first_token_id(lm_b.tokenizer, t) for t in prep["target_answers"]]
                    c_idx_s = np.where(gm_s["clean_mask_gen"])[0]
                    dld_s = compute_delta_ld(clean_out["logits"][c_idx_s], int_s["logits"][c_idx_s], [orig_ids[i] for i in c_idx_s], [tgt_ids[i] for i in c_idx_s])
                    ci_s = bootstrap_ci(np.asarray(gm_s["tfr_gen_hits"], dtype=bool), n_resamples=2000, seed=args.seed)
                    eval_rows.append({
                        "donor": tgt, "recipient": tgt, "task": task_name, "method": "within_model",
                        "alpha_star": alpha_b, "n_clean": int(gm_s["n_clean_gen"]),
                        "flip_rate": self_tfr, "ci_low": float(ci_s["ci_low"]), "ci_high": float(ci_s["ci_high"]),
                        "recovery": 1.0, "delta_ld": float(dld_s["mean"]),
                        "untouched_rate": ntp_self, "valid_rate": float(gm_s["cvr_gen"]),
                    })
                    task_bundles[task_name] = (recs, prep, clean_out, self_tfr, True, orig_ids, tgt_ids, ntp_recs, prep_ntp, clean_ntp)
                else:
                    clean_ntp = run_clean_forward(lm_b, [r["prompt"] for r in ntp_recs], batch_size=args.batch_size)
                    in_ntp_s = run_multilayer_binding_forward(
                        lm_b, win_b, self_e, ntp_recs, prep_ntp,
                        alpha=alpha_b, layer_scale_mode="scaled", mode="local_swap",
                        site_mode="context_attr_only", attr_deltas_by_layer=self_a, batch_size=args.batch_size,
                    )
                    ntp_self = float(compute_ntp(clean_ntp["pred_strings"], prep_ntp["gold_answers"], in_ntp_s["pred_strings"])["ntp"])
                    clean_out = run_clean_forward(lm_b, [r["prompt"] for r in recs], batch_size=args.batch_size)
                    int_s = run_multilayer_binding_forward(
                        lm_b, win_b, self_e, recs, prep,
                        alpha=alpha_b, layer_scale_mode="scaled", mode="cyclic",
                        site_mode="context_attr_only", attr_deltas_by_layer=self_a, batch_size=args.batch_size,
                    )
                    ev_s = evaluate_binding_intervention(clean_out, int_s, prep)
                    self_tfr = float(ev_s["tfr"])
                    ci_s = bootstrap_ci(np.asarray(ev_s["tfr_hits"], dtype=bool), n_resamples=2000, seed=args.seed)
                    eval_rows.append({
                        "donor": tgt, "recipient": tgt, "task": task_name, "method": "within_model",
                        "alpha_star": alpha_b, "n_clean": int(ev_s["n_clean"]),
                        "flip_rate": self_tfr, "ci_low": float(ci_s["ci_low"]), "ci_high": float(ci_s["ci_high"]),
                        "recovery": 1.0, "delta_ld": float(ev_s["delta_ld_mean"]),
                        "untouched_rate": ntp_self, "valid_rate": float(ev_s["cvr"]),
                    })
                    task_bundles[task_name] = (recs, prep, clean_out, self_tfr, False, None, None, ntp_recs, prep_ntp, clean_ntp)

            for src in sources:
                if src == tgt:
                    continue
                avail_a = sorted(caches[src]["sem"].keys())
                na = cal_meta.get(src, {}).get("num_layers", max(caches[src]["a3"].keys()) + 1)

                mappers_by_method: dict[str, dict[int, Any]] = {
                    "phi_bind": {}, "phi_sem": {}, "shuffled_roles": {}, "random_orthogonal": {},
                }
                if args.include_ikey:
                    mappers_by_method["phi_ikey"] = {}
                src_e, src_a = {}, {}

                for lb in win_b:
                    if args.paper_table2:
                        la = int(PAPER_TABLE2_PEAKS[src])
                    elif args.single_layer:
                        la = int(cal_meta[src]["peak_layer"])
                    else:
                        la = _nearest_layer(lb, na, lm_b.num_layers, avail_a)
                    se_a, sa_a, dma_a = get_diffs(src, la)
                    src_e[lb], src_a[lb] = se_a, sa_a
                    Xa_sem = np.asarray(caches[src]["sem"][la].numpy() if hasattr(caches[src]["sem"][la], "numpy") else caches[src]["sem"][la])
                    Xb_sem = np.asarray(caches[tgt]["sem"][lb].numpy() if hasattr(caches[tgt]["sem"][lb], "numpy") else caches[tgt]["sem"][lb])
                    n_fit = int(round(0.75 * len(Xa_sem)))
                    mappers_by_method["phi_bind"][lb] = fit_binding_procrustes(dma_a, self_dma[lb])
                    mappers_by_method["phi_sem"][lb] = fit_semantic_procrustes(Xa_sem[:n_fit], Xb_sem[:n_fit])
                    mappers_by_method["shuffled_roles"][lb] = fit_shuffled_slot_procrustes(sa_a, self_a[lb], seed=args.seed + lb)
                    mappers_by_method["random_orthogonal"][lb] = fit_random_orthogonal_mapper(dma_a, self_dma[lb], seed=args.seed + lb)
                    if args.include_ikey:
                        ik_a = np.asarray(caches[src]["ikey"][la].numpy() if hasattr(caches[src]["ikey"][la], "numpy") else caches[src]["ikey"][la])
                        ik_b = np.asarray(caches[tgt]["ikey"][lb].numpy() if hasattr(caches[tgt]["ikey"][lb], "numpy") else caches[tgt]["ikey"][lb])
                        m_ik, _ = fit_ikey_unpaired(ik_a, ik_b, n_concepts=128, seeds=(20, 21), verbose=False)
                        mappers_by_method["phi_ikey"][lb] = m_ik

                for task_name, (recs, prep, clean_out, self_tfr, use_gen, orig_ids, tgt_ids, ntp_recs, prep_ntp, clean_ntp) in task_bundles.items():
                    hits_by_m, dld_by_m = {}, {}
                    for mname, mdict in mappers_by_method.items():
                        me = {lb: _map_deltas(src_e[lb], mdict[lb]) for lb in win_b}
                        ma = {lb: _map_deltas(src_a[lb], mdict[lb]) for lb in win_b}
                        if use_gen:
                            in_ntp = run_multilayer_binding_generation(
                                lm_b, win_b, me, ntp_recs, prep_ntp,
                                alpha=alpha_b, layer_scale_mode="scaled", mode="local_swap",
                                site_mode="context_attr_only", attr_deltas_by_layer=ma,
                                max_new_tokens=8, batch_size=args.batch_size,
                            )
                            ntp_val = float(compute_ntp(clean_ntp["gen_texts"], prep_ntp["gold_answers"], in_ntp["gen_texts"])["ntp"])
                            io = run_multilayer_binding_generation(
                                lm_b, win_b, me, recs, prep,
                                alpha=alpha_b, layer_scale_mode="scaled", mode="cyclic",
                                site_mode="context_attr_only", attr_deltas_by_layer=ma,
                                max_new_tokens=8, batch_size=args.batch_size,
                            )
                            gm = compute_generation_metrics(
                                clean_out["gen_texts"], prep["gold_answers"], io["gen_texts"],
                                prep["target_answers"], [r["slot_answers"] for r in recs],
                                self_swap_tfr_gen=self_tfr,
                            )
                            c_idx = np.where(gm["clean_mask_gen"])[0]
                            dld = compute_delta_ld(
                                clean_out["logits"][c_idx], io["logits"][c_idx],
                                [orig_ids[i] for i in c_idx], [tgt_ids[i] for i in c_idx],
                            )
                            hits = np.asarray(gm["tfr_gen_hits"], dtype=bool)
                            ci = bootstrap_ci(hits, n_resamples=2000, seed=args.seed)
                            hits_by_m[mname] = hits
                            dld_by_m[mname] = np.asarray(dld["per_sample"])
                            eval_rows.append({
                                "donor": src, "recipient": tgt, "task": task_name, "method": mname,
                                "alpha_star": alpha_b, "n_clean": int(gm["n_clean_gen"]),
                                "flip_rate": float(gm["tfr_gen"]), "ci_low": float(ci["ci_low"]), "ci_high": float(ci["ci_high"]),
                                "recovery": float(gm["rr_gen"]) if gm["rr_gen"] is not None else float("nan"),
                                "delta_ld": float(dld["mean"]), "untouched_rate": ntp_val, "valid_rate": float(gm["cvr_gen"]),
                            })
                        else:
                            in_ntp = run_multilayer_binding_forward(
                                lm_b, win_b, me, ntp_recs, prep_ntp,
                                alpha=alpha_b, layer_scale_mode="scaled", mode="local_swap",
                                site_mode="context_attr_only", attr_deltas_by_layer=ma, batch_size=args.batch_size,
                            )
                            ntp_val = float(compute_ntp(clean_ntp["pred_strings"], prep_ntp["gold_answers"], in_ntp["pred_strings"])["ntp"])
                            io = run_multilayer_binding_forward(
                                lm_b, win_b, me, recs, prep,
                                alpha=alpha_b, layer_scale_mode="scaled", mode="cyclic",
                                site_mode="context_attr_only", attr_deltas_by_layer=ma, batch_size=args.batch_size,
                            )
                            ev = evaluate_binding_intervention(clean_out, io, prep, self_swap_tfr=self_tfr)
                            hits = np.asarray(ev["tfr_hits"], dtype=bool)
                            ci = bootstrap_ci(hits, n_resamples=2000, seed=args.seed)
                            hits_by_m[mname] = hits
                            dld_by_m[mname] = np.asarray(ev["delta_ld_per_sample"])
                            eval_rows.append({
                                "donor": src, "recipient": tgt, "task": task_name, "method": mname,
                                "alpha_star": alpha_b, "n_clean": int(ev["n_clean"]),
                                "flip_rate": float(ev["tfr"]), "ci_low": float(ci["ci_low"]), "ci_high": float(ci["ci_high"]),
                                "recovery": float(ev["rr"]), "delta_ld": float(ev["delta_ld_mean"]),
                                "untouched_rate": ntp_val, "valid_rate": float(ev["cvr"]),
                            })

                    # Paired McNemar & Wilcoxon vs random_orthogonal
                    for mname in mappers_by_method:
                        if mname == "random_orthogonal":
                            continue
                        mt = mcnemar_test(hits_by_m[mname], hits_by_m["random_orthogonal"])
                        wt = wilcoxon_test(dld_by_m[mname], dld_by_m["random_orthogonal"])
                        stat_rows.append({"donor": src, "recipient": tgt, "task": task_name, "method": mname, "vs": "random_orthogonal", "test": "mcnemar", "p_raw": float(mt["p_value"]), "n10": int(mt["n10"]), "n01": int(mt["n01"])})
                        stat_rows.append({"donor": src, "recipient": tgt, "task": task_name, "method": mname, "vs": "random_orthogonal", "test": "wilcoxon", "p_raw": float(wt["p_value"]), "n10": "", "n01": ""})
        finally:
            release_model(lm_b)

    if stat_rows:
        holm = holm_bonferroni([r["p_raw"] for r in stat_rows])
        for r, pa, sig in zip(stat_rows, holm["adjusted_p"], holm["significant"]):
            r["p_holm"] = float(pa)
            r["significant"] = bool(sig)

    pd.DataFrame(eval_rows).to_csv(args.output_dir / "binding_transfer.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(args.output_dir / "significance_tests.csv", index=False)
    logger.info("Saved binding_transfer.csv (%d rows) and significance_tests.csv (%d rows)", len(eval_rows), len(stat_rows))


if __name__ == "__main__":
    main()
