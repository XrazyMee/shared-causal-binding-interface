"""Extract residual activations, calibrate recipient operating points on val_bind,
and fit cross-architecture alignment operators & geometric diagnostics.

Protocol alignment:
  - Role-contrast Procrustes (phi_bind): fitted on 600 three-slot rotation groups (10,800 matched contrasts),
    with 200 four-slot rotation groups merged for extra-slot evaluation.
  - Static entity Procrustes (phi_sem): fitted on entity_anchors[:1500] and evaluated on 500 unseen
    disjoint entities (entity_anchors[1500:2000]) for static Top-1/Top-5 retrieval.
  - Entity-disjoint semantic split-half: entity_anchors[:1000] vs entity_anchors[1000:2000] (rank-32).
  - Unpaired iKey (phi_ikey, optional): fitted on per-model disjoint slices of ikey_entity_pool_8k.jsonl.
  - Held-out calibration: recipient gain alpha* and peak depth selected exclusively on calibration/val_bind.jsonl.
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
    merge_binding_diffs_3_and_4,
)
from src.eval.metrics import compute_debiased_cka, compute_ntp, compute_principal_angles
from src.eval.runner import (
    evaluate_binding_intervention,
    extract_anchor_bind_acts,
    extract_anchor_bind_attr_acts,
    extract_anchor_sem_acts,
    prepare_binding_eval,
    run_clean_forward,
    run_multilayer_binding_forward,
)
from src.models.loader import load_model
from src.utils.config import configure_hf_env, load_models_config, set_seed
from src.utils.io import load_activation_cache, load_jsonl, save_activation_cache
from src.utils.logging_utils import get_logger
from src.utils.memory import release_model

logger = get_logger("fit_alignment")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/activations"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/alignments"))
    parser.add_argument("--models", nargs="*", default=None, help="Subset of model names (default: core_models)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--fit-ikey", action="store_true", help="Also extract & fit unpaired iKey alignments")
    parser.add_argument(
        "--ikey-100k-dir",
        type=Path,
        default=None,
        help="Directory containing per-model <name>.txt lists from build_ikey_100k_pool.py (overrides bundled 8K pool)",
    )
    parser.add_argument("--skip-calibration", action="store_true", help="Skip val_bind gain/peak calibration")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _resolve_models(models_cfg: dict, selected: list[str] | None) -> list[dict]:
    pool: list[dict] = []
    seen: set[str] = set()
    for group in ("core_models", "cross_scale_models", "cross_paradigm_models"):
        for m in models_cfg.get(group, []):
            if m["name"] not in seen:
                seen.add(m["name"])
                pool.append(m)
    if not selected:
        return list(models_cfg.get("core_models", []))
    want = set(selected)
    return [m for m in pool if m["name"] in want]


def _window_layers(num_layers: int, lo: float = 0.2, hi: float = 0.5) -> list[int]:
    return [i for i in range(num_layers) if lo - 1e-6 <= (i / float(max(1, num_layers - 1))) <= hi + 1e-6]


def _nearest_layer(l_b: int, n_a: int, n_b: int, avail_a: list[int]) -> int:
    ideal = int(round((l_b / float(max(1, n_b - 1))) * float(max(1, n_a - 1))))
    return min(avail_a, key=lambda x: abs(x - ideal))


def _retrieval_top1_top5(mapped_a: np.ndarray, target_b: np.ndarray) -> tuple[float, float, float]:
    ma = mapped_a / np.maximum(np.linalg.norm(mapped_a, axis=1, keepdims=True), 1e-12)
    tb = target_b / np.maximum(np.linalg.norm(target_b, axis=1, keepdims=True), 1e-12)
    sim = ma @ tb.T
    n = sim.shape[0]
    gt = np.arange(n)
    top1 = float((np.argmax(sim, axis=1) == gt).mean())
    top5_idx = np.argpartition(-sim, kth=min(4, n - 1), axis=1)[:, :5]
    top5 = float(np.mean([gt[i] in top5_idx[i] for i in range(n)]))
    return top1, top5, float(np.mean(np.diag(sim)))


def _load_ikey_100k_records(ikey_100k_dir: Path, model_name: str) -> list[dict[str, Any]]:
    """Load per-model Wikipedia entity list written by build_ikey_100k_pool.py into anchor records."""
    path = ikey_100k_dir / f"{model_name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Per-model 100K entity list not found: {path}. Run scripts/build_ikey_100k_pool.py first.")
    phrases = (
        "", "In ", "The capital city of ", "The capital of ", "The domain of activity of ",
        "The expertise of ", "The genre played by ", "The headquarters of ", "The language of ",
        "The location of ", "The native language of ", "The occupation of ", "The profession of ",
        "Where is ",
    )
    recs: list[dict[str, Any]] = []
    for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines()):
        ent = raw.strip()
        if not ent:
            continue
        prefix = phrases[i % len(phrases)]
        prompt = f"{prefix}{ent}"
        start = len(prefix)
        recs.append({
            "id": f"ikey_100k_{model_name}_{i:06d}",
            "prompt": prompt,
            "entity_spans": [{"text": ent, "char_start": start, "char_end": start + len(ent), "slot": 0, "role": "entity"}],
            "attr_spans": [],
            "query_slot": 0,
            "gold_answer": ent,
            "slot_answers": [ent],
            "num_slots": 1,
        })
    return recs


def extract_and_calibrate_models(
    models: list[dict],
    data_dir: Path,
    cache_dir: Path,
    output_dir: Path,
    batch_size: int,
    fit_ikey: bool,
    ikey_100k_dir: Path | None,
    skip_calibration: bool,
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    anchor_sem = load_jsonl(data_dir / "anchors/entity_anchors.jsonl")
    anchor_bind3 = load_jsonl(data_dir / "anchors/role_contrast_3slot.jsonl")
    anchor_bind4 = load_jsonl(data_dir / "anchors/role_contrast_4slot.jsonl")
    val_recs = load_jsonl(data_dir / "calibration/val_bind.jsonl")
    if fit_ikey and ikey_100k_dir is None:
        raw_ikey = load_jsonl(data_dir / "anchors/ikey_entity_pool_8k.jsonl")
        seen_ik: set[str] = set()
        ikey_pool = []
        for r in raw_ikey:
            ent = r["entity_spans"][0]["text"].strip().lower()
            if ent not in seen_ik:
                seen_ik.add(ent)
                ikey_pool.append(r)
    else:
        ikey_pool = []

    triple_ids = [r["triple_id"] for r in anchor_bind3]
    slot_ents3 = [[sp["text"] for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])] for r in anchor_bind3]
    quad_ids = [r["triple_id"] for r in anchor_bind4]
    slot_ents4 = [[sp["text"] for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])] for r in anchor_bind4]

    cal_path = output_dir / "calibration.json"
    cal_meta: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}

    slice_len = max(1, len(ikey_pool) // max(1, len(models))) if fit_ikey else 0

    for idx_m, m in enumerate(models):
        name = m["name"]
        p_sem = cache_dir / f"{name}_entity_anchors.safetensors"
        p_e3 = cache_dir / f"{name}_bind3_ent.safetensors"
        p_a3 = cache_dir / f"{name}_bind3_attr.safetensors"
        p_e4 = cache_dir / f"{name}_bind4_ent.safetensors"
        p_a4 = cache_dir / f"{name}_bind4_attr.safetensors"
        p_ik = cache_dir / f"{name}_ikey_pool.safetensors"

        need_caches = not all(p.exists() for p in (p_sem, p_e3, p_a3, p_e4, p_a4)) or (fit_ikey and not p_ik.exists())
        need_cal = (not skip_calibration) and (name not in cal_meta)
        if not (need_caches or need_cal):
            logger.info("[%s] Cached activations & calibration already present -> skip", name)
            continue

        logger.info("[%s] Loading %s...", name, m["hf_id"])
        lm = load_model(m["hf_id"], dtype=m.get("dtype", "bfloat16"), alias=name)
        try:
            all_layers = list(range(lm.num_layers))
            win_def = _window_layers(lm.num_layers, 0.2, 0.5)
            center_l = win_def[len(win_def) // 2]

            if not all(p.exists() for p in (p_e3, p_a3, p_e4, p_a4)):
                b3_e = extract_anchor_bind_acts(lm, anchor_bind3, all_layers, batch_size=batch_size)
                b3_a = extract_anchor_bind_attr_acts(lm, anchor_bind3, all_layers, batch_size=batch_size)
                b4_e = extract_anchor_bind_acts(lm, anchor_bind4, all_layers, batch_size=batch_size)
                b4_a = extract_anchor_bind_attr_acts(lm, anchor_bind4, all_layers, batch_size=batch_size)
                save_activation_cache(b3_e, p_e3)
                save_activation_cache(b3_a, p_a3)
                save_activation_cache(b4_e, p_e4)
                save_activation_cache(b4_a, p_a4)
            else:
                b3_e, _ = load_activation_cache(p_e3)
                b3_a, _ = load_activation_cache(p_a3)
                b4_e, _ = load_activation_cache(p_e4)
                b4_a, _ = load_activation_cache(p_a4)

            peak_l = int(cal_meta[name]["peak_layer"]) if name in cal_meta else center_l
            if need_cal:
                self_ent, self_attr = {}, {}
                for l in all_layers:
                    m3e, _ = compute_empirical_binding_diffs(b3_e[l], triple_ids, slot_ents3)
                    m4e, _ = compute_empirical_binding_diffs(b4_e[l], quad_ids, slot_ents4)
                    m3a, _ = compute_empirical_binding_diffs(b3_a[l], triple_ids, slot_ents3)
                    m4a, _ = compute_empirical_binding_diffs(b4_a[l], quad_ids, slot_ents4)
                    self_ent[l] = merge_binding_diffs_3_and_4(m3e, m4e)
                    self_attr[l] = merge_binding_diffs_3_and_4(m3a, m4a)

                prep_val = prepare_binding_eval(val_recs, lm.tokenizer, mode="cyclic")
                clean_val = run_clean_forward(lm, [r["prompt"] for r in val_recs], batch_size=batch_size)
                ntp_recs = [dict(r, prompt=r["ntp_prompt"], query_slot=r["ntp_query_slot"], gold_answer=r["ntp_gold_answer"]) for r in val_recs]
                prep_ntp = prepare_binding_eval(ntp_recs, lm.tokenizer, mode="local_swap")
                clean_ntp = run_clean_forward(lm, [r["prompt"] for r in ntp_recs], batch_size=batch_size)

                grid = []
                for alpha in (4.0, 6.0, 8.0):
                    iv = run_multilayer_binding_forward(
                        lm, win_def, self_ent, val_recs, prep_val,
                        alpha=alpha, layer_scale_mode="scaled", mode="cyclic",
                        site_mode="context_attr_only", attr_deltas_by_layer=self_attr, batch_size=batch_size,
                    )
                    ev = evaluate_binding_intervention(clean_val, iv, prep_val)
                    in_ntp = run_multilayer_binding_forward(
                        lm, win_def, self_ent, ntp_recs, prep_ntp,
                        alpha=alpha, layer_scale_mode="scaled", mode="local_swap",
                        site_mode="context_attr_only", attr_deltas_by_layer=self_attr, batch_size=batch_size,
                    )
                    ntp_s = float(compute_ntp(clean_ntp["pred_strings"], prep_ntp["gold_answers"], in_ntp["pred_strings"])["ntp"])
                    grid.append({
                        "alpha": alpha, "val_flip": float(ev["tfr"]), "val_dld": float(ev["delta_ld_mean"]),
                        "val_untouched": ntp_s, "val_valid": float(ev["cvr"]),
                        "passes": bool(ntp_s >= 0.95 and float(ev["cvr"]) >= 0.95),
                    })
                passing = [g for g in grid if g["passes"]]
                best = max(passing, key=lambda r: (r["val_flip"], r["val_dld"])) if passing else max(grid, key=lambda r: r["val_flip"])

                # All-layer single-layer depth scan on val_bind
                curve = []
                for l in all_layers:
                    il = run_multilayer_binding_forward(
                        lm, [l], self_ent, val_recs, prep_val,
                        alpha=4.0, layer_scale_mode="scaled", mode="cyclic",
                        site_mode="context_attr_only", attr_deltas_by_layer=self_attr, batch_size=batch_size,
                    )
                    evl = evaluate_binding_intervention(clean_val, il, prep_val)
                    curve.append({"layer": l, "rel_depth": round(l / float(max(1, lm.num_layers - 1)), 4), "flip": float(evl["tfr"]), "dld": float(evl["delta_ld_mean"])})
                peak = max(curve, key=lambda r: (r["flip"], r["dld"]))
                peak_l = int(peak["layer"])

                cal_meta[name] = {
                    "num_layers": int(lm.num_layers),
                    "hidden_size": int(lm.hidden_size),
                    "window_layers": win_def,
                    "center_layer": center_l,
                    "alpha_star": float(best["alpha"]),
                    "peak_layer": peak_l,
                    "peak_rel_depth": float(peak["rel_depth"]),
                    "cal_grid": grid,
                }
                cal_path.write_text(json.dumps(cal_meta, indent=2), encoding="utf-8")
                logger.info("[%s] Calibrated alpha*=%.1f, peak=L%d (%.3f)", name, best["alpha"], peak_l, peak["rel_depth"])

            # Cache entity & iKey activations on union of default window, center layer, and calibrated peak layer
            sem_layers = sorted(set(win_def) | {center_l, peak_l})
            if not p_sem.exists():
                sem_acts = extract_anchor_sem_acts(lm, anchor_sem, sem_layers, batch_size=batch_size)
                save_activation_cache(sem_acts, p_sem)

            if fit_ikey and not p_ik.exists():
                if ikey_100k_dir is not None:
                    sl = _load_ikey_100k_records(ikey_100k_dir, name)
                else:
                    sl = ikey_pool[idx_m * slice_len : (idx_m + 1) * slice_len]
                logger.info("[%s] Extracting iKey pool (%d unique entities) on %d layers...", name, len(sl), len(sem_layers))
                ik_acts = extract_anchor_sem_acts(lm, sl, sem_layers, batch_size=batch_size)
                save_activation_cache(ik_acts, p_ik)
        finally:
            release_model(lm)

    return cal_meta


def fit_and_diagnose(
    models: list[dict],
    cal_meta: dict[str, Any],
    data_dir: Path,
    cache_dir: Path,
    output_dir: Path,
    fit_ikey: bool,
    seed: int,
) -> None:
    anchor_bind3 = load_jsonl(data_dir / "anchors/role_contrast_3slot.jsonl")
    triple_ids = [r["triple_id"] for r in anchor_bind3]
    slot_ents3 = [[sp["text"] for sp in sorted(r["entity_spans"], key=lambda x: x["slot"])] for r in anchor_bind3]

    sem_caches, diff_caches, ikey_caches = {}, {}, {}
    for m in models:
        name = m["name"]
        sem_t, _ = load_activation_cache(cache_dir / f"{name}_entity_anchors.safetensors")
        b3a_t, _ = load_activation_cache(cache_dir / f"{name}_bind3_attr.safetensors")
        sem_caches[name] = {l: np.asarray(t.numpy() if hasattr(t, "numpy") else t, dtype=np.float64) for l, t in sem_t.items()}
        diff_caches[name] = {}
        for l in sem_caches[name].keys():
            _, dm = compute_empirical_binding_diffs(b3a_t[l], triple_ids, slot_ents3)
            diff_caches[name][l] = np.asarray(dm, dtype=np.float64)
        if fit_ikey:
            ik_t, _ = load_activation_cache(cache_dir / f"{name}_ikey_pool.safetensors")
            ikey_caches[name] = {l: np.asarray(t.numpy() if hasattr(t, "numpy") else t, dtype=np.float64) for l, t in ik_t.items()}

    # 1. Per-model entity-disjoint split-half & binding-vs-semantic principal angles
    geom_rows = []
    for m in models:
        name = m["name"]
        l_c = cal_meta[name]["center_layer"] if name in cal_meta else sorted(sem_caches[name].keys())[len(sem_caches[name]) // 2]
        X = sem_caches[name][l_c]
        half = len(X) // 2
        pa_sh = compute_principal_angles(X[:half], X[half : 2 * half], p=32, center_bind=True, center_sem=True)
        pa_bs = compute_principal_angles(diff_caches[name][l_c], X, p=32, center_bind=False, center_sem=True)
        geom_rows.append({
            "model": name, "layer": l_c,
            "sem_splithalf_mean_deg": float(pa_sh["mean_angle_deg"]),
            "bind_vs_sem_mean_deg": float(pa_bs["mean_angle_deg"]),
        })
    pd.DataFrame(geom_rows).to_csv(output_dir / "subspace_geometry.csv", index=False)

    # 2. Pairwise unseen static entity retrieval (1,500 fit / 500 unseen) & CKA
    ret_rows = []
    for ma in models:
        for mb in models:
            src, tgt = ma["name"], mb["name"]
            if src == tgt:
                continue
            lb = cal_meta[tgt]["center_layer"] if tgt in cal_meta else sorted(sem_caches[tgt].keys())[len(sem_caches[tgt]) // 2]
            na = cal_meta[src]["num_layers"] if src in cal_meta else max(sem_caches[src].keys()) + 1
            nb = cal_meta[tgt]["num_layers"] if tgt in cal_meta else max(sem_caches[tgt].keys()) + 1
            la = _nearest_layer(lb, na, nb, sorted(sem_caches[src].keys()))

            Xa, Xb = sem_caches[src][la], sem_caches[tgt][lb]
            n_fit = int(round(0.75 * len(Xa)))
            Xa_fit, Xa_test = Xa[:n_fit], Xa[n_fit:]
            Xb_fit, Xb_test = Xb[:n_fit], Xb[n_fit:]

            m_sem = fit_semantic_procrustes(Xa_fit, Xb_fit)
            m_bind = fit_binding_procrustes(diff_caches[src][la], diff_caches[tgt][lb])
            m_rand = fit_random_orthogonal_mapper(Xa_fit, Xb_fit, seed=seed)
            cka = float(compute_debiased_cka(diff_caches[src][la], diff_caches[tgt][lb]))

            mappers = [("phi_sem", m_sem), ("phi_bind", m_bind), ("random_orthogonal", m_rand)]
            if fit_ikey:
                m_ik, _ = fit_ikey_unpaired(ikey_caches[src][la], ikey_caches[tgt][lb], n_concepts=128, seeds=(20, 21), verbose=False)
                mappers.append(("phi_ikey", m_ik))

            for mname, mapper in mappers:
                top1, top5, mcos = _retrieval_top1_top5(mapper.transform(Xa_test), Xb_test)
                ret_rows.append({
                    "donor": src, "recipient": tgt, "layer_a": la, "layer_b": lb,
                    "method": mname, "n_fit": n_fit, "n_test_unseen": len(Xa_test),
                    "top1": top1, "top5": top5, "mean_cos": mcos, "binding_cka": cka,
                })
    pd.DataFrame(ret_rows).to_csv(output_dir / "unseen_static_retrieval.csv", index=False)
    logger.info("Saved subspace_geometry.csv (%d rows) and unseen_static_retrieval.csv (%d rows)", len(geom_rows), len(ret_rows))


def main() -> None:
    args = parse_args()
    configure_hf_env()
    set_seed(args.seed)
    models_cfg = load_models_config(args.models_config)
    models = _resolve_models(models_cfg, args.models)
    cal_meta = extract_and_calibrate_models(
        models, args.data_dir, args.cache_dir, args.output_dir,
        args.batch_size, args.fit_ikey, args.ikey_100k_dir, args.skip_calibration,
    )
    fit_and_diagnose(models, cal_meta, args.data_dir, args.cache_dir, args.output_dir, args.fit_ikey, args.seed)


if __name__ == "__main__":
    main()
