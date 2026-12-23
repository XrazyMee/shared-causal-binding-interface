from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


def _norm_str(s: Any) -> str:
    return " ".join(str(s).strip().lower().split())


def is_degenerate_repetition(text: str) -> bool:
    """Detect degenerate repetitive decoding such as 'Paris Paris Paris' or 'the the the'."""
    words = [w for w in re.split(r"\s+", text.strip().lower()) if w]
    if len(words) >= 3:
        for i in range(len(words) - 2):
            if words[i] == words[i + 1] == words[i + 2]:
                return True
    return False


def normalize_answer_text(
    text: str,
    stop_strings: Sequence[str] = ("\n", ".", ","),
    strip_articles: bool = True,
) -> str:
    """Truncate at stop strings, lowercase, collapse whitespace, and strip leading articles."""
    s = str(text)
    cut = len(s)
    for st in stop_strings:
        idx = s.find(st)
        if 0 <= idx < cut:
            cut = idx
    s = s[:cut].strip()
    s = s.strip(" \t\r\n\"'`.,;:!?()[]{}")
    s = " ".join(s.lower().split())
    if strip_articles:
        for art in ("the ", "a ", "an "):
            if s.startswith(art):
                s = s[len(art) :].strip()
                break
    return s


def match_generated_answer(
    pred: str,
    gold: str,
    aliases: Sequence[str] | None = None,
    stop_strings: Sequence[str] = ("\n", ".", ","),
    strip_articles: bool = True,
) -> bool:
    """Normalized exact or word-boundary prefix match, rejecting degenerate repetitions."""
    if is_degenerate_repetition(pred):
        return False
    p = normalize_answer_text(pred, stop_strings=stop_strings, strip_articles=strip_articles)
    if not p:
        return False
    cands = [gold] + list(aliases or [])
    for cand in cands:
        c = normalize_answer_text(cand, stop_strings=stop_strings, strip_articles=strip_articles)
        if not c:
            continue
        if p == c or p.startswith(c + " ") or p.startswith(c + "-") or p.startswith(c + "'"):
            return True
    return False


def compute_generation_metrics(
    clean_gens: Sequence[str],
    gold_answers: Sequence[str],
    int_gens: Sequence[str],
    target_answers: Sequence[str],
    candidate_sets: Sequence[Sequence[str]],
    self_swap_tfr_gen: float | None = None,
    aliases_gold: Sequence[Sequence[str]] | None = None,
    aliases_target: Sequence[Sequence[str]] | None = None,
    stop_strings: Sequence[str] = ("\n", ".", ","),
) -> dict[str, Any]:
    """Compute generation-level clean_acc_gen, TFR_gen, RR_gen, and CVR_gen."""
    n_total = len(gold_answers)
    clean_mask = np.array(
        [
            match_generated_answer(
                clean_gens[i],
                gold_answers[i],
                aliases=aliases_gold[i] if aliases_gold is not None else None,
                stop_strings=stop_strings,
            )
            for i in range(n_total)
        ],
        dtype=bool,
    )
    n_clean = int(clean_mask.sum())
    clean_acc_gen = float(n_clean / n_total) if n_total > 0 else float("nan")

    if n_clean == 0:
        return {
            "clean_acc_gen": clean_acc_gen,
            "tfr_gen": float("nan"),
            "rr_gen": float("nan"),
            "cvr_gen": float("nan"),
            "n_clean_gen": 0,
            "clean_mask_gen": clean_mask,
            "tfr_gen_hits": np.array([], dtype=bool),
            "cvr_gen_hits": np.array([], dtype=bool),
        }

    tfr_hits = np.array(
        [
            match_generated_answer(
                int_gens[i],
                target_answers[i],
                aliases=aliases_target[i] if aliases_target is not None else None,
                stop_strings=stop_strings,
            )
            for i in range(n_total)
            if clean_mask[i]
        ],
        dtype=bool,
    )
    cvr_hits = np.array(
        [
            any(match_generated_answer(int_gens[i], cand, stop_strings=stop_strings) for cand in candidate_sets[i])
            for i in range(n_total)
            if clean_mask[i]
        ],
        dtype=bool,
    )
    tfr_gen = float(tfr_hits.mean())
    rr_gen = (
        float(tfr_gen / self_swap_tfr_gen)
        if (self_swap_tfr_gen is not None and not np.isnan(self_swap_tfr_gen) and self_swap_tfr_gen > 0.0)
        else (1.0 if self_swap_tfr_gen is None else float("nan"))
    )
    return {
        "clean_acc_gen": clean_acc_gen,
        "tfr_gen": tfr_gen,
        "rr_gen": rr_gen,
        "cvr_gen": float(cvr_hits.mean()),
        "n_clean_gen": n_clean,
        "clean_mask_gen": clean_mask,
        "tfr_gen_hits": tfr_hits,
        "cvr_gen_hits": cvr_hits,
    }


def compute_clean_acc_and_tfr(
    clean_preds: Sequence[Any],
    gold_answers: Sequence[Any],
    int_preds: Sequence[Any],
    target_answers: Sequence[Any],
) -> dict[str, Any]:
    """Compute clean_acc and Exact Target Flip Rate (TFR) on the S_clean subset."""
    n_total = len(gold_answers)
    if not (len(clean_preds) == len(int_preds) == len(target_answers) == n_total):
        raise ValueError("All prediction and answer sequences must have equal length.")

    clean_mask = np.array(
        [_norm_str(p) == _norm_str(g) for p, g in zip(clean_preds, gold_answers)],
        dtype=bool,
    )
    n_clean = int(clean_mask.sum())
    clean_acc = float(n_clean / n_total) if n_total > 0 else float("nan")

    if n_clean == 0:
        return {
            "clean_acc": clean_acc,
            "tfr": float("nan"),
            "n_total": n_total,
            "n_clean": 0,
            "clean_mask": clean_mask,
            "tfr_hits": np.array([], dtype=bool),
        }

    tfr_hits = np.array(
        [
            _norm_str(ip) == _norm_str(tgt)
            for ip, tgt, ok in zip(int_preds, target_answers, clean_mask)
            if ok
        ],
        dtype=bool,
    )
    return {
        "clean_acc": clean_acc,
        "tfr": float(tfr_hits.mean()),
        "n_total": n_total,
        "n_clean": n_clean,
        "clean_mask": clean_mask,
        "tfr_hits": tfr_hits,
    }


def compute_relative_retention(tfr_cross: float, tfr_self_swap: float) -> dict[str, Any]:
    """Compute Relative Retention RR = TFR_cross / TFR_self-swap with safe zero handling."""
    if tfr_self_swap is None or np.isnan(tfr_self_swap) or tfr_self_swap == 0.0:
        return {"rr": float("nan"), "zero_denom": True}
    return {"rr": float(tfr_cross / tfr_self_swap), "zero_denom": False}


def compute_delta_ld(
    logits_clean: torch.Tensor | np.ndarray,
    logits_int: torch.Tensor | np.ndarray,
    orig_token_ids: Sequence[int],
    target_token_ids: Sequence[int],
) -> dict[str, Any]:
    """Compute Delta_LD_i = [l_int(target) - l_int(orig)] - [l_clean(target) - l_clean(orig)]."""
    lc = torch.as_tensor(logits_clean, dtype=torch.float32)
    li = torch.as_tensor(logits_int, dtype=torch.float32)
    orig_idx = torch.as_tensor(orig_token_ids, dtype=torch.long, device=lc.device)
    tgt_idx = torch.as_tensor(target_token_ids, dtype=torch.long, device=li.device)
    rows = torch.arange(lc.shape[0], device=lc.device)

    ld_clean = lc[rows, tgt_idx] - lc[rows, orig_idx]
    ld_int = li[rows, tgt_idx] - li[rows, orig_idx]
    per_sample = (ld_int - ld_clean).detach().cpu().numpy().astype(np.float64)
    target_gain = (li[rows, tgt_idx] - lc[rows, tgt_idx]).detach().cpu().numpy().astype(np.float64)
    orig_drop = (lc[rows, orig_idx] - li[rows, orig_idx]).detach().cpu().numpy().astype(np.float64)
    return {
        "mean": float(np.mean(per_sample)) if per_sample.size > 0 else float("nan"),
        "median": float(np.median(per_sample)) if per_sample.size > 0 else float("nan"),
        "per_sample": per_sample,
        "target_logit_gain_mean": float(np.mean(target_gain)) if target_gain.size > 0 else float("nan"),
        "orig_logit_drop_mean": float(np.mean(orig_drop)) if orig_drop.size > 0 else float("nan"),
        "target_logit_gain_per_sample": target_gain,
        "orig_logit_drop_per_sample": orig_drop,
    }


def compute_delta_ld_multitoken(
    clean_logp_orig: Sequence[float],
    clean_logp_target: Sequence[float],
    int_logp_orig: Sequence[float],
    int_logp_target: Sequence[float],
) -> dict[str, Any]:
    """Compute Delta_LD for multi-token answers from sequence mean log-probabilities."""
    co = np.asarray(clean_logp_orig, dtype=np.float64)
    ct = np.asarray(clean_logp_target, dtype=np.float64)
    io = np.asarray(int_logp_orig, dtype=np.float64)
    it = np.asarray(int_logp_target, dtype=np.float64)
    per_sample = (it - io) - (ct - co)
    return {
        "mean": float(np.mean(per_sample)) if per_sample.size > 0 else float("nan"),
        "median": float(np.median(per_sample)) if per_sample.size > 0 else float("nan"),
        "per_sample": per_sample,
    }


def compute_rescue_rate(
    int_preds: Sequence[str],
    gold_answers: Sequence[str],
    a_pass_b_fail_mask: Sequence[bool] | np.ndarray,
    gold_aliases: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Compute Rescue on D5 A-Pass / B-Fail subset."""
    mask = np.asarray(a_pass_b_fail_mask, dtype=bool)
    n_eligible = int(mask.sum())
    if n_eligible == 0:
        return {"rescue": float("nan"), "n_eligible": 0, "hits": np.array([], dtype=bool)}

    hits: list[bool] = []
    for idx, ok in enumerate(mask):
        if not ok:
            continue
        matched = match_generated_answer(
            int_preds[idx],
            gold_answers[idx],
            aliases=gold_aliases[idx] if gold_aliases is not None else None,
            stop_strings=("\n", "."),
            strip_articles=True,
        )
        hits.append(matched)
    arr = np.asarray(hits, dtype=bool)
    return {"rescue": float(arr.mean()), "n_eligible": n_eligible, "hits": arr}


def compute_ntp(
    clean_preds_nt: Sequence[Any],
    gold_nt: Sequence[Any],
    int_preds_nt: Sequence[Any],
) -> dict[str, Any]:
    """Compute Non-Target Preservation (NTP) on unperturbed slots k >= 3 under local_swap."""
    clean_ok = np.array([_norm_str(c) == _norm_str(g) for c, g in zip(clean_preds_nt, gold_nt)], dtype=bool)
    n_clean = int(clean_ok.sum())
    if n_clean == 0:
        return {"ntp": float("nan"), "n_clean_nt": 0, "preserved_hits": np.array([], dtype=bool)}
    preserved = np.array(
        [_norm_str(ip) == _norm_str(g) for ip, g, ok in zip(int_preds_nt, gold_nt, clean_ok) if ok],
        dtype=bool,
    )
    return {"ntp": float(preserved.mean()), "n_clean_nt": n_clean, "preserved_hits": preserved}


def compute_cvr(
    int_first_tokens: Sequence[int],
    candidate_token_sets: Sequence[set[int] | Sequence[int]],
    clean_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Candidate Validity Rate (CVR): intervened output in sample's legal candidate set."""
    if clean_mask is None:
        mask = np.ones(len(int_first_tokens), dtype=bool)
    else:
        mask = np.asarray(clean_mask, dtype=bool)

    hits = np.array(
        [
            int(tok) in set(cands)
            for tok, cands, ok in zip(int_first_tokens, candidate_token_sets, mask)
            if ok
        ],
        dtype=bool,
    )
    return {
        "cvr": float(hits.mean()) if hits.size > 0 else float("nan"),
        "n_eval": int(hits.size),
        "valid_hits": hits,
    }


def compute_kl_divergence(
    logits_clean: torch.Tensor | np.ndarray,
    logits_int: torch.Tensor | np.ndarray,
) -> dict[str, Any]:
    """Compute exact full-vocabulary D_KL(P_clean || P_int) in float32."""
    lc = torch.as_tensor(logits_clean, dtype=torch.float32)
    li = torch.as_tensor(logits_int, dtype=torch.float32)
    log_p_clean = F.log_softmax(lc, dim=-1)
    log_p_int = F.log_softmax(li, dim=-1)
    p_clean = torch.exp(log_p_clean)
    kl_per_sample = torch.sum(p_clean * (log_p_clean - log_p_int), dim=-1)
    arr = kl_per_sample.detach().cpu().numpy().astype(np.float64)
    return {
        "mean": float(np.mean(arr)) if arr.size > 0 else float("nan"),
        "median": float(np.median(arr)) if arr.size > 0 else float("nan"),
        "per_sample": arr,
    }


def compute_slot_rsa(
    vectors_a: np.ndarray,
    vectors_b: np.ndarray,
) -> dict[str, float]:
    """Compute Slot_RSA (Spearman correlation between upper-triangular pairwise distance matrices).

    Works on either (K, d) slot-mean vectors (yielding KxK distance matrices) or
    (M, d) slot-pair difference vectors (yielding MxM distance matrices).
    """
    va = np.asarray(vectors_a, dtype=np.float64)
    vb = np.asarray(vectors_b, dtype=np.float64)
    if va.shape[0] != vb.shape[0] or va.shape[0] < 3:
        raise ValueError(f"Need >= 3 matching rows for upper-triangle Spearman RSA, got {va.shape[0]} vs {vb.shape[0]}")

    euc_a = pdist(va, metric="euclidean")
    euc_b = pdist(vb, metric="euclidean")
    res_euc = spearmanr(euc_a, euc_b)

    va_c = va - va.mean(axis=0, keepdims=True)
    vb_c = vb - vb.mean(axis=0, keepdims=True)
    cos_a = pdist(va_c, metric="cosine")
    cos_b = pdist(vb_c, metric="cosine")
    res_cos = spearmanr(cos_a, cos_b)

    return {
        "rho_euclidean": float(res_euc.statistic),
        "p_euclidean": float(res_euc.pvalue),
        "rho_cosine": float(res_cos.statistic),
        "p_cosine": float(res_cos.pvalue),
    }


def _hsic_unbiased_linear(K: np.ndarray, L: np.ndarray) -> float:
    """Song et al. / Kornblith et al. unbiased HSIC_1 estimator with zeroed diagonals."""
    n = K.shape[0]
    if n < 4:
        raise ValueError(f"Debiased CKA requires n >= 4 samples, got {n}")
    k_t = K.copy()
    l_t = L.copy()
    np.fill_diagonal(k_t, 0.0)
    np.fill_diagonal(l_t, 0.0)

    kl = k_t @ l_t
    trace_kl = float(np.trace(kl))
    sum_k = float(np.sum(k_t))
    sum_l = float(np.sum(l_t))
    sum_kl = float(np.sum(kl))

    term1 = trace_kl
    term2 = (sum_k * sum_l) / ((n - 1) * (n - 2))
    term3 = (2.0 / (n - 2)) * sum_kl
    return (term1 + term2 - term3) / (n * (n - 3))


def compute_debiased_cka(X: Any, Y: Any) -> float:
    """Compute exact Song et al. / Kornblith Debiased Linear CKA in float64."""
    xa = np.asarray(X.detach().cpu().numpy() if hasattr(X, "detach") else X, dtype=np.float64)
    ya = np.asarray(Y.detach().cpu().numpy() if hasattr(Y, "detach") else Y, dtype=np.float64)
    if xa.shape[0] != ya.shape[0]:
        raise ValueError(f"Sample count mismatch: {xa.shape[0]} vs {ya.shape[0]}")

    xa_c = xa - xa.mean(axis=0, keepdims=True)
    ya_c = ya - ya.mean(axis=0, keepdims=True)
    K = xa_c @ xa_c.T
    L = ya_c @ ya_c.T

    hsic_xy = _hsic_unbiased_linear(K, L)
    hsic_xx = _hsic_unbiased_linear(K, K)
    hsic_yy = _hsic_unbiased_linear(L, L)
    denom = np.sqrt(max(hsic_xx, 0.0) * max(hsic_yy, 0.0))
    if denom <= 1e-18:
        return 0.0
    return float(hsic_xy / denom)


def _orthonormal_subspace(A: np.ndarray, p: int, center: bool) -> np.ndarray:
    arr = np.asarray(A, dtype=np.float64)
    if center:
        arr = arr - arr.mean(axis=0, keepdims=True)
    if torch.cuda.is_available() and max(arr.shape) >= 512:
        t = torch.as_tensor(arr, dtype=torch.float64, device="cuda")
        n, d = t.shape
        p_eff = min(p, n, d)
        if n >= d:
            gram = t.T @ t
            _, evecs = torch.linalg.eigh(gram)
            return evecs[:, -p_eff:].flip(dims=[1]).contiguous().cpu().numpy()
        else:
            gram = t @ t.T
            evals, u = torch.linalg.eigh(gram)
            top_evals = evals[-p_eff:].flip(dims=[0]).clamp(min=1e-18)
            top_u = u[:, -p_eff:].flip(dims=[1])
            v = (t.T @ top_u) / torch.sqrt(top_evals).unsqueeze(0)
            q, _ = torch.linalg.qr(v, mode="reduced")
            return q.contiguous().cpu().numpy()
    _, _, vt = np.linalg.svd(arr, full_matrices=False)
    p_eff = min(p, vt.shape[0], vt.shape[1])
    return vt[:p_eff].T.copy()  # (d, p_eff)


def compute_principal_angles(
    A_bind: Any,
    A_sem: Any,
    p: int = 32,
    center_bind: bool = False,
    center_sem: bool = True,
) -> dict[str, Any]:
    """Compute principal angles between binding-diff subspace Q_bind and semantic subspace Q_sem."""
    ab = np.asarray(A_bind.detach().cpu().numpy() if hasattr(A_bind, "detach") else A_bind, dtype=np.float64)
    as_ = np.asarray(A_sem.detach().cpu().numpy() if hasattr(A_sem, "detach") else A_sem, dtype=np.float64)
    q_bind = _orthonormal_subspace(ab, p=p, center=center_bind)
    q_sem = _orthonormal_subspace(as_, p=p, center=center_sem)
    p_eff = min(q_bind.shape[1], q_sem.shape[1])
    q_bind = q_bind[:, :p_eff]
    q_sem = q_sem[:, :p_eff]

    _, svals, _ = np.linalg.svd(q_bind.T @ q_sem, full_matrices=False)
    svals = np.clip(svals, 0.0, 1.0)
    angles_rad = np.arccos(svals)
    angles_deg = np.degrees(angles_rad)
    return {
        "p": int(p_eff),
        "singular_values": svals.tolist(),
        "angles_rad": angles_rad.tolist(),
        "angles_deg": angles_deg.tolist(),
        "mean_cos_angle": float(np.mean(svals)),
        "mean_angle_deg": float(np.mean(angles_deg)),
        "subspace_overlap": float(np.mean(svals**2)),
    }


def compute_geometry_causality_corr(
    debiased_cka_vals: Sequence[float],
    slot_rsa_vals: Sequence[float],
    tfr_vals: Sequence[float],
) -> dict[str, float]:
    """Compute r_GC: Spearman correlations of (Debiased_CKA, TFR) and (Slot_RSA, TFR)."""
    cka = np.asarray(debiased_cka_vals, dtype=np.float64)
    rsa = np.asarray(slot_rsa_vals, dtype=np.float64)
    tfr = np.asarray(tfr_vals, dtype=np.float64)

    mask_cka = ~(np.isnan(cka) | np.isnan(tfr))
    mask_rsa = ~(np.isnan(rsa) | np.isnan(tfr))

    res_cka = spearmanr(cka[mask_cka], tfr[mask_cka]) if mask_cka.sum() >= 3 else None
    res_rsa = spearmanr(rsa[mask_rsa], tfr[mask_rsa]) if mask_rsa.sum() >= 3 else None

    return {
        "rho_cka_tfr": float(res_cka.statistic) if res_cka is not None else float("nan"),
        "p_cka_tfr": float(res_cka.pvalue) if res_cka is not None else float("nan"),
        "rho_rsa_tfr": float(res_rsa.statistic) if res_rsa is not None else float("nan"),
        "p_rsa_tfr": float(res_rsa.pvalue) if res_rsa is not None else float("nan"),
    }
