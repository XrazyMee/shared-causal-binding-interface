from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon


def bootstrap_ci(
    values: Sequence[float | bool] | np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
) -> dict[str, float]:
    """Compute non-parametric Bootstrap confidence interval (default 1,000 resamples, 95% CI)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan"), "n": 0}

    point = float(stat_fn(arr))
    if n == 1:
        return {"point": point, "ci_low": point, "ci_high": point, "se": 0.0, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    if stat_fn is np.mean:
        boot_stats = arr[idx].mean(axis=1)
    else:
        boot_stats = np.array([float(stat_fn(arr[row])) for row in idx], dtype=np.float64)
    ci_low = float(np.quantile(boot_stats, alpha / 2.0))
    ci_high = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    se = float(np.std(boot_stats, ddof=1))
    return {"point": point, "ci_low": ci_low, "ci_high": ci_high, "se": se, "n": int(n)}


def mcnemar_test(
    correct_a: Sequence[bool | int] | np.ndarray,
    correct_b: Sequence[bool | int] | np.ndarray,
) -> dict[str, Any]:
    """Two-sided exact McNemar test on paired binary outcomes."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in mcnemar_test: {a.shape} vs {b.shape}")
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10": 0, "n01": 0, "n_discordant": 0, "p_value": 1.0}
    res = binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided")
    return {
        "n10": n10,
        "n01": n01,
        "n_discordant": n_disc,
        "p_value": float(res.pvalue),
    }


def wilcoxon_test(
    delta_a: Sequence[float] | np.ndarray,
    delta_b: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test on paired continuous measurements (e.g. Delta_LD)."""
    a = np.asarray(delta_a, dtype=np.float64)
    b = np.asarray(delta_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in wilcoxon_test: {a.shape} vs {b.shape}")
    diff = a - b
    diff = diff[~np.isnan(diff)]
    nz = diff[np.abs(diff) > 1e-15]
    if len(nz) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0}
    res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_nonzero": int(len(nz)),
    }


def holm_bonferroni(
    p_values: Sequence[float],
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Step-down Holm-Bonferroni multiple-comparison correction."""
    raw = np.asarray(p_values, dtype=np.float64)
    m = len(raw)
    if m == 0:
        return {"raw_p": [], "adjusted_p": [], "significant": [], "alpha": alpha}

    order = np.argsort(raw)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        mult = m - rank_idx
        val = min(1.0, float(raw[orig_idx]) * mult)
        running_max = max(running_max, val)
        adj_sorted[rank_idx] = running_max

    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    sig = adj < alpha
    return {
        "raw_p": raw.tolist(),
        "adjusted_p": adj.tolist(),
        "significant": sig.tolist(),
        "alpha": float(alpha),
    }
