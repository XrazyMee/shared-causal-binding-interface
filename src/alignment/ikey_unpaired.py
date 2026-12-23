# 1:1 port of kunwuz/ikey (https://github.com/kunwuz/ikey, MIT License)
# Adapted for seamless integration with ProcrustesMapper in this repository.
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, quadratic_assignment
from scipy.stats import kurtosis, skew

from src.alignment.procrustes import ProcrustesMapper, _to_f64

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LINALG = "cuda" if DEVICE == "cuda" else "cpu"
STORE = torch.float16 if DEVICE == "cuda" else torch.float32
N_STAT = 100_000
CHUNK = 32768
FINE = (4096, 16384)
COARSE = (4, 16, 64, 256, 1024)
TRUST = 0.25
RECOVERABLE = (RuntimeError, FloatingPointError, ValueError, IndexError)


# ---------------------------------------------------------------------------
# Steps 1 & 2 (kunwuz/ikey identifiable_key/axes.py)
# ---------------------------------------------------------------------------


@dataclass
class Whitener:
    mean: np.ndarray  # (d,)
    weights: np.ndarray  # (d, k): z = (x - mean) @ weights has identity covariance


@dataclass
class Axes:
    """One model's own axes: the directions along which its whitened states are least Gaussian."""

    rotation: np.ndarray  # (k, k): activations = z @ rotation.T
    signature: np.ndarray  # (k, 27): skewness, kurtosis and quantiles of each axis
    skewness: np.ndarray  # (k,)
    energy: np.ndarray  # (k, k): correlation of squared activations
    magnitude: np.ndarray  # (k, k): correlation of absolute activations
    cross: np.ndarray  # (k, k): E[a_i^2 a_j]
    n: int

    def graph(self) -> np.ndarray:
        """The co-activation graph: three views of which axes fire together, each scaled to unit norm."""
        return sum(m / (np.linalg.norm(m) + 1e-12) for m in (self.energy, self.magnitude, self.cross))


def fit_whitener(x: np.ndarray, k: int = 128) -> Whitener:
    if os.environ.get("PLATO_IKEY_SVD_FP32", "").strip().lower() in ("1", "true", "yes"):
        xt = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
        mean = xt.mean(0)
        xt = xt - mean
        cov = ((xt.T @ xt) / max(1, len(xt) - 1)).double()
        lam, v = torch.linalg.eigh(cov)
        k_eff = min(k, xt.shape[1], len(xt) - 1)
        lam, v = lam.flip(0).clamp_min(1e-12)[:k_eff], v.flip(1)[:, :k_eff]
        return Whitener(*(t.cpu().numpy().astype(np.float32) for t in (mean, v / lam.sqrt())))
    xt = torch.as_tensor(x, dtype=torch.float64, device=DEVICE)
    mean = xt.mean(0)
    xt = xt - mean
    lam, v = torch.linalg.eigh(xt.T @ xt / max(1, len(xt) - 1))
    k_eff = min(k, xt.shape[1], len(xt) - 1)
    lam, v = lam.flip(0).clamp_min(1e-12)[:k_eff], v.flip(1)[:, :k_eff]
    return Whitener(*(t.cpu().numpy().astype(np.float32) for t in (mean, v / lam.sqrt())))


def least_gaussian_rotation(z: np.ndarray, seed: int, max_iter: int = 400, tol: float = 1e-6) -> np.ndarray:
    """Symmetric FastICA iteration with log-cosh (tanh) contrast (fp64 default; fp32 GEMM + fp64 128x128 SVD under PLATO_IKEY_SVD_FP32=1)."""
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((z.shape[1],) * 2))
    w0 = (q * np.sign(np.diag(r))).astype(np.float32)
    if os.environ.get("PLATO_IKEY_SVD_FP32", "").strip().lower() in ("1", "true", "yes"):
        w = torch.as_tensor(w0, dtype=torch.float32, device=DEVICE)
        zt = torch.as_tensor(z, dtype=torch.float32, device=DEVICE)
        for _ in range(max_iter):
            g = torch.tanh(zt @ w.T)
            mat = (g.T @ zt / len(zt) - (1 - g**2).mean(0)[:, None] * w).double()
            u, _, vt = torch.linalg.svd(mat, full_matrices=False)
            new = (u @ vt).float()
            change = float(((new * w).sum(1).abs() - 1).abs().max())
            w = new
            if change < tol:
                break
        s = skew((zt @ w.T).cpu().numpy(), axis=0)
        return (w.cpu().numpy() * np.where(s < 0, -1, 1)[:, None]).astype(np.float32)
    w = torch.as_tensor(w0.astype(np.float64), device=DEVICE)
    zt = torch.as_tensor(z, dtype=torch.float64, device=DEVICE)
    for _ in range(max_iter):
        g = torch.tanh(zt @ w.T)
        u, _, vt = torch.linalg.svd(g.T @ zt / len(zt) - (1 - g**2).mean(0)[:, None] * w, full_matrices=False)
        new = u @ vt
        change = float(((new * w).sum(1).abs() - 1).abs().max())
        w = new
        if change < tol:
            break
    s = skew((zt @ w.T).cpu().numpy(), axis=0)
    return (w.cpu().numpy() * np.where(s < 0, -1, 1)[:, None]).astype(np.float32)


def find_axes(x: np.ndarray, whitener: Whitener, seed: int) -> Axes:
    """Find one model's own axes and describe them. `x` is (n, d), from that model only."""
    z = ((np.asarray(x, np.float32) - whitener.mean) @ whitener.weights).astype(np.float32)
    rotation = least_gaussian_rotation(z, seed)
    rows = np.random.default_rng(seed + 11).choice(len(z), min(N_STAT, len(z)), replace=False)
    a = (z[rows] @ rotation.T).astype(np.float64)
    a = (a - a.mean(0)) / np.maximum(a.std(0), 1e-12)

    def off_diagonal(m: np.ndarray) -> np.ndarray:
        m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(m, 0.0)
        return m

    sk = skew(a, axis=0)
    return Axes(
        rotation=rotation,
        skewness=sk,
        n=len(a),
        signature=np.c_[sk, kurtosis(a, axis=0), np.quantile(a, np.linspace(0.02, 0.98, 25), axis=0).T],
        energy=off_diagonal(np.corrcoef((a**2).T)),
        magnitude=off_diagonal(np.corrcoef(np.abs(a).T)),
        cross=off_diagonal((a**2).T @ a / len(a)),
    )


def match_axes(
    a: Axes,
    b: Axes,
    restarts: int = 20,
    seeded_rounds: int = 3,
    seed_share: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Match two models' axes by their co-activation graphs alone."""
    ga, gb = a.graph(), b.graph()
    k = len(ga)
    scale = np.concatenate([a.signature, b.signature]).std(0) + 1e-12
    cost = (((a.signature / scale)[:, None] - (b.signature / scale)[None]) ** 2).sum(-1)
    start = linear_sum_assignment(cost)[1]

    def objective(p: np.ndarray) -> float:
        return float(np.sum(ga * gb[np.ix_(p, p)]))

    def row_agreement(p: np.ndarray) -> np.ndarray:
        gp = gb[np.ix_(p, p)]
        vals = []
        for i in range(k):
            c = np.corrcoef(ga[i], gp[i])[0, 1]
            vals.append(0.0 if np.isnan(c) else float(c))
        return np.array(vals)

    perm, best = start, objective(start)
    for s in range(restarts):
        p = quadratic_assignment(
            -ga,
            gb,
            method="faq",
            options=dict(P0=np.eye(k)[start] if s == 0 else "randomized", rng=s),
        ).col_ind
        if objective(p) > best:
            perm, best = p, objective(p)

    n_keep = max(1, int(seed_share * k))
    for _ in range(seeded_rounds):
        keep = np.argsort(-row_agreement(perm))[:n_keep]
        tries = [
            quadratic_assignment(
                -ga,
                gb,
                method="faq",
                options=dict(
                    partial_match=np.c_[keep, perm[keep]],
                    P0="barycenter" if s == 0 else "randomized",
                    rng=100 + s,
                ),
            ).col_ind
            for s in range(5)
        ]
        p = max(tries, key=objective)
        if objective(p) > best:
            perm, best = p, objective(p)

    # Signs: nearly symmetric axes use the cross moments (3-sigma criterion).
    cross_b = b.cross[np.ix_(perm, perm)]
    evidence = np.sum(a.cross * cross_b, axis=0)
    noise = np.sqrt(np.sum(cross_b**2, 0) * (15.0 / min(a.n, b.n)))
    unsure = (np.abs(a.skewness) < 0.2) | (np.abs(b.skewness[perm]) < 0.2)
    sign = np.where((np.abs(evidence) > 3 * noise) & unsure, np.sign(evidence), 1).astype(int)

    p_mat = np.zeros((k, k), dtype=np.float32)
    p_mat[perm, np.arange(k)] = sign
    return (b.rotation.T @ p_mat @ a.rotation).astype(np.float32), float(np.mean(row_agreement(perm)))


def _unit_t(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)


def _polar(m: torch.Tensor, rtol: float = 1e-7) -> torch.Tensor:
    """The closest (partial) isometry to m."""
    m = m.double()
    if m.shape[0] <= m.shape[1]:
        w, u = torch.linalg.eigh(m @ m.T)
        s = w.clamp_min(0).sqrt()
        keep = s > rtol * s.max()
        return ((u[:, keep] / s[keep]) @ (u[:, keep].T @ m)).float()
    w, v = torch.linalg.eigh(m.T @ m)
    s = w.clamp_min(0).sqrt()
    keep = s > rtol * s.max()
    return ((m @ v[:, keep] / s[keep]) @ v[:, keep].T).float()


def _mutual_nearest(p: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = _unit_t(p) @ _unit_t(q).T
    j = s.argmax(1)
    i = torch.arange(len(p), device=p.device)
    keep = s.argmax(0)[j] == i
    return i[keep], j[keep]


def _kmeans_axes(x: torch.Tensor, k: int, seed: int, max_iter: int = 200, tol: float = 1e-4, chunk: int = 8192) -> torch.Tensor:
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n, sq = len(x), (x * x).sum(1)
    first = torch.randint(n, (1,), generator=gen, device=x.device)[0]
    chosen, d2 = [first], (sq - 2 * x @ x[first] + sq[first]).clamp_min(0)
    total = d2.sum()
    for _ in range(1, k):
        r = torch.rand(2 + int(math.log(k)), generator=gen, device=x.device) * total
        cand = torch.searchsorted(torch.cumsum(d2, 0), r).clamp_max(n - 1)
        new = torch.minimum(d2[None], (sq[None] - 2 * x[cand] @ x.T + sq[cand][:, None]).clamp_min(0))
        totals = new.sum(1)
        b = totals.argmin()
        d2, total = new[b], totals[b]
        chosen.append(cand[b])
    centres, stop = x[torch.stack(chosen)].clone(), tol * x.var(0).mean()

    def assign() -> torch.Tensor:
        c2 = (centres * centres).sum(1)
        return torch.cat([(c2[None] - 2 * x[s : s + chunk] @ centres.T).argmin(1) for s in range(0, n, chunk)])

    for _ in range(max_iter):
        label = assign()
        count = torch.bincount(label, minlength=k).float()
        new = torch.zeros_like(centres).index_add_(0, label, x) / count.clamp_min(1)[:, None]
        new[count == 0] = centres[count == 0]
        shift = ((new - centres) ** 2).sum()
        centres = new
        if shift <= stop:
            break
    return assign()


def _compute_single_model_centroids(
    x_np: np.ndarray,
    w: Whitener,
    c_sched: tuple[int, ...],
    offset: int,
) -> dict[int, list[torch.Tensor]]:
    xt = torch.as_tensor(x_np, dtype=torch.float32, device=DEVICE)
    white = (xt - torch.as_tensor(w.mean, device=DEVICE)) @ torch.as_tensor(w.weights, device=DEVICE)
    raw = _unit_t(xt - xt.mean(0))
    out: dict[int, list[torch.Tensor]] = {}
    for c in c_sched:
        label = _kmeans_axes(white, c, offset)
        count = torch.bincount(label, minlength=c).float().clamp_min(1)[:, None]
        out[c] = [
            (torch.zeros(c, v.shape[1], dtype=torch.float64, device=DEVICE).index_add_(0, label, v.double()) / count).cpu().float()
            for v in (white, raw)
        ]
    return out


def precompute_single_model_axes(
    x_path_or_arr: Any,
    seeds: tuple[int, ...] = (20, 21, 22),
    k: int = 128,
    n_fit: int | None = None,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Precompute and optionally cache single-model whitener, FastICA axes, and K-Means centroids."""
    if cache_path is not None and Path(cache_path).exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    length = lambda x: len(np.load(x, mmap_mode="r")) if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__") else len(x)
    lx = length(x_path_or_arr)
    n_fit_eff = n_fit or (lx - 20_000 if lx >= 25_000 else lx - max(200, lx // 5))
    fit_x = _load(x_path_or_arr, 0, n_fit_eff)
    mx, tx = typical_norm(fit_x)
    x_clean = fit_x[centred_norms(fit_x, mx) < 3 * tx][:100_000].float().cpu().numpy()
    del fit_x

    k_eff = min(k, x_clean.shape[1], len(x_clean) - 1)
    w = fit_whitener(x_clean, k_eff)
    all_seeds = tuple(sorted(set(seeds) | {100 + s for s in seeds}))
    axes = {s: find_axes(x_clean, w, s) for s in all_seeds}

    c_sched = (200, 1000) if len(x_clean) >= 2000 else tuple(sorted({max(16, min(c, len(x_clean) // 3)) for c in (200, 1000)}))
    centroids_a = _compute_single_model_centroids(x_clean, w, c_sched, 0)
    centroids_b = _compute_single_model_centroids(x_clean, w, c_sched, 1000)

    bundle = {
        "whitener": w,
        "axes": axes,
        "c_sched": c_sched,
        "centroids_a": centroids_a,
        "centroids_b": centroids_b,
        "k_eff": k_eff,
    }
    if cache_path is not None:
        p = Path(cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, p)
    return bundle


def rough_rotations(
    xa: np.ndarray,
    xb: np.ndarray,
    seeds: tuple[int, ...] = (20, 21, 22),
    k: int = 128,
    pre_a: dict[str, Any] | None = None,
    pre_b: dict[str, Any] | None = None,
) -> dict[int, tuple[torch.Tensor, float]]:
    """First rotation from A to B for each seed via matched axes and K-Means centroid bridging."""
    k_eff = min(k, xa.shape[1], xb.shape[1], len(xa) - 1, len(xb) - 1)
    wa = pre_a["whitener"] if pre_a is not None else fit_whitener(xa, k_eff)
    wb = pre_b["whitener"] if pre_b is not None else fit_whitener(xb, k_eff)
    matches = {
        s: match_axes(
            pre_a["axes"][s] if (pre_a is not None and s in pre_a["axes"]) else find_axes(xa, wa, s),
            pre_b["axes"][100 + s] if (pre_b is not None and (100 + s) in pre_b["axes"]) else find_axes(xb, wb, 100 + s),
        )
        for s in seeds
    }

    n_min = min(len(xa), len(xb))
    c_sched = (200, 1000) if n_min >= 2000 else tuple(sorted({max(16, min(c, n_min // 3)) for c in (200, 1000)}))

    centroids: dict[tuple[str, int], list[torch.Tensor]] = {}
    if pre_a is not None and pre_a.get("c_sched") == c_sched:
        for c in c_sched:
            centroids["a", c] = [t.to(DEVICE) for t in pre_a["centroids_a"][c]]
    else:
        for c, pair_t in _compute_single_model_centroids(xa, wa, c_sched, 0).items():
            centroids["a", c] = [t.to(DEVICE) for t in pair_t]

    if pre_b is not None and pre_b.get("c_sched") == c_sched:
        for c in c_sched:
            centroids["b", c] = [t.to(DEVICE) for t in pre_b["centroids_b"][c]]
    else:
        for c, pair_t in _compute_single_model_centroids(xb, wb, c_sched, 1000).items():
            centroids["b", c] = [t.to(DEVICE) for t in pair_t]

    c_top = c_sched[-1]
    out: dict[int, tuple[torch.Tensor, float]] = {}
    for s, (m, agreement) in matches.items():
        r = torch.as_tensor(m, device=DEVICE).T
        for c in c_sched:
            for _ in range(10):
                i, j = _mutual_nearest(centroids["a", c][0] @ r, centroids["b", c][0])
                if len(i) < 16:
                    break
                r = _polar(centroids["b", c][0][j].double().T @ centroids["a", c][0][i].double()).T
        i, j = _mutual_nearest(centroids["a", c_top][0] @ r, centroids["b", c_top][0])
        out[s] = (_polar(centroids["b", c_top][1][j].double().T @ centroids["a", c_top][1][i].double(), rtol=1e-6).cpu(), agreement)
    return out


# ---------------------------------------------------------------------------
# Step 3: Coarse-to-fine refinement (kunwuz/ikey identifiable_key/refine.py)
# ---------------------------------------------------------------------------


class State(NamedTuple):
    R: torch.Tensor
    centre_a: torch.Tensor
    centre_b: torch.Tensor
    scale: float
    dirs: torch.Tensor  # (d_a, r): the directions trusted so far


class Clouds:
    """The two clouds being aligned (x*) and the held-out states that measure progress (held_*)."""

    def __init__(self, xa: torch.Tensor, xb: torch.Tensor, held_a: torch.Tensor, held_b: torch.Tensor):
        self.xa, self.xb, self.held_a, self.held_b = xa, xb, held_a, held_b
        self.na, self.nb, self.da, self.db = len(xa), len(xb), xa.shape[1], xb.shape[1]
        self.weight = torch.cat([torch.full((n,), 0.5 / n, device=DEVICE) for n in (self.na, self.nb)])


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)


def chunks(x: torch.Tensor):
    return (x[c : c + CHUNK].float() for c in range(0, len(x), CHUNK))


def cloud_mean(x: torch.Tensor) -> torch.Tensor:
    return (sum(y.to(LINALG).double().sum(0) for y in chunks(x)) / len(x)).float().to(DEVICE)


def centred_norms(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return torch.cat([(y - m).norm(dim=1) for y in chunks(x)])


def top_axes(x: torch.Tensor, m: torch.Tensor, r: int) -> torch.Tensor:
    cov = torch.zeros((x.shape[1],) * 2, dtype=torch.float64, device=LINALG)
    for y in chunks(x):
        y = (y - m).to(LINALG).double()
        cov += y.T @ y
    return torch.linalg.eigh(cov / max(1, len(x) - 1))[1].flip(1)[:, :r].float().to(DEVICE)


def project(x: torch.Tensor, centre: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return torch.cat([(y - centre) @ m for y in chunks(x)])


def typical_norm(x: torch.Tensor, c: float = 3.0) -> tuple[torch.Tensor, float]:
    """Robust centre and typical distance from it; states >= c * median are treated as outliers."""
    m = cloud_mean(x)
    norms = centred_norms(x, m)
    keep = norms < c * norms.median()
    if int(keep.sum()) < max(16, len(x) // 10):
        return m, float(norms.median().clamp_min(1e-6))
    m = cloud_mean(x[keep])
    return m, float(centred_norms(x, m)[keep].median().clamp_min(1e-6))


def _fast_gpu() -> bool:
    return DEVICE == "cuda" and os.environ.get("PLATO_IKEY_SVD_FP32", "0") == "1"


if _fast_gpu():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def _mutual_cosine(y: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    value = torch.empty(len(y), device=DEVICE)
    arg = torch.empty(len(y), dtype=torch.long, device=DEVICE)
    col_v = torch.full((len(h),), -2.0, device=DEVICE)
    col_i = torch.zeros(len(h), dtype=torch.long, device=DEVICE)
    if _fast_gpu():
        y_bf = y.to(torch.bfloat16)
        h_bf_T = h.to(torch.bfloat16).T.contiguous()
        for c in range(0, len(y), 4096):
            s = (y_bf[c : c + 4096] @ h_bf_T).float()
            value[c : c + 4096], arg[c : c + 4096] = s.max(1)
            v, i = s.max(0)
            up = v > col_v
            col_v[up], col_i[up] = v[up], i[up] + c
        return col_i[arg] == torch.arange(len(y), device=DEVICE), value
    for c in range(0, len(y), 2000):
        s = y[c : c + 2000] @ h.T
        value[c : c + 2000], arg[c : c + 2000] = s.max(1)
        v, i = s.max(0)
        up = v > col_v
        col_v[up], col_i[up] = v[up], i[up] + c
    return col_i[arg] == torch.arange(len(y), device=DEVICE), value


def found_rate(p: Clouds, R: torch.Tensor, centre_a: torch.Tensor, centre_b: torch.Tensor) -> float:
    return float(_mutual_cosine(unit((p.held_a - centre_a) @ R.T), unit(p.held_b - centre_b))[0].float().mean())


def confidence(p: Clouds, R: torch.Tensor, centre_a: torch.Tensor, centre_b: torch.Tensor, quantile: float = 0.999) -> float:
    h, d, chance = unit(p.held_b - centre_b), max(p.da, p.db), []
    for s in range(3):
        q, r = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(900 + s), dtype=torch.float64))
        q = (q * torch.sign(torch.diagonal(r)))[: p.db, : p.da].float().to(DEVICE)
        m, v = _mutual_cosine(unit((p.held_a - centre_a) @ q.T), h)
        chance.append(v[m])
    m, v = _mutual_cosine(unit((p.held_a - centre_a) @ R.T), h)
    chance_cat = torch.cat(chance)
    if len(chance_cat) == 0:
        return float(m.float().mean())
    return float((m & (v > chance_cat.quantile(quantile))).float().mean())


def _mutual_pairs(za: torch.Tensor, zb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    step = max(64, min(8192 if _fast_gpu() else 4096, int((2.5e9 if _fast_gpu() else 1.5e9) // max(1, 4 * len(zb)))))
    sq, nearest = (zb * zb).sum(1), torch.empty(len(za), dtype=torch.long, device=DEVICE)
    col_v = torch.full((len(zb),), float("inf"), device=DEVICE)
    col_i = torch.zeros(len(zb), dtype=torch.long, device=DEVICE)
    if _fast_gpu():
        sq_a = (za * za).sum(1)
        za_bf = za.to(torch.bfloat16)
        zb_bf_T = zb.to(torch.bfloat16).T.contiguous()
        for c in range(0, len(za), step):
            dist = sq[None] - 2.0 * (za_bf[c : c + step] @ zb_bf_T).float() + sq_a[c : c + step, None]
            nearest[c : c + step] = dist.argmin(1)
            v, i = dist.min(0)
            up = v < col_v
            col_v[up], col_i[up] = v[up], i[up] + c
    else:
        for c in range(0, len(za), step):
            dist = sq[None] - 2 * za[c : c + step] @ zb.T + (za[c : c + step] ** 2).sum(1)[:, None]
            nearest[c : c + step] = dist.argmin(1)
            v, i = dist.min(0)
            up = v < col_v
            col_v[up], col_i[up] = v[up], i[up] + c
    i = torch.arange(len(za), device=DEVICE)
    keep = col_i[nearest] == i
    return i[keep], nearest[keep]


def procrustes(
    a: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor]:
    w = torch.ones(len(a), device=DEVICE) if w is None else w
    w = w / w.sum()
    ca, cb = (w[:, None] * a).sum(0), (w[:, None] * b).sum(0)
    if _fast_gpu() and len(a) >= 2000:
        da = ((a - ca) * w.sqrt()[:, None]).float()
        db = ((b - cb) * w.sqrt()[:, None]).float()
        u, s, vh = torch.linalg.svd(db.T @ da, full_matrices=False)
        keep = s > 1e-6 * s[0]
        u, s, vh = u[:, keep], s[keep], vh[keep]
        agree = s / ((da @ vh.T).norm(dim=0) * (db @ u).norm(dim=0)).clamp_min(1e-30)
        scale = float((db**2).sum().sqrt() / (da**2).sum().sqrt().clamp_min(1e-30))
        return u @ vh, ca, cb, scale, agree, vh.T
    da = ((a - ca) * w.sqrt()[:, None]).to(LINALG).double()
    db = ((b - cb) * w.sqrt()[:, None]).to(LINALG).double()
    if len(da) < 2000:
        qa, ra = torch.linalg.qr(da.T)
        qb, rb = torch.linalg.qr(db.T)
        u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        u, vh = qb @ u, vh @ qa.T
    else:
        u, s, vh = torch.linalg.svd(db.T @ da, full_matrices=False)
    keep = s > 1e-6 * s[0]
    u, s, vh = u[:, keep], s[keep], vh[keep]
    agree = s / ((da @ vh.T).norm(dim=0) * (db @ u).norm(dim=0)).clamp_min(1e-30)
    scale = float((db**2).sum().sqrt() / (da**2).sum().sqrt().clamp_min(1e-30))
    return (u @ vh).float().to(DEVICE), ca, cb, scale, agree.float().to(DEVICE), vh.T.float().to(DEVICE)


def _procrustes_rows(p: Clouds, i: torch.Tensor, j: torch.Tensor, step: int = 16384):
    if len(i) < min(p.da, p.db) // 2:
        return procrustes(p.xa[i].float(), p.xb[j].float())

    if _fast_gpu():
        sa = torch.zeros(p.da, dtype=torch.float32, device=DEVICE)
        sb = torch.zeros(p.db, dtype=torch.float32, device=DEVICE)
        aa = torch.zeros((p.da, p.da), dtype=torch.float32, device=DEVICE)
        bb = torch.zeros((p.db, p.db), dtype=torch.float32, device=DEVICE)
        ba = torch.zeros((p.db, p.da), dtype=torch.float32, device=DEVICE)
        n = float(len(i))
        for c in range(0, len(i), step):
            a = p.xa[i[c : c + step]].float()
            b = p.xb[j[c : c + step]].float()
            sa += a.sum(0)
            sb += b.sum(0)
            aa += a.T @ a
            bb += b.T @ b
            ba += b.T @ a
        ca, cb = sa / n, sb / n
        aa, bb, ba = aa / n - torch.outer(ca, ca), bb / n - torch.outer(cb, cb), ba / n - torch.outer(cb, ca)
        u, s, vh = torch.linalg.svd(ba, full_matrices=False)
        keep = s > 1e-6 * s[0]
        u, s, vh = u[:, keep], s[keep], vh[keep]
        spread = ((vh @ aa) * vh).sum(1).clamp_min(0).sqrt() * ((u.T @ bb) * u.T).sum(1).clamp_min(0).sqrt()
        scale = float((torch.trace(bb) / torch.trace(aa).clamp_min(1e-30)).sqrt())
        return u @ vh, ca, cb, scale, s / spread.clamp_min(1e-30), vh.T

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.float64, device=LINALG)

    sa, sb, aa, bb, ba, n = zeros(p.da), zeros(p.db), zeros(p.da, p.da), zeros(p.db, p.db), zeros(p.db, p.da), float(len(i))
    for c in range(0, len(i), step):
        a = p.xa[i[c : c + step]].float().to(LINALG).double()
        b = p.xb[j[c : c + step]].float().to(LINALG).double()
        sa += a.sum(0)
        sb += b.sum(0)
        aa += a.T @ a
        bb += b.T @ b
        ba += b.T @ a
    ca, cb = sa / n, sb / n
    aa, bb, ba = aa / n - torch.outer(ca, ca), bb / n - torch.outer(cb, cb), ba / n - torch.outer(cb, ca)
    u, s, vh = torch.linalg.svd(ba, full_matrices=False)
    keep = s > 1e-6 * s[0]
    u, s, vh = u[:, keep], s[keep], vh[keep]
    spread = ((vh @ aa) * vh).sum(1).clamp_min(0).sqrt() * ((u.T @ bb) * u.T).sum(1).clamp_min(0).sqrt()
    scale = float((torch.trace(bb) / torch.trace(aa).clamp_min(1e-30)).sqrt())
    to = lambda t: t.float().to(DEVICE)
    return to(u @ vh), to(ca), to(cb), scale, to(s / spread.clamp_min(1e-30)), to(vh.T)


def _trusted(agree: torch.Tensor, v: torch.Tensor, n_pairs: int, r_in: int, floor: float = 0.8) -> torch.Tensor:
    if v.shape[1] == 0 or not bool(torch.isfinite(agree).all()):
        raise FloatingPointError("degenerate fit")
    cap = max(1, min(int(0.5 * n_pairs), len(agree)))
    sel = torch.where(agree >= floor)[0][:cap]
    if len(sel) < min(r_in, cap):
        sel = torch.sort(torch.argsort(agree, descending=True)[: min(r_in, cap)])[0]
    return v[:, sel]


def _kmeans_refine(z: torch.Tensor, w: torch.Tensor, k: int, seed: int, iters: int = 15) -> torch.Tensor:
    n = len(z)
    if not bool(torch.isfinite(z).all()) or k > n:
        raise ValueError("cannot cluster")
    if _fast_gpu():
        g_gpu = torch.Generator(device=DEVICE).manual_seed(seed)
        z_bf = z.to(torch.bfloat16)
        if k <= 2048:
            sq = (z * z).sum(1)
            w_cdf = torch.cumsum(w.float(), dim=0)
            w_cdf = w_cdf / w_cdf[-1].clamp_min(1e-30)
            u_all = torch.rand(k, generator=g_gpu, device=DEVICE)
            c = torch.empty((k, z.shape[1]), device=DEVICE, dtype=z.dtype)
            idx0 = torch.searchsorted(w_cdf, u_all[0]).clamp(0, n - 1)
            c0 = z[idx0]
            c[0] = c0
            near = (sq - 2.0 * (z @ c0) + (c0 @ c0)).clamp_min(0)
            for m in range(1, k):
                prob = w * near
                total = prob.sum()
                cdf = torch.where(total > 0, torch.cumsum(prob, dim=0) / total.clamp_min(1e-30), w_cdf)
                idx = torch.searchsorted(cdf, u_all[m]).clamp(0, n - 1)
                cm = z[idx]
                c[m] = cm
                near = torch.minimum(near, (sq - 2.0 * (z @ cm) + (cm @ cm)).clamp_min(0))
        else:
            perm = torch.randperm(n, generator=g_gpu, device=DEVICE)[:k]
            c = z[perm].clone()

        def assign() -> torch.Tensor:
            sq_c = (c * c).sum(1)
            c_bf_T = c.to(torch.bfloat16).T.contiguous()
            return torch.cat([(sq_c[None] - 2.0 * (z_bf[s : s + 16384] @ c_bf_T).float()).argmin(1) for s in range(0, n, 16384)])

        for _ in range(iters):
            label = assign()
            mass = torch.zeros(k, device=DEVICE).index_add_(0, label, w)
            total = torch.zeros((k, z.shape[1]), device=DEVICE).index_add_(0, label, z * w[:, None])
            c[mass > 0] = total[mass > 0] / mass[mass > 0, None]
        return assign()

    gen = torch.Generator().manual_seed(seed)
    wc = w.detach().cpu().double()
    if k <= 2048:
        sq, c = (z * z).sum(1), torch.empty((k, z.shape[1]), device=DEVICE)
        c[0] = z[int(torch.multinomial(wc, 1, generator=gen)[0])]
        near = (sq - 2 * z @ c[0] + c[0] @ c[0]).clamp_min(0)
        for m in range(1, k):
            prob = (w * near).detach().cpu().double()
            prob = prob if float(prob.sum()) > 0 else wc.clone()
            c[m] = z[int(torch.multinomial(prob / prob.sum(), 1, generator=gen)[0])]
            near = torch.minimum(near, (sq - 2 * z @ c[m] + c[m] @ c[m]).clamp_min(0))
    else:
        c = z[torch.multinomial(wc, k, replacement=False, generator=gen).to(DEVICE)].clone()

    def assign() -> torch.Tensor:
        sq = (c * c).sum(1)
        return torch.cat([(sq[None] - 2 * z[s : s + 8192] @ c.T).argmin(1) for s in range(0, n, 8192)])

    for _ in range(iters):
        label = assign()
        mass = torch.zeros(k, device=DEVICE).index_add_(0, label, w)
        total = torch.zeros((k, z.shape[1]), device=DEVICE).index_add_(0, label, z * w[:, None])
        c[mass > 0] = total[mass > 0] / mass[mass > 0, None]
    return assign()


def _cluster_sums(x: torch.Tensor, label: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.zeros((k, x.shape[1]), device=DEVICE)
    for c in range(0, len(x), CHUNK):
        out.index_add_(0, label[c : c + CHUNK], x[c : c + CHUNK].float())
    return out


def refine_once(p: Clouds, st: State, clusters: int | None, seed: int) -> tuple[State, float]:
    za, zb = project(p.xa, st.centre_a, st.scale * st.dirs), project(p.xb, st.centre_b, st.R @ st.dirs)
    if clusters:
        label = _kmeans_refine(torch.cat([za, zb]), p.weight, clusters, seed)
        la, lb = label[: p.na], label[p.na :]
        na, nb = (torch.bincount(l, minlength=clusters).float() for l in (la, lb))
        keep = (na >= 2) & (nb >= 2)
        n_pairs = int(keep.sum())
        if n_pairs < 3:
            raise ValueError("too few shared clusters")
        fit = procrustes(
            _cluster_sums(p.xa, la, clusters)[keep] / na[keep, None],
            _cluster_sums(p.xb, lb, clusters)[keep] / nb[keep, None],
            torch.minimum(na[keep] / p.na, nb[keep] / p.nb),
        )
    else:
        i, j = _mutual_pairs(za, zb)
        n_pairs = len(i)
        fit = _procrustes_rows(p, i, j)
    R, ca, cb, scale, agree, v = fit
    new = State(R, ca, cb, scale, _trusted(agree, v, n_pairs, za.shape[1]))
    rate = round(found_rate(p, R, ca, cb), 4)
    if not (bool(torch.isfinite(R).all()) and np.isfinite(scale) and np.isfinite(rate)):
        raise FloatingPointError("non-finite map")
    return new, rate


def refine(p: Clouds, st: State, clusters: tuple[int, ...], max_rounds: int = 40, patience: int = 4, log=lambda *_: None):
    best: tuple[float, State | None] = (-1.0, None)
    history: list[float] = []
    n = 0
    for k in list(clusters) + [None] * max_rounds:
        try:
            st, rate = refine_once(p, st, k, 100 + n)
        except RECOVERABLE as e:
            log(f"  round {n} stopped: {str(e)[:80]}")
            break
        n += 1
        history.append(rate)
        if rate > best[0]:
            best = (rate, st)
        if k is None:
            rounds = n - len(clusters)
            if rounds >= patience and history[-1] <= history[-1 - patience] + 1e-3:
                break
    return best


def restart(p: Clouds, R: torch.Tensor, ca: torch.Tensor, cb: torch.Tensor, scale: float) -> State:
    if p.na * p.da <= 5e8:
        za, zb = project(p.xa, ca, scale * torch.eye(p.da, device=DEVICE)), project(p.xb, cb, R)
    else:
        v = top_axes(p.xa, ca, 512)
        za, zb = project(p.xa, ca, scale * v), project(p.xb, cb, R @ v)
    R, a, b, s, agree, v = _procrustes_rows(p, *_mutual_pairs(za, zb))
    sel = torch.where(agree >= 0.8)[0][:16]
    return State(R, a, b, s, v[:, sel if len(sel) else torch.arange(1, device=DEVICE)])


# ---------------------------------------------------------------------------
# Alignment API (kunwuz/ikey identifiable_key/align.py)
# ---------------------------------------------------------------------------


@dataclass
class Alignment:
    """y = centre_b + scale * R (x - centre_a) takes model A's states to model B's."""

    R: np.ndarray
    centre_a: np.ndarray
    centre_b: np.ndarray
    scale: float
    score: float = float("nan")
    info: dict[str, Any] = field(default_factory=dict)

    def __call__(self, x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            R, a, b = (torch.as_tensor(v, dtype=torch.float32, device=x.device) for v in (self.R, self.centre_a, self.centre_b))
            return (b + self.scale * (x.float() - a) @ R.T).to(x.dtype)
        return self.centre_b + self.scale * (x - self.centre_a) @ self.R.T

    def direction(self, v: Any) -> Any:
        return self.scale * v @ (torch.as_tensor(self.R, dtype=v.dtype, device=v.device).T if isinstance(v, torch.Tensor) else self.R.T)

    @property
    def trusted(self) -> bool:
        return bool(self.score >= TRUST)

    def inverse(self) -> Alignment:
        return Alignment(self.R.T, self.centre_b, self.centre_a, 1.0 / self.scale, self.score, dict(self.info, inverted=True))

    def to_procrustes_mapper(self) -> ProcrustesMapper:
        d_b, d_a = self.R.shape
        return ProcrustesMapper(
            R=np.asarray(self.R, dtype=np.float64),
            scale=float(self.scale),
            mu_a=np.asarray(self.centre_a, dtype=np.float64),
            mu_b=np.asarray(self.centre_b, dtype=np.float64),
            P_a=None,
            P_b=None,
            rank=min(d_a, d_b),
            d_a=d_a,
            d_b=d_b,
            method_name="phi_ikey",
        )

    def save(self, path: Any) -> None:
        np.savez(path, R=self.R.astype(np.float16), muA=self.centre_a, muB=self.centre_b, s=self.scale, score=self.score)

    @classmethod
    def load(cls, path: Any) -> Alignment:
        z = np.load(path)
        return cls(z["R"].astype(np.float32), z["muA"], z["muB"], float(z["s"]), float(z["score"]) if "score" in z else float("nan"))


def _load(x: Any, start: int, stop: int) -> torch.Tensor:
    x = np.load(x, mmap_mode="r") if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__") else x
    out = torch.empty((stop - start, x.shape[1]), dtype=STORE, device=DEVICE)
    for c in range(start, stop, 65536):
        e = min(c + 65536, stop)
        out[c - start : e - start] = torch.as_tensor(np.asarray(x[c:e], dtype=np.float32), device=DEVICE).to(STORE)
    if not bool(torch.isfinite(out.sum(1, dtype=torch.float32)).all()):
        raise ValueError("some hidden states are not finite numbers; in half precision a model's states can overflow")
    return out


def _effective_schedules(na: int, nb: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n_min = min(na, nb)
    if n_min >= 25_000:
        return COARSE, FINE
    max_k = max(8, n_min // 3)
    coarse = tuple(c for c in COARSE if c <= max_k)
    fine = tuple(c for c in FINE if c <= max_k)
    if not fine:
        fine = (max(8, min(256, max_k)),)
    return coarse, fine


def _find_map(
    p: Clouds,
    ca: torch.Tensor,
    cb: torch.Tensor,
    scale: float,
    seeds: tuple[int, ...],
    log,
    k_axes: int = 128,
    pre_a: dict[str, Any] | None = None,
    pre_b: dict[str, Any] | None = None,
):
    n = min(100_000, p.na, p.nb)
    rough = rough_rotations(
        p.xa[:n].float().cpu().numpy(),
        p.xb[:n].float().cpu().numpy(),
        seeds,
        k=k_axes,
        pre_a=pre_a,
        pre_b=pre_b,
    )
    order = sorted(rough, key=lambda s: -rough[s][1])
    first = max(rough, key=lambda s: round(rough[s][1], 4))
    R0, va = rough[first][0].to(DEVICE), top_axes(p.xa, ca, min(256, p.da))
    start = State(R0, ca, cb, scale, va)
    best, route = (round(found_rate(p, R0, ca, cb), 4), start), "axes"
    log(f"own axes matched: {best[0]:.1%} of held-out states find each other")

    coarse_sched, fine_sched = _effective_schedules(p.na, p.nb)

    def attempt(name: str, st: State, clusters: tuple[int, ...]) -> None:
        nonlocal best, route
        got = refine(p, st, clusters, log=log)
        log(f"{name}: {max(got[0], 0):.1%}")
        if got[0] > best[0] and got[1] is not None:
            best, route = got, name

    attempt("sharpened", start, fine_sched)
    for s in order:
        if best[0] >= TRUST:
            return best, route
        try:
            attempt(f"restart {s}", restart(p, rough[s][0].to(DEVICE), ca, cb, scale), coarse_sched + fine_sched)
        except RECOVERABLE as e:
            log(f"restart {s} failed: {str(e)[:80]}")
    if best[0] < TRUST:
        try:
            k = min(128, p.da, p.db)
            u, v = va[:, :k], top_axes(p.xb, cb, k)
            third = lambda x, c, m: sum((((y - c) @ m) ** 3).sum(0) for y in chunks(x))
            R = (v * (torch.sign(third(p.xa, ca, u)) * torch.sign(third(p.xb, cb, v)))) @ u.T
            attempt("principal axes", restart(p, R, ca, cb, scale), coarse_sched + fine_sched)
        except RECOVERABLE as e:
            log(f"principal axes failed: {str(e)[:80]}")
    return best, route


def align(
    a: Any,
    b: Any,
    n_fit: int | None = None,
    seeds: tuple[int, ...] = (20, 21, 22),
    verbose: bool = True,
    k_axes: int = 128,
    pre_a: dict[str, Any] | None = None,
    pre_b: dict[str, Any] | None = None,
) -> Alignment:
    """Find the map from model A's hidden states to model B's with no paired data."""
    t0 = time.time()
    log = (lambda *x: print(f"[{time.time() - t0:4.0f}s]", *x, flush=True)) if verbose else (lambda *_: None)
    length = lambda x: len(np.load(x, mmap_mode="r")) if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__") else len(x)
    la, lb = length(a), length(b)

    if min(la, lb) >= 25_000:
        n_held_b = 20_000
        n_held_a_init = 10_000
        n_held_a_full = 20_000
        n_fit_eff = n_fit or (min(la, lb) - n_held_b)
        if n_fit_eff < 5_000 or min(la, lb) < n_fit_eff + n_held_b:
            raise ValueError(f"need n_fit >= 5,000 and 20,000 more states per model to hold out; got {la:,} and {lb:,} with n_fit = {n_fit_eff:,}")
    else:
        n_held_b = max(200, min(la, lb) // 5)
        n_held_a_init = n_held_b
        n_held_a_full = n_held_b
        n_fit_eff = n_fit or (min(la, lb) - n_held_b)

    fit_a, fit_b = _load(a, 0, n_fit_eff), _load(b, 0, n_fit_eff)
    (ma, ta), (mb, tb) = typical_norm(fit_a), typical_norm(fit_b)
    held = lambda x, m, t, n: (lambda h: h[(h - m).norm(dim=1) < 3 * t])(_load(x, n_fit_eff, min(length(x), n_fit_eff + n)).float())
    xa, xb = fit_a[centred_norms(fit_a, ma) < 3 * ta], fit_b[centred_norms(fit_b, mb) < 3 * tb]
    del fit_a, fit_b
    full = Clouds(xa, xb, held(a, ma, ta, n_held_a_init), held(b, mb, tb, n_held_b))
    ca, cb = cloud_mean(full.xa), cloud_mean(full.xb)
    rms = lambda x, c: float((centred_norms(x, c) ** 2).mean().sqrt())
    scale = rms(full.xb, cb) / max(rms(full.xa, ca), 1e-12)
    log(f"aligning {full.na:,} states of width {full.da} with {full.nb:,} of width {full.db}")

    p = full if max(full.na, full.nb) <= 100_000 else Clouds(full.xa[:100_000], full.xb[:100_000], full.held_a, full.held_b)
    best, route = _find_map(p, ca, cb, scale, seeds, log, k_axes=k_axes, pre_a=pre_a, pre_b=pre_b)

    if best[0] < TRUST:
        held_a = held(a, ma, ta, n_held_a_full)
        min_held = 12_000 if min(la, lb) >= 25_000 else max(100, n_held_b // 2)
        if len(held_a) >= min_held:
            log("trying the opposite direction")
            back, _ = _find_map(
                Clouds(p.xb, p.xa, p.held_b[:n_held_a_init], held_a),
                cb,
                ca,
                1.0 / scale,
                seeds,
                log,
                k_axes=k_axes,
                pre_a=pre_b,
                pre_b=pre_a,
            )
            st_back = back[1]
            turned = State(
                st_back.R.T.contiguous(),
                st_back.centre_b,
                st_back.centre_a,
                1.0 / st_back.scale,
                top_axes(p.xa, ca, min(256, p.da)),
            )
            _, fine_sched = _effective_schedules(p.na, p.nb)
            for got in ((round(found_rate(p, *turned[:3]), 4), turned), refine(p, turned, fine_sched, log=log)):
                if got[0] > best[0] and got[1] is not None:
                    best, route = got, "opposite direction"

    if p is not full:
        _, fine_sched = _effective_schedules(full.na, full.nb)
        got = refine(full, best[1], fine_sched, max_rounds=10, patience=2, log=log)
        if got[0] > best[0] and got[1] is not None:
            best = got

    st = best[1]
    score = round(confidence(full, *st[:3]), 4)
    cpu = lambda t: t.cpu().numpy()
    out = Alignment(
        cpu(st.R),
        cpu(st.centre_a),
        cpu(st.centre_b),
        float(st.scale),
        score,
        dict(
            route=route,
            found_rate=float(best[0]),
            n_fit=int(n_fit_eff),
            kept=(int(full.na), int(full.nb)),
            seconds=round(time.time() - t0, 2),
        ),
    )
    log(f"done: score {score:.3f} ({'passes' if out.trusted else 'below'} the line of {TRUST})")
    return out


# ---------------------------------------------------------------------------
# Repository compatibility wrapper
# ---------------------------------------------------------------------------


def fit_ikey_unpaired(
    X_A: Any,
    X_B: Any,
    n_concepts: int = 128,
    n_fit: int | None = None,
    seeds: tuple[int, ...] = (20, 21, 22),
    verbose: bool = False,
    pre_a: dict[str, Any] | None = None,
    pre_b: dict[str, Any] | None = None,
    **_: Any,
) -> tuple[ProcrustesMapper, dict[str, Any]]:
    """Run official 1:1 kunwuz/ikey unpaired alignment and return (ProcrustesMapper, diagnostics)."""
    xa = np.asarray(_to_f64(X_A), dtype=np.float32) if not isinstance(X_A, (str, bytes)) and not hasattr(X_A, "__fspath__") else X_A
    xb = np.asarray(_to_f64(X_B), dtype=np.float32) if not isinstance(X_B, (str, bytes)) and not hasattr(X_B, "__fspath__") else X_B
    aln = align(xa, xb, n_fit=n_fit, seeds=seeds, verbose=verbose, k_axes=n_concepts, pre_a=pre_a, pre_b=pre_b)
    mapper = aln.to_procrustes_mapper()
    diagnostics = {
        "ikey_score": float(aln.score),
        "ikey_trusted": bool(aln.trusted),
        "ikey_found_rate": float(aln.info.get("found_rate", 0.0)),
        "ikey_route": str(aln.info.get("route", "unknown")),
        "scale": float(aln.scale),
        "rank": int(mapper.rank),
        "n_fit": int(aln.info.get("n_fit", 0)),
        "kept": aln.info.get("kept", (0, 0)),
        "seconds": float(aln.info.get("seconds", 0.0)),
    }
    return mapper, diagnostics
