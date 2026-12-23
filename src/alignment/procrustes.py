from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import ortho_group


def _to_f64(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


def _solve_orthogonal_procrustes(X_a: np.ndarray, X_b: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve R = argmin_R ||X_b - s * X_a R^T||_F subject to R^T R = I, s = ||X_b||_F / ||X_a||_F."""
    d_a, d_b = X_a.shape[1], X_b.shape[1]
    if torch.cuda.is_available() and max(d_a, d_b) >= 512:
        ta = torch.as_tensor(X_a, dtype=torch.float32, device="cuda")
        tb = torch.as_tensor(X_b, dtype=torch.float32, device="cuda")
        cross = tb.T @ ta
        u, _, vh = torch.linalg.svd(cross, full_matrices=False)
        r_cuda = (u @ vh).to(torch.float64)
        if r_cuda.shape[0] == r_cuda.shape[1]:
            eye = torch.eye(r_cuda.shape[0], dtype=torch.float64, device="cuda")
            r_cuda = 0.5 * (r_cuda @ (3.0 * eye - r_cuda.T @ r_cuda))
        r_mat = r_cuda.cpu().numpy()
        norm_a = float(torch.linalg.norm(ta, ord="fro").item())
        norm_b = float(torch.linalg.norm(tb, ord="fro").item())
    else:
        cross = X_b.T @ X_a
        u, _, vt = np.linalg.svd(cross, full_matrices=False)
        r_mat = u @ vt
        norm_a = float(np.linalg.norm(X_a, ord="fro"))
        norm_b = float(np.linalg.norm(X_b, ord="fro"))
    scale = (norm_b / norm_a) if norm_a > 1e-12 else 1.0
    return r_mat, scale


def _project_and_solve_procrustes(
    X_a: np.ndarray,
    X_b: np.ndarray,
    P_a: np.ndarray,
    P_b: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Project X_a, X_b onto bases P_a, P_b on CUDA (when large) and solve Procrustes."""
    if torch.cuda.is_available() and max(X_a.shape[1], X_b.shape[1]) >= 512:
        ya = torch.as_tensor(X_a, dtype=torch.float32, device="cuda") @ torch.as_tensor(
            P_a, dtype=torch.float32, device="cuda"
        )
        yb = torch.as_tensor(X_b, dtype=torch.float32, device="cuda") @ torch.as_tensor(
            P_b, dtype=torch.float32, device="cuda"
        )
        cross = yb.T @ ya
        u, _, vh = torch.linalg.svd(cross, full_matrices=False)
        r_cuda = (u @ vh).to(torch.float64)
        if r_cuda.shape[0] == r_cuda.shape[1]:
            eye = torch.eye(r_cuda.shape[0], dtype=torch.float64, device="cuda")
            r_cuda = 0.5 * (r_cuda @ (3.0 * eye - r_cuda.T @ r_cuda))
        r_mat = r_cuda.cpu().numpy()
        norm_a = float(torch.linalg.norm(ya, ord="fro").item())
        norm_b = float(torch.linalg.norm(yb, ord="fro").item())
        scale = (norm_b / norm_a) if norm_a > 1e-12 else 1.0
        return r_mat, scale
    return _solve_orthogonal_procrustes(X_a @ P_a, X_b @ P_b)


def _projected_frobenius_norm(X: np.ndarray, P: np.ndarray) -> float:
    """Compute ||X @ P||_F on CUDA (when large) or CPU."""
    if torch.cuda.is_available() and max(X.shape) >= 512:
        y = torch.as_tensor(X, dtype=torch.float32, device="cuda") @ torch.as_tensor(
            P, dtype=torch.float32, device="cuda"
        )
        return float(torch.linalg.norm(y, ord="fro").item())
    return float(np.linalg.norm(X @ P, ord="fro"))


def _top_r_basis(X: np.ndarray, rank: int) -> np.ndarray:
    """Compute top-r right singular vectors (d x r) of X."""
    if torch.cuda.is_available() and min(X.shape) >= 256 and max(X.shape) >= 512:
        tx = torch.as_tensor(X, dtype=torch.float64, device="cuda")
        gram = tx.T @ tx
        _, evecs = torch.linalg.eigh(gram)
        r_eff = min(rank, X.shape[0], evecs.shape[1])
        return evecs[:, -r_eff:].flip(dims=[1]).contiguous().cpu().numpy()
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    r_eff = min(rank, vt.shape[0])
    return vt[:r_eff].T.copy()


def _sample_haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample exact Haar-distributed orthogonal matrix (Mezzadri QR on CUDA for large dim)."""
    if torch.cuda.is_available() and dim >= 512:
        z = torch.as_tensor(rng.normal(size=(dim, dim)), dtype=torch.float64, device="cuda")
        q, r = torch.linalg.qr(z, mode="reduced")
        diag = torch.diagonal(r)
        signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        return (q * signs.unsqueeze(0)).cpu().numpy()
    return np.asarray(ortho_group.rvs(dim, random_state=rng), dtype=np.float64)


@dataclass
class ProcrustesMapper:
    """Cross-model orthogonal + Frobenius-scale linear/affine mapper."""

    R: np.ndarray  # (r, r) orthogonal matrix
    scale: float
    mu_a: np.ndarray  # (d_a,)
    mu_b: np.ndarray  # (d_b,)
    P_a: np.ndarray | None  # (d_a, r) or None if identity
    P_b: np.ndarray | None  # (d_b, r) or None if identity
    rank: int
    d_a: int
    d_b: int
    method_name: str = "procrustes"

    def transform(self, X: Any) -> np.ndarray:
        """Map vectors X from model A space to model B space: mu_b + s * P_b R P_a^T (x - mu_a)."""
        arr = _to_f64(X)
        is_1d = arr.ndim == 1
        if is_1d:
            arr = arr[None, :]
        centered = arr - self.mu_a[None, :]
        proj = centered @ self.P_a if self.P_a is not None else centered
        rot = proj @ self.R.T
        out = rot @ self.P_b.T if self.P_b is not None else rot
        res = self.mu_b[None, :] + self.scale * out
        return res[0] if is_1d else res

    def transform_delta(self, dX: Any) -> np.ndarray:
        """Map binding difference vectors linearly without mean shift: s * P_b R P_a^T dX."""
        arr = _to_f64(dX)
        is_1d = arr.ndim == 1
        if is_1d:
            arr = arr[None, :]
        proj = arr @ self.P_a if self.P_a is not None else arr
        rot = proj @ self.R.T
        out = rot @ self.P_b.T if self.P_b is not None else rot
        res = self.scale * out
        return res[0] if is_1d else res

    def effective_matrix(self) -> np.ndarray:
        """Return full (d_b, d_a) linear operator s * P_b @ R @ P_a^T."""
        core = self.scale * self.R
        if self.P_b is not None:
            core = self.P_b @ core
        if self.P_a is not None:
            core = core @ self.P_a.T
        return core

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            R=self.R,
            scale=np.array([self.scale], dtype=np.float64),
            mu_a=self.mu_a,
            mu_b=self.mu_b,
            P_a=self.P_a if self.P_a is not None else np.array([], dtype=np.float64),
            P_b=self.P_b if self.P_b is not None else np.array([], dtype=np.float64),
            rank=np.array([self.rank], dtype=np.int64),
            d_a=np.array([self.d_a], dtype=np.int64),
            d_b=np.array([self.d_b], dtype=np.int64),
            method_name=np.array([self.method_name]),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> ProcrustesMapper:
        data = np.load(path, allow_pickle=False)
        p_a = data["P_a"]
        p_b = data["P_b"]
        return cls(
            R=data["R"],
            scale=float(data["scale"][0]),
            mu_a=data["mu_a"],
            mu_b=data["mu_b"],
            P_a=p_a if p_a.size > 0 else None,
            P_b=p_b if p_b.size > 0 else None,
            rank=int(data["rank"][0]),
            d_a=int(data["d_a"][0]),
            d_b=int(data["d_b"][0]),
            method_name=str(data["method_name"][0]),
        )


def _resolve_rank(d_a: int, d_b: int, n_samples: int, rank: int | str | None) -> int | None:
    if rank is None:
        return None if d_a == d_b else min(d_a, d_b, n_samples)
    if isinstance(rank, str):
        if rank.lower() == "min":
            return min(d_a, d_b, n_samples)
        r_int = int(rank)
    else:
        r_int = int(rank)
    return min(r_int, d_a, d_b, n_samples)


def fit_semantic_procrustes(
    Z_A: Any,
    Z_B: Any,
    rank: int | str | None = None,
) -> ProcrustesMapper:
    """Fit Phi_sem on paired Anchor-Sem entity activations (centered SVD Procrustes + Frobenius scale)."""
    za = _to_f64(Z_A)
    zb = _to_f64(Z_B)
    if za.shape[0] != zb.shape[0]:
        raise ValueError(f"Mismatched sample counts: {za.shape[0]} vs {zb.shape[0]}")

    n_samples, d_a = za.shape
    _, d_b = zb.shape
    mu_a = za.mean(axis=0)
    mu_b = zb.mean(axis=0)
    za_c = za - mu_a[None, :]
    zb_c = zb - mu_b[None, :]

    r_eff = _resolve_rank(d_a, d_b, n_samples, rank)
    if r_eff is None:
        r_mat, scale = _solve_orthogonal_procrustes(za_c, zb_c)
        return ProcrustesMapper(
            R=r_mat,
            scale=scale,
            mu_a=mu_a,
            mu_b=mu_b,
            P_a=None,
            P_b=None,
            rank=d_a,
            d_a=d_a,
            d_b=d_b,
            method_name="phi_sem",
        )

    p_a = _top_r_basis(za_c, r_eff)
    p_b = _top_r_basis(zb_c, r_eff)
    r_actual = min(p_a.shape[1], p_b.shape[1])
    p_a = p_a[:, :r_actual]
    p_b = p_b[:, :r_actual]
    r_mat, scale = _project_and_solve_procrustes(za_c, zb_c, p_a, p_b)
    return ProcrustesMapper(
        R=r_mat,
        scale=scale,
        mu_a=mu_a,
        mu_b=mu_b,
        P_a=p_a,
        P_b=p_b,
        rank=r_actual,
        d_a=d_a,
        d_b=d_b,
        method_name=f"phi_sem_r{r_actual}",
    )


def compute_empirical_binding_diffs(
    slot_activations: Any,
    triple_ids: list[int] | None = None,
    slot_entities: list[list[str]] | None = None,
) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray]:
    """Compute empirical slot-pair binding differences Delta b(k -> j) = E[h(e, j) - h(e, k)].

    Returns:
    - mean_diffs_by_pair: dict[(k, j)] -> mean difference vector (d,)
    - diff_matrix: (M, d) matrix of all paired differences (entity-matched if triple_ids &
      slot_entities are provided, plus slot-pair differences) for fitting Phi_bind.
    """
    acts = _to_f64(slot_activations)  # (N, K, d)
    if acts.ndim != 3:
        raise ValueError(f"Expected (N, K, d) tensor, got shape {acts.shape}")
    n_samples, k_slots, dim = acts.shape

    mean_diffs_by_pair: dict[tuple[int, int], np.ndarray] = {}
    paired_rows: list[np.ndarray] = []

    # If rotation triples with entity names are provided, compute exact same-entity diffs
    if triple_ids is not None and slot_entities is not None:
        by_triple: dict[int, list[int]] = {}
        for idx, tid in enumerate(triple_ids):
            by_triple.setdefault(int(tid), []).append(idx)

        entity_pair_accum: dict[tuple[int, int], list[np.ndarray]] = {
            (k, j): [] for k in range(k_slots) for j in range(k_slots) if k != j
        }
        for _, indices in by_triple.items():
            # Map entity -> {slot: activation}
            ent_map: dict[str, dict[int, np.ndarray]] = {}
            for idx in indices:
                for k in range(k_slots):
                    ent = slot_entities[idx][k]
                    ent_map.setdefault(ent, {})[k] = acts[idx, k]
            for _, slot_dict in ent_map.items():
                for k, v_k in slot_dict.items():
                    for j, v_j in slot_dict.items():
                        if k != j:
                            diff = v_j - v_k
                            entity_pair_accum[(k, j)].append(diff)
                            paired_rows.append(diff)

        for pair, vecs in entity_pair_accum.items():
            if vecs:
                mean_diffs_by_pair[pair] = np.mean(np.stack(vecs, axis=0), axis=0)

    # Fallback / fill any missing pairs from sample-level slot differences
    for k in range(k_slots):
        for j in range(k_slots):
            if k == j:
                continue
            if (k, j) not in mean_diffs_by_pair:
                diffs = acts[:, j, :] - acts[:, k, :]
                mean_diffs_by_pair[(k, j)] = diffs.mean(axis=0)
                if not paired_rows:
                    paired_rows.extend(list(diffs))

    diff_matrix = np.stack(paired_rows, axis=0) if paired_rows else np.stack(
        [mean_diffs_by_pair[(k, j)] for k in range(k_slots) for j in range(k_slots) if k != j],
        axis=0,
    )
    return mean_diffs_by_pair, diff_matrix


def merge_binding_diffs_3_and_4(
    means_3: dict[tuple[int, int], Any],
    means_4: dict[tuple[int, int], Any] | None,
) -> dict[tuple[int, int], Any]:
    """Merge 3-slot binding diffs with 4-slot diffs for slot-3 keys (0..2 <-> 3) to support K=4."""
    merged = dict(means_3)
    if means_4 is not None:
        for key, val in means_4.items():
            if key not in merged:
                merged[key] = val
    return merged


def fit_binding_procrustes(
    delta_B_A: Any,
    delta_B_B: Any,
    rank: int | str | None = None,
) -> ProcrustesMapper:
    """Fit Phi_bind on paired empirical binding difference matrices (uncentered Procrustes)."""
    da = _to_f64(delta_B_A)
    db = _to_f64(delta_B_B)
    if da.shape[0] != db.shape[0]:
        raise ValueError(f"Mismatched difference row counts: {da.shape[0]} vs {db.shape[0]}")

    n_rows, d_a = da.shape
    _, d_b = db.shape
    zero_a = np.zeros(d_a, dtype=np.float64)
    zero_b = np.zeros(d_b, dtype=np.float64)

    r_eff = _resolve_rank(d_a, d_b, n_rows, rank)
    if r_eff is None:
        r_mat, scale = _solve_orthogonal_procrustes(da, db)
        return ProcrustesMapper(
            R=r_mat,
            scale=scale,
            mu_a=zero_a,
            mu_b=zero_b,
            P_a=None,
            P_b=None,
            rank=d_a,
            d_a=d_a,
            d_b=d_b,
            method_name="phi_bind",
        )

    p_a = _top_r_basis(da, r_eff)
    p_b = _top_r_basis(db, r_eff)
    r_actual = min(p_a.shape[1], p_b.shape[1])
    p_a = p_a[:, :r_actual]
    p_b = p_b[:, :r_actual]
    r_mat, scale = _project_and_solve_procrustes(da, db, p_a, p_b)
    return ProcrustesMapper(
        R=r_mat,
        scale=scale,
        mu_a=zero_a,
        mu_b=zero_b,
        P_a=p_a,
        P_b=p_b,
        rank=r_actual,
        d_a=d_a,
        d_b=d_b,
        method_name=f"phi_bind_r{r_actual}",
    )


def make_self_swap_mapper(dim: int) -> ProcrustesMapper:
    """Identity mapper representing the same-model Self-Swap upper bound."""
    zero = np.zeros(dim, dtype=np.float64)
    return ProcrustesMapper(
        R=np.eye(dim, dtype=np.float64),
        scale=1.0,
        mu_a=zero,
        mu_b=zero,
        P_a=None,
        P_b=None,
        rank=dim,
        d_a=dim,
        d_b=dim,
        method_name="self_swap",
    )


def fit_shuffled_slot_procrustes(
    mean_diffs_a: dict[tuple[int, int], Any],
    mean_diffs_b: dict[tuple[int, int], Any],
    seed: int = 42,
    rank: int | str | None = None,
) -> ProcrustesMapper:
    """Hard baseline: break slot-pair correspondence via a derangement before fitting Procrustes."""
    pairs = sorted(set(mean_diffs_a.keys()).intersection(mean_diffs_b.keys()))
    if len(pairs) < 2:
        raise ValueError("Need at least 2 slot pairs to construct a shuffled-slot derangement.")
    rng = np.random.default_rng(seed)
    perm = np.arange(len(pairs))
    # Ensure a derangement (no pair maps to itself)
    for _ in range(100):
        rng.shuffle(perm)
        if not np.any(perm == np.arange(len(pairs))):
            break
    else:
        perm = np.roll(np.arange(len(pairs)), 1)

    da = np.stack([_to_f64(mean_diffs_a[p]) for p in pairs], axis=0)
    db = np.stack([_to_f64(mean_diffs_b[pairs[i]]) for i in perm], axis=0)
    mapper = fit_binding_procrustes(da, db, rank=rank)
    mapper.method_name = "shuffled_slot"
    return mapper


def rescale_delta_dict(
    deltas: dict[tuple[int, int], np.ndarray],
    target_mean_norm: float,
) -> dict[tuple[int, int], np.ndarray]:
    """Uniformly rescale a slot-pair delta dict so its mean L2 norm equals target_mean_norm."""
    if not deltas:
        return {}
    cur_norms = [float(np.linalg.norm(v)) for v in deltas.values()]
    cur_mean = float(np.mean(cur_norms))
    if cur_mean <= 1e-12:
        return {k: v.copy() for k, v in deltas.items()}
    factor = float(target_mean_norm) / cur_mean
    return {k: (v * factor).astype(v.dtype, copy=False) for k, v in deltas.items()}


def fit_random_orthogonal_mapper(
    Z_A: Any,
    Z_B: Any,
    scale: float | None = None,
    rank: int | str | None = None,
    seed: int = 42,
) -> ProcrustesMapper:
    """Hard baseline: Haar-distributed random orthogonal matrix via scipy.stats.ortho_group."""
    za = _to_f64(Z_A)
    zb = _to_f64(Z_B)
    n_samples, d_a = za.shape
    _, d_b = zb.shape
    mu_a = za.mean(axis=0)
    mu_b = zb.mean(axis=0)
    za_c = za - mu_a[None, :]
    zb_c = zb - mu_b[None, :]

    r_eff = _resolve_rank(d_a, d_b, n_samples, rank)
    rng = np.random.default_rng(seed)

    if r_eff is None:
        r_mat = _sample_haar_orthogonal(d_a, rng)
        if scale is None:
            na = float(np.linalg.norm(za_c, ord="fro"))
            nb = float(np.linalg.norm(zb_c, ord="fro"))
            scale = (nb / na) if na > 1e-12 else 1.0
        return ProcrustesMapper(
            R=r_mat,
            scale=float(scale),
            mu_a=mu_a,
            mu_b=mu_b,
            P_a=None,
            P_b=None,
            rank=d_a,
            d_a=d_a,
            d_b=d_b,
            method_name="random_orthogonal",
        )

    p_a = _top_r_basis(za_c, r_eff)
    p_b = _top_r_basis(zb_c, r_eff)
    r_actual = min(p_a.shape[1], p_b.shape[1])
    p_a = p_a[:, :r_actual]
    p_b = p_b[:, :r_actual]
    r_mat = _sample_haar_orthogonal(r_actual, rng)
    if scale is None:
        na = _projected_frobenius_norm(za_c, p_a)
        nb = _projected_frobenius_norm(zb_c, p_b)
        scale = (nb / na) if na > 1e-12 else 1.0
    return ProcrustesMapper(
        R=r_mat,
        scale=float(scale),
        mu_a=mu_a,
        mu_b=mu_b,
        P_a=p_a,
        P_b=p_b,
        rank=r_actual,
        d_a=d_a,
        d_b=d_b,
        method_name="random_orthogonal",
    )
