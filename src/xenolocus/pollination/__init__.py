"""Plant-Pollinator Bipartite Mutualistic Network Nestedness & Co-Extinction.

``xenolocus.pollination`` brings bipartite ecological network metrics—
previously confined to R's ``bipartite`` package—into pure NumPy/SciPy Python:
exact **NODF nestedness** (Almeida-Neto et al.), **Blüthgen's network-level
specialization** (:math:`H_2'`), connectance, and **pollinator-loss
co-extinction robustness**.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class BipartiteNetworkMetrics:
    """Structural and resilience metrics of a bipartite mutualistic interaction matrix."""

    n_plants: int
    n_pollinators: int
    connectance: float
    nodf_nestedness: float  # 0 to 100
    h2_specialization: float  # 0 (generalist) to 1 (specialist)
    coextinction_robustness: float  # Area under secondary extinction curve in [0, 1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_plants": self.n_plants,
            "n_pollinators": self.n_pollinators,
            "connectance": round(self.connectance, 4),
            "nodf_nestedness": round(self.nodf_nestedness, 2),
            "h2_specialization": round(self.h2_specialization, 4),
            "coextinction_robustness": round(self.coextinction_robustness, 4),
        }


def compute_nodf(interaction_matrix: np.ndarray) -> float:
    """Compute exact NODF (Nestedness metric based on Overlap and Decreasing Fill) in [0, 100]."""
    M = (np.asarray(interaction_matrix, dtype=np.float64) > 0).astype(np.int32)
    if M.ndim != 2 or M.shape[0] < 2 or M.shape[1] < 2:
        raise BiologicalValidationError("interaction_matrix must be 2D with shape >= (2, 2).")

    # Sort rows and columns by decreasing marginal degree
    row_deg = np.sum(M, axis=1)
    col_deg = np.sum(M, axis=0)
    M = M[np.argsort(-row_deg), :][:, np.argsort(-col_deg)]

    def _axis_nodf(mat: np.ndarray) -> tuple[float, int]:
        k = mat.shape[0]
        degs = np.sum(mat, axis=1)
        total = 0.0
        pairs = k * (k - 1) // 2
        for i in range(k):
            for j in range(i + 1, k):
                if degs[j] > 0 and degs[i] > degs[j]:
                    overlap = float(np.sum((mat[i] > 0) & (mat[j] > 0)))
                    total += 100.0 * (overlap / float(degs[j]))
        return total, pairs

    r_sum, r_pairs = _axis_nodf(M)
    c_sum, c_pairs = _axis_nodf(M.T)
    return float((r_sum + c_sum) / max(1, r_pairs + c_pairs))


def compute_h2_specialization(interaction_matrix: np.ndarray) -> float:
    """Compute Blüthgen's standardized network-level specialization index :math:`H_2'` in [0, 1]."""
    A = np.asarray(interaction_matrix, dtype=np.float64)
    if A.ndim != 2 or np.any(A < 0) or float(np.sum(A)) <= 0.0:
        raise BiologicalValidationError("interaction_matrix must be non-negative with positive sum.")

    total = float(np.sum(A))
    P = A / total
    p_nz = P[P > 1e-15]
    H2 = float(-np.sum(p_nz * np.log(p_nz)))

    # Maximum entropy under fixed marginals = independence outer product
    r_marg = np.sum(P, axis=1, keepdims=True)
    c_marg = np.sum(P, axis=0, keepdims=True)
    P_ind = r_marg @ c_marg
    p_ind_nz = P_ind[P_ind > 1e-15]
    H2_max = float(-np.sum(p_ind_nz * np.log(p_ind_nz)))

    # Lower bound H2_min via greedy marginal matching (northwest-corner transport)
    r_rem = r_marg.ravel().copy()
    c_rem = c_marg.ravel().copy()
    P_min = np.zeros_like(P)
    i = j = 0
    while i < r_rem.size and j < c_rem.size:
        alloc = min(r_rem[i], c_rem[j])
        P_min[i, j] = alloc
        r_rem[i] -= alloc
        c_rem[j] -= alloc
        if r_rem[i] <= 1e-12:
            i += 1
        if c_rem[j] <= 1e-12:
            j += 1
    p_min_nz = P_min[P_min > 1e-15]
    H2_min = float(-np.sum(p_min_nz * np.log(p_min_nz)))

    denom = max(H2_max - H2_min, 1e-12)
    return float(np.clip((H2_max - H2) / denom, 0.0, 1.0))


def analyze_pollination_network(
    interaction_matrix: np.ndarray,
    *,
    n_extinction_trials: int = 80,
    seed: int = 42,
) -> BipartiteNetworkMetrics:
    """Analyze nestedness, specialization, and pollinator-loss co-extinction robustness."""
    A = np.asarray(interaction_matrix, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] < 2 or A.shape[1] < 2:
        raise BiologicalValidationError("interaction_matrix must be 2D with shape >= (2, 2).")

    n_plants, n_poll = A.shape
    bin_A = (A > 0).astype(np.int32)
    connectance = float(np.mean(bin_A))
    nodf = compute_nodf(A)
    h2 = compute_h2_specialization(A)

    # Random pollinator-removal co-extinction curve (area R in [0, 1])
    rng = np.random.default_rng(seed)
    areas = np.empty(n_extinction_trials, dtype=np.float64)
    for tr in range(n_extinction_trials):
        order = rng.permutation(n_poll)
        alive_poll = np.ones(n_poll, dtype=bool)
        surv = [1.0]
        for idx in order:
            alive_poll[idx] = False
            plants_alive = np.sum(bin_A[:, alive_poll], axis=1) > 0
            surv.append(float(np.mean(plants_alive)))
        x = np.linspace(0.0, 1.0, len(surv))
        y = np.array(surv, dtype=np.float64)
        areas[tr] = float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))

    return BipartiteNetworkMetrics(
        n_plants=n_plants,
        n_pollinators=n_poll,
        connectance=connectance,
        nodf_nestedness=nodf,
        h2_specialization=h2,
        coextinction_robustness=float(np.mean(areas)),
    )


def simulate_pollination_web(
    *,
    n_plants: int = 10,
    n_pollinators: int = 12,
    nested: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Simulate a nested (generalist-core) or compartmentalized specialist pollination web."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n_plants, n_pollinators), dtype=np.float64)
    if nested:
        for i in range(n_plants):
            for j in range(n_pollinators):
                # Upper-left triangular fill creates strong NODF nestedness
                if (i / n_plants) + (j / n_pollinators) <= 1.05:
                    A[i, j] = float(rng.integers(2, 15))
    else:
        # Block-diagonal specialist modules
        n_mod = min(4, n_plants // 2, n_pollinators // 2)
        for i in range(n_plants):
            mod = i % n_mod
            for j in range(n_pollinators):
                if j % n_mod == mod:
                    A[i, j] = float(rng.integers(5, 20))
    return A


__all__ = [
    "BipartiteNetworkMetrics",
    "compute_nodf",
    "compute_h2_specialization",
    "analyze_pollination_network",
    "simulate_pollination_web",
]
