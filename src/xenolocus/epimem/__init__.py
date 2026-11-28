"""Transgenerational Epigenetic Inheritance & Methylation-Drift Entropy.

``xenolocus.epimem`` quantifies epiallele disorder (Shannon epipolymorphism
from binary methylated/unmethylated site patterns across cells/reads) and fits
generational epigenetic memory half-life (:math:`\\tau_{1/2}`) as induced
epigenetic states decay back toward baseline across cell divisions or
organismal generations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class EpigeneticMemoryReport:
    """Epiallele disorder and transgenerational epigenetic memory decay metrics."""

    initial_epipolymorphism: float
    final_epipolymorphism: float
    memory_decay_rate: float
    memory_half_life_generations: float
    r_squared: float
    generation_disorder_curve: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_epipolymorphism": round(self.initial_epipolymorphism, 4),
            "final_epipolymorphism": round(self.final_epipolymorphism, 4),
            "memory_decay_rate": round(self.memory_decay_rate, 4),
            "memory_half_life_generations": round(self.memory_half_life_generations, 3),
            "r_squared": round(self.r_squared, 4),
            "generation_disorder_curve": [round(x, 4) for x in self.generation_disorder_curve],
        }


def compute_epipolymorphism(methylation_matrix: np.ndarray) -> tuple[float, float]:
    """Compute Simpson epipolymorphism and normalized Shannon epiallele entropy.

    Parameters
    ----------
    methylation_matrix : np.ndarray
        Binary ``(n_cells, n_loci)`` matrix (0 = unmethylated, 1 = methylated)
        representing joint epiallele patterns across a locus quartet or window.

    Returns
    -------
    tuple[float, float]
        ``(epipolymorphism, normalized_shannon_entropy)`` both in ``[0, 1]``.
    """
    M = np.asarray(methylation_matrix, dtype=np.int8)
    if M.ndim != 2 or M.shape[0] < 2 or M.shape[1] < 1:
        raise BiologicalValidationError("methylation_matrix must be 2D with >= 2 cells and >= 1 locus.")
    if not np.all((M == 0) | (M == 1)):
        raise BiologicalValidationError("methylation_matrix entries must be binary (0 or 1).")

    # Encode each row as a bitstring tuple and compute pattern frequencies
    _, counts = np.unique(M, axis=0, return_counts=True)
    probs = counts / float(M.shape[0])
    epipoly = float(1.0 - np.sum(probs**2))
    entropy = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
    max_ent = float(min(M.shape[1], np.log2(M.shape[0])))
    norm_ent = entropy / max(max_ent, 1e-12)
    return epipoly, float(np.clip(norm_ent, 0.0, 1.0))


def fit_epigenetic_memory_decay(
    generations: np.ndarray,
    generation_matrices: list[np.ndarray],
) -> EpigeneticMemoryReport:
    """Estimate transgenerational epigenetic memory half-life from longitudinal methylation matrices."""
    gens = np.asarray(generations, dtype=np.float64)
    if gens.ndim != 1 or gens.size != len(generation_matrices) or gens.size < 4:
        raise BiologicalValidationError("Provide >= 4 generations matching generation_matrices length.")

    # Track mean methylation fidelity (distance from 0.5 equilibrium) & epipolymorphism
    epipolys: list[float] = []
    fidelity = np.empty(gens.size, dtype=np.float64)
    for i, mat in enumerate(generation_matrices):
        ep, _ = compute_epipolymorphism(mat)
        epipolys.append(ep)
        fidelity[i] = float(np.mean(mat))

    def _exp_decay(g: np.ndarray, a: float, k: float, b: float) -> np.ndarray:
        return b + a * np.exp(-k * g)

    p0 = [max(0.05, float(fidelity[0] - fidelity[-1])), 0.25, float(fidelity[-1])]
    bounds = ([0.0, 1e-4, 0.0], [1.0, 5.0, 1.0])
    popt, _ = curve_fit(_exp_decay, gens, fidelity, p0=p0, bounds=bounds, maxfev=6000)
    a_hat, k_hat, b_hat = [float(x) for x in popt]

    pred = _exp_decay(gens, a_hat, k_hat, b_hat)
    ss_res = float(np.sum((fidelity - pred) ** 2))
    ss_tot = max(float(np.sum((fidelity - np.mean(fidelity)) ** 2)), 1e-12)
    r2 = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))
    half_life = float(np.log(2.0) / k_hat)

    return EpigeneticMemoryReport(
        initial_epipolymorphism=epipolys[0],
        final_epipolymorphism=epipolys[-1],
        memory_decay_rate=k_hat,
        memory_half_life_generations=half_life,
        r_squared=r2,
        generation_disorder_curve=epipolys,
    )


def simulate_epigenetic_inheritance(
    *,
    n_generations: int = 10,
    n_cells: int = 80,
    n_loci: int = 4,
    true_half_life: float = 3.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Simulate a stress-induced methylated state decaying toward 0.20 baseline over generations."""
    rng = np.random.default_rng(seed)
    gens = np.arange(n_generations, dtype=np.float64)
    k = np.log(2.0) / true_half_life
    mats: list[np.ndarray] = []
    for g in gens:
        p_meth = 0.20 + 0.75 * np.exp(-k * g)
        mats.append((rng.random((n_cells, n_loci)) < p_meth).astype(np.int8))
    return gens, mats


__all__ = [
    "EpigeneticMemoryReport",
    "compute_epipolymorphism",
    "fit_epigenetic_memory_decay",
    "simulate_epigenetic_inheritance",
]
