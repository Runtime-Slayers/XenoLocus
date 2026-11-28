"""Ecological Functional Trait Hypervolumes & Keystone Species Resilience.

``xenolocus.ecotrait`` brings multidimensional functional ecology and network
keystone stability analysis—historically locked inside R packages—into pure
NumPy/SciPy Python.

Core novel algorithms:
1. **Gaussian Kernel Functional Trait Hypervolumes:** Computes Functional
   Richness (FRic), Functional Dispersion (FDis), and multidimensional
   **Sørensen-Dice / Jaccard Hypervolume Niche Overlap** between ecological
   communities via whitened kernel density Monte Carlo integration.
2. **Spectral & Secondary-Extinction Keystone Resilience Ranking:** Evaluates
   single-species knockouts on an empirical interaction/trophic matrix
   :math:`A \\in \\mathbb{R}^{S \\times S}` by measuring both the spectral
   stability drop and simulated secondary extinction cascades, identifying
   keystone species disproportionately stabilizing the ecosystem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class HypervolumeMetrics:
    """Multidimensional functional trait hypervolume summary for a community."""

    community_id: str
    n_species: int
    n_traits: int
    functional_richness: float
    functional_dispersion: float
    mean_nearest_trait_dist: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "community_id": self.community_id,
            "n_species": self.n_species,
            "n_traits": self.n_traits,
            "functional_richness": round(self.functional_richness, 4),
            "functional_dispersion": round(self.functional_dispersion, 4),
            "mean_nearest_trait_dist": round(self.mean_nearest_trait_dist, 4),
        }


@dataclass(slots=True)
class NicheOverlapResult:
    """Pairwise multidimensional trait hypervolume overlap between two communities."""

    community_a: str
    community_b: str
    sorensen_overlap: float
    jaccard_overlap: float
    centroid_distance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "community_a": self.community_a,
            "community_b": self.community_b,
            "sorensen_overlap": round(self.sorensen_overlap, 4),
            "jaccard_overlap": round(self.jaccard_overlap, 4),
            "centroid_distance": round(self.centroid_distance, 4),
        }


@dataclass(slots=True)
class KeystoneScore:
    """Ecosystem destabilization impact upon removal of a single species."""

    species_id: str
    keystone_index: float
    secondary_extinctions: int
    spectral_radius_drop: float
    interaction_degree: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "species_id": self.species_id,
            "keystone_index": round(self.keystone_index, 4),
            "secondary_extinctions": self.secondary_extinctions,
            "spectral_radius_drop": round(self.spectral_radius_drop, 4),
            "interaction_degree": self.interaction_degree,
        }


def _silverman_bandwidth(X: np.ndarray) -> float:
    n, d = X.shape
    return float((n ** (-1.0 / (d + 4.0))) * 1.06)


def compute_trait_hypervolume(
    trait_matrix: np.ndarray,
    *,
    community_id: str = "community_1",
    n_mc_samples: int = 2500,
    seed: int = 42,
) -> HypervolumeMetrics:
    """Compute functional richness (FRic) and dispersion (FDis) in standardized trait space.

    Parameters
    ----------
    trait_matrix : np.ndarray
        2D array of shape ``(n_species, n_traits)`` with finite trait values.
    community_id : str, default="community_1"
        Community identifier.
    n_mc_samples : int, default=2500
        Monte Carlo integration points for kernel hypervolume estimation.
    seed : int, default=42
        RNG seed for deterministic Monte Carlo volume estimation.
    """
    X = np.asarray(trait_matrix, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1 or not np.all(np.isfinite(X)):
        raise BiologicalValidationError("trait_matrix must be a finite 2D array with >= 3 species and >= 1 trait.")

    n, d = X.shape
    centroid = np.mean(X, axis=0)
    dists_to_c = np.linalg.norm(X - centroid, axis=1)
    fdis = float(np.mean(dists_to_c))

    # Mean nearest-neighbor trait distance
    sq = np.sum(X**2, axis=1)
    pdist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0))
    np.fill_diagonal(pdist, np.inf)
    mean_nn = float(np.mean(np.min(pdist, axis=1)))

    # Monte Carlo Gaussian-kernel hypervolume inside padded bounding box
    bw = max(_silverman_bandwidth(X) * float(np.mean(np.std(X, axis=0))), 0.15)
    lo = np.min(X, axis=0) - 2.0 * bw
    hi = np.max(X, axis=0) + 2.0 * bw
    box_vol = float(np.prod(np.maximum(hi - lo, 1e-6)))

    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, size=(n_mc_samples, d))
    # Evaluate min squared distance from each Monte Carlo sample to observed species
    min_d2 = np.min(
        np.sum((pts[:, None, :] - X[None, :, :]) ** 2, axis=2),
        axis=1,
    )
    # Point lies inside the 95% kernel hypervolume if within 2*bw of at least one species
    inside_frac = float(np.mean(min_d2 <= (2.0 * bw) ** 2))
    fric = box_vol * inside_frac

    return HypervolumeMetrics(
        community_id=community_id,
        n_species=n,
        n_traits=d,
        functional_richness=fric,
        functional_dispersion=fdis,
        mean_nearest_trait_dist=mean_nn,
    )


def compute_niche_overlap(
    traits_a: np.ndarray,
    traits_b: np.ndarray,
    *,
    community_a: str = "Community_A",
    community_b: str = "Community_B",
    n_mc_samples: int = 3000,
    seed: int = 42,
) -> NicheOverlapResult:
    """Compute multidimensional Sørensen-Dice and Jaccard functional niche overlap."""
    Xa = np.asarray(traits_a, dtype=np.float64)
    Xb = np.asarray(traits_b, dtype=np.float64)
    if Xa.ndim != 2 or Xb.ndim != 2 or Xa.shape[1] != Xb.shape[1]:
        raise BiologicalValidationError("traits_a and traits_b must be 2D arrays with the same number of traits.")

    both = np.vstack([Xa, Xb])
    d = both.shape[1]
    bw = max(_silverman_bandwidth(both) * float(np.mean(np.std(both, axis=0))), 0.15)
    lo = np.min(both, axis=0) - 2.0 * bw
    hi = np.max(both, axis=0) + 2.0 * bw

    rng = np.random.default_rng(seed)
    pts = rng.uniform(lo, hi, size=(n_mc_samples, d))

    in_a = np.min(np.sum((pts[:, None, :] - Xa[None, :, :]) ** 2, axis=2), axis=1) <= (2.0 * bw) ** 2
    in_b = np.min(np.sum((pts[:, None, :] - Xb[None, :, :]) ** 2, axis=2), axis=1) <= (2.0 * bw) ** 2

    vol_a = int(np.sum(in_a))
    vol_b = int(np.sum(in_b))
    inter = int(np.sum(in_a & in_b))
    union = int(np.sum(in_a | in_b))

    sorensen = (2.0 * inter / (vol_a + vol_b)) if (vol_a + vol_b) > 0 else 0.0
    jaccard = (inter / union) if union > 0 else 0.0
    c_dist = float(np.linalg.norm(np.mean(Xa, axis=0) - np.mean(Xb, axis=0)))

    return NicheOverlapResult(
        community_a=community_a,
        community_b=community_b,
        sorensen_overlap=float(sorensen),
        jaccard_overlap=float(jaccard),
        centroid_distance=c_dist,
    )


def rank_keystone_resilience(
    interaction_matrix: np.ndarray,
    *,
    species_names: list[str] | None = None,
) -> list[KeystoneScore]:
    """Rank keystone species by spectral stability drop and secondary extinction cascade.

    Parameters
    ----------
    interaction_matrix : np.ndarray
        Square ``(S, S)`` non-negative adjacency/support matrix where entry
        ``A[i, j] > 0`` indicates that species ``j`` depends on (feeds on or
        is facilitated by) species ``i``. Basal species have zero in-degree
        (column sum == 0).
    species_names : list[str] | None, optional
        Species labels of length ``S``.

    Returns
    -------
    list[KeystoneScore]
        Species ranked from highest to lowest composite keystone index.
    """
    A = np.asarray(interaction_matrix, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 3:
        raise BiologicalValidationError("interaction_matrix must be a square (S x S) matrix with S >= 3.")
    S = A.shape[0]
    names = [f"Sp_{i + 1}" for i in range(S)] if species_names is None else list(species_names)
    if len(names) != S:
        raise BiologicalValidationError("species_names length must match interaction_matrix dimension.")

    # Baseline spectral radius of symmetric interaction backbone
    sym_A = 0.5 * (np.abs(A) + np.abs(A.T))
    base_spec = float(np.max(np.abs(np.linalg.eigvalsh(sym_A))))
    basal_mask = np.sum(A > 0, axis=0) == 0

    results: list[KeystoneScore] = []
    for k in range(S):
        alive = np.ones(S, dtype=bool)
        alive[k] = False
        # Propagate secondary extinctions: any non-basal species losing all support resources goes extinct
        changed = True
        sec_ext = 0
        while changed:
            changed = False
            for j in range(S):
                if alive[j] and not basal_mask[j]:
                    if not np.any((A[:, j] > 0) & alive):
                        alive[j] = False
                        sec_ext += 1
                        changed = True

        sub_sym = sym_A[np.ix_(alive, alive)]
        new_spec = float(np.max(np.abs(np.linalg.eigvalsh(sub_sym)))) if sub_sym.size > 0 else 0.0
        spec_drop = max(0.0, (base_spec - new_spec) / max(base_spec, 1e-12))
        deg = int(np.sum((A[k, :] > 0) | (A[:, k] > 0)))
        keystone_idx = 0.60 * (sec_ext / max(1, S - 1)) + 0.40 * spec_drop

        results.append(
            KeystoneScore(
                species_id=names[k],
                keystone_index=float(keystone_idx),
                secondary_extinctions=sec_ext,
                spectral_radius_drop=float(spec_drop),
                interaction_degree=deg,
            )
        )

    results.sort(key=lambda r: (-r.keystone_index, -r.secondary_extinctions))
    return results


def simulate_ecological_communities(
    *,
    n_species: int = 12,
    n_traits: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str]:
    """Simulate two ecological trait communities and a trophic web with a planted keystone hub.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str]
        ``(traits_comm_a, traits_comm_b, trophic_matrix, species_names, true_keystone_id)``.
    """
    rng = np.random.default_rng(seed)
    traits_a = rng.normal(loc=0.0, scale=1.0, size=(n_species, n_traits))
    traits_b = rng.normal(loc=2.5, scale=1.0, size=(n_species, n_traits))

    names = [f"Species_{i + 1:02d}" for i in range(n_species)]
    A = np.zeros((n_species, n_species), dtype=np.float64)
    # Species_01 is a basal keystone primary producer supporting half the web exclusively
    for j in range(2, n_species // 2 + 2):
        A[0, j] = 1.0
    # Species_02 is a secondary basal producer supporting remaining consumers with redundancy
    for j in range(n_species // 2 + 2, n_species):
        A[1, j] = 1.0
        A[j - 1, j] = 0.5
    return traits_a, traits_b, A, names, names[0]


def to_dataframe(scores: list[KeystoneScore]) -> pd.DataFrame:
    """Convert :class:`KeystoneScore` rankings to a Pandas DataFrame."""
    return pd.DataFrame([s.to_dict() for s in scores])


__all__ = [
    "HypervolumeMetrics",
    "NicheOverlapResult",
    "KeystoneScore",
    "compute_trait_hypervolume",
    "compute_niche_overlap",
    "rank_keystone_resilience",
    "simulate_ecological_communities",
    "to_dataframe",
]
