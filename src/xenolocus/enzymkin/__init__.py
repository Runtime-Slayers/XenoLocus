"""Allosteric & Substrate-Inhibition Enzyme Kinetics Model Selection.

``xenolocus.enzymkin`` automates real-time enzymology initial-velocity assay
analysis via bounded nonlinear least squares and small-sample **AICc** model
selection across three mechanistic regimes:
1. **Michaelis-Menten** (:math:`v = V_{\\max} S / (K_m + S)`),
2. **Hill Allosteric Cooperativity** (:math:`v = V_{\\max} S^n / (K_{0.5}^n + S^n)`),
3. **Substrate Inhibition** (:math:`v = V_{\\max} S / (K_m + S + S^2 / K_i)`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class EnzymeKineticsSelection:
    """AICc-selected enzyme mechanism and fitted kinetic constants."""

    best_model: str
    aicc_scores: dict[str, float]
    parameters: dict[str, float]
    r_squared: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_model": self.best_model,
            "aicc_scores": {k: round(v, 3) for k, v in self.aicc_scores.items()},
            "parameters": {k: round(v, 5) for k, v in self.parameters.items()},
            "r_squared": round(self.r_squared, 4),
        }


def _mm(s: np.ndarray, vmax: float, km: float) -> np.ndarray:
    return (vmax * s) / (km + s)


def _hill(s: np.ndarray, vmax: float, k50: float, n_h: float) -> np.ndarray:
    sn = np.power(np.maximum(s, 1e-12), n_h)
    return (vmax * sn) / (np.power(k50, n_h) + sn)


def _sub_inhib(s: np.ndarray, vmax: float, km: float, ki: float) -> np.ndarray:
    return (vmax * s) / (km + s + (s**2) / ki)


def _aicc(n: int, k_params: int, rss: float) -> float:
    rss_safe = max(rss, 1e-15)
    aic = n * np.log(rss_safe / n) + 2.0 * k_params
    denom = max(n - k_params - 1, 1)
    return float(aic + (2.0 * k_params * (k_params + 1.0)) / denom)


def select_enzyme_kinetics_model(
    substrate_conc: np.ndarray,
    initial_velocity: np.ndarray,
) -> EnzymeKineticsSelection:
    """Fit Michaelis-Menten, Hill, and Substrate-Inhibition models and select via AICc."""
    s = np.asarray(substrate_conc, dtype=np.float64)
    v = np.asarray(initial_velocity, dtype=np.float64)
    if s.shape != v.shape or s.ndim != 1 or s.size < 7:
        raise BiologicalValidationError("substrate_conc and initial_velocity must be equal-length 1D arrays (>= 7 points).")
    if np.any(s < 0) or np.any(v < 0):
        raise BiologicalValidationError("Concentrations and velocities must be non-negative.")

    n = s.size
    v_peak = max(float(np.max(v)), 1e-6)
    s_med = max(float(np.median(s[s > 0])) if np.any(s > 0) else 1.0, 1e-6)
    s_max = max(float(np.max(s)), 1.0)
    ss_tot = max(float(np.sum((v - np.mean(v)) ** 2)), 1e-12)

    candidates: dict[str, tuple[float, dict[str, float], float]] = {}

    # 1. Michaelis-Menten (k=2)
    p_mm, _ = curve_fit(_mm, s, v, p0=[v_peak, s_med], bounds=([1e-6, 1e-6], [v_peak * 5, s_max * 10]), maxfev=6000)
    rss_mm = float(np.sum((v - _mm(s, *p_mm)) ** 2))
    candidates["michaelis_menten"] = (
        _aicc(n, 3, rss_mm),
        {"Vmax": float(p_mm[0]), "Km": float(p_mm[1])},
        1.0 - rss_mm / ss_tot,
    )

    # 2. Hill cooperativity (k=3)
    p_h, _ = curve_fit(
        _hill, s, v, p0=[v_peak, s_med, 1.5], bounds=([1e-6, 1e-6, 0.3], [v_peak * 5, s_max * 10, 6.0]), maxfev=8000
    )
    rss_h = float(np.sum((v - _hill(s, *p_h)) ** 2))
    candidates["hill_allosteric"] = (
        _aicc(n, 4, rss_h),
        {"Vmax": float(p_h[0]), "K0.5": float(p_h[1]), "n_Hill": float(p_h[2])},
        1.0 - rss_h / ss_tot,
    )

    # 3. Substrate inhibition (k=3)
    # Constrain Ki <= 5 * s_max so degenerate Ki -> inf doesn't mimic pure Michaelis-Menten
    p_si, _ = curve_fit(
        _sub_inhib,
        s,
        v,
        p0=[v_peak * 1.3, s_med, min(s_max, s_max * 0.5)],
        bounds=([1e-6, 1e-6, 1e-4], [v_peak * 10, s_max * 10, s_max * 5.0]),
        maxfev=8000,
    )
    rss_si = float(np.sum((v - _sub_inhib(s, *p_si)) ** 2))
    candidates["substrate_inhibition"] = (
        _aicc(n, 4, rss_si),
        {"Vmax": float(p_si[0]), "Km": float(p_si[1]), "Ki": float(p_si[2])},
        1.0 - rss_si / ss_tot,
    )

    best_name = min(candidates, key=lambda k: candidates[k][0])
    return EnzymeKineticsSelection(
        best_model=best_name,
        aicc_scores={k: val[0] for k, val in candidates.items()},
        parameters=candidates[best_name][1],
        r_squared=float(np.clip(candidates[best_name][2], 0.0, 1.0)),
    )


def simulate_enzyme_assay(
    mechanism: str = "substrate_inhibition",
    *,
    noise_std: float = 0.015,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate an enzyme initial-velocity assay under MM, Hill, or substrate inhibition."""
    rng = np.random.default_rng(seed)
    s = np.geomspace(0.05, 40.0, 16)
    if mechanism == "michaelis_menten":
        v = _mm(s, vmax=1.0, km=2.0)
    elif mechanism == "hill_allosteric":
        v = _hill(s, vmax=1.0, k50=3.5, n_h=2.8)
    elif mechanism == "substrate_inhibition":
        v = _sub_inhib(s, vmax=1.4, km=1.5, ki=8.0)
    else:
        raise BiologicalValidationError(f"Unknown mechanism {mechanism!r}.")
    return s, np.maximum(0.0, v + rng.normal(0.0, noise_std, size=s.size))


__all__ = [
    "EnzymeKineticsSelection",
    "select_enzyme_kinetics_model",
    "simulate_enzyme_assay",
]
