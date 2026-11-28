"""Biological Scaling, Kleiber's Law & Type-II Allometric Regression.

``xenolocus.allometry`` brings Reduced Major Axis (RMA / Standardized Major
Axis) Type-II regression—traditionally confined to R's ``smatr``—into pure
NumPy/SciPy Python for metabolic scaling (:math:`Y = a M^b`), morphometrics,
and size-corrected physiological residual analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class AllometryFit:
    """Power-law biological scaling fit Y = a * M^b with bootstrap CIs."""

    method: str
    exponent_b: float
    ci95_low: float
    ci95_high: float
    coefficient_a: float
    r_squared: float
    null_exponent: float
    p_value_vs_null: float
    residuals: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "exponent_b": round(self.exponent_b, 4),
            "ci95_low": round(self.ci95_low, 4),
            "ci95_high": round(self.ci95_high, 4),
            "coefficient_a": round(self.coefficient_a, 5),
            "r_squared": round(self.r_squared, 4),
            "null_exponent": self.null_exponent,
            "p_value_vs_null": float(self.p_value_vs_null),
        }


def fit_allometric_scaling(
    mass: np.ndarray,
    trait: np.ndarray,
    *,
    method: str = "rma",
    null_exponent: float = 0.75,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> AllometryFit:
    """Fit power-law allometry :math:`Y = a M^b` via Reduced Major Axis (RMA) or OLS.

    Parameters
    ----------
    mass : np.ndarray
        Strictly positive body/organ mass vector.
    trait : np.ndarray
        Strictly positive metabolic rate or morphometric trait vector.
    method : {"rma", "ols"}, default="rma"
        Type-II Reduced Major Axis (handles measurement error in both X and Y) or OLS.
    null_exponent : float, default=0.75
        Theoretical scaling exponent to test against (e.g., 0.75 for Kleiber's
        3/4-power law, 0.667 for Euclidean surface-area scaling, or 1.0 for isometry).
    """
    m = np.asarray(mass, dtype=np.float64)
    y = np.asarray(trait, dtype=np.float64)
    if m.shape != y.shape or m.ndim != 1 or m.size < 5:
        raise BiologicalValidationError("mass and trait must be equal-length 1D arrays (>= 5 observations).")
    if np.any(m <= 0) or np.any(y <= 0):
        raise BiologicalValidationError("mass and trait must be strictly positive for log-log scaling.")
    if method not in ("rma", "ols"):
        raise BiologicalValidationError("method must be 'rma' or 'ols'.")

    lx = np.log10(m)
    ly = np.log10(y)

    def _fit_pair(x_arr: np.ndarray, y_arr: np.ndarray) -> tuple[float, float, float]:
        xc = x_arr - np.mean(x_arr)
        yc = y_arr - np.mean(y_arr)
        cov = float(np.dot(xc, yc))
        vx = max(float(np.dot(xc, xc)), 1e-12)
        vy = max(float(np.dot(yc, yc)), 1e-12)
        r = cov / np.sqrt(vx * vy)
        b_val = (np.sign(cov) * np.sqrt(vy / vx)) if method == "rma" else (cov / vx)
        intercept = float(np.mean(y_arr) - b_val * np.mean(x_arr))
        return float(b_val), intercept, float(r**2)

    b_hat, log_a, r2 = _fit_pair(lx, ly)
    resid = ly - (log_a + b_hat * lx)

    rng = np.random.default_rng(seed)
    boot_b = np.empty(n_bootstrap, dtype=np.float64)
    n = lx.size
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_b[i], _, _ = _fit_pair(lx[idx], ly[idx])

    ci_lo, ci_hi = float(np.percentile(boot_b, 2.5)), float(np.percentile(boot_b, 97.5))
    # Two-sided bootstrap p-value testing H0: b == null_exponent
    centered_boot = boot_b - np.mean(boot_b)
    obs_diff = abs(b_hat - null_exponent)
    p_val = float((np.sum(np.abs(centered_boot) >= obs_diff) + 1.0) / (n_bootstrap + 1.0))

    return AllometryFit(
        method=method,
        exponent_b=b_hat,
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        coefficient_a=float(10.0**log_a),
        r_squared=r2,
        null_exponent=null_exponent,
        p_value_vs_null=p_val,
        residuals=resid,
    )


def simulate_kleiber_dataset(
    *,
    n_species: int = 40,
    true_exponent: float = 0.75,
    noise_sd: float = 0.06,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate multi-order-of-magnitude body mass and metabolic rate observations."""
    rng = np.random.default_rng(seed)
    log_m = rng.uniform(-1.0, 4.0, size=n_species)
    log_y = 0.5 + true_exponent * log_m + rng.normal(0.0, noise_sd, size=n_species)
    return 10.0**log_m, 10.0**log_y


__all__ = [
    "AllometryFit",
    "fit_allometric_scaling",
    "simulate_kleiber_dataset",
]
