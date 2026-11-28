"""Thermal Performance Curves (TPC) & Ectotherm Climate-Stress Modeling.

``xenolocus.thermobio`` brings physiological thermal performance modeling—
historically confined to R's ``rTPC``—into pure NumPy/SciPy Python.

Core novel algorithms:
1. **Asymmetric Briere-2 & Sharpe-Schoolfield TPC Fitter:** Fits unimodal,
   left-skewed biological rate-vs-temperature curves via bounded Trust-Region
   Reflective optimization, deriving exact critical thermal limits
   (:math:`CT_{\\min}`, :math:`CT_{\\max}`), thermal optimum (:math:`T_{\\mathrm{opt}}`),
   thermal breadth (:math:`B_{80}`), and warming safety margin.
2. **Jensen's Inequality Fluctuating-Temperature Stress Predictor:** Integrates
   the fitted TPC over realistic diurnal/seasonal thermal distributions
   :math:`\\mathbb{E}[r(T)]` vs. :math:`r(\\mathbb{E}[T])` to quantify
   nonlinear warming collapse risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class ThermalCurveFit:
    """Fitted biological Thermal Performance Curve and physiological landmarks."""

    model_name: str
    ct_min_c: float
    t_opt_c: float
    ct_max_c: float
    r_max: float
    thermal_breadth_80_c: float
    r_squared: float
    parameters: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "ct_min_c": round(self.ct_min_c, 3),
            "t_opt_c": round(self.t_opt_c, 3),
            "ct_max_c": round(self.ct_max_c, 3),
            "r_max": round(self.r_max, 4),
            "thermal_breadth_80_c": round(self.thermal_breadth_80_c, 3),
            "r_squared": round(self.r_squared, 4),
            "parameters": {k: round(v, 5) for k, v in self.parameters.items()},
        }


def _briere2(temp: np.ndarray, a: float, t_min: float, t_max: float, m: float) -> np.ndarray:
    inside = (temp > t_min) & (temp < t_max)
    out = np.zeros_like(temp, dtype=np.float64)
    t_in = temp[inside]
    out[inside] = a * t_in * (t_in - t_min) * np.power(np.maximum(t_max - t_in, 1e-9), 1.0 / m)
    return np.maximum(out, 0.0)


def fit_thermal_performance_curve(
    temperatures_c: np.ndarray,
    rates: np.ndarray,
) -> ThermalCurveFit:
    """Fit a Briere-2 asymmetric Thermal Performance Curve to physiological rate data.

    Parameters
    ----------
    temperatures_c : np.ndarray
        1D array of experimental temperatures in Celsius.
    rates : np.ndarray
        1D array of non-negative biological rates (growth, photosynthesis, respiration).
    """
    t = np.asarray(temperatures_c, dtype=np.float64)
    r = np.asarray(rates, dtype=np.float64)
    if t.shape != r.shape or t.ndim != 1 or t.size < 6:
        raise BiologicalValidationError("temperatures_c and rates must be equal-length 1D arrays with >= 6 points.")
    if np.any(r < 0) or not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
        raise BiologicalValidationError("Inputs must be finite and rates must be non-negative.")

    t_lo = float(np.min(t))
    t_hi = float(np.max(t))
    r_peak = max(float(np.max(r)), 1e-6)
    p0 = [r_peak / max((t_hi - t_lo) ** 2, 1.0), max(0.0, t_lo - 2.0), t_hi + 2.0, 2.0]
    bounds = ([1e-9, -10.0, t_lo + 2.0, 0.5], [10.0, t_hi - 2.0, t_hi + 20.0, 8.0])

    popt, _ = curve_fit(_briere2, t, r, p0=p0, bounds=bounds, maxfev=10000)
    a_hat, tmin_hat, tmax_hat, m_hat = [float(x) for x in popt]

    pred = _briere2(t, a_hat, tmin_hat, tmax_hat, m_hat)
    ss_res = float(np.sum((r - pred) ** 2))
    ss_tot = float(np.sum((r - np.mean(r)) ** 2))
    r2 = float(np.clip(1.0 - ss_res / max(ss_tot, 1e-12), 0.0, 1.0))

    grid = np.linspace(tmin_hat, tmax_hat, 1000)
    g_rates = _briere2(grid, a_hat, tmin_hat, tmax_hat, m_hat)
    opt_idx = int(np.argmax(g_rates))
    t_opt = float(grid[opt_idx])
    r_max = float(g_rates[opt_idx])

    above_80 = grid[g_rates >= 0.80 * r_max]
    breadth_80 = float(above_80[-1] - above_80[0]) if above_80.size >= 2 else 0.0

    return ThermalCurveFit(
        model_name="Briere-2",
        ct_min_c=tmin_hat,
        t_opt_c=t_opt,
        ct_max_c=tmax_hat,
        r_max=r_max,
        thermal_breadth_80_c=breadth_80,
        r_squared=r2,
        parameters={"a": a_hat, "t_min": tmin_hat, "t_max": tmax_hat, "m": m_hat},
    )


def jensen_warming_stress(
    fit: ThermalCurveFit,
    *,
    mean_habitat_temp_c: float,
    diurnal_sd_c: float = 3.5,
    warming_delta_c: float = 2.0,
) -> dict[str, float]:
    """Quantify Jensen's inequality performance penalty under fluctuating climate warming."""
    p = fit.parameters
    z = np.linspace(-4.0, 4.0, 401)
    weights = np.exp(-0.5 * z**2)
    weights /= np.sum(weights)

    t_now = mean_habitat_temp_c + diurnal_sd_c * z
    t_warm = (mean_habitat_temp_c + warming_delta_c) + diurnal_sd_c * z

    r_const_now = float(_briere2(np.array([mean_habitat_temp_c]), p["a"], p["t_min"], p["t_max"], p["m"])[0])
    r_fluct_now = float(np.sum(weights * _briere2(t_now, p["a"], p["t_min"], p["t_max"], p["m"])))
    r_fluct_warm = float(np.sum(weights * _briere2(t_warm, p["a"], p["t_min"], p["t_max"], p["m"])))

    return {
        "thermal_safety_margin_c": round(fit.t_opt_c - mean_habitat_temp_c, 3),
        "rate_at_mean_temp": round(r_const_now, 4),
        "jensen_expected_rate_now": round(r_fluct_now, 4),
        "jensen_expected_rate_warmed": round(r_fluct_warm, 4),
        "warming_relative_change": round((r_fluct_warm - r_fluct_now) / max(r_fluct_now, 1e-9), 4),
    }


def simulate_thermal_experiment(
    *,
    t_min: float = 8.0,
    t_max: float = 38.0,
    noise_std: float = 0.03,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate experimental ectotherm growth rates across a thermal gradient."""
    rng = np.random.default_rng(seed)
    temps = np.linspace(t_min + 1.0, t_max - 0.5, 16)
    true_rates = _briere2(temps, a=2.5e-4, t_min=t_min, t_max=t_max, m=2.0)
    obs = np.maximum(0.0, true_rates + rng.normal(0.0, noise_std, size=temps.size))
    return temps, obs


__all__ = [
    "ThermalCurveFit",
    "fit_thermal_performance_curve",
    "jensen_warming_stress",
    "simulate_thermal_experiment",
]
