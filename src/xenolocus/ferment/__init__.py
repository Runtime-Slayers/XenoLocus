"""Bioreactor Microbial Growth Kinetics & Automated Diauxic Shift Detection.

``xenolocus.ferment`` analyzes real-time bioreactor and microplate OD/biomass
time-series to extract lag-phase duration (:math:`\\lambda`), maximum specific
growth rate (:math:`\\mu_{\\max}`), doubling time (:math:`t_d`), carrying
capacity (:math:`K`), and—critically—automated **diauxic shift (substrate-
switch) breakpoint detection** from bimodal specific-growth-rate derivatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class GrowthKineticsResult:
    """Extracted bioreactor growth parameters and diauxic shift diagnostics."""

    mu_max_per_hour: float
    doubling_time_hours: float
    lag_phase_hours: float
    carrying_capacity: float
    diauxic_shift_detected: bool
    diauxic_shift_time_hours: float | None
    phase_growth_rates: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mu_max_per_hour": round(self.mu_max_per_hour, 4),
            "doubling_time_hours": round(self.doubling_time_hours, 4),
            "lag_phase_hours": round(self.lag_phase_hours, 4),
            "carrying_capacity": round(self.carrying_capacity, 4),
            "diauxic_shift_detected": self.diauxic_shift_detected,
            "diauxic_shift_time_hours": (
                round(self.diauxic_shift_time_hours, 3) if self.diauxic_shift_time_hours is not None else None
            ),
            "phase_growth_rates": [round(x, 4) for x in self.phase_growth_rates],
        }


def analyze_growth_curve(
    times_hours: np.ndarray,
    biomass: np.ndarray,
    *,
    smooth_window: int = 5,
) -> GrowthKineticsResult:
    """Extract growth kinetics and detect diauxic substrate-switch pauses in real time."""
    t = np.asarray(times_hours, dtype=np.float64)
    y = np.asarray(biomass, dtype=np.float64)
    if t.shape != y.shape or t.ndim != 1 or t.size < 10:
        raise BiologicalValidationError("times_hours and biomass must be equal-length 1D arrays (>= 10 points).")
    if np.any(np.diff(t) <= 0) or np.any(y <= 0):
        raise BiologicalValidationError("times_hours must be strictly increasing and biomass strictly positive.")

    w = max(3, min(int(smooth_window), t.size // 3) | 1)
    log_y = np.log(y)
    kernel = np.ones(w, dtype=np.float64) / float(w)
    log_smooth = np.convolve(np.pad(log_y, w // 2, mode="edge"), kernel, mode="valid")[: t.size]
    mu = np.gradient(log_smooth, t)

    mu_idx = int(np.argmax(mu))
    mu_max = max(float(mu[mu_idx]), 1e-6)
    doubling = float(np.log(2.0) / mu_max)

    # Tangent intersection with initial log biomass estimates lag phase lambda
    y0_log = float(log_smooth[0])
    lag = float(max(0.0, t[mu_idx] - (log_smooth[mu_idx] - y0_log) / mu_max))
    k_cap = float(np.percentile(y, 98))

    # Diauxic shift detector: identify two distinct local maxima in mu(t) separated by a valley
    min_peak_h = 0.28 * mu_max
    peaks: list[int] = []
    for i in range(2, t.size - 2):
        if mu[i] >= min_peak_h and mu[i] >= mu[i - 1] and mu[i] >= mu[i + 1]:
            if not peaks or (i - peaks[-1]) >= max(4, t.size // 10):
                peaks.append(i)
            elif mu[i] > mu[peaks[-1]]:
                peaks[-1] = i

    diauxic = False
    shift_time: float | None = None
    phase_rates = [mu_max]
    if len(peaks) >= 2:
        # Check deepest valley between top two chronological peaks
        top2 = sorted(sorted(peaks, key=lambda idx: -mu[idx])[:2])
        valley_slice = mu[top2[0] : top2[1] + 1]
        v_rel = int(np.argmin(valley_slice))
        v_val = float(valley_slice[v_rel])
        if v_val < 0.45 * min(float(mu[top2[0]]), float(mu[top2[1]])):
            diauxic = True
            shift_time = float(t[top2[0] + v_rel])
            phase_rates = [float(mu[top2[0]]), float(mu[top2[1]])]

    return GrowthKineticsResult(
        mu_max_per_hour=mu_max,
        doubling_time_hours=doubling,
        lag_phase_hours=lag,
        carrying_capacity=k_cap,
        diauxic_shift_detected=diauxic,
        diauxic_shift_time_hours=shift_time,
        phase_growth_rates=phase_rates,
    )


def simulate_diauxic_fermentation(
    *,
    duration_hours: float = 24.0,
    n_points: int = 97,
    include_diauxic: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a monophasic or diauxic (glucose -> lactose) bioreactor OD curve."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration_hours, n_points)
    phase1 = 0.05 + 0.55 / (1.0 + np.exp(-1.1 * (t - 5.5)))
    if include_diauxic:
        phase2 = 0.75 / (1.0 + np.exp(-0.95 * (t - 15.0)))
        y = phase1 + phase2
    else:
        y = 0.05 + 1.25 / (1.0 + np.exp(-0.8 * (t - 7.0)))
    y = np.maximum(0.02, y + rng.normal(0.0, 0.008, size=n_points))
    return t, y


__all__ = [
    "GrowthKineticsResult",
    "analyze_growth_curve",
    "simulate_diauxic_fermentation",
]
