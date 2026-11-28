"""Chronobiology, Gapped Rhythmometry & Multi-Tissue Phase Desynchronization.

``xenolocus.chronosync`` analyzes circadian and ultradian biological rhythms
from unevenly sampled or gapped experimental time-series (hormone panels,
core temperature, telemetry, or multi-organ transcriptomics) without heavy
C++ dependencies.

Core novel algorithms:
1. **Uneven-Time Lomb-Scargle + Cosinor Rhythmometry:** Estimates dominant
   period :math:`T`, mesor :math:`M`, amplitude :math:`A`, acrophase
   :math:`\\phi` (hours), variance explained :math:`R^2`, and permutation-
   calibrated rhythmicity p-values directly on gapped/irregular time points.
2. **Multi-Tissue Kuramoto Phase-Coherence & Internal Desynchronization Index:**
   Quantifies internal circadian alignment across multiple organs or
   oscillators via the complex Kuramoto order parameter
   :math:`R e^{\\mathrm{i}\\Psi} = N^{-1} \\sum_k e^{\\mathrm{i}\\phi_k}`,
   returning coherence :math:`R`, desynchrony :math:`D_{\\mathrm{sync}} = 1 - R`,
   Rayleigh circular uniformity p-value, and pairwise phase lags in hours.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import lombscargle

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class RhythmFit:
    """Estimated circadian or ultradian rhythm parameters for a biological time-series."""

    series_id: str
    period_hours: float
    mesor: float
    amplitude: float
    acrophase_rad: float
    acrophase_hours: float
    r_squared: float
    p_value: float
    is_rhythmic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_id": self.series_id,
            "period_hours": round(self.period_hours, 4),
            "mesor": round(self.mesor, 4),
            "amplitude": round(self.amplitude, 4),
            "acrophase_rad": round(self.acrophase_rad, 4),
            "acrophase_hours": round(self.acrophase_hours, 4),
            "r_squared": round(self.r_squared, 4),
            "p_value": float(self.p_value),
            "is_rhythmic": self.is_rhythmic,
        }


@dataclass(slots=True)
class DesynchronyReport:
    """Multi-tissue circadian phase coherence and internal desynchronization metrics."""

    kuramoto_coherence: float
    desynchrony_index: float
    mean_phase_hours: float
    rayleigh_p_value: float
    tissue_phases_hours: dict[str, float]
    pairwise_lags_hours: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kuramoto_coherence": round(self.kuramoto_coherence, 4),
            "desynchrony_index": round(self.desynchrony_index, 4),
            "mean_phase_hours": round(self.mean_phase_hours, 4),
            "rayleigh_p_value": float(self.rayleigh_p_value),
            "tissue_phases_hours": {k: round(v, 3) for k, v in self.tissue_phases_hours.items()},
            "pairwise_lags_hours": {k: round(v, 3) for k, v in self.pairwise_lags_hours.items()},
        }


def _fit_cosinor(times: np.ndarray, values: np.ndarray, period: float) -> tuple[float, float, float, float]:
    """Closed-form OLS cosinor regression: y(t) = M + A cos(2*pi*t/T - phi)."""
    omega = 2.0 * np.pi / period
    X = np.column_stack([np.ones_like(times), np.cos(omega * times), np.sin(omega * times)])
    beta, _, _, _ = np.linalg.lstsq(X, values, rcond=None)
    mesor, beta_c, beta_s = float(beta[0]), float(beta[1]), float(beta[2])
    amp = float(np.hypot(beta_c, beta_s))
    acrophase = float(np.arctan2(beta_s, beta_c) % (2.0 * np.pi))

    pred = X @ beta
    ss_res = float(np.sum((values - pred) ** 2))
    ss_tot = float(np.sum((values - np.mean(values)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return mesor, amp, acrophase, float(np.clip(r2, 0.0, 1.0))


def detect_biological_rhythm(
    times_hours: np.ndarray,
    values: np.ndarray,
    *,
    series_id: str = "oscillator_1",
    period_range_hours: tuple[float, float] = (18.0, 30.0),
    n_period_grid: int = 240,
    n_permutations: int = 250,
    alpha: float = 0.05,
    seed: int | None = 42,
) -> RhythmFit:
    """Detect and characterize circadian/ultradian rhythms on uneven or gapped time-series.

    Parameters
    ----------
    times_hours : np.ndarray
        1D array of observation timestamps in hours (may be unevenly spaced).
    values : np.ndarray
        1D biological measurements (NaNs are automatically masked out).
    series_id : str, default="oscillator_1"
        Label for the time-series.
    period_range_hours : tuple[float, float], default=(18.0, 30.0)
        Candidate period search interval in hours (e.g., ``(18, 30)`` for circadian).
    n_period_grid : int, default=240
        Number of Lomb-Scargle period grid evaluations.
    n_permutations : int, default=250
        Number of timestamp-shuffling permutations for empirical p-value calibration.
    alpha : float, default=0.05
        Significance threshold for ``is_rhythmic``.
    seed : int | None, default=42
        RNG seed for deterministic permutation calibration.

    Returns
    -------
    RhythmFit
        Estimated period, mesor, amplitude, acrophase, :math:`R^2`, and p-value.
    """
    t = np.asarray(times_hours, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if t.shape != y.shape or t.ndim != 1:
        raise BiologicalValidationError("times_hours and values must be equal-length 1D arrays.")

    finite = np.isfinite(t) & np.isfinite(y)
    t = t[finite]
    y = y[finite]
    if t.size < 8:
        raise BiologicalValidationError("At least 8 finite observations are required for rhythm detection.")
    p_min, p_max = period_range_hours
    if p_min <= 0.0 or p_max <= p_min:
        raise BiologicalValidationError("period_range_hours must satisfy 0 < p_min < p_max.")

    periods = np.linspace(p_min, p_max, n_period_grid)
    ang_freqs = 2.0 * np.pi / periods
    y_centered = y - np.mean(y)

    # Lomb-Scargle handles arbitrarily gapped / uneven sampling naturally
    pgram = lombscargle(t, y_centered, ang_freqs, precenter=False, normalize=True)
    best_period = float(periods[int(np.argmax(pgram))])
    obs_peak = float(np.max(pgram))

    mesor, amp, acro_rad, r2 = _fit_cosinor(t, y, best_period)
    acro_hr = (acro_rad / (2.0 * np.pi)) * best_period

    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_permutations):
        y_perm = rng.permutation(y_centered)
        perm_max = float(np.max(lombscargle(t, y_perm, ang_freqs, precenter=False, normalize=True)))
        if perm_max >= obs_peak:
            exceed += 1
    p_val = float((exceed + 1.0) / (n_permutations + 1.0))

    return RhythmFit(
        series_id=series_id,
        period_hours=best_period,
        mesor=mesor,
        amplitude=amp,
        acrophase_rad=acro_rad,
        acrophase_hours=acro_hr,
        r_squared=r2,
        p_value=p_val,
        is_rhythmic=p_val <= alpha,
    )


def compute_kuramoto_desynchrony(
    rhythm_fits: list[RhythmFit],
    *,
    reference_period_hours: float = 24.0,
) -> DesynchronyReport:
    """Compute multi-tissue circadian phase coherence and internal desynchronization.

    Maps each tissue's acrophase :math:`\\phi_k` onto the unit circle and
    evaluates the Kuramoto order parameter :math:`R = |N^{-1} \\sum_k e^{\\mathrm{i}\\phi_k}|`,
    Rayleigh's exact circular uniformity p-value, and shortest circular pairwise
    phase lags (in hours).
    """
    if len(rhythm_fits) < 2:
        raise BiologicalValidationError("At least 2 RhythmFit objects are required for multi-tissue synchrony.")

    phases = np.array([f.acrophase_rad for f in rhythm_fits], dtype=np.float64)
    z = np.mean(np.exp(1j * phases))
    R = float(np.abs(z))
    mean_angle = float(np.angle(z) % (2.0 * np.pi))
    mean_hr = (mean_angle / (2.0 * np.pi)) * reference_period_hours

    # Rayleigh test for circular uniformity (small-sample corrected Zar approximation)
    n = float(len(rhythm_fits))
    Rn = n * R
    rayleigh_p = float(
        np.clip(
            np.exp(np.sqrt(1.0 + 4.0 * n + 4.0 * (n**2 - Rn**2)) - (1.0 + 2.0 * n)),
            1e-12,
            1.0,
        )
    )

    tissue_phases = {f.series_id: f.acrophase_hours for f in rhythm_fits}
    pairwise: dict[str, float] = {}
    for i in range(len(rhythm_fits)):
        for j in range(i + 1, len(rhythm_fits)):
            diff_rad = (phases[j] - phases[i] + np.pi) % (2.0 * np.pi) - np.pi
            lag_hr = float((diff_rad / (2.0 * np.pi)) * reference_period_hours)
            pairwise[f"{rhythm_fits[i].series_id}->{rhythm_fits[j].series_id}"] = lag_hr

    return DesynchronyReport(
        kuramoto_coherence=R,
        desynchrony_index=1.0 - R,
        mean_phase_hours=mean_hr,
        rayleigh_p_value=rayleigh_p,
        tissue_phases_hours=tissue_phases,
        pairwise_lags_hours=pairwise,
    )


def simulate_circadian_tissues(
    *,
    n_hours: float = 72.0,
    n_points: int = 42,
    period_hours: float = 24.0,
    tissue_phase_shifts_hours: dict[str, float] | None = None,
    noise_std: float = 0.25,
    dropout_fraction: float = 0.12,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Simulate unevenly sampled, gapped multi-tissue circadian time-series."""
    rng = np.random.default_rng(seed)
    shifts = (
        tissue_phase_shifts_hours
        if tissue_phase_shifts_hours is not None
        else {"SCN": 0.0, "Liver": 6.5, "Heart": 4.0, "Adipose": 11.0}
    )
    # Unevenly jittered sampling timestamps
    base_t = np.linspace(0.0, n_hours, n_points)
    jitter = rng.uniform(-0.35, 0.35, size=n_points)
    times = np.sort(np.maximum(0.0, base_t + jitter))

    series: dict[str, np.ndarray] = {}
    omega = 2.0 * np.pi / period_hours
    for name, shift_hr in shifts.items():
        phi = 2.0 * np.pi * (shift_hr / period_hours)
        y = 5.0 + 2.2 * np.cos(omega * times - phi) + rng.normal(0.0, noise_std, size=n_points)
        if dropout_fraction > 0.0:
            drop = rng.random(n_points) < dropout_fraction
            y[drop] = np.nan
        series[name] = y
    return times, series


__all__ = [
    "RhythmFit",
    "DesynchronyReport",
    "detect_biological_rhythm",
    "compute_kuramoto_desynchrony",
    "simulate_circadian_tissues",
]
