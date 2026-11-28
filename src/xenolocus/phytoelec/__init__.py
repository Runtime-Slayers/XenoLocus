"""Plant Electrophysiology & Long-Distance Bioelectric Signaling Analysis.

``xenolocus.phytoelec`` provides pure-Python biophysical signal characterization
for plant electrophysiology (e.g., *Arabidopsis*, *Mimosa pudica*, *Dionaea*,
and crop leaf/stem microelectrode arrays) — a domain with virtually zero
dedicated PyPI tooling.

Core novel algorithms:
1. **Morphological Bioelectric Event Decomposition:** Removes slow electrode
   drift via Tikhonov baseline smoothing, segments voltage excursions using
   robust MAD thresholding, and classifies each event into **Action Potential
   (AP)** (rapid all-or-none depolarization), **Variation Potential (VP)**
   (slow, asymmetric wound-induced depolarization with long exponential decay),
   or **System Potential (SP)** (self-propagating hyperpolarization) via
   rise/decay kinetics, asymmetry ratio, and integrated charge transfer.
2. **Multi-Electrode Conduction Velocity & Spatial Attenuation Estimator:**
   Computes sub-sample propagation velocity (cm/s) across spaced electrodes via
   parabolic-interpolated cross-correlation and fits the exponential spatial
   attenuation constant :math:`\\lambda_{\\mathrm{atten}}` distinguishing
   self-propagating AP/SP waves from decrementally decaying hydraulic VPs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class BioelectricEvent:
    """Biophysical characterization of a single plant bioelectric signaling event."""

    event_id: str
    event_class: str  # "action_potential", "variation_potential", or "system_potential"
    onset_s: float
    peak_s: float
    offset_s: float
    duration_s: float
    amplitude_mv: float
    polarity: str  # "depolarization" (+) or "hyperpolarization" (-)
    rise_time_s: float
    half_decay_s: float
    asymmetry_ratio: float
    charge_transfer_mv_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_class": self.event_class,
            "onset_s": round(self.onset_s, 3),
            "peak_s": round(self.peak_s, 3),
            "offset_s": round(self.offset_s, 3),
            "duration_s": round(self.duration_s, 3),
            "amplitude_mv": round(self.amplitude_mv, 3),
            "polarity": self.polarity,
            "rise_time_s": round(self.rise_time_s, 3),
            "half_decay_s": round(self.half_decay_s, 3),
            "asymmetry_ratio": round(self.asymmetry_ratio, 3),
            "charge_transfer_mv_s": round(self.charge_transfer_mv_s, 3),
        }


@dataclass(slots=True)
class PropagationMetrics:
    """Conduction velocity and spatial attenuation across paired plant electrodes."""

    distance_cm: float
    delay_s: float
    velocity_cm_per_s: float
    attenuation_ratio: float
    attenuation_constant_per_cm: float
    is_decremental: bool
    peak_correlation: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance_cm": round(self.distance_cm, 3),
            "delay_s": round(self.delay_s, 4),
            "velocity_cm_per_s": round(self.velocity_cm_per_s, 4),
            "attenuation_ratio": round(self.attenuation_ratio, 4),
            "attenuation_constant_per_cm": round(self.attenuation_constant_per_cm, 4),
            "is_decremental": self.is_decremental,
            "peak_correlation": round(self.peak_correlation, 4),
        }


def _estimate_slow_baseline(signal: np.ndarray, lam: float = 1e6) -> np.ndarray:
    """Asymmetric Whittaker/Tikhonov baseline estimator removing slow electrode drift."""
    y = np.asarray(signal, dtype=np.float64)
    n = y.size
    if n < 10:
        return np.full_like(y, float(np.median(y)))
    # Downsample to <= 400 knots for O(1) fast baseline fit, then interpolate back
    step = max(1, n // 400)
    y_sub = y[::step]
    m = y_sub.size
    D2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m), format="csc")
    P = lam * (D2.T @ D2)
    w = np.ones(m, dtype=np.float64)
    z = y_sub.copy()
    for _ in range(4):
        W = sparse.diags(w, format="csc")
        z = spsolve(W + P, w * y_sub)
        resid = np.abs(y_sub - z)
        mad = max(float(np.median(resid)) * 1.4826, 1e-3)
        # Downweight large voltage excursions so true AP/VP/SP waves don't pull the baseline
        w = np.where(resid > 2.5 * mad, 0.02, 1.0)
    x_sub = np.arange(0, n, step, dtype=np.float64)
    return np.interp(np.arange(n, dtype=np.float64), x_sub, z)


def decompose_bioelectric_events(
    voltage_mv: np.ndarray,
    *,
    sampling_rate_hz: float = 10.0,
    z_threshold: float = 4.5,
    min_duration_s: float = 1.5,
    baseline_smooth: float = 5e6,
    min_amplitude_mv: float = 5.0,
) -> list[BioelectricEvent]:
    """Detect and classify plant Action, Variation, and System Potentials from a voltage trace.

    Parameters
    ----------
    voltage_mv : np.ndarray
        1D voltage recording in millivolts (mV). Positive deflections correspond
        to depolarization (AP/VP); negative deflections correspond to
        hyperpolarization (SP).
    sampling_rate_hz : float, default=10.0
        Sampling frequency in Hz.
    z_threshold : float, default=4.5
        Robust MAD z-score threshold for event seeding.
    min_duration_s : float, default=1.5
        Minimum duration in seconds to exclude brief electrical artifacts.
    baseline_smooth : float, default=1e5
        Whittaker baseline smoothing penalty.

    Returns
    -------
    list[BioelectricEvent]
        Detected and biophysically classified signaling events in chronological order.
    """
    v = np.asarray(voltage_mv, dtype=np.float64)
    if v.ndim != 1 or v.size < 20 or not np.all(np.isfinite(v)):
        raise BiologicalValidationError("voltage_mv must be a finite 1D array with at least 20 samples.")
    if sampling_rate_hz <= 0.0:
        raise BiologicalValidationError("sampling_rate_hz must be strictly positive.")

    baseline = _estimate_slow_baseline(v, lam=baseline_smooth)
    detrended = v - baseline

    # Light moving-average denoising (0.5 s window) to suppress high-frequency thermal/mains hum
    win = max(1, int(round(0.5 * sampling_rate_hz)))
    if win > 1:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smooth = np.convolve(np.pad(detrended, win // 2, mode="edge"), kernel, mode="valid")[: v.size]
    else:
        smooth = detrended

    med = float(np.median(smooth))
    mad = max(1.4826 * float(np.median(np.abs(smooth - med))), 1e-4)
    z = np.abs(smooth - med) / mad

    # Hysteresis segmentation
    low_z = max(1.8, 0.35 * z_threshold)
    above = z >= low_z
    n = v.size
    events: list[BioelectricEvent] = []
    i = 0
    while i < n:
        if above[i]:
            j = i + 1
            while j < n and above[j]:
                j += 1
            seg = smooth[i:j] - med
            if float(np.max(z[i:j])) >= z_threshold:
                dur_s = (j - i) / sampling_rate_hz
                if dur_s >= min_duration_s:
                    rel_peak = int(np.argmax(np.abs(seg)))
                    peak_idx = i + rel_peak
                    amp = float(seg[rel_peak])
                    if abs(amp) < min_amplitude_mv:
                        i = j
                        continue
                    polarity = "depolarization" if amp >= 0.0 else "hyperpolarization"

                    rise_s = max(1.0 / sampling_rate_hz, (peak_idx - i) / sampling_rate_hz)
                    # Half-decay time from peak to 50% amplitude
                    post_seg = np.abs(seg[rel_peak:])
                    half_level = 0.5 * abs(amp)
                    below_half = np.where(post_seg <= half_level)[0]
                    half_decay_s = (
                        float(below_half[0]) / sampling_rate_hz
                        if below_half.size > 0
                        else max(1.0 / sampling_rate_hz, (j - peak_idx) / sampling_rate_hz)
                    )
                    asym = half_decay_s / max(rise_s, 1e-3)
                    charge = float(np.sum(np.abs(seg)) / sampling_rate_hz)

                    # Biophysical classification rule:
                    # - Hyperpolarizing wave -> System Potential (SP)
                    # - Slow, strongly asymmetric long-decay depolarization -> Variation Potential (VP)
                    # - Rapid, relatively symmetric all-or-none depolarization -> Action Potential (AP)
                    if amp < 0.0:
                        ev_cls = "system_potential"
                    elif half_decay_s >= 18.0 or (dur_s >= 45.0 and asym >= 2.5):
                        ev_cls = "variation_potential"
                    else:
                        ev_cls = "action_potential"

                    events.append(
                        BioelectricEvent(
                            event_id=f"PEV_{len(events) + 1:03d}",
                            event_class=ev_cls,
                            onset_s=i / sampling_rate_hz,
                            peak_s=peak_idx / sampling_rate_hz,
                            offset_s=j / sampling_rate_hz,
                            duration_s=dur_s,
                            amplitude_mv=amp,
                            polarity=polarity,
                            rise_time_s=rise_s,
                            half_decay_s=half_decay_s,
                            asymmetry_ratio=asym,
                            charge_transfer_mv_s=charge,
                        )
                    )
            i = j
        else:
            i += 1
    return events


def estimate_conduction_velocity(
    proximal_mv: np.ndarray,
    distal_mv: np.ndarray,
    *,
    distance_cm: float,
    sampling_rate_hz: float = 10.0,
) -> PropagationMetrics:
    """Estimate propagation velocity and spatial attenuation between two spaced electrodes.

    Uses normalized cross-correlation with parabolic sub-sample lag refinement
    to quantify conduction velocity (cm/s) and exponential attenuation
    :math:`\\lambda = -\\ln(A_{\\mathrm{distal}} / A_{\\mathrm{proximal}}) / d`.
    """
    x = np.asarray(proximal_mv, dtype=np.float64)
    y = np.asarray(distal_mv, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or x.size < 20:
        raise BiologicalValidationError("proximal_mv and distal_mv must be equal-length 1D arrays (>= 20 samples).")
    if distance_cm <= 0.0 or sampling_rate_hz <= 0.0:
        raise BiologicalValidationError("distance_cm and sampling_rate_hz must be strictly positive.")

    x0 = x - np.median(x)
    y0 = y - np.median(y)
    n = x0.size
    corr = np.correlate(y0, x0, mode="full")
    lags = np.arange(-(n - 1), n, dtype=np.float64)

    # Restrict to physically causal non-negative delays (distal lags proximal)
    causal = lags >= 0
    c_causal = corr[causal]
    l_causal = lags[causal]
    best_i = int(np.argmax(c_causal))
    best_lag = float(l_causal[best_i])

    # Parabolic sub-sample refinement
    if 0 < best_i < c_causal.size - 1:
        y_l, y_c, y_r = float(c_causal[best_i - 1]), float(c_causal[best_i]), float(c_causal[best_i + 1])
        denom = y_l - 2.0 * y_c + y_r
        if abs(denom) > 1e-12:
            best_lag += 0.5 * (y_l - y_r) / denom

    delay_s = max(best_lag / sampling_rate_hz, 1.0 / sampling_rate_hz)
    vel = distance_cm / delay_s

    amp_p = max(float(np.max(np.abs(x0))), 1e-6)
    amp_d = max(float(np.max(np.abs(y0))), 1e-6)
    ratio = amp_d / amp_p
    atten_const = float(-np.log(max(ratio, 1e-6)) / distance_cm)
    norm_corr = float(c_causal[best_i] / max(np.linalg.norm(x0) * np.linalg.norm(y0), 1e-12))

    return PropagationMetrics(
        distance_cm=distance_cm,
        delay_s=delay_s,
        velocity_cm_per_s=vel,
        attenuation_ratio=ratio,
        attenuation_constant_per_cm=atten_const,
        is_decremental=ratio < 0.75,
        peak_correlation=norm_corr,
    )


def _biexp_wave(t: np.ndarray, t0: float, amp: float, tau_rise: float, tau_decay: float) -> np.ndarray:
    dt = np.maximum(0.0, t - t0)
    raw = (1.0 - np.exp(-dt / tau_rise)) * np.exp(-dt / tau_decay)
    peak = max(float(np.max(raw)), 1e-12)
    return amp * (raw / peak)


def simulate_plant_electrophysiology(
    *,
    duration_s: float = 400.0,
    sampling_rate_hz: float = 10.0,
    electrode_distance_cm: float = 4.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Simulate paired proximal/distal plant voltage recordings with planted AP, VP, and SP waves.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]
        ``(times_s, proximal_mv, distal_mv, true_event_classes)``.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sampling_rate_hz))
    t = np.arange(n, dtype=np.float64) / sampling_rate_hz

    # Slow electrode baseline drift
    drift_p = 2.0 * np.sin(2.0 * np.pi * t / 900.0)
    drift_d = -1.5 * np.cos(2.0 * np.pi * t / 1100.0)

    # 1. Action Potential (AP) at t=40s, rapid ~2 cm/s (delay=2.0s), non-decremental
    ap_p = _biexp_wave(t, 40.0, +45.0, tau_rise=1.2, tau_decay=4.0)
    ap_d = _biexp_wave(t, 40.0 + electrode_distance_cm / 2.0, +44.0, tau_rise=1.2, tau_decay=4.0)

    # 2. Variation Potential (VP) at t=140s, slow wound decay (tau_decay=35s), decremental
    vp_p = _biexp_wave(t, 140.0, +38.0, tau_rise=4.0, tau_decay=35.0)
    vp_d = _biexp_wave(t, 140.0 + electrode_distance_cm / 0.4, +20.0, tau_rise=5.0, tau_decay=38.0)

    # 3. System Potential (SP) at t=310s, hyperpolarizing (-32 mV), self-propagating
    sp_p = _biexp_wave(t, 310.0, -32.0, tau_rise=2.5, tau_decay=10.0)
    sp_d = _biexp_wave(t, 310.0 + electrode_distance_cm / 1.5, -31.0, tau_rise=2.5, tau_decay=10.0)

    prox = drift_p + ap_p + vp_p + sp_p + rng.normal(0.0, 0.8, size=n)
    dist = drift_d + ap_d + vp_d + sp_d + rng.normal(0.0, 0.8, size=n)
    return t, prox, dist, ["action_potential", "variation_potential", "system_potential"]


def to_dataframe(events: list[BioelectricEvent]) -> pd.DataFrame:
    """Convert :class:`BioelectricEvent` list to a Pandas DataFrame."""
    return pd.DataFrame([e.to_dict() for e in events])


__all__ = [
    "BioelectricEvent",
    "PropagationMetrics",
    "decompose_bioelectric_events",
    "estimate_conduction_velocity",
    "simulate_plant_electrophysiology",
    "to_dataframe",
]
