"""Real-Time Cortical Spreading Depolarization (CSD) & ICU Neuromonitoring.

``xenolocus.neurodrift`` targets an underserved neuro-critical care domain with
near-zero Python SDK support: real-time detection of **Cortical Spreading
Depolarizations (CSDs)** ("brain tsunamis" in stroke, SAH, and TBI) from
DC-coupled ECoG/EEG traces alongside **anesthetic Burst-Suppression Ratio (BSR)**
and **Bandt-Pompe Permutation Entropy** for ICU coma & sedation titration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt

from xenolocus.medguard import ClinicalBoundsError, SafetyCertificate, issue_safety_certificate


@dataclass(slots=True)
class SpreadingDepolarizationEvent:
    """Detected Cortical Spreading Depolarization (CSD) wave."""

    onset_s: float
    peak_s: float
    duration_s: float
    dc_shift_mv: float
    ac_suppression_ratio: float


@dataclass(slots=True)
class NeuroDriftReport:
    """Real-time neuro-ICU spreading depolarization & burst-suppression assessment."""

    n_csd_events: int
    csd_events: list[SpreadingDepolarizationEvent]
    burst_suppression_ratio_pct: float
    permutation_entropy: float
    mean_dc_drift_mv: float
    safety_certificate: SafetyCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_csd_events": self.n_csd_events,
            "csd_events": [
                {
                    "onset_s": round(e.onset_s, 2),
                    "peak_s": round(e.peak_s, 2),
                    "duration_s": round(e.duration_s, 2),
                    "dc_shift_mv": round(e.dc_shift_mv, 3),
                    "ac_suppression_ratio": round(e.ac_suppression_ratio, 4),
                }
                for e in self.csd_events
            ],
            "burst_suppression_ratio_pct": round(self.burst_suppression_ratio_pct, 2),
            "permutation_entropy": round(self.permutation_entropy, 4),
            "mean_dc_drift_mv": round(self.mean_dc_drift_mv, 4),
            "safety_certificate": self.safety_certificate.to_dict(),
        }


def compute_permutation_entropy(signal: np.ndarray, *, order: int = 4, delay: int = 1) -> float:
    """Compute normalized Bandt-Pompe Permutation Entropy in [0, 1]."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size < order * delay + 5:
        raise ClinicalBoundsError("Signal too short for permutation entropy.")
    if order < 3 or order > 6:
        raise ClinicalBoundsError("Permutation order must be in [3, 6].")

    n_patterns = x.size - (order - 1) * delay
    idx = np.arange(n_patterns)[:, None] + np.arange(order)[None, :] * delay
    patterns = np.argsort(x[idx], axis=1, kind="mergesort")
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    probs = counts / float(np.sum(counts))
    h = -np.sum(probs * np.log2(probs))
    max_h = float(np.log2(math.factorial(order)))
    return float(np.clip(h / max(max_h, 1e-12), 0.0, 1.0))


def compute_burst_suppression_ratio(
    eeg_uv: np.ndarray,
    *,
    sampling_rate_hz: float = 100.0,
    suppression_threshold_uv: float = 10.0,
    min_suppression_s: float = 0.5,
) -> float:
    """Compute ICU Burst-Suppression Ratio (BSR %) from voltage trace in microvolts."""
    x = np.asarray(eeg_uv, dtype=np.float64)
    if x.ndim != 1 or x.size < int(2 * sampling_rate_hz) or not np.all(np.isfinite(x)):
        raise ClinicalBoundsError("eeg_uv must be a finite 1D trace >= 2 seconds long.")
    if sampling_rate_hz <= 0.0:
        raise ClinicalBoundsError("sampling_rate_hz must be positive.")

    win = max(3, int(round(0.25 * sampling_rate_hz)))
    env = np.convolve(np.abs(x), np.ones(win) / win, mode="same")
    suppressed = env < suppression_threshold_uv
    min_samples = max(1, int(round(min_suppression_s * sampling_rate_hz)))

    total_sup = 0
    run = 0
    for flag in suppressed:
        if flag:
            run += 1
        else:
            if run >= min_samples:
                total_sup += run
            run = 0
    if run >= min_samples:
        total_sup += run
    return float(100.0 * total_sup / x.size)


def detect_spreading_depolarizations(
    dc_ecog_mv: np.ndarray,
    *,
    sampling_rate_hz: float = 1.0,
    dc_shift_threshold_mv: float = -3.0,
    min_duration_s: float = 30.0,
    eeg_uv: np.ndarray | None = None,
    eeg_fs_hz: float = 100.0,
) -> NeuroDriftReport:
    """Detect Cortical Spreading Depolarizations (DC negative shifts + AC depression).

    Implements COSBID-inspired real-time screening: isolates near-DC band
    (< 0.05 Hz) relative to local baseline and identifies sustained negative
    depolarizing shifts paired with high-frequency power depression.
    """
    v = np.asarray(dc_ecog_mv, dtype=np.float64)
    if v.ndim != 1 or v.size < 60 or not np.all(np.isfinite(v)):
        raise ClinicalBoundsError("dc_ecog_mv must be a finite 1D array with >= 60 samples.")
    if sampling_rate_hz <= 0.0:
        raise ClinicalBoundsError("sampling_rate_hz must be positive.")

    nyq = 0.5 * sampling_rate_hz
    if nyq > 0.08:
        b, a = butter(2, min(0.05 / nyq, 0.9), btype="low")
        dc_slow = filtfilt(b, a, v)
    else:
        dc_slow = v.copy()

    baseline = float(np.median(dc_slow))
    rel_dc = dc_slow - baseline

    # High-frequency AC envelope above 0.1 Hz (when sampling rate allows)
    if nyq > 0.2:
        bh, ah = butter(2, 0.1 / nyq, btype="high")
        ac = np.abs(filtfilt(bh, ah, v))
        ac_base = max(float(np.median(ac)), 1e-6)
    else:
        ac = np.abs(v - dc_slow)
        ac_base = max(float(np.median(ac)), 1e-6)

    min_samples = max(3, int(round(min_duration_s * sampling_rate_hz)))
    active = rel_dc <= dc_shift_threshold_mv
    events: list[SpreadingDepolarizationEvent] = []
    i = 0
    while i < active.size:
        if active[i]:
            j = i
            while j < active.size and active[j]:
                j += 1
            if (j - i) >= min_samples:
                seg = rel_dc[i:j]
                pk_rel = int(np.argmin(seg))
                ac_seg = float(np.mean(ac[i:j]))
                supp_ratio = float(np.clip(1.0 - ac_seg / ac_base, 0.0, 1.0))
                events.append(
                    SpreadingDepolarizationEvent(
                        onset_s=float(i / sampling_rate_hz),
                        peak_s=float((i + pk_rel) / sampling_rate_hz),
                        duration_s=float((j - i) / sampling_rate_hz),
                        dc_shift_mv=float(seg[pk_rel]),
                        ac_suppression_ratio=supp_ratio,
                    )
                )
            i = j
        else:
            i += 1

    bsr = (
        compute_burst_suppression_ratio(eeg_uv, sampling_rate_hz=eeg_fs_hz)
        if eeg_uv is not None
        else 0.0
    )
    pe = compute_permutation_entropy(eeg_uv if eeg_uv is not None else v, order=4)
    tier = "CRITICAL_RED" if len(events) >= 2 or bsr > 40.0 else ("CAUTION_AMBER" if len(events) == 1 or bsr > 15.0 else "SAFE_GREEN")
    cert = issue_safety_certificate(
        "neurodrift",
        {"n_samples": int(v.size), "sampling_rate_hz": sampling_rate_hz},
        {"n_csd_events": len(events), "bsr_pct": round(bsr, 2), "permutation_entropy": round(pe, 4)},
        risk_tier=tier,
    )
    return NeuroDriftReport(
        n_csd_events=len(events),
        csd_events=events,
        burst_suppression_ratio_pct=bsr,
        permutation_entropy=pe,
        mean_dc_drift_mv=float(np.mean(rel_dc)),
        safety_certificate=cert,
    )


def simulate_neuro_icu_stream(
    *,
    duration_s: float = 1800.0,
    sampling_rate_hz: float = 1.0,
    n_csd: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a DC-coupled ECoG trace with Cortical Spreading Depolarizations and ICU EEG."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sampling_rate_hz))
    t = np.arange(n, dtype=np.float64) / sampling_rate_hz

    ac_amp = np.ones(n, dtype=np.float64)
    dc = rng.normal(0.0, 0.25, size=n)
    centers = np.linspace(duration_s * 0.25, duration_s * 0.75, max(1, n_csd)) if n_csd > 0 else []
    for c in centers:
        wave = -12.0 * np.exp(-0.5 * ((t - c) / 40.0) ** 2)
        dc += wave
        ac_amp *= 1.0 - 0.75 * np.exp(-0.5 * ((t - c) / 55.0) ** 2)
    ecog = dc + ac_amp * 0.6 * np.sin(2.0 * np.pi * 0.3 * t)

    # Synthetic 100 Hz EEG (60 s) with ~25% burst suppression
    eeg_fs = 100.0
    t_eeg = np.arange(int(60 * eeg_fs)) / eeg_fs
    eeg = rng.normal(0.0, 28.0, size=t_eeg.size)
    eeg[(t_eeg >= 10.0) & (t_eeg <= 20.0)] *= 0.08
    eeg[(t_eeg >= 35.0) & (t_eeg <= 42.0)] *= 0.08
    return t, ecog, eeg


__all__ = [
    "SpreadingDepolarizationEvent",
    "NeuroDriftReport",
    "compute_permutation_entropy",
    "compute_burst_suppression_ratio",
    "detect_spreading_depolarizations",
    "simulate_neuro_icu_stream",
]
