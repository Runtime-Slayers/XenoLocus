"""Real-Time Baroreflex Sensitivity (BRS), Heart-Rate Turbulence (HRT) & Coupling.

``xenolocus.autonomix`` goes far beyond standard HRV summary statistics (RMSSD/SDNN)
to provide clinical autonomic control biomarkers used in ICU shock, post-MI risk
stratification, and autonomic neuropathy:
1. **Sequence-Method Spontaneous Baroreflex Sensitivity (BRS, ms/mmHg)**
2. **Schmidt Heart Rate Turbulence (Turbulence Onset T_O % & Slope T_S ms/beat)**
3. **Cardiorespiratory Phase Synchronization (Hilbert Phase-Locking Value rho)**
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import hilbert

from xenolocus.medguard import ClinicalBoundsError, SafetyCertificate, issue_safety_certificate


@dataclass(slots=True)
class AutonomicReport:
    """Unified spontaneous baroreflex, heart-rate turbulence & respiratory coupling profile."""

    brs_ms_per_mmhg: float
    n_baroreflex_sequences: int
    turbulence_onset_pct: float | None
    turbulence_slope_ms_per_beat: float | None
    cardiorespiratory_plv: float | None
    autonomic_failure_risk: bool
    safety_certificate: SafetyCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "brs_ms_per_mmhg": round(self.brs_ms_per_mmhg, 3),
            "n_baroreflex_sequences": self.n_baroreflex_sequences,
            "turbulence_onset_pct": round(self.turbulence_onset_pct, 3) if self.turbulence_onset_pct is not None else None,
            "turbulence_slope_ms_per_beat": (
                round(self.turbulence_slope_ms_per_beat, 3) if self.turbulence_slope_ms_per_beat is not None else None
            ),
            "cardiorespiratory_plv": round(self.cardiorespiratory_plv, 4) if self.cardiorespiratory_plv is not None else None,
            "autonomic_failure_risk": self.autonomic_failure_risk,
            "safety_certificate": self.safety_certificate.to_dict(),
        }


def compute_baroreflex_sensitivity(
    rr_ms: np.ndarray,
    sbp_mmhg: np.ndarray,
    *,
    min_seq_len: int = 3,
    min_sbp_step_mmhg: float = 0.5,
    min_rr_step_ms: float = 2.0,
    min_r2: float = 0.75,
) -> tuple[float, int]:
    """Compute Sequence-Method Spontaneous Baroreflex Sensitivity (ms/mmHg)."""
    rr = np.asarray(rr_ms, dtype=np.float64)
    sbp = np.asarray(sbp_mmhg, dtype=np.float64)
    if rr.shape != sbp.shape or rr.ndim != 1 or rr.size < 10:
        raise ClinicalBoundsError("rr_ms and sbp_mmhg must be equal-length 1D arrays (>= 10 beats).")
    if np.any(rr <= 200.0) or np.any(rr >= 2500.0) or np.any(sbp <= 40.0) or np.any(sbp >= 260.0):
        raise ClinicalBoundsError("rr_ms must lie in (200, 2500) ms and sbp_mmhg in (40, 260) mmHg.")

    d_sbp = np.diff(sbp)
    d_rr = np.diff(rr)
    slopes: list[float] = []

    for sign in (1.0, -1.0):
        valid = (sign * d_sbp >= min_sbp_step_mmhg) & (sign * d_rr >= min_rr_step_ms)
        i = 0
        while i < valid.size:
            if valid[i]:
                j = i
                while j < valid.size and valid[j]:
                    j += 1
                if (j - i + 1) >= min_seq_len:
                    x = sbp[i : j + 1]
                    y = rr[i : j + 1]
                    slope, intercept = np.polyfit(x, y, 1)
                    pred = slope * x + intercept
                    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
                    ss_res = float(np.sum((y - pred) ** 2))
                    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
                    if slope > 0.0 and r2 >= min_r2:
                        slopes.append(float(slope))
                i = j
            else:
                i += 1

    return (float(np.mean(slopes)) if slopes else 0.0), len(slopes)


def compute_heart_rate_turbulence(
    rr_ms: np.ndarray,
    pvc_indices: list[int] | np.ndarray,
) -> tuple[float, float]:
    """Compute Schmidt Turbulence Onset (T_O %) and Turbulence Slope (T_S ms/beat)."""
    rr = np.asarray(rr_ms, dtype=np.float64)
    if rr.ndim != 1 or rr.size < 25:
        raise ClinicalBoundsError("rr_ms must have >= 25 beats for HRT analysis.")
    valid_segs: list[np.ndarray] = []
    for idx in pvc_indices:
        idx = int(idx)
        # Need 2 beats before PVC (idx-2, idx-1), compensatory pause at idx+1, and 15 post-ectopic beats
        if idx >= 2 and idx + 16 < rr.size:
            seg = rr[idx - 2 : idx + 17]  # len=19: [0,1]=pre, [2]=coupling, [3]=pause, [4..18]=RR1..RR15
            valid_segs.append(seg)
    if not valid_segs:
        raise ClinicalBoundsError("No PVC indices with sufficient flanking beats (-2 to +16).")

    tachogram = np.mean(np.vstack(valid_segs), axis=0)
    pre_mean = 0.5 * (tachogram[0] + tachogram[1])
    post_early = 0.5 * (tachogram[4] + tachogram[5])
    to_pct = float(100.0 * (post_early - pre_mean) / max(pre_mean, 1e-9))

    post_15 = tachogram[4:19]
    x5 = np.arange(5, dtype=np.float64)
    max_slope = max(float(np.polyfit(x5, post_15[k : k + 5], 1)[0]) for k in range(len(post_15) - 4))
    return to_pct, max_slope


def compute_cardiorespiratory_coupling(rr_ms: np.ndarray, resp_signal: np.ndarray) -> float:
    """Compute Hilbert Phase-Locking Value (PLV in [0, 1]) between beat-matched RR and respiration."""
    rr = np.asarray(rr_ms, dtype=np.float64)
    resp = np.asarray(resp_signal, dtype=np.float64)
    if rr.shape != resp.shape or rr.size < 20:
        raise ClinicalBoundsError("rr_ms and resp_signal must be equal-length 1D arrays (>= 20).")
    ph1 = np.angle(hilbert(rr - np.mean(rr)))
    ph2 = np.angle(hilbert(resp - np.mean(resp)))
    return float(np.abs(np.mean(np.exp(1j * (ph1 - ph2)))))


def analyze_autonomic_telemetry(
    rr_ms: np.ndarray,
    sbp_mmhg: np.ndarray,
    *,
    pvc_indices: list[int] | np.ndarray | None = None,
    resp_signal: np.ndarray | None = None,
) -> AutonomicReport:
    """Compute comprehensive real-time autonomic baroreflex, HRT, and coupling report."""
    brs, n_seq = compute_baroreflex_sensitivity(rr_ms, sbp_mmhg)
    to_pct, ts = compute_heart_rate_turbulence(rr_ms, pvc_indices) if pvc_indices else (None, None)
    plv = compute_cardiorespiratory_coupling(rr_ms, resp_signal) if resp_signal is not None else None

    high_risk = brs < 4.0 or (to_pct is not None and ts is not None and to_pct >= 0.0 and ts <= 2.5)
    caution = (not high_risk) and (brs < 7.0 or (to_pct is not None and to_pct >= 0.0) or (ts is not None and ts <= 2.5))
    tier = "CRITICAL_RED" if high_risk else ("CAUTION_AMBER" if caution else "SAFE_GREEN")
    cert = issue_safety_certificate(
        "autonomix",
        {"n_beats": int(np.asarray(rr_ms).size)},
        {"brs": round(brs, 3), "to_pct": to_pct, "ts": ts, "plv": plv},
        risk_tier=tier,
    )
    return AutonomicReport(
        brs_ms_per_mmhg=brs,
        n_baroreflex_sequences=n_seq,
        turbulence_onset_pct=to_pct,
        turbulence_slope_ms_per_beat=ts,
        cardiorespiratory_plv=plv,
        autonomic_failure_risk=high_risk,
        safety_certificate=cert,
    )


def simulate_autonomic_telemetry(
    *,
    impaired: bool = False,
    n_beats: int = 180,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray]:
    """Simulate beat-to-beat SBP, RR intervals, PVC indices, and matched respiration."""
    rng = np.random.default_rng(seed)
    b = np.arange(n_beats, dtype=np.float64)
    resp = np.sin(2.0 * np.pi * b / 5.0)
    sbp = 120.0 + 7.0 * np.sin(2.0 * np.pi * b / 12.0) + 3.0 * resp + rng.normal(0.0, 0.4, size=n_beats)
    gain = 1.8 if impaired else 12.5
    rr = 820.0 + gain * (sbp - 120.0) + rng.normal(0.0, 2.0, size=n_beats)

    pvc_idx = [50, 120]
    for idx in pvc_idx:
        pre_base = float(0.5 * (rr[idx - 2] + rr[idx - 1]))
        rr[idx] = 560.0
        rr[idx + 1] = 1150.0
        if not impaired:
            # Healthy post-ectopic acceleration (negative T_O) followed by deceleration recovery (steep T_S)
            rr[idx + 2 : idx + 15] = pre_base + np.array(
                [-50.0, -45.0, -25.0, -5.0, 10.0, 22.0, 34.0, 42.0, 36.0, 24.0, 14.0, 6.0, 0.0]
            )
        else:
            rr[idx + 2 : idx + 15] = pre_base + 12.0
    return rr, sbp, pvc_idx, resp


__all__ = [
    "AutonomicReport",
    "compute_baroreflex_sensitivity",
    "compute_heart_rate_turbulence",
    "compute_cardiorespiratory_coupling",
    "analyze_autonomic_telemetry",
    "simulate_autonomic_telemetry",
]
