"""Real-Time Viscoelastic Coagulopathy (TEG/ROTEM) & Fibrinolysis Kinetics.

``xenolocus.coagflow`` models point-of-care Thromboelastography (TEG) and
Rotational Thromboelastometry (ROTEM) traces in real time for trauma, cardiac
surgery, liver transplant, and obstetric hemorrhage—extracting R-time, K-time,
alpha-angle, Maximum Amplitude (MA), shear elastic modulus G, and LY30
fibrinolysis index with clinical transfusion guidance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from xenolocus.medguard import ClinicalBoundsError, SafetyCertificate, issue_safety_certificate


@dataclass(slots=True)
class CoagulationProfile:
    """Extracted viscoelastic TEG/ROTEM kinetics and real-time hemostasis classification."""

    r_time_min: float
    k_time_min: float | None
    alpha_angle_deg: float
    max_amplitude_mm: float
    shear_modulus_g_dyn_cm2: float
    ly30_pct: float
    phenotype: str
    recommended_action: str
    safety_certificate: SafetyCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "r_time_min": round(self.r_time_min, 2),
            "k_time_min": round(self.k_time_min, 2) if self.k_time_min is not None else None,
            "alpha_angle_deg": round(self.alpha_angle_deg, 2),
            "max_amplitude_mm": round(self.max_amplitude_mm, 2),
            "shear_modulus_g_dyn_cm2": round(self.shear_modulus_g_dyn_cm2, 1),
            "ly30_pct": round(self.ly30_pct, 2),
            "phenotype": self.phenotype,
            "recommended_action": self.recommended_action,
            "safety_certificate": self.safety_certificate.to_dict(),
        }


def analyze_viscoelastic_coagulation(
    times_min: np.ndarray,
    amplitude_mm: np.ndarray,
) -> CoagulationProfile:
    """Extract R, K, alpha-angle, MA, shear modulus G, and LY30 from a TEG trace."""
    t = np.asarray(times_min, dtype=np.float64)
    a = np.asarray(amplitude_mm, dtype=np.float64)
    if t.shape != a.shape or t.ndim != 1 or t.size < 20:
        raise ClinicalBoundsError("times_min and amplitude_mm must be equal-length 1D arrays (>= 20).")
    if np.any(np.diff(t) <= 0.0) or np.any(a < 0.0) or np.any(a >= 99.5):
        raise ClinicalBoundsError("times_min must be strictly increasing and amplitude_mm in [0, 99.5).")

    # R-time: first time amplitude reaches 2 mm
    r_hits = np.where(a >= 2.0)[0]
    r_idx = int(r_hits[0]) if r_hits.size > 0 else int(t.size - 1)
    r_time = float(t[r_idx])

    # K-time: time from 2 mm to 20 mm
    k_hits = np.where(a >= 20.0)[0]
    if k_hits.size > 0 and k_hits[0] > r_idx:
        k_idx = int(k_hits[0])
        k_time: float | None = float(t[k_idx] - r_time)
    else:
        k_idx = min(t.size - 1, r_idx + max(2, t.size // 10))
        k_time = None

    # Alpha-angle: maximum tangent slope from R-point (1 mm/min mapped at 2 mm/min chart scale -> arctan(da/dt * 0.5) or direct slope)
    dt_span = max(float(t[k_idx] - t[r_idx]), 1e-6)
    slope_mm_min = max(0.0, float(a[k_idx] - a[r_idx]) / dt_span)
    alpha_deg = float(np.degrees(np.arctan(slope_mm_min * 0.25)))

    ma_idx = int(np.argmax(a))
    ma = float(a[ma_idx])
    g_mod = float(5000.0 * ma / max(100.0 - ma, 1.0))

    # LY30: percent amplitude reduction 30 min after MA
    t_ly30 = float(t[ma_idx]) + 30.0
    if t[-1] >= t_ly30:
        a30 = float(np.interp(t_ly30, t, a))
    else:
        a30 = float(a[-1])
    ly30 = float(np.clip(100.0 * (ma - a30) / max(ma, 1e-9), 0.0, 100.0))

    if ly30 > 7.5:
        phenotype = "Hyperfibrinolysis"
        action = "Consider immediate tranexamic acid (TXA) antifibrinolytic therapy"
        tier = "CRITICAL_RED"
    elif r_time > 10.0:
        phenotype = "Factor Deficiency / Anticoagulation"
        action = "Evaluate fresh frozen plasma (FFP) or factor concentrate"
        tier = "CAUTION_AMBER"
    elif ma < 50.0:
        phenotype = "Thrombocytopenia / Hypofibrinogenemia"
        action = "Evaluate platelet / cryoprecipitate transfusion"
        tier = "CRITICAL_RED" if ma < 40.0 else "CAUTION_AMBER"
    elif ma > 70.0 and r_time < 5.0:
        phenotype = "Hypercoagulable State"
        action = "Elevated thrombotic risk; review VTE prophylaxis"
        tier = "CAUTION_AMBER"
    else:
        phenotype = "Normocoagulable"
        action = "Hemostatic profile within reference corridor"
        tier = "SAFE_GREEN"

    cert = issue_safety_certificate(
        "coagflow",
        {"duration_min": round(float(t[-1] - t[0]), 2)},
        {"R_min": round(r_time, 2), "MA_mm": round(ma, 2), "LY30_pct": round(ly30, 2), "phenotype": phenotype},
        risk_tier=tier,
    )
    return CoagulationProfile(
        r_time_min=r_time,
        k_time_min=k_time,
        alpha_angle_deg=alpha_deg,
        max_amplitude_mm=ma,
        shear_modulus_g_dyn_cm2=g_mod,
        ly30_pct=ly30,
        phenotype=phenotype,
        recommended_action=action,
        safety_certificate=cert,
    )


def simulate_teg_curve(
    *,
    phenotype: str = "hyperfibrinolysis",
    duration_min: float = 60.0,
    n_points: int = 241,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a TEG viscoelastic trace for normal, factor_deficient, low_ma, or hyperfibrinolysis."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, duration_min, n_points)
    params = {
        "normal": (6.0, 62.0, 0.001, 0.35),
        "factor_deficient": (13.5, 58.0, 0.001, 0.30),
        "low_ma": (6.5, 38.0, 0.002, 0.35),
        "hyperfibrinolysis": (5.5, 60.0, 0.022, 0.45),
    }
    if phenotype not in params:
        raise ClinicalBoundsError(f"Unknown phenotype {phenotype!r}.")
    r0, ma_target, lysis_k, rate = params[phenotype]
    growth = np.where(t > r0, ma_target * (1.0 - np.exp(-rate * (t - r0))), 0.3)
    # Peak occurs shortly after initiation; apply fibrinolysis decay post-peak
    t_peak = r0 + 10.0
    lysis = np.where(t > t_peak, np.exp(-lysis_k * (t - t_peak)), 1.0)
    amp = np.clip(growth * lysis + rng.normal(0.0, 0.15, size=n_points), 0.1, 95.0)
    return t, amp


__all__ = [
    "CoagulationProfile",
    "analyze_viscoelastic_coagulation",
    "simulate_teg_curve",
]
