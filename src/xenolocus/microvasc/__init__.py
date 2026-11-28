"""Real-Time Microvascular Glycocalyx, Vasomotion & Transit-Time Heterogeneity.

``xenolocus.microvasc`` quantifies "loss of hemodynamic coherence" in sepsis,
stroke, and diabetic microangiopathy—where systemic blood pressure appears
normal while capillary perfusion fails:
1. **Jespersen-Ostergaard Capillary Transit-Time Heterogeneity (CTH & OEF_max):**
   Computes capillary transit-time dispersion and maximum achievable Oxygen
   Extraction Fraction under Gamma-distributed transit times.
2. **Endothelial Glycocalyx PBR Shedding Index:** Flags perfused boundary
   region expansion (PBR > 2.2 um).
3. **Laser-Doppler Vasomotion Spectral Decomposition:** Separates endothelial
   (0.0095–0.021 Hz), neurogenic (0.021–0.052 Hz), and myogenic (0.052–0.145 Hz)
   oscillatory bands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import welch

from xenolocus.medguard import ClinicalBoundsError, SafetyCertificate, issue_safety_certificate, verify_bounds


@dataclass(slots=True)
class MicrovascReport:
    """Microcirculatory oxygen extraction, glycocalyx integrity & vasomotion report."""

    mean_transit_time_s: float
    cth_s: float
    relative_heterogeneity_cv: float
    oef_max: float
    shunting_risk: bool
    pbr_glycocalyx_um: float | None
    vasomotion_bands_power: dict[str, float]
    safety_certificate: SafetyCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_transit_time_s": round(self.mean_transit_time_s, 4),
            "cth_s": round(self.cth_s, 4),
            "relative_heterogeneity_cv": round(self.relative_heterogeneity_cv, 4),
            "oef_max": round(self.oef_max, 4),
            "shunting_risk": self.shunting_risk,
            "pbr_glycocalyx_um": round(self.pbr_glycocalyx_um, 4) if self.pbr_glycocalyx_um is not None else None,
            "vasomotion_bands_power": {k: round(v, 5) for k, v in self.vasomotion_bands_power.items()},
            "safety_certificate": self.safety_certificate.to_dict(),
        }


def compute_jespersen_ostergaard_oef(
    transit_times_s: np.ndarray,
    *,
    oxygen_transfer_k_per_s: float = 1.6,
) -> tuple[float, float, float]:
    """Compute MTT, CTH, and integrated OEF_max = E[1 - exp(-k * tau)] across capillaries."""
    tau = np.asarray(transit_times_s, dtype=np.float64)
    if tau.ndim != 1 or tau.size < 5 or np.any(tau <= 0.0) or not np.all(np.isfinite(tau)):
        raise ClinicalBoundsError("transit_times_s must contain >= 5 strictly positive finite values.")
    verify_bounds("oxygen_transfer_k_per_s", oxygen_transfer_k_per_s, 0.01, 20.0, "1/s")

    mtt = float(np.mean(tau))
    cth = float(np.std(tau, ddof=1))
    # Empirical expectation over observed capillary transit times (bounded below homogeneous ceiling)
    oef_max = float(np.mean(1.0 - np.exp(-oxygen_transfer_k_per_s * tau)))
    return mtt, cth, float(np.clip(oef_max, 0.0, 1.0))


def analyze_microcirculation(
    transit_times_s: np.ndarray,
    *,
    rbc_column_widths_um: np.ndarray | None = None,
    flow_flux_trace: np.ndarray | None = None,
    sampling_rate_hz: float = 4.0,
    oxygen_transfer_k_per_s: float = 1.6,
) -> MicrovascReport:
    """Run full microvascular CTH/OEF, glycocalyx PBR, and vasomotion spectral analysis."""
    mtt, cth, oef_max = compute_jespersen_ostergaard_oef(
        transit_times_s, oxygen_transfer_k_per_s=oxygen_transfer_k_per_s
    )
    rel_cv = cth / max(mtt, 1e-9)

    pbr: float | None = None
    if rbc_column_widths_um is not None:
        w = np.asarray(rbc_column_widths_um, dtype=np.float64)
        if w.ndim != 1 or w.size < 10 or np.any(w <= 0.0):
            raise ClinicalBoundsError("rbc_column_widths_um must be positive 1D values (size >= 10).")
        # Standard sublingual sidestream dark-field PBR estimate: (D_perfused_90th - median_RBC_width) / 2
        d_perf = float(np.percentile(w, 95))
        d_med = float(np.median(w))
        pbr = max(0.0, 0.5 * (d_perf - d_med))

    bands: dict[str, float] = {}
    if flow_flux_trace is not None:
        q = np.asarray(flow_flux_trace, dtype=np.float64)
        if q.ndim != 1 or q.size < 32:
            raise ClinicalBoundsError("flow_flux_trace must have >= 32 samples.")
        freqs, psd = welch(q - np.mean(q), fs=sampling_rate_hz, nperseg=min(q.size, 256))
        for label, lo, hi in [
            ("endothelial", 0.0095, 0.021),
            ("neurogenic", 0.021, 0.052),
            ("myogenic", 0.052, 0.145),
        ]:
            mask = (freqs >= lo) & (freqs <= hi)
            bands[label] = float(np.trapezoid(psd[mask], freqs[mask]) if hasattr(np, "trapezoid") else np.trapz(psd[mask], freqs[mask])) if np.any(mask) else 0.0

    shunting = rel_cv > 0.85 or oef_max < 0.45
    glyco_bad = pbr is not None and pbr > 2.2
    tier = "CRITICAL_RED" if (shunting and glyco_bad) or rel_cv > 1.1 else ("CAUTION_AMBER" if shunting or glyco_bad else "SAFE_GREEN")
    cert = issue_safety_certificate(
        "microvasc",
        {"n_capillaries": int(np.asarray(transit_times_s).size)},
        {"mtt_s": round(mtt, 3), "cth_s": round(cth, 3), "oef_max": round(oef_max, 4), "pbr_um": round(pbr, 3) if pbr is not None else None},
        risk_tier=tier,
    )
    return MicrovascReport(
        mean_transit_time_s=mtt,
        cth_s=cth,
        relative_heterogeneity_cv=rel_cv,
        oef_max=oef_max,
        shunting_risk=shunting,
        pbr_glycocalyx_um=pbr,
        vasomotion_bands_power=bands,
        safety_certificate=cert,
    )


def simulate_sepsis_microcirculation(
    *,
    septic: bool = True,
    n_capillaries: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate healthy vs. septic capillary transit times, RBC widths, and vasomotion flux."""
    rng = np.random.default_rng(seed)
    if septic:
        # High heterogeneity: functional shunting (many ultra-fast <0.25s + stagnant >4s capillaries)
        tau = rng.gamma(shape=0.65, scale=1.2, size=n_capillaries) + 0.05
        widths = rng.normal(7.5, 2.2, size=150).clip(3.0, 16.0)
    else:
        tau = rng.gamma(shape=6.0, scale=0.25, size=n_capillaries)
        widths = rng.normal(7.2, 0.9, size=150).clip(4.0, 11.0)

    fs = 4.0
    t = np.arange(int(300 * fs)) / fs
    flux = (
        10.0
        + (0.4 if septic else 1.8) * np.sin(2.0 * np.pi * 0.015 * t)
        + (0.5 if septic else 1.4) * np.sin(2.0 * np.pi * 0.09 * t)
        + rng.normal(0.0, 0.25, size=t.size)
    )
    return tau, widths, flux


__all__ = [
    "MicrovascReport",
    "compute_jespersen_ostergaard_oef",
    "analyze_microcirculation",
    "simulate_sepsis_microcirculation",
]
