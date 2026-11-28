"""Bacteriophage-Bacteria Kill-Curve & Resistance-Emergence Dynamics.

``xenolocus.phagedyn`` analyzes real-time OD600 microplate lysis assays for
phage therapy and antimicrobial resistance labs—computing Storms' local/global
Virulence Index, automated lysis-onset detection, and resistant-mutant
regrowth kinetics without manual spreadsheet integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class PhageKillMetrics:
    """Quantitative phage killing efficiency and resistance-escape profile."""

    moi: float
    local_virulence_v: float
    lysis_onset_hours: float | None
    min_od_post_lysis: float
    resistance_regrowth_detected: bool
    regrowth_rate_per_hour: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "moi": self.moi,
            "local_virulence_v": round(self.local_virulence_v, 4),
            "lysis_onset_hours": round(self.lysis_onset_hours, 3) if self.lysis_onset_hours is not None else None,
            "min_od_post_lysis": round(self.min_od_post_lysis, 4),
            "resistance_regrowth_detected": self.resistance_regrowth_detected,
            "regrowth_rate_per_hour": round(self.regrowth_rate_per_hour, 4),
        }


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))


def analyze_phage_kill_curve(
    times_hours: np.ndarray,
    control_od: np.ndarray,
    phage_od: np.ndarray,
    *,
    moi: float = 1.0,
    regrowth_od_threshold: float = 0.08,
) -> PhageKillMetrics:
    """Quantify phage local virulence, lysis onset, and mutant regrowth from OD600 traces.

    Local virulence follows Storms et al.: :math:`v_i = 1 - \\mathrm{AUC}_{\\mathrm{phage}} / \\mathrm{AUC}_{\\mathrm{control}}`
    integrated up to the host control's stationary-phase onset.
    """
    t = np.asarray(times_hours, dtype=np.float64)
    c = np.asarray(control_od, dtype=np.float64)
    p = np.asarray(phage_od, dtype=np.float64)
    if not (t.shape == c.shape == p.shape) or t.ndim != 1 or t.size < 6:
        raise BiologicalValidationError("times_hours, control_od, and phage_od must be equal-length 1D arrays (>= 6).")
    if np.any(np.diff(t) <= 0):
        raise BiologicalValidationError("times_hours must be strictly increasing.")

    # Integration window up to 90% of control stationary OD
    c_max = float(np.max(c))
    c_min = float(np.min(c))
    stat_idx = int(np.argmax(c >= c_min + 0.90 * (c_max - c_min)))
    stat_idx = max(stat_idx, t.size // 2)

    auc_ctrl = max(_trapz(np.maximum(c[: stat_idx + 1] - c_min, 0.0), t[: stat_idx + 1]), 1e-9)
    auc_phage = _trapz(np.maximum(p[: stat_idx + 1] - c_min, 0.0), t[: stat_idx + 1])
    local_v = float(np.clip(1.0 - auc_phage / auc_ctrl, 0.0, 1.0))

    # Light 3-point smoothing to prevent single-point noise from faking lysis onset
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    p_smooth = np.pad(p, 1, mode="edge")
    p_smooth = np.convolve(p_smooth, kernel, mode="valid")
    dp = np.gradient(p_smooth, t)

    # Lysis / suppression onset: active negative slope OR significant divergence from control (>= 0.08 OD)
    neg_idx = np.where((dp < -0.015) & (t > t[0]))[0]
    div_idx = np.where(((c - p_smooth) >= 0.08) & (t > t[0]))[0]

    if neg_idx.size > 0 and (div_idx.size == 0 or neg_idx[0] <= div_idx[0]):
        onset_idx = int(neg_idx[0])
        lysis_onset: float | None = float(t[onset_idx])
    elif div_idx.size > 0:
        onset_idx = int(div_idx[0])
        lysis_onset = float(t[onset_idx])
    else:
        onset_idx = -1
        lysis_onset = None

    if onset_idx >= 0:
        # Locate post-onset nadir before late-stage mutant regrowth dominates
        if neg_idx.size > 0 and int(neg_idx[0]) == onset_idx and onset_idx < p.size - 2:
            nadir_idx = onset_idx + int(np.argmin(p[onset_idx:]))
        else:
            win_end = min(p.size, onset_idx + max(4, p.size // 3))
            nadir_idx = onset_idx + int(np.argmin(p_smooth[onset_idx:win_end]))
    else:
        nadir_idx = int(np.argmin(p))
    min_od = float(p[nadir_idx])

    # Detect resistant mutant regrowth after nadir
    post_nadir = p[nadir_idx:]
    post_t = t[nadir_idx:]
    regrowth_amp = float(np.max(post_nadir) - min_od) if post_nadir.size >= 3 else 0.0
    regrowth_detected = regrowth_amp >= regrowth_od_threshold
    if regrowth_detected and post_nadir.size >= 3:
        log_od = np.log(np.maximum(post_nadir, 1e-4))
        regrowth_rate = float(np.max(np.gradient(log_od, post_t)))
    else:
        regrowth_rate = 0.0

    return PhageKillMetrics(
        moi=moi,
        local_virulence_v=local_v,
        lysis_onset_hours=lysis_onset,
        min_od_post_lysis=min_od,
        resistance_regrowth_detected=regrowth_detected,
        regrowth_rate_per_hour=max(0.0, regrowth_rate),
    )


def compute_global_virulence_index(
    times_hours: np.ndarray,
    control_od: np.ndarray,
    moi_curves: dict[float, np.ndarray],
) -> tuple[float, pd.DataFrame]:
    """Compute Storms' integrated Global Virulence Index (:math:`V_P`) across log10(MOI)."""
    if len(moi_curves) < 2:
        raise BiologicalValidationError("At least 2 MOI curves are required for Global Virulence Index.")
    mois = sorted(moi_curves.keys())
    rows = [
        analyze_phage_kill_curve(times_hours, control_od, moi_curves[m], moi=m).to_dict()
        for m in mois
    ]
    df = pd.DataFrame(rows)
    log_m = np.log10(np.array(mois, dtype=np.float64))
    v_vals = df["local_virulence_v"].to_numpy(dtype=np.float64)
    span = max(float(log_m[-1] - log_m[0]), 1e-9)
    vp = float(np.clip(_trapz(v_vals, log_m) / span, 0.0, 1.0))
    return vp, df


def simulate_phage_assay(
    *,
    n_hours: float = 20.0,
    n_points: int = 81,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[float, np.ndarray]]:
    """Simulate host-only control and multi-MOI phage kill curves with late resistance escape."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, n_hours, n_points)
    ctrl = 0.05 + 0.95 / (1.0 + np.exp(-0.75 * (t - 6.0))) + rng.normal(0.0, 0.008, n_points)

    curves: dict[float, np.ndarray] = {}
    for moi, onset, drop_strength, escape_t in [
        (0.01, 5.5, 0.55, 13.5),
        (0.1, 4.0, 0.78, 14.5),
        (1.0, 2.8, 0.92, 16.0),
        (10.0, 1.8, 0.96, 18.5),
    ]:
        growth = 0.05 + 0.95 / (1.0 + np.exp(-0.75 * (t - 6.0)))
        lysis = 1.0 - drop_strength / (1.0 + np.exp(-1.8 * (t - onset)))
        regrowth = 0.35 / (1.0 + np.exp(-0.9 * (t - escape_t))) if moi <= 1.0 else 0.0
        y = np.maximum(0.04, growth * lysis + regrowth + rng.normal(0.0, 0.008, n_points))
        curves[moi] = y
    return t, np.maximum(0.04, ctrl), curves


__all__ = [
    "PhageKillMetrics",
    "analyze_phage_kill_curve",
    "compute_global_virulence_index",
    "simulate_phage_assay",
]
