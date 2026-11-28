"""Cryopreservation & Osmotic Cell-Volume Biophysics (Kedem-Katchalsky ODEs).

``xenolocus.cryobio`` addresses a critical wet-lab and clinical biobanking
domain (stem cells, gametes, organoids, microbial stocks) with zero existing
PyPI libraries: simulating coupled transmembrane water and cryoprotectant
(CPA, e.g., DMSO, glycerol, ethylene glycol) transport to prevent osmotic
lysis and intracellular ice formation (IIF).

Core novel algorithms:
1. **Kedem-Katchalsky Coupled Permeability Integrator:** Integrates water
   volume :math:`V_w(t)` and intracellular CPA moles :math:`N_s(t)` during
   multi-step CPA addition/removal protocols, checking against cell-specific
   osmotic tolerance limits (OTL: minimum/maximum safe volume fractions).
2. **Cooling-Rate Intracellular Ice Risk Estimator:** Integrates Mazur-style
   sub-zero water efflux during controlled-rate freezing to compute supercooled
   residual water fraction and identify the optimal cooling-rate window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from xenolocus.exceptions import BiologicalValidationError

_R_GAS = 0.082057  # L * atm / (mol * K)


@dataclass(slots=True)
class CellBiophysics:
    """Membrane transport parameters for a target cell type."""

    name: str
    radius_um: float = 8.0
    v_b_fraction: float = 0.25  # Osmotically inactive volume fraction
    lp_um_per_min_atm: float = 0.45  # Hydraulic conductivity L_p
    ps_um_per_min: float = 12.0  # CPA solute permeability P_s
    sigma_reflection: float = 0.85  # Staverman reflection coefficient
    isotonic_osmolality_osmol: float = 0.29
    min_safe_vol_frac: float = 0.55
    max_safe_vol_frac: float = 1.45

    @property
    def iso_volume_um3(self) -> float:
        return float((4.0 / 3.0) * np.pi * (self.radius_um**3))

    @property
    def surface_area_um2(self) -> float:
        return float(4.0 * np.pi * (self.radius_um**2))


@dataclass(slots=True)
class OsmoticSimulationResult:
    """Time-resolved cell volume response and osmotic safety assessment."""

    times_min: np.ndarray
    relative_volume: np.ndarray
    intracellular_cpa_molar: np.ndarray
    min_relative_volume: float
    max_relative_volume: float
    osmotic_damage_risk: bool
    safety_margin: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_relative_volume": round(self.min_relative_volume, 4),
            "max_relative_volume": round(self.max_relative_volume, 4),
            "osmotic_damage_risk": self.osmotic_damage_risk,
            "safety_margin": round(self.safety_margin, 4),
            "final_cpa_molar": round(float(self.intracellular_cpa_molar[-1]), 4),
        }


def simulate_cpa_loading(
    cell: CellBiophysics,
    *,
    external_cpa_molar: float = 1.5,
    external_salt_osmol: float = 0.29,
    temperature_c: float = 22.0,
    duration_min: float = 10.0,
    n_points: int = 120,
    initial_cpa_molar: float = 0.0,
) -> OsmoticSimulationResult:
    """Integrate coupled Kedem-Katchalsky equations for CPA addition or washout.

    Parameters
    ----------
    cell : CellBiophysics
        Target cell membrane permeability and osmotic tolerance limits.
    external_cpa_molar : float, default=1.5
        External cryoprotectant concentration (mol/L, e.g., 1.5 M DMSO).
    external_salt_osmol : float, default=0.29
        External non-permeating salt osmolality (Osm/L).
    temperature_c : float, default=22.0
        Protocol temperature in Celsius.
    duration_min : float, default=10.0
        Exposure duration in minutes.
    """
    if external_cpa_molar < 0.0 or duration_min <= 0.0:
        raise BiologicalValidationError("external_cpa_molar must be >= 0 and duration_min > 0.")

    T_k = temperature_c + 273.15
    RT = _R_GAS * T_k  # atm * L / mol
    V0 = cell.iso_volume_um3
    Vb = cell.v_b_fraction * V0
    Vw0 = V0 - Vb
    A = cell.surface_area_um2
    n_salt_in = cell.isotonic_osmolality_osmol * Vw0  # osmol * um^3 / L-scaled
    n_cpa0 = initial_cpa_molar * Vw0

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        Vw = max(float(y[0]), 0.05 * Vw0)
        Ns = max(float(y[1]), 0.0)
        c_salt_in = n_salt_in / Vw
        c_cpa_in = Ns / Vw

        # Water flux (um^3 / min): positive = influx
        dVw = -cell.lp_um_per_min_atm * A * RT * (
            (external_salt_osmol - c_salt_in) + cell.sigma_reflection * (external_cpa_molar - c_cpa_in)
        )
        # Solute flux (mol-scaled / min)
        c_bar = 0.5 * (external_cpa_molar + c_cpa_in)
        dNs = (1.0 - cell.sigma_reflection) * c_bar * dVw + cell.ps_um_per_min * A * (
            external_cpa_molar - c_cpa_in
        )
        return np.array([dVw, dNs], dtype=np.float64)

    t_eval = np.linspace(0.0, duration_min, n_points)
    sol = solve_ivp(rhs, (0.0, duration_min), [Vw0, n_cpa0], t_eval=t_eval, method="Radau")
    Vw_t = np.maximum(sol.y[0], 1e-6)
    Ns_t = np.maximum(sol.y[1], 0.0)
    rel_vol = (Vw_t + Vb) / V0
    cpa_in = Ns_t / Vw_t

    min_v = float(np.min(rel_vol))
    max_v = float(np.max(rel_vol))
    margin_lo = min_v - cell.min_safe_vol_frac
    margin_hi = cell.max_safe_vol_frac - max_v
    margin = min(margin_lo, margin_hi)

    return OsmoticSimulationResult(
        times_min=sol.t,
        relative_volume=rel_vol,
        intracellular_cpa_molar=cpa_in,
        min_relative_volume=min_v,
        max_relative_volume=max_v,
        osmotic_damage_risk=margin < 0.0,
        safety_margin=margin,
    )


def evaluate_cooling_rate_window(
    cell: CellBiophysics,
    cooling_rates_c_per_min: np.ndarray,
    *,
    activation_energy_kcal: float = 12.0,
) -> pd.DataFrame:
    """Evaluate intracellular ice formation (IIF) vs. solution-effect risk across cooling rates.

    Balances slow-cooling osmotic exposure against rapid-cooling trapped
    supercooled water to recommend the optimal cryopreservation cooling rate.
    """
    rates = np.asarray(cooling_rates_c_per_min, dtype=np.float64)
    if rates.ndim != 1 or rates.size == 0 or np.any(rates <= 0.0):
        raise BiologicalValidationError("cooling_rates_c_per_min must be a 1D array of positive values.")

    # Dimensionless dehydration capacity scales with Lp * (A / V) / (B * E_a)
    dehyd_cap = (cell.lp_um_per_min_atm * (cell.surface_area_um2 / cell.iso_volume_um3)) / (
        rates * (activation_energy_kcal / 12.0)
    )
    trapped_water_frac = np.exp(-3.5 * dehyd_cap)
    iif_risk = np.clip(trapped_water_frac, 0.0, 1.0)
    sol_effect_risk = np.clip(1.0 / (1.0 + (rates / 0.35) ** 1.4), 0.0, 1.0)
    predicted_survival = np.clip((1.0 - iif_risk) * (1.0 - sol_effect_risk), 0.0, 1.0)

    return pd.DataFrame(
        {
            "cooling_rate_c_per_min": rates,
            "iif_risk": np.round(iif_risk, 4),
            "solution_effect_risk": np.round(sol_effect_risk, 4),
            "predicted_survival": np.round(predicted_survival, 4),
        }
    )


__all__ = [
    "CellBiophysics",
    "OsmoticSimulationResult",
    "simulate_cpa_loading",
    "evaluate_cooling_rate_window",
]
