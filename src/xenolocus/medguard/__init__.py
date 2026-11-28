"""Clinical Physiological Bounds, Conformal Guarantees & SHA-256 Audit Guardrails.

``xenolocus.medguard`` brings hospital-grade traceability and distribution-free
uncertainty quantification to every real-time medical and biological pipeline
in XenoLocus:
- Strict physiological & physical bounds checks (``ClinicalBoundsError``)
- Distribution-free finite-sample split-conformal safety corridors
- Tamper-evident SHA-256 ``SafetyCertificate`` generation for clinical audits
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any

import numpy as np

from xenolocus.exceptions import BiologicalValidationError


class ClinicalBoundsError(BiologicalValidationError):
    """Raised when an input or derived clinical quantity violates physiological survival bounds."""


@dataclass(slots=True)
class SafetyCertificate:
    """Cryptographically hash-stamped clinical/translational audit certificate."""

    domain: str
    risk_tier: str  # SAFE_GREEN | CAUTION_AMBER | CRITICAL_RED
    checks: dict[str, Any]
    sha256_digest: str
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "risk_tier": self.risk_tier,
            "checks": self.checks,
            "sha256_digest": self.sha256_digest,
            "timestamp_utc": self.timestamp_utc,
        }


def verify_bounds(
    name: str,
    value: float,
    low: float,
    high: float,
    unit: str = "",
) -> float:
    """Verify a scalar clinical parameter is finite and inside [low, high]."""
    val = float(value)
    if not np.isfinite(val) or val < low or val > high:
        u = f" {unit}" if unit else ""
        raise ClinicalBoundsError(
            f"Clinical bound violation for '{name}': {val}{u} outside [{low}, {high}]{u}."
        )
    return val


def conformal_safety_interval(
    predictions: np.ndarray | list[float],
    calibration_residuals: np.ndarray | list[float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute distribution-free finite-sample (1 - alpha) conformal safety bands.

    Uses the exact finite-sample quantile ceil((n + 1)(1 - alpha)) / n over
    absolute calibration residuals, guaranteeing >= (1 - alpha) coverage without
    parametric normality assumptions.
    """
    if not (0.0 < alpha < 1.0):
        raise ClinicalBoundsError("alpha must lie strictly in (0, 1).")
    preds = np.asarray(predictions, dtype=np.float64)
    res = np.abs(np.asarray(calibration_residuals, dtype=np.float64))
    if preds.ndim != 1 or preds.size == 0 or not np.all(np.isfinite(preds)):
        raise ClinicalBoundsError("predictions must be a non-empty finite 1D array.")
    if res.ndim != 1 or res.size < 3 or not np.all(np.isfinite(res)):
        raise ClinicalBoundsError("calibration_residuals must have >= 3 finite 1D values.")

    n = res.size
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_hat = float(np.quantile(res, q_level, method="higher"))
    return {
        "alpha": alpha,
        "guaranteed_coverage_pct": round(100.0 * (1.0 - alpha), 2),
        "conformal_radius": round(q_hat, 6),
        "lower_bound": preds - q_hat,
        "upper_bound": preds + q_hat,
    }


def issue_safety_certificate(
    domain: str,
    parameters: dict[str, Any],
    checks: dict[str, Any],
    *,
    risk_tier: str = "SAFE_GREEN",
) -> SafetyCertificate:
    """Issue a tamper-evident SHA-256 SafetyCertificate for an audit payload."""
    if risk_tier not in {"SAFE_GREEN", "CAUTION_AMBER", "CRITICAL_RED"}:
        raise ClinicalBoundsError(f"Invalid risk_tier {risk_tier!r}.")
    ts = datetime.now(timezone.utc).isoformat()
    canonical = json.dumps(
        {"domain": domain, "risk_tier": risk_tier, "parameters": parameters, "checks": checks, "ts": ts},
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return SafetyCertificate(
        domain=domain,
        risk_tier=risk_tier,
        checks=checks,
        sha256_digest=digest,
        timestamp_utc=ts,
    )


__all__ = [
    "ClinicalBoundsError",
    "SafetyCertificate",
    "verify_bounds",
    "conformal_safety_interval",
    "issue_safety_certificate",
]
