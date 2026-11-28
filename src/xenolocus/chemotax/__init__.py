"""Bacterial Chemotaxis & Run-and-Tumble Trajectory Biophysics.

``xenolocus.chemotax`` operates strictly on numeric tracked coordinates
``(t, x, y)`` (zero computer vision / image processing) to segment microbial
motility into ballistic **runs** and reorientation **tumbles**, quantify
chemotactic drift velocity along a chemical gradient, and compute run-length
persistence and turning-angle bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class ChemotaxisReport:
    """Quantitative run-and-tumble motility and chemotactic drift summary."""

    n_runs: int
    n_tumbles: int
    mean_speed_um_per_s: float
    mean_run_duration_s: float
    tumble_frequency_hz: float
    chemotactic_drift_um_per_s: float
    chemotactic_index: float  # Net displacement along gradient / total path length in [-1, 1]
    mean_turn_angle_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_runs": self.n_runs,
            "n_tumbles": self.n_tumbles,
            "mean_speed_um_per_s": round(self.mean_speed_um_per_s, 3),
            "mean_run_duration_s": round(self.mean_run_duration_s, 3),
            "tumble_frequency_hz": round(self.tumble_frequency_hz, 4),
            "chemotactic_drift_um_per_s": round(self.chemotactic_drift_um_per_s, 3),
            "chemotactic_index": round(self.chemotactic_index, 4),
            "mean_turn_angle_deg": round(self.mean_turn_angle_deg, 2),
        }


def analyze_chemotaxis_track(
    times_s: np.ndarray,
    positions_um: np.ndarray,
    *,
    gradient_axis: tuple[float, float] = (1.0, 0.0),
    tumble_angle_deg: float = 35.0,
) -> ChemotaxisReport:
    """Segment a 2D microbial coordinate trajectory into runs and tumbles.

    Parameters
    ----------
    times_s : np.ndarray
        1D strictly increasing timestamp array in seconds.
    positions_um : np.ndarray
        2D array of shape ``(N, 2)`` with ``(x, y)`` coordinates in micrometers.
    gradient_axis : tuple[float, float], default=(1.0, 0.0)
        Unit direction vector pointing up the chemical attractant gradient.
    tumble_angle_deg : float, default=35.0
        Instantaneous heading change threshold classifying a tumble event.
    """
    t = np.asarray(times_s, dtype=np.float64)
    pos = np.asarray(positions_um, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 2 or pos.shape[0] != t.size or t.size < 6:
        raise BiologicalValidationError("positions_um must have shape (N, 2) matching times_s (N >= 6).")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise BiologicalValidationError("times_s must be strictly increasing.")

    disp = np.diff(pos, axis=0)
    step_len = np.linalg.norm(disp, axis=1)
    speeds = step_len / dt
    total_path = max(float(np.sum(step_len)), 1e-9)

    g_vec = np.asarray(gradient_axis, dtype=np.float64)
    g_vec = g_vec / max(float(np.linalg.norm(g_vec)), 1e-12)
    net_disp = pos[-1] - pos[0]
    proj_disp = float(np.dot(net_disp, g_vec))
    total_time = max(float(t[-1] - t[0]), 1e-9)

    headings = np.arctan2(disp[:, 1], disp[:, 0])
    d_theta = np.abs((np.diff(headings) + np.pi) % (2.0 * np.pi) - np.pi)
    turn_deg = np.degrees(d_theta)

    is_tumble = turn_deg >= tumble_angle_deg
    # Count contiguous tumble events and intervening runs
    tumble_events = 0
    in_tumble = False
    for flag in is_tumble:
        if flag and not in_tumble:
            tumble_events += 1
            in_tumble = True
        elif not flag:
            in_tumble = False

    n_runs = max(1, tumble_events + 1)
    tumble_time = float(np.sum(dt[1:][is_tumble])) if np.any(is_tumble) else 0.0
    run_time = max(0.0, total_time - tumble_time)

    return ChemotaxisReport(
        n_runs=n_runs,
        n_tumbles=tumble_events,
        mean_speed_um_per_s=float(np.mean(speeds)),
        mean_run_duration_s=run_time / n_runs,
        tumble_frequency_hz=tumble_events / total_time,
        chemotactic_drift_um_per_s=proj_disp / total_time,
        chemotactic_index=float(np.clip(proj_disp / total_path, -1.0, 1.0)),
        mean_turn_angle_deg=float(np.mean(turn_deg[is_tumble])) if np.any(is_tumble) else 0.0,
    )


def simulate_biased_run_tumble(
    *,
    n_steps: int = 300,
    dt_s: float = 0.1,
    speed_um_per_s: float = 25.0,
    bias_strength: float = 0.65,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a 2D bacterial chemotaxis run-and-tumble trajectory up an +x attractant gradient."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=np.float64) * dt_s
    pos = np.zeros((n_steps, 2), dtype=np.float64)
    theta = 0.0

    for i in range(1, n_steps):
        # Lower tumble probability when swimming up the +x gradient (cos(theta) > 0)
        p_tumble = 0.18 * np.exp(-bias_strength * np.cos(theta))
        if rng.random() < p_tumble:
            theta = float(rng.uniform(-np.pi, np.pi))
        else:
            theta += float(rng.normal(0.0, 0.06))
        step = speed_um_per_s * dt_s
        pos[i] = pos[i - 1] + np.array([step * np.cos(theta), step * np.sin(theta)])
    return t, pos


__all__ = [
    "ChemotaxisReport",
    "analyze_chemotaxis_track",
    "simulate_biased_run_tumble",
]
