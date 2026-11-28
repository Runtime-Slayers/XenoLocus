"""Fungal Mycelial Electrical Spiking & Hyphal Transport Network Analysis.

``xenolocus.myconet`` targets a frontier area with zero existing PyPI tooling:
quantitative analysis of slow-wave extracellular electrical spike trains in
fungi (e.g., *Pleurotus ostreatus*, *Schizophyllum commune*, *Omphalotus*)
paired with graph-theoretic hyphal nutrient-transport resistance modeling.

Core novel algorithms:
1. **Mycelial Spike-Train & Burst-Word Syntax Analyzer:** Detects ultra-slow
   fungal action-like potential spikes (0.05–5 mV, durations of minutes),
   groups spikes into refractory bursts ("fungal words"), and computes
   inter-spike interval (ISI) coefficient of variation, burst-word Shannon
   entropy, and firing-rate stationarity.
2. **Hyphal Effective Resistance & Nutrient-Routing Bottlenecks:** Models a
   mycelial network as a weighted conductance graph (conductance
   :math:`g_{ij} \\propto r_{ij}^4 / L_{ij}` via Hagen-Poiseuille scaling) and
   computes exact Moore-Penrose pseudoinverse effective resistance and edge
   current centrality between nutrient source and sink nodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from xenolocus.exceptions import BiologicalValidationError


@dataclass(slots=True)
class MycelialSpikeReport:
    """Summary of fungal slow-wave electrical spiking and burst-word syntax."""

    n_spikes: int
    n_bursts: int
    mean_amplitude_mv: float
    mean_isi_s: float
    isi_cv: float
    burst_word_entropy_bits: float
    spike_times_s: np.ndarray
    burst_sizes: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_spikes": self.n_spikes,
            "n_bursts": self.n_bursts,
            "mean_amplitude_mv": round(self.mean_amplitude_mv, 4),
            "mean_isi_s": round(self.mean_isi_s, 2),
            "isi_cv": round(self.isi_cv, 4),
            "burst_word_entropy_bits": round(self.burst_word_entropy_bits, 4),
            "burst_sizes": list(self.burst_sizes),
        }


@dataclass(slots=True)
class HyphalTransportMetrics:
    """Effective electrical/hydraulic resistance and critical hyphal transport edges."""

    effective_resistance: float
    source_node: int
    sink_node: int
    edge_currents: list[tuple[int, int, float]]
    bottleneck_edge: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "effective_resistance": round(self.effective_resistance, 5),
            "source_node": self.source_node,
            "sink_node": self.sink_node,
            "bottleneck_edge": self.bottleneck_edge,
            "top_edges": [(u, v, round(c, 5)) for u, v, c in self.edge_currents[:5]],
        }


def analyze_mycelial_spikes(
    voltage_mv: np.ndarray,
    *,
    sampling_rate_hz: float = 1.0,
    z_threshold: float = 4.0,
    min_isi_s: float = 15.0,
    burst_gap_s: float = 180.0,
) -> MycelialSpikeReport:
    """Detect slow-wave fungal electrical spikes and quantify burst-word Shannon entropy.

    Parameters
    ----------
    voltage_mv : np.ndarray
        1D extracellular fungal microelectrode trace in mV.
    sampling_rate_hz : float, default=1.0
        Sampling rate in Hz.
    z_threshold : float, default=4.0
        Robust MAD z-score threshold for spike peaks.
    min_isi_s : float, default=15.0
        Refractory minimum inter-spike interval in seconds.
    burst_gap_s : float, default=180.0
        Maximum silence interval (seconds) grouping spikes into a burst "word".
    """
    v = np.asarray(voltage_mv, dtype=np.float64)
    if v.ndim != 1 or v.size < 30 or not np.all(np.isfinite(v)):
        raise BiologicalValidationError("voltage_mv must be a finite 1D array with >= 30 samples.")
    if sampling_rate_hz <= 0.0:
        raise BiologicalValidationError("sampling_rate_hz must be strictly positive.")

    # Subtract slow median-filtered baseline
    med = float(np.median(v))
    centered = v - med
    mad = max(1.4826 * float(np.median(np.abs(centered))), 1e-5)
    z = np.abs(centered) / mad

    # Local peak detection with refractory period and prominence guard against spike-tail shoulders
    min_dist = max(1, int(round(min_isi_s * sampling_rate_hz)))
    peak_idx, _ = find_peaks(
        z,
        height=z_threshold,
        distance=min_dist,
        prominence=max(2.0, 0.5 * z_threshold),
    )
    peaks = [int(idx) for idx in peak_idx]

    if not peaks:
        return MycelialSpikeReport(
            n_spikes=0,
            n_bursts=0,
            mean_amplitude_mv=0.0,
            mean_isi_s=0.0,
            isi_cv=0.0,
            burst_word_entropy_bits=0.0,
            spike_times_s=np.array([], dtype=np.float64),
            burst_sizes=[],
        )

    spike_t = np.array(peaks, dtype=np.float64) / sampling_rate_hz
    amps = np.abs(centered[peaks])
    isis = np.diff(spike_t)
    mean_isi = float(np.mean(isis)) if isis.size > 0 else 0.0
    isi_cv = float(np.std(isis) / max(mean_isi, 1e-9)) if isis.size > 1 else 0.0

    # Group spikes into burst words separated by > burst_gap_s
    burst_sizes: list[int] = [1]
    for dt in isis:
        if dt <= burst_gap_s:
            burst_sizes[-1] += 1
        else:
            burst_sizes.append(1)

    _, counts = np.unique(burst_sizes, return_counts=True)
    probs = counts / float(np.sum(counts))
    entropy = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))

    return MycelialSpikeReport(
        n_spikes=len(peaks),
        n_bursts=len(burst_sizes),
        mean_amplitude_mv=float(np.mean(amps)),
        mean_isi_s=mean_isi,
        isi_cv=isi_cv,
        burst_word_entropy_bits=entropy,
        spike_times_s=spike_t,
        burst_sizes=burst_sizes,
    )


def compute_hyphal_transport(
    conductance_matrix: np.ndarray,
    *,
    source_node: int,
    sink_node: int,
) -> HyphalTransportMetrics:
    """Compute exact Kirchhoff effective resistance and hyphal current flow bottlenecks.

    Uses the Moore-Penrose pseudoinverse :math:`L^+` of the weighted hyphal
    graph Laplacian to solve for node potentials under unit nutrient/current
    injection at ``source_node`` and extraction at ``sink_node``.
    """
    G = np.asarray(conductance_matrix, dtype=np.float64)
    if G.ndim != 2 or G.shape[0] != G.shape[1] or G.shape[0] < 2:
        raise BiologicalValidationError("conductance_matrix must be a square (N x N) matrix with N >= 2.")
    if np.any(G < 0):
        raise BiologicalValidationError("Conductances must be non-negative.")
    n = G.shape[0]
    if not (0 <= source_node < n and 0 <= sink_node < n) or source_node == sink_node:
        raise BiologicalValidationError("source_node and sink_node must be distinct valid indices.")

    W = 0.5 * (G + G.T)
    np.fill_diagonal(W, 0.0)
    L = np.diag(np.sum(W, axis=1)) - W
    L_pinv = np.linalg.pinv(L)

    b = np.zeros(n, dtype=np.float64)
    b[source_node] = 1.0
    b[sink_node] = -1.0
    potentials = L_pinv @ b
    r_eff = float(potentials[source_node] - potentials[sink_node])

    currents: list[tuple[int, int, float]] = []
    for u in range(n):
        for v in range(u + 1, n):
            if W[u, v] > 0.0:
                flow = abs(float(W[u, v] * (potentials[u] - potentials[v])))
                currents.append((u, v, flow))
    if not currents:
        raise BiologicalValidationError("Hyphal graph has no edges.")
    currents.sort(key=lambda x: -x[2])

    return HyphalTransportMetrics(
        effective_resistance=r_eff,
        source_node=source_node,
        sink_node=sink_node,
        edge_currents=currents,
        bottleneck_edge=(currents[0][0], currents[0][1]),
    )


def simulate_mycelial_recording(
    *,
    duration_s: float = 3600.0,
    sampling_rate_hz: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a 1-hour fungal spike-train recording and a 6-node hyphal transport graph."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sampling_rate_hz))
    t = np.arange(n, dtype=np.float64) / sampling_rate_hz
    v = rng.normal(0.0, 0.08, size=n)

    # Plant 4 distinct burst words: sizes [2, 3, 1, 4]
    burst_onsets = [250.0, 1100.0, 2100.0, 2850.0]
    burst_counts = [2, 3, 1, 4]
    for onset, cnt in zip(burst_onsets, burst_counts):
        for k in range(cnt):
            center = onset + k * 65.0
            v += 1.4 * np.exp(-0.5 * ((t - center) / 8.0) ** 2)

    # 6-node hyphal network with a single bridge bottleneck edge (2, 3)
    G = np.zeros((6, 6), dtype=np.float64)
    edges = [(0, 1, 2.0), (0, 2, 1.5), (1, 2, 1.8), (2, 3, 0.6), (3, 4, 2.0), (3, 5, 1.5), (4, 5, 1.8)]
    for u, w_node, cond in edges:
        G[u, w_node] = G[w_node, u] = cond
    return t, v, G


__all__ = [
    "MycelialSpikeReport",
    "HyphalTransportMetrics",
    "analyze_mycelial_spikes",
    "compute_hyphal_transport",
    "simulate_mycelial_recording",
]
