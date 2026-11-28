"""Core domain data structures for XenoLocus.

Provides strongly typed, memory-efficient dataclasses with structural
validation, provenance metadata, and native conversions to dictionaries,
JSON, and Pandas DataFrames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Iterator

import numpy as np
import pandas as pd

from xenolocus.exceptions import BiologicalValidationError


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class BiologicalRecord:
    """Validated nucleotide sequence record representing a chromosome, contig, or plasmid.

    Parameters
    ----------
    record_id : str
        Unique sequence identifier (e.g., GenBank accession or contig ID).
    sequence : str
        Raw nucleotide string (canonical A/C/G/T/U plus optional IUPAC codes).
    description : str, default=""
        Optional free-text header annotation.
    circular : bool, default=False
        Whether the replicon is circular (typical for bacterial chromosomes).
    metadata : dict[str, Any], default_factory=dict
        Arbitrary provenance metadata (organism, strain, ground-truth spans).
    """

    record_id: str
    sequence: str
    description: str = ""
    circular: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise BiologicalValidationError("record_id must be a non-empty string.")
        if not isinstance(self.sequence, str) or not self.sequence.strip():
            raise BiologicalValidationError(f"Record '{self.record_id}' has an empty sequence.")
        self.sequence = "".join(self.sequence.split()).upper()

    def __len__(self) -> int:
        return len(self.sequence)

    @property
    def gc_content(self) -> float:
        """Fraction of canonical bases that are G or C."""
        seq = self.sequence
        g = seq.count("G")
        c = seq.count("C")
        a = seq.count("A")
        t = seq.count("T") + seq.count("U")
        denom = a + c + g + t
        return (g + c) / denom if denom > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize record metadata and summary statistics to a dictionary."""
        return {
            "record_id": self.record_id,
            "description": self.description,
            "length": len(self),
            "gc_content": round(self.gc_content, 6),
            "circular": self.circular,
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class SignatureTensor:
    """Multi-scale compositional and Markov anomaly profile along a replicon.

    Stores window coordinates, scale-resolved Jensen-Shannon divergences,
    Markov transition surprise, GC/AT skew phase disruption, and the
    spectrally refined composite anomaly signal.
    """

    record_id: str
    sequence_length: int
    window_centers: np.ndarray
    window_scales: tuple[int, ...]
    step_size: int
    mscdt_matrix: np.ndarray
    mscdt_zscore: np.ndarray
    markov_surprise_zscore: np.ndarray
    skew_disruption_zscore: np.ndarray
    composite_raw: np.ndarray
    composite_refined: np.ndarray
    local_gc: np.ndarray
    local_gc_skew: np.ndarray
    dinuc_profiles: np.ndarray
    host_gc: float
    created_at: str = field(default_factory=_utc_timestamp)

    def __len__(self) -> int:
        return int(self.window_centers.shape[0])

    def to_dataframe(self) -> pd.DataFrame:
        """Export per-window feature tracks as a tidy Pandas DataFrame."""
        data: dict[str, Any] = {
            "record_id": self.record_id,
            "center_bp": self.window_centers,
            "local_gc": self.local_gc,
            "local_gc_skew": self.local_gc_skew,
            "mscdt_zscore": self.mscdt_zscore,
            "markov_surprise_zscore": self.markov_surprise_zscore,
            "skew_disruption_zscore": self.skew_disruption_zscore,
            "composite_raw": self.composite_raw,
            "composite_refined": self.composite_refined,
        }
        for idx, scale in enumerate(self.window_scales):
            data[f"jsd_scale_{scale}bp"] = self.mscdt_matrix[:, idx]
        return pd.DataFrame(data)


@dataclass(slots=True)
class IdentificationHit:
    """A single predicted horizontally transferred locus or mobile genetic element.

    Coordinates follow standard 0-based half-open Python/BED intervals
    ``[start, end)``.
    """

    hit_id: str
    record_id: str
    start: int
    end: int
    peak_score: float
    mean_score: float
    p_value: float
    q_value: float
    posterior_probability: float
    delta_gc: float
    mean_mscdt_z: float
    mean_markov_z: float
    mean_skew_z: float
    classification: str = "putative_genomic_island"

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise BiologicalValidationError(
                f"Invalid genomic interval [{self.start}, {self.end}) for hit '{self.hit_id}'."
            )

    @property
    def length(self) -> int:
        """Span of the predicted locus in base pairs."""
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        """Serialize this hit to a JSON-compatible dictionary."""
        return {
            "hit_id": self.hit_id,
            "record_id": self.record_id,
            "start": int(self.start),
            "end": int(self.end),
            "length_bp": int(self.length),
            "peak_score": round(float(self.peak_score), 5),
            "mean_score": round(float(self.mean_score), 5),
            "p_value": float(self.p_value),
            "q_value": float(self.q_value),
            "posterior_probability": round(float(self.posterior_probability), 5),
            "delta_gc": round(float(self.delta_gc), 5),
            "mean_mscdt_z": round(float(self.mean_mscdt_z), 5),
            "mean_markov_z": round(float(self.mean_markov_z), 5),
            "mean_skew_z": round(float(self.mean_skew_z), 5),
            "classification": self.classification,
        }


@dataclass(slots=True)
class CohortReport:
    """Aggregated identification results and provenance across one or more replicons."""

    hits: list[IdentificationHit]
    record_summaries: list[dict[str, Any]]
    parameters: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    signatures: dict[str, SignatureTensor] = field(default_factory=dict)
    library_version: str = "0.1.0"
    created_at: str = field(default_factory=_utc_timestamp)
    parameter_hash: str = ""

    def __post_init__(self) -> None:
        if not self.parameter_hash:
            canonical = json.dumps(self.parameters, sort_keys=True, default=str).encode("utf-8")
            self.parameter_hash = hashlib.sha256(canonical).hexdigest()[:12]

    def __len__(self) -> int:
        return len(self.hits)

    def __iter__(self) -> Iterator[IdentificationHit]:
        return iter(self.hits)

    def to_dataframe(self) -> pd.DataFrame:
        """Return all predicted HGT loci as a Pandas DataFrame."""
        if not self.hits:
            return pd.DataFrame(
                columns=[
                    "hit_id",
                    "record_id",
                    "start",
                    "end",
                    "length_bp",
                    "peak_score",
                    "mean_score",
                    "p_value",
                    "q_value",
                    "posterior_probability",
                    "delta_gc",
                    "mean_mscdt_z",
                    "mean_markov_z",
                    "mean_skew_z",
                    "classification",
                ]
            )
        return pd.DataFrame([h.to_dict() for h in self.hits])

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete cohort report (excluding large raw tensors)."""
        return {
            "library_version": self.library_version,
            "created_at": self.created_at,
            "parameter_hash": self.parameter_hash,
            "parameters": dict(self.parameters),
            "warnings": list(self.warnings),
            "record_summaries": list(self.record_summaries),
            "total_hits": len(self.hits),
            "hits": [h.to_dict() for h in self.hits],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the report to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


@dataclass(slots=True)
class BenchmarkResult:
    """Quantitative validation metrics on synthetic or annotated ground-truth cohorts."""

    regime_name: str
    n_records: int
    total_bp: int
    n_true_islands: int
    n_predicted_islands: int
    base_auroc: float
    base_auprc: float
    base_f1: float
    base_mcc: float
    island_precision: float
    island_recall: float
    island_f1: float
    mean_boundary_error_bp: float
    calibration_ece: float
    runtime_seconds: float
    peak_memory_mb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics to a flat dictionary."""
        return {
            "regime_name": self.regime_name,
            "n_records": self.n_records,
            "total_bp": self.total_bp,
            "n_true_islands": self.n_true_islands,
            "n_predicted_islands": self.n_predicted_islands,
            "base_auroc": round(self.base_auroc, 4),
            "base_auprc": round(self.base_auprc, 4),
            "base_f1": round(self.base_f1, 4),
            "base_mcc": round(self.base_mcc, 4),
            "island_precision": round(self.island_precision, 4),
            "island_recall": round(self.island_recall, 4),
            "island_f1": round(self.island_f1, 4),
            "mean_boundary_error_bp": round(self.mean_boundary_error_bp, 1),
            "calibration_ece": round(self.calibration_ece, 4),
            "runtime_seconds": round(self.runtime_seconds, 4),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
        }


__all__ = [
    "BiologicalRecord",
    "SignatureTensor",
    "IdentificationHit",
    "CohortReport",
    "BenchmarkResult",
]
