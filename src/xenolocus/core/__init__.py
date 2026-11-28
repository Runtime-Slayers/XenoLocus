"""Core mathematical algorithms, data structures, and identification engines."""

from xenolocus.core.algorithms import (
    benjamini_hochberg,
    build_kmer_prefix_sums,
    build_similarity_laplacian,
    circular_block_calibration,
    compute_amts_gc,
    compute_mscdt,
    jensen_shannon_distance,
    refine_island_boundaries,
    robust_zscore,
    spectral_graph_diffusion,
)
from xenolocus.core.identifiers import (
    PRESETS,
    ScoringHook,
    XenoLocusDetector,
    identify_hgt,
)
from xenolocus.core.structures import (
    BenchmarkResult,
    BiologicalRecord,
    CohortReport,
    IdentificationHit,
    SignatureTensor,
)

__all__ = [
    "PRESETS",
    "ScoringHook",
    "XenoLocusDetector",
    "identify_hgt",
    "BiologicalRecord",
    "SignatureTensor",
    "IdentificationHit",
    "CohortReport",
    "BenchmarkResult",
    "jensen_shannon_distance",
    "robust_zscore",
    "benjamini_hochberg",
    "build_kmer_prefix_sums",
    "compute_mscdt",
    "compute_amts_gc",
    "build_similarity_laplacian",
    "spectral_graph_diffusion",
    "refine_island_boundaries",
    "circular_block_calibration",
]
