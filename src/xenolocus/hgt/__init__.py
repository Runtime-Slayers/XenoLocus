"""Horizontal Gene Transfer (HGT) & Mobile Genetic Element detection subpackage.

Re-exports the MSCDT, AMTS-GC, and ERSBR algorithms and high-level detectors
under the clean ``xenolocus.hgt`` namespace.
"""

from xenolocus.core.algorithms import (
    benjamini_hochberg,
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
from xenolocus.datasets.synthetic import (
    evaluate_benchmark,
    load_demo_cohort,
    simulate_bacterial_replicon,
    simulate_benchmark_dataset,
)

__all__ = [
    "identify_hgt",
    "XenoLocusDetector",
    "PRESETS",
    "ScoringHook",
    "compute_mscdt",
    "compute_amts_gc",
    "spectral_graph_diffusion",
    "refine_island_boundaries",
    "circular_block_calibration",
    "build_similarity_laplacian",
    "jensen_shannon_distance",
    "robust_zscore",
    "benjamini_hochberg",
    "simulate_bacterial_replicon",
    "load_demo_cohort",
    "simulate_benchmark_dataset",
    "evaluate_benchmark",
]
