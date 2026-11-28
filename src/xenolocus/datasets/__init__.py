"""Built-in synthetic biological datasets and benchmarking utilities."""

from xenolocus.datasets.synthetic import (
    evaluate_benchmark,
    generate_edge_case_suite,
    load_demo_cohort,
    simulate_bacterial_replicon,
    simulate_benchmark_dataset,
)

__all__ = [
    "simulate_bacterial_replicon",
    "load_demo_cohort",
    "simulate_benchmark_dataset",
    "generate_edge_case_suite",
    "evaluate_benchmark",
]
