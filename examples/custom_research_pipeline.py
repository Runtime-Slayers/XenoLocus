"""Researcher workflow: custom scoring hook, ablation, and SignatureTensor export."""

from __future__ import annotations

import numpy as np

from xenolocus import (
    XenoLocusDetector,
    evaluate_benchmark,
    export_latex_table,
    simulate_benchmark_dataset,
)


def nonlinear_synergy_hook(
    mscdt_z: np.ndarray,
    markov_z: np.ndarray,
    skew_z: np.ndarray,
) -> np.ndarray:
    """Custom scoring kernel emphasizing concordant MSCDT + Markov anomalies."""
    concordance_boost = np.sqrt(np.maximum(mscdt_z, 0.0) * np.maximum(markov_z, 0.0))
    return 0.45 * mscdt_z + 0.30 * markov_z + 0.15 * skew_z + 0.10 * concordance_boost


def main() -> None:
    cohort = simulate_benchmark_dataset(regime="cryptic_iso_gc", n_records=3, length=120_000, seed=2026)

    detector = XenoLocusDetector(
        window_scales=(2000, 5000, 10000),
        step_size=500,
        diffusion_lambda=1.5,
        scoring_hook=nonlinear_synergy_hook,
        seed=2026,
    )

    metrics, report = evaluate_benchmark(cohort, detector=detector, regime_name="cryptic_iso_gc_custom")
    print("Benchmark Summary:")
    for k, v in metrics.to_dict().items():
        print(f"  {k}: {v}")

    # Inspect per-window feature tensor for first replicon
    first_sig = next(iter(report.signatures.values()))
    print("\nSignatureTensor preview (first 5 windows):")
    print(first_sig.to_dataframe().head(5))

    # Print publication-ready LaTeX table
    print("\nLaTeX Table Snippet:")
    print(export_latex_table(report))


if __name__ == "__main__":
    main()
