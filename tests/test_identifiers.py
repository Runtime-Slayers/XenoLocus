"""End-to-end identification accuracy and API tests for xenolocus."""

from __future__ import annotations

import unittest

import numpy as np

from xenolocus import (
    BiologicalValidationError,
    XenoLocusDetector,
    evaluate_benchmark,
    generate_edge_case_suite,
    identify_hgt,
    load_demo_cohort,
    simulate_benchmark_dataset,
)


class TestIdentificationEngine(unittest.TestCase):
    """Verify ground-truth island recovery, presets, custom hooks, and edge cases."""

    def test_student_one_liner_on_demo_cohort(self) -> None:
        cohort = load_demo_cohort(seed=42)
        report = identify_hgt(cohort, preset="balanced", seed=42)
        self.assertEqual(len(report.record_summaries), 2)
        self.assertGreaterEqual(len(report), 4)
        df = report.to_dataframe()
        self.assertIn("posterior_probability", df.columns)
        self.assertTrue((df["q_value"] <= 0.05).all())

    def test_standard_benchmark_high_accuracy(self) -> None:
        cohort = simulate_benchmark_dataset(regime="standard", n_records=3, length=100_000, seed=101)
        bm, _ = evaluate_benchmark(cohort, regime_name="standard")
        self.assertGreaterEqual(bm.base_auroc, 0.92)
        self.assertGreaterEqual(bm.island_recall, 0.85)
        self.assertGreaterEqual(bm.island_precision, 0.80)
        self.assertLess(bm.mean_boundary_error_bp, 2500.0)

    def test_cryptic_iso_gc_recovery(self) -> None:
        """Even with ~0% GC shift, dinucleotide/Markov + skew signatures must detect islands."""
        cohort = simulate_benchmark_dataset(regime="cryptic_iso_gc", n_records=2, length=100_000, seed=202)
        det = XenoLocusDetector.from_preset("sensitive", seed=42)
        bm, _ = evaluate_benchmark(cohort, detector=det, regime_name="cryptic_iso_gc")
        self.assertGreaterEqual(bm.base_auroc, 0.85)
        self.assertGreaterEqual(bm.island_recall, 0.65)

    def test_negative_control_low_false_positives(self) -> None:
        cohort = simulate_benchmark_dataset(regime="negative_control", n_records=2, length=80_000, seed=303)
        bm, report = evaluate_benchmark(cohort, regime_name="negative_control")
        self.assertEqual(bm.n_true_islands, 0)
        self.assertLessEqual(len(report), 1)

    def test_custom_research_scoring_hook(self) -> None:
        cohort = load_demo_cohort(seed=7)

        def custom_hook(mscdt_z: np.ndarray, markov_z: np.ndarray, skew_z: np.ndarray) -> np.ndarray:
            return 0.7 * mscdt_z + 0.3 * markov_z

        det = XenoLocusDetector(scoring_hook=custom_hook, seed=7)
        report = det.detect_cohort(cohort)
        self.assertGreaterEqual(len(report), 3)

    def test_edge_case_suite_no_crashes(self) -> None:
        suite = generate_edge_case_suite(seed=11)
        det = XenoLocusDetector.from_preset("balanced", seed=11)
        for name, rec in suite.items():
            hits, sig = det.detect_record(rec)
            self.assertTrue(np.all(np.isfinite(sig.composite_refined)), msg=f"Non-finite scores on {name}")
            for h in hits:
                self.assertGreater(h.end, h.start)

    def test_invalid_preset_raises(self) -> None:
        with self.assertRaises(BiologicalValidationError):
            XenoLocusDetector.from_preset("nonexistent_preset")


if __name__ == "__main__":
    unittest.main()
