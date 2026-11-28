"""Unit and rhythmometry accuracy tests for xenolocus.chronosync."""

from __future__ import annotations

import unittest

import numpy as np

from xenolocus import chronosync
from xenolocus.exceptions import BiologicalValidationError


class TestChronoSync(unittest.TestCase):
    """Verify uneven/gapped rhythm detection and Kuramoto multi-tissue phase desynchrony."""

    def test_recovers_circadian_period_and_phase_with_missing_data(self) -> None:
        times, tissues = chronosync.simulate_circadian_tissues(
            n_hours=72.0,
            n_points=45,
            period_hours=24.0,
            tissue_phase_shifts_hours={"SCN": 2.0, "Liver": 8.0, "Heart": 14.0},
            dropout_fraction=0.15,
            seed=42,
        )
        fits = [
            chronosync.detect_biological_rhythm(times, y, series_id=name, seed=42)
            for name, y in tissues.items()
        ]
        for fit in fits:
            self.assertTrue(fit.is_rhythmic)
            self.assertAlmostEqual(fit.period_hours, 24.0, delta=1.2)
            self.assertGreater(fit.r_squared, 0.75)

        desync = chronosync.compute_kuramoto_desynchrony(fits)
        # Dispersed phases (2h, 8h, 14h) should yield elevated desynchrony > 0.3
        self.assertGreater(desync.desynchrony_index, 0.30)
        self.assertLessEqual(desync.kuramoto_coherence, 0.70)

    def test_synchronized_tissues_yield_high_kuramoto_coherence(self) -> None:
        times, tissues = chronosync.simulate_circadian_tissues(
            tissue_phase_shifts_hours={"SCN": 4.0, "Liver": 4.3, "Heart": 3.8},
            dropout_fraction=0.05,
            seed=7,
        )
        fits = [
            chronosync.detect_biological_rhythm(times, y, series_id=name, seed=7)
            for name, y in tissues.items()
        ]
        sync = chronosync.compute_kuramoto_desynchrony(fits)
        self.assertGreater(sync.kuramoto_coherence, 0.92)
        self.assertLess(sync.desynchrony_index, 0.08)

    def test_white_noise_not_rhythmic(self) -> None:
        rng = np.random.default_rng(99)
        t = np.linspace(0.0, 72.0, 40)
        y = rng.normal(0.0, 1.0, size=40)
        fit = chronosync.detect_biological_rhythm(t, y, seed=99)
        self.assertFalse(fit.is_rhythmic)

    def test_too_few_points_raises(self) -> None:
        with self.assertRaises(BiologicalValidationError):
            chronosync.detect_biological_rhythm(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 1.0]))


if __name__ == "__main__":
    unittest.main()
