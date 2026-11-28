"""Unit and mathematical invariant tests for xenolocus.core.algorithms."""

from __future__ import annotations

import math
import unittest

import numpy as np

from xenolocus.core.algorithms import (
    benjamini_hochberg,
    build_kmer_prefix_sums,
    build_similarity_laplacian,
    circular_block_calibration,
    compute_amts_gc,
    compute_mscdt,
    jensen_shannon_distance,
    robust_zscore,
    spectral_graph_diffusion,
)
from xenolocus.exceptions import (
    BiologicalValidationError,
    SequenceAlphabetError,
)
from xenolocus.utils.validators import validate_dna_sequence


class TestMathematicalInvariants(unittest.TestCase):
    """Verify metric axioms, algebraic invariants, and numerical stability."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(12345)

    def test_jsd_metric_axioms(self) -> None:
        """Square-root JSD must satisfy non-negativity, identity, symmetry, and triangle inequality."""
        p = self.rng.dirichlet(np.ones(16), size=25)
        q = self.rng.dirichlet(np.ones(16), size=25)
        r = self.rng.dirichlet(np.ones(16), size=25)

        d_pp = jensen_shannon_distance(p, p, validate=True)
        d_pq = jensen_shannon_distance(p, q, validate=True)
        d_qp = jensen_shannon_distance(q, p, validate=True)
        d_qr = jensen_shannon_distance(q, r, validate=True)
        d_pr = jensen_shannon_distance(p, r, validate=True)

        # Identity of indiscernibles & non-negativity
        np.testing.assert_allclose(d_pp, 0.0, atol=1e-7)
        self.assertTrue(np.all(d_pq >= 0.0))
        self.assertTrue(np.all(d_pq <= math.sqrt(math.log(2.0)) + 1e-7))

        # Symmetry
        np.testing.assert_allclose(d_pq, d_qp, atol=1e-12)

        # Triangle inequality: d(p, r) <= d(p, q) + d(q, r)
        self.assertTrue(np.all(d_pr <= d_pq + d_qr + 1e-10))

    def test_jsd_handles_zero_entries_without_nan(self) -> None:
        p = np.array([1.0, 0.0, 0.0, 0.0])
        q = np.array([0.0, 1.0, 0.0, 0.0])
        d = float(jensen_shannon_distance(p, q, validate=True))
        self.assertAlmostEqual(d, math.sqrt(math.log(2.0)), places=6)

    def test_robust_zscore_shift_and_scale_invariance(self) -> None:
        x = self.rng.normal(10.0, 3.0, size=200)
        z1, _, _ = robust_zscore(x)
        z2, _, _ = robust_zscore(5.0 * x + 123.4)
        np.testing.assert_allclose(z1, z2, atol=1e-10)

    def test_benjamini_hochberg_bounds_and_monotonicity(self) -> None:
        p = np.array([0.001, 0.02, 0.04, 0.25, 0.80, 0.01])
        q = benjamini_hochberg(p)
        self.assertEqual(q.shape, p.shape)
        self.assertTrue(np.all((q >= 0.0) & (q <= 1.0)))
        self.assertTrue(np.all(q >= p - 1e-12))
        order = np.argsort(p)
        self.assertTrue(np.all(np.diff(q[order]) >= -1e-12))

    def test_similarity_laplacian_symmetry_and_psd(self) -> None:
        profiles = self.rng.dirichlet(np.ones(16), size=40)
        L = build_similarity_laplacian(profiles, radius=3).toarray()
        # Symmetric
        np.testing.assert_allclose(L, L.T, atol=1e-12)
        # Positive semi-definite with eigenvalues in [0, 2]
        eigvals = np.linalg.eigvalsh(L)
        self.assertGreaterEqual(float(np.min(eigvals)), -1e-9)
        self.assertLessEqual(float(np.max(eigvals)), 2.0 + 1e-9)

    def test_spectral_diffusion_identity_and_smoothing(self) -> None:
        profiles = np.tile(np.full((1, 16), 1.0 / 16.0), (50, 1))
        noisy = self.rng.normal(0.0, 1.0, size=50)
        same = spectral_graph_diffusion(noisy, profiles, diffusion_lambda=0.0)
        np.testing.assert_allclose(same, noisy, atol=1e-12)

        smoothed = spectral_graph_diffusion(noisy, profiles, diffusion_lambda=2.0)
        self.assertLess(float(np.var(smoothed)), float(np.var(noisy)))

    def test_prefix_sums_exact_counts(self) -> None:
        seq = "ACGTACGTNNACGT" * 20
        enc = validate_dna_sequence(seq, min_length=50, max_ambiguous_fraction=0.3)
        p1, p2, p3 = build_kmer_prefix_sums(enc)
        # Total valid A, C, G, T should each be 60
        np.testing.assert_array_equal(p1[-1], np.array([60, 60, 60, 60]))
        self.assertGreater(int(np.sum(p2[-1])), 0)
        self.assertGreater(int(np.sum(p3[-1])), 0)

    def test_mscdt_and_amts_deterministic_and_finite(self) -> None:
        bases = np.array(["A", "C", "G", "T"])
        seq = "".join(bases[self.rng.integers(0, 4, size=15_000)].tolist())
        enc = validate_dna_sequence(seq, min_length=1000)
        res = compute_mscdt(enc, window_scales=(1000, 2500), step_size=500)
        self.assertTrue(np.all(np.isfinite(res["mscdt_zscore"])))

        amts = compute_amts_gc(enc, res["window_centers"], base_window=1000)
        self.assertTrue(np.all(np.isfinite(amts["markov_surprise_zscore"])))
        self.assertTrue(np.all(np.isfinite(amts["skew_disruption_zscore"])))

    def test_circular_block_calibration_reproducibility(self) -> None:
        scores = self.rng.normal(0.0, 1.0, size=120)
        scores[40:55] += 4.5
        p1, q1, post1 = circular_block_calibration(scores, [(40, 55)], n_permutations=200, seed=99)
        p2, q2, post2 = circular_block_calibration(scores, [(40, 55)], n_permutations=200, seed=99)
        np.testing.assert_allclose(p1, p2)
        np.testing.assert_allclose(q1, q2)
        np.testing.assert_allclose(post1, post2)
        self.assertLess(float(p1[0]), 0.05)
        self.assertGreater(float(post1[0]), 0.5)

    def test_validator_rejects_bad_inputs(self) -> None:
        with self.assertRaises(BiologicalValidationError):
            validate_dna_sequence("", min_length=10)
        with self.assertRaises(SequenceAlphabetError):
            validate_dna_sequence("ACGT" * 30 + "Z" + "ACGT" * 10, min_length=50)
        with self.assertRaises(SequenceAlphabetError):
            validate_dna_sequence("N" * 80 + "ACGT" * 10, min_length=50, max_ambiguous_fraction=0.25)


if __name__ == "__main__":
    unittest.main()
