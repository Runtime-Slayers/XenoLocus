"""Unit and functional ecology accuracy tests for xenolocus.ecotrait."""

from __future__ import annotations

import unittest

import numpy as np

from xenolocus import ecotrait
from xenolocus.exceptions import BiologicalValidationError


class TestEcoTrait(unittest.TestCase):
    """Verify trait hypervolume metrics, niche overlap bounds, and keystone identification."""

    def test_hypervolume_and_niche_overlap_bounds(self) -> None:
        ta, tb, _, _, _ = ecotrait.simulate_ecological_communities(n_species=14, n_traits=3, seed=42)
        hv_a = ecotrait.compute_trait_hypervolume(ta, community_id="Forest", seed=42)
        self.assertGreater(hv_a.functional_richness, 0.0)
        self.assertGreater(hv_a.functional_dispersion, 0.0)

        # Self-overlap must be 1.0; shifted communities must have low overlap
        self_ov = ecotrait.compute_niche_overlap(ta, ta, seed=42)
        self.assertAlmostEqual(self_ov.sorensen_overlap, 1.0, places=5)
        self.assertAlmostEqual(self_ov.jaccard_overlap, 1.0, places=5)

        diff_ov = ecotrait.compute_niche_overlap(ta, tb, seed=42)
        self.assertLess(diff_ov.sorensen_overlap, 0.45)
        self.assertGreater(diff_ov.centroid_distance, 2.0)

    def test_keystone_hub_ranked_first(self) -> None:
        _, _, A, names, true_keystone = ecotrait.simulate_ecological_communities(n_species=12, seed=42)
        scores = ecotrait.rank_keystone_resilience(A, species_names=names)
        self.assertEqual(scores[0].species_id, true_keystone)
        self.assertGreaterEqual(scores[0].secondary_extinctions, 5)

    def test_invalid_matrix_raises(self) -> None:
        with self.assertRaises(BiologicalValidationError):
            ecotrait.rank_keystone_resilience(np.ones((3, 4)))


if __name__ == "__main__":
    unittest.main()
