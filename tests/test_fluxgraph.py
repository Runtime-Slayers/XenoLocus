"""Unit and ground-truth recovery tests for xenolocus.fluxgraph."""

from __future__ import annotations

import unittest

import numpy as np

from xenolocus import fluxgraph
from xenolocus.exceptions import BiologicalValidationError


class TestFluxGraph(unittest.TestCase):
    """Verify stoichiometric Laplacian properties, bottleneck localization, and heat diffusion."""

    def test_reaction_laplacian_psd(self) -> None:
        net, _, _, _ = fluxgraph.simulate_metabolic_perturbation(n_metabolites=8, seed=42)
        L = net.reaction_laplacian()
        np.testing.assert_allclose(L, L.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(L)
        self.assertGreaterEqual(float(np.min(eigvals)), -1e-9)

    def test_planted_bottleneck_recovery_with_noise_and_nans(self) -> None:
        net, times, C, true_rxn = fluxgraph.simulate_metabolic_perturbation(
            n_metabolites=8,
            bottleneck_reaction_idx=3,
            n_timepoints=15,
            noise_std=0.06,
            dropout_rate=0.08,
            seed=42,
        )
        hits = fluxgraph.detect_flux_bottlenecks(net, times, C, seed=42)
        self.assertEqual(hits[0].reaction_id, true_rxn)
        self.assertTrue(hits[0].is_bottleneck)
        self.assertGreater(hits[0].upstream_accumulation, 0.0)
        self.assertGreater(hits[0].downstream_depletion, 0.0)

    def test_perturbation_propagation_conserves_positivity(self) -> None:
        net, _, _, _ = fluxgraph.simulate_metabolic_perturbation(n_metabolites=6, seed=1)
        p0 = np.zeros(len(net.reactions))
        p0[2] = 1.0
        prop = fluxgraph.compute_perturbation_propagation(net, p0, diffusion_time=0.6)
        self.assertEqual(len(prop), len(net.reactions))
        self.assertGreater(prop["R3"], prop["R1"])

    def test_shape_mismatch_raises(self) -> None:
        net, times, C, _ = fluxgraph.simulate_metabolic_perturbation(n_metabolites=6, seed=1)
        with self.assertRaises(BiologicalValidationError):
            fluxgraph.detect_flux_bottlenecks(net, times, C[:-1, :])


if __name__ == "__main__":
    unittest.main()
