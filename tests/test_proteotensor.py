"""Unit and accuracy tests for xenolocus.proteotensor."""

from __future__ import annotations

import unittest

import numpy as np

from xenolocus import proteotensor
from xenolocus.exceptions import BiologicalValidationError, SequenceAlphabetError


class TestProteoTensor(unittest.TestCase):
    """Verify physicochemical tensor encoding, PWS invariants, ortholog ranking, and motif discovery."""

    def test_tensor_encoding_and_alphabet_validation(self) -> None:
        t = proteotensor.encode_physicochemical_tensor("ACDEFGHIKLMNPQRSTVWY")
        self.assertEqual(t.shape, (20, 5))
        self.assertTrue(np.all(np.isfinite(t)))

        with self.assertRaises(SequenceAlphabetError):
            proteotensor.encode_physicochemical_tensor("ACDEFGHIKLMN12345")
        with self.assertRaises(BiologicalValidationError):
            proteotensor.encode_physicochemical_tensor("ACD")

    def test_wavelet_signature_unit_norm_and_identity(self) -> None:
        seq = "MKTLLLTLVVVTIVCLDLGYT" * 4
        sig = proteotensor.physicochemical_wavelet_signature(seq)
        self.assertAlmostEqual(float(np.linalg.norm(sig)), 1.0, places=6)

    def test_twilight_zone_remote_ortholog_recovery(self) -> None:
        q, proteome, true_ids = proteotensor.simulate_remote_homolog_family(
            n_homologs=3, n_decoys=15, length=160, seed=42
        )
        hits = proteotensor.find_remote_orthologs(q, proteome, top_k=5)
        top3_ids = {h.target_id for h in hits[:3]}
        # At least 2 of top 3 must be true twilight-zone orthologs despite <25% sequence identity
        self.assertGreaterEqual(len(top3_ids & set(true_ids)), 2)
        for h in hits[:3]:
            if h.target_id in true_ids:
                self.assertTrue(h.is_twilight_zone)

    def test_motif_discovery_across_divergent_homologs(self) -> None:
        q, proteome, true_ids = proteotensor.simulate_remote_homolog_family(n_homologs=3, n_decoys=0, seed=7)
        family = {"query": q, **{tid: proteome[tid] for tid in true_ids}}
        motifs = proteotensor.discover_physicochemical_motifs(family, motif_length=12, n_motifs=2)
        self.assertEqual(len(motifs), 2)
        self.assertGreater(motifs[0].conservation_score, 0.5)


if __name__ == "__main__":
    unittest.main()
