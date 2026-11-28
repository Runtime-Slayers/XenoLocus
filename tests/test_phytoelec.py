"""Unit and biophysical accuracy tests for xenolocus.phytoelec."""

from __future__ import annotations

import unittest

import numpy as np

from xenolocus import phytoelec
from xenolocus.exceptions import BiologicalValidationError


class TestPhytoElec(unittest.TestCase):
    """Verify plant Action, Variation, and System Potential classification and velocity."""

    def test_decomposes_ap_vp_and_sp_events(self) -> None:
        _, prox, _, true_classes = phytoelec.simulate_plant_electrophysiology(
            duration_s=400.0, sampling_rate_hz=10.0, electrode_distance_cm=4.0, seed=42
        )
        events = phytoelec.decompose_bioelectric_events(prox, sampling_rate_hz=10.0)
        detected_classes = [e.event_class for e in events]
        self.assertEqual(detected_classes, true_classes)
        # Verify biophysical signs: AP/VP positive depolarization, SP negative hyperpolarization
        self.assertGreater(events[0].amplitude_mv, 0.0)
        self.assertGreater(events[1].half_decay_s, events[0].half_decay_s)
        self.assertLess(events[2].amplitude_mv, 0.0)

    def test_conduction_velocity_and_attenuation(self) -> None:
        t, prox, dist, _ = phytoelec.simulate_plant_electrophysiology(
            duration_s=400.0, sampling_rate_hz=10.0, electrode_distance_cm=4.0, seed=42
        )
        # Slice around Action Potential (t=20..80s): velocity ~2.0 cm/s, non-decremental
        sl_ap = slice(200, 800)
        m_ap = phytoelec.estimate_conduction_velocity(
            prox[sl_ap], dist[sl_ap], distance_cm=4.0, sampling_rate_hz=10.0
        )
        self.assertAlmostEqual(m_ap.velocity_cm_per_s, 2.0, delta=0.45)
        self.assertFalse(m_ap.is_decremental)

        # Slice around Variation Potential (t=120..260s): decremental attenuation
        sl_vp = slice(1200, 2600)
        m_vp = phytoelec.estimate_conduction_velocity(
            prox[sl_vp], dist[sl_vp], distance_cm=4.0, sampling_rate_hz=10.0
        )
        self.assertTrue(m_vp.is_decremental)
        self.assertGreater(m_vp.attenuation_constant_per_cm, 0.05)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(BiologicalValidationError):
            phytoelec.decompose_bioelectric_events(np.array([1.0, 2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()
