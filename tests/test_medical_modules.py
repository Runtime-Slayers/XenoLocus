"""Verification tests for the novel real-time medical modules & medguard safety layer."""

from __future__ import annotations

import unittest

from xenolocus import autonomix, coagflow, medguard, microvasc, neurodrift
from xenolocus.cli import main as cli_main


class TestMedicalModules(unittest.TestCase):
    """Validate neurodrift, microvasc, autonomix, coagflow, medguard, and BioMorphX-style CLI."""

    def test_medguard_bounds_conformal_and_certificate(self) -> None:
        self.assertAlmostEqual(medguard.verify_bounds("pH", 7.4, 6.8, 7.8), 7.4)
        with self.assertRaises(medguard.ClinicalBoundsError):
            medguard.verify_bounds("pH", 8.5, 6.8, 7.8, "pH")
        band = medguard.conformal_safety_interval([10.0, 20.0], [0.2, 0.5, 0.8, 0.3, 0.9, 0.4, 0.1, 0.6, 0.7], alpha=0.10)
        self.assertGreaterEqual(band["guaranteed_coverage_pct"], 90.0)
        cert = medguard.issue_safety_certificate("icu", {"hr": 80}, {"ok": True})
        self.assertEqual(len(cert.sha256_digest), 64)

    def test_neurodrift_csd_and_bsr(self) -> None:
        _, ecog, eeg = neurodrift.simulate_neuro_icu_stream(n_csd=2, seed=42)
        rep = neurodrift.detect_spreading_depolarizations(ecog, sampling_rate_hz=1.0, eeg_uv=eeg)
        self.assertEqual(rep.n_csd_events, 2)
        self.assertGreater(rep.burst_suppression_ratio_pct, 15.0)
        self.assertGreater(rep.permutation_entropy, 0.4)
        self.assertEqual(rep.safety_certificate.risk_tier, "CRITICAL_RED")

    def test_microvasc_sepsis_vs_healthy(self) -> None:
        tau_s, w_s, q_s = microvasc.simulate_sepsis_microcirculation(septic=True, seed=42)
        tau_h, w_h, q_h = microvasc.simulate_sepsis_microcirculation(septic=False, seed=42)
        rep_s = microvasc.analyze_microcirculation(tau_s, rbc_column_widths_um=w_s, flow_flux_trace=q_s)
        rep_h = microvasc.analyze_microcirculation(tau_h, rbc_column_widths_um=w_h, flow_flux_trace=q_h)
        self.assertGreater(rep_s.relative_heterogeneity_cv, rep_h.relative_heterogeneity_cv)
        self.assertGreater(rep_s.pbr_glycocalyx_um or 0.0, rep_h.pbr_glycocalyx_um or 0.0)
        self.assertTrue(rep_s.shunting_risk)

    def test_autonomix_brs_and_hrt(self) -> None:
        rr_ok, sbp_ok, pvcs_ok, resp_ok = autonomix.simulate_autonomic_telemetry(impaired=False, seed=42)
        rr_bad, sbp_bad, pvcs_bad, resp_bad = autonomix.simulate_autonomic_telemetry(impaired=True, seed=42)
        rep_ok = autonomix.analyze_autonomic_telemetry(rr_ok, sbp_ok, pvc_indices=pvcs_ok, resp_signal=resp_ok)
        rep_bad = autonomix.analyze_autonomic_telemetry(rr_bad, sbp_bad, pvc_indices=pvcs_bad, resp_signal=resp_bad)
        self.assertGreater(rep_ok.brs_ms_per_mmhg, rep_bad.brs_ms_per_mmhg)
        self.assertLess(rep_ok.turbulence_onset_pct or 0.0, 0.0)
        self.assertGreater(rep_ok.turbulence_slope_ms_per_beat or 0.0, 2.5)
        self.assertTrue(rep_bad.autonomic_failure_risk)

    def test_coagflow_teg_phenotypes(self) -> None:
        t_h, a_h = coagflow.simulate_teg_curve(phenotype="hyperfibrinolysis", seed=42)
        prof_h = coagflow.analyze_viscoelastic_coagulation(t_h, a_h)
        self.assertEqual(prof_h.phenotype, "Hyperfibrinolysis")
        self.assertGreater(prof_h.ly30_pct, 7.5)
        self.assertEqual(prof_h.safety_certificate.risk_tier, "CRITICAL_RED")

        t_n, a_n = coagflow.simulate_teg_curve(phenotype="normal", seed=42)
        prof_n = coagflow.analyze_viscoelastic_coagulation(t_n, a_n)
        self.assertEqual(prof_n.phenotype, "Normocoagulable")

    def test_cli_self_test_and_snippets(self) -> None:
        self.assertEqual(cli_main(["self-test"]), 0)
        self.assertEqual(cli_main(["list-snippets"]), 0)
        self.assertEqual(cli_main(["run-snippet", "01_neuro_icu_csd_monitor"]), 0)


if __name__ == "__main__":
    unittest.main()
