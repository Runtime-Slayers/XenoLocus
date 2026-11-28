"""Comprehensive unit and ground-truth recovery tests for the 10 frontier v0.3.0 subpackages."""

from __future__ import annotations

import unittest

import numpy as np

from xenolocus import (
    MODULES,
    allometry,
    chemotax,
    cryobio,
    enzymkin,
    epimem,
    ferment,
    myconet,
    phagedyn,
    pollination,
    thermobio,
)


class TestFrontierModules(unittest.TestCase):
    """Verify accuracy, invariants, and edge cases across all 10 new frontier subpackages."""

    def test_all_20_modules_exposed(self) -> None:
        self.assertEqual(len(MODULES), 20)

    def test_myconet_spikes_and_hyphal_bottleneck(self) -> None:
        _, v, G = myconet.simulate_mycelial_recording(seed=42)
        rep = myconet.analyze_mycelial_spikes(v, sampling_rate_hz=1.0)
        self.assertEqual(rep.n_spikes, 10)
        self.assertEqual(rep.n_bursts, 4)
        self.assertEqual(rep.burst_sizes, [2, 3, 1, 4])
        self.assertGreater(rep.burst_word_entropy_bits, 1.5)

        tr = myconet.compute_hyphal_transport(G, source_node=0, sink_node=5)
        self.assertEqual(tr.bottleneck_edge, (2, 3))
        self.assertGreater(tr.effective_resistance, 1.0)

    def test_cryobio_osmotic_shrink_swell_and_cooling_window(self) -> None:
        cell = cryobio.CellBiophysics(name="human_oocyte", radius_um=55.0)
        res = cryobio.simulate_cpa_loading(cell, external_cpa_molar=1.5, duration_min=15.0)
        # Classic shrink-then-swell curve during permeating CPA loading
        self.assertLess(res.min_relative_volume, 0.90)
        self.assertGreater(float(res.relative_volume[-1]), res.min_relative_volume)

        df = cryobio.evaluate_cooling_rate_window(cell, np.array([0.1, 1.0, 5.0, 20.0, 100.0]))
        self.assertEqual(len(df), 5)
        self.assertTrue((df["predicted_survival"] >= 0.0).all())

    def test_thermobio_tpc_fit_and_jensen_stress(self) -> None:
        temps, rates = thermobio.simulate_thermal_experiment(t_min=8.0, t_max=38.0, seed=42)
        fit = thermobio.fit_thermal_performance_curve(temps, rates)
        self.assertGreater(fit.r_squared, 0.90)
        self.assertGreater(fit.t_opt_c, 25.0)
        self.assertLess(fit.t_opt_c, 36.0)

        stress = thermobio.jensen_warming_stress(fit, mean_habitat_temp_c=fit.t_opt_c - 1.0, warming_delta_c=3.0)
        self.assertLess(stress["warming_relative_change"], 0.0)

    def test_phagedyn_virulence_index_and_resistance_escape(self) -> None:
        t, ctrl, curves = phagedyn.simulate_phage_assay(seed=42)
        vp, df = phagedyn.compute_global_virulence_index(t, ctrl, curves)
        self.assertGreater(vp, 0.55)
        self.assertLessEqual(vp, 1.0)
        self.assertEqual(len(df), 4)
        # Low MOI (0.01) should show resistance regrowth
        self.assertTrue(bool(df.loc[df["moi"] == 0.01, "resistance_regrowth_detected"].iloc[0]))

    def test_pollination_nested_vs_specialist(self) -> None:
        nested_web = pollination.simulate_pollination_web(nested=True, seed=42)
        spec_web = pollination.simulate_pollination_web(nested=False, seed=42)

        m_nest = pollination.analyze_pollination_network(nested_web, seed=42)
        m_spec = pollination.analyze_pollination_network(spec_web, seed=42)
        self.assertGreater(m_nest.nodf_nestedness, m_spec.nodf_nestedness)
        self.assertGreater(m_spec.h2_specialization, m_nest.h2_specialization)
        self.assertGreater(m_nest.coextinction_robustness, m_spec.coextinction_robustness)

    def test_ferment_detects_diauxic_vs_monophasic(self) -> None:
        t_d, y_d = ferment.simulate_diauxic_fermentation(include_diauxic=True, seed=42)
        res_d = ferment.analyze_growth_curve(t_d, y_d)
        self.assertTrue(res_d.diauxic_shift_detected)
        self.assertIsNotNone(res_d.diauxic_shift_time_hours)

        t_m, y_m = ferment.simulate_diauxic_fermentation(include_diauxic=False, seed=42)
        res_m = ferment.analyze_growth_curve(t_m, y_m)
        self.assertFalse(res_m.diauxic_shift_detected)
        self.assertGreater(res_m.mu_max_per_hour, 0.1)

    def test_chemotax_biased_drift_and_tumbles(self) -> None:
        t, pos = chemotax.simulate_biased_run_tumble(n_steps=400, bias_strength=0.8, seed=42)
        rep = chemotax.analyze_chemotaxis_track(t, pos, gradient_axis=(1.0, 0.0))
        self.assertGreater(rep.n_tumbles, 5)
        self.assertGreater(rep.chemotactic_drift_um_per_s, 0.0)
        self.assertGreater(rep.chemotactic_index, 0.0)

    def test_allometry_recovers_kleiber_exponent(self) -> None:
        mass, bmr = allometry.simulate_kleiber_dataset(n_species=50, true_exponent=0.75, seed=42)
        fit = allometry.fit_allometric_scaling(mass, bmr, method="rma", null_exponent=0.75, seed=42)
        self.assertAlmostEqual(fit.exponent_b, 0.75, delta=0.04)
        self.assertGreater(fit.p_value_vs_null, 0.05)

    def test_enzymkin_selects_true_mechanism_via_aicc(self) -> None:
        for mech in ["michaelis_menten", "hill_allosteric", "substrate_inhibition"]:
            s, v = enzymkin.simulate_enzyme_assay(mechanism=mech, noise_std=0.008, seed=42)
            sel = enzymkin.select_enzyme_kinetics_model(s, v)
            self.assertEqual(sel.best_model, mech)
            self.assertGreater(sel.r_squared, 0.95)

    def test_epimem_epipolymorphism_and_half_life(self) -> None:
        gens, mats = epimem.simulate_epigenetic_inheritance(n_generations=10, true_half_life=3.0, seed=42)
        rep = epimem.fit_epigenetic_memory_decay(gens, mats)
        self.assertAlmostEqual(rep.memory_half_life_generations, 3.0, delta=0.9)
        self.assertGreater(rep.r_squared, 0.90)


if __name__ == "__main__":
    unittest.main()
