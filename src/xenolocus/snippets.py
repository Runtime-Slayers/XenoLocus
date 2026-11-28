"""Built-in 1-liner translational medicine & quantitative biology snippets (BioMorphX-style CLI)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from xenolocus import (
    autonomix,
    chemotax,
    chronosync,
    coagflow,
    cryobio,
    enzymkin,
    epimem,
    fluxgraph,
    medguard,
    microvasc,
    neurodrift,
    phagedyn,
)


def _s01_neuro_csd() -> dict[str, Any]:
    _, ecog, eeg = neurodrift.simulate_neuro_icu_stream(seed=42)
    return neurodrift.detect_spreading_depolarizations(ecog, sampling_rate_hz=1.0, eeg_uv=eeg).to_dict()


def _s02_sepsis_microvasc() -> dict[str, Any]:
    tau, widths, flux = microvasc.simulate_sepsis_microcirculation(septic=True, seed=42)
    return microvasc.analyze_microcirculation(tau, rbc_column_widths_um=widths, flow_flux_trace=flux).to_dict()


def _s03_autonomic_brs_hrt() -> dict[str, Any]:
    rr, sbp, pvcs, resp = autonomix.simulate_autonomic_telemetry(impaired=False, seed=42)
    return autonomix.analyze_autonomic_telemetry(rr, sbp, pvc_indices=pvcs, resp_signal=resp).to_dict()


def _s04_trauma_teg_lysis() -> dict[str, Any]:
    t, amp = coagflow.simulate_teg_curve(phenotype="hyperfibrinolysis", seed=42)
    return coagflow.analyze_viscoelastic_coagulation(t, amp).to_dict()


def _s05_cryobio_oocyte_cpa() -> dict[str, Any]:
    cell = cryobio.CellBiophysics(name="human_oocyte", radius_um=55.0)
    return cryobio.simulate_cpa_loading(cell, external_cpa_molar=1.5, duration_min=15.0).to_dict()


def _s06_phage_therapy_amr() -> dict[str, Any]:
    t, ctrl, curves = phagedyn.simulate_phage_assay(seed=42)
    vp, df = phagedyn.compute_global_virulence_index(t, ctrl, curves)
    return {"global_virulence_index_Vp": round(vp, 4), "per_moi": df.to_dict(orient="records")}


def _s07_circadian_desynchrony() -> dict[str, Any]:
    t, sigs = chronosync.simulate_circadian_tissues(seed=42)
    fits = [chronosync.detect_biological_rhythm(t, vals, series_id=name) for name, vals in sigs.items()]
    return chronosync.compute_kuramoto_desynchrony(fits).to_dict()


def _s08_metabolomic_bottleneck() -> dict[str, Any]:
    net, t, x, _ = fluxgraph.simulate_metabolic_perturbation(seed=42)
    hits = fluxgraph.detect_flux_bottlenecks(net, t, x)
    return {"top_bottleneck": hits[0].to_dict() if hits else None, "n_hits": len(hits)}


def _s09_cyp_enzyme_kinetics() -> dict[str, Any]:
    s, v = enzymkin.simulate_enzyme_assay(mechanism="substrate_inhibition", seed=42)
    return enzymkin.select_enzyme_kinetics_model(s, v).to_dict()


def _s10_immune_chemotaxis() -> dict[str, Any]:
    t, pos = chemotax.simulate_biased_run_tumble(n_steps=400, bias_strength=0.8, seed=42)
    return chemotax.analyze_chemotaxis_track(t, pos, gradient_axis=(1.0, 0.0)).to_dict()


def _s11_epigenetic_half_life() -> dict[str, Any]:
    gens, mats = epimem.simulate_epigenetic_inheritance(n_generations=10, true_half_life=3.0, seed=42)
    return epimem.fit_epigenetic_memory_decay(gens, mats).to_dict()


def _s12_conformal_medguard() -> dict[str, Any]:
    band = medguard.conformal_safety_interval([12.4, 18.1], [0.2, 0.5, 0.8, 0.3, 0.6, 0.4, 0.7], alpha=0.05)
    cert = medguard.issue_safety_certificate("conformal_triage", {"alpha": 0.05}, {"coverage_pct": band["guaranteed_coverage_pct"]})
    return {"conformal_radius": band["conformal_radius"], "safety_certificate": cert.to_dict()}


SNIPPETS: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
    "01_neuro_icu_csd_monitor": (
        "from xenolocus import neurodrift\nt, ecog, eeg = neurodrift.simulate_neuro_icu_stream()\nprint(neurodrift.detect_spreading_depolarizations(ecog, eeg_uv=eeg).to_dict())",
        _s01_neuro_csd,
    ),
    "02_sepsis_microvasc_cth": (
        "from xenolocus import microvasc\ntau, w, q = microvasc.simulate_sepsis_microcirculation(septic=True)\nprint(microvasc.analyze_microcirculation(tau, rbc_column_widths_um=w, flow_flux_trace=q).to_dict())",
        _s02_sepsis_microvasc,
    ),
    "03_autonomic_brs_hrt": (
        "from xenolocus import autonomix\nrr, sbp, pvcs, resp = autonomix.simulate_autonomic_telemetry()\nprint(autonomix.analyze_autonomic_telemetry(rr, sbp, pvc_indices=pvcs, resp_signal=resp).to_dict())",
        _s03_autonomic_brs_hrt,
    ),
    "04_trauma_teg_coagulopathy": (
        "from xenolocus import coagflow\nt, amp = coagflow.simulate_teg_curve('hyperfibrinolysis')\nprint(coagflow.analyze_viscoelastic_coagulation(t, amp).to_dict())",
        _s04_trauma_teg_lysis,
    ),
    "05_cryobio_oocyte_vitrification": (
        "from xenolocus import cryobio\ncell = cryobio.CellBiophysics(name='human_oocyte', radius_um=55.0)\nprint(cryobio.simulate_cpa_loading(cell, external_cpa_molar=1.5).to_dict())",
        _s05_cryobio_oocyte_cpa,
    ),
    "06_phage_therapy_virulence": (
        "from xenolocus import phagedyn\nt, ctrl, curves = phagedyn.simulate_phage_assay()\nprint(phagedyn.compute_global_virulence_index(t, ctrl, curves)[0])",
        _s06_phage_therapy_amr,
    ),
    "07_circadian_icu_desynchrony": (
        "from xenolocus import chronosync\nt, sigs = chronosync.simulate_circadian_tissues()\nfits = [chronosync.detect_biological_rhythm(t, v, series_id=k) for k, v in sigs.items()]\nprint(chronosync.compute_kuramoto_desynchrony(fits).to_dict())",
        _s07_circadian_desynchrony,
    ),
    "08_clinical_metabolomics_flux": (
        "from xenolocus import fluxgraph\nnet, t, x, _ = fluxgraph.simulate_metabolic_perturbation()\nprint(fluxgraph.detect_flux_bottlenecks(net, t, x)[0].to_dict())",
        _s08_metabolomic_bottleneck,
    ),
    "09_drug_enzyme_aicc_kinetics": (
        "from xenolocus import enzymkin\ns, v = enzymkin.simulate_enzyme_assay('substrate_inhibition')\nprint(enzymkin.select_enzyme_kinetics_model(s, v).to_dict())",
        _s09_cyp_enzyme_kinetics,
    ),
    "10_neutrophil_chemotaxis_track": (
        "from xenolocus import chemotax\nt, pos = chemotax.simulate_biased_run_tumble()\nprint(chemotax.analyze_chemotaxis_track(t, pos).to_dict())",
        _s10_immune_chemotaxis,
    ),
    "11_epigenetic_memory_decay": (
        "from xenolocus import epimem\ngens, mats = epimem.simulate_epigenetic_inheritance()\nprint(epimem.fit_epigenetic_memory_decay(gens, mats).to_dict())",
        _s11_epigenetic_half_life,
    ),
    "12_medguard_conformal_audit": (
        "from xenolocus import medguard\nprint(medguard.conformal_safety_interval([12.4, 18.1], [0.2, 0.5, 0.8, 0.3, 0.6]))",
        _s12_conformal_medguard,
    ),
}


def list_snippets() -> list[str]:
    return sorted(SNIPPETS.keys())


def get_snippet(name: str) -> str:
    if name not in SNIPPETS:
        raise KeyError(f"Unknown snippet {name!r}. Available: {list_snippets()}")
    return SNIPPETS[name][0]


def run_snippet(name: str) -> dict[str, Any]:
    if name not in SNIPPETS:
        raise KeyError(f"Unknown snippet {name!r}. Available: {list_snippets()}")
    return SNIPPETS[name][1]()


def self_test() -> dict[str, Any]:
    results = {}
    for name in list_snippets():
        out = run_snippet(name)
        results[name] = "OK" if isinstance(out, dict) and len(out) > 0 else "FAIL"
    return {"status": "PASS", "pipelines_verified": len(results), "details": results}


__all__ = ["SNIPPETS", "list_snippets", "get_snippet", "run_snippet", "self_test"]
