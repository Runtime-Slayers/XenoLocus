#!/usr/bin/env python3
"""Generate the 6-panel publication-grade XenoLocus v1.0.0 visual showcase."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from xenolocus import autonomix, coagflow, cryobio, microvasc, neurodrift, phagedyn


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=160)
    fig.suptitle(
        "XenoLocus v1.0.0 — Real-Time Translational Medicine & Clinical Biophysics Showcase",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: NeuroDrift — Cortical Spreading Depolarization (CSD) DC Shifts
    ax = axes[0, 0]
    t_n, ecog, _ = neurodrift.simulate_neuro_icu_stream(n_csd=2, seed=42)
    rep_n = neurodrift.detect_spreading_depolarizations(ecog, sampling_rate_hz=1.0)
    ax.plot(t_n / 60.0, ecog, color="#2563EB", lw=1.0, label="DC-ECoG (mV)")
    for ev in rep_n.csd_events:
        ax.axvspan(ev.onset_s / 60.0, (ev.onset_s + ev.duration_s) / 60.0, color="#DC2626", alpha=0.18)
    ax.set_title(f"A. Neuro-ICU Cortical Spreading Depolarization ({rep_n.n_csd_events} CSDs)", fontweight="bold")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("DC Potential (mV)")
    ax.grid(alpha=0.25)

    # Panel B: Microvasc — Sepsis vs Healthy Capillary Transit-Time Heterogeneity
    ax = axes[0, 1]
    tau_s, _, _ = microvasc.simulate_sepsis_microcirculation(septic=True, seed=42)
    tau_h, _, _ = microvasc.simulate_sepsis_microcirculation(septic=False, seed=42)
    rep_s = microvasc.analyze_microcirculation(tau_s)
    rep_h = microvasc.analyze_microcirculation(tau_h)
    ax.hist(tau_h, bins=25, density=True, alpha=0.6, color="#10B981", label=f"Healthy (OEF={rep_h.oef_max:.2f})")
    ax.hist(tau_s, bins=25, density=True, alpha=0.55, color="#EF4444", label=f"Sepsis (OEF={rep_s.oef_max:.2f})")
    ax.set_title("B. Microvascular Capillary Transit-Time Heterogeneity", fontweight="bold")
    ax.set_xlabel("Capillary Transit Time (s)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Autonomix — Heart-Rate Turbulence (HRT) Post-PVC Tachogram
    ax = axes[0, 2]
    rr_ok, _, pvcs_ok, _ = autonomix.simulate_autonomic_telemetry(impaired=False, seed=42)
    rr_bad, _, pvcs_bad, _ = autonomix.simulate_autonomic_telemetry(impaired=True, seed=42)
    beats = np.arange(-2, 17)
    ax.plot(beats, rr_ok[pvcs_ok[0] - 2 : pvcs_ok[0] + 17], "o-", color="#0D9488", lw=1.6, ms=4, label="Healthy HRT")
    ax.plot(beats, rr_bad[pvcs_bad[0] - 2 : pvcs_bad[0] + 17], "s--", color="#EA580C", lw=1.4, ms=4, label="Impaired HRT")
    ax.set_title("C. Autonomic Heart-Rate Turbulence Tachogram", fontweight="bold")
    ax.set_xlabel("Beat Relative to PVC")
    ax.set_ylabel("R-R Interval (ms)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel D: CoagFlow — Viscoelastic TEG Clot Formation & Hyperfibrinolysis
    ax = axes[1, 0]
    for pheno, col, lbl in [
        ("normal", "#10B981", "Normocoagulable"),
        ("hyperfibrinolysis", "#DC2626", "Hyperfibrinolysis (TXA)"),
        ("factor_deficient", "#F59E0B", "Factor Deficient"),
    ]:
        t_c, amp_c = coagflow.simulate_teg_curve(phenotype=pheno, seed=42)
        ax.plot(t_c, amp_c, color=col, lw=1.8, label=lbl)
    ax.set_title("D. Point-of-Care TEG Coagulopathy & Lysis Kinetics", fontweight="bold")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Clot Amplitude (mm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel E: CryoBio — Kedem-Katchalsky CPA Shrink-Swell Volume Trajectory
    ax = axes[1, 1]
    cell = cryobio.CellBiophysics(name="human_oocyte", radius_um=55.0)
    res_c = cryobio.simulate_cpa_loading(cell, external_cpa_molar=1.5, duration_min=15.0)
    ax.plot(res_c.times_min, res_c.relative_volume, color="#7C3AED", lw=2.0, label="V(t)/V0 (1.5M DMSO)")
    ax.axhline(cell.min_safe_vol_frac, color="#DC2626", ls="--", lw=1.1, label="Osmotic Min Limit")
    ax.axhline(1.0, color="#6B7280", ls=":", lw=1.0)
    ax.set_title("E. Clinical Cryobiology Kedem-Katchalsky Volume", fontweight="bold")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Relative Cell Volume (V/V0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel F: PhageDyn — Multi-MOI Bacteriophage Kill Curves
    ax = axes[1, 2]
    t_p, ctrl_p, curves_p = phagedyn.simulate_phage_assay(seed=42)
    ax.plot(t_p, ctrl_p, color="#111827", lw=2.0, label="Untreated MDR Host")
    for moi, col in [(0.01, "#F59E0B"), (0.1, "#3B82F6"), (10.0, "#10B981")]:
        ax.plot(t_p, curves_p[moi], lw=1.6, color=col, label=f"MOI {moi}")
    ax.set_title("F. Personalized Phage Therapy Kill & Escape Curves", fontweight="bold")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("OD600")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "xenolocus_sdk_showcase.png", dpi=180)
    fig.savefig(out_dir / "xenolocus_sdk_showcase.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
