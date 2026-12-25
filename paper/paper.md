---
title: 'XenoLocus: A Python SDK for Real-Time Translational Medicine, Clinical Biophysics, and Quantitative Biology'
tags:
  - Python
  - translational medicine
  - clinical biophysics
  - quantitative biology
  - physiological signal processing
  - critical care
  - conformal prediction
authors:
  - name: Boddu Saran
    orcid: 0009-0006-4010-050X
    corresponding: true
    affiliation: 1
  - name: Bhavanam Rajendra Reddy
    # orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, India
    index: 1
date: 25 December 2026
bibliography: paper.bib
---

# Summary

`XenoLocus` (`xenolocus`) is an open-source Python SDK for real-time translational medicine, clinical biophysics, and under-tooled quantitative biology. Built on NumPy, SciPy, and Pandas (with optional Matplotlib visualization), it unifies 20 domain-specific computational modules and a cross-cutting safety layer (`xenolocus.medguard`) into a single installable library and command-line interface (`xenolocus`). Every analytical pipeline enforces hard physiological bounds (`ClinicalBoundsError`), supports distribution-free finite-sample conformal prediction intervals, and issues tamper-evident SHA-256 `SafetyCertificate` audit records.

# Statement of need

Existing open-source biomedical Python ecosystems excel in mainstream workflows—such as sequence alignment in Biopython [@cock2009biopython], single-cell transcriptomics in Scanpy [@wolf2018scanpy], MEG/EEG analysis in MNE-Python [@gramfort2013meg], and general biosignal processing in NeuroKit2 [@makowski2021neurokit2]—but leave specialized real-time clinical physiology and cross-scale quantitative biology fragmented across proprietary bedside firmware, closed analyzers, or ad-hoc MATLAB scripts.

Researchers working on neuro-ICU cortical spreading depolarizations, sepsis microvascular transit-time heterogeneity, viscoelastic trauma coagulopathy, cryopreservation permeability, or personalized phage therapy often lack lightweight, reproducible, pure-Python implementations with built-in safety guardrails. `XenoLocus` fills this gap by providing deterministic, unit-tested APIs and synthetic physiological benchmark generators for clinicians, bioengineers, and quantitative biologists.

# Key Functionality

`XenoLocus` is structured around a pervasive safety architecture and 20 specialized submodules:

- **Clinical Safety & Conformal Audits (`xenolocus.medguard`)**: Enforces physiological input bounds (`ClinicalBoundsError`), computes finite-sample split conformal prediction intervals, and generates SHA-256 `SafetyCertificate` risk tiers (`SAFE_GREEN`, `CAUTION_AMBER`, `CRITICAL_RED`).
- **Critical Care & Clinical Biophysics**:
  - `neurodrift`: DC-ECoG Cortical Spreading Depolarization (CSD) detection, Burst-Suppression Ratio (BSR), and permutation entropy.
  - `microvasc`: Jespersen-Østergaard Capillary Transit-Time Heterogeneity (CTH), maximum oxygen extraction fraction ($\mathrm{OEF}_{\max}$), endothelial glycocalyx PBR shedding, and vasomotion spectral analysis.
  - `autonomix`: Sequence-method Baroreflex Sensitivity (BRS), Schmidt Heart-Rate Turbulence ($T_O$, $T_S$), and Hilbert Phase-Locking Value (PLV).
  - `coagflow`: Automated viscoelastic TEG/ROTEM parameter extraction ($R$, $K$, $\alpha$, $MA$, $G$, $LY30$) with hyperfibrinolysis tranexamic acid (TXA) triage.
  - `cryobio`, `chronosync`, and `phagedyn`: Coupled Kedem-Katchalsky cryoprotectant ODEs, gapped Lomb-Scargle/Cosinor circadian rhythmometry with Kuramoto desynchrony, and microplate phage therapy virulence index ($V_P$) with resistant-mutant regrowth tracking.
- **Quantitative & Systems Biology**: Thirteen additional modules spanning metabolomics flux bottlenecks (`fluxgraph`), non-Michaelis-Menten enzyme kinetics (`enzymkin`), chemotaxis (`chemotax`), epigenetic memory (`epimem`), thermal physiology (`thermobio`), plant and mycelial electrophysiology (`phytoelec`, `myconet`), bioreactor diauxie (`ferment`), functional trait hypervolumes (`ecotrait`), mutualistic pollination networks (`pollination`), allometric scaling (`allometry`), reference-free horizontal gene transfer islands (`hgt`), and alignment-free protein wavelet tensors (`proteotensor`).

![XenoLocus 6-panel visual showcase covering Neuro-ICU CSD detection, Sepsis Microcirculation CTH/PBR, Autonomic BRS/HRT, Viscoelastic TEG Coagulopathy, Cryobiology Permeability, and Phage Virulence.](../examples/xenolocus_sdk_showcase.png)

# Verification and Availability

`XenoLocus` is distributed on PyPI (`pip install xenolocus`) and GitHub under the MIT license, supporting Python 3.10–3.13. The repository includes a 61-test verification suite (`tests/`), multi-OS GitHub Actions CI, built-in synthetic benchmark generators (`src/xenolocus/datasets/`), and a CLI self-test (`xenolocus self-test`).

# Acknowledgements

The authors thank the Runtime-Slayers team at Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, for their contributions to software engineering, testing, and documentation.

# References
