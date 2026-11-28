# Changelog

All notable changes to **XenoLocus** will be documented in this file.

## [0.2.0] - 2026-11-27

### Added
- **Cross-Modal Multi-Subpackage Architecture** (`from xenolocus import phytoelec, chronosync, fluxgraph, ecotrait, hgt, proteotensor`):
  - `xenolocus.phytoelec`: Plant electrophysiology Action/Variation/System Potential (AP/VP/SP) morphological decomposition, Whittaker drift removal, and multi-electrode conduction velocity / spatial attenuation estimation.
  - `xenolocus.chronosync`: Uneven/gapped Lomb-Scargle + Cosinor rhythmometry with permutation p-values and multi-tissue Kuramoto phase coherence / internal desynchronization indexing.
  - `xenolocus.fluxgraph`: Kinetic-free metabolic flux bottleneck localization (Tikhonov derivative + UADB scoring with timepoint-permutation null) and reaction-Laplacian heat-kernel perturbation propagation.
  - `xenolocus.ecotrait`: Multidimensional Gaussian-kernel functional trait hypervolumes (FRic, FDis), Sørensen/Jaccard niche overlap, and spectral/secondary-extinction keystone species ranking.
  - `xenolocus.proteotensor`: Twilight-zone (`<25%` identity) remote ortholog ranking via 5-channel Multi-Scale Physicochemical Wavelet Signatures and alignment-free motif discovery.
  - `xenolocus.hgt`: Clean subpackage namespace for the v0.1.0 MSCDT/AMTS-GC/ERSBR HGT detection engine.
- Expanded test suite to 44 unit, mathematical-invariant, ground-truth recovery, I/O, and CLI tests (100% pass).

## [0.1.0] - 2026-11-27

### Added
- Initial release with reference-free HGT & MGE detection (MSCDT, AMTS-GC, ERSBR), native FASTA/GFF3 parsers, HTML/SVG/Markdown/LaTeX/BED exporters, CLI, synthetic benchmarks, and Q1 manuscript.
