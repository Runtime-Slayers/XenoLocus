# XenoLocus Documentation

Welcome to **XenoLocus** (`v0.1.0`), a pure-Python computational biology library for reference-free Horizontal Gene Transfer (HGT) and Mobile Genetic Element (MGE) detection.

## Package Architecture

```text
xenolocus
├── core
│   ├── structures.py    # BiologicalRecord, SignatureTensor, IdentificationHit, CohortReport, BenchmarkResult
│   ├── algorithms.py    # MSCDT, AMTS-GC, ERSBR, JSD metric, Laplacian diffusion, circular-block calibration
│   └── identifiers.py   # XenoLocusDetector, PRESETS, identify_hgt()
├── io
│   ├── parsers.py       # Streaming FASTA/FASTA.GZ, GFF3, and JSON manifest parsers
│   └── exporters.py     # JSON, TSV, BED, Markdown, LaTeX, and standalone SVG-embedded HTML reports
├── datasets
│   └── synthetic.py     # Parameterized Markov bacterial chromosome simulator & benchmark engine
├── utils
│   └── validators.py    # IUPAC DNA encoding, array & hyperparameter validation
├── exceptions.py        # Domain-specific exception hierarchy rooted at XenoLocusError
└── cli.py               # Practitioner CLI (identify, simulate, benchmark, report, info)
```

## Quick Navigation

- **Mathematical Foundations:** Read [Theory & Math](theory_and_math.md) for full derivations of MSCDT, AMTS-GC, ERSBR, and complexity bounds.
- **Interactive Tutorials:** Launch `tutorials/01_students_quickstart.ipynb` for guided classroom exercises, or `tutorials/02_research_benchmarks.ipynb` for ablation and scaling studies.
- **CLI & Pipelines:** See `examples/run_practitioner_cli.sh` and `examples/custom_research_pipeline.py`.
