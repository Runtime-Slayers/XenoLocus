"""XenoLocus v1.0.0: Real-Time Translational Medicine & Quantitative Biology Suite.

Quick Console Usage:
    >>> import xenolocus as xl
    >>> xl.__version__
    '1.0.0'
    >>> xl.snippets.self_test()["status"]
    'PASS'

CLI:
    $ python -m xenolocus self-test

Unifies twenty genuinely underserved medical, clinical-biophysical, and
quantitative biology domains under one lightweight pure-Python namespace
(NumPy, SciPy, Pandas — zero C/C++ build dependencies), fortified with
hospital-grade conformal prediction & SHA-256 audit guardrails (``medguard``):

Real-Time Clinical & Medical Domains:
1.  ``xenolocus.neurodrift``   — Cortical Spreading Depolarizations (CSD) & ICU burst-suppression
2.  ``xenolocus.microvasc``    — Microvascular CTH/OEF_max, glycocalyx PBR & vasomotion
3.  ``xenolocus.autonomix``    — Spontaneous baroreflex sensitivity, heart-rate turbulence & PLV
4.  ``xenolocus.coagflow``     — Point-of-care viscoelastic TEG/ROTEM & fibrinolysis kinetics
5.  ``xenolocus.cryobio``      — Cryopreservation Kedem-Katchalsky osmotic & ice-risk ODEs
6.  ``xenolocus.chronosync``   — Chronotherapy gapped rhythmometry & Kuramoto desynchrony
7.  ``xenolocus.phagedyn``     — Bedside bacteriophage kill-curves, virulence & mutant escape
8.  ``xenolocus.fluxgraph``    — Clinical metabolomics flux bottlenecks & Laplacian heat propagation
9.  ``xenolocus.enzymkin``     — Drug/CYP450 allosteric & substrate-inhibition AICc selection
10. ``xenolocus.chemotax``     — Immune/microbial run-and-tumble chemotaxis biophysics
11. ``xenolocus.epimem``       — Transgenerational epigenetic memory & epipolymorphism entropy
12. ``xenolocus.thermobio``    — Thermal performance curves & Jensen's warming stress

Cross-Scale Quantitative Biology & Bio-Systems:
13. ``xenolocus.phytoelec``    — Plant electrophysiology (AP/VP/SP decomposition & velocity)
14. ``xenolocus.myconet``      — Fungal mycelial electrical spiking & hyphal flow resistance
15. ``xenolocus.ferment``      — Bioreactor growth kinetics & automated diauxic shift detection
16. ``xenolocus.ecotrait``     — Functional trait hypervolumes & keystone species resilience
17. ``xenolocus.pollination``  — Bipartite pollination NODF nestedness, H2' & co-extinction
18. ``xenolocus.allometry``    — Biological scaling, Kleiber's law & Type-II RMA regression
19. ``xenolocus.hgt``          — Reference-free HGT & MGE detection (MSCDT/AMTS-GC/ERSBR)
20. ``xenolocus.proteotensor`` — Twilight-zone remote orthologs via 5-channel wavelet tensors
"""

from xenolocus import (
    allometry,
    autonomix,
    chemotax,
    chronosync,
    coagflow,
    cryobio,
    datasets,
    ecotrait,
    enzymkin,
    epimem,
    ferment,
    fluxgraph,
    hgt,
    io,
    medguard,
    microvasc,
    myconet,
    neurodrift,
    phagedyn,
    phytoelec,
    pollination,
    proteotensor,
    snippets,
    thermobio,
    utils,
)
from xenolocus.core.algorithms import (
    benjamini_hochberg,
    build_similarity_laplacian,
    circular_block_calibration,
    compute_amts_gc,
    compute_mscdt,
    jensen_shannon_distance,
    refine_island_boundaries,
    robust_zscore,
    spectral_graph_diffusion,
)
from xenolocus.core.identifiers import (
    PRESETS,
    ScoringHook,
    XenoLocusDetector,
    identify_hgt,
)
from xenolocus.core.structures import (
    BenchmarkResult,
    BiologicalRecord,
    CohortReport,
    IdentificationHit,
    SignatureTensor,
)
from xenolocus.datasets.synthetic import (
    evaluate_benchmark,
    generate_edge_case_suite,
    load_demo_cohort,
    simulate_bacterial_replicon,
    simulate_benchmark_dataset,
)
from xenolocus.exceptions import (
    BiologicalValidationError,
    ConvergenceFailureError,
    FileFormatError,
    InsufficientSignalError,
    SequenceAlphabetError,
    XenoLocusError,
)
from xenolocus.io.exporters import (
    export_bed,
    export_html_report,
    export_json,
    export_latex_table,
    export_markdown,
    export_tsv,
)
from xenolocus.io.parsers import (
    iter_fasta,
    parse_fasta_string,
    read_fasta,
    read_gff3_regions,
    write_fasta,
)

__version__ = "1.0.0"

MODULES: tuple[str, ...] = (
    "neurodrift",
    "microvasc",
    "autonomix",
    "coagflow",
    "cryobio",
    "chronosync",
    "phagedyn",
    "fluxgraph",
    "enzymkin",
    "chemotax",
    "epimem",
    "thermobio",
    "phytoelec",
    "myconet",
    "ferment",
    "ecotrait",
    "pollination",
    "allometry",
    "hgt",
    "proteotensor",
)

__all__ = [
    "__version__",
    "MODULES",
    # 20 domain subpackages + medguard safety layer
    "medguard",
    "snippets",
    "neurodrift",
    "microvasc",
    "autonomix",
    "coagflow",
    "phytoelec",
    "myconet",
    "cryobio",
    "chronosync",
    "thermobio",
    "fluxgraph",
    "phagedyn",
    "ferment",
    "enzymkin",
    "chemotax",
    "ecotrait",
    "pollination",
    "allometry",
    "epimem",
    "hgt",
    "proteotensor",
    # Shared infrastructure
    "io",
    "datasets",
    "utils",
    # Top-level HGT & shared structures
    "identify_hgt",
    "XenoLocusDetector",
    "PRESETS",
    "ScoringHook",
    "BiologicalRecord",
    "SignatureTensor",
    "IdentificationHit",
    "CohortReport",
    "BenchmarkResult",
    "jensen_shannon_distance",
    "robust_zscore",
    "benjamini_hochberg",
    "compute_mscdt",
    "compute_amts_gc",
    "build_similarity_laplacian",
    "spectral_graph_diffusion",
    "refine_island_boundaries",
    "circular_block_calibration",
    "load_demo_cohort",
    "simulate_bacterial_replicon",
    "simulate_benchmark_dataset",
    "generate_edge_case_suite",
    "evaluate_benchmark",
    "iter_fasta",
    "read_fasta",
    "parse_fasta_string",
    "write_fasta",
    "read_gff3_regions",
    "export_json",
    "export_tsv",
    "export_bed",
    "export_markdown",
    "export_latex_table",
    "export_html_report",
    "XenoLocusError",
    "BiologicalValidationError",
    "SequenceAlphabetError",
    "InsufficientSignalError",
    "ConvergenceFailureError",
    "FileFormatError",
]
