"""Command-Line Interface (CLI) for XenoLocus.

Supports UNIX stdin/stdout piping, batch FASTA analysis, synthetic simulation,
reproducible benchmarking, and automated HTML/Markdown/JSON/TSV/BED reporting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from xenolocus.core.identifiers import PRESETS, XenoLocusDetector
from xenolocus.core.structures import BiologicalRecord
from xenolocus.datasets.synthetic import (
    evaluate_benchmark,
    simulate_bacterial_replicon,
    simulate_benchmark_dataset,
)
from xenolocus.exceptions import XenoLocusError
from xenolocus.io.exporters import (
    export_bed,
    export_html_report,
    export_json,
    export_latex_table,
    export_markdown,
    export_tsv,
)
from xenolocus.io.parsers import read_fasta, write_fasta


def _build_parser() -> argparse.ArgumentParser:
    from xenolocus import __version__

    parser = argparse.ArgumentParser(
        prog="xenolocus",
        description=(
            "XenoLocus: Reference-free Horizontal Gene Transfer (HGT) & "
            "Mobile Genetic Element detection via Multi-Scale Compositional "
            "Divergence Tensors and Spectral Boundary Refinement."
        ),
    )
    parser.add_argument("--version", action="version", version=f"xenolocus {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose stderr diagnostics.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress non-essential stdout messages.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. identify
    p_id = subparsers.add_parser("identify", help="Identify HGT islands in FASTA files or stdin.")
    p_id.add_argument(
        "inputs",
        nargs="+",
        help="Input FASTA/FASTA.GZ file(s), directory, or '-' to read FASTA from stdin.",
    )
    p_id.add_argument("--preset", choices=sorted(PRESETS.keys()), default="balanced", help="Sensitivity preset.")
    p_id.add_argument("--z-threshold", type=float, default=None, help="Override refined anomaly Z threshold.")
    p_id.add_argument("--fdr", type=float, default=None, help="Override Benjamini-Hochberg FDR alpha.")
    p_id.add_argument("--min-island-bp", type=int, default=None, help="Minimum island length in bp.")
    p_id.add_argument("--seed", type=int, default=42, help="Deterministic seed for null calibration.")
    p_id.add_argument("--out-json", type=Path, default=None, help="Write full JSON report to path.")
    p_id.add_argument("--out-tsv", type=Path, default=None, help="Write tabular hits (TSV) to path.")
    p_id.add_argument("--out-bed", type=Path, default=None, help="Write UCSC BED tracks to path.")
    p_id.add_argument("--out-html", type=Path, default=None, help="Write standalone HTML diagnostic report.")
    p_id.add_argument("--out-md", type=Path, default=None, help="Write Markdown diagnostic summary.")
    p_id.add_argument("--out-latex", type=Path, default=None, help="Write publication LaTeX table.")

    # 2. simulate
    p_sim = subparsers.add_parser("simulate", help="Generate synthetic bacterial replicon(s) with planted HGT islands.")
    p_sim.add_argument("--out-fasta", type=Path, required=True, help="Output FASTA (or .fasta.gz) path.")
    p_sim.add_argument("--out-truth", type=Path, default=None, help="Optional JSON file saving planted ground-truth intervals.")
    p_sim.add_argument("--length", type=int, default=120_000, help="Replicon length in bp.")
    p_sim.add_argument("--host-gc", type=float, default=0.52, help="Host GC fraction (0.2–0.8).")
    p_sim.add_argument("--n-islands", type=int, default=3, help="Number of planted HGT islands.")
    p_sim.add_argument("--amelioration", type=float, default=0.0, help="Amelioration rate in [0.0, 1.0).")
    p_sim.add_argument("--seed", type=int, default=42, help="RNG seed.")

    # 3. benchmark
    p_bm = subparsers.add_parser("benchmark", help="Run ground-truth validation benchmarks across synthetic regimes.")
    p_bm.add_argument(
        "--regime",
        choices=["standard", "ameliorated", "cryptic_iso_gc", "high_noise", "negative_control", "all"],
        default="standard",
        help="Synthetic difficulty regime to evaluate.",
    )
    p_bm.add_argument("--n-records", type=int, default=3, help="Number of replicons per regime.")
    p_bm.add_argument("--length", type=int, default=100_000, help="Length of each synthetic replicon (bp).")
    p_bm.add_argument("--preset", choices=sorted(PRESETS.keys()), default="balanced", help="Detector preset.")
    p_bm.add_argument("--seed", type=int, default=100, help="RNG seed.")
    p_bm.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON benchmark metrics.")

    # 4. report
    p_rep = subparsers.add_parser("report", help="Run full detection and emit an HTML + Markdown report bundle.")
    p_rep.add_argument("input_fasta", type=Path, help="Input FASTA or FASTA.GZ file.")
    p_rep.add_argument("--out-dir", type=Path, required=True, help="Output directory for report bundle.")
    p_rep.add_argument("--preset", choices=sorted(PRESETS.keys()), default="balanced", help="Detector preset.")
    p_rep.add_argument("--seed", type=int, default=42, help="RNG seed.")

    # 5. info
    subparsers.add_parser("info", help="Display library version, modules, and sensitivity presets.")

    # 6. BioMorphX-compatible real-time translational snippet & self-test commands
    subparsers.add_parser("self-test", help="Run deterministic self-test across all 12 translational pipelines.")
    subparsers.add_parser("list-snippets", help="List all 12 built-in translational medicine & research snippets.")
    p_show = subparsers.add_parser("show-snippet", help="Print Python code for a specific snippet.")
    p_show.add_argument("name", help="Snippet ID (e.g. 01_neuro_icu_csd_monitor)")
    p_run = subparsers.add_parser("run-snippet", help="Execute a built-in snippet and print JSON output.")
    p_run.add_argument("name", help="Snippet ID")

    return parser


def _load_inputs(inputs: list[str]) -> list[BiologicalRecord]:
    records: list[BiologicalRecord] = []
    for item in inputs:
        if item == "-":
            records.extend(read_fasta(sys.stdin))
            continue
        p = Path(item)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in {".fa", ".fna", ".fasta", ".gz"}:
                    records.extend(read_fasta(child))
        else:
            records.extend(read_fasta(p))
    return records


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit codes (0 = success, non-zero = error)."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "info":
            from xenolocus import MODULES, __version__

            payload = {
                "package": "xenolocus",
                "version": __version__,
                "n_modules": len(MODULES),
                "module_names": list(MODULES),
                "safety_layer": "medguard (ClinicalBoundsError, conformal_safety_interval, SHA-256 SafetyCertificate)",
                "modules": {
                    "neurodrift": "Neuro-ICU Cortical Spreading Depolarization (CSD), BSR & permutation entropy",
                    "microvasc": "Microvascular CTH/OEF_max, endothelial glycocalyx PBR & vasomotion PSD",
                    "autonomix": "Spontaneous Baroreflex Sensitivity (BRS), Heart-Rate Turbulence & PLV",
                    "coagflow": "Point-of-care viscoelastic TEG/ROTEM coagulopathy & fibrinolysis kinetics",
                    "cryobio": "Clinical biobanking Kedem-Katchalsky CPA osmotic & ice-risk ODEs",
                    "chronosync": "Chronotherapy gapped rhythmometry & Kuramoto multi-tissue desynchrony",
                    "phagedyn": "Bedside phage therapy kill-curves, virulence index & mutant escape",
                    "fluxgraph": "Clinical metabolomics flux bottlenecks & Laplacian heat propagation",
                    "enzymkin": "Drug/CYP450 allosteric & substrate-inhibition kinetics AICc selection",
                    "chemotax": "Immune/microbial run-and-tumble chemotaxis trajectory biophysics",
                    "epimem": "Transgenerational epigenetic memory & epipolymorphism entropy",
                    "thermobio": "Thermal performance curves & Jensen's inequality thermal stress",
                    "phytoelec": "Plant electrophysiology (AP/VP/SP decomposition & conduction velocity)",
                    "myconet": "Fungal mycelial electrical spiking & Kirchhoff hyphal transport",
                    "ferment": "Bioreactor growth kinetics & automated diauxic shift detection",
                    "ecotrait": "Functional ecology Gaussian-kernel trait hypervolumes & keystone resilience",
                    "pollination": "Bipartite network NODF nestedness, H2' specialization & co-extinction",
                    "allometry": "Biological scaling, Kleiber's law & Type-II RMA regression",
                    "hgt": "Microbial genomics (reference-free MSCDT/AMTS-GC/ERSBR HGT island detection)",
                    "proteotensor": "Twilight-zone remote orthologs via 5-channel wavelet tensors",
                },
                "presets": PRESETS,
            }
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "self-test":
            from xenolocus.snippets import self_test

            print(json.dumps(self_test(), indent=2))
            return 0

        if args.command == "list-snippets":
            from xenolocus.snippets import list_snippets

            print(json.dumps(list_snippets(), indent=2))
            return 0

        if args.command == "show-snippet":
            from xenolocus.snippets import get_snippet

            print(get_snippet(args.name))
            return 0

        if args.command == "run-snippet":
            from xenolocus.snippets import run_snippet

            print(json.dumps(run_snippet(args.name), indent=2, default=str))
            return 0

        if args.command == "simulate":
            rec = simulate_bacterial_replicon(
                record_id=args.out_fasta.stem.replace(".fasta", ""),
                length=args.length,
                host_gc=args.host_gc,
                n_islands=args.n_islands,
                amelioration_rate=args.amelioration,
                seed=args.seed,
            )
            write_fasta([rec], args.out_fasta)
            if args.out_truth is not None:
                args.out_truth.parent.mkdir(parents=True, exist_ok=True)
                args.out_truth.write_text(json.dumps(rec.metadata, indent=2), encoding="utf-8")
            if not args.quiet:
                print(
                    f"Simulated {len(rec):,} bp replicon with {args.n_islands} planted islands -> {args.out_fasta}"
                )
            return 0

        if args.command == "identify":
            overrides = {}
            if args.z_threshold is not None:
                overrides["z_threshold"] = args.z_threshold
            if args.fdr is not None:
                overrides["fdr_alpha"] = args.fdr
            if args.min_island_bp is not None:
                overrides["min_island_bp"] = args.min_island_bp

            records = _load_inputs(args.inputs)
            detector = XenoLocusDetector.from_preset(args.preset, seed=args.seed, **overrides)
            report = detector.detect_cohort(records, keep_signatures=bool(args.out_html))

            if args.out_json:
                export_json(report, args.out_json)
            if args.out_tsv:
                export_tsv(report, args.out_tsv)
            if args.out_bed:
                export_bed(report, args.out_bed)
            if args.out_html:
                export_html_report(report, args.out_html)
            if args.out_md:
                export_markdown(report, args.out_md)
            if args.out_latex:
                export_latex_table(report, args.out_latex)

            if not args.quiet:
                if not any([args.out_json, args.out_tsv, args.out_bed, args.out_html, args.out_md, args.out_latex]):
                    print(report.to_json(indent=2))
                else:
                    print(
                        f"Analyzed {len(report.record_summaries)} replicon(s); "
                        f"detected {len(report.hits)} putative HGT loci."
                    )
            return 0

        if args.command == "report":
            records = read_fasta(args.input_fasta)
            detector = XenoLocusDetector.from_preset(args.preset, seed=args.seed)
            report = detector.detect_cohort(records, keep_signatures=True)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            export_html_report(report, args.out_dir / "xenolocus_report.html")
            export_markdown(report, args.out_dir / "xenolocus_report.md")
            export_tsv(report, args.out_dir / "xenolocus_hits.tsv")
            export_bed(report, args.out_dir / "xenolocus_hits.bed")
            export_json(report, args.out_dir / "xenolocus_report.json")
            if not args.quiet:
                print(f"Wrote full diagnostic report bundle ({len(report.hits)} hits) to {args.out_dir}")
            return 0

        if args.command == "benchmark":
            regime_list = (
                ["standard", "ameliorated", "cryptic_iso_gc", "high_noise", "negative_control"]
                if args.regime == "all"
                else [args.regime]
            )
            detector = XenoLocusDetector.from_preset(args.preset, seed=args.seed)
            results = []
            for reg in regime_list:
                cohort = simulate_benchmark_dataset(
                    regime=reg,
                    n_records=args.n_records,
                    length=args.length,
                    seed=args.seed,
                )
                bm, _ = evaluate_benchmark(cohort, detector=detector, regime_name=reg)
                results.append(bm.to_dict())

            if args.out_json:
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
            if not args.quiet:
                print(json.dumps(results, indent=2))
            return 0

        return 2
    except XenoLocusError as exc:
        print(f"XenoLocus error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        if args.verbose:
            import traceback

            traceback.print_exc(file=sys.stderr)
        else:
            print(f"Unexpected error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
