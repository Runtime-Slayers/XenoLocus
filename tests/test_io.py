"""Tests for native biological file parsers and multi-format exporters."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from xenolocus import (
    BiologicalRecord,
    FileFormatError,
    export_bed,
    export_html_report,
    export_json,
    export_latex_table,
    export_markdown,
    export_tsv,
    identify_hgt,
    load_demo_cohort,
    parse_fasta_string,
    read_fasta,
    read_gff3_regions,
    write_fasta,
)


class TestIOAndExporters(unittest.TestCase):
    """Verify FASTA/GFF3 streaming parsers and JSON/TSV/BED/MD/LaTeX/HTML exporters."""

    def test_fasta_roundtrip_plain_and_gzip(self) -> None:
        recs = [
            BiologicalRecord("chr1", "ACGT" * 100, "Test chromosome 1"),
            BiologicalRecord("plasmidA", "GGCCAA" * 50, "Test plasmid"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            plain_path = Path(tmp) / "test.fasta"
            gz_path = Path(tmp) / "test.fasta.gz"
            write_fasta(recs, plain_path)
            write_fasta(recs, gz_path)

            loaded_plain = read_fasta(plain_path)
            loaded_gz = read_fasta(gz_path)
            self.assertEqual([r.record_id for r in loaded_plain], ["chr1", "plasmidA"])
            self.assertEqual(loaded_plain[0].sequence, loaded_gz[0].sequence)
            self.assertEqual(loaded_plain[1].description, "Test plasmid")

    def test_malformed_fasta_raises_file_format_error(self) -> None:
        with self.assertRaises(FileFormatError):
            parse_fasta_string("ACGTACGT\n>chr1\nACGT\n")
        with self.assertRaises(FileFormatError):
            parse_fasta_string(">chr1\n>chr2\nACGT\n")
        with self.assertRaises(FileFormatError):
            parse_fasta_string("   \n\n")

    def test_gff3_parser(self) -> None:
        gff = (
            "##gff-version 3\n"
            "chr1\txenolocus\tgenomic_island\t1001\t9000\t.\t+\t.\tID=GI1\n"
            "chr1\txenolocus\tCDS\t1200\t2200\t.\t+\t0\tID=cds1\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "annot.gff3"
            p.write_text(gff, encoding="utf-8")
            regions = read_gff3_regions(p, feature_types={"genomic_island"})
            self.assertEqual(regions["chr1"], [(1000, 9000, "genomic_island")])

    def test_all_exporters_produce_valid_outputs(self) -> None:
        cohort = load_demo_cohort(seed=42)[:1]
        report = identify_hgt(cohort, seed=42)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_json = export_json(report, tdir / "out.json")
            p_tsv = export_tsv(report, tdir / "out.tsv")
            p_bed = export_bed(report, tdir / "out.bed")
            md = export_markdown(report, tdir / "out.md")
            tex = export_latex_table(report, tdir / "out.tex")
            html_doc = export_html_report(report, tdir / "out.html")

            parsed = json.loads(p_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["total_hits"], len(report))
            self.assertTrue(p_tsv.read_text(encoding="utf-8").startswith("hit_id\t"))
            self.assertTrue(len(p_bed.read_text(encoding="utf-8").strip().splitlines()) == len(report))
            self.assertIn("# XenoLocus", md)
            self.assertIn(r"\begin{table}", tex)
            self.assertIn("<svg", html_doc)
            self.assertIn("filterHits()", html_doc)


if __name__ == "__main__":
    unittest.main()
