"""CLI integration tests for xenolocus.cli."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from xenolocus.cli import main as cli_main


class TestCLI(unittest.TestCase):
    """Verify all CLI subcommands, file outputs, stdin piping, and error exit codes."""

    def test_info_subcommand(self) -> None:
        import xenolocus as xl

        repo_root = Path(__file__).resolve().parents[1]
        self.assertTrue((repo_root / "src" / "xenolocus" / "py.typed").is_file())
        self.assertTrue((repo_root / "src" / "xenolocus" / "__main__.py").is_file())
        self.assertIn(f'version = "{xl.__version__}"', (repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        code = cli_main(["info"])
        self.assertEqual(code, 0)

    def test_simulate_identify_and_report_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fa_path = tdir / "sim.fasta"
            truth_path = tdir / "truth.json"
            out_json = tdir / "hits.json"
            out_html = tdir / "report.html"
            bundle_dir = tdir / "bundle"

            c1 = cli_main(
                [
                    "-q",
                    "simulate",
                    "--out-fasta",
                    str(fa_path),
                    "--out-truth",
                    str(truth_path),
                    "--length",
                    "60000",
                    "--n-islands",
                    "2",
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(c1, 0)
            self.assertTrue(fa_path.exists())
            self.assertTrue(truth_path.exists())

            c2 = cli_main(
                [
                    "-q",
                    "identify",
                    str(fa_path),
                    "--preset",
                    "balanced",
                    "--out-json",
                    str(out_json),
                    "--out-html",
                    str(out_html),
                ]
            )
            self.assertEqual(c2, 0)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertGreaterEqual(data["total_hits"], 1)
            self.assertIn("<svg", out_html.read_text(encoding="utf-8"))

            c3 = cli_main(["-q", "report", str(fa_path), "--out-dir", str(bundle_dir)])
            self.assertEqual(c3, 0)
            self.assertTrue((bundle_dir / "xenolocus_report.html").exists())
            self.assertTrue((bundle_dir / "xenolocus_report.md").exists())
            self.assertTrue((bundle_dir / "xenolocus_hits.bed").exists())

    def test_benchmark_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_bm = Path(tmp) / "bm.json"
            code = cli_main(
                [
                    "-q",
                    "benchmark",
                    "--regime",
                    "standard",
                    "--n-records",
                    "1",
                    "--length",
                    "100000",
                    "--out-json",
                    str(out_bm),
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads(out_bm.read_text(encoding="utf-8"))
            self.assertEqual(len(payload), 1)
            self.assertGreaterEqual(payload[0]["base_auroc"], 0.85)

    def test_stdin_piping_via_subprocess(self) -> None:
        env = dict(os.environ)
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        with tempfile.TemporaryDirectory() as tmp:
            fa_path = Path(tmp) / "pipe.fasta"
            cli_main(["-q", "simulate", "--out-fasta", str(fa_path), "--length", "40000", "--n-islands", "1"])
            fasta_text = fa_path.read_text(encoding="utf-8")

            proc = subprocess.run(
                [sys.executable, "-m", "xenolocus.cli", "identify", "-"],
                input=fasta_text,
                text=True,
                capture_output=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertEqual(len(parsed["record_summaries"]), 1)

    def test_missing_file_returns_nonzero_exit_code(self) -> None:
        code = cli_main(["-q", "identify", "/nonexistent/path/to/genome.fasta"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
