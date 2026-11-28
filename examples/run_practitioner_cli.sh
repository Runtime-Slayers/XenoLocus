#!/usr/bin/env bash
# Practitioner CLI workflow demonstrating simulation, detection, and report bundling.
set -euo pipefail

OUT_DIR="${1:-./xenolocus_demo_output}"
mkdir -p "${OUT_DIR}"

echo "[1/3] Simulating a 120 kb bacterial chromosome with 3 planted HGT islands..."
xenolocus simulate \
  --out-fasta "${OUT_DIR}/sample_isolate.fasta.gz" \
  --out-truth "${OUT_DIR}/ground_truth.json" \
  --length 120000 \
  --host-gc 0.52 \
  --n-islands 3 \
  --seed 42

echo "[2/3] Generating full HTML, Markdown, TSV, BED, and JSON diagnostic report bundle..."
xenolocus report "${OUT_DIR}/sample_isolate.fasta.gz" \
  --out-dir "${OUT_DIR}/report_bundle" \
  --preset balanced \
  --seed 42

echo "[3/3] Running quick synthetic validation benchmark..."
xenolocus benchmark \
  --regime standard \
  --n-records 2 \
  --length 100000 \
  --out-json "${OUT_DIR}/benchmark_metrics.json"

echo "Done! Open ${OUT_DIR}/report_bundle/xenolocus_report.html in any browser."
