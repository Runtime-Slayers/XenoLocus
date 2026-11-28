"""Multi-format exporters for XenoLocus reports (JSON, TSV, BED, Markdown, LaTeX, HTML)."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from xenolocus.core.structures import CohortReport, SignatureTensor


def export_json(report: CohortReport, destination: str | Path) -> Path:
    """Write a :class:`CohortReport` to a formatted JSON file."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.to_json(indent=2), encoding="utf-8")
    return path


def export_tsv(report: CohortReport, destination: str | Path) -> Path:
    """Write predicted HGT loci to a tab-separated values (TSV) file."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    report.to_dataframe().to_csv(path, sep="\t", index=False)
    return path


def export_bed(report: CohortReport, destination: str | Path) -> Path:
    """Write predicted HGT loci in standard 6-column UCSC BED format."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for h in report.hits:
        bed_score = int(round(min(1000.0, max(0.0, h.posterior_probability * 1000.0))))
        lines.append(f"{h.record_id}\t{h.start}\t{h.end}\t{h.hit_id}:{h.classification}\t{bed_score}\t.")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def export_markdown(report: CohortReport, destination: str | Path | None = None) -> str:
    """Generate a concise Markdown diagnostic summary report."""
    lines = [
        "# XenoLocus HGT & Mobile Genetic Element Diagnostic Report",
        "",
        f"- **Library Version:** `{report.library_version}`",
        f"- **Generated (UTC):** `{report.created_at}`",
        f"- **Parameter Hash:** `{report.parameter_hash}`",
        f"- **Replicons Analyzed:** {len(report.record_summaries)}",
        f"- **Total Putative HGT Loci:** {len(report.hits)}",
        "",
    ]
    if report.warnings:
        lines.append("## Quality-Control Warnings")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## Replicon Summary")
    lines.append("| Record ID | Length (bp) | Host GC | Hits | HGT Span (bp) | HGT Fraction |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for rs in report.record_summaries:
        lines.append(
            f"| {rs['record_id']} | {rs['length_bp']:,} | {rs['host_gc']:.2%} | "
            f"{rs['n_hits']} | {rs['hgt_bp']:,} | {rs['hgt_fraction']:.2%} |"
        )
    lines.append("")

    lines.append("## Predicted Horizontally Transferred Loci")
    if not report.hits:
        lines.append("_No statistically significant HGT loci detected at the configured FDR threshold._")
    else:
        lines.append(
            "| Hit ID | Record | Start | End | Length (bp) | Peak Z | q-value | Posterior | ΔGC | Classification |"
        )
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for h in report.hits:
            lines.append(
                f"| {h.hit_id} | {h.record_id} | {h.start:,} | {h.end:,} | {h.length:,} | "
                f"{h.peak_score:.2f} | {h.q_value:.4g} | {h.posterior_probability:.3f} | "
                f"{h.delta_gc:+.3f} | {h.classification} |"
            )

    md_text = "\n".join(lines) + "\n"
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md_text, encoding="utf-8")
    return md_text


def export_latex_table(report: CohortReport, destination: str | Path | None = None) -> str:
    """Generate a publication-ready booktabs LaTeX table of detected HGT loci."""
    rows = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Putative horizontally transferred genomic loci identified by XenoLocus.}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Hit ID & Record & Start (bp) & End (bp) & Length (bp) & Peak $Z$ & $q$-value & $P(\mathrm{HGT})$ \\",
        r"\midrule",
    ]
    for h in report.hits:
        rec_esc = h.record_id.replace("_", r"\_")
        hid_esc = h.hit_id.replace("_", r"\_")
        rows.append(
            f"{hid_esc} & {rec_esc} & {h.start:,} & {h.end:,} & {h.length:,} & "
            f"{h.peak_score:.2f} & {h.q_value:.4g} & {h.posterior_probability:.3f} \\\\"
        )
    if not report.hits:
        rows.append(r"\multicolumn{8}{c}{\emph{No significant loci detected}} \\")
    rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex = "\n".join(rows) + "\n"
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tex, encoding="utf-8")
    return tex


def _render_anomaly_svg(
    sig: SignatureTensor,
    hits: list,
    z_threshold: float,
    width: int = 860,
    height: int = 190,
) -> str:
    """Render a crisp, dependency-free inline SVG anomaly track for a replicon."""
    pad_l, pad_r, pad_t, pad_b = 52, 20, 20, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_vals = sig.window_centers.astype(np.float64)
    y_vals = sig.composite_refined.astype(np.float64)
    L = max(float(sig.sequence_length), 1.0)
    y_min = min(-2.0, float(np.min(y_vals)) - 0.5)
    y_max = max(z_threshold + 1.5, float(np.max(y_vals)) + 0.5)
    y_span = max(y_max - y_min, 1e-6)

    def sx(bp: float) -> float:
        return pad_l + (bp / L) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - ((val - y_min) / y_span) * plot_h

    # Downsample polyline cleanly if > 400 windows
    step = max(1, len(x_vals) // 400)
    pts = " ".join(f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in zip(x_vals[::step], y_vals[::step]))

    hit_rects = []
    for h in hits:
        rx = sx(float(h.start))
        rw = max(2.0, sx(float(h.end)) - rx)
        hit_rects.append(
            f'<rect x="{rx:.1f}" y="{pad_t}" width="{rw:.1f}" height="{plot_h}" '
            f'fill="#e63946" fill-opacity="0.18"><title>{html.escape(h.hit_id)}: {h.start:,}-{h.end:,} bp</title></rect>'
        )

    ty = sy(z_threshold)
    zy = sy(0.0)
    svg = f"""<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Anomaly profile for {html.escape(sig.record_id)}">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#fbfcfe" rx="6"/>
  {''.join(hit_rects)}
  <line x1="{pad_l}" y1="{zy:.1f}" x2="{width - pad_r}" y2="{zy:.1f}" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" stroke="#e63946" stroke-width="1.2" stroke-dasharray="5,4"/>
  <polyline fill="none" stroke="#1d4ed8" stroke-width="1.6" points="{pts}"/>
  <text x="{pad_l - 8}" y="{ty + 4:.1f}" font-size="10" text-anchor="end" fill="#b91c1c">Z={z_threshold:.1f}</text>
  <text x="{pad_l - 8}" y="{zy + 4:.1f}" font-size="10" text-anchor="end" fill="#64748b">0</text>
  <text x="{pad_l}" y="{height - 10}" font-size="10" fill="#475569">0 bp</text>
  <text x="{width - pad_r}" y="{height - 10}" font-size="10" text-anchor="end" fill="#475569">{sig.sequence_length:,} bp</text>
  <text x="{width / 2:.1f}" y="{height - 10}" font-size="11" text-anchor="middle" fill="#1e293b" font-weight="600">{html.escape(sig.record_id)} — ERSBR Composite Anomaly Track</text>
</svg>"""
    return svg


def export_html_report(report: CohortReport, destination: str | Path | None = None) -> str:
    """Generate a standalone, dependency-free HTML diagnostic report with inline SVG tracks."""
    z_thresh = float(report.parameters.get("z_threshold", 2.2))

    svg_blocks: list[str] = []
    for rec_id, sig in report.signatures.items():
        rec_hits = [h for h in report.hits if h.record_id == rec_id]
        svg_blocks.append(f'<div class="card">{_render_anomaly_svg(sig, rec_hits, z_thresh)}</div>')

    table_rows: list[str] = []
    for h in report.hits:
        table_rows.append(
            f"<tr><td><strong>{html.escape(h.hit_id)}</strong></td>"
            f"<td>{html.escape(h.record_id)}</td>"
            f"<td class='num'>{h.start:,}</td>"
            f"<td class='num'>{h.end:,}</td>"
            f"<td class='num'>{h.length:,}</td>"
            f"<td class='num'>{h.peak_score:.2f}</td>"
            f"<td class='num'>{h.q_value:.4g}</td>"
            f"<td class='num'>{h.posterior_probability:.3f}</td>"
            f"<td class='num'>{h.delta_gc:+.3f}</td>"
            f"<td><span class='badge'>{html.escape(h.classification)}</span></td></tr>"
        )
    if not table_rows:
        table_rows.append("<tr><td colspan='10' style='text-align:center;color:#64748b;'>No statistically significant HGT loci detected.</td></tr>")

    warn_html = ""
    if report.warnings:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in report.warnings)
        warn_html = f"<div class='warn'><strong>Quality-Control Warnings:</strong><ul>{items}</ul></div>"

    total_bp = sum(r["length_bp"] for r in report.record_summaries)
    total_hgt = sum(r["hgt_bp"] for r in report.record_summaries)
    hgt_pct = (100.0 * total_hgt / total_bp) if total_bp > 0 else 0.0

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>XenoLocus Diagnostic Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; line-height:1.5; }}
  .container {{ max-width: 1040px; margin: 0 auto; }}
  h1 {{ font-size: 1.65rem; margin: 0 0 6px; color: #0f172a; }}
  .meta {{ color: #475569; font-size: 0.9rem; margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 16px; }}
  .kpi .label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; }}
  .kpi .val {{ font-size: 1.4rem; font-weight: 700; color: #1d4ed8; margin-top: 4px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; margin-bottom: 16px; }}
  .warn {{ background: #fffbeb; border: 1px solid #fcd34d; border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; color: #92400e; }}
  input.filter {{ width: 280px; padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 6px; margin-bottom: 12px; font-size: 0.9rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{ background: #eff6ff; color: #1e40af; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; }}
</style>
</head>
<body>
<div class="container">
  <h1>XenoLocus Diagnostic Report</h1>
  <div class="meta">Version {html.escape(report.library_version)} &bull; Generated {html.escape(report.created_at)} &bull; Parameter Hash <code>{html.escape(report.parameter_hash)}</code></div>
  <div class="kpi-grid">
    <div class="kpi"><div class="label">Replicons Analyzed</div><div class="val">{len(report.record_summaries)}</div></div>
    <div class="kpi"><div class="label">Total Sequence</div><div class="val">{total_bp:,} bp</div></div>
    <div class="kpi"><div class="label">Predicted HGT Loci</div><div class="val">{len(report.hits)}</div></div>
    <div class="kpi"><div class="label">Estimated HGT Content</div><div class="val">{hgt_pct:.2f}%</div></div>
  </div>
  {warn_html}
  {''.join(svg_blocks)}
  <div class="card">
    <input class="filter" id="hitFilter" type="search" placeholder="Filter hits by record, ID, or class..." oninput="filterHits()"/>
    <table id="hitsTable">
      <thead>
        <tr>
          <th>Hit ID</th><th>Record</th><th class="num">Start</th><th class="num">End</th>
          <th class="num">Length</th><th class="num">Peak Z</th><th class="num">q-value</th>
          <th class="num">Posterior</th><th class="num">&Delta;GC</th><th>Classification</th>
        </tr>
      </thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </div>
</div>
<script>
function filterHits() {{
  const q = document.getElementById('hitFilter').value.toLowerCase();
  for (const row of document.querySelectorAll('#hitsTable tbody tr')) {{
    row.style.display = row.textContent.toLowerCase().includes(q) ? '' : 'none';
  }}
}}
</script>
</body>
</html>
"""
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc, encoding="utf-8")
    return doc


__all__ = [
    "export_json",
    "export_tsv",
    "export_bed",
    "export_markdown",
    "export_latex_table",
    "export_html_report",
]
