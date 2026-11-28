"""Zero-dependency streaming parsers for FASTA, GFF3, and JSON manifests."""

from __future__ import annotations

from collections.abc import Iterator
import gzip
import io
import json
from pathlib import Path
from typing import Any, TextIO

from xenolocus.core.structures import BiologicalRecord
from xenolocus.exceptions import FileFormatError


def _open_text_maybe_gzip(source: str | Path | TextIO) -> tuple[TextIO, bool]:
    """Open plain-text or ``.gz`` file paths, or pass through an existing TextIO."""
    if hasattr(source, "read"):
        return source, False  # type: ignore[return-value]
    path = Path(source)
    if not path.exists():
        raise FileFormatError(f"Input file does not exist: {path}")
    if path.suffix.lower() == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8"), True
    return path.open(mode="r", encoding="utf-8"), True


def iter_fasta(source: str | Path | TextIO) -> Iterator[BiologicalRecord]:
    """Stream :class:`BiologicalRecord` objects from a FASTA or ``.fasta.gz`` file.

    Handles multi-line wrapped sequences, blank lines, trailing comments, and
    arbitrary whitespace without loading the entire file into memory.

    Parameters
    ----------
    source : str | Path | TextIO
        Filesystem path (plain or gzipped) or open text stream (e.g., ``sys.stdin``).

    Yields
    ------
    BiologicalRecord
        Validated sequence records in file order.

    Raises
    ------
    FileFormatError
        If non-empty sequence data precedes the first ``>`` header or if a
        header has no sequence body.
    """
    handle, should_close = _open_text_maybe_gzip(source)
    try:
        current_id: str | None = None
        current_desc: str = ""
        chunks: list[str] = []
        found_any = False

        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith(">"):
                if current_id is not None:
                    seq = "".join(chunks)
                    if not seq:
                        raise FileFormatError(
                            f"FASTA record '{current_id}' has an empty sequence before line {line_no}."
                        )
                    yield BiologicalRecord(
                        record_id=current_id,
                        sequence=seq,
                        description=current_desc,
                    )
                header = line[1:].strip()
                if not header:
                    raise FileFormatError(f"Malformed empty FASTA header at line {line_no}.")
                parts = header.split(None, 1)
                current_id = parts[0]
                current_desc = parts[1] if len(parts) > 1 else ""
                chunks = []
                found_any = True
            else:
                if current_id is None:
                    raise FileFormatError(
                        f"Unexpected sequence line {line_no} before first '>' FASTA header."
                    )
                chunks.append(line)

        if current_id is not None:
            seq = "".join(chunks)
            if not seq:
                raise FileFormatError(f"Final FASTA record '{current_id}' has an empty sequence.")
            yield BiologicalRecord(
                record_id=current_id,
                sequence=seq,
                description=current_desc,
            )
        elif not found_any:
            raise FileFormatError("Input FASTA stream contains no records.")
    finally:
        if should_close:
            handle.close()


def read_fasta(source: str | Path | TextIO) -> list[BiologicalRecord]:
    """Read all records from a FASTA or gzipped FASTA file into a list."""
    return list(iter_fasta(source))


def parse_fasta_string(fasta_text: str) -> list[BiologicalRecord]:
    """Parse FASTA-formatted text directly from an in-memory string."""
    return list(iter_fasta(io.StringIO(fasta_text)))


def write_fasta(records: list[BiologicalRecord], destination: str | Path, line_width: int = 80) -> Path:
    """Write :class:`BiologicalRecord` objects to a standard wrapped FASTA file."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as fh:
        for rec in records:
            header = f">{rec.record_id}" + (f" {rec.description}" if rec.description else "")
            fh.write(header + "\n")
            seq = rec.sequence
            for i in range(0, len(seq), line_width):
                fh.write(seq[i : i + line_width] + "\n")
    return path


def read_gff3_regions(
    source: str | Path | TextIO,
    *,
    feature_types: set[str] | None = None,
) -> dict[str, list[tuple[int, int, str]]]:
    """Parse genomic intervals from a GFF3 file into 0-based half-open spans.

    Parameters
    ----------
    source : str | Path | TextIO
        Path to a GFF3 or ``.gff3.gz`` file, or open text stream.
    feature_types : set[str] | None, optional
        Optional filter keeping only matching column-3 feature types
        (e.g., ``{"genomic_island", "mobile_genetic_element"}``).

    Returns
    -------
    dict[str, list[tuple[int, int, str]]]
        Mapping ``record_id -> [(start_0based, end_0based, feature_type), ...]``.
    """
    handle, should_close = _open_text_maybe_gzip(source)
    regions: dict[str, list[tuple[int, int, str]]] = {}
    try:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 9:
                raise FileFormatError(
                    f"Malformed GFF3 at line {line_no}: expected 9 tab-separated columns, found {len(cols)}."
                )
            seqid, _, ftype, start_s, end_s = cols[0], cols[1], cols[2], cols[3], cols[4]
            if feature_types is not None and ftype not in feature_types:
                continue
            try:
                start_0 = int(start_s) - 1
                end_0 = int(end_s)
            except ValueError as exc:
                raise FileFormatError(f"Non-integer GFF3 coordinates at line {line_no}.") from exc
            if start_0 < 0 or end_0 <= start_0:
                raise FileFormatError(f"Invalid GFF3 coordinate range [{start_s}, {end_s}] at line {line_no}.")
            regions.setdefault(seqid, []).append((start_0, end_0, ftype))
    finally:
        if should_close:
            handle.close()
    return regions


def read_json_manifest(source: str | Path) -> dict[str, Any]:
    """Load and validate an experiment JSON manifest."""
    path = Path(source)
    if not path.exists():
        raise FileFormatError(f"Manifest file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FileFormatError(f"Invalid JSON manifest '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise FileFormatError(f"JSON manifest '{path}' must be a top-level object.")
    return data


__all__ = [
    "iter_fasta",
    "read_fasta",
    "parse_fasta_string",
    "write_fasta",
    "read_gff3_regions",
    "read_json_manifest",
]
