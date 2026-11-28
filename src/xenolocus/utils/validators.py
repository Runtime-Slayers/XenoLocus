"""Defensive biological and numerical input validators for XenoLocus."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np

from xenolocus.exceptions import (
    BiologicalValidationError,
    InsufficientSignalError,
    SequenceAlphabetError,
)

# Standard IUPAC nucleotide alphabet (uppercase)
CANONICAL_BASES: frozenset[str] = frozenset({"A", "C", "G", "T"})
IUPAC_AMBIGUOUS_BASES: frozenset[str] = frozenset(
    {"N", "R", "Y", "S", "W", "K", "M", "B", "D", "H", "V", "U"}
)
ALLOWED_DNA_CHARS: frozenset[str] = CANONICAL_BASES | IUPAC_AMBIGUOUS_BASES

# Vectorized ASCII lookup table: A->0, C->1, G->2, T/U->3, ambiguous->-1, invalid->-2
_ASCII_MAP: np.ndarray = np.full(256, -2, dtype=np.int8)
for _ch, _code in [
    ("A", 0), ("a", 0),
    ("C", 1), ("c", 1),
    ("G", 2), ("g", 2),
    ("T", 3), ("t", 3),
    ("U", 3), ("u", 3),
]:
    _ASCII_MAP[ord(_ch)] = _code
for _ch in IUPAC_AMBIGUOUS_BASES - {"U"}:
    _ASCII_MAP[ord(_ch)] = -1
    _ASCII_MAP[ord(_ch.lower())] = -1


def validate_dna_sequence(
    sequence: str,
    *,
    min_length: int = 100,
    max_ambiguous_fraction: float = 0.25,
    record_id: str = "<unnamed>",
) -> np.ndarray:
    """Validate and encode a DNA sequence into a contiguous ``int8`` array.

    Canonical bases are mapped as ``A=0, C=1, G=2, T/U=3``; IUPAC ambiguity
    codes (``N, R, Y, S, W, K, M, B, D, H, V``) are mapped to ``-1`` and
    excluded from k-mer counts without crashing downstream kernels.

    Parameters
    ----------
    sequence : str
        Raw nucleotide sequence string (whitespace is stripped automatically).
    min_length : int, default=100
        Minimum allowed sequence length in base pairs.
    max_ambiguous_fraction : float, default=0.25
        Maximum tolerated fraction of non-ACGT IUPAC ambiguous characters.
    record_id : str, default="<unnamed>"
        Identifier included in error messages for rapid troubleshooting.

    Returns
    -------
    np.ndarray
        1D ``np.int8`` array of length ``L`` with values in ``{-1, 0, 1, 2, 3}``.

    Raises
    ------
    BiologicalValidationError
        If ``sequence`` is not a string or is shorter than ``min_length``.
    SequenceAlphabetError
        If illegal characters are present or ambiguous bases exceed the threshold.
    InsufficientSignalError
        If fewer than ``min_length // 2`` canonical bases remain.
    """
    if not isinstance(sequence, str):
        raise BiologicalValidationError(
            f"Record '{record_id}': expected a string sequence, got {type(sequence).__name__}."
        )

    cleaned = "".join(sequence.split())
    if len(cleaned) == 0:
        raise BiologicalValidationError(
            f"Record '{record_id}': nucleotide sequence is empty. Provide a non-empty FASTA or DNA string."
        )
    if len(cleaned) < min_length:
        raise BiologicalValidationError(
            f"Record '{record_id}': sequence length ({len(cleaned)} bp) is shorter than "
            f"the required minimum ({min_length} bp). Reduce window_scales or provide a longer contig."
        )

    raw_bytes = np.frombuffer(cleaned.encode("ascii", errors="replace"), dtype=np.uint8)
    encoded = _ASCII_MAP[raw_bytes]

    invalid_mask = encoded == -2
    if np.any(invalid_mask):
        bad_idx = int(np.argmax(invalid_mask))
        bad_char = cleaned[bad_idx]
        raise SequenceAlphabetError(
            f"Record '{record_id}': illegal character {bad_char!r} at 0-based position {bad_idx}. "
            "Only canonical DNA/RNA bases (A, C, G, T, U) and IUPAC ambiguity codes are supported."
        )

    ambig_count = int(np.sum(encoded == -1))
    ambig_frac = ambig_count / len(encoded)
    if ambig_frac > max_ambiguous_fraction:
        raise SequenceAlphabetError(
            f"Record '{record_id}': ambiguous base fraction ({ambig_frac:.1%}) exceeds maximum "
            f"allowed ({max_ambiguous_fraction:.1%}). Filter low-quality contigs or raise max_ambiguous_fraction."
        )

    valid_count = len(encoded) - ambig_count
    if valid_count < max(32, min_length // 2):
        raise InsufficientSignalError(
            f"Record '{record_id}': only {valid_count} canonical bases available; "
            "insufficient compositional signal for reliable estimation."
        )

    return encoded


def validate_window_scales(
    window_scales: Sequence[int],
    step_size: int,
    sequence_length: int,
) -> tuple[int, ...]:
    """Validate multi-scale sliding window parameters against sequence length.

    Parameters
    ----------
    window_scales : Sequence[int]
        Window sizes in base pairs (e.g., ``(2000, 5000, 10000)``).
    step_size : int
        Stride between adjacent evaluation windows in base pairs.
    sequence_length : int
        Length of the target sequence in base pairs.

    Returns
    -------
    tuple[int, ...]
        Sorted unique tuple of valid integer window scales.

    Raises
    ------
    BiologicalValidationError
        If scales are empty, non-positive, larger than ``sequence_length``, or
        if ``step_size`` is invalid.
    """
    if not window_scales:
        raise BiologicalValidationError("window_scales must contain at least one positive integer.")
    if not isinstance(step_size, (int, np.integer)) or int(step_size) <= 0:
        raise BiologicalValidationError(f"step_size must be a positive integer, got {step_size!r}.")

    scales = sorted({int(w) for w in window_scales})
    if any(w < 64 for w in scales):
        raise BiologicalValidationError(
            f"All window_scales must be >= 64 bp for stable k-mer frequency estimation; got {scales}."
        )
    if scales[-1] > sequence_length:
        raise BiologicalValidationError(
            f"Largest window scale ({scales[-1]} bp) exceeds sequence length ({sequence_length} bp). "
            "Provide a longer sequence or smaller window_scales."
        )
    if int(step_size) > scales[0]:
        raise BiologicalValidationError(
            f"step_size ({step_size} bp) must not exceed the smallest window scale ({scales[0]} bp)."
        )
    return tuple(scales)


def validate_probability_array(
    arr: np.ndarray,
    *,
    name: str = "distribution",
    atol: float = 1e-5,
) -> np.ndarray:
    """Validate that an array contains finite, non-negative probability vectors.

    Parameters
    ----------
    arr : np.ndarray
        1D or 2D array whose last axis sums to 1.
    name : str, default="distribution"
        Label used in diagnostic error messages.
    atol : float, default=1e-5
        Absolute tolerance for unit-sum verification.

    Returns
    -------
    np.ndarray
        Validated ``float64`` array.
    """
    out = np.asarray(arr, dtype=np.float64)
    if out.size == 0:
        raise BiologicalValidationError(f"{name}: array cannot be empty.")
    if not np.all(np.isfinite(out)):
        raise BiologicalValidationError(f"{name}: array contains NaN or Inf values.")
    if np.any(out < -atol):
        raise BiologicalValidationError(f"{name}: probability entries must be non-negative.")
    row_sums = np.sum(out, axis=-1)
    if not np.allclose(row_sums, 1.0, atol=atol):
        raise BiologicalValidationError(
            f"{name}: probability vectors must sum to 1.0 along the last axis (min={row_sums.min():.6f}, max={row_sums.max():.6f})."
        )
    return np.clip(out, 0.0, 1.0)


def validate_unit_interval(value: float, name: str, *, inclusive_low: bool = True, inclusive_high: bool = True) -> float:
    """Validate a scalar hyperparameter lies within [0, 1] (or open variants)."""
    if not isinstance(value, (int, float, np.number)) or not np.isfinite(float(value)):
        raise BiologicalValidationError(f"{name} must be a finite real number, got {value!r}.")
    val = float(value)
    low_ok = (val >= 0.0) if inclusive_low else (val > 0.0)
    high_ok = (val <= 1.0) if inclusive_high else (val < 1.0)
    if not (low_ok and high_ok):
        lb = "[" if inclusive_low else "("
        rb = "]" if inclusive_high else ")"
        raise BiologicalValidationError(f"{name} must lie in {lb}0.0, 1.0{rb}, got {val}.")
    return val


__all__ = [
    "CANONICAL_BASES",
    "IUPAC_AMBIGUOUS_BASES",
    "ALLOWED_DNA_CHARS",
    "validate_dna_sequence",
    "validate_window_scales",
    "validate_probability_array",
    "validate_unit_interval",
]
