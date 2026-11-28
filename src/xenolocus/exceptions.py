"""Domain-specific exception hierarchy for XenoLocus.

All exceptions inherit from :class:`XenoLocusError`, allowing callers to catch
either fine-grained biological/numerical errors or any library-level failure.
"""

from __future__ import annotations


class XenoLocusError(Exception):
    """Base exception for all errors raised by the XenoLocus library."""


class BiologicalValidationError(XenoLocusError, ValueError):
    """Raised when biological inputs violate domain or structural invariants.

    Examples include empty genomes, sequences shorter than the minimum window
    scale, invalid hyperparameter bounds, or mismatched ground-truth spans.
    """


class SequenceAlphabetError(BiologicalValidationError):
    """Raised when a nucleotide sequence contains illegal or excessive ambiguous symbols."""


class InsufficientSignalError(XenoLocusError):
    """Raised when a sequence or matrix lacks enough valid bases for statistical estimation."""


class ConvergenceFailureError(XenoLocusError, RuntimeError):
    """Raised when a spectral or numerical refinement solver fails to converge cleanly."""


class FileFormatError(XenoLocusError, ValueError):
    """Raised when an input biological file (FASTA, GFF3, TSV, JSON) is malformed."""


__all__ = [
    "XenoLocusError",
    "BiologicalValidationError",
    "SequenceAlphabetError",
    "InsufficientSignalError",
    "ConvergenceFailureError",
    "FileFormatError",
]
