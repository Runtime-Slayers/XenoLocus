r"""Remote Protein Ortholog & Motif Identification via Physicochemical Tensors.

Where BLAST and sequence-alignment methods fail below ~20-25% sequence identity
("the twilight zone"), structural and functional orthologs still conserve
spatial patterns of hydropathy, charge, side-chain volume, polarity, and
secondary-structure propensity.

``xenolocus.proteotensor`` encodes proteins into standardized 5-channel
physicochemical tensors and computes:
1. **Multi-Scale Physicochemical Wavelet Signatures (PWS)** via vectorized
   discrete Ricker/Haar multi-scale convolutions + lag autocovariance tensors
   (alignment-free, $O(L \cdot S)$ time).
2. **Remote Ortholog Ranking** via cosine-whitened PWS similarity with
   empirical Z-score and p-value calibration.
3. **Conserved Physicochemical Motif Discovery** identifying structural blocks
   conserved across divergent non-model organism sequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from xenolocus.exceptions import BiologicalValidationError, SequenceAlphabetError

# Standard 20 amino acids mapped to 5 biophysical properties:
# [Kyte-Doolittle hydropathy, Net charge (pH 7.4), Residue volume (A^3), Grantham polarity, Helix propensity]
_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_RAW_AA_PROPS: dict[str, tuple[float, float, float, float, float]] = {
    "A": ( 1.8,  0.0,  88.6,  8.1, 1.42),
    "C": ( 2.5,  0.0, 108.5,  5.5, 0.70),
    "D": (-3.5, -1.0, 111.1, 13.0, 1.01),
    "E": (-3.5, -1.0, 138.4, 12.3, 1.51),
    "F": ( 2.8,  0.0, 189.9,  5.2, 1.13),
    "G": (-0.4,  0.0,  60.1,  9.0, 0.57),
    "H": (-3.2,  0.1, 153.2, 10.4, 1.00),
    "I": ( 4.5,  0.0, 166.7,  5.2, 1.08),
    "K": (-3.9,  1.0, 168.6, 11.3, 1.16),
    "L": ( 3.8,  0.0, 166.7,  4.9, 1.21),
    "M": ( 1.9,  0.0, 162.9,  5.7, 1.45),
    "N": (-3.5,  0.0, 114.1, 11.6, 0.67),
    "P": (-1.6,  0.0, 112.7,  8.0, 0.57),
    "Q": (-3.5,  0.0, 143.8, 10.5, 1.11),
    "R": (-4.5,  1.0, 173.4, 10.5, 0.98),
    "S": (-0.8,  0.0,  89.0,  9.2, 0.77),
    "T": (-0.7,  0.0, 116.1,  8.6, 0.83),
    "V": ( 4.2,  0.0, 140.0,  5.9, 1.06),
    "W": (-0.9,  0.0, 227.8,  5.4, 1.08),
    "Y": (-1.3,  0.0, 193.6,  6.2, 0.69),
}

_PROP_MATRIX = np.array([_RAW_AA_PROPS[a] for a in _AA_ORDER], dtype=np.float64)
_PROP_MEAN = np.mean(_PROP_MATRIX, axis=0)
_PROP_STD = np.std(_PROP_MATRIX, axis=0)
_STD_AA_PROPS: dict[str, np.ndarray] = {
    a: (_PROP_MATRIX[i] - _PROP_MEAN) / _PROP_STD for i, a in enumerate(_AA_ORDER)
}
_AMBIGUOUS_AA = frozenset({"X", "B", "Z", "J", "U", "O"})
PROPERTY_NAMES: tuple[str, ...] = ("hydropathy", "charge", "volume", "polarity", "helix_propensity")


@dataclass(slots=True)
class OrthologHit:
    """Ranked remote ortholog match between a query protein and target proteome entry."""

    query_id: str
    target_id: str
    tensor_similarity: float
    z_score: float
    p_value: float
    sequence_identity: float
    is_twilight_zone: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "target_id": self.target_id,
            "tensor_similarity": round(self.tensor_similarity, 5),
            "z_score": round(self.z_score, 4),
            "p_value": float(self.p_value),
            "sequence_identity": round(self.sequence_identity, 4),
            "is_twilight_zone": self.is_twilight_zone,
        }


@dataclass(slots=True)
class PhysicochemicalMotif:
    """Conserved physicochemical structural motif shared across divergent proteins."""

    motif_id: str
    length: int
    conservation_score: float
    dominant_property: str
    member_positions: dict[str, int]
    consensus_profile: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "motif_id": self.motif_id,
            "length": self.length,
            "conservation_score": round(self.conservation_score, 4),
            "dominant_property": self.dominant_property,
            "member_positions": dict(self.member_positions),
        }


def encode_physicochemical_tensor(sequence: str, *, min_length: int = 12) -> np.ndarray:
    """Encode an amino acid sequence into a standardized ``(L, 5)`` biophysical tensor.

    Parameters
    ----------
    sequence : str
        Protein sequence in 1-letter IUPAC amino acid code.
    min_length : int, default=12
        Minimum required protein length.

    Returns
    -------
    np.ndarray
        Contiguous ``float64`` array of shape ``(L, 5)`` representing
        standardized hydropathy, charge, volume, polarity, and helix propensity.
    """
    if not isinstance(sequence, str):
        raise BiologicalValidationError(f"Expected string protein sequence, got {type(sequence).__name__}.")
    cleaned = "".join(sequence.split()).upper().rstrip("*")
    if len(cleaned) < min_length:
        raise BiologicalValidationError(
            f"Protein sequence length ({len(cleaned)} aa) is below minimum ({min_length} aa)."
        )

    out = np.zeros((len(cleaned), 5), dtype=np.float64)
    for idx, aa in enumerate(cleaned):
        if aa in _STD_AA_PROPS:
            out[idx] = _STD_AA_PROPS[aa]
        elif aa in _AMBIGUOUS_AA:
            out[idx] = 0.0
        else:
            raise SequenceAlphabetError(
                f"Illegal amino acid symbol {aa!r} at position {idx}. Use standard 20 IUPAC residues."
            )
    return out


def physicochemical_wavelet_signature(
    sequence: str,
    *,
    scales: tuple[int, ...] = (3, 7, 13),
    max_lag: int = 8,
) -> np.ndarray:
    """Compute an alignment-free Multi-Scale Physicochemical Wavelet Signature (PWS).

    Combines:
    1. Global channel means & standard deviations (10 features),
    2. Multi-scale Mexican-hat (Ricker) wavelet energy & skewness across
       scales ``(3, 7, 13)`` residues (capturing amphipathic helices,
       transmembrane segments, and loop periodicity), and
    3. Cross-lag autocovariance across lags ``1..max_lag`` for each property.

    Returns an L2-normalized fixed-length feature vector invariant to protein
    length, enabling $O(1)$ cosine comparison between divergent remote homologs.
    """
    tensor = encode_physicochemical_tensor(sequence, min_length=max(12, max_lag + 2))
    L, C = tensor.shape
    feats: list[np.ndarray] = [
        np.mean(tensor, axis=0),
        np.std(tensor, axis=0),
    ]

    # Multi-scale Ricker (Mexican-hat) wavelet energy per channel
    for s in scales:
        half = max(2, s)
        t = np.arange(-half, half + 1, dtype=np.float64)
        sigma = max(1.0, s / 2.5)
        u2 = (t / sigma) ** 2
        wavelet = (1.0 - u2) * np.exp(-0.5 * u2)
        wavelet -= np.mean(wavelet)
        norm = np.linalg.norm(wavelet)
        if norm > 1e-12:
            wavelet /= norm

        energies = np.empty(C, dtype=np.float64)
        max_resp = np.empty(C, dtype=np.float64)
        for c in range(C):
            conv = np.convolve(tensor[:, c], wavelet, mode="same")
            energies[c] = float(np.mean(conv**2))
            max_resp[c] = float(np.max(np.abs(conv)))
        feats.extend([energies, max_resp])

    # Multi-lag autocovariance capturing periodicity (e.g., 3.6-res alpha-helix, 2-res beta-strand)
    centered = tensor - np.mean(tensor, axis=0, keepdims=True)
    for lag in range(1, max_lag + 1):
        if lag < L:
            acov = np.mean(centered[:-lag] * centered[lag:], axis=0)
        else:
            acov = np.zeros(C, dtype=np.float64)
        feats.append(acov)

    vec = np.concatenate(feats)
    v_norm = float(np.linalg.norm(vec))
    return vec / v_norm if v_norm > 1e-12 else vec


def _naive_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Fast length-normalized ungapped overlap identity estimate."""
    n = min(len(seq_a), len(seq_b))
    if n == 0:
        return 0.0
    matches = sum(1 for a, b in zip(seq_a[:n], seq_b[:n]) if a == b)
    return matches / max(len(seq_a), len(seq_b))


def find_remote_orthologs(
    query_seq: str,
    target_proteome: dict[str, str],
    *,
    query_id: str = "query",
    top_k: int = 5,
    scales: tuple[int, ...] = (3, 7, 13),
) -> list[OrthologHit]:
    """Identify remote functional orthologs using Physicochemical Wavelet Signatures.

    Parameters
    ----------
    query_seq : str
        Query protein sequence.
    target_proteome : dict[str, str]
        Mapping ``target_id -> amino_acid_sequence``.
    query_id : str, default="query"
        Identifier for the query sequence.
    top_k : int, default=5
        Number of top ranked hits to return.
    scales : tuple[int, ...], default=(3, 7, 13)
        Wavelet scales in residues.

    Returns
    -------
    list[OrthologHit]
        Top-k candidate orthologs sorted by descending ``tensor_similarity``.
    """
    if not target_proteome:
        raise BiologicalValidationError("target_proteome cannot be empty.")

    q_sig = physicochemical_wavelet_signature(query_seq, scales=scales)
    ids = list(target_proteome.keys())
    sigs = np.vstack([physicochemical_wavelet_signature(target_proteome[tid], scales=scales) for tid in ids])
    sims = sigs @ q_sig

    med = float(np.median(sims))
    mad = float(np.median(np.abs(sims - med)))
    sigma = max(1.4826 * mad, float(np.std(sims)), 1e-6)
    z_scores = (sims - med) / sigma

    # Empirical rank-based + tail p-values
    order = np.argsort(-sims)
    hits: list[OrthologHit] = []
    for rank_idx in order[: max(1, min(top_k, len(ids)))]:
        tid = ids[int(rank_idx)]
        sim_val = float(sims[int(rank_idx)])
        z_val = float(z_scores[int(rank_idx)])
        # One-sided normal survival approximation bounded in [1e-12, 1.0]
        from scipy.special import erfc

        p_val = float(np.clip(0.5 * erfc(z_val / np.sqrt(2.0)), 1e-12, 1.0))
        seq_id = _naive_sequence_identity(query_seq, target_proteome[tid])
        hits.append(
            OrthologHit(
                query_id=query_id,
                target_id=tid,
                tensor_similarity=sim_val,
                z_score=z_val,
                p_value=p_val,
                sequence_identity=seq_id,
                is_twilight_zone=seq_id < 0.25,
            )
        )
    return hits


def discover_physicochemical_motifs(
    sequences: dict[str, str],
    *,
    motif_length: int = 12,
    n_motifs: int = 3,
) -> list[PhysicochemicalMotif]:
    """Discover conserved biophysical motifs across divergent sequences without alignment.

    Scans sliding ``(motif_length, 5)`` tensor windows from the anchor sequence
    against all other sequences via normalized cross-correlation, selecting
    non-overlapping motifs with maximal mean biophysical conservation.
    """
    if len(sequences) < 2:
        raise BiologicalValidationError("At least 2 protein sequences are required for motif discovery.")
    if motif_length < 5:
        raise BiologicalValidationError("motif_length must be >= 5 residues.")

    ids = list(sequences.keys())
    tensors = {k: encode_physicochemical_tensor(v, min_length=motif_length) for k, v in sequences.items()}
    anchor_id = ids[0]
    anchor_t = tensors[anchor_id]
    n_pos = anchor_t.shape[0] - motif_length + 1
    if n_pos <= 0:
        raise BiologicalValidationError("Anchor sequence is shorter than motif_length.")

    # Pre-flatten all sliding windows per sequence for fast vectorized cosine correlation
    win_mats: dict[str, np.ndarray] = {}
    for sid, t in tensors.items():
        m = t.shape[0] - motif_length + 1
        blocks = np.array([t[i : i + motif_length].ravel() for i in range(m)], dtype=np.float64)
        norms = np.linalg.norm(blocks, axis=1, keepdims=True)
        win_mats[sid] = blocks / np.maximum(norms, 1e-12)

    anchor_wins = win_mats[anchor_id]
    scores = np.zeros(n_pos, dtype=np.float64)
    best_positions: dict[str, np.ndarray] = {}

    for sid in ids[1:]:
        sim_mat = anchor_wins @ win_mats[sid].T  # (n_pos, m_sid)
        best_j = np.argmax(sim_mat, axis=1)
        best_s = sim_mat[np.arange(n_pos), best_j]
        scores += best_s
        best_positions[sid] = best_j
    scores /= float(len(ids) - 1)

    motifs: list[PhysicochemicalMotif] = []
    masked = scores.copy()
    for m_idx in range(n_motifs):
        if np.all(masked <= -1.0):
            break
        pos = int(np.argmax(masked))
        score_val = float(masked[pos])
        member_pos = {anchor_id: pos}
        profiles = [anchor_t[pos : pos + motif_length]]
        for sid in ids[1:]:
            p_other = int(best_positions[sid][pos])
            member_pos[sid] = p_other
            profiles.append(tensors[sid][p_other : p_other + motif_length])

        consensus = np.mean(profiles, axis=0)
        dom_idx = int(np.argmax(np.mean(np.abs(consensus), axis=0)))
        motifs.append(
            PhysicochemicalMotif(
                motif_id=f"PMOTIF_{m_idx + 1}",
                length=motif_length,
                conservation_score=score_val,
                dominant_property=PROPERTY_NAMES[dom_idx],
                member_positions=member_pos,
                consensus_profile=consensus,
            )
        )
        # Suppress overlapping anchor positions
        lo = max(0, pos - motif_length + 1)
        hi = min(n_pos, pos + motif_length)
        masked[lo:hi] = -2.0

    return motifs


def simulate_remote_homolog_family(
    *,
    n_homologs: int = 3,
    n_decoys: int = 12,
    length: int = 160,
    seed: int = 42,
) -> tuple[str, dict[str, str], list[str]]:
    """Simulate a twilight-zone (<20% identity) remote homolog family plus decoys.

    Generates a query sequence with a conserved biophysical pattern (hydrophobic
    transmembrane core + positively charged amphipathic helix) and produces
    remote orthologs by substituting each residue with *different* amino acids
    sharing similar physicochemical properties, alongside unrelated decoy proteins.

    Returns
    -------
    tuple[str, dict[str, str], list[str]]
        ``(query_seq, target_proteome, true_ortholog_ids)``.
    """
    rng = np.random.default_rng(seed)
    hydrophobic = list("ILVMF")
    positive = list("KRH")
    negative = list("DE")
    polar = list("STNQ")
    all_aa = list(_AA_ORDER)

    # Build structured query with distinct biophysical domains
    q_chars: list[str] = []
    for i in range(length):
        if 25 <= i < 50:
            q_chars.append(hydrophobic[int(rng.integers(0, len(hydrophobic)))])
        elif 80 <= i < 110:
            q_chars.append(positive[int(rng.integers(0, len(positive)))] if i % 3 == 0 else hydrophobic[int(rng.integers(0, len(hydrophobic)))])
        elif 125 <= i < 145:
            q_chars.append(negative[int(rng.integers(0, len(negative)))])
        else:
            q_chars.append(polar[int(rng.integers(0, len(polar)))])
    query_seq = "".join(q_chars)

    # Conservative substitution pools preserving biophysical class while forcing <20% identity
    class_pools = {
        **{a: [x for x in hydrophobic if x != a] for a in hydrophobic},
        **{a: [x for x in positive if x != a] for a in positive},
        **{a: [x for x in negative if x != a] for a in negative},
        **{a: [x for x in polar if x != a] for a in polar},
    }

    proteome: dict[str, str] = {}
    true_ids: list[str] = []
    for h in range(n_homologs):
        tid = f"remote_ortholog_{h + 1}"
        mut = [
            class_pools[ch][int(rng.integers(0, len(class_pools[ch])))]
            if ch in class_pools and rng.random() < 0.88
            else ch
            for ch in q_chars
        ]
        proteome[tid] = "".join(mut)
        true_ids.append(tid)

    for d in range(n_decoys):
        tid = f"decoy_protein_{d + 1}"
        # Random background composition with different biophysical distribution
        probs = rng.dirichlet(np.ones(20))
        proteome[tid] = "".join(rng.choice(all_aa, size=length, p=probs).tolist())

    return query_seq, proteome, true_ids


def to_dataframe(hits: list[OrthologHit]) -> pd.DataFrame:
    """Convert ranked :class:`OrthologHit` results to a Pandas DataFrame."""
    return pd.DataFrame([h.to_dict() for h in hits])


__all__ = [
    "PROPERTY_NAMES",
    "OrthologHit",
    "PhysicochemicalMotif",
    "encode_physicochemical_tensor",
    "physicochemical_wavelet_signature",
    "find_remote_orthologs",
    "discover_physicochemical_motifs",
    "simulate_remote_homolog_family",
    "to_dataframe",
]
