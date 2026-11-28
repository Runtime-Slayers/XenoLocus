"""Synthetic biological genome simulator and benchmark evaluation engine.

Generates realistic bacterial chromosomes using 2nd-order Markov chains with
replication-arm GC-skew gradients, planted horizontally transferred genomic
islands (varying GC shift, dinucleotide bias, evolutionary amelioration, and
strand-skew inversions), and optional IUPAC N-base dropout. Also provides
exact ground-truth benchmarking metrics (AUROC, AUPRC, F1, MCC, boundary
error, ECE, runtime, and peak memory).
"""

from __future__ import annotations

import time
import tracemalloc
from typing import Any

import numpy as np

from xenolocus.core.identifiers import XenoLocusDetector
from xenolocus.core.structures import (
    BenchmarkResult,
    BiologicalRecord,
    CohortReport,
)
from xenolocus.exceptions import BiologicalValidationError

_BASES = np.array(["A", "C", "G", "T"])


def _build_markov_transitions(
    gc_target: float,
    gc_skew: float,
    dinuc_bias_strength: float,
    rng: np.random.Generator,
    shared_perturb: np.ndarray | None = None,
) -> np.ndarray:
    """Construct a stationary 2nd-order DNA Markov transition matrix (16 x 4)."""
    gc = float(np.clip(gc_target, 0.20, 0.80))
    at = 1.0 - gc
    p_g = 0.5 * gc * (1.0 + gc_skew)
    p_c = 0.5 * gc * (1.0 - gc_skew)
    p_a = 0.5 * at * (1.0 + 0.5 * gc_skew)
    p_t = 0.5 * at * (1.0 - 0.5 * gc_skew)
    base_probs = np.clip(np.array([p_a, p_c, p_g, p_t], dtype=np.float64), 0.02, 0.90)
    base_probs /= np.sum(base_probs)

    # Context-dependent log-odds perturbations simulating species-specific dinucleotide/codon signature
    perturb = (
        shared_perturb
        if shared_perturb is not None
        else rng.normal(0.0, dinuc_bias_strength, size=(16, 4))
    )
    logits = np.log(base_probs)[None, :] + perturb
    logits -= np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def _sample_markov_dna(
    length: int,
    trans_probs: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a nucleotide integer array of given length from a 2nd-order Markov chain."""
    cdf = np.cumsum(trans_probs, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(length)

    seq = np.empty(length, dtype=np.int8)
    seq[0] = int(rng.integers(0, 4))
    seq[1] = int(rng.integers(0, 4))
    c0 = int(seq[0])
    c1 = int(seq[1])
    for i in range(2, length):
        ctx = (c0 << 2) | c1
        val = u[i]
        row = cdf[ctx]
        if val < row[0]:
            nxt = 0
        elif val < row[1]:
            nxt = 1
        elif val < row[2]:
            nxt = 2
        else:
            nxt = 3
        seq[i] = nxt
        c0 = c1
        c1 = nxt
    return seq


def simulate_bacterial_replicon(
    *,
    record_id: str = "sim_chr1",
    length: int = 120_000,
    host_gc: float = 0.52,
    n_islands: int = 3,
    island_length_range: tuple[int, int] = (8_000, 14_000),
    delta_gc_range: tuple[float, float] = (0.08, 0.16),
    amelioration_rate: float = 0.0,
    ambiguous_rate: float = 0.002,
    include_skew_inversion: bool = True,
    seed: int | None = 42,
) -> BiologicalRecord:
    """Simulate a bacterial replicon with planted ground-truth HGT islands.

    The leading and lagging replication arms share the same species-specific
    dinucleotide/trinucleotide compositional signature while exhibiting
    opposite replication-associated GC/AT-skew polarities (Lobry, 1996).
    Planted HGT islands carry distinct donor signatures, optional GC shifts,
    evolutionary amelioration toward the host, and optional strand-skew
    inversions.

    Parameters
    ----------
    record_id : str, default="sim_chr1"
        Sequence identifier assigned to the generated record.
    length : int, default=120_000
        Total replicon length in base pairs.
    host_gc : float, default=0.52
        Host chromosomal GC fraction (e.g., 0.51 for *E. coli*).
    n_islands : int, default=3
        Number of non-overlapping foreign HGT islands to implant.
    island_length_range : tuple[int, int], default=(8_000, 14_000)
        ``(min_bp, max_bp)`` length interval for planted islands.
    delta_gc_range : tuple[float, float], default=(0.08, 0.16)
        Range of absolute GC divergence between donor and host before amelioration.
    amelioration_rate : float, default=0.0
        Fraction in ``[0, 1)`` simulating evolutionary amelioration toward the host
        genome (0.0 = recent acquisition, 0.4 = moderately ameliorated island).
    ambiguous_rate : float, default=0.002
        Fraction of random bases replaced with ``N`` simulating assembly gaps/masking.
    include_skew_inversion : bool, default=True
        If True, donor islands exhibit opposite GC-skew polarity relative to the host arm.
    seed : int | None, default=42
        Deterministic RNG seed.

    Returns
    -------
    BiologicalRecord
        Synthetic chromosome with exact ground-truth intervals stored in
        ``record.metadata["ground_truth_islands"]``.
    """
    if length < 10_000:
        raise BiologicalValidationError("Simulated replicon length must be at least 10,000 bp.")
    if not (0.0 <= amelioration_rate < 1.0):
        raise BiologicalValidationError("amelioration_rate must be in [0.0, 1.0).")

    rng = np.random.default_rng(seed)

    # Leading and lagging arms share the host genomic signature, differing only in strand skew
    half = length // 2
    host_signature = rng.normal(0.0, 0.45, size=(16, 4))
    host_trans_lead = _build_markov_transitions(
        host_gc, gc_skew=+0.06, dinuc_bias_strength=0.45, rng=rng, shared_perturb=host_signature
    )
    host_trans_lag = _build_markov_transitions(
        host_gc, gc_skew=-0.06, dinuc_bias_strength=0.45, rng=rng, shared_perturb=host_signature
    )

    seq_lead = _sample_markov_dna(half, host_trans_lead, rng)
    seq_lag = _sample_markov_dna(length - half, host_trans_lag, rng)
    seq_arr = np.concatenate([seq_lead, seq_lag])

    ground_truth: list[dict[str, Any]] = []
    if n_islands > 0:
        margin = max(6_000, int(0.06 * length))
        usable = length - 2 * margin
        slot_width = usable // n_islands
        min_l, max_l = island_length_range

        for k in range(n_islands):
            slot_start = margin + k * slot_width
            slot_end = slot_start + slot_width
            isl_len = int(rng.integers(min_l, max_l + 1))
            isl_len = min(isl_len, max(4_000, slot_width - 5_000))
            max_offset = max(1, (slot_end - slot_start) - isl_len - 1_000)
            start = int(slot_start + rng.integers(500, max(501, max_offset)))
            end = min(length - 1_000, start + isl_len)
            isl_len = end - start

            sign = -1.0 if (k % 2 == 0) else 1.0
            raw_dgc = float(rng.uniform(delta_gc_range[0], delta_gc_range[1]))
            eff_dgc = sign * raw_dgc * (1.0 - amelioration_rate)
            donor_gc = float(np.clip(host_gc + eff_dgc, 0.25, 0.78))

            host_arm_skew = 0.06 if start < half else -0.06
            donor_skew = (-host_arm_skew * 1.8) if include_skew_inversion else (host_arm_skew * 0.5)

            # Interpolate donor signature toward host according to amelioration_rate
            raw_donor_sig = rng.normal(0.0, 0.75, size=(16, 4))
            eff_donor_sig = (1.0 - amelioration_rate) * raw_donor_sig + amelioration_rate * host_signature

            donor_trans = _build_markov_transitions(
                donor_gc,
                gc_skew=donor_skew,
                dinuc_bias_strength=0.75,
                rng=rng,
                shared_perturb=eff_donor_sig,
            )
            donor_seq = _sample_markov_dna(isl_len, donor_trans, rng)
            seq_arr[start:end] = donor_seq

            ground_truth.append(
                {
                    "island_id": f"{record_id}_GI{k + 1}",
                    "start": start,
                    "end": end,
                    "length_bp": isl_len,
                    "donor_gc": round(donor_gc, 4),
                    "amelioration_rate": amelioration_rate,
                }
            )

    chars = _BASES[seq_arr]
    if ambiguous_rate > 0.0:
        n_mask = rng.random(length) < ambiguous_rate
        chars = np.where(n_mask, "N", chars)

    seq_str = "".join(chars.tolist())
    return BiologicalRecord(
        record_id=record_id,
        sequence=seq_str,
        description=f"Synthetic replicon ({length} bp, host_gc={host_gc:.2f}, islands={n_islands})",
        circular=True,
        metadata={
            "host_gc": host_gc,
            "amelioration_rate": amelioration_rate,
            "ground_truth_islands": ground_truth,
        },
    )


def load_demo_cohort(seed: int = 42) -> list[BiologicalRecord]:
    """Load a zero-config 2-replicon synthetic cohort for instant classroom exploration.

    Returns
    -------
    list[BiologicalRecord]
        Two synthetic bacterial replicons (100 kb and 120 kb) with known
        planted pathogenicity islands and mobile elements.
    """
    return [
        simulate_bacterial_replicon(
            record_id="demo_enterobacter_chr",
            length=100_000,
            host_gc=0.51,
            n_islands=3,
            island_length_range=(7_000, 11_000),
            delta_gc_range=(0.09, 0.15),
            amelioration_rate=0.05,
            seed=seed,
        ),
        simulate_bacterial_replicon(
            record_id="demo_pseudomonas_chr",
            length=120_000,
            host_gc=0.64,
            n_islands=2,
            island_length_range=(8_000, 13_000),
            delta_gc_range=(0.10, 0.16),
            amelioration_rate=0.10,
            seed=seed + 101,
        ),
    ]


def simulate_benchmark_dataset(
    regime: str = "standard",
    *,
    n_records: int = 4,
    length: int = 120_000,
    seed: int = 100,
) -> list[BiologicalRecord]:
    """Generate controlled synthetic benchmark cohorts across difficulty regimes.

    Parameters
    ----------
    regime : {"standard", "ameliorated", "cryptic_iso_gc", "high_noise", "negative_control"}
        Difficulty regime controlling compositional divergence, amelioration,
        and assembly dropout noise.
    n_records : int, default=4
        Number of synthetic replicons to simulate.
    length : int, default=120_000
        Length of each replicon in base pairs.
    seed : int, default=100
        Base RNG seed.

    Returns
    -------
    list[BiologicalRecord]
        Simulated benchmark cohort with ground-truth island coordinates.
    """
    regimes: dict[str, dict[str, Any]] = {
        "standard": {
            "n_islands": 3,
            "delta_gc_range": (0.09, 0.15),
            "amelioration_rate": 0.0,
            "ambiguous_rate": 0.002,
            "include_skew_inversion": True,
        },
        "ameliorated": {
            "n_islands": 3,
            "delta_gc_range": (0.07, 0.12),
            "amelioration_rate": 0.40,
            "ambiguous_rate": 0.005,
            "include_skew_inversion": True,
        },
        "cryptic_iso_gc": {
            "n_islands": 3,
            "delta_gc_range": (0.00, 0.02),
            "amelioration_rate": 0.0,
            "ambiguous_rate": 0.002,
            "include_skew_inversion": True,
        },
        "high_noise": {
            "n_islands": 3,
            "delta_gc_range": (0.08, 0.14),
            "amelioration_rate": 0.15,
            "ambiguous_rate": 0.08,
            "include_skew_inversion": True,
        },
        "negative_control": {
            "n_islands": 0,
            "delta_gc_range": (0.0, 0.0),
            "amelioration_rate": 0.0,
            "ambiguous_rate": 0.002,
            "include_skew_inversion": False,
        },
    }
    if regime not in regimes:
        raise BiologicalValidationError(f"Unknown regime {regime!r}. Choose from {sorted(regimes.keys())}.")

    cfg = regimes[regime]
    records: list[BiologicalRecord] = []
    for i in range(n_records):
        host_gc = 0.42 + 0.07 * (i % 4)
        records.append(
            simulate_bacterial_replicon(
                record_id=f"{regime}_chr{i + 1}",
                length=length,
                host_gc=host_gc,
                seed=seed + i * 37,
                **cfg,
            )
        )
    return records


def generate_edge_case_suite(seed: int = 7) -> dict[str, BiologicalRecord]:
    """Generate challenging edge-case biological records for robustness testing."""
    rng = np.random.default_rng(seed)
    return {
        "negative_control": simulate_bacterial_replicon(
            record_id="edge_neg_control",
            length=60_000,
            host_gc=0.50,
            n_islands=0,
            seed=seed,
        ),
        "high_n_masking": simulate_bacterial_replicon(
            record_id="edge_high_n",
            length=60_000,
            host_gc=0.55,
            n_islands=2,
            ambiguous_rate=0.12,
            seed=seed + 1,
        ),
        "extreme_at_rich": simulate_bacterial_replicon(
            record_id="edge_at_rich",
            length=60_000,
            host_gc=0.28,
            n_islands=2,
            delta_gc_range=(0.12, 0.18),
            seed=seed + 2,
        ),
        "homopolymer_flanked": BiologicalRecord(
            record_id="edge_homopolymer",
            sequence=("A" * 1500) + "".join(_BASES[rng.integers(0, 4, size=30_000)].tolist()) + ("G" * 1500),
            description="Sequence flanked by low-complexity homopolymer tracts",
        ),
    }


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact trapezoidal AUROC compatible with NumPy 1.x and 2.x."""
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    return float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))


def _binary_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Average Precision / AUPRC without scikit-learn."""
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or n_pos == y_true.size:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted)
    ranks = np.arange(1, y_true.size + 1, dtype=np.float64)
    prec = tps / ranks
    rec = tps / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def evaluate_benchmark(
    records: list[BiologicalRecord],
    detector: XenoLocusDetector | None = None,
    *,
    regime_name: str = "custom",
    iou_threshold: float = 0.25,
) -> tuple[BenchmarkResult, CohortReport]:
    """Run ``detector`` on ground-truth annotated records and compute full metrics."""
    det = detector if detector is not None else XenoLocusDetector.from_preset("balanced")

    tracemalloc.start()
    t0 = time.perf_counter()
    report = det.detect_cohort(records, keep_signatures=True)
    runtime = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak_bytes / (1024.0 * 1024.0)

    all_win_true: list[np.ndarray] = []
    all_win_score: list[np.ndarray] = []
    tp_bp = fp_bp = fn_bp = tn_bp = 0

    n_true_islands = 0
    n_pred_islands = len(report.hits)
    matched_true = 0
    matched_pred = 0
    boundary_errors: list[float] = []
    cal_probs: list[float] = []
    cal_labels: list[float] = []

    hits_by_rec: dict[str, list] = {}
    for h in report.hits:
        hits_by_rec.setdefault(h.record_id, []).append(h)

    for rec in records:
        L = len(rec)
        truth_list = rec.metadata.get("ground_truth_islands", [])
        n_true_islands += len(truth_list)

        true_mask = np.zeros(L, dtype=np.int8)
        for isl in truth_list:
            true_mask[int(isl["start"]) : int(isl["end"])] = 1

        pred_mask = np.zeros(L, dtype=np.int8)
        rec_hits = hits_by_rec.get(rec.record_id, [])
        for h in rec_hits:
            pred_mask[h.start : h.end] = 1

        tp_bp += int(np.sum((true_mask == 1) & (pred_mask == 1)))
        fp_bp += int(np.sum((true_mask == 0) & (pred_mask == 1)))
        fn_bp += int(np.sum((true_mask == 1) & (pred_mask == 0)))
        tn_bp += int(np.sum((true_mask == 0) & (pred_mask == 0)))

        if rec.record_id in report.signatures:
            sig = report.signatures[rec.record_id]
            w_true = true_mask[np.clip(sig.window_centers, 0, L - 1)]
            all_win_true.append(w_true)
            all_win_score.append(sig.composite_refined)

        used_true: set[int] = set()
        for h in rec_hits:
            best_iou = 0.0
            best_j = -1
            for j, isl in enumerate(truth_list):
                inter = max(0, min(h.end, int(isl["end"])) - max(h.start, int(isl["start"])))
                union = max(h.end, int(isl["end"])) - min(h.start, int(isl["start"]))
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            is_tp = best_iou >= iou_threshold and best_j >= 0
            cal_probs.append(h.posterior_probability)
            cal_labels.append(1.0 if is_tp else 0.0)
            if is_tp:
                matched_pred += 1
                if best_j not in used_true:
                    used_true.add(best_j)
                    matched_true += 1
                    isl = truth_list[best_j]
                    err = 0.5 * (abs(h.start - int(isl["start"])) + abs(h.end - int(isl["end"])))
                    boundary_errors.append(err)

    y_true_w = np.concatenate(all_win_true) if all_win_true else np.array([], dtype=np.int8)
    y_score_w = np.concatenate(all_win_score) if all_win_score else np.array([], dtype=np.float64)
    auroc = _binary_auroc(y_true_w, y_score_w)
    auprc = _binary_auprc(y_true_w, y_score_w)

    base_prec = tp_bp / (tp_bp + fp_bp) if (tp_bp + fp_bp) > 0 else 1.0
    base_rec = tp_bp / (tp_bp + fn_bp) if (tp_bp + fn_bp) > 0 else 1.0
    base_f1 = (2.0 * base_prec * base_rec / (base_prec + base_rec)) if (base_prec + base_rec) > 0 else 0.0
    mcc_denom = np.sqrt(float((tp_bp + fp_bp) * (tp_bp + fn_bp) * (tn_bp + fp_bp) * (tn_bp + fn_bp)))
    base_mcc = float((tp_bp * tn_bp - fp_bp * fn_bp) / mcc_denom) if mcc_denom > 0 else 0.0

    isl_prec = matched_pred / n_pred_islands if n_pred_islands > 0 else (1.0 if n_true_islands == 0 else 0.0)
    isl_rec = matched_true / n_true_islands if n_true_islands > 0 else 1.0
    isl_f1 = (2.0 * isl_prec * isl_rec / (isl_prec + isl_rec)) if (isl_prec + isl_rec) > 0 else 0.0
    mean_berr = float(np.mean(boundary_errors)) if boundary_errors else 0.0

    if cal_probs:
        probs_arr = np.array(cal_probs, dtype=np.float64)
        labels_arr = np.array(cal_labels, dtype=np.float64)
        bins = np.linspace(0.0, 1.0, 6)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (probs_arr >= b0) & (probs_arr <= b1 if b1 == 1.0 else probs_arr < b1)
            if np.any(mask):
                ece += (np.sum(mask) / probs_arr.size) * abs(float(np.mean(probs_arr[mask])) - float(np.mean(labels_arr[mask])))
    else:
        ece = 0.0

    result = BenchmarkResult(
        regime_name=regime_name,
        n_records=len(records),
        total_bp=sum(len(r) for r in records),
        n_true_islands=n_true_islands,
        n_predicted_islands=n_pred_islands,
        base_auroc=0.0 if np.isnan(auroc) else auroc,
        base_auprc=0.0 if np.isnan(auprc) else auprc,
        base_f1=base_f1,
        base_mcc=base_mcc,
        island_precision=isl_prec,
        island_recall=isl_rec,
        island_f1=isl_f1,
        mean_boundary_error_bp=mean_berr,
        calibration_ece=float(ece),
        runtime_seconds=runtime,
        peak_memory_mb=peak_mb,
    )
    return result, report


__all__ = [
    "simulate_bacterial_replicon",
    "load_demo_cohort",
    "simulate_benchmark_dataset",
    "generate_edge_case_suite",
    "evaluate_benchmark",
]
