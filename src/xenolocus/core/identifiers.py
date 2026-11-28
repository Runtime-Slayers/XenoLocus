"""High-level and modular identification engines for XenoLocus.

Provides:
- :class:`XenoLocusDetector`: Extensible, stateful research engine with custom
  scoring hooks, preset sensitivity profiles, and reproducible RNG seeding.
- :func:`identify_hgt`: One-liner entry point tailored for students and rapid
  exploratory analysis.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from xenolocus.core.algorithms import (
    build_kmer_prefix_sums,
    circular_block_calibration,
    compute_amts_gc,
    compute_mscdt,
    refine_island_boundaries,
    robust_zscore,
    spectral_graph_diffusion,
)
from xenolocus.core.structures import (
    BiologicalRecord,
    CohortReport,
    IdentificationHit,
    SignatureTensor,
)
from xenolocus.exceptions import BiologicalValidationError
from xenolocus.utils.validators import validate_dna_sequence, validate_unit_interval

# Custom scoring hook type: receives (mscdt_z, markov_z, skew_z) -> composite_raw
ScoringHook = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]

PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "z_threshold": 2.2,
        "min_island_bp": 4000,
        "fdr_alpha": 0.05,
        "diffusion_lambda": 1.5,
    },
    "sensitive": {
        "z_threshold": 1.75,
        "min_island_bp": 3000,
        "fdr_alpha": 0.10,
        "diffusion_lambda": 1.2,
    },
    "stringent": {
        "z_threshold": 2.75,
        "min_island_bp": 6000,
        "fdr_alpha": 0.01,
        "diffusion_lambda": 2.0,
    },
}


def _classify_locus(
    length_bp: int,
    delta_gc: float,
    mean_skew_z: float,
) -> str:
    """Assign an interpretable biological subtype label to a detected HGT locus."""
    abs_dgc = abs(delta_gc)
    if length_bp >= 15000 and abs_dgc >= 0.04:
        return "putative_pathogenicity_or_genomic_island"
    if mean_skew_z >= 2.0 and abs_dgc < 0.03:
        return "putative_inversion_or_mobile_element"
    if length_bp < 8000:
        return "putative_insertion_sequence_or_islet"
    return "putative_genomic_island"


class XenoLocusDetector:
    """Reference-free Horizontal Gene Transfer (HGT) & Mobile Genetic Element detector.

    Combines Multi-Scale Compositional Divergence Tensors (MSCDT), Adaptive
    Markov Transition Surprise with GC/AT-Skew Phase Coherence (AMTS-GC), and
    Entropy-Regularized Spectral Boundary Refinement (ERSBR).

    Parameters
    ----------
    window_scales : Sequence[int], default=(2000, 5000, 10000)
        Nested sliding-window scales in base pairs.
    step_size : int, default=500
        Evaluation stride in base pairs.
    dinuc_weight : float, default=0.55
        Weight on Karlin dinucleotide divergence vs. trinucleotide divergence.
    mscdt_weight : float, default=0.50
        Weight of MSCDT z-score in composite anomaly fusion.
    markov_weight : float, default=0.35
        Weight of 2nd-order Markov surprise z-score in composite fusion.
    skew_weight : float, default=0.15
        Weight of GC/AT-skew phase disruption z-score in composite fusion.
    diffusion_lambda : float, default=1.5
        Spectral graph Laplacian Tikhonov regularization strength.
    z_threshold : float, default=2.2
        Threshold on spectrally refined anomaly z-score for island seeding.
    min_island_bp : int, default=4000
        Minimum genomic island span (bp) retained after boundary refinement.
    merge_gap_bp : int, default=2000
        Adjacent candidate islands separated by <= ``merge_gap_bp`` are merged.
    fdr_alpha : float, default=0.05
        Benjamini-Hochberg false discovery rate threshold for calling hits.
    n_permutations : int, default=400
        Number of circular-block null replicates for p-value calibration.
    refine_boundaries : bool, default=True
        Whether to run fine-resolution JSD contrast breakpoint refinement.
    scoring_hook : ScoringHook | None, optional
        Optional researcher hook ``f(mscdt_z, markov_z, skew_z) -> composite``
        overriding the default convex combination.
    seed : int | None, default=42
        Random seed ensuring deterministic p-value calibration.
    """

    def __init__(
        self,
        *,
        window_scales: Sequence[int] = (2000, 5000, 10000),
        step_size: int = 500,
        dinuc_weight: float = 0.55,
        mscdt_weight: float = 0.50,
        markov_weight: float = 0.35,
        skew_weight: float = 0.15,
        diffusion_lambda: float = 1.5,
        z_threshold: float = 2.2,
        min_island_bp: int = 4000,
        merge_gap_bp: int = 2000,
        fdr_alpha: float = 0.05,
        n_permutations: int = 400,
        refine_boundaries: bool = True,
        scoring_hook: ScoringHook | None = None,
        seed: int | None = 42,
    ) -> None:
        validate_unit_interval(dinuc_weight, "dinuc_weight")
        validate_unit_interval(fdr_alpha, "fdr_alpha", inclusive_low=False, inclusive_high=True)
        total_w = mscdt_weight + markov_weight + skew_weight
        if total_w <= 0.0 or min(mscdt_weight, markov_weight, skew_weight) < 0.0:
            raise BiologicalValidationError(
                "Component weights (mscdt_weight, markov_weight, skew_weight) must be non-negative with positive sum."
            )
        if min_island_bp < 500:
            raise BiologicalValidationError("min_island_bp must be at least 500 bp.")
        if n_permutations < 20:
            raise BiologicalValidationError("n_permutations must be at least 20 for valid calibration.")

        self.window_scales = tuple(sorted({int(w) for w in window_scales}))
        self.step_size = int(step_size)
        self.dinuc_weight = float(dinuc_weight)
        self.mscdt_weight = float(mscdt_weight) / total_w
        self.markov_weight = float(markov_weight) / total_w
        self.skew_weight = float(skew_weight) / total_w
        self.diffusion_lambda = float(diffusion_lambda)
        self.z_threshold = float(z_threshold)
        self.min_island_bp = int(min_island_bp)
        self.merge_gap_bp = int(merge_gap_bp)
        self.fdr_alpha = float(fdr_alpha)
        self.n_permutations = int(n_permutations)
        self.refine_boundaries = bool(refine_boundaries)
        self.scoring_hook = scoring_hook
        self.seed = seed

    @classmethod
    def from_preset(cls, preset: str = "balanced", **overrides: Any) -> XenoLocusDetector:
        """Instantiate a detector from a named sensitivity preset.

        Parameters
        ----------
        preset : {"balanced", "sensitive", "stringent"}, default="balanced"
            Pre-tuned sensitivity profile.
        **overrides : Any
            Keyword arguments overriding preset defaults.
        """
        if preset not in PRESETS:
            raise BiologicalValidationError(
                f"Unknown preset {preset!r}. Choose from {sorted(PRESETS.keys())}."
            )
        cfg = dict(PRESETS[preset])
        cfg.update(overrides)
        return cls(**cfg)

    def get_parameters(self) -> dict[str, Any]:
        """Return a serializable dictionary of active detector hyperparameters."""
        return {
            "window_scales": list(self.window_scales),
            "step_size": self.step_size,
            "dinuc_weight": self.dinuc_weight,
            "mscdt_weight": round(self.mscdt_weight, 4),
            "markov_weight": round(self.markov_weight, 4),
            "skew_weight": round(self.skew_weight, 4),
            "diffusion_lambda": self.diffusion_lambda,
            "z_threshold": self.z_threshold,
            "min_island_bp": self.min_island_bp,
            "merge_gap_bp": self.merge_gap_bp,
            "fdr_alpha": self.fdr_alpha,
            "n_permutations": self.n_permutations,
            "refine_boundaries": self.refine_boundaries,
            "seed": self.seed,
        }

    def score_record(self, record: BiologicalRecord | str, record_id: str = "seq_1") -> SignatureTensor:
        """Compute the full multi-scale anomaly signature tensor for a single replicon.

        Parameters
        ----------
        record : BiologicalRecord | str
            Input sequence record or raw DNA string.
        record_id : str, default="seq_1"
            Fallback record identifier when passing a raw string.

        Returns
        -------
        SignatureTensor
            Per-window multi-scale divergence, Markov surprise, skew disruption,
            and spectrally refined composite scores.
        """
        rec = record if isinstance(record, BiologicalRecord) else BiologicalRecord(record_id=record_id, sequence=record)
        # Adapt scales gracefully if a short contig is passed? No — validate explicitly,
        # but provide a clear message if sequence < max scale.
        min_req = max(100, self.window_scales[0])
        encoded = validate_dna_sequence(rec.sequence, min_length=min_req, record_id=rec.record_id)
        L = int(encoded.shape[0])

        # Automatically drop scales strictly larger than L only if at least one scale fits
        active_scales = tuple(w for w in self.window_scales if w <= L)
        if not active_scales:
            raise BiologicalValidationError(
                f"Record '{rec.record_id}' ({L} bp) is shorter than smallest window scale ({self.window_scales[0]} bp)."
            )

        prefix_sums = build_kmer_prefix_sums(encoded)
        mscdt_res = compute_mscdt(
            encoded,
            window_scales=active_scales,
            step_size=self.step_size,
            dinuc_weight=self.dinuc_weight,
            prefix_sums=prefix_sums,
        )

        centers = mscdt_res["window_centers"]
        mscdt_z = mscdt_res["mscdt_zscore"]
        assert isinstance(centers, np.ndarray) and isinstance(mscdt_z, np.ndarray)

        # Core host mask: bottom 70% of MSCDT windows
        core_cutoff = float(np.quantile(mscdt_z, 0.70))
        core_mask = mscdt_z <= core_cutoff

        amts_res = compute_amts_gc(
            encoded,
            centers,
            base_window=active_scales[0],
            core_mask=core_mask,
            prefix_sums=prefix_sums,
        )
        markov_z = amts_res["markov_surprise_zscore"]
        skew_z = amts_res["skew_disruption_zscore"]

        if self.scoring_hook is not None:
            composite_raw = np.asarray(self.scoring_hook(mscdt_z, markov_z, skew_z), dtype=np.float64)
            if composite_raw.shape != mscdt_z.shape:
                raise BiologicalValidationError(
                    f"Custom scoring_hook returned shape {composite_raw.shape}, expected {mscdt_z.shape}."
                )
        else:
            composite_raw = (
                self.mscdt_weight * mscdt_z
                + self.markov_weight * markov_z
                + self.skew_weight * skew_z
            )
        composite_raw, _, _ = robust_zscore(composite_raw)

        dinuc_profiles = mscdt_res["dinuc_profiles"]
        assert isinstance(dinuc_profiles, np.ndarray)
        composite_refined = spectral_graph_diffusion(
            composite_raw,
            dinuc_profiles,
            diffusion_lambda=self.diffusion_lambda,
            radius=3,
        )
        composite_refined, _, _ = robust_zscore(composite_refined)

        return SignatureTensor(
            record_id=rec.record_id,
            sequence_length=L,
            window_centers=centers,
            window_scales=active_scales,
            step_size=self.step_size,
            mscdt_matrix=mscdt_res["mscdt_matrix"],  # type: ignore[arg-type]
            mscdt_zscore=mscdt_z,
            markov_surprise_zscore=markov_z,
            skew_disruption_zscore=skew_z,
            composite_raw=composite_raw,
            composite_refined=composite_refined,
            local_gc=mscdt_res["local_gc"],  # type: ignore[arg-type]
            local_gc_skew=mscdt_res["local_gc_skew"],  # type: ignore[arg-type]
            dinuc_profiles=dinuc_profiles,
            host_gc=float(mscdt_res["host_gc"]),  # type: ignore[arg-type]
        )

    def detect_record(
        self,
        record: BiologicalRecord | str,
        *,
        record_id: str = "seq_1",
        hit_offset: int = 0,
    ) -> tuple[list[IdentificationHit], SignatureTensor]:
        """Detect and statistically calibrate HGT islands in a single replicon."""
        rec = record if isinstance(record, BiologicalRecord) else BiologicalRecord(record_id=record_id, sequence=record)
        sig = self.score_record(rec)
        encoded = validate_dna_sequence(rec.sequence, min_length=sig.window_scales[0], record_id=rec.record_id)
        prefix_sums = build_kmer_prefix_sums(encoded)

        # Hysteresis segmentation: seed above z_threshold, expand while above 0.65 * z_threshold
        high_thresh = self.z_threshold
        low_thresh = max(1.0, 0.65 * self.z_threshold)
        scores = sig.composite_refined
        centers = sig.window_centers
        n_win = scores.size

        above_low = scores >= low_thresh
        raw_spans: list[tuple[int, int]] = []
        i = 0
        while i < n_win:
            if above_low[i]:
                j = i + 1
                while j < n_win and above_low[j]:
                    j += 1
                if float(np.max(scores[i:j])) >= high_thresh:
                    raw_spans.append((i, j))
                i = j
            else:
                i += 1

        # Merge nearby candidate spans separated by <= merge_gap_bp
        merged_spans: list[tuple[int, int]] = []
        half_w = sig.window_scales[0] // 2
        for ws, we in raw_spans:
            if not merged_spans:
                merged_spans.append((ws, we))
                continue
            prev_s, prev_e = merged_spans[-1]
            gap_bp = int(centers[ws] - half_w) - int(centers[prev_e - 1] + half_w)
            if gap_bp <= self.merge_gap_bp:
                merged_spans[-1] = (prev_s, we)
            else:
                merged_spans.append((ws, we))

        # Calibrate p-values, FDR q-values, and Bayesian posterior probabilities
        p_vals, q_vals, posteriors = circular_block_calibration(
            scores,
            merged_spans,
            n_permutations=self.n_permutations,
            block_length=max(2, sig.window_scales[0] // max(1, self.step_size)),
            seed=self.seed,
        )

        hits: list[IdentificationHit] = []
        L = sig.sequence_length
        for idx, (ws, we) in enumerate(merged_spans):
            if q_vals[idx] > self.fdr_alpha:
                continue

            coarse_start = max(0, int(centers[ws] - half_w))
            coarse_end = min(L, int(centers[we - 1] + half_w))
            if self.refine_boundaries:
                start_bp, end_bp = refine_island_boundaries(
                    encoded,
                    coarse_start,
                    coarse_end,
                    prefix_sums=prefix_sums,
                    search_margin=max(1000, half_w),
                    fine_step=max(50, self.step_size // 5),
                )
            else:
                start_bp, end_bp = coarse_start, coarse_end

            if (end_bp - start_bp) < self.min_island_bp:
                continue

            # Compute region summary metrics
            p1 = prefix_sums[0]
            reg_c1 = p1[end_bp] - p1[start_bp]
            reg_tot = float(np.sum(reg_c1))
            reg_gc = float((reg_c1[1] + reg_c1[2]) / reg_tot) if reg_tot > 0 else sig.host_gc
            delta_gc = reg_gc - sig.host_gc

            mean_mscdt = float(np.mean(sig.mscdt_zscore[ws:we]))
            mean_markov = float(np.mean(sig.markov_surprise_zscore[ws:we]))
            mean_skew = float(np.mean(sig.skew_disruption_zscore[ws:we]))

            hit_num = hit_offset + len(hits) + 1
            hits.append(
                IdentificationHit(
                    hit_id=f"XL_{hit_num:04d}",
                    record_id=rec.record_id,
                    start=start_bp,
                    end=end_bp,
                    peak_score=float(np.max(scores[ws:we])),
                    mean_score=float(np.mean(scores[ws:we])),
                    p_value=float(p_vals[idx]),
                    q_value=float(q_vals[idx]),
                    posterior_probability=float(posteriors[idx]),
                    delta_gc=delta_gc,
                    mean_mscdt_z=mean_mscdt,
                    mean_markov_z=mean_markov,
                    mean_skew_z=mean_skew,
                    classification=_classify_locus(end_bp - start_bp, delta_gc, mean_skew),
                )
            )

        return hits, sig

    def detect_cohort(
        self,
        records: Sequence[BiologicalRecord | str],
        *,
        keep_signatures: bool = True,
    ) -> CohortReport:
        """Run HGT detection across a batch of replicons and assemble a CohortReport.

        Parameters
        ----------
        records : Sequence[BiologicalRecord | str]
            Iterable of :class:`BiologicalRecord` objects or raw DNA strings.
        keep_signatures : bool, default=True
            If True, retain per-record :class:`SignatureTensor` objects on the report
            for downstream plotting or custom modeling.

        Returns
        -------
        CohortReport
            Structured report with all hits, per-record summaries, and provenance.
        """
        if not records:
            raise BiologicalValidationError("records cannot be empty.")

        all_hits: list[IdentificationHit] = []
        record_summaries: list[dict[str, Any]] = []
        warnings: list[str] = []
        signatures: dict[str, SignatureTensor] = {}

        for idx, item in enumerate(records):
            rec = (
                item
                if isinstance(item, BiologicalRecord)
                else BiologicalRecord(record_id=f"seq_{idx + 1}", sequence=item)
            )
            if len(rec) < self.window_scales[0]:
                warnings.append(
                    f"Skipped '{rec.record_id}' ({len(rec)} bp): shorter than minimum window scale ({self.window_scales[0]} bp)."
                )
                continue

            rec_hits, sig = self.detect_record(rec, hit_offset=len(all_hits))
            all_hits.extend(rec_hits)
            if keep_signatures:
                signatures[rec.record_id] = sig

            hgt_bp = sum(h.length for h in rec_hits)
            record_summaries.append(
                {
                    "record_id": rec.record_id,
                    "length_bp": len(rec),
                    "host_gc": round(sig.host_gc, 4),
                    "n_hits": len(rec_hits),
                    "hgt_bp": hgt_bp,
                    "hgt_fraction": round(hgt_bp / len(rec), 4),
                }
            )

        return CohortReport(
            hits=all_hits,
            record_summaries=record_summaries,
            parameters=self.get_parameters(),
            warnings=warnings,
            signatures=signatures,
        )


def identify_hgt(
    sequences: BiologicalRecord | str | Sequence[BiologicalRecord | str],
    *,
    preset: str = "balanced",
    seed: int | None = 42,
    **kwargs: Any,
) -> CohortReport:
    """One-liner HGT and Mobile Genetic Element identification for students & practitioners.

    Parameters
    ----------
    sequences : BiologicalRecord | str | Sequence[BiologicalRecord | str]
        A single DNA string, :class:`BiologicalRecord`, or list of records.
    preset : {"balanced", "sensitive", "stringent"}, default="balanced"
        Pre-calibrated sensitivity preset.
    seed : int | None, default=42
        Random seed for reproducible empirical p-value calibration.
    **kwargs : Any
        Additional keyword overrides forwarded to :class:`XenoLocusDetector`.

    Returns
    -------
    CohortReport
        Complete report containing predicted genomic islands and feature tracks.

    Examples
    --------
    >>> from xenolocus import identify_hgt, load_demo_cohort
    >>> cohort = load_demo_cohort()
    >>> report = identify_hgt(cohort)
    >>> len(report) >= 1
    True
    """
    detector = XenoLocusDetector.from_preset(preset, seed=seed, **kwargs)
    if isinstance(sequences, (str, BiologicalRecord)):
        batch: list[BiologicalRecord | str] = [sequences]
    else:
        batch = list(sequences)
    return detector.detect_cohort(batch)


__all__ = [
    "PRESETS",
    "ScoringHook",
    "XenoLocusDetector",
    "identify_hgt",
]
