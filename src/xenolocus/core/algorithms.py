"""Original mathematical algorithms for reference-free HGT & MGE detection.

Implements the three core computational engines of XenoLocus from pure NumPy
and SciPy primitives:

1. **MSCDT (Multi-Scale Compositional Divergence Tensor):** Computes Laplace-
   smoothed Karlin dinucleotide relative abundance and trinucleotide frequency
   tensors across nested window scales in :math:`O(L)` time via prefix sums,
   evaluating square-root Jensen-Shannon metric divergence against a robustly
   trimmed host baseline.
2. **AMTS-GC (Adaptive Markov Transition Surprise & GC-Skew Phase-Coherence):**
   Fits a 2nd-order host Markov chain exclusively on core chromosomal windows
   to measure per-base excess log-likelihood surprise, fused with a complex
   GC/AT-skew phasor Haar-wavelet phase-disruption detector.
3. **ERSBR (Entropy-Regularized Spectral Boundary Refinement & Circular-Block
   Calibration):** Applies Tikhonov diffusion over a banded 1D compositional
   similarity graph Laplacian, refines exact genomic breakpoints via fine-scale
   two-sample JSD contrast, and calibrates empirical p-values, Benjamini-
   Hochberg FDR q-values, and Bayesian posterior HGT probabilities via a
   stationary circular-block null preserving host autocorrelation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from xenolocus.exceptions import (
    BiologicalValidationError,
    ConvergenceFailureError,
    InsufficientSignalError,
)
from xenolocus.utils.validators import (
    validate_probability_array,
    validate_unit_interval,
    validate_window_scales,
)

_EPS: float = 1e-12
_MAD_SCALE: float = 1.482602218505602


def jensen_shannon_distance(
    p: np.ndarray,
    q: np.ndarray,
    *,
    validate: bool = False,
) -> np.ndarray:
    """Compute the square-root Jensen-Shannon metric between probability distributions.

    For probability vectors :math:`P, Q \\in \\Delta^{K-1}`, computes:

    .. math::

        d_{\\mathrm{JS}}(P, Q) = \\sqrt{ \\frac{1}{2} D_{\\mathrm{KL}}(P \\| M)
        + \\frac{1}{2} D_{\\mathrm{KL}}(Q \\| M) }, \\quad M = \\frac{P + Q}{2}

    Using natural logarithms, :math:`d_{\\mathrm{JS}} \\in [0, \\sqrt{\\ln 2}]`
    satisfies non-negativity, symmetry, identity of indiscernibles, and the
    triangle inequality.

    Parameters
    ----------
    p : np.ndarray
        Array of shape ``(..., K)`` containing probability vectors along the last axis.
    q : np.ndarray
        Array of shape ``(..., K)`` or ``(K,)`` broadcastable to ``p``.
    validate : bool, default=False
        If True, explicitly validate finiteness and unit-sum constraints.

    Returns
    -------
    np.ndarray
        Array of shape ``p.shape[:-1]`` with JS metric values in ``[0, sqrt(ln 2)]``.

    Notes
    -----
    Time complexity is :math:`O(N K)` for :math:`N` vectors of dimension :math:`K`.
    """
    p_arr = validate_probability_array(p, name="p") if validate else np.asarray(p, dtype=np.float64)
    q_arr = validate_probability_array(q, name="q") if validate else np.asarray(q, dtype=np.float64)

    p_safe = np.clip(p_arr, 0.0, 1.0)
    q_safe = np.clip(q_arr, 0.0, 1.0)
    m = 0.5 * (p_safe + q_safe)

    # Numerically stable x * log(x / m) with convention 0 * log(0 / m) = 0
    kl_pm = np.where(p_safe > _EPS, p_safe * np.log((p_safe + _EPS) / (m + _EPS)), 0.0)
    kl_qm = np.where(q_safe > _EPS, q_safe * np.log((q_safe + _EPS) / (m + _EPS)), 0.0)
    jsd = 0.5 * np.sum(kl_pm + kl_qm, axis=-1)
    return np.sqrt(np.maximum(jsd, 0.0))


def robust_zscore(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Compute median/MAD robust z-scores immune to heavy outlier tails.

    Parameters
    ----------
    values : np.ndarray
        1D numeric array.

    Returns
    -------
    tuple[np.ndarray, float, float]
        ``(z_scores, median, mad_sigma)`` where ``mad_sigma = 1.4826 * MAD``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise BiologicalValidationError("Cannot compute robust_zscore on an empty array.")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    sigma = _MAD_SCALE * mad
    if sigma < _EPS:
        std = float(np.std(arr))
        sigma = std if std > _EPS else 1.0
    return (arr - med) / sigma, med, sigma


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values.

    Parameters
    ----------
    p_values : np.ndarray
        1D array of raw p-values in ``[0, 1]``.

    Returns
    -------
    np.ndarray
        1D array of adjusted q-values in ``[0, 1]`` preserving input order.
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    if n == 0:
        return np.array([], dtype=np.float64)
    if np.any((p < 0.0) | (p > 1.0)) or not np.all(np.isfinite(p)):
        raise BiologicalValidationError("All p-values must be finite numbers in [0.0, 1.0].")

    order = np.argsort(p, kind="mergesort")
    ranked_p = p[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    adjusted = ranked_p * (n / ranks)
    # Enforce monotonicity from largest to smallest rank
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    q = np.empty_like(adjusted)
    q[order] = adjusted
    return q


def build_kmer_prefix_sums(encoded_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct cumulative count tables for 1-mers, 2-mers, and 3-mers in O(L) time.

    Positions containing ambiguous bases (``-1``) are cleanly masked so that
    k-mers spanning an ambiguous nucleotide are excluded from counts.

    Parameters
    ----------
    encoded_seq : np.ndarray
        1D ``int8`` array of length ``L`` with values in ``{-1, 0, 1, 2, 3}``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(p1, p2, p3)`` of shapes ``(L+1, 4)``, ``(L, 16)``, and ``(L-1, 64)``
        storing prefix sums of canonical nucleotide, dinucleotide, and
        trinucleotide occurrences.
    """
    L = int(encoded_seq.shape[0])
    if L < 3:
        raise InsufficientSignalError("Sequence must be at least 3 bp long for k-mer prefix sums.")

    # 1-mer prefix sums: shape (L+1, 4)
    valid1 = encoded_seq >= 0
    idx1 = np.where(valid1, encoded_seq, 0)
    p1 = np.zeros((L + 1, 4), dtype=np.int32)
    rows1 = np.arange(1, L + 1)
    p1[rows1[valid1], idx1[valid1]] = 1
    np.cumsum(p1, axis=0, out=p1)

    # 2-mer prefix sums: shape (L, 16) where row t covers transitions ending before t
    b0 = encoded_seq[:-1]
    b1 = encoded_seq[1:]
    valid2 = (b0 >= 0) & (b1 >= 0)
    code2 = (b0.astype(np.int32) << 2) | b1.astype(np.int32)
    p2 = np.zeros((L, 16), dtype=np.int32)
    rows2 = np.arange(1, L)
    p2[rows2[valid2], code2[valid2]] = 1
    np.cumsum(p2, axis=0, out=p2)

    # 3-mer prefix sums: shape (L-1, 64)
    c0 = encoded_seq[:-2]
    c1 = encoded_seq[1:-1]
    c2 = encoded_seq[2:]
    valid3 = (c0 >= 0) & (c1 >= 0) & (c2 >= 0)
    code3 = (c0.astype(np.int32) << 4) | (c1.astype(np.int32) << 2) | c2.astype(np.int32)
    p3 = np.zeros((L - 1, 64), dtype=np.int32)
    rows3 = np.arange(1, L - 1)
    p3[rows3[valid3], code3[valid3]] = 1
    np.cumsum(p3, axis=0, out=p3)

    return p1, p2, p3


def _window_slices(sequence_length: int, scale: int, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute clipped [start, end) window coordinates around shared evaluation centers."""
    half = scale // 2
    starts = np.clip(centers - half, 0, max(0, sequence_length - scale))
    ends = np.minimum(starts + scale, sequence_length)
    return starts, ends


def compute_mscdt(
    encoded_seq: np.ndarray,
    *,
    window_scales: Sequence[int] = (2000, 5000, 10000),
    step_size: int = 500,
    dinuc_weight: float = 0.55,
    pseudocount: float = 0.5,
    prefix_sums: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray | float | tuple[int, ...]]:
    """Compute the Multi-Scale Compositional Divergence Tensor (MSCDT).

    For each evaluation center along the chromosome and each window scale
    :math:`w_m \\in \\mathcal{W}`:

    1. Extracts exact nucleotide, dinucleotide, and trinucleotide counts in
       :math:`O(1)` per window via prefix-sum differencing.
    2. Computes Laplace-smoothed **Karlin dinucleotide relative abundance**
       :math:`\\rho^*_{xy} = f_{xy} / (f_x f_y + \\varepsilon)` normalized to
       the 16-simplex, and the 64-simplex trinucleotide distribution.
    3. Estimates the **host chromosomal baseline** via coordinate-wise median
       (robust to large foreign islands).
    4. Evaluates the composite square-root Jensen-Shannon metric across scales
       and fuses scales via robust z-scoring.

    Parameters
    ----------
    encoded_seq : np.ndarray
        Validated ``int8`` encoded sequence array.
    window_scales : Sequence[int], default=(2000, 5000, 10000)
        Nested genomic window sizes in base pairs.
    step_size : int, default=500
        Stride between evaluation centers in base pairs.
    dinuc_weight : float, default=0.55
        Convex weight :math:`\\alpha \\in [0, 1]` on Karlin dinucleotide
        divergence versus trinucleotide divergence ``(1 - alpha)``.
    pseudocount : float, default=0.5
        Jeffreys/Laplace smoothing constant preventing zero-count degeneracy.
    prefix_sums : tuple[np.ndarray, np.ndarray, np.ndarray] | None, optional
        Precomputed ``(p1, p2, p3)`` prefix sums to avoid redundant scans.

    Returns
    -------
    dict[str, np.ndarray | float | tuple[int, ...]]
        Dictionary containing ``window_centers``, ``window_scales``,
        ``mscdt_matrix``, ``mscdt_zscore``, ``local_gc``, ``local_gc_skew``,
        ``dinuc_profiles``, and ``host_gc``.
    """
    L = int(encoded_seq.shape[0])
    scales = validate_window_scales(window_scales, step_size, L)
    alpha = validate_unit_interval(dinuc_weight, "dinuc_weight")
    if pseudocount <= 0.0:
        raise BiologicalValidationError("pseudocount must be strictly positive.")

    p1, p2, p3 = prefix_sums if prefix_sums is not None else build_kmer_prefix_sums(encoded_seq)

    # Shared evaluation grid covering [scales[0]//2, L - scales[0]//2]
    start_center = scales[0] // 2
    end_center = max(start_center + 1, L - scales[0] // 2)
    centers = np.arange(start_center, end_center, step_size, dtype=np.int64)
    if centers.size < 3:
        centers = np.linspace(start_center, end_center, num=max(3, min(10, L // 64)), dtype=np.int64)

    n_win = centers.size
    n_scales = len(scales)
    mscdt_matrix = np.zeros((n_win, n_scales), dtype=np.float64)
    z_matrix = np.zeros((n_win, n_scales), dtype=np.float64)

    local_gc = np.zeros(n_win, dtype=np.float64)
    local_gc_skew = np.zeros(n_win, dtype=np.float64)
    dinuc_profiles = np.zeros((n_win, 16), dtype=np.float64)

    for m, w in enumerate(scales):
        starts, ends = _window_slices(L, w, centers)

        # 1-mer counts
        c1 = (p1[ends] - p1[starts]).astype(np.float64)
        f1 = (c1 + pseudocount) / (np.sum(c1, axis=1, keepdims=True) + 4.0 * pseudocount)

        # 2-mer counts: transitions inside [start, end - 1)
        e2 = np.maximum(starts + 1, ends - 1)
        c2 = (p2[e2] - p2[starts]).astype(np.float64)
        f2 = (c2 + pseudocount) / (np.sum(c2, axis=1, keepdims=True) + 16.0 * pseudocount)

        # Karlin dinucleotide relative abundance rho*_xy = f_xy / (f_x * f_y)
        expected_2 = (f1[:, :, None] * f1[:, None, :]).reshape(n_win, 16)
        rho = f2 / (expected_2 + _EPS)
        q2 = rho / np.sum(rho, axis=1, keepdims=True)

        # 3-mer counts: triplets inside [start, end - 2)
        e3 = np.maximum(starts + 1, ends - 2)
        c3 = (p3[e3] - p3[starts]).astype(np.float64)
        q3 = (c3 + pseudocount) / (np.sum(c3, axis=1, keepdims=True) + 64.0 * pseudocount)

        # Robust coordinate-wise median baseline (immune to HGT contamination)
        host_q2 = np.median(q2, axis=0)
        host_q2 /= np.sum(host_q2)
        host_q3 = np.median(q3, axis=0)
        host_q3 /= np.sum(host_q3)

        d2 = jensen_shannon_distance(q2, host_q2)
        d3 = jensen_shannon_distance(q3, host_q3)
        d_comb = alpha * d2 + (1.0 - alpha) * d3

        mscdt_matrix[:, m] = d_comb
        z_col, _, _ = robust_zscore(d_comb)
        z_matrix[:, m] = z_col

        if m == 0:
            # Fine-scale local GC, GC-skew, and dinucleotide profile for graph construction
            gc_sum = c1[:, 1] + c1[:, 2]
            tot = np.sum(c1, axis=1) + _EPS
            local_gc = gc_sum / tot
            local_gc_skew = (c1[:, 2] - c1[:, 1]) / (gc_sum + _EPS)
            dinuc_profiles = q2

    # Scale weights emphasize finer scales slightly for boundary localization while
    # leveraging larger scales for noise suppression
    raw_weights = np.array([1.0 / np.sqrt(float(w)) for w in scales], dtype=np.float64)
    scale_weights = raw_weights / np.sum(raw_weights)
    mscdt_z = z_matrix @ scale_weights
    mscdt_z, _, _ = robust_zscore(mscdt_z)

    host_gc = float(np.median(local_gc))

    return {
        "window_centers": centers,
        "window_scales": scales,
        "mscdt_matrix": mscdt_matrix,
        "mscdt_zscore": mscdt_z,
        "local_gc": local_gc,
        "local_gc_skew": local_gc_skew,
        "dinuc_profiles": dinuc_profiles,
        "host_gc": host_gc,
    }


def compute_amts_gc(
    encoded_seq: np.ndarray,
    window_centers: np.ndarray,
    *,
    base_window: int = 2000,
    core_mask: np.ndarray | None = None,
    pseudocount: float = 1.0,
    prefix_sums: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Compute Adaptive Markov Transition Surprise & GC/AT-Skew Phase Disruption (AMTS-GC).

    Fits a 2nd-order Markov transition model :math:`T_{\\mathrm{host}}(b_t \\mid b_{t-2}, b_{t-1})`
    on core host chromosomal positions (excluding high-MSCDT putative alien loci),
    then computes per-window excess cross-entropy surprise :math:`\\Delta H(i)`.
    In parallel, constructs the complex compositional skew phasor
    :math:`\\psi(i) = \\gamma_{\\mathrm{GC}}(i) + \\mathrm{i}\\gamma_{\\mathrm{AT}}(i)`
    and computes a multi-window Haar-wavelet local phase-disruption score.

    Parameters
    ----------
    encoded_seq : np.ndarray
        Validated ``int8`` encoded sequence.
    window_centers : np.ndarray
        1D array of evaluation center coordinates (bp).
    base_window : int, default=2000
        Window size in bp for surprise averaging and skew phasor estimation.
    core_mask : np.ndarray | None, optional
        Boolean mask over ``window_centers`` indicating core host windows used
        to estimate the background Markov transition tensor.
    pseudocount : float, default=1.0
        Dirichlet/Laplace smoothing constant for transition probabilities.
    prefix_sums : tuple[np.ndarray, np.ndarray, np.ndarray] | None, optional
        Precomputed ``(p1, p2, p3)`` prefix sums.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary containing ``markov_surprise_zscore`` and ``skew_disruption_zscore``.
    """
    L = int(encoded_seq.shape[0])
    n_win = int(window_centers.shape[0])
    p1, _, p3 = prefix_sums if prefix_sums is not None else build_kmer_prefix_sums(encoded_seq)

    starts, ends = _window_slices(L, base_window, window_centers)

    # Estimate 2nd-order Markov transition tensor from core host windows
    if core_mask is not None and np.any(core_mask):
        e3 = np.maximum(starts + 1, ends - 2)
        win_c3 = (p3[e3] - p3[starts]).astype(np.float64)
        core_c3 = np.sum(win_c3[core_mask], axis=0).reshape(16, 4)
    else:
        core_c3 = p3[-1].astype(np.float64).reshape(16, 4)

    trans_probs = (core_c3 + pseudocount) / (
        np.sum(core_c3, axis=1, keepdims=True) + 4.0 * pseudocount
    )
    neg_log2_trans = -np.log2(np.clip(trans_probs, _EPS, 1.0))

    # Per-base surprise array of length L
    c0 = encoded_seq[:-2]
    c1 = encoded_seq[1:-1]
    c2 = encoded_seq[2:]
    valid3 = (c0 >= 0) & (c1 >= 0) & (c2 >= 0)
    ctx = np.where(valid3, (c0.astype(np.int32) << 2) | c1.astype(np.int32), 0)
    nxt = np.where(valid3, c2.astype(np.int32), 0)

    surprise = np.zeros(L, dtype=np.float64)
    # Assign host stationary entropy to masked positions so they are neutral
    host_entropy = float(np.sum(trans_probs * neg_log2_trans) / 16.0)
    surprise[2:] = np.where(valid3, neg_log2_trans[ctx, nxt], host_entropy)
    surprise[:2] = host_entropy

    # Prefix sum for O(1) window-mean surprise
    s_prefix = np.zeros(L + 1, dtype=np.float64)
    np.cumsum(surprise, out=s_prefix[1:])
    win_surprise = (s_prefix[ends] - s_prefix[starts]) / np.maximum(ends - starts, 1)
    markov_z, _, _ = robust_zscore(win_surprise)

    # Complex compositional skew phasor: psi(i) = GC_skew(i) + i * AT_skew(i)
    counts1 = (p1[ends] - p1[starts]).astype(np.float64)
    gc_skew = (counts1[:, 2] - counts1[:, 1]) / (counts1[:, 2] + counts1[:, 1] + _EPS)
    at_skew = (counts1[:, 0] - counts1[:, 3]) / (counts1[:, 0] + counts1[:, 3] + _EPS)
    phasor = gc_skew + 1j * at_skew

    # Local chromosomal neighborhood average via boxcar convolution (excluding self)
    flank = max(3, min(15, n_win // 10))
    kernel = np.ones(2 * flank + 1, dtype=np.float64)
    kernel[flank] = 0.0
    kernel /= np.sum(kernel)
    local_bg_real = np.convolve(np.pad(phasor.real, flank, mode="reflect"), kernel, mode="valid")
    local_bg_imag = np.convolve(np.pad(phasor.imag, flank, mode="reflect"), kernel, mode="valid")
    local_bg = local_bg_real + 1j * local_bg_imag

    phase_disruption = np.abs(phasor - local_bg)
    skew_z, _, _ = robust_zscore(phase_disruption)

    return {
        "markov_surprise_zscore": markov_z,
        "skew_disruption_zscore": skew_z,
    }


def build_similarity_laplacian(
    feature_profiles: np.ndarray,
    *,
    radius: int = 3,
    bandwidth: float | None = None,
) -> sparse.csc_matrix:
    """Construct a symmetric normalized 1D banded compositional similarity Laplacian.

    Connects each genomic window :math:`i` to neighbors :math:`j` within
    :math:`0 < |i - j| \\le r` with Gaussian compositional affinity
    :math:`W_{ij} = \\exp(-\\|q_i - q_j\\|_2^2 / (2\\sigma^2))`. Returns the
    symmetric normalized Laplacian :math:`\\mathcal{L} = I - D^{-1/2} W D^{-1/2}`,
    which is symmetric positive semi-definite with eigenvalues in ``[0, 2]``.

    Parameters
    ----------
    feature_profiles : np.ndarray
        2D array of shape ``(N, K)`` storing per-window compositional vectors.
    radius : int, default=3
        Neighborhood half-width along the chromosome.
    bandwidth : float | None, optional
        Gaussian kernel bandwidth :math:`\\sigma`. Defaults to the median
        adjacent Euclidean distance.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse ``(N, N)`` symmetric normalized graph Laplacian.
    """
    X = np.asarray(feature_profiles, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise BiologicalValidationError("feature_profiles must be a 2D array with at least 2 windows.")
    n = X.shape[0]
    r = max(1, min(int(radius), n - 1))

    # Estimate adaptive bandwidth from adjacent window distances
    adj_sq = np.sum((X[1:] - X[:-1]) ** 2, axis=1)
    if bandwidth is None:
        med_sq = float(np.median(adj_sq))
        two_sigma_sq = max(2.0 * med_sq, 1e-6)
    else:
        if bandwidth <= 0.0:
            raise BiologicalValidationError("bandwidth must be strictly positive.")
        two_sigma_sq = 2.0 * float(bandwidth) ** 2

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    for offset in range(1, r + 1):
        i_idx = np.arange(0, n - offset, dtype=np.int32)
        j_idx = i_idx + offset
        dist_sq = np.sum((X[i_idx] - X[j_idx]) ** 2, axis=1)
        # Spatial decay gently downweights farther neighbors
        w_ij = np.exp(-dist_sq / two_sigma_sq) / float(offset)
        rows.extend([i_idx, j_idx])
        cols.extend([j_idx, i_idx])
        vals.extend([w_ij, w_ij])

    W = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    ).tocsc()

    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sqrt_deg = np.where(deg > _EPS, 1.0 / np.sqrt(np.maximum(deg, _EPS)), 0.0)
    D_inv_sqrt = sparse.diags(inv_sqrt_deg, format="csc")
    I_mat = sparse.eye(n, format="csc", dtype=np.float64)
    L_norm = I_mat - (D_inv_sqrt @ W @ D_inv_sqrt)
    return L_norm.tocsc()


def spectral_graph_diffusion(
    signal: np.ndarray,
    feature_profiles: np.ndarray,
    *,
    diffusion_lambda: float = 1.5,
    radius: int = 3,
) -> np.ndarray:
    """Apply edge-preserving Tikhonov spectral diffusion ``(I + lambda * L)^{-1} s``.

    Because the affinity weight :math:`W_{ij}` drops sharply across true HGT
    boundaries, diffusion suppresses single-window stochastic noise inside
    homogeneous regions while preserving sharp step transitions at island edges.

    Parameters
    ----------
    signal : np.ndarray
        1D raw composite anomaly score array of length ``N``.
    feature_profiles : np.ndarray
        2D array of shape ``(N, K)`` storing per-window compositional vectors.
    diffusion_lambda : float, default=1.5
        Regularization strength :math:`\\lambda \\ge 0`. ``0.0`` returns the
        input unchanged.
    radius : int, default=3
        Banded graph neighborhood radius.

    Returns
    -------
    np.ndarray
        1D spectrally refined anomaly score array of length ``N``.
    """
    s = np.asarray(signal, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise BiologicalValidationError("signal must be a non-empty 1D array.")
    if diffusion_lambda < 0.0 or not np.isfinite(diffusion_lambda):
        raise BiologicalValidationError("diffusion_lambda must be finite and >= 0.")
    if diffusion_lambda == 0.0 or s.size < 3:
        return s.copy()

    L_norm = build_similarity_laplacian(feature_profiles, radius=radius)
    A = sparse.eye(s.size, format="csc", dtype=np.float64) + float(diffusion_lambda) * L_norm
    refined = spsolve(A, s)
    if not np.all(np.isfinite(refined)):
        raise ConvergenceFailureError("Spectral diffusion linear solver produced non-finite values.")
    return np.asarray(refined, dtype=np.float64)


def refine_island_boundaries(
    encoded_seq: np.ndarray,
    coarse_start: int,
    coarse_end: int,
    *,
    prefix_sums: tuple[np.ndarray, np.ndarray, np.ndarray],
    search_margin: int = 1500,
    fine_step: int = 100,
    pseudocount: float = 0.5,
) -> tuple[int, int]:
    """Pinpoint exact HGT island breakpoints via fine-resolution JSD contrast maximization.

    Around each coarse candidate boundary, evaluates a fine grid of candidate
    breakpoints :math:`b` by maximizing the Jensen-Shannon distance between
    the dinucleotide composition immediately inside vs. outside the locus.

    Parameters
    ----------
    encoded_seq : np.ndarray
        Encoded DNA sequence array.
    coarse_start : int
        Coarse 0-based start coordinate (bp).
    coarse_end : int
        Coarse 0-based end coordinate (bp).
    prefix_sums : tuple[np.ndarray, np.ndarray, np.ndarray]
        Precomputed ``(p1, p2, p3)`` prefix sums.
    search_margin : int, default=1500
        Search half-window (bp) around each coarse boundary.
    fine_step : int, default=100
        Resolution of breakpoint search in base pairs.
    pseudocount : float, default=0.5
        Laplace smoothing constant.

    Returns
    -------
    tuple[int, int]
        Refined ``(start, end)`` 0-based half-open genomic coordinates.
    """
    L = int(encoded_seq.shape[0])
    _, p2, _ = prefix_sums
    probe = max(500, min(2000, (coarse_end - coarse_start) // 2))

    def _optimize_edge(edge_pos: int, low: int, high: int) -> int:
        if high <= low + fine_step:
            return int(np.clip(edge_pos, 0, L))
        grid = np.arange(low, high + 1, fine_step, dtype=np.int64)
        left_s = np.maximum(0, grid - probe)
        left_e = np.maximum(left_s + 1, grid - 1)
        right_s = np.minimum(L - 2, grid)
        right_e = np.minimum(L - 1, grid + probe)

        c_left = (p2[left_e] - p2[left_s]).astype(np.float64) + pseudocount
        q_left = c_left / np.sum(c_left, axis=1, keepdims=True)

        c_right = (p2[right_e] - p2[right_s]).astype(np.float64) + pseudocount
        q_right = c_right / np.sum(c_right, axis=1, keepdims=True)

        contrast = jensen_shannon_distance(q_left, q_right)
        best_idx = int(np.argmax(contrast))
        return int(grid[best_idx])

    mid = (coarse_start + coarse_end) // 2
    s_low = max(0, coarse_start - search_margin)
    s_high = min(mid - fine_step, coarse_start + search_margin)
    refined_start = _optimize_edge(coarse_start, s_low, s_high)

    e_low = max(mid + fine_step, coarse_end - search_margin)
    e_high = min(L, coarse_end + search_margin)
    refined_end = _optimize_edge(coarse_end, e_low, e_high)

    if refined_end <= refined_start + fine_step:
        return int(coarse_start), int(coarse_end)
    return refined_start, refined_end


def circular_block_calibration(
    refined_scores: np.ndarray,
    candidate_spans: list[tuple[int, int]],
    *,
    n_permutations: int = 500,
    block_length: int = 5,
    prior_hgt_rate: float = 0.08,
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate empirical p-values, FDR q-values, and Bayesian posterior probabilities.

    Constructs a null distribution of segment mean scores via circular-block
    resampling (Politis & Romano, 1994) of the core host anomaly profile,
    preserving local genomic autocorrelation. Empirical p-values use the
    Phipson-Smyth ``(k + 1) / (B + 1)`` estimator, followed by Benjamini-
    Hochberg FDR control and empirical-Bayes posterior probability calibration.

    Parameters
    ----------
    refined_scores : np.ndarray
        1D array of spectrally refined per-window anomaly scores.
    candidate_spans : list[tuple[int, int]]
        List of ``(win_start_idx, win_end_idx)`` window-index spans for candidate loci.
    n_permutations : int, default=500
        Number of circular-block bootstrap null replicates.
    block_length : int, default=5
        Expected block size (in windows) for stationary circular resampling.
    prior_hgt_rate : float, default=0.08
        Prior probability :math:`\\pi_1` that a candidate region is horizontally
        acquired (typical bacterial genomes harbor 5–15% HGT DNA).
    seed : int | None, default=42
        Deterministic seed for ``np.random.default_rng``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(p_values, q_values, posterior_probabilities)`` each of shape ``(M,)``.
    """
    m = len(candidate_spans)
    if m == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    validate_unit_interval(prior_hgt_rate, "prior_hgt_rate", inclusive_low=False, inclusive_high=False)
    n = int(refined_scores.shape[0])
    rng = np.random.default_rng(seed)

    # Isolate core host distribution without truncating a pure-null genome:
    # exclude only extreme anomalous tails (Z > 3.0) so planted islands do not inflate the null.
    core_scores = refined_scores[refined_scores <= 3.0]
    if core_scores.size < max(10, block_length * 2):
        core_scores = refined_scores.copy()

    n_core = core_scores.size
    blk = max(1, min(int(block_length), n_core // 2))

    # Pre-generate stationary circular-block resampled null profiles
    n_blocks = int(np.ceil(n / blk))
    null_profiles = np.empty((n_permutations, n), dtype=np.float64)
    offsets = np.arange(blk, dtype=np.int64)[None, :]
    for b in range(n_permutations):
        starts = rng.integers(0, n_core, size=n_blocks)
        idx = (starts[:, None] + offsets) % n_core
        null_profiles[b] = core_scores[idx.ravel()[:n]]

    # Prefix sums along each null replicate for O(1) span mean lookup
    null_prefix = np.zeros((n_permutations, n + 1), dtype=np.float64)
    np.cumsum(null_profiles, axis=1, out=null_prefix[:, 1:])

    p_values = np.empty(m, dtype=np.float64)
    posteriors = np.empty(m, dtype=np.float64)

    for idx_c, (ws, we) in enumerate(candidate_spans):
        span_len = max(1, we - ws)
        obs_mean = float(np.mean(refined_scores[ws:we]))
        # Chromosome-wide scan-statistic null: maximum matched-length span mean per null replicate
        # This properly accounts for multiple-window selection bias on pure negative-control genomes.
        max_start = max(1, n - span_len + 1)
        all_span_means = (
            null_prefix[:, span_len : span_len + max_start] - null_prefix[:, :max_start]
        ) / float(span_len)
        null_max_means = np.max(all_span_means, axis=1)
        null_means = np.mean(all_span_means, axis=1)

        # Empirical scan-adjusted p-value with Phipson-Smyth +1 continuity correction
        exceed = int(np.sum(null_max_means >= obs_mean))
        p_val = (exceed + 1.0) / (n_permutations + 1.0)
        p_values[idx_c] = p_val

        # Parametric Gaussian-null vs. shifted-alternative Bayes factor for smooth posterior
        mu0 = float(np.mean(all_span_means))
        sd0 = max(float(np.std(all_span_means)), 0.20)
        z_eff = (obs_mean - mu0) / sd0
        # Alternative hypothesis: compositional anomaly shifted by delta >= 2.0 sigma
        log_bf = 0.5 * (z_eff**2 - max(0.0, z_eff - 2.5) ** 2) - 0.5 * np.log(2.0)
        log_odds = np.log(prior_hgt_rate / (1.0 - prior_hgt_rate)) + np.clip(log_bf, -30.0, 30.0)
        posteriors[idx_c] = float(1.0 / (1.0 + np.exp(-log_odds)))

    q_values = benjamini_hochberg(p_values)
    return p_values, q_values, posteriors


__all__ = [
    "jensen_shannon_distance",
    "robust_zscore",
    "benjamini_hochberg",
    "build_kmer_prefix_sums",
    "compute_mscdt",
    "compute_amts_gc",
    "build_similarity_laplacian",
    "spectral_graph_diffusion",
    "refine_island_boundaries",
    "circular_block_calibration",
]
