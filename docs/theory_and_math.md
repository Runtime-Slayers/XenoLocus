# Mathematical Theory & Algorithmic Foundations

XenoLocus detects horizontally acquired DNA without reference databases by unifying three complementary compositional, sequential, and graph-spectral principles.

---

## 1. Multi-Scale Compositional Divergence Tensor (MSCDT)

Given a nucleotide sequence $S = (b_0, \dots, b_{L-1}) \in \{\text{A},\text{C},\text{G},\text{T},\text{N}\}^L$, canonical bases are mapped to $\{0,1,2,3\}$ and IUPAC ambiguity symbols to $-1$. In a single linear pass ($O(L)$), XenoLocus constructs prefix-sum count tables $P^{(1)} \in \mathbb{N}^{(L+1)\times 4}$, $P^{(2)} \in \mathbb{N}^{L\times 16}$, and $P^{(3)} \in \mathbb{N}^{(L-1)\times 64}$, masking any $k$-mer spanning an ambiguous position.

For any window $[a, b)$ of scale $w_m \in \mathcal{W}$ (default $\mathcal{W} = \{2000, 5000, 10000\}$ bp), exact $k$-mer counts are extracted in $O(1)$ independent of window size via $P[b] - P[a]$. With Jeffreys/Laplace smoothing $\epsilon = 0.5$:

1. **Karlin Dinucleotide Relative Abundance Simplex** (Karlin & Burge, 1995):
   $$\rho^*_{xy} = \frac{f_{xy}}{f_x f_y + \varepsilon}, \qquad q^{(2)}_{xy} = \frac{\rho^*_{xy}}{\sum_{u,v} \rho^*_{uv}}$$
2. **Trinucleotide Simplex:** $q^{(3)} \in \Delta^{63}$.
3. **Robust Host Baseline:** Coordinate-wise median across chromosomal windows, $\bar{q}^{(k)} = \mathrm{median}_i(q^{(k)}_{i,m})$ renormalized to $\Delta^{4^k - 1}$, preventing large pathogenicity islands from biasing the host reference.
4. **Square-Root Jensen-Shannon Metric** (Lin, 1991):
   $$d_{\mathrm{JS}}(P, Q) = \sqrt{\tfrac{1}{2} D_{\mathrm{KL}}(P \| M) + \tfrac{1}{2} D_{\mathrm{KL}}(Q \| M)}, \quad M = \tfrac{1}{2}(P + Q)$$
   which satisfies non-negativity, symmetry, identity of indiscernibles, and the triangle inequality on $[0, \sqrt{\ln 2}]$.
5. **Scale Fusion:** Per-scale divergences $D(i, m) = \alpha d_{\mathrm{JS}}(q^{(2)}_{i,m}, \bar{q}^{(2)}) + (1-\alpha) d_{\mathrm{JS}}(q^{(3)}_{i,m}, \bar{q}^{(3)})$ are robustly standardized via median/MAD ($\tilde{\sigma} = 1.4826 \cdot \mathrm{MAD}$) and fused with inverse-square-root scale weights $\omega_m \propto w_m^{-1/2}$.

**Complexity:** $O(L + N_w |\mathcal{W}| \cdot 64)$ time and $O(L)$ memory.

---

## 2. Adaptive Markov Transition Surprise & GC/AT-Skew Phase Coherence (AMTS-GC)

To capture cryptic iso-GC islands whose bulk GC% matches the host, XenoLocus trains a 2nd-order Markov transition tensor $T_{\mathrm{host}}(b_t \mid b_{t-2}, b_{t-1})$ exclusively on core chromosomal windows (bottom 70% of MSCDT scores). Per-base log-likelihood surprise is:

$$s_t = -\log_2 T_{\mathrm{host}}(b_t \mid b_{t-2}, b_{t-1})$$

Averaged in $O(1)$ per window via prefix sums and robustly z-scored to yield $Z_{\mathrm{Markov}}(i)$.

In parallel, replicating bacterial chromosomes exhibit coherent leading/lagging strand asymmetry (Lobry, 1996). XenoLocus forms the complex compositional skew phasor:

$$\psi(i) = \gamma_{\mathrm{GC}}(i) + \mathrm{i}\gamma_{\mathrm{AT}}(i) = \frac{G_i - C_i}{G_i + C_i + \varepsilon} + \mathrm{i}\frac{A_i - T_i}{A_i + T_i + \varepsilon}$$

and measures local strand-bias phase disruption $|\psi(i) - \bar{\psi}_{\mathrm{flank}}(i)|$ against flanking chromosomal windows, yielding $Z_{\mathrm{Skew}}(i)$.

---

## 3. Entropy-Regularized Spectral Boundary Refinement & Calibration (ERSBR)

Raw fused anomaly scores $s(i) = w_1 Z_{\mathrm{MSCDT}}(i) + w_2 Z_{\mathrm{Markov}}(i) + w_3 Z_{\mathrm{Skew}}(i)$ suffer from sliding-window edge blur. XenoLocus builds a sparse banded 1D compositional similarity graph $W$ connecting windows $0 < |i - j| \le r$ with affinity:

$$W_{ij} = \frac{1}{|i - j|}\exp\!\left(-\frac{\|q^{(2)}_i - q^{(2)}_j\|_2^2}{2\sigma_q^2}\right)$$

Forming the symmetric normalized Laplacian $\mathcal{L} = I - D^{-1/2} W D^{-1/2}$ (symmetric PSD, eigenvalues in $[0, 2]$), XenoLocus solves the sparse Tikhonov system:

$$(I + \lambda \mathcal{L}) \hat{s} = s$$

Because $W_{ij}$ vanishes across true compositional discontinuities, diffusion suppresses noise inside homogeneous host or island regions without smearing sharp island boundaries.

Candidate loci are seeded via hysteresis thresholding, refined at fine bp resolution by maximizing two-sample dinucleotide $d_{\mathrm{JS}}$ contrast across each candidate edge, and calibrated via a **stationary circular-block scan-statistic null** (Politis & Romano, 1994) over non-outlier core windows ($Z \le 3.0$). Empirical $p$-values use Phipson-Smyth $+1$ correction, followed by Benjamini-Hochberg FDR control (Benjamini & Hochberg, 1995) and empirical-Bayes posterior HGT probabilities $P(\mathrm{HGT} \mid \text{region})$.
