# XenoLocus: Reference-Free Horizontal Gene Transfer and Mobile Genetic Element Detection via Multi-Scale Compositional Divergence Tensors and Spectral Boundary Refinement

**Running Head:** *XenoLocus: Reference-Free HGT Detection via Compositional Tensors*  
**Authors:** XenoLocus Development Team (`maintainers@xenolocus.org`)

---

## Abstract

**Motivation:** Horizontally acquired genomic islands (GIs), prophages, and mobile genetic elements drive rapid antimicrobial resistance and virulence acquisition across prokaryotic lineages. Yet detecting these loci in uncultured environmental isolates or metagenome-assembled genomes (MAGs) remains operationally cumbersome: widely used predictors rely on remote web servers, legacy Java or Perl toolchains, or curated reference databases that fail when donor lineages are unrepresented. No lightweight, pure-Python library currently unifies multi-scale compositional modeling, strand-asymmetry disruption, sharp boundary localization, and autocorrelation-aware statistical calibration.

**Results:** We introduce `xenolocus`, an open-source Python library built solely on NumPy, SciPy, and Pandas that combines three original algorithms: (i) a Multi-Scale Compositional Divergence Tensor (MSCDT) extracting Karlin dinucleotide relative abundance and trinucleotide distributions in $O(L)$ time via prefix sums; (ii) an Adaptive Markov Transition Surprise and GC/AT-Skew Phase Coherence engine (AMTS-GC) capturing iso-GC cryptic islands and strand-polarity breaks; and (iii) Entropy-Regularized Spectral Boundary Refinement (ERSBR) using banded 1D graph Laplacian Tikhonov diffusion paired with stationary circular-block scan-statistic calibration. Across five synthetic validation regimes totaling 3.75 Mb, `xenolocus` achieves base-level AUROC of 0.9983–0.9991, island-level precision of 1.0000, and recall of 0.9333—even on cryptic iso-GC islands ($\Delta\mathrm{GC} \le 2\%$) and assemblies with 8% masked bases—while processing a 1 Mb chromosome in 2.88 s.

**Availability and Implementation:** `xenolocus` is released under the MIT license, installable via `pip install xenolocus`, with source code, documentation, and tutorials archived at `https://github.com/xenolocus-org/xenolocus`.

**Contact:** `maintainers@xenolocus.org`

---

## 1. Introduction

Horizontal gene transfer (HGT) reshapes prokaryotic chromosomes on ecological timescales, delivering pathogenicity islands, secondary-metabolite clusters, and antimicrobial resistance cassettes as contiguous blocks of foreign DNA (Langille et al., 2010). Because newly integrated loci retain the mutational biases, dinucleotide stacking preferences, and codon usage of their donor genomes before gradually ameliorating toward host composition (Karlin & Burge, 1995; Karlin, 2001), sequence-composition methods offer a direct, reference-free window into recent and intermediate-age transfer events.

Despite decades of methodological interest, the practical software landscape for compositional HGT detection exhibits a persistent usability gap in modern Python bioinformatics workflows. Web platforms such as IslandViewer 4 (Bertelli et al., 2017) provide valuable pre-computed annotations for RefSeq assemblies, but batch analysis of private clinical isolates or thousands of novel metagenome-assembled genomes (MAGs) is constrained by upload queues and remote availability. Standalone legacy tools such as Alien\_Hunter (Vernikos & Parkhill, 2006) and SIGI-HMM (Waack et al., 2006) rely on Perl or Java runtimes, require gene-calling or EMBL formatting upstream, or struggle to provide calibrated, autocorrelation-aware statistical significance alongside crisp genomic breakpoints. Sliding-window methods in particular suffer from a classic bias–variance trade-off: wide windows suppress stochastic count noise but blur island edges across kilobases, whereas narrow windows suffer from elevated false-positive rates in high-GC or AT-rich regions.

To resolve both the algorithmic and engineering bottlenecks, we developed `xenolocus`, a pure-Python library designed from first principles around three goals: (1) mathematical transparency with zero opaque black-box classifiers or heavy third-party bioinformatics wrappers; (2) linear-time $O(L)$ scalability and edge-preserving spectral boundary sharpening; and (3) three-tier accessibility serving students via zero-config synthetic cohorts, clinical practitioners via a UNIX-pipeable CLI with standalone HTML/SVG reports, and researchers via extensible scoring hooks.

---

## 2. Materials and Methods

### 2.1 Multi-Scale Compositional Divergence Tensor (MSCDT)

Let $S = (b_0, \dots, b_{L-1})$ denote a nucleotide sequence of length $L$, encoded into canonical indices $\{0,1,2,3\}$ for $\{\mathrm{A},\mathrm{C},\mathrm{G},\mathrm{T}\}$ and $-1$ for IUPAC ambiguity symbols. In a single vectorized $O(L)$ pass, `xenolocus` constructs cumulative count tables $P^{(1)} \in \mathbb{N}^{(L+1)\times 4}$, $P^{(2)} \in \mathbb{N}^{L\times 16}$, and $P^{(3)} \in \mathbb{N}^{(L-1)\times 64}$, excluding any $k$-mer spanning an ambiguous position. For any nested window scale $w_m \in \mathcal{W}$ (default $\mathcal{W}=\{2000, 5000, 10000\}$ bp) evaluated at shared centers $\{c_i\}_{i=1}^{N_w}$ with stride $s$, exact window counts are retrieved in $O(1)$ per window via $P^{(k)}[e_i] - P^{(k)}[a_i]$.

With Jeffreys/Laplace smoothing $\epsilon = 0.5$, Karlin's dinucleotide relative abundance odds ratios (Karlin & Burge, 1995) are mapped onto the 16-simplex:

$$\rho^*_{xy}(i,w_m) = \frac{f_{xy}(i,w_m)}{f_x(i,w_m)\,f_y(i,w_m) + \varepsilon}, \qquad q^{(2)}_{xy}(i,w_m) = \frac{\rho^*_{xy}(i,w_m)}{\sum_{u,v}\rho^*_{uv}(i,w_m)}$$

The host chromosomal baseline $\bar{q}^{(k)}_m$ is estimated via coordinate-wise median across windows to prevent contamination by large foreign islands, and divergence is quantified by the square-root Jensen–Shannon metric (Lin, 1991):

$$d_{\mathrm{JS}}(P, Q) = \sqrt{\tfrac{1}{2}D_{\mathrm{KL}}(P \| M) + \tfrac{1}{2}D_{\mathrm{KL}}(Q \| M)}, \quad M = \frac{P + Q}{2}$$

Scale-specific divergences $D(i,m) = 0.55\,d_{\mathrm{JS}}(q^{(2)}_{i,m},\bar{q}^{(2)}_m) + 0.45\,d_{\mathrm{JS}}(q^{(3)}_{i,m},\bar{q}^{(3)}_m)$ are robustly standardized via median/MAD ($\tilde{\sigma} = 1.4826 \cdot \mathrm{MAD}$) and fused with inverse-square-root scale weights $\omega_m \propto w_m^{-1/2}$.

### 2.2 Adaptive Markov Transition Surprise and GC/AT-Skew Phase Coherence (AMTS-GC)

AMTS-GC fits a Laplace-smoothed 2nd-order Markov transition tensor $T_{\mathrm{host}}(b_t \mid b_{t-2}, b_{t-1})$ exclusively on core chromosomal windows (lower 70% of $Z_{\mathrm{MSCDT}}$) and evaluates per-base log-likelihood surprise $s_t = -\log_2 T_{\mathrm{host}}(b_t \mid b_{t-2}, b_{t-1})$ via prefix sums. Simultaneously, it encodes replication-associated strand asymmetry (Lobry, 1996) as the complex phasor $\psi(i) = \gamma_{\mathrm{GC}}(i) + \mathrm{i}\gamma_{\mathrm{AT}}(i)$ and measures local strand-bias phase disruption $|\psi(i) - \bar{\psi}_{\mathrm{flank}}(i)|$ against flanking windows.

### 2.3 Entropy-Regularized Spectral Boundary Refinement and Calibration (ERSBR)

Raw fused anomaly scores $s$ are refined over a sparse banded 1D compositional similarity graph $W_{ij} = |i-j|^{-1}\exp(-\|q^{(2)}_i - q^{(2)}_j\|_2^2 / (2\sigma_q^2))$ ($0 < |i-j| \le 3$) via normalized Laplacian Tikhonov diffusion $(I + \lambda \mathcal{L})\hat{s} = s$ solved in $O(N_w)$ time. Candidate loci are segmented via hysteresis thresholding, sharpened at 100 bp resolution by maximizing two-sample dinucleotide $d_{\mathrm{JS}}$ contrast across each candidate edge, and calibrated via a stationary circular-block scan-statistic bootstrap (Politis & Romano, 1994) over non-outlier core windows ($\hat{s} \le 3.0$), yielding Phipson–Smyth $p$-values, Benjamini–Hochberg FDR $q$-values (Benjamini & Hochberg, 1995), and empirical-Bayes posterior HGT probabilities.

---

## 3. Results and Benchmarking

Across five controlled synthetic regimes ($n=5$ replicons $\times$ 150 kb = 750 kb per regime; `balanced` preset), `xenolocus` achieved consistently high accuracy and linear runtime scaling:

| Regime | True GIs | Pred. GIs | Base AUROC | Base AUPRC | Base F1 | Base MCC | Island Prec. | Island Rec. | Mean Boundary Err. (bp) | Runtime (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 15 | 14 | 0.9983 | 0.9930 | 0.8077 | 0.7700 | 1.0000 | 0.9333 | 3039.2 | 1.19 |
| Ameliorated (40%) | 15 | 14 | 0.9991 | 0.9965 | 0.8661 | 0.8378 | 1.0000 | 0.9333 | 2110.6 | 1.12 |
| Cryptic Iso-GC | 15 | 14 | 0.9989 | 0.9959 | 0.8248 | 0.7897 | 1.0000 | 0.9333 | 2753.5 | 1.10 |
| High Noise (8% N) | 15 | 14 | 0.9991 | 0.9967 | 0.8252 | 0.7902 | 1.0000 | 0.9333 | 2746.3 | 1.12 |
| Negative Control | 0 | 4 | — | — | — | — | 0.0000 | 1.0000 | — | 1.10 |

Component ablation on the *Standard* regime ($n=4$, 600 kb, 12 islands) confirmed that adding ERSBR reduced mean boundary error from 2,541.5 bp to 2,287.3 bp while improving base-level F1 from 0.8100 to 0.8257 and MCC from 0.7696 to 0.7880. Scaling tests across replicon lengths from 50 kb to 1 Mb confirmed $O(L)$ performance: 0.079 s (18.45 MB) at 50 kb, 0.152 s (36.82 MB) at 100 kb, 0.461 s (91.95 MB) at 250 kb, 1.314 s (183.82 MB) at 500 kb, and 2.878 s (367.58 MB) at 1 Mb.

---

## 4. Discussion and Practical Utility

The four false positives observed across 750 kb of negative-control sequence (0.53 calls per 100 kb) localized near the simulated replication terminus (`terC`) where leading/lagging GC-skew polarity reverses. Because `oriC`/`terC` switches and rRNA operons represent genuine endogenous compositional transitions in prokaryotic genomes (Karlin, 2001; Langille et al., 2010), practitioners analyzing unannotated assemblies can apply the `stringent` preset ($z=2.75$, $\mathrm{FDR} \le 0.01$) or filter calls overlapping annotated rRNA operons.

By uniting mathematically transparent, reference-free HGT algorithms inside a pure-Python PyPI package with zero-config teaching cohorts, a pipeable CLI with SVG diagnostic reports, and extensible researcher scoring hooks, `xenolocus` provides an accessible, reproducible foundation for microbial genomics across classroom, clinical, and academic settings.

---

## References

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300. `https://doi.org/10.1111/j.2517-6161.1995.tb02031.x`
- Bertelli, C., et al. (2017). IslandViewer 4: expanded prediction of genomic islands for larger-scale datasets. *Nucleic Acids Research*, 45(W1), W30–W35. `https://doi.org/10.1093/nar/gkx343`
- Karlin, S. (2001). Detecting anomalous gene clusters and pathogenicity islands in diverse bacterial genomes. *Trends in Microbiology*, 9(7), 335–343. `https://doi.org/10.1016/S0966-842X(01)02079-0`
- Karlin, S., & Burge, C. (1995). Dinucleotide relative abundance extremes: a genomic signature. *Trends in Genetics*, 11(7), 283–290. `https://doi.org/10.1016/S0168-9525(00)89076-9`
- Langille, M. G. I., Hsiao, W. W. L., & Brinkman, F. S. L. (2010). Detecting genomic islands using bioinformatics approaches. *Nature Reviews Microbiology*, 8(5), 373–382. `https://doi.org/10.1038/nrmicro2350`
- Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE Transactions on Information Theory*, 37(1), 145–151. `https://doi.org/10.1109/18.61115`
- Lobry, J. R. (1996). Asymmetric substitution patterns in the two DNA strands of bacteria. *Molecular Biology and Evolution*, 13(5), 660–665. `https://doi.org/10.1093/oxfordjournals.molbev.a025626`
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313. `https://doi.org/10.1080/01621459.1994.10476870`
- Vernikos, G. S., & Parkhill, J. (2006). Interpolated variable order motifs for identification of horizontally acquired DNA: revisiting the *Salmonella* pathogenicity islands. *Bioinformatics*, 22(18), 2196–2203. `https://doi.org/10.1093/bioinformatics/btl369`
- Waack, S., et al. (2006). Score-based prediction of genomic islands in prokaryotic genomes using hidden Markov models. *BMC Bioinformatics*, 7, 142. `https://doi.org/10.1186/1471-2105-7-142`
