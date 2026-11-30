# MCI-003R — Discovery Gradient implemented as an expected-gain stopping rule

> **Status: EXECUTED 2026-11-30.** Notebook `MCI_003R.ipynb` contains all outputs; per-trial results in `raw_results/`; environment in `env.lock`. Seed 303. Corrected re-run of MCI-003 under D-011.

**Key derivation (established, not new).** For an orthonormal dictionary, the unbiased estimate of the expected prediction gain from adding candidate $j$ is $b_j^2 - 2\sigma^2/n$. With unit cost, $G(a_j)>0 \iff |b_j|>\sqrt2\,\sigma/\sqrt n$, which is the Mallows $C_p$ / AIC rule. Implementing the proposed discovery gradient faithfully therefore *rediscovers* a 1973 criterion.

**Hypothesis H1:** the faithful $G(a)$ rule gives lower clean prediction error than the fixed 8-term greedy procedure of MCI-003.

## Result (Scenario A, 200 trials per noise level; every method uses one projection pass = 32 evaluations)
| σ | Method | All 3 found | False positives | Clean MSE |
|---|---|---|---|---|
| 0.2 | Greedy-8 (MCI-003) | 100% | 5.00 | 0.0061 |
| 0.2 | **G(a) = Cp** | 100% | 3.22 | 0.0048 |
| 0.2 | BIC rule | 100% | 0.62 | 0.0020 |
| 0.2 | Universal threshold | 100% | 0.23 | **0.0014** |
| 1.0 | Greedy-8 | 97.5% | 5.03 | 0.1595 |
| 1.0 | **G(a) = Cp** | 95.0% | 3.18 | 0.1249 |
| 1.0 | BIC rule | 76.5% | 0.65 | 0.0736 |
| 1.0 | Universal threshold | 64.0% | 0.25 | **0.0676** |
| 3.0 | Greedy-8 | 33.5% | 5.76 | 1.5528 |
| 3.0 | **G(a) = Cp** | 24.0% | 3.65 | 1.2505 |
| 3.0 | BIC rule | 6.0% | 0.73 | 0.8298 |
| 3.0 | Universal threshold | 1.5% | 0.26 | **0.8142** |

**H1: Supported** (computationally tested): $G(a)$ beats greedy-8 at every noise level.
**But** it is not the best rule. It still makes about 3 false discoveries per run, because its unit cost treats a false discovery as free. Stricter rules (BIC, universal threshold) trade missed discoveries for far fewer false ones and predict better.

**Implication for Pillar II.** The threshold that a discovery rule should use is set by the *relative cost of false versus missed discoveries*. Making that cost explicit is a concrete, testable direction for Paper II; whether it adds anything beyond multiple-testing and decision-theoretic literature must be checked in the SLR.

**Classification:** H1 — Computationally tested (supported). "$G(a)$ with unit cost is a good discovery rule" — not supported relative to BIC/thresholding in this setting.
