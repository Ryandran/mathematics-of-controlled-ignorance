# MCI-001R — Discovery Quality Score without oracle information

> **Status: EXECUTED 2026-11-30.** Notebook `MCI_001R.ipynb` contains all outputs; per-trial results in `raw_results/`; environment in `env.lock`. Seed 101. Corrected re-run of MCI-001 under D-011.

**Hypothesis H1:** a product score $C\cdot P\cdot U$ computed from training data only (5-fold CV for P, an edge-extrapolation proxy for U) selects the true degree at least as often as BIC.

## Result (Scenario A, $y=2x+x^2$, 200 trials per noise level)
| σ | DQS train-only | BIC | AIC | 5-fold CV | Oracle score (reference only) |
|---|---|---|---|---|---|
| 0.1 | **100.0%** | 94.0% | 71.0% | 66.5% | 100.0% |
| 0.5 | **0.0%** | 97.0% | 76.5% | 70.0% | 100.0% |
| 1.0 | **0.0%** | 66.5% | 68.0% | 64.0% | 97.5% |
| 2.0 | **0.0%** | 24.0% | 38.5% | 41.5% | 66.5% |

At σ ≥ 0.5 the score selected degree 0 or 1 in every trial. When the true law is outside the candidate set (Scenario B, $y=e^x$) it again selected the simplest models and had the largest prediction error of all methods.

**H1: Rejected.** The score works only at very low noise. As noise grows, the fit factors P and U compress toward similar values for all candidates, while $C=1/(1+k)$ does not depend on the data, so the complexity term dominates and the score underfits. The factors are not on commensurate scales — exactly the concern recorded for stage 47 of the audit register ("terms not comparable without units or weights").

**Classification:** Rejected hypothesis → `negative_results/NR-005.md`. This generalizes NR-001: replacing the oracle with honest training-data estimates does not rescue the score.
