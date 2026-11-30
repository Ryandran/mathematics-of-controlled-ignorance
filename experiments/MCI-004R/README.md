# MCI-004R — Residual-driven discovery: search failure or identifiability?

> **Status: EXECUTED 2026-11-30.** Notebook `MCI_004R.ipynb` contains all outputs; per-trial results in `raw_results/`; environment in `env.lock`. Seed 404. Corrected re-run of MCI-004 under D-011.

## H1 — Is the true structure identifiable? **Supported.**
The true pair {x, sin 3x} was the best-fitting two-term model in **100%** of 200 trials, both noise-free and at σ = 0.1. The low recovery in MCI-004 is therefore a failure of greedy search, not of the data.

Cause: strong collinearity on [−2, 2] — |r| = 0.995 (x² vs cos x), 0.978 (x vs sin x), 0.917 (x vs x³).

## H2 — Does best-subset BIC do better? **Supported.**
Exact recovery of the true structure (in-dictionary case, 200 trials):

| σ | Greedy-4 (MCI-004) | Validated (MCI-004) | Greedy + BIC | Subset BIC (100 pts) | Subset BIC pooled (200 pts) |
|---|---|---|---|---|---|
| 0.1 | 0.0% | 0.0% | 0.0% | **80.0%** | **87.5%** |
| 0.5 | 0.0% | 0.0% | 0.0% | **76.0%** | **85.5%** |
| 1.0 | 0.0% | 3.0% | 3.5% | **63.0%** | **82.0%** |

Null case (no structure), share of runs selecting any spurious term:

| σ | Greedy-4 | Validated | Greedy + BIC | Subset BIC | Subset BIC pooled |
|---|---|---|---|---|---|
| 0.1 | 100% | **0.0%** | 20.5% | 20.5% | 12.5% |
| 1.0 | 100% | **0.0%** | 15.5% | 16.5% | 9.5% |

## Interpretation
1. **Prediction ≠ discovery.** Every greedy variant predicts almost perfectly at σ = 0.1 yet never recovers the exact structure. A model can be predictively adequate while structurally wrong — this is Manifesto §6 ("an accurate prediction does not necessarily imply a complete explanation") made measurable.
2. **Greedy search is myopic under collinearity.** Exhaustive search over the same dictionary succeeds; greedy search never does. Where exhaustive search is infeasible (large dictionaries), this is a real limitation for residual-driven discovery.
3. **Validated greedy is conservative.** It almost never adds spurious terms, but it also almost never finds the true structure: a strong false-discovery control with very low power.
4. **Exploratory observation (out-of-dictionary case).** When the truth contains sin 9x (absent from the dictionary), subset BIC adds more terms as data increase (≈3.2 terms with 100 points, ≈4.0 with 200 at σ = 0.1), trying to imitate the missing term with available ones. Growth of selected complexity with sample size may be a usable *symptom* of Type II ignorance. **Status: Exploratory idea; untested; likely related to known BIC behaviour under misspecification — check the SLR.**

## Classification
- H1: Computationally tested (supported). H2: Computationally tested (supported).
- "Greedy residual-driven selection recovers true structure": Rejected → `negative_results/NR-007.md`.
