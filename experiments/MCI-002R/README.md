# MCI-002R — Two-part MDL code versus standard criteria

> **Status: EXECUTED 2026-11-30.** Notebook `MCI_002R.ipynb` contains all outputs; per-trial results in `raw_results/`; environment in `env.lock`. Seed 202. Corrected re-run of MCI-002 under D-011.

**Hypothesis H1:** with off-grid true coefficients, the MCI-002 description length $J_{full}$ recovers the true family at least as often as BIC.

## Result (Scenario A, 4 families × 100 trials per setting)
| Coefficients | σ | $J_{full}$ | BIC | AIC | 5-fold CV |
|---|---|---|---|---|---|
| Off-grid (main test) | 0.125 | 80.25% | **87.50%** | 81.25% | 78.00% |
| Off-grid | 0.5 | 65.25% | **76.50%** | 69.50% | 67.50% |
| On-grid (MCI-002 setting) | 0.125 | 90.50% | **95.75%** | 88.00% | 84.25% |
| On-grid | 0.5 | 67.00% | **79.50%** | 72.75% | 69.00% |

Standard error ≈ 1–2.4 percentage points. On-grid coefficients again give zero in-domain error at σ = 0.125 for all criteria, confirming the grid artifact.

**H1: Rejected.** BIC beats $J_{full}$ by 7–11 points off-grid and 5–12 points on-grid.

**New finding — a confound, not a scoring issue.** Most errors are *linear ↔ sine* confusions (for $J_{full}$, off-grid: 62 linear truths labelled sine, 97 sine truths labelled linear). On $[-1,1]$, $\sin x \approx x$, so the two families are nearly indistinguishable with these data. No criterion can fix this; only a wider observation range can. This is a concrete instance of the identifiability problem in the research foundation (§6).

**Classification:** "This code ranks representations better than BIC": Rejected → `negative_results/NR-006.md`. "Counting representation cost stops a lookup table from winning": Established (MDL), correctly illustrated in MCI-002.
