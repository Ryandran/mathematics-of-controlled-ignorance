# Audit — MCI-013 "Autonomous Hypothesis Generation" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-013:** remains in quarantine
- **Source audited:** `MCI_013_Autonomous_Hypothesis_Generation.ipynb` (reconstructed notebook, not original historical code; written in Indonesian)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-013_Autonomous_Hypothesis_Generation.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 13. **All printed values and tables match exactly** except the version line.

## 2. Strengths
- A complete generate–measure–update–check loop, with paired comparisons and intervals.
- Fresh-data χ² model check.
- Honest limitations, including the top-12 index tie-break; no novelty claim.

## 3. Findings
1. **Random is the only baseline.** Against a fixed spread design, uncertainty sampling (maximum predictive variance; Settles, 2012) and full EIG, EIG's advantage largely disappears.
2. **Title versus content.** The "hypothesis generation" is enumeration of a fixed 72-law grammar with unit coefficients, as the original itself states.
3. **Validation power not analysed.** Non-rejection is weak evidence for small departures.
4. **Text-only audit claim** about MCI-012. It has been replaced in the vault copy by the computed D-012 check: MCI-012 reproduced except for the version line.

## 4. Corrected results (executed 2026-11-30; seeds 1313/1314)

**Exact identification after 8 measurements (300 paired trials)**

| Rule | σ = 0.2 | σ = 0.5 |
|---|---|---|
| Random | 94.0% | 54.3% |
| Fixed spread | 96.7% | 67.3% |
| Max predictive variance | 99.7% | 79.3% |
| EIG top-12 (original) | 99.7% | 81.0% |
| EIG full | 99.7% | 80.0% |

- Max predictive variance is about 100 times cheaper per decision than EIG top-12. Full EIG costs roughly 20 times more than EIG top-12.
- **Near-grammar law (1+δ)·x + x², σ = 0.2:** posterior > 0.95 in 98–100% of trials. Fresh-data rejection is 1.0 / 10.5 / 43.0 / 85.5 / 98.0% at δ = 0.1–0.5, against an analytic non-central χ² power of 2.3 / 11.9 / 44.9 / 85.3 / 98.9%.

## 5. Classification
- Bayesian adaptive design, uncertainty sampling, χ² model checks: **Established knowledge**.
- "EIG is what makes adaptive identification effective": **Rejected** in this setting → `negative_results/NR-016.md`.
- Reporting a detection limit with each accepted law: **Exploratory idea** (principle for Paper III).
