# Audit — MCI-015 "Adaptive Contradiction Search" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-015:** remains in quarantine
- **Source audited:** `MCI_015_Adaptive_Contradiction_Search.ipynb` (reconstructed notebook, not original historical code; written in Indonesian)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-015_Adaptive_Contradiction_Search.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 15. **All printed values and tables match exactly** except the version line.

## 2. Strengths
- Correct KL and score-test derivation; analytic power agrees with simulation.
- Confirmation points are shown to be unable to contradict.
- Pilot data are separated from the final test; honest scope.

## 3. Findings
1. **The fixed-design result repeats MCI-007**, including its blind spot (a fully specified null).
2. **Unequal budgets.** The balanced comparator used 6 observations, against 8 for the adaptive search.
3. **Metric.** The plain rejection rate counts rejections after a wrongly chosen region; detect-and-identify is the relevant measure.
4. **Text-only audit claim** about MCI-014. It has been replaced in the vault copy by the computed D-012 check: MCI-014 reproduced within floating-point tolerance (version line and two values at about 1e-16 differ).

## 4. Corrected results (executed 2026-11-30, seeds 1515/1516)

**Null y = a·x² with a estimated (n = 8, σ = 0.25):**
- The single point 1/√3 has power **0%** at every c.
- A symmetric pair ±1/√3 gives 58.6% (c = 0.5) and 99.3% (c = 1).

**Detect and identify at equal budget, amplitude 1:**

| K regions, n | Balanced, exact max test | Two-stage, pilot 1 | Two-stage, pilot 2 |
|---|---|---|---|
| 2, 8 | **80.1%** | 74.0% | 76.7% |
| 2, 16 | **98.2%** | 76.4% | 88.0% |
| 4, 16 | 71.8% | 58.1% | **76.5%** |
| 8, 16 | 29.1% | **43.4%** | — |

The original's 6-observation comparator reached 66.3% (K = 2, n = 8).

## 5. Classification
- Score tests, discrimination designs, two-stage designs, exact max tests: **Established knowledge**.
- "Adaptive two-stage search is superior to balanced search" (general claim): **Rejected** → `negative_results/NR-018.md`.
