# Audit — MCI-014 "Discovery Geometry" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-014:** remains in quarantine
- **Source audited:** `MCI_014_Discovery_Geometry.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-014_Discovery_Geometry.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, seed 14. **All printed values and tables match exactly**, except the version line and two machine-precision values: the identity error (6.4e-16 vs. 7.1e-16) and the orthogonal alignment (1.7e-16 vs. 1.5e-16).

## 2. Strengths
- Projection identity proved, checked, and its limits stated.
- Null selection bias demonstrated; independent validation used.
- **The audit note makes no unverified reproduction claim** ("inspected but not reexecuted"). This is consistent with D-012, so the vault copy was left unchanged.

## 3. Findings
1. **Repeats the geometry of MCI-003/004**; the new contributions are null optimism and validation.
2. **Optimism not given analytically.** It equals E[max of m χ²₁]/N: 6.9 effective degrees of freedom for m = 64 (cf. Ye, 1998).
3. **The planted-signal design is Cox's (1975) data-splitting problem**, but his exact max-statistic baseline was not used.
4. **The selected effect size (winner's curse) is not reported.**

## 4. Corrected results (executed 2026-11-30, seed 1414, 20,000 trials)

| Amplitude | Split (original) | Exact max-|z| on all data | Training estimate (when correct) | Validation estimate |
|---|---|---|---|---|
| 0 (null rate) | 4.8% | 4.9% | — | — |
| 2 | 14.5% | 29.2% | 3.09 | 1.99 |
| 3 | 55.1% | 80.8% | 3.53 | 3.00 |
| 4 | 88.8% | 98.9% | 4.17 | 4.00 |

Analytic formulas agree with simulation to within about 0.01.

## 5. Classification
- Identity, optimism, data splitting vs. exact tests, winner's curse: **Established knowledge**.
- "Residual alignment measures discovery" and "splitting is the appropriate validation when the selection is fully specified": **Rejected** → `negative_results/NR-017.md`.
