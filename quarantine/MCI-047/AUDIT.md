# Audit — MCI-047 "Unified Discovery Objective" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-047:** remains in quarantine
- **Source audited:** `MCI_047_Unified_Discovery_Objective.ipynb` (reconstructed notebook, not original historical code; SHA-256 `2ed5badecf50249b11f5926ac3277a3551228a71460016232823aa3431cbcc0f`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-047_Unified_Discovery_Objective.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct scalarisation and constraint statements.
- A valid unsupported-point counterexample.
- Explicit flags for the oracle OOD term and separability.

## 3. Findings
1. **Exact separability.** Joint = separate for 20,000/20,000 weight vectors.
2. **Prospective selectors.** AIC, BIC and LOO-CV have 2.5× the oracle's median extrapolation error; always choosing degree 2 beats them.
3. **Normalisation.** Rescaling one loss changes 19–79% of decisions.
4. **Not new:** scalarisation, Pareto theory, AIC/BIC/CV.
- **The previous-stage audit was a text claim** about MCI-046 ("stream equality: True"). The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Analytically verified:** separability.
- **Computationally tested (seeds 47, 4721):** selectors and normalisation.
- **Rejected → `negative_results/NR-050.md`:** the claim that the objective balances model choice against search effort.

## 5. D-011 checklist
- No oracle: the engine/selectors never see the truth; oracle quantities are labelled and used for evaluation only. ✔
- Baselines as listed in the notebook. ✔
- False acceptances/rejections or realised errors counted. ✔
- Equal budgets per comparison. ✔
- Seeds: 47, 4721. ✔
- Figures fig0–fig4 saved by executed code. ✔
- Uncertainty: replication counts, SEs and paired tests stated in the notebook. ✔
