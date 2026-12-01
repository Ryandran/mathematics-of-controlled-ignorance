# Audit — MCI-046 "Universal Discovery Engine" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-046:** remains in quarantine
- **Source audited:** `MCI_046_Universal_Discovery_Engine.ipynb` (reconstructed notebook, not original historical code; SHA-256 `8fe99dc126077b0d79a2f1287b49c1e6493b701b169e256b0d1c4de94a007dc0`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-046_Universal_Discovery_Engine.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1. **All printed values match exactly** except the version line.

## 2. Strengths
- Honest scope and an explicitly flagged heuristic validation.
- Paired noise across designs.
- Clear separation of rejection from identification.

## 3. Findings
1. **Near-library false acceptance.** It reaches 73–91% for c ≤ 0.1.
2. **Calibrated validation.** The exact residual covariance brings false rejection from 5.8–8.8% to 4.2–6.1% (exact size 5.1%).
3. **Adaptive vs fixed.** The difference is not significant (p ≈ 0.11–0.12) and reverses sign under calibration.
4. **Not new:** linear-model residual theory, power, McNemar's test.
- **The previous-stage audit was a text claim** about MCI-045 ("stream equality True"). The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Analytically verified:** calibrated statistic.
- **Computationally tested (seeds 46, 4611, 4621):** all parts.
- **Rejected → `negative_results/NR-049.md`:** "accepted = correct"; the adaptive advantage.

## 5. D-011 checklist
- No oracle: the engine/selectors never see the truth; oracle quantities are labelled and used for evaluation only. ✔
- Baselines as listed in the notebook. ✔
- False acceptances/rejections or realised errors counted. ✔
- Equal budgets per comparison. ✔
- Seeds: 46, 4611, 4621. ✔
- Figures fig0–fig4 saved by executed code. ✔
- Uncertainty: replication counts, SEs and paired tests stated in the notebook. ✔
