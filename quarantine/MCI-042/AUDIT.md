# Audit — MCI-042 "Deterministic Bounds on Undetected Mechanisms" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-042:** remains in quarantine
- **Source audited:** `MCI_042_Deterministic_Bounds_on_Undetected_Mechanisms.ipynb` (reconstructed notebook, not original historical code; SHA-256 `327abe05da6d37b8bc09c7370280ca528f678f5144f216aa4ac203a26fd8a65f`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-042_Deterministic_Bounds_on_Undetected_Mechanisms.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1 (seed 42). **All printed values match exactly** except the version line.

## 2. Strengths
- A sharp Lipschitz amplitude bound with an explicit extremiser.
- Exact one-dimensional fill distances, computed from gaps.
- A valid smooth-bump counterexample showing that smoothness without a cap is not enough.
- Explicitly conditional certificate.

## 3. Findings
1. **Floating-point error.** For target 0.03 the original reports a minimum of n = 101. In exact rational arithmetic the minimum is 100, and its bound 0.03 meets the target; 0.03 − 0.02 is not exact in binary.
2. **The observed values are unused.** The exact McShane–Whitney envelope bound is always valid and never larger. Its median gain is only 10–12% of the excess on random trigonometric residuals.
3. **Adaptivity.**
   - A Shubert-type rule halves the excess at n = 32 (better for 99% of functions) but is worse at n ≤ 8.
   - On the zero-data worst-case path it is 1.06–2.0 times worse than midpoints.
4. **Random designs.** The IID gap grows like log n (median ratio to optimum / log n → 1.05 at n = 4096); jittered designs never exceed 2×.
5. **Not new:** McShane extension, optimal recovery, Piyavskii–Shubert search, maximal spacings, and the result that adaption gains at most a factor 2 for linear problems in information-based complexity.
6. **The previous-stage audit was a text claim** ("stream text identical: True" for MCI-041). The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Analytically verified (established):** the original bound and its sharpness; the envelope bound (exact supremum).
- **Computationally tested (seeds 4211, 4221, 4231):** adaptive comparison; random-design ratios.
- **Rejected → `negative_results/NR-045.md`:** "maximum-targeted adaptive sampling improves the worst-case certificate", and the *substantial* gain from using observed values.

## 5. D-011 checklist
- No oracle: the adaptive rule uses observed values only; the true amplitude is used for evaluation only. ✔
- Baselines: midpoint, crude bound, IID, jittered. ✔
- Validity counted (0 violations of the exact bound). ✔
- Equal budgets: equal n per comparison. ✔
- Seeds: 42, 4211, 4221, 4231. ✔
- Figures fig0–fig4 saved by executed code. ✔
- Uncertainty: medians over 500–4000 replications. ✔
