# Audit — MCI-044 "Unknown Regularity and the Fundamental Limits of Certification" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-044:** remains in quarantine
- **Source audited:** `MCI_044_Unknown_Regularity_and_the_Fundamental_Limits_of_Certification.ipynb` (reconstructed notebook, not original historical code; SHA-256 `c47b8429916e62f1f1a2f732c494e60824f97f9ac50833de033deeba542f9e52`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-044_Unknown_Regularity_and_the_Fundamental_Limits_of_Certification.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct analytic (deterministic) and smooth (randomised) impossibility results, kept separate with scope stated.
- A sharp curvature-based restoration.
- An honest treatment of secants as lower bounds.

## 3. Findings
1. **Inflation cannot rescue the plug-in.** Undercoverage converges to P(no site in support) = (1 − 2a)ⁿ.
2. **The randomised lower bound is attained.** The randomly shifted grid misses with probability exactly 1 − nw, so the bound is the minimax value.
3. **Noisy plug-in.** It covers a smooth sinusoid but becomes uninformative, growing from 0.97 to 29 as n rises from 16 to 512.
4. **Not new:** polynomial annihilators, bump functions, union bounds, interpolation remainder.
- **The previous-stage audit was a text claim** about MCI-043 ("stream text identical: True"). The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Analytically verified:** original impossibility results; missed-support limit; attainment of 1 − nw.
- **Computationally tested (seeds 44, 4411, 4421, 4431):** all parts.
- **Partly rejected → `negative_results/NR-047.md`:** small-n undercoverage of the noisy plug-in.

## 5. D-011 checklist
- No oracle: designs and certificates use only declared assumptions and data; truth is used for evaluation only. ✔
- Baselines as listed in the notebook. ✔
- Validity/undercoverage or optimality gaps counted. ✔
- Equal budgets per comparison. ✔
- Seeds: 44, 4411, 4421, 4431. ✔
- Figures fig0–fig4 saved by executed code. ✔
- Uncertainty: replication counts and MC standard errors stated in the notebook. ✔
