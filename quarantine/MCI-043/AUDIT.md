# Audit — MCI-043 "Deterministic Certification and Covering Geometry" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-043:** remains in quarantine
- **Source audited:** `MCI_043_Deterministic_Certification_and_Covering_Geometry.ipynb` (reconstructed notebook, not original historical code; SHA-256 `07d52937f3989261cd873c8b98319d2980b68230e96adb8e126ae669b5dbee49`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-043_Deterministic_Certification_and_Covering_Geometry.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct volume lower bound and grid formula.
- A valid probe bracket based on the 1-Lipschitz distance function.
- An explicit counterexample to unchecked intrinsic-dimension reduction.

## 3. Findings
1. **Probe bracket.** It always contains the exact Voronoi fill distance (0/600 violations) and overstates it by ≤ 5.4%. With exact values the jittered pass rate for U ≤ 0.35 rises from 91.7% to 97.7%.
2. **Middle ground.** Coordinate-wise derivative bounds give valid certificates between the 2-D slice and the full 6-D grid. The slice is valid with a penalty λ/2 per inactive coordinate.
3. **Design families.** Halton and LHS cover poorly; scrambled Sobol matches jitter; none reaches the grid.
4. **Not new:** volume bounds, Voronoi geometry, QMC designs.
- **The previous-stage audit was a text claim** about MCI-042 ("stream text identical: True"). The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Analytically verified:** grid and volume formulas (original); weighted-ℓ¹ certificate.
- **Computationally tested (seeds 43, 4341):** bracket validity; design comparison.
- **Partly rejected → `negative_results/NR-046.md`:** "low discrepancy implies poor covering".

## 5. D-011 checklist
- No oracle: designs and certificates use only declared assumptions and data; truth is used for evaluation only. ✔
- Baselines as listed in the notebook. ✔
- Validity/undercoverage or optimality gaps counted. ✔
- Equal budgets per comparison. ✔
- Seeds: 43, 4341. ✔
- Figures fig0–fig4 saved by executed code. ✔
- Uncertainty: replication counts and MC standard errors stated in the notebook. ✔
