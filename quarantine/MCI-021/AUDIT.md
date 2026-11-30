# Audit — MCI-021 "Systematic vs. Random Discovery" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-021:** remains in quarantine
- **Source audited:** `MCI_021_Systematic_vs_Random_Discovery.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-021_Systematic_vs_Random_Discovery.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 21. **All printed values match exactly** except the version line.

## 2. Strengths
- A correct minimax proof for the circle (union bound, matched by a randomly shifted grid), with exact formulas checked by assertion.
- A convexity argument for imperfect independent hits, plus the shared-failure counterexample.
- The coverage certificate is explicitly distinguished from a posterior probability of absence.

## 3. Findings
1. **The adaptive case left open is closed by the original's own argument.** With no false positives, the all-miss path is a fixed sequence of queries, so adaptivity cannot beat the grid under imperfect hits either.
2. **The design need not know the width.** The shifted grid is minimax for every width w and every hit probability p simultaneously. For n = 32 and w ∈ [0.001, 0.6], the minimum grid/random ratio is 1.000.
3. **Only the extreme correlations were studied.** With partially shared failure, splitting a budget of 64 queries across 4 independent sensors raises detection from 44.4% to 59.0% (s = 0.5), from 62.1% to 73.1% (s = 0.7) and from 79.9% to 83.2% (s = 0.9).
4. **Two dimensions, unknown shape** (n = 100, area 0.005, 24 orientations). Worst cases, re-estimated on fresh data:
   - square lattice: 0.141–0.354;
   - rank-1 lattice: 0.188–0.370;
   - both below random (0.394) for aspect ratios ≥ 4;
   - scrambled Sobol: 0.388–0.422; above random for aspect ratio ≤ 16, slightly below it at 25.
5. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-020 reproduced exactly except for the version line (2026-11-30).

## 4. Classification
- 1-D coverage theory and convexity argument: **Established knowledge**.
- Shared-failure diversity and 2-D results: **Computationally tested** (seeds 2121–2124).
- "A systematic grid is a better discovery design than random sampling" (general claim beyond 1-D, known shape): **Rejected** → `negative_results/NR-024.md`.
