# Audit — MCI-039 "Adaptive Discovery and the Limits of Adaptivity" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-039:** remains in quarantine
- **Source audited:** `MCI_039_Adaptive_Discovery_and_the_Limits_of_Adaptivity.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-039_Adaptive_Discovery_and_the_Limits_of_Adaptivity.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18 and NumPy 2.5.3, seed 39. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct no-clue theorem (all-negative-path argument), including imperfect detection with the integer convex envelope.
- Exact clue-model analysis with the 13/48 threshold and the reversal case; we verified that querying before diagnosing gives the same (1 + 6q)/7.
- Correct minimax conclusion for unknown q (q = 1/8 makes any diagnostic policy ≤ 1/4).

## 3. Findings
1. **Minimax regret differs from minimax hit.** Fixed search has worst regret 0.625; a mix (fixed with probability 13/48) bounds regret at 65/384 ≈ 0.169.
2. **Repeated searches make clues learnable.** Over 300 searches, Thompson sampling's cumulative regret is at most 3.8 across q ∈ {0.05,…,0.9}, vs 162 (always fixed) and 57 (always trust).
3. **The no-clue limit is a property of hit/miss feedback.** With directional feedback, (probabilistic) bisection needs a median of 6 / 10 / 20 queries (p = 1 / 0.8 / 0.65) for w = 0.01, against up to 100 for the grid.
4. **Not new:** minimax regret, Thompson sampling (Thompson, 1933), probabilistic bisection (Waeber et al., 2013).
5. **The previous-stage audit was a text claim** ("per-cell stream equality=True" for MCI-038). The vault copy now contains the computed D-012 check: MCI-038 identical except the version line (2026-12-01).

## 4. Classification
- No-clue theorem and clue-model optimum: **Established knowledge / analytically verified** (the original's derivations are correct).
- Regret, learning and directional-feedback results: **Computationally tested** (seeds 3921, 3931, 3941); the minimax-regret mix is also analytic.
- "Adaptivity cannot reduce the risk of missing a mechanism without a reliable clue" (general claim): **Rejected** → `negative_results/NR-042.md`.
