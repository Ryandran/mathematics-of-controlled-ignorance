# Audit — MCI-028 "Meta-Law Discovery" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-028:** remains in quarantine
- **Source audited:** `MCI_028_Meta_Law_Discovery.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-028_Meta_Law_Discovery.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18 and NumPy 2.5.3, seed 28. **All printed values match exactly** except the version line. The original's own previous-stage note honestly reported "exact text match = False" for MCI-027, which is consistent with the round-off found there.

## 2. Strengths
- Prediction error and exact structural recovery are reported separately.
- Paired comparison with full and additive OLS.
- A minimax counterexample.
- Candid limitations (the dictionary contains the truth; BIC carries no finite-sample guarantee).

## 3. Findings
1. **Low exact recovery is unexplained in the original.** It comes from BIC false inclusions (0.78–0.95 per replicate; misses ≤ 0.07). A χ² argument predicts ≈ 0.46 exact recovery; observed 0.39–0.47.
   - EBIC (γ = 1) raises exact recovery to 0.69–0.82.
   - Stability selection raises it to 0.96–0.98 (0.75 in the blocked σ = 0.15 cell, where it misses 0.25 terms per replicate).
   - Prediction error is unchanged or better.
2. **No post-selection inference.** Naive intervals cover 84–86% overall and 0% for spurious terms. Sample splitting gives 94–96%, with intervals about 50% wider.
3. **The interaction trap is only described, not run.** The original meta-law itself violates effect heredity, so heredity-constrained selection never recovers it (exact 0%) and has RMSE 8–35× larger. On y = ab, both heredity grammars stop at the intercept.
4. **Not new:** BIC (Schwarz, 1978), EBIC (Chen & Chen, 2008), stability selection (Meinshausen & Bühlmann, 2010), post-selection inference (Berk et al., 2013), effect heredity (Hamada & Wu, 1992).
5. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-027 is equal within tolerance, with one machine-precision difference (2026-12-01).

## 4. Classification
- Selection criteria, stability selection, post-selection inference, heredity: **Established knowledge**.
- Recovery, coverage and heredity results here: **Computationally tested** (seeds 2821–2824); the false-inclusion rate is also derived analytically.
- "Forward BIC selection identifies the meta-law and its coefficients reliably when the dictionary contains the truth" (general claim): **Rejected** → `negative_results/NR-031.md`.
