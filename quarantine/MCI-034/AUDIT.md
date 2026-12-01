# Audit — MCI-034 "Temporal Scaling and Structural Equivalence" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-034:** remains in quarantine
- **Source audited:** `MCI_034_Temporal_Scaling_and_Structural_Equivalence.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-034_Temporal_Scaling_and_Structural_Equivalence.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seed 34. All printed values reproduce except the version line and the last digits of one round-off value (2.99e-14 vs 2.98e-14). **Equal within tolerance.**

## 2. Strengths
- Exact nondimensionalisation with a correctly scoped completeness claim for the damped-oscillator family.
- An explicit statement of what normalisation loses (absolute rates), with a minimax bound and a correct two-hypothesis observation design confirmed by Monte Carlo.
- All methods compared on the same matrices; abstentions counted as errors.

## 3. Findings
1. **Why the invariant key loses to the spectrum under noise:** its error scales with σ/ω. At σ = 0.2, key accuracy is 0.33 for ω ∈ [0.25, 0.5] vs 0.97 for ω ∈ [2, 4]; up to 42% of the slowest systems have det ≤ 0 (key undefined). The median error of ζ̂ approximately collapses on σ/ω.
2. **The plug-in key is not the best rule.** Orbit-distance classification (likelihood over rotation and frequency) gains 5 and 12 points over the key at σ = 0.2 and 0.5 (equal at 0.05), but only 0.6 and 3.3 points over the original's spectral match.
3. **Rate estimation needs design.** For k ∈ [0.1, 1] with 4 observations, the original's two-hypothesis time gives RMSE(log k) 0.090 (worst quintile 0.113); a two-stage adaptive design gives 0.071 (worst 0.075), close to the oracle Cramér–Rao bound 0.068.
4. **Not new:** nondimensionalisation, likelihood-ratio classification, Cramér–Rao bound, sequential design.
5. **The previous-stage audit was a text claim** ("per-cell stream equality=True" for MCI-033). The vault copy now contains the computed D-012 check: MCI-033 identical except the version line (2026-12-01).

## 4. Classification
- Nondimensionalisation, Bayes error for two rates, Cramér–Rao bound: **Established knowledge**.
- σ/ω scaling, orbit-classification and design results here: **Computationally tested** (seeds 34, 3441); orbit distances are optimiser upper bounds.
- "A dimensionless (time-scale-invariant) key recognises structural classes robustly under noise" (general claim): **Rejected** → `negative_results/NR-037.md`.
