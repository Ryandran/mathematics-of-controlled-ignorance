# Audit — MCI-009 "Minimum Predictive Representation Dimension" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-009:** remains in quarantine
- **Source audited:** `MCI_009_Minimum_Predictive_Representation_Dimension.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-009_Minimum_Predictive_Representation_Dimension.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5 (original NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3), seed 9. **All printed (stream) outputs match exactly** except the version line. *Correction 2026-11-30 (D-012 check):* the displayed AR-error table also contains noise-free values of about 10⁻²⁸ to 10⁻³⁰, which differ in round-off (e.g. 2.849956e-28 vs. 2.798735e-28). All other table entries match, and the whole output is equal within floating-point tolerance.

## 2. Strengths
- Correctly identified as established realization theory; cites Ho & Kalman (1966) and Ljung (1999).
- Exact counterexamples (unobserved and aliased modes).
- Honest labelling of the 5% rule as a heuristic and of the AR curves as descriptive.

## 3. Findings
1. **Relative 5% cutoff ignores noise.** It discards a genuine noise-free weak mode (singular values ≈ 1.5% of the largest). Once σ ≳ 0.1 it counts noise as structure (median rank 27–32). On pure noise it always reports 32.
2. **No calibrated baseline.** Gavish & Donoho (2014, *IEEE Trans. Inf. Theory* 60(8), 5040–5053) provide the standard unknown-noise hard threshold.
3. **No order selection**, although the original recommends validation-based selection.
4. **Carried-over audit claim** ("MCI-008 executed successfully; stream outputs identical: True") with no code performing it. This is the same pattern as in MCI-007 and MCI-008.

## 4. Corrected results (executed 2026-11-30; seeds 909 and 919; 200 trials per setting)

| Rule | Strong signal, rank 4 | Pure noise, rank 0 | Weak mode detected |
|---|---|---|---|
| 5% cutoff (original) | 100% up to σ = 0.05, 0% at σ ≥ 0.2 | 0% (median 32) | never (except a coincidental 19% at σ = 0.1) |
| Gavish–Donoho | 97.5–100% at all σ | 95–98% | 99–100% for σ ≤ 0.01; 89.5% / 33% / 3% at σ = 0.02 / 0.03 / 0.05 (predicted limit ≈ 0.024) |
| Largest gap | 100% | 0% by construction | only without noise |

**BIC-selected AR order:** 4 in 100% of trials without noise. With noise, a median of 8–11 and order 4 in at most 1.5% of trials.

## 5. Classification
- Realization theory and the calibrated threshold: **Established knowledge**.
- Detection limit σ ≈ 0.024 for the weak mode: **Computationally tested**.
- "Representation dimension can be read from data without specifying noise, data length and criterion": **Rejected** → `negative_results/NR-012.md`.
