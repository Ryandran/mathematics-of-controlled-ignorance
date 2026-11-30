# Audit — MCI-002 "Discovery Landscape" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-002:** remains in quarantine
- **Source audited:** `MCI_002_Discovery_Landscape.ipynb` (researcher's vault; reconstructed notebook, not original historical code)
- **Question audited:** does accounting for representation cost, $J(R,M)=L(R)+L(M|R)+L(D|R,M)$, change model selection?

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, seed 2 (original: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3).
**All printed outputs match exactly**: the single-run table, the 12-row recovery summary, the selection crosstab and the missing-dictionary table.

## 2. What the notebook does well
- It states that MDL is established and claims no novelty.
- It declares the coding scheme completely (prefix codes, 8-bit coefficients, Elias gamma residuals).
- It labels the oracle test RMSE as unavailable in real discovery.
- It states that the omit-R criterion's failure is expected by construction.
- The missing-dictionary counterexample correctly separates search-space adequacy from scoring.

## 3. Findings
1. **Grid-alignment artifact.** All true coefficients (1, 2, 1) lie exactly on the 0.125 coefficient grid, so rounding snaps fitted coefficients to the truth. This produces test RMSE = 0.0000 even with noise σ = 0.125. With slightly off-grid coefficients (1.07, 1.93, 0.96), the median test RMSE of the selected model is 0.1185 and recovery drops from 91% to 80% (σ = 0.125).
2. **No standard baseline.** The only comparisons are a deliberately flawed accounting (omit-R) and an oracle. Against BIC, using the same data and dictionary, the notebook's MDL criterion recovers the true family **less often** in every tested setting.
3. **The omit-R comparison is not evidence.** Hiding the lookup table's cost makes the lookup win 1,200 of 1,200 times by construction. The notebook says so; this result should not be cited as support for the objective.
4. **Ties are broken silently.** In the cubic counterexample, linear and sine both reach J = 257; `idxmin` returns the first in dictionary order.
5. **Figure not saved to file.**

## 4. Exploratory check (executed 2026-11-30)
Script: `mci002_checks.py` (reuses the notebook's own coding functions; 100 trials per function and noise level; seed 2026). Output: `mci002_checks_output.txt`.

| Setting | σ | MDL $J_{full}$ recovery | BIC recovery | MDL median test RMSE |
|---|---|---|---|---|
| On-grid coefficients (as in MCI-002) | 0.125 | 91.0% | 96.25% | 0.0000 |
| On-grid coefficients | 0.5 | 63.0% | 78.0% | 0.2506 |
| Off-grid coefficients | 0.125 | 80.25% | 93.75% | 0.1185 |
| Off-grid coefficients | 0.5 | 63.5% | 82.5% | 0.3176 |

Limitations: one dictionary of four bases; one coding scheme; BIC applied to quantized targets; the true family is in the dictionary.

## 5. Classification
- "Counting representation cost prevents a memorizing lookup from winning": **Established knowledge** (two-part MDL), correctly illustrated.
- "This specific code ranks representations better than standard criteria": **not supported** in the tested setup (BIC better in all four settings).
- Zero test RMSE at σ = 0.125: **artifact** of grid-aligned true coefficients.
