# Audit — MCI-003 "Discovery Gradient" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-003:** remains in quarantine
- **Source audited:** `MCI_003_Discovery_Gradient.ipynb` (researcher's vault; reconstructed notebook, not original historical code)
- **Question audited:** can a residual-guided action score $G(a)=\mathbb E[J_t-J_{t+1}\mid a]/C(a)$ reduce discovery cost?

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, seed 3 (original: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3).
**All printed outputs match exactly**: both summary tables, the missing-basis projection (≈2·10⁻¹⁵) and the pure-noise triple.

## 2. What the notebook does well
- It states the exact projection identity and its condition (orthonormal candidates).
- It separates candidate evaluations from model additions.
- Two good counterexamples: a basis missing from the dictionary (sin 17x), and pure noise, where greedy search lowers training loss while producing a non-zero fit to nothing.
- It says plainly that evaluation count is a proxy and that caching would change it.

## 3. Findings
1. **The proposed score G(a) is not implemented.** The code never estimates an *expected* improvement, never uses validation data in selection, and never divides by a cost. Selection is the largest absolute residual projection, i.e. **matching pursuit / greedy forward selection** (Mallat & Zhang, 1993). This is established.
2. **For an orthonormal dictionary, greedy search needs only one pass.** Removing one orthonormal component leaves the projections onto the others unchanged, so 8 greedy steps select exactly the 8 largest coefficients of a single projection (32 evaluations). Verified: identical selection sets in **600/600** trials.
3. **The cost-matched table is therefore misleading.** It reports "full" search at 0% recovery for a 32-evaluation budget, but the same selection is achievable at exactly 32 evaluations. The notebook mentions caching, yet the table invites the opposite conclusion.
4. **"Recovery" ignores false positives.** With a fixed 8 additions and 3 true terms, every run includes at least 5 false terms. Recovery counts only whether the 3 true terms were selected.
5. **No stopping rule and no standard baseline.** Random and random-subset selection are weak straw-man baselines. For orthonormal designs the standard method is coefficient thresholding (Donoho & Johnstone, 1994).

## 4. Exploratory check (executed 2026-11-30)
Script: `mci003_checks.py` (reuses the notebook's dictionary and greedy routine; 200 trials per noise level; seed 2026). Output: `mci003_checks_output.txt`. Threshold: universal hard threshold $\hat\sigma\sqrt{2\ln p/n}$ with $\hat\sigma$ estimated from the data (median absolute coefficient), so no oracle information is used.

| σ | Method | All 3 found | False positives (mean) | Clean MSE |
|---|---|---|---|---|
| 0.2 | Greedy, 8 terms (notebook) | 100% | 5.00 | 0.0062 |
| 0.2 | Threshold (data-driven) | 100% | 0.21 | **0.0014** |
| 1.0 | Greedy, 8 terms | 99.0% | 5.01 | 0.1515 |
| 1.0 | Threshold | 66.5% | 0.15 | **0.0596** |
| 3.0 | Greedy, 8 terms | 38.0% | 5.71 | 1.5809 |
| 3.0 | Threshold | 1.5% | 0.29 | **0.8275** |

**Interpretation.** The notebook's recovery advantage comes from always adding 8 terms. A data-driven stopping rule finds fewer true terms at high noise but makes far fewer false discoveries and predicts better in every setting. Which is preferable depends on the relative cost of missed and false discoveries; MCI should state that cost explicitly.

## 5. Classification
- Projection identity for orthogonal candidates: **Established knowledge**, correctly verified.
- "Residual-guided ranking beats random ranking": **true but trivial** (random ignores the data).
- "Full search is costly at matched budgets": **not supported** for orthonormal dictionaries (Finding 2).
- The proposed $G(a)$ as an expected-gain-per-cost criterion: **untested** (not implemented). The natural next test is a non-orthogonal dictionary, a held-out stopping rule and measured cost, as the notebook itself proposes for MCI-004.

## References
- Donoho, D. L., & Johnstone, I. M. (1994). Ideal spatial adaptation by wavelet shrinkage. *Biometrika, 81*(3), 425–455. https://doi.org/10.1093/biomet/81.3.425
- Mallat, S. G., & Zhang, Z. (1993). Matching pursuits with time-frequency dictionaries. *IEEE Transactions on Signal Processing, 41*(12), 3397–3415. https://doi.org/10.1109/78.258082
