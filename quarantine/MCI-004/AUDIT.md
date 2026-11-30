# Audit — MCI-004 "Residual-Driven Discovery" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-004:** remains in quarantine
- **Source audited:** `MCI_004_Residual_Driven_Discovery.ipynb` (reconstructed notebook, not original historical code)
- **Question audited:** can residual-guided selection distinguish real structure from noise?

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, seed 4 (original: SciPy 1.17.0). **All printed outputs match exactly.**

## 2. What the notebook does well
- Non-orthogonal dictionary (the step MCI-003 recommended).
- Separate train, validation and test locations; the test set is never used for selection.
- Exact SSE gain verified at every greedy step.
- Honest limitations: adaptive reuse of validation data, no familywise guarantee, unequal costs.

## 3. Findings
1. **Very low structural recovery despite near-zero prediction error.** At σ = 0.1, both true terms were included in only 38% (greedy) and 31.5% (validated) of trials, with test MSE ≈ 0.0007.
2. **The structure is identifiable; the search is the problem.** In MCI-004R, the true pair {x, sin 3x} was the best-fitting two-term model in **200/200** trials, both noise-free and at σ = 0.1. Greedy fails because the dictionary is highly collinear on [−2, 2] (|r| = 0.978 between x and sin x; standardized condition number ≈ 1.3·10⁷), so the first greedy step locks onto a proxy term.
3. **No standard training-only baseline** (D-011).
4. **Unequal data budgets.** Validated greedy uses 200 observations (train + validation), greedy uses 100.
5. **The "selection_rate" column is uninformative** for non-null cases (always ≈ 1).

## 4. Classification
- "Validated greedy suppresses spurious terms under the null": **Computationally tested, supported** (0–0.5% false selection).
- "Residual-driven greedy selection recovers the true structure": **Rejected** in this dictionary → `negative_results/NR-007.md`; see `experiments/MCI-004R`.
