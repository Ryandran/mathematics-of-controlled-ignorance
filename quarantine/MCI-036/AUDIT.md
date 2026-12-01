# Audit — MCI-036 "Reusable Knowledge Library" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-036:** remains in quarantine
- **Source audited:** `MCI_036_Reusable_Knowledge_Library.ipynb` (reconstructed notebook, not original historical code; markdown in Indonesian)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-036_Reusable_Knowledge_Library.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seed 36. **All printed values match exactly** except the version line.

## 2. Strengths
- Separation of shared structure from mechanism records (parameters, units, validity, provenance).
- Equal observation budgets; exact χ² gate with checked false-rejection rate (≈ 5%); scratch baseline.
- Counterexample for unavailable actions; candid statement of the oracle-context assumption.

## 3. Findings
1. **The audit line for MCI-035 is a hard-coded constant** (`print(..., (3, True, True))`), not a computed check. In the vault copy a computed D-012 check is added and the constant is labelled as superseded (it is kept so that stored outputs remain consistent).
2. **Oracle context.** Retrieving the record from the pilot data (no metadata) matches the gated oracle context at σ ≤ 0.1 (~13× better than scratch), but at σ = 0.3 it selects a wrong record in 13–22% of known-world trials and assigns 83% of novel-world trials to an existing record; it is then no better than scratch for known worlds and ~5× worse for the novel one.
3. **The gate is a pre-test estimator.** Over deviations δ ∈ [0, 0.6] its maximum risk is 4.5–4.6× scratch; an empirical-Bayes blend stays within 1.17× scratch (same phenomenon as MCI-025).
4. **The library's value depends on metadata reliability.** Context-only reuse breaks even with scratch at 3% stale metadata (σ = 0.1) and 19% (σ = 0.3); gate 24% and blend 80% at σ = 0.3.
5. **Not new:** χ² gating, pre-test and empirical-Bayes estimators.

## 4. Classification
- χ² gate calibration, pre-test estimator behaviour: **Established knowledge**.
- Retrieval, hump and break-even results here: **Computationally tested** (seeds 3621, 3631; Part D analytic mixture of measured risks).
- "A mechanistic knowledge library with context metadata and a validation gate reliably reduces transfer risk" (general claim): **Rejected** → `negative_results/NR-039.md`.
