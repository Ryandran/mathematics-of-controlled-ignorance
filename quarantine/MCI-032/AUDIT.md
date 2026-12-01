# Audit — MCI-032 "Invariant Incompleteness" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-032:** remains in quarantine
- **Source audited:** `MCI_032_Invariant_Incompleteness.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-032_Invariant_Incompleteness.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seed 32. **All printed values match exactly** except the version line.

## 2. Strengths
- Three distinct error measures (FAR, FRR, FSER) with the prior-dependence of FSER stated.
- Correct exact theory (nullity sequence complete at depth 2 for n = 4) and a correct Bayes bound for arbitrarily close classes.
- Paired design across noise levels and an untuned threshold.

## 3. Findings
1. **The noisy collapse is mainly caused by the fixed rank threshold.** On the same 20,000 pairs, nearest singular-value template matching has FAR = FRR = FSER = 0 at σ = 0.05 (rank rule: FSER 0.58, FRR 0.61) and FSER 0.018 at σ = 0.1 (rank rule 0.65); a quadratic discriminant trained at the known σ gives 0.002. All rules fail at σ = 0.3.
2. **Abstention, recommended but not tested, controls risk only if calibrated.** At σ = 0.2 a posterior threshold cuts FSER from 0.22 to 0.04 (recall 0.32), but a nominal 1% level yields 3.9% (σ = 0.2) and 14.9% (σ = 0.3) because the posterior is over-confident.
3. **Non-orthogonal coordinates (stated as untested) expose an asymmetry.** Each less generic Jordan class lies in the closure of every more generic one (Gerstenhaber, 1961): conditioning-bounded orbit distances fall to 0.001–0.17 at κ = 1000, while reverse distances stay at 1–1.73. A degenerate structure cannot be certified against a generic one without a bound on the coordinate change. Both fingerprints lose accuracy under ill-conditioned T (rank rule 0.35, template 0.77 at κ = 100, σ = 0.01).
4. **Not new:** Jordan theory; Gerstenhaber (1961) closure order; posterior abstention.
5. **The previous-stage audit was a text claim** ("stream text match per cell: True" for MCI-031). The vault copy now contains the computed D-012 check: MCI-031 identical except the version line (2026-12-01).

## 4. Classification
- Nullity sequences, Bayes bound, closure order: **Established knowledge**.
- Threshold, abstention and closure-distance results here: **Computationally tested** (seeds 32, 3221, 3231, 3232); orbit distances are optimiser upper bounds.
- "Refining exact invariants (nullity sequences) yields a reliable test of structural equivalence for noisy observed laws" (general claim): **Rejected** → `negative_results/NR-035.md`.
