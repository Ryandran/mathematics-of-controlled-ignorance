# Audit — MCI-041 "Epistemic Risk Certificate" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-041:** remains in quarantine
- **Source audited:** `MCI_041_Epistemic_Risk_Certificate.ipynb` (reconstructed notebook, not original historical code; SHA-256 `bf1f28feb1d392dc8620562e45aa83374cec0189cee411721320af3ee9afa0d3`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-041_Epistemic_Risk_Certificate.ipynb`

## 1. Re-execution
- **Current environment (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1):**
  - The validation block (counts, bounds, NOT CERTIFIED) and the zero-miss budgets match exactly.
  - Two values change: the coverage estimate (0.5474 → 0.5478) and the detector calibration (82 → 84 successes, lower p 0.7449 → 0.7672).
  - The cause is that `Generator.binomial` produces different draws in NumPy 2.3.5 and 2.5.3 (verified directly with seed 41). NumPy's NEP 19 permits such changes for `Generator` distributions.
- **Original environment (NumPy 2.3.5, SciPy 1.17.0, matplotlib 3.10.8, re-created in a virtual environment):** **all printed values match exactly** except the Python patch version.
- **Classification:** exact reproduction in the original environment; approximate in the current one. No conclusion changes.

## 2. Strengths
- Correct one-sided Clopper–Pearson bounds, union-bound argument and zero-miss budgets.
- Clear distinction between marginal and simultaneous coverage. The notebook itself remarks that the maximum risk may not need Bonferroni.
- A sound demonstration that a single-hit calibration cannot identify dependence between hits.
- Careful scope: no posterior absence claim, review triggers, synthetic-only status, and the policy frozen before validation.

## 3. Findings
1. **The PASS/FAIL rule uses an unnecessary adjustment.**
   - Certifying max_j r_j ≤ δ is an intersection–union test (Berger, 1982), so per-scenario bounds at level γ suffice.
   - At N = 2000 with the true profile (max 0.4352, δ = 0.48), the IUT certifies with probability 0.943 and Bonferroni with probability 0.507. The original's NOT CERTIFIED is therefore close to a coin flip.
   - Size in the least favourable null configuration is 0.0466 ≤ 0.05.
   - N for 80% power: 1550 (IUT) vs 2600 (Bonferroni).
   - A fresh run (seed 4121), with the IUT rule declared before the data, gave **CERTIFIED** (maximum bound 0.4616).
2. **The certificate format mixes two claims.** The PASS decision concerns the maximum. The `upper_per_scenario` list is a simultaneous claim and needs adjusted bounds. They should be labelled separately.
3. **Optional stopping (quantified).** Naive re-validation at 8 looks gives false certification 0.088; at 16 looks it gives 0.102. A γ/L split restores control (0.007), at a power cost (0.69 vs 0.94 for a single look).
4. **Dependence (quantified).**
   - The independence bound (1 − L)² covers 0.81 at λ = 0.1, 0.06 at λ = 0.5 and 0.0001 at λ = 1.
   - The Fréchet bound 1 − L and direct validation of the joint event cover ≥ 0.95 for every λ.
5. **Not new:** Clopper–Pearson (1934), intersection–union tests (Berger, 1982), optional-stopping inflation, Fréchet bounds and confidence sequences (Howard et al., 2021) are established.
6. **The previous-stage audit was a text claim** ("joined streams identical=True" for MCI-040). The vault copy now contains the computed D-012 check: MCI-040 identical except the version line (2026-12-01).

## 4. Classification
- **Analytically verified / established:**
  - the original's Clopper–Pearson and union-bound statements;
  - the validity of the IUT;
  - the Fréchet bound.
- **Computationally tested (exact binomial; MC seeds 4111, 4121, 4131, 4132, 4141):**
  - power and size comparisons;
  - optional-stopping rates;
  - dependence coverage.
- **Rejected → `negative_results/NR-044.md`:**
  - "a valid worst-case miss certificate over K scenarios requires a multiplicity adjustment across scenarios";
  - "NOT CERTIFIED at N = 2000 indicates that the policy fails δ".

## 5. D-011 checklist
- No oracle in selection: the certification rule is declared before the fresh validation run; the post hoc IUT result on the original counts is labelled as illustration only. ✔
- Baselines: Bonferroni (original), IUT, looks-Bonferroni, single look, independence vs Fréchet vs direct bounds. ✔
- Misses and false discoveries: false certification (type I) and certification probability (power) for every rule. ✔
- Equal budgets: comparisons at equal N per scenario (and equal maximum N in Part C). ✔
- Seeds: 41 (original), 4111, 4121, 4131, 4132, 4141. ✔
- Figures saved by executed code (fig0–fig4). ✔
- Uncertainty: exact computations; MC checks with SE ≤ 0.0011 (Part B), ≈ 0.001–0.002 (Part C). ✔
