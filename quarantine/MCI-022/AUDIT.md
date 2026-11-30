# Audit — MCI-022 "Dimension Reduction Paradox" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-022:** remains in quarantine
- **Source audited:** `MCI_022_Dimension_Reduction_Paradox.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-022_Dimension_Reduction_Paradox.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, seed 22. All printed values match except:
- the version line;
- a last-digit floating-point difference (4 × 10⁻¹⁸) in the full-model test MSE.

## 2. Strengths
- Exact worst-case projection argument.
- Exact noncentral χ² power, checked by Monte Carlo within 0.23 percentage points.
- An independent test set for the prediction counterexample.
- Explicit limitations, including that finite-sample calibration is untested.

## 3. Findings
1. **Not new.** The proposed "dual-track architecture" is standard PCA-based process monitoring: T² on retained scores plus a residual statistic, SPE/Q (Jackson & Mudholkar, 1979; Qin, 2003). The point that low-variance components can matter for regression is Jolliffe (1982). The block/union power experiment largely repeats MCI-018.
2. **Standardized units hide the main effect.** For raw-unit shifts in random directions, PCA keeps 0.028% of shift noncentrality while keeping 99.2% of predictable variance (fixed-size coefficients).
3. **Estimated covariance.** The nominal χ² residual test has 90.7% / 56.7% / 24.2% false alarms at n_ref = 30 / 50 / 100. The exact F limit and held-out rank calibration restore 5%, with honest power of 24–29% at n_ref = 30, against 69.9% with Σ known.
4. **Residual statistic.** SPE (Jackson–Mudholkar limit) and the whitened residual test have complementary blind spots when residual variances are unequal: 4.7% vs. 99.4% for a raw 0.2 shift along a variance-0.001 direction, and 79% vs. 40% for a raw 3 shift along a variance-1 direction.
5. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-021 reproduced exactly except for the version line (2026-11-30).

## 4. Classification
- Projection loss, χ² power, T²/SPE monitoring, F limits, Jolliffe's point: **Established knowledge**.
- Duality, calibration and SPE comparisons: **Computationally tested** (seeds 2221–2223); the duality is also derived analytically.
- "Variance retained indicates how much scientifically relevant information is kept" (general claim): **Rejected** → `negative_results/NR-025.md`.
- The "dual-track architecture" as an MCI contribution: **not original**.
