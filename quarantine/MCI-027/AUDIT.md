# Audit — MCI-027 "Missing Law Prediction" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-027:** remains in quarantine
- **Source audited:** `MCI_027_Missing_Law_Prediction.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-027_Missing_Law_Prediction.ipynb`

## 1. Re-execution
Re-run with Python 3.13.18 and NumPy 2.5.3, seed 27. All printed values match except:
- the version line;
- one machine-precision quantity: the bilinear error in the original world, 6.9 × 10⁻¹⁶ stored vs. 2.4 × 10⁻¹⁶ re-run.

## 2. Strengths
- Explicit identifiability (row-space) condition.
- Paired comparisons on identical data.
- A minimax counterexample with an exact bound.
- Candid limitations: correct specification by construction, standard regression.

## 3. Findings
1. **The winning learner is the data-generating model.** With a misspecified meta-law (curvature a² or saturation tanh 3a, size δ), the bilinear advantage shrinks or reverses. At saturation δ = 0.4 in extrapolation, bilinear has RMSE 0.222 against 0.151 for nearest neighbour. A flexible quadratic learner costs 2.2× when bilinear is correct.
2. **No uncertainty statement.** Bilinear 95% prediction intervals are calibrated only under correct specification. In extrapolation their coverage falls to 53% (curvature, δ = 0.1) and 22% (saturation, δ = 0.1).
3. **No guard.** A lack-of-fit F-test on the training members has 16% power for curvature δ = 0.1 in extrapolation. Silent failures (guard passes, more than 20% of intervals miss) occur in 79% of trials (baseline 7%).
4. **Not new:** regression, response surfaces, prediction intervals, lack-of-fit tests.
5. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-026 is equal within tolerance (round-off in least-squares outputs; 2026-12-01).

## 4. Classification
- Identifiability, intervals and lack-of-fit theory: **Established knowledge**.
- Misspecification, coverage and silent-failure results: **Computationally tested** (seed 2721).
- "A meta-law fitted to known members, with its standard prediction interval, reliably predicts and quantifies withheld laws" (general claim): **Rejected** → `negative_results/NR-030.md`.
