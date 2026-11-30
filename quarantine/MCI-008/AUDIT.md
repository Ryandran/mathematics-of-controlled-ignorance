# Audit — MCI-008 "Open-Space Discovery" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-008:** remains in quarantine
- **Source audited:** `MCI_008_Open_Space_Discovery.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-008_Open_Space_Discovery.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 (original 3.13.5, NumPy 2.3.5), seed 8. **All printed outputs match exactly** except the version line.

## 2. Strengths
- Analytic Gaussian formulas are checked against paired simulations.
- Three well-chosen counterexamples.
- Explicit that predictive gain is not evidence of a physical variable.

## 3. Findings
1. **Established quantity, uncited.** KIS = I(Y; H | X) is the Gaussian conditional mutual information of the Granger causality / transfer entropy family (equivalent for Gaussian variables: Barnett, Barrett & Seth, 2009, *PRL* 103, 238701). State reconstruction from lags is delay embedding (Takens, 1981, LNM 898, 366–381).
2. **Unexplained non-monotonicity.** Reported KIS falls from 0.165 (s = 0.2) to 0.0005 (s = 0.5), then rises to 0.015 (s = 1). Proved here: one-lag KIS is exactly zero at s* = √(cos²θ / cos2θ − 1) ≈ 0.467. At s* the velocity effect and the noise-averaging effect of the past observation cancel.
3. **One lag is arbitrary.** At s*, two, three and five lags give 0.053, 0.131 and 0.261 nats.
4. **Carried-over audit claim.** The header states "Audit MCI-007: text outputs reproduced = True", but no such check exists in the notebook.

## 4. Corrected results (executed 2026-11-30, seed 808)
- **At s*:** one-lag KIS is 0 (simulated −0.0001 nats), although knowing the true velocity would lower prediction variance from 0.521 to 0.369.
- **Original protocol at s*:** one added lag increases test MSE by 0.0023 (95% CI 0.0016–0.0030); three lags reduce it by 0.115.
- **Without a missing variable (s = 0.5):** a static noisy scalar gives KIS 0.110–0.229, and AR(1) gives 0.038–0.045.

## 5. Classification
- KIS: **Established knowledge**.
- One-lag zero at s*: **Analytically verified** (elementary).
- "KIS > 0 indicates a missing variable; KIS = 0 indicates none": **Rejected** → `negative_results/NR-011.md`.
