# Audit — MCI-025 "Structural Knowledge Transfer" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-025:** remains in quarantine
- **Source audited:** `MCI_025_Structural_Knowledge_Transfer.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-025_Structural_Knowledge_Transfer.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 25. **All printed values match exactly** except the version line (stream text compared after concatenation).

## 2. Strengths
- Exact chain-rule check.
- An exact validation test that includes coefficient-estimation error (Sherman–Morrison), with a nominal false-rejection rate of 4.3–4.4%.
- An equal-acquisition benchmark (pooled polynomial).
- A clear statement that the normalisation and template are supplied.

## 3. Findings
1. **Pre-test hump.** The gated estimator is a preliminary-test estimator (Bancroft, 1944). With continuous cubic mismatch δ ∈ [0, 0.5], a grey zone (δ ≈ 0.075–0.275, power 12–92%) gives the gate, even when refitted on all data, risk up to 12.0 × 10⁻⁴: 3.0× the pooled polynomial. The original's three scenarios (power 4%, 95%, 99.8%) skip this zone.
2. **The recommended "revisable prior" was not implemented.** Soft transfer (ridge-penalised correction, λ by leave-one-out) has the smallest maximum risk (3.44 × 10⁻⁴; every other method ≥ 4.07). At δ = 0 its risk is 1.69, against 0.77 for pure transfer.
3. **The gate assumes a known σ.** With true σ = 0.07 (assumed 0.05) it falsely rejects a correct template 64% of the time. An exact F-gate with estimated σ holds 4.1–5.7%.
4. **Not new:** pre-test estimation, ridge regression and negative transfer are established.
5. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-024 reproduced exactly except for the version line (2026-12-01).

## 4. Classification
- Chain rule, pre-test theory, ridge and F distribution: **Established knowledge**.
- Grey zone, soft transfer and calibration in this setting: **Computationally tested** (seeds 2521, 2522).
- "Validation-gated (accept/reject) transfer is a safe way to reuse structure" (general claim): **Rejected** → `negative_results/NR-028.md`.
