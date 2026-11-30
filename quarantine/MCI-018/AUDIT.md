# Audit — MCI-018 "Unknown Blind Spots" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-018:** remains in quarantine
- **Source audited:** `MCI_018_Unknown_Blind_Spots.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-018_Unknown_Blind_Spots.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, seed 18. **All printed values match exactly** except the version line. The SHA-256 cited for MCI-017 (`8ddc1b34…`) equals the hash of `quarantine/MCI-017/MCI_017_Collective_Blindness.ipynb`.

## 2. Strengths
- Distinguishes observation, detector and practical blindness.
- Exact theory checked against simulation (max deviation 0.004); a correct Šidák union.
- Covariance-misspecification counterexample; the previous file is identified by hash.

## 3. Findings
1. **Detectors compared at single angles.** Under an isotropic prior or in the worst case, the full test beats the union. The union wins only when mechanisms are expected near the known subspace.
2. **The misspecification fix uses the oracle variance.** The practical remedy, calibration by null data, was not tested.
3. **The reproduction statement is text plus hash, without executable code.** The vault copy now contains the D-012 check: MCI-017 reproduced except for the version line.

## 4. Corrected results (executed 2026-11-30; exact power, and seed 1818 for calibration)

**Exact power at a = 6, d = 32, k = 8**

| Detector | Worst case | Isotropic prior | Prior near known subspace |
|---|---|---|---|
| Known | 0.050 | 0.514 | 0.978 |
| Complement | 0.050 | 0.875 | 0.267 |
| Full | **0.947** | **0.947** | 0.947 |
| Union | 0.897 | 0.906 | **0.974** |

- **Calibrated F-union with n_c null residuals:** level 4.7–5.2%. Power at 90° is 62% (n_c = 1), 89% (5) and 94% (100), against 94.7% for the oracle.
- **Variance drift κ = 1.5 between calibration and test:** false alarms of 30.5% (n_c = 5) and 35.7% (n_c = 100).

## 5. Classification
- Projection χ² tests, Šidák union, F calibration: **Established knowledge** (Šidák, 1967).
- "A union of known and complementary detectors is the best monitor for unknown mechanisms" (general claim): **Rejected** → `negative_results/NR-021.md`.
