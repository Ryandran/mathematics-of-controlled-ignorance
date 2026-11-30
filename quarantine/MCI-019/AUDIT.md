# Audit — MCI-019 "Adaptive Epistemic Expansion" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-019:** remains in quarantine
- **Source audited:** `MCI_019_Adaptive_Epistemic_Expansion.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-019_Adaptive_Epistemic_Expansion.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, seed 19. **All printed values match exactly** except the version line.

## 2. Strengths
- Separates structural coverage (noiseless occupancy) from statistical detection.
- Exact occupancy formulas are checked against simulation.
- Every policy is held to a 5% null level, and wrong-coordinate rejections are reported separately from correct discoveries.

## 3. Findings
1. **The balanced baseline was weakened.** It tested a max statistic on half of the budget's information. A balanced design that uses all 2d measurements with an exact max test (Cox, 1975) is much stronger: at d = 16, a = 2 it scores 53.8% against 23.3%. It overtakes adaptive focus at a ≥ 3 for d = 4, 16 and 64.
2. **Single-stage adaptation was the only adaptive policy compared.** Gradual narrowing (successive elimination; Karnin et al., 2013) dominates for d ≥ 16 and a ≥ 1: at d = 16, a = 2 it reaches 85.7%, against 59.2% for adaptive focus and 53.8% for balanced exact.
3. **Calibration rested on the Gaussian noise model.** Under t₃ noise with Gaussian thresholds, the max-based balanced tests have 12.7–13.3% false alarms. The fresh-average tests have 4.0–4.3%.
4. **The previous-stage audit was a text claim without code.** The vault copy now contains the D-012 check. MCI-018 reproduced exactly except for the version line (2026-11-30).

## 4. Corrected results (executed 2026-11-30; seeds 1919/1920; 30,000 trials per point)

Correct validated discovery at budget 2d:

| d | a | balanced (orig.) | adaptive focus | balanced exact | gradual narrowing |
|---|---|---|---|---|---|
| 16 | 2 | 0.233 | 0.592 | 0.538 | **0.857** |
| 16 | 3 | 0.606 | 0.869 | 0.934 | **0.984** |
| 64 | 2 | 0.120 | 0.384 | 0.370 | **0.661** |
| 64 | 3 | 0.432 | 0.735 | 0.860 | **0.917** |
| 4 | 2 | 0.405 | **0.816** | 0.722 | — |
| 4 | 3 | 0.774 | 0.956 | **0.977** | — |

Null false-alarm rates for all policies (Gaussian noise): 0.048–0.053.

## 5. Classification
- Occupancy formulas, exact max tests, successive elimination: **Established knowledge** (Cox, 1975; Karnin, Koren & Somekh, 2013).
- Performance figures: **Computationally tested**.
- "Single-stage adaptive focus is superior to balanced exploration" (general claim): **Rejected** → `negative_results/NR-022.md`.
