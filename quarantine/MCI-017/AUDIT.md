# Audit — MCI-017 "Collective Blindness" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-017:** remains in quarantine
- **Source audited:** `MCI_017_Collective_Blindness.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-017_Collective_Blindness.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 17. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct null-space and information-matrix derivations.
- Structural identifiability is distinguished from finite-noise detection.
- The original concedes that the pool favours complementary designs and that the result is standard E-optimality.

## 3. Findings
1. **The same omnibus χ²₄ test is used for every design**, wasting degrees of freedom on the rank-1 redundant design.
2. **A single signal strength.** All unit-row designs deliver equal mean energy to a random direction (tr G / d = 1), and the detection ranking reverses below a crossover.
3. **E-optimality is a worst-case criterion** and can lose heavily on average under informative priors.
4. **Text-only audit claim** about MCI-016. It has been replaced in the vault copy by the computed D-012 check: MCI-016 reproduced except for the version line.

## 4. Corrected results (executed 2026-11-30; exact averages over 20,000 directions, Monte Carlo check seed 1717)

**Matched tests, random-direction detection**

| Amplitude a (σ = 0.25) | Redundant | Complementary |
|---|---|---|
| 0.3 | 22.0% | 13.4% |
| 0.4 | 32.9% | 21.2% |
| 1.0 | 69.7% | 91.2% |

- The crossover is near a ≈ 0.70.
- **Pool of 8, all 70 subsets:** the E-optimal subset falls short of the best by up to 0.60 in detection probability (p = 0.9 on axis 1, a = 0.5). At a = 1 with p > 0, a hybrid (2 axis-1 rows + 2 axes) is best.

## 5. Classification
- Null-space and E-optimality results: **Established knowledge** (Pukelsheim, 2006).
- "Complementary observers always detect better than redundant ones": **Rejected** → `negative_results/NR-020.md`.
