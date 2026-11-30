# Audit — MCI-010 "Law Complexity and Chaotic Dynamics" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-010:** remains in quarantine
- **Source audited:** `MCI_010_Law_Complexity_and_Chaotic_Dynamics.ipynb` (reconstructed notebook, not original historical code; written in Indonesian)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-010_Law_Complexity_and_Chaotic_Dynamics.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, seed 10. **All printed outputs match exactly**, except the version line and the oracle's machine-precision error (8.9e-15 vs 1.2e-14).

## 2. Strengths
- Correct sources (Lorenz, 1963; Brunton, Proctor & Kutz, 2016).
- The oracle is clearly separated from data-driven recovery.
- Derivative-noise amplification and threshold scale-sensitivity are stated.
- A well-chosen equilibrium counterexample; no novelty claim.

## 3. Findings
1. **Main result reproduces SINDy's flagship example** (same system, dictionary and algorithm).
2. **Low-noise error is central-difference truncation bias**, not noise: coefficient RMSE is 0.0358 at σ = 0 and 0.0359 at σ = 0.01. Fourth-order differences give 0.0005.
3. **No noise-robust baseline.** The integral formulation (Schaeffer & McCalla, 2017, *Phys. Rev. E* 96, 023302) is standard.
4. **Excitation argument not tested** beyond the exact equilibrium.
5. **Carried-over audit claim** ("Eksekusi ulang MCI-009 berhasil. Output stream identik: True") without code. Fourth consecutive notebook.
6. **Written in Indonesian**, whereas the project rule is English for publication material.

## 4. Corrected results (executed 2026-11-30, seed 1010, 50 realizations per level)

**Exact support recovery, ρ = 28**

| Method | σ = 0.05 | σ = 0.1 | σ = 0.2 |
|---|---|---|---|
| Central difference (original) | 94% | 46% | 14% |
| Integral, w = 10 | 98% | 60% | 20% |

**Same law complexity, ρ = 10 (fixed point), at equal relative noise**

| Relative noise | ρ = 28 | ρ = 10 |
|---|---|---|
| 1% | 66–82% | 0% (differences), 100% (integral) |
| 2% | 40–54% | 0–10% |

For ρ = 10 the information lies in the transient: with σ = 0.01, the first 2 s give 100% recovery and the last 18 s give 0%.

## 5. Classification
- SINDy recovery of Lorenz, differencing bias and the integral remedy: **Established knowledge**.
- "Complex behaviour makes a law harder to identify": **Rejected** in this setting (the opposite holds) → `negative_results/NR-013.md`.
