# Audit — MCI-011 "Information-Theoretic Lower Bound of Discovery" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-011:** remains in quarantine
- **Source audited:** `MCI_011_Information_Theoretic_Lower_Bound.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-011_Information_Theoretic_Lower_Bound.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 11. **All printed outputs match exactly** except the version line.

## 2. Strengths
- Fano bound stated and proved correctly; labelled as established (Cover & Thomas).
- Assumptions for adaptive stopping listed explicitly.
- Exact and Monte Carlo errors agree; acquired information is checked against both bounds.
- Four apt counterexamples.

## 3. Findings
1. **Unexplained gap.** The tested designs need 3–4.4 times the bound (N = 256: 120 vs. 27). The gap is caused by the strategy (one bit per question, fixed repetitions), not by the bound.
2. **First table divides by η = 0.25**, not by the capacity 0.278 (30 vs. 27 for N = 256). This is corrected later in the notebook, but η is not explained.
3. **No adaptive or coded baselines** (Wald's sequential test; Horstein's 1963 feedback scheme; random codes; see Polyanskiy, Poor & Verdú, 2010).
4. **Carried-over audit claim** ("Output stream identik: True") without code (fifth consecutive notebook).

## 4. Corrected results (executed 2026-11-30, seeds 1111/1112, 4,000 trials)

| N = 256, error ≤ 0.05 | Observations | × bound |
|---|---|---|
| Repetition (original, exact optimum r) | 120 | 4.4 |
| Sequential test per bit (a = 4) | 52.9 (mean) | 1.95 |
| Random parity code + ML | 52 | 1.97 |
| Posterior halving (adaptive) | 29.3 (mean), error 0.024 | 1.07 |

**Law outside the candidate set (fair-coin answers):**
- Posterior halving stops confidently (posterior ≥ 0.95) in 100% of trials.
- A same-data fit check flags 2.7% of these cases; 30 fresh questions flag 89.7%.
- Control, with the law among the candidates: the same-data check flags 0.3% and the fresh check 3.3%. Most of the 3.3% are genuinely wrong stops.

## 5. Classification
- Fano bound, capacity, SPRT, feedback schemes: **Established knowledge**.
- Strategy performance figures: **Computationally tested** (one toy channel).
- "The bound is far from achievable by realistic strategies" and "a same-data fit check detects an out-of-class law": **Rejected** → `negative_results/NR-014.md`.
