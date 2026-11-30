# Audit — MCI-005 "Adaptive Representation Expansion" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-005:** remains in quarantine
- **Source audited:** `MCI_005_Adaptive_Representation_Expansion.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-005_Adaptive_Representation_Expansion.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (original SciPy 1.17.0), seed 5. **All printed outputs match exactly**, including the paired confidence intervals.

## 2. Strengths
Matched candidate counts; independent train/validation/test; exact gain identity checked at every step; a deliberate counterexample to its own method (`fixed_advantage`); a case outside both grammars; honest limitations.

## 3. Findings
1. **The designed cases decide the winner.** Each method wins exactly where the truth was placed inside its own candidate set.
2. **The adaptive grammar is an established principle** — weak heredity / marginality for interactions (Bien, Taylor & Tibshirani, 2013, *Annals of Statistics* 41(3), 1111–1141).
3. **No standard baseline** searched the full second-order dictionary.
4. **Parent-selection risk untested:** the grammar cannot reach an interaction whose factors are not the dominant main effect.

## 4. Corrected results (executed 2026-11-30, seed 505)
| random_truth (neutral distribution, σ = 0.1) | Adaptive | Fixed | Union | Full BIC |
|---|---|---|---|---|
| Mean clean test MSE | 0.0855 | 0.0501 | 0.0284 | **0.0151** |
| Exact recovery | 12.9% | 25.4% | 34.5% | **54.7%** |
| Candidate evaluations | 12 | 12 | 18 | 92.5 |

Wrong parent (σ = 0.1): adaptive 0% exact recovery (MSE 0.228); full BIC 47% (MSE 0.0004).

## 5. Classification
- "Adaptive expansion beats a fixed list on average": **Rejected** under a neutral distribution → `negative_results/NR-008.md`.
- Adaptive grammar: **Established knowledge** (heredity).
