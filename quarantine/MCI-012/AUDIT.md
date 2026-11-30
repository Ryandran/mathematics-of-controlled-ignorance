# Audit — MCI-012 "Discovery Gain" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-012:** remains in quarantine
- **Source audited:** `MCI_012_Discovery_Gain.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-012_Discovery_Gain.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3. **All printed outputs match exactly** except the version line.

## 2. Strengths
- Exact enumeration with assertion-checked identities.
- A clear distinction between information gain and decision gain.
- Honest scope statement, citing Lindley (1956).
- Correctly flags the η = 0.25 vs. capacity inconsistency of MCI-011.

## 3. Findings
1. **The greedy counterexample is the knapsack textbook case.** It shows possibility, not frequency or size.
2. **Static ranking by stand-alone gain per cost** ignores diminishing returns and the non-submodularity of decision gain. Repeated reads of C have marginal decision values 0.3, 0, 0.096, 0, 0.046, …
3. **Missing literature:** budgeted submodular selection (Khuller, Moss & Naor, 1999; Krause & Guestrin, 2005) and the non-concavity of the value of information (Radner & Stiglitz, 1984).
4. **Text-only audit claim** about MCI-011. It has been replaced in the vault copy by the computed D-012 check; MCI-011 re-ran identically except for the version line.

## 4. Corrected results (executed 2026-11-30, seed 1212, 500 random instances per objective)

| Rule | Information objective, mean (worst) | Decision objective, mean (worst) |
|---|---|---|
| Static ratio (original) | 94.2% (56%) | 91.9% (44%) |
| Marginal greedy | 97.9% (75%) | 96.1% (44%); stalls in 17.8% |
| Modified greedy (best of greedy and best single) | 97.9% (75%) | 99.7% (83%) |
| IG surrogate for the decision | — | 96.6% (64%) |

## 5. Classification
- IG, decision value, budgeted submodular selection, non-concavity of decision value: **Established knowledge**.
- Performance figures: **Computationally tested**.
- "Ranking experiments by stand-alone gain per cost is an adequate selection rule": **Rejected** → `negative_results/NR-015.md`.
