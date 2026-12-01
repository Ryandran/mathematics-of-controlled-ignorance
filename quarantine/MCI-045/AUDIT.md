# Audit — MCI-045 "Optimal Experimental Design and Its Fundamental Limitations" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-045:** remains in quarantine
- **Source audited:** `MCI_045_Optimal_Experimental_Design_and_Its_Fundamental_Limitations.ipynb` (reconstructed notebook, not original historical code; SHA-256 `933f8ed22a10d936e5b780153c2c39662f4deb8f93c0a13f297e1d5954e26c3d`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-045_Optimal_Experimental_Design_and_Its_Fundamental_Limitations.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1. **All printed values match exactly** except the version line.

## 2. Strengths
- A correct Gonzalez proof with a tight example.
- Exact enumeration on 300 instances.
- A clean non-nestedness example.
- A cost trap verified exhaustively, with its claim correctly limited.

## 3. Findings
1. **Cost-aware rules.** Gain-per-cost greedy is best on average (1.23×) but unbounded on the trap. Hochbaum–Shmoys stays ≤ 3 (its theorem).
2. **Local search.** One-swap lifts greedy optimality from 44% to 82%; the worst case is unchanged (1.41).
3. **Nestedness.** Optima are nested in only 13–58% of consecutive steps and never for all k ≤ 6. Nested greedy costs 1.19–1.36× on average.
4. **Not new:** Gonzalez (1985), Hochbaum & Shmoys (1986), local search.
- **The previous-stage audit was a text claim** about MCI-044 ("stream text identical: True"). The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Established:** 2-approximation; 3-approximation for weighted center.
- **Computationally tested (seeds 45, 4511, 4521, 4531):** all comparisons.
- **Partly rejected → `negative_results/NR-048.md`:** "cost-aware heuristics stay close to optimal".

## 5. D-011 checklist
- No oracle: designs and certificates use only declared assumptions and data; truth is used for evaluation only. ✔
- Baselines as listed in the notebook. ✔
- Validity/undercoverage or optimality gaps counted. ✔
- Equal budgets per comparison. ✔
- Seeds: 45, 4511, 4521, 4531. ✔
- Figures fig0–fig4 saved by executed code. ✔
- Uncertainty: replication counts and MC standard errors stated in the notebook. ✔
