# Audit — MCI-024 "Discovery Leverage" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-024:** remains in quarantine
- **Source audited:** `MCI_024_Discovery_Leverage.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-024_Discovery_Leverage.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18 and NumPy 2.5.3, seed 24. **All printed values match exactly** except the version line.

## 2. Strengths
- Exact enumeration and an exhaustive submodularity check (1,458 inequalities).
- Correct handling of shared descendants (diamond: 0.8704, not 1.28).
- Explicit counterexamples and assumptions; no novelty claimed.

## 3. Findings
1. **Evidence comes from one hand-chosen six-node graph.** Greedy is trivially exact there, and single-seed ranking falls below direct value. In 100 random layered graphs (fresh-world evaluation), the ratios to the enumerated optimum are:

   | Ranking | Mean | Worst graph |
   |---|---|---|
   | Marginal greedy | 0.998 | 0.957 |
   | Static multi-hop | 0.914 | 0.641 |
   | One-hop | 0.811 | — |
   | Direct | 0.642 | — |
   | Random | 0.579 | — |

   Static multi-hop falls below direct value in only 6 of 100 graphs.
2. **Not new.** The model is independent-cascade influence maximisation, with the greedy (1 − 1/e) guarantee (Kempe, Kleinberg & Tardos, 2003; Nemhauser, Wolsey & Fisher, 1978).
3. **The seed-success and cost terms (p_i, C_i) are defined but never exercised.** Part B varies seed success; costs remain untested (see MCI-012).
4. **Robust to misestimated edge probabilities:** greedy keeps 0.933–0.971 of the true optimum under logit noise or a ±1 logit bias.
5. **AND gates (synergy) are now quantified:**
   - 5–8% of seed pairs are supermodular;
   - greedy is suboptimal in up to 6 of 40 graphs;
   - worst case 0.75, but mean loss about 1%.
6. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-023 reproduced exactly except for the version line (2026-12-01).

## 4. Classification
- Model, submodularity and greedy guarantee: **Established knowledge**.
- Random-graph, misspecification and AND-gate results: **Computationally tested** (seeds 2421–2423).
- "Ranking projects by individual leverage scores is a sound way to build a research portfolio" (general claim): **Rejected** → `negative_results/NR-027.md`.
