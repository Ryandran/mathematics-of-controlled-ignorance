# Audit — MCI-040 "Hybrid Exploration and Robust Discovery" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-040:** remains in quarantine
- **Source audited:** `MCI_040_Hybrid_Exploration_and_Robust_Discovery.ipynb` (reconstructed notebook, not original historical code; SHA-256 `ac494426dd145677da926808e5fb12557ac4896cf31e356dd2df06db665f9f67`)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-040_Hybrid_Exploration_and_Robust_Discovery.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (seed 40). **All printed values match exactly** except the version line. LP worst case at q = 0.05: 0.4352 (IID 0.4401); for q ≥ 0.3 the diagnostic alone is optimal. The Monte Carlo maximum absolute error 0.0098 is the largest of 80 deviations, each with SE ≈ 0.0035 (about 2.8 SE), which is plausible for a maximum.

## 2. Strengths
- Correct exact risk via the gcd reduction of a grid under multiplication by k; correct LP formulation and verification of the LP value.
- Honest stress test: the original itself reports the held-out (0.51) and LCM (0.72) exposure of its LP mix and states that the mix is not uniformly better than IID.
- Limitations are stated explicitly (investigator-selected library, synthetic diagnostic, no novelty check).

## 3. Findings
1. **Stratified sampling is the safe robust design.** One uniform point per cell of width 1/B never exceeds the IID bound (1 − w)^B = 0.4401 for any measurable target of measure w (in-class, held-out and LCM), and is much better on contiguous targets (k = 1: worst 0.36, mean over phase 0.29).
2. **Price of out-of-class safety is small at B = 16.** Adding stratified sampling to the LP library leaves the optimum unchanged (weight 0); restricting to universally safe designs costs 0.49 pp in-class and removes 7 pp held-out and 28 pp LCM exposure. The LP mix exceeds the IID bound on 18 of the 48 held-out periodicities.
3. **Budget dependence.** At B = 8 the LP selects IID; at B = 32 the LP's in-class gain is 9.2 pp and held-out loss is −1.3 pp (a gain), while the LCM loss grows to 40 pp. Our own hypothesis that the in-class gain stays at about a point or less is rejected.
4. **Not new:** stratified (jittered) sampling and its variance reduction are standard Monte Carlo practice; the gcd/resonance argument is elementary number theory; LP minimax over a finite scenario set is standard robust optimisation.
5. **The previous-stage audit was a text claim** ("per-cell stream identical: True" for MCI-039). The vault copy now contains the computed D-012 check: MCI-039 identical except the version line (2026-12-01).

## 4. Classification
- Exact risk formula and LP solution: **Analytically verified / computationally tested** (original).
- Stratified universal bound: **Analytically verified** (measure argument) and **computationally tested** (exact interval arithmetic over 400 phases; MC seed 4021).
- Price of safety and budget results: **Computationally tested** (exact LPs).
- "The LP's in-class gain over IID stays at about a point or less as the budget grows" (our H3, part): **Rejected** → `negative_results/NR-043.md`.

## 5. D-011 checklist
- No oracle in selection: the LP uses only the class k = 1…B; held-out and LCM targets are used for evaluation only. ✔
- Baselines: IID, 16-point grid, diagnostic + IID, stratified. ✔
- Misses reported directly (miss probability); no false discoveries in the model (perfect detection). ✔
- Equal budgets: all designs use B unit-cost queries. ✔
- Seeds: 40 (original), 4021 (stratified MC). ✔
- Figures saved by executed code (fig0–fig4). ✔
- Uncertainty: exact values except MC checks (100,000 draws; agreement within 0.0015). ✔
