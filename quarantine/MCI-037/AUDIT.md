# Audit — MCI-037 "Mathematical Epistemic Risk" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-037:** remains in quarantine
- **Source audited:** `MCI_037_Mathematical_Epistemic_Risk.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-037_Mathematical_Epistemic_Risk.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seed 37. **All printed values match exactly** except the version line.

## 2. Strengths
- Exact miss-risk formulas with Monte Carlo confirmation (max discrepancy 0.006, ~2 SE, partly because the worst of four correlated estimates is reported).
- Detection and correct localisation reported separately; exhaustive check that the balanced allocation is optimal for this detector.
- Correct lower bounds (vanishing amplitude, unobserved direction) and an explicitly conditional certificate.

## 3. Findings
1. **The gap to the oracle bound is explained.** The max detector is within 0.2–0.7 points of the minimax (Bayes-LR) test for d = 2–64; the gap to the oracle (0.361) is the price of an unknown direction, 0.21 at d = 4 and 0.47 at d = 64.
2. **The certificate is fragile.** With 20% more noise than assumed, false alarms rise to 0.12 and the miss risk to 0.115 (> δ = 0.1); with the true amplitude 20% below a_min, the miss risk is 0.25.
3. **Off-dictionary mechanisms escape.** A dense shift of certified norm is missed 50% of the time at d = 16; a combined max/sum detector bounds the worst case at 0.28.
4. **Not new:** Šidák correction, Neyman–Pearson lemma, minimax invariance, sparse/dense detection trade-off.
5. **The previous-stage audit was a text claim** ("combined stream text identical: True" for MCI-036). The vault copy now contains the computed D-012 check: MCI-036 identical except the version line (2026-12-01).

## 4. Classification
- Testing theory used: **Established knowledge**.
- Minimax gap, misspecification and sparse/dense results: **Computationally tested** (seeds 3721, 3731, 3741) and analytic where stated.
- "A budget certificate for the max detector controls the worst-case probability of missing a mechanism" (general claim): **Rejected** → `negative_results/NR-040.md`.
