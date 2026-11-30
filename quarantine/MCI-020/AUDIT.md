# Audit — MCI-020 "Boundary of Knowability" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-020:** remains in quarantine
- **Source audited:** `MCI_020_Boundary_of_Knowability.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-020_Boundary_of_Knowability.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 20. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct Bayes-error/TV identity, Pinsker bound, and KL chain rule for adaptive policies, with assumptions stated.
- Monte Carlo is checked against exact values by assertion.
- Honest scope: "necessary, not sufficient"; "protocol-relative"; the adaptive bound is "derived, not experimentally verified".

## 3. Findings
1. **Pinsker saturates.** The Pinsker bound is zero for KL ≥ 2, so the necessary budget it gives never exceeds 4/a², whatever the target error. Bretagnolle–Huber (BH) gives a necessary budget that grows with log(1/δ) and is tighter for δ ≤ 0.05.
2. **No sufficient bound.** The Bhattacharyya/Chernoff bound supplies one. With BH, it brackets the exact budget: exact/BH is 3.0–3.6, and Bhattacharyya/exact is 1.16–2.5 (a = 0.5).
3. **One-directional KL.** min(D(P‖Q), D(Q‖P)) is also valid. Neither direction ranks protocols: an instrument with D(P‖Q) = 2.76 > 2.00 has a larger Bayes error at every n = 1–20. Chernoff information ranks them correctly.
4. **Adaptive bound untested.** It is now verified on four policies. A KL-greedy experiment choice performed worse than either fixed instrument for n = 3–8 (n = 4: 4.75% vs. 2.30% and 3.31%).
5. **Minor.** Rows with equal a√n are identical because random numbers are shared: 9 distinct configurations, not 25.
6. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-019 reproduced exactly except for the version line (2026-11-30).

## 4. Classification
- Bayes-error identity, Pinsker, BH, Bhattacharyya/Chernoff bounds, chain rule: **Established knowledge** (Bretagnolle & Huber, 1979; Chernoff, 1952; Kailath, 1967; Tsybakov, 2009).
- Budget brackets, instrument counterexample: **Analytically verified** (exact computation).
- Adaptive-policy results: **Computationally tested** (seed 2021, 400,000 trials, SE ≤ 0.0007).
- "Larger KL (per observation or accumulated by a policy) means closer to knowability" (general claim): **Rejected** → `negative_results/NR-023.md`.
