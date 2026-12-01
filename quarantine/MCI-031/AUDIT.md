# Audit — MCI-031 "Nonlinear Structural Fingerprint" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-031:** remains in quarantine
- **Source audited:** `MCI_031_Nonlinear_Structural_Fingerprint.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-031_Nonlinear_Structural_Fingerprint.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seed 31. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct invariance derivation (the second-derivative term of T vanishes at equilibria).
- A valid global counterexample (same equilibrium and Jacobian, different periodic orbits).
- Candid disclosure of the equilibrium oracle, the unequal measurement budget and the identity-coordinate step rule; Monte Carlo check of the step formula.

## 3. Findings
1. **The noise degradation is a step-size artefact.** With h = 0.05 accuracy is 0.758 at σ = 0.2; with h = 0.5 it is 1.000, and h ≥ 1 gives ≥ 0.999 even at σ = 1. Classification needs only the slope's sign pattern, so larger steps keep helping well beyond the MSE-optimal step for the slope. For slope estimation, the MSE-optimal step depends on the unknown transform (0.26–0.65, 5–95%); the identity rule costs 1.17× the optimal MSE (median), up to 2.9×.
2. **The equilibrium oracle can be removed, with a caveat.** A smoothed 64-point scan classifies 0.98–1.00 when it covers the equilibria (raw sign changes over-count: 3.5–6.1 roots on average at σ = 0.2). A scan that misses the outer equilibria (ρ = 0.8) labels every 3-equilibrium law as the 1-equilibrium law of opposite stability, with no abstentions.
3. **The counterexample is stronger than stated.** By Sternberg (1957) the two systems are locally smoothly conjugate at the non-resonant equilibrium; an explicit radial transform (a = −3/2, b = 31/8) makes system 0 match system 1 through fifth order. No finite-order local fingerprint can detect the cycles; detection probability from a disc of initial states of radius ρ is 1 − 1/(2ρ²) for ρ > 1/√2.
4. **The previous-stage audit was a text claim** ("joined stream text identical: True" for MCI-030). In the current environment the MCI-030 text is not identical, and the automated D-012 check reports it as not equal within its numerical tolerance, because the differing numbers are themselves round-off errors (1e-15 to 1e-11) and NumPy now prints `-1.+0.j`. No result-level value differs. The vault copy now contains this computed check (2026-12-01).

## 4. Classification
- Equilibrium Jacobian invariance, finite-difference bias–variance, Sternberg linearisation: **Established knowledge**.
- Step, inventory and local/global results here: **Computationally tested** (seeds 3121–3123); the fifth-order matching is **Analytically verified** (symbolic series).
- "Local equilibrium fingerprints, measured at the MSE-optimal step from an equilibrium inventory, identify nonlinear laws up to coordinate change" (general claim): **Rejected** → `negative_results/NR-034.md`.
