# Audit — MCI-023 "Exploration Allocation" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-023:** remains in quarantine
- **Source audited:** `MCI_023_Exploration_Allocation.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-023_Exploration_Allocation.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, seed 23. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct concavity argument, corner conditions and Lambert W solution, verified against a grid in 81 configurations.
- Monte Carlo validation of the expectation.
- A robust-decision comparison (mean, minimax regret, maximin).
- Candid limitations: no sequential reallocation, synthetic units.

## 3. Findings
1. **The missing sequential reallocation is first-order.** With a one-time, observable discovery, exploring until discovery or a cutoff and then exploiting the remainder dominates the static optimum. At the nominal setting this gives +7.9 utility (70.61 → 78.51), with average exploration spending of 31.3 instead of 56.1 and a discovery probability of 93.8% instead of 81.4%.
2. **Every adaptive policy is a cutoff policy** (the all-miss-path argument of MCI-021), so robust choices can be computed exactly. Over the three scenarios, the minimax-regret cutoff (46.4) reaches mean utility 101.66 with worst regret 5.40, against at most 98.96 and at least 8.05 for any static choice. A cutoff tuned to the nominal scenario has worst regret 21.2.
3. **The first-order rule relies on concavity,** which comes from the exponential (memoryless) waiting time. With Erlang-k waiting times of equal mean, the rule is wrong in 31–32 of 81 configurations, with losses of up to 99.8% of V.
4. **Regret is measured against the static oracle,** which understates the achievable optimum.
5. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check. MCI-022 re-ran with one last-digit floating-point difference (4 × 10⁻¹⁸), equal within tolerance (2026-12-01). The original's claim of "exact match = True" for stream text is therefore not strictly reproducible in the current environment.

## 4. Classification
- Static optimum and Lambert W solution: **Established knowledge** (Corless et al., 1996).
- Cutoff reduction and dominance of stopping: **Analytically verified** (elementary).
- Scenario and Erlang results: **Computationally tested** (seed 2321 for the MC check).
- "A fixed static exploration share from first-order conditions is the right way to allocate exploration" (general claim): **Rejected** → `negative_results/NR-026.md`.
