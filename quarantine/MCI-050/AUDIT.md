# Audit — MCI-050 "Final Scientific Synthesis" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-050:** remains in quarantine
- **Source audited:** `MCI_050_Final_Scientific_Synthesis.ipynb` (SHA-256 `a5097ce8eeafd073dfbfddb2d913541b2c6d2f1573ab0aa4c80c558fdac30dd6`)
- **Full research notebook:** `research-notebooks/MCI-050_Final_Scientific_Synthesis.ipynb`

## 1. Exact re-execution
Both code cells match exactly except the version line. The internal assertion (miss ≤ γ wherever U₀ < τ) passes.

## 2. Strengths
- An honest headline: no universal principle and no verified novel theorem.
- A correct logical implication.
- Publication gates, open problems and a manifesto consistent with the integrity rules.

## 3. Findings
1. **Incomplete negative-result list.** 22 of 52 records lie at stages it does not mention, and four items have been qualified or overturned (NR-042, NR-044, NR-049, NR-050).
2. **Status of claims.** No registered claim is at "Potential Original Contribution" or "Independently Replicated" status.
3. **Unknown σ.** It raises design cost by 1.5–33%.
4. **Hard-coded audit line.** The line about MCI-049 ("stream equality = True …") is printed from a literal string. D-012 adds a computed check before it in the vault copy; MCI-049 is identical except the version line (2026-12-01).

## 4. Classification
- **Computationally tested:** record-based synthesis; studentised design costs.
- **Rejected → `negative_results/NR-053.md`:** completeness of the negative-result list.

## 5. D-011 checklist
- Record-based, deterministic. ✔
- Quadrature checked against Monte Carlo. ✔
- Figures fig0–fig4 saved. ✔
