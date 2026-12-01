# Audit — MCI-026 "Universal Structural Basis" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-026:** remains in quarantine
- **Source audited:** `MCI_026_Universal_Structural_Basis.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-026_Universal_Structural_Basis.ipynb`

## 1. Re-execution
Re-run with Python 3.13.18 and NumPy 2.5.3, seed 26.
- **Coding results** (integers) match exactly.
- **Least-squares outputs** differ only by floating-point round-off. The condition number and quartic RMSE agree to about 12 significant digits. The in-registry RMSE is machine-precision noise: 5.4 × 10⁻¹⁶ stored, 9.4 × 10⁻¹⁶ re-run.

The stored outputs are therefore not bit-for-bit reproducible across library versions, but they are equal within the D-012 tolerance.

## 2. Strengths
- Explicit decodable codes with all overheads charged.
- Exact savings formulas, asserted in code.
- A correct analytic proof that x⁴ is not in the library.
- A finite-sample ambiguity construction.
- Honest terminology.

## 3. Findings
1. **In-sample evaluation.** The template table is built from the laws it encodes. A library selected on 64 training laws "compresses" even a structureless corpus in 99% of replicates (15.6 < 16 bits per law), but costs 16.1–24.5 bits per law on held-out laws.
   - With skewed, stable frequencies, held-out savings appear: 11.9–15.4 bits per law.
   - Under distribution shift, the library loses at every size: 16.4–21.8 bits per law.
2. **The richer library hides the missing structure.** With the 8-atom library, a missing x⁴ is undetectable by a lack-of-fit test for σ ≥ 10⁻³, and the coefficients are meaningless (norm 43, against 1.12 for the true law). A plain cubic library detects the gap at every σ tested. The 8-atom fit predicts well near the data but fails in extrapolation.
3. **Coefficient precision.** 4-bit integer coefficients inflate the share of the description that structure can save (at most 50%). With realistic precision the ceiling is 20–37%.
4. **Not new:** MDL two-part codes (Rissanen, 1978), dictionary learning, SINDy libraries.
5. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-025 reproduced exactly except for the version line (2026-12-01).

## 4. Classification
- Coding formulas, MDL and x⁴ non-membership: **Established knowledge**.
- Held-out, detectability and precision results: **Computationally tested** (seeds 2621, 2622); H3 is analytic.
- "A richer structural library is a better basis for discovery" (general claim): **Rejected** → `negative_results/NR-029.md`.
