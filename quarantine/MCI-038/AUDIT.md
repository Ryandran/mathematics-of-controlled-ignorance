# Audit — MCI-038 "Minimax Discovery and Spatial Coverage" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-038:** remains in quarantine
- **Source audited:** `MCI_038_Minimax_Discovery_and_Spatial_Coverage.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-038_Minimax_Discovery_and_Spatial_Coverage.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seed 38. **All printed values match exactly** except the version line.

## 2. Strengths
- Correct minimax proof on the circle: measure bound, attainment by a randomly shifted grid, extension to adaptive policies with binary feedback and to imperfect detection (Jensen).
- Exact formulas confirmed by paired Monte Carlo (max discrepancy 0.004); shared-failure formula stated; fragmented- and point-target counterexamples.
- Explicit scope (circle, known contiguous width, no prior, no higher-dimensional result).

## 3. Findings
1. **Tightness is one-dimensional.** On the 2-D torus (n = 56, disc targets), lattices match the area bound only while discs are disjoint; certain detection needs covering density 1.21 (staggered, ≈ hexagonal optimum 1.209; Kershner 1939) and 1.58 (square, ideal π/2).
2. **Minimax ignores priors by design.** A block design concentrated at the prior mode has Bayes miss 0.001 if the prior is right, 0.81 if the mode is off by 0.25, and worst case 1; the grid has 0.60 throughout.
3. **Geometry uncertainty favours stratified sampling.** Its worst case over contiguous and fragmented targets (0.350) equals the IID level (0.349) while contiguous targets are missed only 17–25% (IID 35%); the grid misses aligned fragments 90%.
4. **Not new:** measure bounds, covering densities, Bayes/minimax trade-off, stratified sampling.
5. **The previous-stage audit was a text claim** ("concatenated stream text per cell identical: True" for MCI-037). The vault copy now contains the computed D-012 check: MCI-037 identical except the version line (2026-12-01).

## 4. Classification
- Circle minimax result and covering densities: **Established knowledge** (the original's proof is correct).
- 2-D, prior and geometry results here: **Computationally tested** (seeds 3821, 3841; Part C deterministic); §2.4 stratified bounds are **analytically verified**.
- "The randomly shifted grid is a minimax-optimal discovery design in general" (beyond 1-D contiguous targets without priors): **Rejected** → `negative_results/NR-041.md`.
