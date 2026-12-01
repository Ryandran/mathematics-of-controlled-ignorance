# Audit — MCI-029 "Latent Meta-Law Discovery" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-029:** remains in quarantine
- **Source audited:** `MCI_029_Latent_Meta_Law_Discovery.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-029_Latent_Meta_Law_Discovery.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18 and NumPy 2.5.3, seed 29. All printed values match **within tolerance** (atol 1e-12, rtol 1e-6), not bit-exactly. Besides the version line, four values differ at machine precision: the factor-transformation error (6.7e-16 vs 4.4e-16), two latent MSEs that are zero in exact arithmetic (order 1e-32 vs 1e-31), and the last digit of one MSE.

## 2. Strengths
- Correct linear-algebra statements: Eckart–Young, invariance under invertible transforms, a nonlinear curve with linear rank 2, partial observation.
- The oracle rank is used only as a diagnostic, not as a selector.
- Held-out evaluation against clean values.

## 3. Findings
1. **The rank heuristic (largest adjacent singular-value ratio) is non-standard and unreliable.**
   - At σ = 0.5 it finds rank 2 in 41.5% of trials; the Gavish–Donoho threshold finds it in 99%.
   - Its exact-recovery rate rises again with noise (18.5% at σ = 2 in the original; 21.5% at σ = 2.5 here) because it picks ranks from pure noise (mean selected rank 2.21 at σ = 2.5).
   - "Rank-2" answers beyond the asymptotic detection threshold σ* = 1.68 are poorly aligned with the true weak direction (|cos| 0.36–0.46; random 0.26).
   - Permutation parallel analysis is also unreliable here (81.5% at σ = 0.1), so not every "established" selector works in this design.
2. **Exact rank is the wrong target for denoising near the limit.** Rank 1 minimises held-out MSE in 70.5% of trials at σ = 1 and in 98–99% at σ = 1.25–1.5. This explains why the original's estimated rank beat the oracle rank at σ = 1.
3. **Projection is a sub-optimal denoiser.** Eigenvalue shrinkage with a Marchenko–Pastur noise estimate needs no rank choice and cuts the oracle-rank MSE by 7–54% for σ ≥ 0.5. Counterexample: at σ = 0.1 it is 2.5% worse.
4. **Axis identifiability is discussed only for Gaussian latents and orthogonal loadings.** With oblique loadings PCA's axes are off by about 22° at any N; FastICA recovers them to about 2° (N = 500) when latents are non-Gaussian, and fails (21–27°) when they are Gaussian.
5. **Not new:** Eckart & Young (1936), Baik et al. (2005), Gavish & Donoho (2014), Horn (1965), Comon (1994), Hyvärinen & Oja (2000).
6. **The previous-stage audit was a text claim.** The vault copy now contains the D-012 check: MCI-028 is equal within tolerance, with only the version line differing (2026-12-01).

## 4. Classification
- Spiked-model threshold, hard-threshold rank selection, shrinkage, ICA identifiability: **Established knowledge**.
- Rank, denoising and axis results here: **Computationally tested** (seeds 2921–2923; 100–200 trials per cell).
- "The largest-singular-value-ratio rule identifies the number of latent meta-law dimensions, and projection onto the recovered subspace with its axes reveals the latent structure" (general claim): **Rejected** → `negative_results/NR-032.md`.
