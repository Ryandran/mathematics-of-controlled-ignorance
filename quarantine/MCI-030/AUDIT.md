# Audit — MCI-030 "Universal Invariants" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-030:** remains in quarantine
- **Source audited:** `MCI_030_Universal_Invariants.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-030_Universal_Invariants.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18 and NumPy 2.5.3, seed 30. The retrieval table (the main result) reproduces exactly. Other differences: invariant errors at machine precision (e.g. 1.30e-12 vs 9.69e-13), the last digit of one value, and NumPy now printing the real eigenvalues of a real matrix as `-1.+0.j`. **Not bit-exact, and not equal within the D-012 numerical tolerance** (atol 1e-12, rtol 1e-6): the differing values are themselves round-off errors (1e-15 to 1e-11) and a display change; no result-level value differs.

## 2. Strengths
- "Universal" is defined as invariance within a specified group, not across all laws.
- Correct algebra: characteristic-polynomial invariance, completeness of the spectrum for distinct eigenvalues (including real similarity for complex pairs), the nullity sequence for repeated eigenvalues.
- An exact counterexample (−I vs −I + N) and the √ε sensitivity of a defective eigenvalue.
- Candid limitations (coordinate-dependent raw baseline, non-invariant noise model, time rescaling, similarity ≠ same mechanism).

## 3. Findings
1. **The accuracy loss is attributed to noise but is mainly a conditioning effect.** Bauer–Fike held in 9000/9000 queries; accuracy curves for cond(T) = 1, 10, 100 nearly collapse against κ(V)·σ (not exactly: up to 13 pp apart in one bin).
2. **The classifier uses forward error (spectral distance).** Classifying by distance to each reference's similarity orbit (backward error; the likelihood-ratio rule for Gaussian entry noise with unknown T) raises accuracy from 0.68 to 1.00 (σ = 0.1) and from 0.47 to 0.82 (σ = 0.5) at cond(T) = 100, and is equivalent at cond(T) = 1. The backward error is an optimiser upper bound; 13 of 800 true-class values exceeded the noise norm (optimiser failures), so these accuracies are slight underestimates.
3. **"Threshold-sensitive" understates the Jordan problem.** The original rank fingerprint with default tolerance never decides under any noise. Distinguishing −I from −I + cN is possible at best with accuracy Φ(c/2σ), although every c ≠ 0 lies in the same Jordan class.
4. **Choosing a larger invariance group is not free.** Adding time rescaling (normalised spectrum) gives no net gain on time-rescaled queries (0.696 vs 0.693), merges A and 2A exactly, and drops accuracy on unscaled queries from 0.988 to 0.687.
5. **Not new:** Bauer & Fike (1960), Golub & Wilkinson (1976), Trefethen & Embree (2005).
6. **The previous-stage audit was a text claim** ("concatenated stream text identical: True" for MCI-029). In the current environment the MCI-029 text is not identical but equal within tolerance (four machine-precision values). The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- Similarity invariants, Bauer–Fike, Jordan-form ill-posedness, Neyman–Pearson bound: **Established knowledge**.
- Conditioning, backward-error, Jordan-identifiability and group-choice results here: **Computationally tested** (seeds 3021–3024; 250–400 trials per cell).
- "Exact similarity invariants (spectrum, nullity sequence) are reliable fingerprints for recognising equivalent linear laws from noisy observations" (general claim): **Rejected** → `negative_results/NR-033.md`.
