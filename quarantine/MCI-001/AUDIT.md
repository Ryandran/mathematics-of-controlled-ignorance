# Audit — MCI-001 "Universal Discovery Principle" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-001:** remains in quarantine
- **Source audited:** `MCI_001_Universal_Discovery_Principle.ipynb` (researcher's vault; reconstructed notebook, not original historical code)
- **Hypothesis audited:** a discovery-quality score $D(H)=C\cdot P\cdot U\cdot T$ ranks candidate laws well.

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, seed 1 (original: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, matplotlib 3.10.8).

| Output | Original | Re-run | Match |
|---|---|---|---|
| Aggregator examples, Spearman table | — | identical | ✔ |
| Single-run candidate table | — | identical to 5 d.p. | ✔ |
| Selection frequencies, all methods, noise 0.1–1.0 | — | identical | ✔ |
| "RMSE OOD" baseline at noise 0.0 | 92.0% | **94.0%** | ✘ |
| Interpolation counterexample (difference at x=1.5) | 3.75 | 3.75 | ✔ |

The mismatch occurs where degrees ≥2 all fit noise-free data exactly, so the OOD RMSE differences are floating-point round-off and the tie is broken by library-version-dependent numerics. **Finding:** that cell is not reproducible across environments; tie-breaking should be explicit.

## 2. Methodological findings
1. **Oracle leakage (critical).** P and U are computed against the *clean true function* (in-domain grid and extrapolation grid). A real discovery process never has these. The notebook notes "access to clean extrapolation targets" as an assumption, but the code also uses clean truth for P, while the markdown defines P via RMSE without saying so.
2. **Missing fair baselines.** The only baseline (OOD RMSE) is also an oracle. Standard training-data-only criteria (BIC, AIC, cross-validation) were not compared.
3. **T is constant (=1)** for every candidate, so the experiment tests $C\cdot P\cdot U$, not the four-factor hypothesis.
4. **Trivial success at low noise.** When degrees ≥2 fit equally well, $C=1/(1+k)$ acts as an Occam penalty and selects the smallest adequate degree by construction.
5. **Naming.** "Universal" conflicts with D-005; suggested rename: *Discovery Quality Score (DQS)*.
6. Figures are not saved to files (non-interactive backend warnings), so plots are not preserved.

## 3. Exploratory check: does the score work without the oracle?
Script: `baseline_check.py` (same synthetic setup, 200 trials per noise level, seed 1). Output: `baseline_check_output.txt`. **Executed 2026-11-30.** Correct-degree selection rate (%):

| Noise σ | UDP (oracle P, U) | UDP train-only ($C\cdot P_{train}$) | BIC | AIC | 5-fold CV |
|---|---|---|---|---|---|
| 0.1 | 100.0 | **0.0** | 94.5 | 74.0 | 74.5 |
| 0.5 | 100.0 | **0.0** | 97.0 | 73.5 | 66.0 |
| 1.0 | 96.0 | **0.0** | 77.0 | 68.5 | 61.5 |
| 2.0 | 64.0 | **0.0** | 22.5 | 37.0 | 33.0 |

Without oracle information, the score selected degree 1 in all 200 trials of a separate check at σ = 0.1 (seed 7): $C=1/(1+k)$ dominates the fit term, so the score systematically underfits.

**Interpretation.** In this setting the score's apparent performance comes from the oracle extrapolation term, not from the scoring principle. Among training-data-only methods, BIC performs best at low-to-moderate noise. Limitations: one synthetic polynomial family; one complexity proxy; one functional form for P; the true model is in the candidate set.

## 4. Classification
- "UDP product selects true law" (as executed in MCI-001): **Computationally tested, oracle-dependent.**
- "UDP product is a useful discovery criterion with training data only" (this setup): **Rejected hypothesis** — see `negative_results/NR-001.md`.
