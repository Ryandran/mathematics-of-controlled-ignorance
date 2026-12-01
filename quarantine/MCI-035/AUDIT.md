# Audit — MCI-035 "Mathematical vs Mechanistic Equivalence" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-035:** remains in quarantine
- **Source audited:** `MCI_035_Mathematical_vs_Mechanistic_Equivalence.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-035_Mathematical_vs_Mechanistic_Equivalence.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seed 35. **All printed values match exactly** except the version line.

## 2. Strengths
- Clean likelihood-identifiability argument for passive equivalence, extended to adaptive policies by induction.
- Equal measurement budgets across plans; shared labels and noise; closed-form single-channel accuracy checked.
- Candid scope: idealised mechanism-selective access, closed world, identification by exclusion, no adaptive policy tested.
- The SHA-256 it reports for MCI-034 matches the archived original.

## 3. Findings
1. **Adaptivity (stated as untested):** with budget 2 a Bayes-adaptive second action gives no gain over K+C (≤ 0.3 points); with budget 4 a greedy policy gains up to 3.9 points (σ = 0.2, SE 0.5).
2. **Amplitude is a passive intervention.** With ω known, A = 0.2 already separates pendulum from harmonic; with ω unknown a single record is ~80–90× less informative (d = 0.28 at A = 0.3), while splitting the same samples across two amplitudes gives d = 3.92.
3. **Identification by exclusion is unsafe.** A mechanism outside the library with signature (a/2, 0) is always given a library label, with median posterior 1.00 at σ = 0.02. A χ² novelty test (1%) detects it in 100% / 44% / 0.3% of cases at σ = 0.02 / 0.05 / 0.1.
4. **Not new:** Bayesian decision theory, pendulum perturbation theory, χ² tests.
5. **The previous-stage audit was a text claim** ("Combined stream text per cell identical: True" for MCI-034). The vault copy now contains the computed D-012 check: MCI-034 equal within tolerance, with one round-off value differing in the last digits (2026-12-01).

## 4. Classification
- Passive non-identifiability, Bayes errors, pendulum period: **Established knowledge**.
- Adaptivity, amplitude-design and novelty results here: **Computationally tested** (seeds 3521, 3541; Part C deterministic).
- "Mechanism-selective interventions identify the mechanism of an observed law" (general claim, closed-world): **Rejected** → `negative_results/NR-038.md`.
