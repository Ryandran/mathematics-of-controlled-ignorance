# Audit — MCI-007 "Law Distinguishability" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-007:** remains in quarantine
- **Source audited:** `MCI_007_Law_Distinguishability.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-007_Law_Distinguishability.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (original 3.13.5, NumPy 2.3.5, SciPy 1.17.0), seed 7. **All printed outputs match exactly** except the version line.

## 2. Strengths
- The exact error derivation $\Phi(-\sqrt S/2)$ is correct.
- Its assumptions are explicit, and it disclaims general optimality.
- It includes a negative control, a misspecified truth and a cost-sensitivity note.
- Of the stages audited so far, this one is the most carefully framed.

## 3. Findings
1. **Established method, uncited.** This is optimal design for model discrimination: T-optimality (Atkinson & Fedorov, 1975, *Biometrika* 62(1), 57–70) and KL-optimality (López-Fidalgo, Tommasi & Trandafir, 2007, *JRSS B* 69(2), 231–242).
2. **The laws are fully specified.** With unknown amplitudes ($y=\theta x^2$ vs. $y=\theta x^4$), a single repeated design point gives identical residual sums under both laws. The original's optimal design is then provably blind.
3. **Local optimality** is not discussed: the best design depends on which law is assumed true.
4. **Mislabelled audit line.** The audit cell reports "MCI-006 source notebook was executed unchanged … True", but no such check exists in MCI-007. Apparently carried over; should be corrected.

## 4. Corrected results (executed 2026-11-30; seeds 707 and 7070; 10,000 trials per setting)

| Design (unknown amplitudes, σ = 0.25, n = 16) | P(wrong law) |
|---|---|
| Single point 1/√2 (original) | 0.502 (100% ties) |
| Random uniform | 0.210 |
| T-optimal assuming H2 / H4 | 0.078 / 0.070 |
| Maximin {0.62 (80%), 1} | 0.073 |

- Each locally optimal design is the worst of the three under the other truth.
- **Lack of fit, truth $x^3$, n = 16:** both laws rejected in 100% of data sets at σ = 0.05, 78–80% at σ = 0.1, and about 1% at σ = 0.25. The test holds its nominal level (4.8–5.4%).
- With a single-point design, no lack-of-fit test is possible.

## 5. Classification
- Original result: **Established knowledge**, correctly derived.
- Single-point blindness with unknown constants: **Analytically verified** (elementary).
- "Measure where fully specified laws disagree most" as a general design rule: **Rejected** → `negative_results/NR-010.md`.
