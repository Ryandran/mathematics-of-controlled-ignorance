# Experiments

One folder per experiment: `EXP-NNN/`. An experiment is only reported as executed when `raw_results/` and `env.lock` are committed. Exact reproduction and independent replication are recorded separately in `REPORT.md`.

## Index

| ID | Status | Purpose |
|---|---|---|
| EXP-001 | Designed, not executed | Coverage and refutation power of the Lipschitz certificate |
| MCI-001R | Executed 2026-11-30 | Corrected re-run of MCI-001 (no oracle, standard baselines) — H1 rejected |
| MCI-002R | Executed 2026-11-30 | Corrected re-run of MCI-002 (off-grid coefficients, BIC/AIC/CV) — H1 rejected |
| MCI-003R | Executed 2026-11-30 | Corrected re-run of MCI-003 (G(a) implemented, real cost, false positives) — H1 supported |
| MCI-004R | Executed 2026-11-30 | Identifiability vs greedy search failure; best-subset BIC baseline — H1, H2 supported |

All experiments follow `CHECKLIST.md` (D-011). Notebooks run in Google Colab without external data.
