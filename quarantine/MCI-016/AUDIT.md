# Audit — MCI-016 "Collective Anomaly Discovery" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-016:** remains in quarantine
- **Source audited:** `MCI_016_Collective_Anomaly_Discovery.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-016_Collective_Anomaly_Discovery.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, seed 16. **All printed values and tables match exactly** except the version line.

## 2. Strengths
- Correct variance derivation; simulation agrees to within 0.007.
- Shows naive-test inflation and the non-identifiability of shared bias.
- Honest scope.
- **No unverified reproduction claim** about MCI-015 (consistent with D-012; the vault copy was left unchanged).

## 3. Findings
1. **The calibrated test is given the true ρ.** Within one session, the observers' spread cannot estimate the shared component; independent sessions are required.
2. **The effective sample size is Kish's (1965) design effect** (uncited).
3. **The external-reference remedy for bias (controls) is not tested.**

## 4. Corrected results (executed 2026-11-30, seeds 1616/1617, 20,000 trials)
- **Single-session power ceiling for h = 0.5:** 60.9 / 20.1 / 8.65% at ρ = 0.05 / 0.2 / 0.8; most of it is reached near 9(1−ρ)/ρ observers.
- **Unknown ρ, m = 64, one session:** the within-session t-test raises false alarms to 62.7% (ρ = 0.2) and 90.1% (ρ = 0.8).
- **Session-level t-test:** false alarms of 4.7–5.2% for every ρ. At a fixed budget of 64, power at ρ = 0.2 rises from 9.6% (32 × 2) to 83.6% (4 × 16 sessions), exceeding the single-session ceiling.
- **Common bias 0.3:** 26.6% false alarms without controls and 4.1% with 4 + 4 control sessions. The controls cost power (h = 0.5: 60.7% → 16.8%).

## 5. Classification
- Correlated means, design effect, cluster-level tests, controls: **Established knowledge**.
- "With enough observers a collective can detect any small anomaly": **Rejected** → `negative_results/NR-019.md`.
