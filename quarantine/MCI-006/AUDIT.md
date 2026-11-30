# Audit — MCI-006 "Discovery Invariance" notebook

- **Audit date:** 2026-11-30 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-006:** remains in quarantine
- **Source audited:** `MCI_006_Discovery_Invariance.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with corrected experiments:** `research-notebooks/MCI-006_Discovery_Invariance.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (original SciPy 1.17.0), seed 6. **All printed outputs match exactly.**

## 2. Strengths
- Explicit that the study is not causal discovery.
- Notes that using a descendant proxy at prediction time would be leakage.
- Reports abstention separately and warns against comparing conditional MSE alone.
- Cites ICP as the related established method.

## 3. Findings
1. **The stability statistic is Cochran's Q** (Cochran, 1954, *Biometrics* 10(1), 101–129). It tests slope equality only, not the full conditional distribution.
2. **The cited standard method was not implemented.** ICP (Peters, Bühlmann & Meinshausen, 2016, *JRSS B* 78(5), 947–1012) considers all subsets, including ∅ and {x, z}, and reports their intersection.
3. **"Correct" mixed identification and prediction.** In `stable_everywhere` the proxy is the better predictor.
4. **The environments never perturb y or its causes.** Only the proxy loading (or, in one case, the mechanism) changes. The empty model is therefore already invariant, so invariance cannot identify x in this design. This is the main new finding.
5. **The test-time sign flip in `stable_proxy` is undetectable** from the training environments by any method. It is a limit, not a method failure.

## 4. Corrected results (executed 2026-11-30, seed 606, 200 data sets per setting)

**% of data sets claiming the proxy z is the mechanism**

| Case (σ = 0.5) | Pooled | Q-screen | ICP |
|---|---|---|---|
| varying_proxy | 5.5 | 0.0 | 0.0 |
| stable_proxy | 100 | 96.0 | 0.5 |
| changing_mechanism | 100 | 20.5 | 97.0 |
| stable_everywhere | 100 | 95.0 | 0.5 |

- ICP abstains in 95–100% of data sets wherever its assumption holds.
- A separate check (seed 1, 200 data sets) found ∅ accepted in 96–98% of `varying_proxy` data sets.
- In `changing_mechanism`, {z} was accepted in 96–97% of data sets, against 0–28.5% for {x}.

## 5. Classification
- Q-screen: **Exploratory idea**, superseded by ICP.
- "Invariance across environments identifies the mechanism" (general claim): **Rejected** → `negative_results/NR-009.md`.
- ICP false-claim control under its assumptions: **Established knowledge**, reproduced (0–1.5%).
- Design lesson (environments must intervene upstream of the response): **Established knowledge** in causal inference. Relevant to Paper II (experiment choice for identifiability).
