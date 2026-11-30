# EXP-001 — Coverage and refutation power of the Lipschitz certificate

> **Status: DESIGNED ONLY. NOT EXECUTED. NO RESULTS EXIST.**

| Field | Content |
|---|---|
| Objective | Check empirical coverage of PROP-002's certificate and the power of the refutation statistic in PROP-003 |
| Hypotheses | H1: coverage = 100% when true Lip(h) ≤ L. H2: refutation rate → 1 as n grows when true Lip(h) > L |
| Data generation | Synthetic. Domain [0,1]^d, d ∈ {1, 2, 5}. h drawn from controlled Lipschitz families. Uniform-random and Sobol designs. Bounded noise. |
| Baselines | Gaussian-process posterior band (fitted kernel); split-conformal residual band |
| Seeds | Fixed list in `config.yaml` |
| Software | To be pinned in `env.lock` at execution time |
| Expected pattern | Certificates become uninformative for d ≥ 5 because ρ_n scales like n^(-1/d) |
| Limitations | Synthetic only; bounded-noise model; L assumed known for H1 |

## Folder contract
```
config.yaml     all parameters and seeds
src/            code
raw_results/    unedited outputs (never modified after the run)
env.lock        exact package versions
REPORT.md       results, uncertainty, limitations; written only after execution
```
