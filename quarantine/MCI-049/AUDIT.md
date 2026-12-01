# Audit — MCI-049 "Unified Mathematical Framework" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-049:** remains in quarantine
- **Source audited:** `MCI_049_Unified_Mathematical_Framework.ipynb` (SHA-256 `a9a5bbb5c06681d4dd19b67f639c891f1b8f07442ee31905336f2b6f87ec5d96`)
- **Full research notebook:** `research-notebooks/MCI-049_Unified_Mathematical_Framework.ipynb`

## 1. Exact re-execution
All printed values match exactly except the version line (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1).

## 2. Strengths
- A genuinely coupled framework (same observations serve detection, amplitude and cost).
- An exact max-quantile, a correct miss bound and an out-of-scope stress test.
- Careful wording about conditional coverage.
- The finite search is verified to be global for cost ≤ 100.

## 3. Findings
1. **Estimated σ.** Plug-in σ̂ gives false alarm 15.5% at m = 2; the studentised maximum modulus restores 5.1%. Undercoverage was not inflated (NR-052).
2. **Misspecified σ.** κ = 1.25 → 20.9% and κ = 2 → 79.0% false alarm; the studentised rule stays at 4.9–5.5%.
3. **Misspecified L.** Undercoverage is 77–96% for L′ ≥ 4, but the shortfall is always ≤ (L′ − L)ρ, so the error stays bounded in magnitude.
4. **Not new:** normal theory, studentisation, Lipschitz bounds.
5. **The previous-stage audit was a text claim** about MCI-048. The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Analytically verified:** the original derivations; the magnitude bound.
- **Computationally tested (seeds 49, 4900–4941):** all robustness results.
- **Partly rejected → `negative_results/NR-052.md`.**

## 5. D-011 checklist
- No oracle: rules use declared or estimated quantities only. ✔
- Baselines: declared, plug-in and studentised rules. ✔
- False alarm and undercoverage reported. ✔
- Seeds stated; figures fig0–fig4 saved; 20,000 replications per cell. ✔
