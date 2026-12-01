# Audit — MCI-033 "Canonical Representation and Equivalence Classes" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-033:** remains in quarantine
- **Source audited:** `MCI_033_Canonical_Representation_and_Equivalence_Classes.ipynb` (reconstructed notebook, not original historical code)
- **Full research notebook with extended experiments:** `research-notebooks/MCI-033_Canonical_Representation_and_Equivalence_Classes.ipynb`

## 1. Exact re-execution
Re-run with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1, seeds 33 and 3301. **All printed values match exactly** except the version line.

## 2. Strengths
- Clear distinction between canonical representative and complete key; candid statements that the storage example is lossy and that rank was not certified.
- Exact integer unimodular transformations with verified inverses.
- Group-dependence of equivalence and discontinuity of the Jordan representative shown with exact examples.

## 3. Findings
1. **The storage comparison overstates compression.** The 99.2% saving compares a lossy class-only code with int64 raw storage. A lossless code (class + generating word, reconstruction verified) saves 34% / 27% / 17% against entropy-coded raw storage for 5 / 10 / 20 shears.
2. **Floating-point keys fail without noise.** With the original absolute tolerance (1e-8) key accuracy falls to 0.825 at 50 shears and 0.21 at 100; NumPy's relative tolerance gives 0.825 at 100. Exact fraction-free (Bareiss) rank is correct in every case.
3. **The key is complete only within the assumed family.** 4 of 11 out-of-family eigenstructures share a library key (e.g. diag(J₂(−1), −2, −3) ↦ class (4)); 36.3% of random out-of-family laws are silently merged. Adding the exact characteristic polynomial and d₁…d₄ removes all collisions found.
4. **The noise experiment repeats MCI-032's fixed-threshold design;** see MCI-032 (H1).
5. **Not new:** Jordan theory, Bareiss (1968), standard coding.
6. **The previous-stage audit was a text claim** ("text per code cell identical: True" for MCI-032). The vault copy now contains the computed D-012 check: MCI-032 identical except the version line (2026-12-01).

## 4. Classification
- Complete invariants for the nilpotent family, exact elimination: **Established knowledge**.
- Coding, certified-key and family-collision results here: **Computationally tested** (seeds 3321–3323); D1 collisions also follow analytically.
- "Canonical keys compress a law library by about 99% without merging distinct classes" (general claim): **Rejected** → `negative_results/NR-036.md`.
