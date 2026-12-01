# Reproduction-check cell for MCI notebooks (decision D-012)

`verify_previous_cell.py` is a **notebook cell template**. It replaces text-only statements such as "Output stream identik: True" with a check that is actually computed.

## What the cell does
1. **Finds the previous notebook.** It looks for it in the same folder; if absent (e.g. in Colab), it downloads the archived copy from `quarantine/` on GitHub.
2. **Re-executes it** in a fresh kernel (`nbclient`), and installs `nbformat`/`nbclient` if missing.
3. **Compares the output text.** It compares the printed text and plain-text tables of the re-run with the outputs stored in the file. Figures are not compared.
4. **Reports three verdicts:**
   - identical, all lines;
   - identical except environment/version-report lines (lines with two or more `x.y.z` tokens);
   - equal within floating-point tolerance (≤ 1e-12 + 1e-6·|value|).

   It also lists up to 20 differing lines, and prints the environment it ran in.

**Recursion guard.** A nested re-run skips its own check (environment variable `MCI_NESTED_CHECK`). Cells tagged `mci-reproduction-check` are excluded from the comparison.

## How to use it in a new notebook MCI-0XX
1. Copy the file's contents into a code cell near the top of the notebook.
2. Replace `__PREVIOUS__` with the previous notebook's file name (e.g. `MCI_011_Information_Theoretic_Lower_Bound.ipynb`).
3. Replace `__QDIR__` with its quarantine folder (e.g. `MCI-011`).
4. Add the cell tag `mci-reproduction-check` (Colab: *View → Cell tags*; or edit the notebook metadata).
5. Do not write the result in prose; let the printed output speak.

## Applied
Inserted on 2026-11-30 into the vault copies of MCI-007 to MCI-013, MCI-015 and MCI-017 to MCI-050 (MCI-014 and MCI-016 made no reproduction claim). Every check re-executed without error. All but one were "equal within floating-point tolerance"; remaining differences were version lines, plus round-off at about 1e-28 (MCI-009 table) and about 1e-14 (MCI-010 oracle error). The exception is the check of MCI-030 inside MCI-031 (2026-12-01): it reports "not equal within tolerance" because the differing numbers are themselves round-off errors (1e-15 to 1e-11, varying by more than rtol 1e-6) and NumPy now prints real eigenvalues as `-1.+0.j`; no result-level value differs. The check reports this as computed rather than loosening its tolerance. A second exception is the check of MCI-041 inside MCI-042 (2026-12-01): it reports "not equal within tolerance" because NumPy 2.5.3 draws different `Generator.binomial` values than NumPy 2.3.5 for the same seed (coverage 0.5474 → 0.5478; detector successes 82 → 84). In a NumPy 2.3.5 environment MCI-041 reproduces exactly (see `quarantine/MCI-041/AUDIT.md`). The `quarantine/` copies remain the unmodified originals that were audited.


**MCI-036 note (2026-12-01).** MCI-036's audit of MCI-035 was a hard-coded `print(..., (3, True, True))` inside a code cell, not a markdown claim. The computed check was inserted as a new markdown + code cell before that cell; the hard-coded line is kept, labelled as superseded, so that the stored outputs remain consistent for later re-execution checks.

In MCI-050 the reproduction statement about MCI-049 was a hard-coded `print` in a code cell (as in MCI-036). The vault copy keeps that line and adds a markdown note and the computed check cell before it.
