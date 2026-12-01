# Audit — MCI-048 "Literature and Novelty Audit" notebook

- **Audit date:** 2026-12-01 · **Auditor:** Claude (AI), on request of the researcher · **Status of MCI-048:** remains in quarantine
- **Source audited:** `MCI_048_Literature_and_Novelty_Audit.ipynb` (SHA-256 `94f721a809f2c71091feb78a0966c2e3998b57426916d1b6317151ef05d1d399`)
- **Full research notebook:** `research-notebooks/MCI-048_Literature_and_Novelty_Audit.ipynb`

## 1. Exact re-execution
The single code cell reproduces exactly.

## 2. Strengths
- An honest framing: a targeted audit, not a systematic review, with no novelty claimed.
- Group limits stated.
- A hash manifest.

## 3. Findings and verification sources (web search, 2026-12-01)
1. **Atkinson & Fedorov (1974), MISATTRIBUTED.** DOI 10.1111/j.2517-6161.1974.tb01010.x is Atkinson & Cox (1974), *Planning experiments for discriminating between models*, JRSS B 36(3), 321–334 (Scilit record; also listed with that author pair in a Technometrics reference list). Atkinson & Fedorov is *Biometrika* 62(1), 57–70 (1975) (OUP issue listing).
2. **Firestein (2012), WEAK SOURCE.** The link is an OUP blog post. The book is *Ignorance: How It Drives Science*, OUP 2012, ISBN 978-0199828074.
3. **Hinrichs et al. (2012 preprint), SUPERSEDED.** arXiv:1211.0871 was published in *Mathematics of Computation* 83 (2014), 2853–2863.
4. **The other 15 verified OK:** Neyman & Pearson 1933 (ADS); Micchelli, Rivlin & Winograd 1976 (EuDML, Numer. Math. 26:191–200); Rissanen 1978 (Scilit); Nemhauser, Wolsey & Fisher 1978 (Springer DOI 10.1007/BF01588971); Gonzalez 1985 (Scilit); Seung, Opper & Sompolinsky 1992 (COLT, DOI 10.1145/130385.130417); Chaloner & Verdinelli 1995 (Project Euclid); Low 1997 (Project Euclid); Kennedy & O'Hagan 2001 (RePEc); Schmidt & Lipson 2009 (Science 324:81); King et al. 2009 (Science 324:85); Brunton et al. 2016 (PMC); Peters et al. 2016 (MPI record); Bates et al. arXiv 2101.02703; Angelopoulos et al. arXiv 2110.01052.
5. **Coverage.** Only 5 of about 90 works cited in the research notebooks are screened.
6. **Labels.** The novelty labels carry no evidential information; every group contains negative results, most of them recorded after MCI-048 was written.
7. **The previous-stage audit was a text claim** about MCI-047. The vault copy now contains the computed D-012 check (2026-12-01).

## 4. Classification
- **Established knowledge:** the verification record (bibliographic facts).
- **Computationally tested:** coverage and labels (repository parsing).
- **Rejected → `negative_results/NR-051.md`:** accuracy and coverage.

## 5. D-011 checklist
- External records are used for verification and repository records for coverage and labels. ✔
- No randomness; the parsing heuristics are stated. ✔
- Figures fig0–fig4 saved. ✔
