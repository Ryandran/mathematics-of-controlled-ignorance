# SLR-P1 Protocol — Prior-art review for MCI Paper I

**Title.** Bounding and certifying undetected mechanisms under limited observations: a PRISMA 2020 systematic review of prior art, for the novelty assessment of MCI Paper I.

| Field | Value |
|---|---|
| Protocol ID | SLR-P1 |
| Version | 1.0, frozen 2 December 2026, before the main search was run |
| Reporting standard | PRISMA 2020 (Page et al., 2021); search reporting follows PRISMA-S (Rethlefsen et al., 2021) |
| Purpose | Decision D-002: no originality claim for Paper I until a documented systematic review is complete |
| Registration | Git commit of this file in the public repository (timestamped). External registration (OSF Registries): **[to be done by the researcher]** |
| Reviewers | R1 = Claude (AI-assisted screening and coding, every decision logged). R2 = Ryandra Narlan (verifies a random sample and every decisive record) |

**Amendments.** Any change after freezing is logged in §11 with its date and reason. The original text is not edited.

---

## 1. Rationale

Paper I (draft v0.1) assembles results that bound mechanisms a set of observations may have missed. The draft already states that its mathematical substance comes from established fields (optimal recovery, information-based complexity, minimax detection, binomial and sequential inference, risk-controlling prediction). What has not been checked systematically is:
- whether each component result already appears in the literature in the same or a more general form;
- whether the integrative "statement format" (§3.2 of the draft) has a precedent.

Preliminary search (§4) found no existing review that covers these strands together. That is a statement about the search, not evidence that no such review exists.

This is a **prior-art (methodological) review**, not an effectiveness review. Its unit of analysis is a *method contribution* (a theorem, bound, test, design or reporting framework), not an empirical effect.

## 2. Claims under assessment (K1–K8)

| ID | Paper I component | Draft section | Registered claims |
|---|---|---|---|
| K1 | Sharp amplitude bound ε + Lρ for an L-Lipschitz residual, governed by the covering radius of the sites; design size n ≥ L/(2(δ − ε)) on [0, 1] | §4.1 | CLAIM-003 |
| K2 | Exact supremum of the hidden residual from observed values via McShane–Whitney envelopes; gain over K1 small when the covering term dominates | §4.2 | CLAIM-130, NR-045 |
| K3 | Anisotropic certificate ε + Σ L_j/(2m_j) on product grids; optimised level allocation; n^(−1/d) scaling | §4.3 | CLAIM-133, CLAIM-134 |
| K4 | No finite amplitude bound from point values without a declared class; inflated plug-in certificates fail with at least the no-touch probability | §4.4 | CLAIM-004, CLAIM-005, CLAIM-136, CLAIM-138 |
| K5 | Minimax miss probability 1 − nw for an unknown arc, attained by a randomly shifted grid, including adaptive policies; stratified sampling never worse than IID | §5 | CLAIM-067, CLAIM-124, CLAIM-137 |
| K6 | Certifying a worst-case miss probability over K scenarios as an intersection–union test with no multiplicity correction; optional-stopping inflation; dependence failure and the Fréchet remedy | §6 | CLAIM-127, CLAIM-128, CLAIM-129 |
| K7 | Sensitivity of certificates to misspecified noise and regularity constants: false-alarm inflation, coverage collapse, shortfall ≤ (L′ − L)ρ, studentised max-modulus repair | §7 | CLAIM-151 to CLAIM-153, CLAIM-156 |
| K8 | Integrative statement format: (class, observation model, policy, claim, logical form, sensitivity) | §3.2 | — (Proposed framework) |

## 3. Research questions

- **RQ1 (mapping).** In which research communities, formal frameworks and claim types (amplitude, detection, statistical certification, reporting framework) is the bounding or certification of undetected mechanisms under limited observations treated? Which assumptions do these treatments declare?
- **RQ2 (prior art).** For each of K1–K8, does the literature contain the result exactly, partially, or only as an adjacent idea?
- **RQ3 (implication).** Which components of Paper I, if any, can defensibly carry the status *Potential Original Contribution*? Which must be re-labelled *Established Knowledge* (re-derivation)? What open problems remain?

Each RQ is linked to the extraction fields in §8.

## 4. Preliminary search (feasibility, run 2 December 2026)

Exploratory counts were obtained from OpenAlex. They were used only to calibrate the strings and are not part of the PRISMA counts.

Observations:
- **Precision risk.** The phrase "optimal recovery" retrieves mostly clinical literature unless it is combined with mathematical terms.
- **No existing review.** A filter for review-type works on "unknown unknowns / epistemic uncertainty" combined with "undetected / model discrepancy" returned one review, from ecology. No review spanning the strands below was found.
- **Feasible volume.** The strands are individually small (roughly 10–100 hits each), so a full two-stage screening is feasible.

## 5. Information sources

| Source | Role | Justification |
|---|---|---|
| **OpenAlex** (API, `title_and_abstract.search`) | Primary database | Open and fully reproducible by URL. Indexes journals, books, conference papers and preprints (including arXiv), which matters for prior art in mathematics, statistics and ML. |
| **Other methods: known-item search** | Supplementary | Seed works that are named in the Paper I draft or found during preliminary work, each checked by title or DOI. They are reported in the PRISMA "other methods" column. |
| **Scopus** | Optional complement | The researcher may run the same strings (`TITLE-ABS-KEY`) with institutional access. Any added records enter through an amendment. |

**No quartile, year or document-type limit.** This deliberately departs from Q1-only practice:
- prior art for a novelty decision includes books, theses, preprints and old papers (e.g. 1934);
- restricting by journal quartile would bias the assessment *towards* false novelty.

## 6. Search strategy

Field: title and abstract. Language is not filtered at search time; it is applied at screening (E3). Twelve strands, each mapped to the claims it serves:

| Strand | Claims | String (OpenAlex syntax, verbatim) |
|---|---|---|
| S01 | K1, K2, K3 | `("optimal recovery" OR "information-based complexity" OR "Lipschitz extension" OR "McShane extension" OR "Whitney extension" OR "Chebyshev radius") AND ("function values" OR "point evaluations" OR "point values" OR "scattered data" OR "covering radius" OR "fill distance" OR "dispersion" OR "worst-case error" OR "data assimilation" OR "model class")` |
| S02 | K1, K2 | `Lipschitz AND ("global optimization" OR Piyavskii OR Shubert) AND (certificate OR certified OR guarantee OR "stopping rule" OR "upper bound on the maximum")` |
| S03 | K5 | `("hidden target" OR "undetected target" OR "missed detection" OR "search game" OR "hide-and-seek" OR "hider") AND (minimax OR "worst-case" OR "randomized strategy") AND (sampling OR inspection OR "point observations" OR "search effort")` |
| S04 | K6 | `("Clopper-Pearson" OR "binomial confidence" OR "intersection-union") AND (certification OR verification OR validation) AND (scenario OR "worst-case" OR "miss probability" OR "failure probability")` |
| S05 | K4, K8 | `("evidence of absence" OR "proof of absence" OR "probability of absence" OR "certify absence" OR "demonstrating absence") AND (bound OR guarantee OR "upper limit" OR "confidence") AND (sampling OR survey OR inspection OR observations)` |
| S06 | K7 | `("Lipschitz constant" OR "noise level" OR "smoothness constant") AND (misspecified OR misspecification OR "unknown Lipschitz" OR "overestimated" OR "underestimated") AND (bound OR certificate OR "confidence band" OR guarantee)` |
| S07 | K6, K8 | `("risk-controlling prediction" OR "conformal risk control" OR "learn then test" OR "Learn-then-Test") AND ("worst-case" OR "family-wise" OR "multiple testing" OR "distribution shift" OR "multiple environments" OR "maximum risk")` |
| S08 | K4, K8 | `("model discrepancy" OR "model inadequacy" OR "missing physics" OR "unmodeled dynamics" OR "unknown unknowns") AND ("worst-case" OR certificate OR "guaranteed bound" OR "rigorous bound") AND (observations OR data OR measurements)` |
| S09 | K5, K6 | `("probability of detection" OR "a90/95" OR "POD curve") AND (demonstration OR certification OR qualification) AND ("hit/miss" OR "hit-miss" OR binomial OR "sample size")` |
| S10 | K6 | `"statistical model checking" AND ("Clopper-Pearson" OR "confidence interval" OR "Chernoff") AND ("rare" OR "worst-case" OR "failure probability" OR "guarantee")` |
| S11 | K7, K8 | `"optimal uncertainty quantification" OR (("info-gap" OR "information-gap") AND ("unknown unknowns" OR "severe uncertainty" OR "model uncertainty") AND (certification OR "robustness function") AND (bound OR "worst-case"))` |
| S12 | K7 | `("Gaussian process" OR kernel) AND ("uniform error bound" OR "frequentist uncertainty bound" OR "confidence bound" OR "uncertainty bound") AND (misspecified OR misspecification OR "unknown RKHS norm" OR "unknown Lipschitz constant")` |

**Execution.** `literature/slr/paper-I/scripts/search.py` stores the raw JSON per strand, the exact request URL and the date.

**Deduplication.** Records are matched in this order:
1. OpenAlex ID;
2. DOI (lower-cased);
3. normalised title plus year.

## 7. Eligibility criteria and exclusion codes

**Include** a record if it satisfies all three:
- **I1.** It presents or analyses a theorem, bound, test, design, algorithm or reporting framework.
- **I2.** That contribution bounds, certifies or detects a quantity, mechanism, target, defect or failure that is not directly observed, from finitely many observations.
- **I3.** It is in English. Any year and any publication type are allowed.

**Stage 1 — title/abstract (codes are defined before screening):**

| Code | Exclusion reason |
|---|---|
| E1 | Off-topic or homonym (e.g. clinical "optimal recovery", "search game" in unrelated senses) |
| E2 | Application that uses a standard method with no methodological content relevant to K1–K8 |
| E3 | Not in English |
| E4 | Not a scholarly work (erratum, editorial, front matter, paratext, dataset) |
| E5 | Bound or certificate concerns a different object: pure functional-analytic extension theory with no observation or sampling, or certificates in an unrelated sense (cryptographic, organisational) |

**Uncertain records** pass to full text.

**Stage 2 — full text:**

| Code | Exclusion reason |
|---|---|
| F1 | Full text has no content mapping to any of K1–K8 |
| F2 | Superseded version of an included report (e.g. a preprint whose journal version is included). It is listed as an additional report of that study. |
| F3 | Insufficient content to code (extended abstract or poster only) |

**Not retrieved.** A report counts as not retrieved when no full text is accessible to the reviewers. The list is given to the researcher for institutional retrieval.

## 8. Data extraction

**Fields for every included report:**
- bibliographic data;
- community or field;
- claim type (amplitude / detection / statistical certificate / reporting framework / sensitivity);
- declared class and assumptions;
- observation model;
- policy (fixed, random, adaptive);
- main result, in one sentence;
- relation to K1–K8.

**Prior-art coding (RQ2), for each pair of report and K:**

| Code | Meaning |
|---|---|
| **PE** (prior, exact) | Same result in the same or a more general setting |
| **PP** (prior, partial) | A special case, a weaker form, or the same idea in a different setting |
| **PA** (adjacent) | Addresses the same goal with a different formalism |
| — | No relation |

**Decision rule (RQ3), set before coding:**

| Evidence found for K | Paper I status |
|---|---|
| Any PE | *Established Knowledge*. Paper I may claim only a re-derivation or illustration. |
| PP but no PE | *Established Knowledge (generalised or applied setting)*. The specific increment must be stated narrowly and remains *Proposed Hypothesis* until a mathematician reviews it. |
| Only PA or nothing | Eligible for *Potential Original Contribution*, with the explicit caveat that it was not found in this search. Not finding prior art is not proof of novelty. |

**Quality appraisal.** Standard tools (MMAT, CASP, JBI) are designed for empirical studies and do not fit mathematical prior art. Each report coded PE or PP is therefore appraised on three items:
1. peer-reviewed or published monograph (yes / no);
2. result stated with proof or a cited proof (yes / no);
3. setting stated explicitly enough to compare (yes / partly / no).

## 9. Screening reliability

- **R1** screens every record and records a code and a one-sentence reason.
- **R2** independently screens a random sample of the excluded records (seed 20261202; 20% of excluded titles/abstracts, minimum 30) and every record coded PE or PP. Cohen's κ is reported from R2's decisions.
- **Until R2's verification is complete,** κ is reported as *pending*, and all novelty conclusions carry the status *provisional*.

## 10. Synthesis and reporting

- **Displays.** PRISMA 2020 flow diagram, with arithmetic audit invariants I1–I8 checked by script; strand × year counts; community map (RQ1); a K × report prior-art matrix (RQ2); per-K verdict table (RQ3).
- **Narrative.** Per K: what exists → what Paper I adds, if anything → required wording change in Paper I.
- **Limitations to report:**
  - single primary database;
  - AI-assisted screening;
  - English only;
  - title/abstract search misses results stated only in body text (a recognised weakness for mathematics);
  - not finding prior art is not proof of novelty.

## 11. Amendments

| Date | Amendment | Reason |
|---|---|---|
| 2026-12-02 | **A1.** Exclusion code **E6** added at title/abstract stage: "theory or algorithm within the general area (approximation, recovery, optimisation, testing) for a function class, error criterion or task not covered by K1–K8". | Added after reading the first 138 titles and before any decision was recorded. Without it, many pure-theory records (e.g. L2 recovery of Sobolev or Besov classes) would have passed to full text only to receive F1. E6 is the same criterion as F1, applied earlier. |
| 2026-12-02 | **A2.** Strand **S13** (grid-sampling detection of hot spots / hidden targets, K5) added and run on the same day. Six known items found by web search were added under "other methods" (Hokanson & Constantine 2021; Ruckle 1983; Kintigh 1988; Barry & Nicholson 1993; Savinskii 1965). | During full-text assessment, web searches for K3 and K5 surfaced two relevant literatures that S01–S12 did not retrieve: Lipschitz-matrix parameter reduction, and hot-spot detection by grid sampling. This is a sensitivity failure of the original strings, reported as a limitation. |
| 2026-12-02 | **A4.** Scopus added as a second database. The researcher ran the same 13 strands (`TITLE-ABS-KEY`, no filters) and exported CSV with abstracts. Records were deduplicated against OpenAlex (DOI, then title + year, then title) and the new records were screened with the same codes. | Planned as optional in §5. Run on the same day, before any change to the verdicts. |
| 2026-12-02 | **A3.** F2 records are counted as *additional reports of included studies*, not as excluded reports. | Follows the wording of §7 and PRISMA 2020's "reports of included studies" box. |
