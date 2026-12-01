# SLR-P1 — Prior art for MCI Paper I: a PRISMA 2020 systematic review

**Bounding and certifying undetected mechanisms under limited observations**

| | |
|---|---|
| Protocol | `protocol.md` v1.0, frozen in commit `858e97f` on 2 December 2026 before the main search; amendments A1–A4 are logged in §11 |
| Search date | 2 December 2026 (OpenAlex, run by R1; Scopus, run by the researcher) |
| Status | **Complete for reviewer 1 (R1); provisional until reviewer 2 (R2) verification.** Cohen's κ is *pending*. 76 reports await institutional retrieval. |
| Purpose | Decision D-002: decide which Paper I components, if any, may carry the status *Potential Original Contribution* |
| AI assistance | R1 screening, full-text coding and drafting were done by Claude. Every decision is logged in `data/`. |

---

## Summary

- **Search.** The same 13 strands were run in OpenAlex (573 records) and Scopus (265 records). After removing 191 duplicates, 647 unique records were screened, and 104 were kept. Another 25 records came from known-item and citation searches.
- **Retrieval.** Of the 129 reports sought, 53 could be retrieved as open-access full text, and all 53 were assessed.
- **Included.** 47 studies (51 reports).
- **Scopus as a check.** 181 of the 262 unique Scopus records (69%) were already in the OpenAlex set. Scopus added seven included studies; none changed any verdict.
- **Main finding.** None of the eight Paper I components (K1–K8) meets the pre-set criterion for *Potential Original Contribution*:
  - **Exact prior art** exists for K1 (sharp Lipschitz amplitude bound and its covering-radius design), K2 (the exact supremum from observed values via upper and lower envelopes) and the optional-stopping part of K6.
  - **Partial prior art** exists for the other components. The closest precedent for the integrative statement format (K8) is Optimal Uncertainty Quantification (OUQ). OUQ already frames certification as sharp bounds over an explicitly declared set of admissible assumptions.
- **Narrow increments.** Two increments remain **unconfirmed** (*Proposed Hypothesis*, not novelty claims):
  - K3: the closed-form product-grid certificate ε + Σ L_j/(2m_j) with optimised level allocation, under per-coordinate derivative bounds;
  - K8: two reporting fields, "logical form" and "sensitivity line", added to an OUQ-type certificate.
- **Search sensitivity.** The database strings missed two relevant literatures, which were found only by web searches and added by amendment:
  - Lipschitz-matrix parameter reduction;
  - hot-spot detection by grid sampling in geology and environmental survey.

  The review's own sensitivity is therefore limited. Unfound prior art is likely to exist, especially for K3 and K5.

**Consequence for Paper I.** Paper I should be presented as an *integrative, expository synthesis with computational illustrations*, not as a source of new theorems. This confirms the draft's existing stance (§1.2). It also requires specific attributions to be added (§6 below).

---

## 1. Methods (summary of the protocol)

**Design.** Prior-art (methodological) systematic review reported to PRISMA 2020. The unit of analysis is a method contribution.

**Sources.**
- OpenAlex `title_and_abstract.search`, with 13 strands (S01–S13).
- Scopus Advanced search, the same 13 strands as `TITLE-ABS-KEY`, no filters. Run by the researcher on 2 December 2026 and exported as CSV with abstracts (amendment A4). The exported row counts per strand are logged in `data/scopus_dedup_log.json`; all were below 100, so no export was truncated. S09 was exported twice and gave identical files.
- Other methods: 20 known-item seeds named in the Paper I draft or found in preliminary work, plus 5 items from web searches during full-text assessment (amendment A2).
- No limits on year, document type or journal quartile. Restricting to Q1 journals would bias a novelty decision towards false novelty.

**Eligibility.**
- I1–I3 in the protocol.
- Title/abstract exclusion codes E1–E6; E6 was added by amendment A1 before any decision was recorded.
- Full-text codes F1–F3.

**Retrieval.**
- Open-access full text only: OpenAlex OA locations, HAL, Zenodo, and arXiv matched by title.
- Non-retrieved reports are listed in `data/not_retrieved.csv` with a priority by claim.

**Coding.** Each included report was coded per claim K1–K8:

| Code | Meaning |
|---|---|
| PE | Prior art, exact |
| PP | Prior art, partial |
| PA | Adjacent work |

**Decision rule (fixed in advance).**

| Evidence found | Status of the Paper I component |
|---|---|
| Any PE | Established Knowledge |
| PP only | Established Knowledge (generalised or applied); any increment stays a Proposed Hypothesis |
| PA only, or nothing found | Eligible for Potential Original Contribution, with caveats |

**Quality appraisal.** Three items (`fulltext_coding.csv`):
- peer-reviewed;
- proof given or cited;
- setting stated explicitly.

33 of the 47 included studies are peer-reviewed publications or monographs.

**Reliability.**
- R1 screened every record.
- A random sample of 95 excluded OpenAlex records (seed 20261202; 20% of 474) is prepared for R2 in `data/r2_verification_sample.csv`. All PE/PP codings are also to be verified by R2.

**Reproduction.**

```
python scripts/search.py            # raw OpenAlex results → raw/, data/search_log.json
python scripts/dedup.py             # → data/records.csv, data/dedup_log.json
python scripts/retrieve.py <dir>    # OA full texts (kept outside the repository)
python scripts/scopus_merge.py      # Scopus CSVs (raw/scopus/) → dedup against OpenAlex
python scripts/scopus_retrieve.py <dir>
python scripts/prisma.py            # counts, invariants I1–I8, figures
```

OpenAlex is a live index, so exact counts can drift. The raw JSON of 2 December 2026 is preserved in `raw/`.

---

## 2. Study selection (PRISMA 2020)

![PRISMA 2020 flow diagram](figures/prisma_flow.png)

| Stage | n |
|---|---|
| Records identified: OpenAlex 573 + Scopus 265 | 838 |
| Duplicates removed: OpenAlex internal 7, Scopus internal 3, Scopus records already in OpenAlex 181 | 191 |
| Records screened (566 OpenAlex + 81 Scopus-only) | 647 |
| Records excluded at title/abstract: E1 233, E2 114, E3 12, E4 51, E5 3, E6 130 | 543 |
| Reports sought (database) / not retrieved / assessed | 104 / 59 / 45 |
| Reports excluded (F1) / additional reports of included studies (F2) | 2 / 4 |
| Other methods: identified / not retrieved / assessed / included | 25 / 17 / 8 / 8 |
| **Studies included / reports of included studies** | **47 / 51** |

**Arithmetic audit.** All invariants I1–I8 pass (`scripts/prisma.py`, `data/prisma_counts.json`).

**Interpretation.**
- *Retrieval is the bottleneck.* 76 of 129 sought reports (59%) were not available open access. They include several classical sources that are probably decisive:
  - Micchelli, Rivlin & Winograd (1976), Sukharev (1992) and Novak & Woźniakowski (2008) for K1/K3;
  - Low (1997) for K4;
  - Alpern & Gal (2003), Ruckle (1983) and Barry & Nicholson (1993) for K5;
  - Berger (1982) for K6;
  - Martin et al. (2007) for K8.

  The verdicts below already lean towards "established". Retrieving these sources can only add prior art; it cannot remove any. The verdicts are therefore conservative in the direction that matters for D-002.
- *Precision was low.* 209 records were off-topic or homonyms; "optimal recovery" in particular has a clinical meaning. This is expected when strings must cross several fields.

---

## 3. RQ1 — Where is the problem treated, and how?

| Community (included studies) | n | Claim types |
|---|---|---|
| Optimal recovery / information-based complexity / data assimilation (incl. Lipschitz learning on graphs) | 10 | amplitude, reporting framework |
| Uncertainty quantification (OUQ family) | 8 | reporting framework, amplitude, sensitivity |
| Lipschitz global optimisation and Lipschitz learning | 8 | amplitude, sensitivity |
| Conformal / risk-controlling prediction, Learn-then-Test certification | 5 | statistical certificate |
| Gaussian-process, kriging and kernel bounds under misspecification | 6 | amplitude, sensitivity |
| Search games; grid-sampling detection; NDE probability of detection | 4 | detection, statistical certificate |
| Response-surface bias bounds; parameter reduction | 2 | amplitude |
| Other (sequential inference, ML safety, hardware validation, audit of risk control) | 4 | statistical certificate, reporting framework |

Claim types across the 47 included studies:

| Claim type | Studies |
|---|---|
| Amplitude | 15 |
| Statistical certificate | 9 |
| Sensitivity | 12 |
| Reporting framework | 7 |
| Detection | 4 |

**Declared assumptions.** Every included treatment declares a class: Lipschitz/Hölder, RKHS, model set, admissible set of measures, or scenario family. None claims a bound without one. This is consistent with Paper I's K4. Three recurring patterns:

1. **Class-relative, sharp, deterministic bounds** (optimal recovery, Lipschitz optimisation, OUQ). The sharp bound is attained by an extremal function consistent with the data (DB037, DB094, DB508, DB512, OM21).
2. **Finite-sample statistical certificates of rates** (conformal risk control, Learn-then-Test, Clopper–Pearson demonstrations, POD 29/29-type designs). DB191 makes explicit that such certificates bound *rates*, not *magnitudes*. This is the same distinction Paper I draws between detection and amplitude claims.
3. **Sensitivity of guarantees to misspecified constants.** This is studied mostly for Gaussian-process bounds (OM14–OM16, DB552) and unknown Lipschitz constants (DB093, DB095, DB103), and rarely as a reporting requirement.

**Fragmentation.** The communities rarely cite one another. For example:
- OUQ, optimal recovery and Lipschitz optimisation all use McShane-type extremal functions;
- conformal risk control and NDE demonstration testing both certify failure rates from Bernoulli data.

This fragmentation is the most defensible justification for an *integrative* Paper I. It is a statement about the literature's organisation, not a mathematical novelty.

---

## 4. RQ2 — Prior art per component

![Prior-art matrix](figures/k_matrix.png)

| K | Paper I component | PE (exact) | PP (partial) | PA (adjacent) |
|---|---|---|---|---|
| K1 | Sharp bound ε + Lρ; covering-radius design | DB037, OM21 | DB004, DB014, DB020, DB059, DB091, DB094, DB452, OM17, SC003, SC038, SC094, SC258 | DB018, DB050 |
| K2 | Exact supremum from observed values (envelopes) | DB037 | DB020, DB091, DB094, DB512, SC094 | DB036, DB092 |
| K3 | Anisotropic product-grid certificate and allocation | — | DB452, OM21 | SC155 |
| K4 | No class, no bound; plug-in failure | — | DB103 | DB092, DB181, DB548, SC233, SC249 |
| K5 | Minimax miss 1 − nw; shifted grid; stratified ≤ IID | — | DB564 | DB050, DB139, DB154, DB469 |
| K6 | IUT certification of the worst case; optional stopping; dependence | OM20 (optional stopping) | DB187, DB383, DB394, DB469 | DB181, DB381, OM09, OM10 |
| K7 | Sensitivity to misspecified σ and L | — | DB552, OM14, OM15, OM16, SC258 | DB093, DB095, DB103, DB508, DB548, SC094, SC155, SC233, SC249 |
| K8 | Statement format (class, observation model, policy, claim, logical form, sensitivity) | — | DB508, DB512 | DB004, DB018, DB059, DB191, DB452, DB509, DB543, DB544, SC003 |

**Key evidence, per component.**

- **K1, K2 (exact).**
  - Foucart (2026, DB037) determines locally and globally optimal procedures for learning max[f] of a Hölder/Lipschitz function from inexact point data. The procedures use the lower and upper envelopes consistent with the data. The paper also discusses the minimal worst-case error optimised over the data sites.
  - Hokanson & Constantine (2021, OM21) show that the greatest uncertainty occurs when all observed values vanish, and that the minimax design is an internal covering in the Lipschitz metric.

  Together these contain Propositions 1–2 of Paper I in equal or greater generality.
- **K3 (partial).**
  - The Lipschitz *matrix* (OM21) generalises per-coordinate Lipschitz constants and links minimax design to covering in the induced metric. Paper I's class (bounds on each partial derivative, i.e. a weighted-ℓ¹ metric) and its closed-form product-grid allocation were not found verbatim.
  - Min–max bias design (DB452) bounds undetected model inadequacy for an assumed true-model class, which is the same programme in response-surface form.
- **K4 (partial).**
  - Huang et al. (2023, DB103) give sample-complexity lower bounds for estimating a Lipschitz constant. This supports the claim that data-only (plug-in) certificates cannot be trusted.
  - The statement that an inflated plug-in certificate fails with at least the no-touch probability is elementary and was not found verbatim. Low (1997), the natural source, was not retrieved.
- **K5 (partial).**
  - Grid sampling for hot spots and hidden targets is a mature applied literature, from Savinskii (1965) through Singer & Wickman's ELIPGRID (DB564) to archaeological shovel testing. It already treats the probability that a grid misses a target as a function of spacing and target size.
  - Search-game theory (DB139, DB154; Ruckle 1983 and Alpern & Gal 2003 not retrieved) supplies the minimax, randomised-strategy framing.
  - The exact one-dimensional statement (1 − nw is minimax including adaptive policies, attained by a randomly shifted grid) was not found verbatim in an assessed report. It follows from the standard uniform-hider argument and should be treated as established pending retrieval.
- **K6.**
  - The intersection–union principle is Berger's (1982), already cited by Paper I and verified bibliographically but not retrieved here.
  - Time-uniform confidence sequences (OM20) are the established remedy for optional stopping.
  - Applications that certify failure probabilities with Clopper–Pearson bounds (DB187), under optional stopping (DB383) or under dependence (DB394) are current practice.
- **K7 (partial).**
  - Graceful degradation of uncertainty bounds under misspecified hyperparameters or smoothness is established for Gaussian processes (OM14–OM16), kriging with a misspecified correlation function (SC258) and Bayesian optimisation (DB552).
  - Paper I's specific numbers (false-alarm inflation with understated σ; coverage collapse with shortfall ≤ (L′ − L)ρ) are its own computational findings. They illustrate known phenomena.
- **K8 (partial).**
  - OUQ (DB508) defines the certification problem as optimising over an explicit set A of admissible scenarios that encodes every assumption. It also studies how the optimal bounds depend on the information in A.
  - DB512 applies this to partially observed Lipschitz functions using McShane's extension.

  Paper I's statement format is therefore an OUQ-type certificate. The only elements not found are the two reporting fields, "logical form" and an explicit misspecification "sensitivity line".

---

## 5. RQ3 — Verdicts under the pre-set decision rule

| K | Verdict for Paper I | Wording permitted |
|---|---|---|
| K1 | **Established Knowledge** | "re-derived / illustrated (Foucart 2026; Hokanson & Constantine 2021; classical optimal recovery)" |
| K2 | **Established Knowledge** | as K1. The finding that envelopes gain only 10–12% over K1 is Paper I's computational observation, not a novelty. |
| K3 | **Established Knowledge (generalised)**; closed-form allocation = *Proposed Hypothesis* | "a special case of Lipschitz-matrix / anisotropic covering arguments; the explicit allocation is stated for illustration" |
| K4 | **Established Knowledge (generalised)** | "elementary instance of known impossibility results" |
| K5 | **Established Knowledge (applied)** — provisional until R2 retrieves Ruckle (1983), Alpern & Gal (2003) and Barry & Nicholson (1993) | "a one-dimensional instance of grid-search / search-game results" |
| K6 | **Established Knowledge** | "application of Berger's (1982) intersection–union principle and of confidence sequences" |
| K7 | **Established Knowledge (generalised)** | "computational illustration of known misspecification sensitivity" |
| K8 | **Established Knowledge (generalised: OUQ)**; the two reporting fields = *Proposed Hypothesis* | "an OUQ-type certificate with two additional reporting fields proposed for evaluation" |

**Result for D-002.** No component qualifies as *Potential Original Contribution*. Paper I's defensible contribution is integrative and expository:
- one statement format;
- one consistent notation across optimal recovery, search, sequential testing and OUQ;
- audited computational illustrations, including negative results.

This is a legitimate contribution type for a review-style or tutorial paper. It is not a theory paper.

---

## 6. Required changes to Paper I (draft v0.1 → v0.2)

1. **§2 Related work.** Add these strands:
   - OUQ (Owhadi et al. 2013; Sullivan et al. 2013), as the closest precedent for §3;
   - Foucart (2026), for Propositions 1–2;
   - Hokanson & Constantine (2021), for §4.3;
   - grid-sampling detection (Savinskii 1965; Singer & Wickman's ELIPGRID) and search games (Ruckle 1983; Alpern & Gal 2003), for §5;
   - GP misspecification bounds (Fiedler et al. 2021; Wynne et al. 2021), for §7.
2. **§3.2.** Re-state the statement format as "an OUQ-type certificate (Owhadi et al., 2013) with two additional reporting fields", and keep the status *Proposed framework*.
3. **Propositions 1, 2, 5, 6.** Attribute them explicitly as established. Remove any phrasing that could read as a new derivation.
4. **§4.3 allocation and §3.2 fields.** Keep them as *Proposed Hypothesis* and invite expert review.
5. **Abstract and conclusion.** State that a PRISMA 2020 prior-art review (SLR-P1) found no component meeting the originality criterion.

---

## 7. Limitations

- **Two databases, title/abstract search.** Mathematical results often appear only in body text. Amendment A2 documents a concrete sensitivity failure (two literatures missed by S01–S12). Scopus confirmed the OpenAlex set largely (69% overlap) but shares the same title/abstract limitation.
- **Retrieval.** 59% of sought reports were not retrieved. Several decisive classical sources remain unassessed (see `data/not_retrieved.csv`).
- **AI-assisted single screening.** R1 is an AI system. Many title/abstract exclusions were decided on unambiguous titles (column `basis` in `screening_log.csv`). κ is pending R2.
- **Coding judgement.** The PE/PP boundary requires mathematical judgement. Every PE/PP code is flagged for R2 and, ideally, for a mathematician.
- **English only; OpenAlex metadata errors.** Author names were corrected manually where metadata was malformed (see `data/references.json`).
- **Asymmetry of the conclusion.** Finding prior art is decisive. Not finding it is not. The direction of every residual uncertainty here is towards *more* prior art, so the D-002 verdict (no originality claim) is robust to these limitations.

---

## 8. Steps for R2 (Ryan) before this review is final

1. Code `data/r2_verification_sample.csv` (95 records) independently, then compute κ.
2. Retrieve the priority items in `data/not_retrieved.csv` through institutional access (UII/Unhas), starting with OM22, OM06, OM24 (K5), OM19 (K6), OM07 (K4), OM05 and OM01 (K1–K3). Code them in the same columns.
3. Verify every PE/PP row in `data/fulltext_coding.csv`.
4. Screen a sample of the 81 Scopus-only records (`data/scopus_screening_log.csv`) as part of κ.
5. Optional: register the protocol on OSF.

---

## References

### Methodological

- Page, M. J., McKenzie, J. E., Bossuyt, P. M., et al. (2021). The PRISMA 2020 statement: an updated guideline for reporting systematic reviews. *BMJ*, 372, n71. https://doi.org/10.1136/bmj.n71
- Rethlefsen, M. L., Kirtley, S., Waffenschmidt, S., et al. (2021). PRISMA-S: an extension to the PRISMA statement for reporting literature searches in systematic reviews. *Systematic Reviews*, 10, 39. https://doi.org/10.1186/s13643-020-01542-z
- Priem, J., Piwowar, H., & Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv. https://doi.org/10.48550/arXiv.2205.01833

### Included studies and cited non-retrieved sources

Generated from OpenAlex metadata (`data/references.json`). Entries marked † were cited but not retrieved.

- Alpern, S., & Gal, S. (2003). The Theory of Search Games and Rendezvous. Kluwer Academic Publishers eBooks. https://doi.org/10.1007/b100809 † [OM06]
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2025). Learn then test: Calibrating predictive algorithms to achieve risk control. The Annals of Applied Statistics. https://doi.org/10.1214/24-aoas1998 [OM10]
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). Conformal Risk Control. International Conference on Learning Representations. https://doi.org/10.48550/arxiv.2208.02814 [DB381]
- Bachoc, F., Cesari, T., & Gerchinovitz, S. (2021). Instance-Dependent Bounds for Zeroth-order Lipschitz Optimization with Error Certificates. neural information processing systems. https://doi.org/10.48550/arxiv.2102.01977 [DB094]
- Barry, J., & Nicholson, M. (1993). Measuring the probability of patch detection for four spatial sampling designs. Journal of Applied Statistics. https://doi.org/10.1080/0266476930000081 † [OM24]
- Bates, S., Angelopoulos, A. N., Lei, L., Malik, J., & Jordan, M. I. (2021). Distribution-free, Risk-controlling Prediction Sets. Journal of the ACM. https://doi.org/10.1145/3478535 [OM09]
- Berger, R. L. (1982). Multiparameter Hypothesis Testing and Acceptance Sampling. Technometrics. https://doi.org/10.1080/00401706.1982.10487790 † [OM19]
- Binev, P., Bonito, A., DeVore, R., & Petrova, G. (2024). Optimal learning. CALCOLO. https://doi.org/10.1007/s10092-023-00564-y [DB059]
- Binev, P., Cohen, A. K., Dahmen, W., DeVore, R., Petrova, G., & Wojtaszczyk, P. (2017). Data Assimilation in Reduced Modeling. SIAM/ASA Journal on Uncertainty Quantification. https://doi.org/10.1137/15m1025384 [DB004]
- Bogunovic, I., & Krause, A. (2021). Misspecified Gaussian Process Bandit Optimization. neural information processing systems. https://doi.org/10.48550/arxiv.2111.05008 [OM15]
- Bouttier, C., Cesari, T., Ducoffe, M., & Gerchinovitz, S. (2020). Regret analysis of the Piyavskii-Shubert algorithm for global Lipschitz optimization. arXiv. https://doi.org/10.48550/arxiv.2002.02390 [DB091]
- Cohen, A., Dahmen, W., DeVore, R., Fadili, J., Mula, O., & Nichols, J. (2020). Optimal reduced model algorithms for data-based state estimation. SIAM Journal on Numerical Analysis. https://doi.org/10.1137/19m1255185 [SC038]
- Davidson, J. R. (1995). Monte Carlo tests of the ELIPGRID-PC algorithm. U.S. Department of Energy, Office of Scientific and Technical Information. https://doi.org/10.2172/52637 [DB564]
- de Montbrun, É., & Gerchinovitz, S. (2024). Certified multifidelity zeroth-order optimization. SIAM/ASA Journal on Uncertainty Quantification. https://doi.org/10.1137/23m1591086 [SC094]
- DeVore, R., Nowak, R. D., Parhi, R., Petrova, G., & Siegel, J. W. (2025). Optimal Recovery Meets Minimax Estimation. arXiv. https://doi.org/10.48550/arxiv.2502.17671 [DB014]
- DeVore, R., Petrova, G., & Wojtaszczyk, P. (2017). Data assimilation and sampling in Banach spaces. CALCOLO. https://doi.org/10.1007/s10092-017-0216-5 [SC003]
- Fiedler, C., Scherer, C. W., & Trimpe, S. (2021). Practical and Rigorous Uncertainty Bounds for Gaussian Process Regression. Proceedings of the AAAI Conference on Artificial Intelligence. https://doi.org/10.1609/aaai.v35i8.16912 [OM14]
- Foucart, S. (2023). Full recovery from point values: an optimal algorithm for Chebyshev approximability prior. Advances in Computational Mathematics. https://doi.org/10.1007/s10444-023-10063-x [DB020]
- Foucart, S. (2026). Learning the maximum of a Hölder function from inexact data. Proceedings of the American Mathematical Society. https://doi.org/10.1090/proc/17456 [DB037]
- Foucart, S., Liao, C., Shahrampour, S., & Wang, Y. (2022). Learning from non-random data in Hilbert spaces: an optimal recovery perspective. Sampling Theory Signal Processing and Data Analysis. https://doi.org/10.1007/s43670-022-00022-w [DB018]
- Fourati, F., Alouini, M., & Aggarwal, V. (2026). ECPv2: Fast, Efficient, and Scalable Global Optimization of Lipschitz Functions. Proceedings of the AAAI Conference on Artificial Intelligence. https://doi.org/10.1609/aaai.v40i43.41018 [DB093]
- Fourati, F., Kharrat, S., Aggarwal, V., & Alouini, M. (2025). Every Call is Precious: Global Optimization of Black-Box Functions with Unknown Lipschitz Constants. International Conference on Artificial Intelligence and Statistics. [DB095]
- Han, S., Tao, M., Topcu, U., Owhadi, H., & Murray, R. M. (2015). Convex Optimal Uncertainty Quantification. SIAM Journal on Optimization. https://doi.org/10.1137/13094712x [DB509]
- Hokanson, J. M., & Constantine, P. G. (2021). A Lipschitz Matrix for Parameter Reduction in Computational Science. SIAM Journal on Scientific Computing. https://doi.org/10.1137/20m1364850 [OM21]
- Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. S. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. The Annals of Statistics. https://doi.org/10.1214/20-aos1991 [OM20]
- Huang, J., Roberts, S., & Calliess, J. (2023). On the sample complexity of Lipschitz constant estimation. Oxford University Research Archive (ORA) (University of Oxford). [DB103]
- Hultberg, B., Zachariah, D., & Ribeiro, A. H. (2026). Anytime-Valid Conformal Risk Control. arXiv. https://doi.org/10.48550/arxiv.2602.04364 [DB383]
- Kanagawa, M., Hennig, P., Sejdinović, D., & Sriperumbudur, B. K. (2018). Gaussian Processes and Kernel Methods: A Review on Connections and Equivalences. arXiv. https://doi.org/10.48550/arxiv.1807.02582 [OM17]
- Kleiner, I. (2026). An Exact Solution of the Two-Ball Multi-Look Search Game with Three Boxes and Heterogeneous Costs. arXiv. https://doi.org/10.48550/arxiv.2608.05406 [DB139]
- Koshti, A. M. (2017). Optimizing probability of detection point estimate demonstration. Proceedings of SPIE, the International Society for Optical Engineering/Proceedings of SPIE. https://doi.org/10.1117/12.2257484 [DB469]
- Kyng, R., Rao, A. B., Sachdeva, S., & Spielman, D. A. (2015). Algorithms for Lipschitz Learning on Graphs. Conference on Learning Theory. https://doi.org/10.48550/arxiv.1505.00290 [DB036]
- Lidbetter, T. (2015). A Caching Game with Infinitely Divisible Hidden Material. SIAM Journal on Control and Optimization. https://doi.org/10.1137/140997075 [DB154]
- Low, M. G. (1997). On nonparametric confidence intervals. The Annals of Statistics. https://doi.org/10.1214/aos/1030741084 † [OM07]
- Malherbe, C., & Vayatis, N. (2017). Global optimization of Lipschitz functions. Proceedings of the 34th International Conference on Machine Learning (PMLR 70). https://doi.org/10.48550/arxiv.1703.02628 [DB092]
- Martin, P., Cameron, A. R., & Greiner, M. (2007). Demonstrating freedom from disease using multiple complex data sources. Preventive Veterinary Medicine. https://doi.org/10.1016/j.prevetmed.2006.09.008 † [OM08]
- McKerns, M., Alexander, F. J., Hickmann, K. S., Sullivan, T. J., & Vaughan, D. E. (2020). Optimal Bounds on Nonlinear Partial Differential Equations in Model Certification, Validation, and Experiment Design. WORLD SCIENTIFIC eBooks. https://doi.org/10.1142/9789811204579_0014 [DB544]
- Micchelli, C. A., Rivlin, T. J., & Winograd, S. (1976). The optimal recovery of smooth functions. Numerische Mathematik. https://doi.org/10.1007/bf01395972 † [OM01]
- Nazeri, M., Schmuck, A., Soudjani, S., & Abate, A. (2026). Sound Probabilistic Safety Bounds for Large Language Models. arXiv. https://doi.org/10.48550/arxiv.2607.20286 [DB187]
- Owhadi, H., & Scovel, C. (2016). Brittleness of Bayesian inference and new Selberg formulas. Communications in Mathematical Sciences, 14(1). https://doi.org/10.4310/cms.2016.v14.n1.a5 [DB548]
- Owhadi, H., & Scovel, C. (2017). Toward Machine Wald. Springer eBooks. https://doi.org/10.1007/978-3-319-12385-1_3 [DB543]
- Owhadi, H., Scovel, C., & Sullivan, T. J. (2015). Brittleness of Bayesian inference under finite information in a continuous world. Electronic Journal of Statistics. https://doi.org/10.1214/15-ejs989 [SC233]
- Owhadi, H., Scovel, C., & Sullivan, T. J. (2015). On the brittleness of Bayesian inference. SIAM Review. https://doi.org/10.1137/130938633 [SC249]
- Owhadi, H., Scovel, C., Sullivan, T. J., McKerns, M. M., & Ortíz, M. (2013). Optimal Uncertainty Quantification. SIAM Review. https://doi.org/10.1137/10080782x [DB508]
- Papila, M., Haftka, R. T., & Watson, L. T. (2004). Pointwise Bias Error Bounds for Response Surface Approximations and Min-Max Bias Design. Sabanci University. [DB452]
- Rodemann, J., & Augustin, T. (2022). Accounting for Gaussian Process Imprecision in Bayesian Optimization. Lecture notes in computer science. https://doi.org/10.1007/978-3-030-98018-4_8 [DB552]
- Roy, S., Yoo, J., Chakraborty, S., & Alam, S. B. (2026). Targeted search shows that random-device testing underestimates worst-case error in a simulated wave-based neural operator. arXiv. https://doi.org/10.48550/arxiv.2610.07529 [DB181]
- Ruckle, W. H. (1983). Geometric games and their applications (Research Notes in Mathematics 82). Pitman. † [OM22]
- Savinskii, I. D. (1965). Probability Tables for Locating Elliptical Underground Masses with a Rectangular Grid. Springer eBooks. https://doi.org/10.1007/978-1-4684-9027-5 † [OM25]
- Sergeyev, Y. D., & Kvasov, D. E. (2006). Global Search Based on Efficient Diagonal Partitions and a Set of Lipschitz Constants. SIAM Journal on Optimization. https://doi.org/10.1137/040621132 [SC155]
- Sonnleitner, M., & Ullrich, M. (2023). On the power of iid information for linear approximation. Journal of Applied and Numerical Analysis. https://doi.org/10.30970/ana.2023.1.88 [DB050]
- Sukharev, A. G. (1992). Minimax Models in the Theory of Numerical Methods. Springer eBooks. https://doi.org/10.1007/978-94-011-2759-2 † [OM05]
- Sullivan, T. J., McKerns, M. M., Meyer, D., Theil, F., Owhadi, H., & Ortíz, M. (2013). Optimal uncertainty quantification for legacy data observations of Lipschitz functions. ESAIM Mathematical Modelling and Numerical Analysis. https://doi.org/10.1051/m2an/2013083 [DB512]
- Wang, W., Tuo, R., & Wu, C. F. J. (2020). On prediction properties of kriging: Uniform error bounds and robustness. Journal of the American Statistical Association. https://doi.org/10.1080/01621459.2019.1598868 [SC258]
- Wynne, G., Briol, F.-X., & Girolami, M. (2021). Convergence guarantees for Gaussian process means with misspecified likelihoods and smoothness. Journal of Machine Learning Research. https://doi.org/10.48550/arxiv.2001.10818 [OM16]
- Xu, J., & Lu, Q. (2026). StreamLTT: Risk Certification for Policy Selection under Stream Dependence. arXiv. [DB394]
- Yang, Z., Jiang, L., Li, C., & Zhao, G. (2026). Risk Control Certifies Rates, Not Magnitudes: An Audit of Selective Fetal Biometry. arXiv. https://doi.org/10.48550/arxiv.2611.05851 [DB191]
