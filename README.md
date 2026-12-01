# Mathematics of Controlled Ignorance (MCI)

**The Mathematics of Scientific Discovery**

> *Can the process of discovery itself be discovered?*

| | |
|---|---|
| **Author** | Ryandra Narlan |
| **Type** | Independent, AI-assisted research initiative |
| **Status** | Exploratory · pre-peer-review |
| **Website** | https://ryandranarlan.com/mci/ |
| **Archive / DOI** | Zenodo (DOI assigned on first release; see [Citation](#citation)) |
| **License** | Code: MIT · Text and documentation: CC BY 4.0 |

---

## About MCI

Human civilization has advanced through discoveries that fundamentally transformed our understanding of reality. We have built powerful mathematical tools to describe nature, measure information and make predictions. The process of discovery itself, however, remains an open subject of scientific inquiry.

Some aspects of ignorance can already be characterized mathematically. Statisticians since Good and Turing have estimated the probability of what has not yet been observed. Experimental design, uncertainty quantification and learning theory have since formalized much more. MCI asks how far this can go: **which aspects of ignorance can be bounded, under what assumptions, and how would we know when those assumptions fail?**

The Mathematics of Controlled Ignorance (MCI) is an independent research initiative that explores the mathematical and computational foundations of scientific discovery. Rather than focusing only on what is already known, it studies the boundaries of existing knowledge, the mechanisms that may remain undiscovered, and the strategies through which new knowledge can emerge.

## About the author

Ryandra Narlan is an independent researcher with a background in engineering, computing and artificial intelligence. His doctoral research applied machine learning to civil engineering materials and analysed transport policy. He is not a mathematician by profession; MCI is his open exploration of how discovery itself works.

Read the [Research Manifesto](publications/website/manifesto.md) and the [author statement](publications/website/about.md).

## Three research questions

**I. Quantifying Ignorance.** How can the limitations of existing knowledge be characterized mathematically, and under which assumptions are such characterizations valid?

**II. Reducing Ignorance.** How can ignorance be reduced systematically through observation, experimentation and mathematical reasoning, under limited resources and risk?

**III. Expanding Knowledge.** Under what conditions can intelligent systems recognize the limits of their own knowledge and propose testable new hypotheses?

## What this project is, and is not

- MCI is **not** an established mathematical theory. It is an open, exploratory research programme.
- Many results it builds on are **established knowledge** from statistics, approximation theory and machine learning. They are credited as such.
- Every major claim carries a **status label** (Established Knowledge, Proposed Hypothesis, Mathematical Conjecture, Analytically Verified, Computationally Tested, Open Problem, Rejected Hypothesis, …). See [`claims/claim_registry.csv`](claims/claim_registry.csv).
- **No original contribution is claimed yet.** Originality claims are frozen until a systematic literature review is complete ([D-002](decisions/D-002.md)).
- Negative results are kept and published ([`negative_results/`](negative_results/)).
- Parts of this work are produced with AI assistance. AI-generated derivations, code and text are treated as provisional until independently checked.

All findings remain open to correction, independent verification and scientific criticism.

## Repository structure

```
docs/charter/        Research charter and foundation documents
decisions/           Decision records (D-NNN), append-only
claims/              Claim registry with status labels
literature/          Verified source notes and systematic-review protocol
mathematics/         Definitions, propositions (with proofs), conjectures
experiments/         One folder per experiment (EXP-NNN): config, code, raw results
negative_results/    Rejected hypotheses, with reasons and evidence
papers/              Drafts of Papers I–III
publications/        Website-ready versions with status banners
quarantine/          Historical material not yet reproduced (untrusted)
synthesis/           Programme-wide audit, stage table and synthesis report
tools/               Notebook builder, D-012 check template, programme audit
```

Start with [`docs/charter/01_Research_Foundation.md`](docs/charter/01_Research_Foundation.md).

**Research notebooks (open in Colab):** [`research-notebooks/`](research-notebooks/) — MCI-001 to MCI-050, each a complete research document with derivations, code, figures, audit and conclusions.

**Programme audit and synthesis (2026-12-01):** [`synthesis/MCI_Programme_Audit_and_Synthesis_Report.md`](synthesis/MCI_Programme_Audit_and_Synthesis_Report.md) · stage table [`synthesis/stage_table.md`](synthesis/stage_table.md) · machine-readable audit [`synthesis/programme_audit.json`](synthesis/programme_audit.json).

**SLR-P1, prior-art review for Paper I (2026-12-02, provisional):** [`literature/slr/paper-I/SLR-P1_report.md`](literature/slr/paper-I/SLR-P1_report.md). PRISMA 2020 (OpenAlex + Scopus), 647 records screened, 47 studies included. No Paper I component meets the originality criterion; second-reviewer verification is pending.

## Research programme

| Paper | Working title | Status |
|---|---|---|
| I | Mathematical Foundations of Controlled Ignorance: Bounding Undetected Mechanisms under Limited Observations | Working draft v0.1 ([`papers/paper-I/draft.md`](papers/paper-I/draft.md)) |
| II | Risk-Aware Adaptive Scientific Discovery: Optimal Experimental Strategies for Reducing Epistemic Ignorance | Working draft v0.1 ([`papers/paper-II/draft.md`](papers/paper-II/draft.md)) |
| III | Autonomous Scientific Discovery through Adaptive Epistemic Expansion and Risk-Aware Hypothesis Generation | Working draft v0.1, position paper with negative results ([`papers/paper-III/draft.md`](papers/paper-III/draft.md)) |

Current phase: **Phase I — Philosophical Foundation.** Next: Phase II — systematic literature review and formalization of the first problem (P0).

## Reproducibility

Each experiment lives in `experiments/EXP-NNN/` or in a research notebook with fixed random seeds. All 50 stage notebooks have been re-executed and audited (40 exact, 8 within floating-point tolerance, 2 with documented environment effects; see the programme report). Exact reproduction and independent replication are reported separately: **no result has yet been independently replicated.**

## Citation

Use the "Cite this repository" button (generated from [`CITATION.cff`](CITATION.cff)). Once the first release is archived on Zenodo, the DOI will be added here.

## Contributing

Corrections, counterexamples and criticism are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

*Ignorance is the starting point. Research is the process. Discovery is the purpose. Knowledge is the outcome.*

**Open · Exploratory · Transparent · Reproducible**
