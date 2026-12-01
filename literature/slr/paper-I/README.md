# SLR-P1 — Prior-art review for Paper I (PRISMA 2020)

**Status:** reviewer 1 complete (2 December 2026). **Provisional** until reviewer 2 verification (κ pending; 76 reports awaiting institutional retrieval).

| File | Content |
|---|---|
| `protocol.md` | Protocol v1.0, frozen before the search (commit `858e97f`), with amendments A1–A4 |
| `SLR-P1_report.md` | Full report: PRISMA flow, RQ1–RQ3, per-claim verdicts, required changes to Paper I |
| `figures/prisma_flow.png`, `.svg` | PRISMA 2020 flow diagram |
| `figures/k_matrix.png` | Prior-art matrix (included study × K1–K8) |
| `data/strands.json`, `data/search_log.json` | Search strings (verbatim), request URLs, dates, counts |
| `raw/S01–S13.json.gz` | Raw OpenAlex results as downloaded on 2 December 2026 |
| `data/records.csv`, `data/dedup_log.json` | Deduplicated OpenAlex records (566) |
| `raw/scopus/scopus_S01–S13.csv` | Scopus exports (researcher, 2 December 2026) |
| `data/scopus_records.csv`, `data/scopus_dedup_log.json` | Scopus records with overlap flags (262 unique; 81 not in OpenAlex) |
| `data/scopus_screening_log.csv`, `data/scopus_retrieval_log.csv` | Screening and retrieval of the Scopus-only records |
| `data/screening_log.csv` | Title/abstract decision, code and reason for every record |
| `data/known_items.json` | Records identified via other methods (25) |
| `data/sought.json`, `data/retrieval_log.csv` | Reports sought and retrieval outcome |
| `data/fulltext_coding.csv` | Full-text decision, F-code, extraction fields and PE/PP/PA coding per K |
| `data/prisma_counts.json` | Counts and invariants I1–I8 (all pass) |
| `data/r2_verification_sample.csv` | 95 excluded records for independent R2 screening (seed 20261202) |
| `data/not_retrieved.csv` | 76 reports for institutional retrieval, with priority by claim |
| `data/references.json` | Reference list built from OpenAlex metadata (manual corrections marked) |
| `scripts/` | `search.py`, `dedup.py`, `retrieve.py`, `retrieve2.py`, `scopus_merge.py`, `scopus_retrieve.py`, `prisma.py`, `references.py` |

**Main result.**
- No Paper I component (K1–K8) meets the pre-set criterion for *Potential Original Contribution*.
- K1, K2 and the optional-stopping part of K6 have exact prior art.
- K8's closest precedent is Optimal Uncertainty Quantification (Owhadi et al., 2013).

Full-text PDFs are not redistributed; `retrieve.py` re-downloads open-access copies to a directory outside the repository.
