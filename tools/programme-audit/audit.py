"""Programme-wide integrity audit of the MCI repository (stages MCI-001 to MCI-050).
Run from the repository root:  python tools/programme-audit/audit.py
Writes synthesis/programme_audit.json and prints a summary. Deterministic; no network."""
import json, re, glob, os, hashlib, collections
import nbformat, pandas as pd
R = "."; out = {}
# 1. Research notebooks
nbs = sorted(glob.glob("research-notebooks/MCI-0*.ipynb")); rows = []
for f in nbs:
    nb = nbformat.read(f, 4); code = [c for c in nb.cells if c.cell_type == "code"]; md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    figs = re.findall(r'savefig\("([^"]+)"\)', "\n".join(c.source for c in code))
    rows.append(dict(file=os.path.basename(f), stage=int(os.path.basename(f)[4:7]), code_cells=len(code),
                     unexecuted=sum(1 for c in code if c.get("execution_count") is None), errors=sum(1 for c in code for o in c.outputs if o.get("output_type") == "error"),
                     pending=md.count("_pending_"), has_conclusion="## 9. Conclusion" in md, has_references="## 10. References" in md, has_audit="## 8. Scientific audit" in md or "## 8." in md,
                     figures=len(figs), figures_missing=sum(1 for g in figs if not os.path.exists(f"research-notebooks/figures/{g}.png"))))
NB = pd.DataFrame(rows); out["notebooks"] = dict(count=len(NB), stages=sorted(NB.stage.tolist()), unexecuted_cells=int(NB.unexecuted.sum()), error_outputs=int(NB.errors.sum()), pending=int(NB.pending.sum()),
    missing_conclusion=NB[~NB.has_conclusion].file.tolist(), missing_references=NB[~NB.has_references].file.tolist(), figures=int(NB.figures.sum()), figures_missing=int(NB.figures_missing.sum()))
# 2. Quarantine audits
q = sorted(d for d in glob.glob("quarantine/MCI-0*") if os.path.isdir(d)); qa = []
for d in q:
    a = open(f"{d}/AUDIT.md", encoding="utf-8").read() if os.path.exists(f"{d}/AUDIT.md") else ""
    ipy = glob.glob(f"{d}/*.ipynb"); sha = hashlib.sha256(open(ipy[0], "rb").read()).hexdigest() if ipy else None
    verdict = ("exact" if re.search(r"match(es)? exactly|reproduces exactly|identical", a, re.I) else "within tolerance" if re.search(r"within tolerance|round-off", a, re.I) else "not reproduced / reconstructed" if re.search(r"not (replicated|reproduced)|reconstruct", a, re.I) else "see audit")
    qa.append(dict(stage=d[-7:], has_audit=bool(a), original_archived=bool(ipy), sha256=sha, reexecution=verdict, mentions_D012=("D-012" in a)))
QA = pd.DataFrame(qa); out["quarantine"] = dict(count=len(QA), with_audit=int(QA.has_audit.sum()), with_original=int(QA.original_archived.sum()), reexecution=QA.reexecution.value_counts().to_dict())
# 3. Claims
cr = pd.read_csv("claims/claim_registry.csv"); ids = cr.claim_id.str.extract(r"CLAIM-(\d+)")[0].astype(int)
cr["stage"] = cr.evidence.str.extract(r"MCI-(\d{3})")[0]
bad_paths = [r.claim_id for r in cr.itertuples() if isinstance(r.stage, str) and not glob.glob(f"research-notebooks/MCI-{r.stage}_*.ipynb")]
out["claims"] = dict(count=len(cr), ids_unique=bool(ids.is_unique), ids_consecutive=bool((ids.sort_values().values == range(1, len(cr) + 1)).all()), status_counts=cr.status.value_counts().to_dict(),
    with_stage=int(cr.stage.notna().sum()), evidence_paths_missing=bad_paths, stages_with_claims=int(cr.stage.nunique()))
# 4. Negative results
nrs = sorted(glob.glob("negative_results/NR-*.md")); readme = open("negative_results/README.md", encoding="utf-8").read(); miss_fields = []
for f in nrs:
    s = open(f, encoding="utf-8").read(); k = os.path.basename(f)[:-3]
    if not all(x in s for x in ["Date", "Status"]) or "Evidence" not in s and "evidence" not in s: miss_fields.append(k)
out["negative_results"] = dict(count=len(nrs), listed_in_readme=sum(1 for f in nrs if f"[{os.path.basename(f)[:-3]}]" in readme), missing_fields=miss_fields)
# 5. Decisions
out["decisions"] = sorted(os.path.basename(f)[:-3] for f in glob.glob("decisions/D-*.md"))
json.dump(dict(out, notebook_table=NB.to_dict("records"), quarantine_table=QA.to_dict("records")), open("synthesis/programme_audit.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
