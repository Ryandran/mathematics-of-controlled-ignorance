from common import *
import nbformat as _nbf, os as _os
_ORIG = [c.source for c in _nbf.read(_os.path.join(_os.path.dirname(__file__), "orig_048.ipynb"), 4).cells if c.cell_type == "code"][0]

def cells(I):
    return [
identity("MCI-048", "Literature and Novelty Audit", "MCI-048_Literature_and_Novelty_Audit.ipynb",
         "Is MCI-048's targeted literature audit bibliographically correct, does it cover the prior art that the audited notebooks actually rely on, and do its stage labels agree with the recorded evidence?",
         {"pillar": "Programme integrity (novelty assessment)",
          "provenance": "Stage 48 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-048 is a targeted literature audit of stages 001–047. It contains:
- an evidence matrix that labels each stage group as *Reproduction* (22 stages), *Integration* (24) or *Potential integration* (1);
- 18 screened references;
- a manifest of 47 notebook hashes;
- a critical assessment. ERC (MCI-041) is the only candidate integration, and no novel theorem is established.

Its single code cell checks counts and draws two charts. A literature audit is itself a claim set, so three things can be checked:
1. are the references what they say they are;
2. do they cover the prior art that the programme's own audits found necessary;
3. do the labels agree with the recorded claims and negative results?

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Bibliographic accuracy.* All 18 screened references exist as cited: authors, year and identifier match the work. | Test (web verification) |
| **H2** | *Coverage.* The 18 references cover most of the prior art cited in the full research notebooks MCI-001 to MCI-047 (≥ 50% of distinct cited works). | Test |
| **H3** | *Label informativeness.* MCI-048's labels classify *novelty*: "Reproduction" means known results re-derived, "Integration" means known parts combined. They carry no information about the *evidential outcome*. Every stage group, whatever its label, contains hypotheses rejected by the stage audits (negative results), so the labels alone overstate how settled the programme is. | Test |
"""),
M(r"""
## 2. Method

### 2.1 Original (established)
MCI-048 assigns labels by expert judgement and checks only internal counts (47 stages, 18 references).

### 2.2 Verification (H1)
Each reference was looked up on 2026-12-01 by web search against publisher or indexing records (Project Euclid, JSTOR or Scilit, arXiv, AMS, PubMed, institutional repositories). For each, the record states:
- whether the work exists;
- whether the cited authors, year and DOI or URL point to it;
- any correction.

These are *recorded observations* (the search itself is not reproducible code), with the source of each check listed in `quarantine/MCI-048/AUDIT.md`.

### 2.3 Coverage (H2)
The "References" sections of the 47 research notebooks are parsed. Each first author and year is extracted, and the result is matched to the 18 screened works by surname and year.
- *Measure:* the share of distinct cited works that appear among the 18.
- *Limitation:* the matching is approximate. Works cited only "through MCI-048" are excluded to avoid circularity.

### 2.4 Label consistency (H3)
Each negative-result record `negative_results/NR-*.md` is mapped to its stage (the first `MCI-0xx` in its evidence line). Each claim in `claims/claim_registry.csv` is mapped to its stage. The results are aggregated over MCI-048's stage groups.

*Status: §2.2 recorded verification; §2.3–2.4 computed from the repository.*
"""),
M("## 3. Conceptual illustration\nWhat a literature audit can and cannot certify: existence and attribution of references (checkable), coverage of relevant prior art (estimable from what the programme itself needed), and novelty (only bounded from above by what was searched)."),
C(SETUP),
C(r'''
import re, glob, json, urllib.request, io
fig, ax = plt.subplots(figsize=(11, 3.2)); ax.axis("off")
for x0, t_, c_ in [(.02, "existence &\nattribution\n(checkable)", "#55A868"), (.36, "coverage of\nrelevant prior art\n(estimable)", "#DD8452"), (.70, "novelty\n(bounded only by\nwhat was searched)", "#C44E52")]:
    ax.add_patch(plt.Rectangle((x0, .15), .28, .7, color=c_, alpha=.25)); ax.text(x0 + .14, .5, t_, ha="center", va="center", fontsize=11)
ax.annotate("", xy=(.36, .5), xytext=(.30, .5), arrowprops=dict(arrowstyle="->")); ax.annotate("", xy=(.70, .5), xytext=(.64, .5), arrowprops=dict(arrowstyle="->"))
ax.set(xlim=(0, 1), ylim=(0, 1), title="Three levels of a literature audit"); savefig("MCI-048_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-048 cell (H0)
Code copied verbatim from the original, including its two charts.
"""),
C(_ORIG),
M(r"""
### 4.2 Part B — bibliographic verification of the 18 references (H1)
Recorded results of the 2026-12-01 web verification (§2.2). Status codes:
- **OK** — authors, year and identifier match;
- **MISATTRIBUTED** — the identifier points to a different work;
- **WEAK SOURCE** — the link is not the scholarly work itself;
- **SUPERSEDED** — the preprint has since appeared in a journal.
"""),
C(r'''
verif = [
 ("Neyman & Pearson (1933)", "OK", "Phil. Trans. R. Soc. A 231, 289–337; DOI 10.1098/rsta.1933.0009"),
 ("Atkinson & Fedorov (1974)", "MISATTRIBUTED", "DOI 10.1111/j.2517-6161.1974.tb01010.x is Atkinson & Cox (1974), 'Planning experiments for discriminating between models', JRSS B 36, 321–334; Atkinson & Fedorov is Biometrika 62, 57–70 (1975)"),
 ("Micchelli, Rivlin & Winograd (1976)", "OK", "Numer. Math. 26, 191–200; DOI 10.1007/BF01395972 (cited via IBM page)"),
 ("Rissanen (1978)", "OK", "Automatica 14, 465–471; DOI 10.1016/0005-1098(78)90005-5"),
 ("Nemhauser, Wolsey & Fisher (1978)", "OK", "Math. Programming 14, 265–294; DOI 10.1007/BF01588971 (cited via repository page)"),
 ("Gonzalez (1985)", "OK", "Theor. Comput. Sci. 38, 293–306; DOI 10.1016/0304-3975(85)90224-5"),
 ("Seung, Opper & Sompolinsky (1992)", "OK", "Proc. COLT 1992, 287–294; DOI 10.1145/130385.130417"),
 ("Chaloner & Verdinelli (1995)", "OK", "Statist. Sci. 10, 273–304; DOI 10.1214/ss/1177009939"),
 ("Low (1997)", "OK", "Ann. Statist. 25, 2547–2554; DOI 10.1214/aos/1030741084"),
 ("Kennedy & O’Hagan (2001)", "OK", "JRSS B 63, 425–464; DOI 10.1111/1467-9868.00294"),
 ("Schmidt & Lipson (2009)", "OK", "Science 324, 81–85; DOI 10.1126/science.1165893"),
 ("King et al. (2009)", "OK", "Science 324, 85–89; DOI 10.1126/science.1165620"),
 ("Firestein (2012)", "WEAK SOURCE", "link is an OUP blog post; the work is the book 'Ignorance: How It Drives Science', Oxford University Press, 2012, ISBN 978-0199828074"),
 ("Hinrichs et al. (2012 preprint)", "SUPERSEDED", "arXiv:1211.0871 exists; published as Math. Comp. 83 (2014) 2853–2863"),
 ("Brunton et al. (2016)", "OK", "PNAS 113, 3932–3937; DOI 10.1073/pnas.1517384113"),
 ("Peters et al. (2016)", "OK", "JRSS B 78, 947–1012; DOI 10.1111/rssb.12167"),
 ("Bates et al. (2021 preprint)", "OK", "arXiv:2101.02703 exists as cited (published version not checked)"),
 ("Angelopoulos et al. (2021 preprint)", "OK", "arXiv:2110.01052 exists as cited (published version not checked)")]
TB = pd.DataFrame(verif, columns=["reference", "status", "verified record / correction"])
assert [r_[0] for r_ in verif] == [a_ for a_, b_ in refs]
print("Table B — verification of MCI-048's 18 references"); print(TB[["reference", "status"]].to_string(index=False)); print()
print(TB.status.value_counts().to_string())
'''),
M(r"""
### 4.3 Part C — coverage of the prior art the programme cites (H2)
All `research-notebooks/MCI-0xx*.ipynb` files with index ≤ 047 are read from the repository (falling back to GitHub when run elsewhere). Their "## 10. References" sections are parsed, and works cited only "through MCI-048" are excluded. Distinct (first-author surname, year) pairs are matched against the 18 screened works.
"""),
C(r'''
RAW = "https://raw.githubusercontent.com/Ryandran/mathematics-of-controlled-ignorance/main/"
def read_text(rel):
    p_ = os.path.join("..", rel)
    if os.path.exists(p_): return open(p_, encoding="utf-8").read()
    return urllib.request.urlopen(RAW + rel).read().decode("utf-8")
nb_files = sorted(f_ for f_ in glob.glob("MCI-0*.ipynb") if int(f_[4:7]) <= 47)
if not nb_files:
    nb_files = sorted(set(re.findall(r"research-notebooks/(MCI-0\d\d_[^)]+?\.ipynb)", read_text("research-notebooks/README.md"))))
    nb_files = [f_ for f_ in nb_files if int(f_[4:7]) <= 47]
cited = {}
for f_ in nb_files:
    js = json.loads(open(f_, encoding="utf-8").read()) if os.path.exists(f_) else json.loads(read_text("research-notebooks/" + f_))
    for c_ in js["cells"]:
        src = "".join(c_["source"]) if isinstance(c_["source"], list) else c_["source"]
        if c_["cell_type"] == "markdown" and src.lstrip().startswith("## 10. References"):
            for line in src.splitlines():
                if not line.startswith("- ") or "through MCI-048" in line or "MCI-048's screened" in line: continue
                m_ = re.match(r"- ([A-Z][A-Za-zÀ-ž’'\- ]+?)[,(].*?\((\d{4})", line)
                if m_: cited.setdefault((m_.group(1).strip(), m_.group(2)), set()).add(f_[:7])
screened = {(re.split(r"[ ,&]", a_)[0], re.search(r"\d{4}", a_).group()) for a_, b_ in refs}
in_screen = {k_ for k_ in cited if any(k_[0].startswith(s_) and k_[1] == y_ for s_, y_ in screened)}
print("research notebooks parsed:", len(nb_files), "| distinct cited works (first author, year):", len(cited), "| of which among MCI-048's 18:", len(in_screen), f"({100*len(in_screen)/max(len(cited), 1):.1f}%)")
TCt = pd.DataFrame([dict(first_author=k_[0], year=k_[1], cited_in=len(v_), in_MCI048=k_ in in_screen) for k_, v_ in cited.items()]).sort_values(["cited_in", "year"], ascending=[False, True])
print("\nTable C — most-cited works in the research notebooks"); print(TCt.head(25).to_string(index=False))
'''),
M(r"""
### 4.4 Part D — labels vs recorded evidence (H3)
Claims (`claims/claim_registry.csv`) and negative results (`negative_results/NR-*.md`) are mapped to stages and aggregated over MCI-048's 13 groups.
"""),
C(r'''
cr = pd.read_csv(io.StringIO(read_text("claims/claim_registry.csv"))); cr["stage"] = cr.evidence.str.extract(r"MCI-(\d{3})")[0].astype(float)
nr_stage = {}
for k_ in range(1, 200):
    rel = f"negative_results/NR-{k_:03d}.md"
    try: s_ = read_text(rel)
    except Exception: break
    ev = re.search(r"Evidence:\*\*.*?MCI-(\d{3})", s_, flags=re.S) or re.search(r"MCI-(\d{3})", s_)
    nr_stage[f"NR-{k_:03d}"] = int(ev.group(1)) if ev else None
rowsD = []
for span, claim, prior, status, limit in rows:
    a_, *b_ = span.split("–"); lo, hi = int(a_), int(b_[0]) if b_ else int(a_)
    sub = cr[(cr.stage >= lo) & (cr.stage <= hi)]; nrs = [k_ for k_, v_ in nr_stage.items() if v_ is not None and lo <= v_ <= hi]
    rowsD.append(dict(stages=span, MCI048_label=status, claims=len(sub), computationally_tested=int((sub.status == "Computationally Tested").sum()), analytically_verified=int(sub.status.str.startswith("Analytically").sum()),
                      negative_results=len(nrs), NR_ids=",".join(nrs)))
TD = pd.DataFrame(rowsD)
print("Table D — MCI-048 labels vs recorded claims and negative results (repository state at build time)"); print(TD.drop(columns="NR_ids").to_string(index=False))
print("\nnegative-result records mapped:", sum(v_ is not None for v_ in nr_stage.values()), "of", len(nr_stage))
print("groups labelled 'Reproduction' with ≥ 1 negative result:", int(((TD.MCI048_label == "Reproduction") & (TD.negative_results > 0)).sum()), "of", int((TD.MCI048_label == "Reproduction").sum()))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(TB.status.value_counts().to_string()); print(); print(TD.drop(columns="NR_ids").to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original charts (re-drawn)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 3.4)); ax[0].barh(list(counts), list(counts.values())); ax[0].set(xlabel="number of stages", title="Working audit labels (MCI-048)")
yrs = [int(a_.split("(")[-1][:4]) for a_, b_ in refs]; ax[1].hist(yrs, bins=[1930, 1950, 1970, 1990, 2010, 2030]); ax[1].set(xlabel="publication / preprint year", ylabel="screened works", title="Targeted literature set")
fig.suptitle("Fig. 1 — MCI-048 as originally executed"); savefig("MCI-048_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Verification status (H1)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4.6)); cm = {"OK": "#55A868", "MISATTRIBUTED": "#C44E52", "WEAK SOURCE": "#DD8452", "SUPERSEDED": "#8172B3"}
ax.barh(TB.reference, 1, color=[cm[s_] for s_ in TB.status]); ax.invert_yaxis(); ax.set(xticks=[], title="18 screened references, verified 2026-12-01")
for s_, c_ in cm.items(): ax.bar(0, 0, color=c_, label=s_)
ax.legend(fontsize=8, loc="lower right"); plt.yticks(fontsize=8); savefig("MCI-048_fig2_verification")
'''),
interp("F2", I),
M("### Figure 3 — Coverage (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2)); ax[0].pie([len(in_screen), len(cited) - len(in_screen)], labels=["in MCI-048's 18", "cited elsewhere only"], autopct="%1.0f%%", colors=["#55A868", "#DDDDDD"]); ax[0].set(title=f"{len(cited)} distinct works cited in the research notebooks")
top = TCt.head(15); ax[1].barh([f"{a_} ({y_})" for a_, y_ in zip(top.first_author, top.year)], top.cited_in, color=["#55A868" if v_ else "#C44E52" for v_ in top.in_MCI048]); ax[1].invert_yaxis(); ax[1].set(xlabel="research notebooks citing", title="Most-cited works (green: in MCI-048)"); plt.yticks(fontsize=8)
fig.suptitle("Fig. 3 — The screened list covers little of the prior art the programme relies on"); savefig("MCI-048_fig3_coverage")
'''),
interp("F3", I),
M("### Figure 4 — Labels vs evidence (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(12, 4.2)); xx_ = np.arange(len(TD)); cl = {"Reproduction": "#4C72B0", "Integration": "#DD8452", "Potential integration": "#55A868"}
ax.bar(xx_, TD.negative_results, color=[cl[s_] for s_ in TD.MCI048_label]); ax.set_xticks(xx_, TD.stages, rotation=30, fontsize=8); ax.set(ylabel="negative results recorded", title="Negative results per MCI-048 group (colour: MCI-048 label)")
for s_, c_ in cl.items(): ax.bar(0, 0, color=c_, label=s_)
ax.legend(fontsize=8); savefig("MCI-048_fig4_labels")
'''),
interp("F4", I),
M("## 7. Counterexamples\nAdded: (i) a reference whose DOI belongs to a different paper; (ii) groups labelled 'Reproduction' (known results) that nevertheless contain rejected hypotheses — a reader of the label alone would not learn this."),
C(r'''
print("(i) ", TB[TB.status == "MISATTRIBUTED"].iloc[0].to_dict()["verified record / correction"])
print("(ii)", TD[(TD.MCI048_label == "Reproduction") & (TD.negative_results > 0)][["stages", "negative_results", "NR_ids"]].to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file matched every printed value exactly (the cell prints no version line). Part A reproduces it here.

**Strengths of the original.**
- An honest framing: a targeted audit, not a systematic review, with no novelty claimed.
- Explicit limits for each group.
- A hash manifest of the audited files.

**Findings.**
1. One misattributed reference, one weak source and one superseded preprint among 18 (Part B).
2. Low coverage of the prior art the programme's own audits rely on (Part C).
3. The novelty labels say nothing about evidential outcome, and every group contains rejected hypotheses (Part D). Most negative results were recorded *after* MCI-048 was written, so this is a limitation of the label scheme, not an error in MCI-048.
4. *Text-only audit statement* about MCI-047. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Verification uses external records; coverage and labels use repository records, not judgement |
| Standard baseline | The programme's own claim registry and negative-result records |
| Misses and false discoveries | Misattributions and unlabelled negative results counted |
| Uncertainty, seeds, saved figures | No randomness; parsing heuristics stated; figures saved |

**Limitations.**
- Web verification is a recorded observation, not executable code.
- Reference parsing matches surname and year, so it can miss or merge works.
- Coverage is measured against what the research notebooks cite, which is itself incomplete.
"""),
interp("CONC", I),
M(r"""
## 10. References

The 18 works verified in Part B, with corrected entries:
- Atkinson, A. C., & Cox, D. R. (1974). Planning experiments for discriminating between models. *JRSS B, 36*(3), 321–334. https://doi.org/10.1111/j.2517-6161.1974.tb01010.x
- Atkinson, A. C., & Fedorov, V. V. (1975). The design of experiments for discriminating between two rival models. *Biometrika, 62*(1), 57–70.
- Firestein, S. (2012). *Ignorance: How it drives science.* Oxford University Press. ISBN 978-0199828074.
- Hinrichs, A., Novak, E., Ullrich, M., & Woźniakowski, H. (2014). The curse of dimensionality for numerical integration of smooth functions. *Mathematics of Computation, 83*, 2853–2863. (arXiv:1211.0871)

The remaining 14 entries are as listed in MCI-048 (verified OK; full records in Table B).

**MCI records.** Audit: `quarantine/MCI-048/AUDIT.md` · Decisions D-011, D-012 · Data: `claims/claim_registry.csv`, `negative_results/`.
"""),
]
