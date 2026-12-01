from common import *
import nbformat as _nbf, os as _os
_O = [c.source for c in _nbf.read(_os.path.join(_os.path.dirname(__file__), "orig_050.ipynb"), 4).cells if c.cell_type == "code"]
_A1 = _O[0].replace("plt.tight_layout();plt.show()", "plt.close(fig)")
_A2 = _O[1].replace("plt.tight_layout();plt.show()", "plt.close(fig)")

def cells(I):
    return [
identity("MCI-050", "Final Scientific Synthesis", "MCI-050_Final_Scientific_Synthesis.ipynb",
         "What does the 50-stage MCI programme actually establish once every stage has been audited, and what is the evidential basis for the three foundational papers?",
         {"pillar": "Programme synthesis (all pillars)",
          "provenance": "Stage 50 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it against the full audit record (claims registry, negative results, quarantine audits of MCI-001 to MCI-049), and re-tests its design recommendations."}),
M(r"""
## 1. Background and hypotheses

MCI-050 closes the 50-stage exploration with a written synthesis and two code cells.

**Content.**
- A hash manifest of MCI-001 to MCI-049.
- A recomputation of MCI-049's coupled design across thresholds τ:
  - τ = 0.30 costs 80 observations (8 × 10);
  - τ = 0.15 costs 720;
  - τ = 0.5 costs 15.
- A logical implication: if U₀ < τ, the miss constraint is redundant when δ ≥ γ.
- A list of 13 preserved negative results.
- Publication gates for Papers I–III.
- Five open problems.

**Conclusions of MCI-050.**
- The universal discovery principle has *not* been established.
- The strongest outcome is a conditional framework for quantifying, reducing and registering ignorance.
- No novel theorem is verified.

Since MCI-050 was written, every stage has been audited: 153 registered claims and 52 negative-result records. This notebook checks MCI-050's synthesis against that record and re-tests its design table.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Completeness of the preserved negative results.* MCI-050's list covers the programme's recorded negative results, and its statements agree with the stage audits. | Test |
| **H2** | *Evidential status.* No registered claim of the programme reaches the status "Potential Original Contribution" or "Independently Replicated". The evidence is computational and analytical, on synthetic data, and supports the papers only as conditional, integrative contributions. | Test |
| **H3** | *Price of unknown noise in the design table.* Replacing known σ by studentised quantiles (MCI-049, Part B) raises the minimum cost of MCI-050's designs, most strongly for loose thresholds where few replicates per site are used. | Test |
"""),
M(r"""
## 2. Method

### 2.1 Original (established)
MCI-050's coupled design uses the Gaussian max-quantile $q_t(n)$, the certificate $U = T + q_\gamma s + L/(2n)$ and the miss bound of MCI-049. It enumerates (n, m) ≤ 100.

### 2.2 Programme record (H1–H2)
- *Claims:* the claim registry (`claims/claim_registry.csv`, 153 claims), with status following the MCI classification, is mapped to stages.
- *Negative results:* the negative-result records (`negative_results/NR-*.md`, 52) are mapped to stages.
- *Papers:* stages are assigned to papers by topic:
  - **Paper I (quantifying ignorance):** 007–009, 011, 014, 016–018, 020, 022, 037, 041–044, 049;
  - **Paper II (reducing ignorance):** 010, 012, 015, 019, 021, 023, 024, 038–040, 045, 047;
  - **Paper III (expanding knowledge):** 001–006, 013, 025–036, 046;
  - **Programme:** 048 and 050.
- *Comparison:* MCI-050's 13 negative-result items are compared stage by stage with the record.

### 2.3 Studentised design cost (H3)
With m ≥ 2 replicates and pooled $\hat\sigma$ ($\nu = n(m-1)$ degrees of freedom), the studentised max-modulus quantile solves
$$\int_0^\infty \big(2\Phi(\tilde q\,u) - 1\big)^n f_{S}(u)\,du = 1 - t, \qquad S = \sqrt{\chi^2_\nu/\nu},$$
which is computed here by numerical quadrature and checked against the Monte Carlo values of MCI-049. The *planning* bound $\tilde U_0 = (\tilde q_\alpha + \tilde q_\gamma)\,\sigma/\sqrt m + L/(2n)$ is evaluated at $\hat\sigma = \sigma$, and for each τ the cheapest (n, m) with $\tilde U_0 < \tau$ is found. This is a planning value: the realised certificate varies with $\hat\sigma$.

*Status: §2.1 established (MCI-049); §2.2 bookkeeping over the audit record; §2.3 standard numerical integration.*
"""),
M("## 3. Conceptual illustration\nThe programme's evidence funnel: 50 stages → 153 registered claims → status classes; 52 rejected hypotheses preserved alongside."),
C(SETUP),
C(r'''
import scipy, json, re, glob, io, urllib.request
from scipy.stats import norm, chi
from scipy.optimize import brentq
print("SciPy", scipy.__version__)
RAW = "https://raw.githubusercontent.com/Ryandran/mathematics-of-controlled-ignorance/main/"
def read_text(rel):
    p_ = os.path.join("..", rel)
    if os.path.exists(p_): return open(p_, encoding="utf-8").read()
    return urllib.request.urlopen(RAW + rel).read().decode("utf-8")
cr = pd.read_csv(io.StringIO(read_text("claims/claim_registry.csv"))); cr["stage"] = cr.evidence.str.extract(r"MCI-(\d{3})")[0].astype(float)
nr_stage, nr_title = {}, {}
for k_ in range(1, 500):
    try: s_ = read_text(f"negative_results/NR-{k_:03d}.md")
    except Exception: break
    ev = re.search(r"Evidence:\*\*.*?MCI-(\d{3})", s_, flags=re.S) or re.search(r"MCI-(\d{3})", s_) or re.search(r"Stage (\d+)", s_)
    nr_stage[f"NR-{k_:03d}"] = int(ev.group(1)) if ev else None; nr_title[f"NR-{k_:03d}"] = s_.splitlines()[0].lstrip("# ")
fig, ax = plt.subplots(figsize=(11, 3)); ax.axis("off")
for x0, t_, c_ in [(.02, "50 stages\n(MCI-001…050)", "#4C72B0"), (.27, f"{len(cr)} registered claims", "#55A868"), (.52, "status classes\n(tested, verified, rejected…)", "#DD8452"), (.77, f"{len(nr_stage)} negative results\npreserved", "#C44E52")]:
    ax.add_patch(plt.Rectangle((x0, .2), .21, .6, color=c_, alpha=.25)); ax.text(x0 + .105, .5, t_, ha="center", va="center", fontsize=10)
ax.set(xlim=(0, 1), ylim=(0, 1), title="The programme's evidence record"); savefig("MCI-050_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-050 cells (H0)
Both code cells copied verbatim (the original's `plt.show()` calls replaced by `plt.close(fig)`; the charts are redrawn in Figure 1).
"""),
C(_A1),
C(_A2),
M(r"""
### 4.2 Part B — MCI-050's negative results vs the audit record (H1)
Each of MCI-050's 13 negative-result items is matched to the stage(s) it names, and the recorded negative results for those stages are listed. Reported:
- the record's negative results per stage that MCI-050 does not mention;
- the items whose wording the stage audits have since qualified.
"""),
C(r'''
items050 = {"005": "adaptive representation can lose to fixed dictionary", "006": "stable proxy does not establish causality", "009": "predictive dimension is not physical dimension",
            "016-018": "shared noise, bias and null spaces defeat collective observation", "022": "PCA may discard the anomaly direction", "025-036": "transfer, equivalence and compression depend on structure",
            "039": "no extra adaptivity gain for first-hit binary search without clues", "040": "robust optimisation within a class can fail outside it", "041": "simultaneous certificate did not meet its 48% threshold",
            "044": "sample-derived regularity is not a valid uniform cap", "045": "cost-naive greedy can have unbounded ratio", "046": "unknown sine rejected but not generated; validation uncalibrated", "047": "OOD oracle and separable tasks limit interpretation"}
covered = set()
for k_ in items050:
    a_, *b_ = k_.split("-"); covered |= set(range(int(a_), int(b_[0]) + 1 if b_ else int(a_) + 1))
covered.add(49)
nr_df = pd.DataFrame([dict(NR=k_, stage=v_, title=nr_title[k_]) for k_, v_ in nr_stage.items()])
missing = nr_df[~nr_df.stage.isin(covered)]
print("negative-result records:", len(nr_df), "| stages with records:", nr_df.stage.nunique(), "| stages named in MCI-050's list:", len(covered))
print("records at stages MCI-050 does not mention:", len(missing))
print(missing.to_string(index=False))
qualified = pd.DataFrame([
    dict(stage="039", MCI050="no extra adaptivity gain without clues", audit="NR-042: adaptivity is valuable across repeated searches (Thompson) and with directional feedback; the no-gain result is specific to a single search with hit/miss feedback"),
    dict(stage="041", MCI050="certificate did not meet its 48% threshold", audit="NR-044: the failure is an artefact of an unnecessary Bonferroni adjustment; an intersection-union test certifies the same policy with probability 0.94"),
    dict(stage="046", MCI050="unknown sine rejected but not generated", audit="NR-049: near-library mechanisms are falsely accepted at 73–91%; the far OOD case was the favourable one"),
    dict(stage="047", MCI050="OOD oracle and separable tasks limit interpretation", audit="NR-050: the objective is exactly separable (20,000/20,000 weights) — it makes no joint decision")])
print("\nItems whose wording the stage audits have since qualified:"); print(qualified.to_string(index=False))
'''),
M(r"""
### 4.3 Part C — evidential status of the programme (H2)
The claim registry is aggregated by status and by paper (§2.2). Exact counts, with no randomness.
"""),
C(r'''
paper = {**{s_: "Paper III" for s_ in [1, 2, 3, 4, 5, 6, 13, 46] + list(range(25, 37))}, **{s_: "Paper I" for s_ in [7, 8, 9, 11, 14, 16, 17, 18, 20, 22, 37, 41, 42, 43, 44, 49]},
         **{s_: "Paper II" for s_ in [10, 12, 15, 19, 21, 23, 24, 38, 39, 40, 45, 47]}, 48: "Programme", 50: "Programme"}
assert sorted(paper) == list(range(1, 51)) or sorted(paper) == [s_ for s_ in range(1, 51) if s_ != 50] + [50]
def norm_status(s_):
    s_ = str(s_)
    for key in ["Rejected", "Computationally Tested", "Analytically Verified", "Established", "Exploratory", "Proposed", "Conjecture", "Open Problem", "Original", "Replicated"]:
        if key.lower() in s_.lower(): return {"Conjecture": "Mathematical Conjecture", "Exploratory": "Exploratory Idea", "Proposed": "Proposed Hypothesis", "Established": "Established Knowledge", "Original": "Potential Original Contribution", "Replicated": "Independently Replicated"}.get(key, key)
    return s_
cr["status_n"] = cr.status.map(norm_status); cr["paper"] = cr.stage.map(lambda v: paper.get(int(v), "unassigned") if v == v else "unassigned")
TC = pd.crosstab(cr.paper, cr.status_n, margins=True)
print("Table C1 — registered claims by paper and status"); print(TC.to_string())
nr_df["paper"] = nr_df.stage.map(lambda v: paper.get(int(v), "unassigned") if v == v else "unassigned")
print("\nTable C2 — negative results by paper"); print(nr_df.paper.value_counts().to_string())
print("\nclaims with status 'Potential Original Contribution':", int((cr.status_n == "Potential Original Contribution").sum()), "| 'Independently Replicated':", int((cr.status_n == "Independently Replicated").sum()))
'''),
M(r"""
### 4.4 Part D — price of unknown noise in the design table (H3)
The studentised quantiles are computed by quadrature (§2.3) and checked against MCI-049's Monte Carlo values for n = 8. For τ ∈ {0.15, 0.2, 0.25, 0.3, 0.4, 0.5} the cheapest (n, m), with m ≥ 2 and planning bound $\tilde U_0 < \tau$, is found over n ≤ 60 and m ≤ 100, and compared with the known-σ optimum (where m = 1 is allowed, as in the original).
"""),
C(r'''
def stud_q(t_, n_, nu, grid=6000):
    u = np.linspace(1e-6, chi.ppf(1 - 1e-12, nu)/np.sqrt(nu), grid); w = chi.pdf(u*np.sqrt(nu), nu)*np.sqrt(nu); w /= np.trapezoid(w, u)
    F = lambda qq: np.trapezoid((2*norm.cdf(qq*u) - 1)**n_*w, u) - (1 - t_)
    return brentq(F, .5, 60)
print("check vs MCI-049 Monte Carlo (n = 8): ", {m_: round(stud_q(.05, 8, 8*(m_ - 1)), 3) for m_ in [2, 3, 5, 10]}, " (MC: 3.527, 3.098, 2.908, 2.801)")
Lc, sg, al, ga = 2., .1, .05, .05
known = {}; stud = {}
for n_ in range(1, 61):
    qk = norm.ppf((1 + (1 - al)**(1/n_))/2)
    for m_ in range(1, 101):
        known[(n_, m_)] = 2*qk*sg/np.sqrt(m_) + Lc/(2*n_)
    for m_ in range(2, 101):
        qs = stud_q(al, n_, n_*(m_ - 1)); stud[(n_, m_)] = 2*qs*sg/np.sqrt(m_) + Lc/(2*n_)
rowsD = []
for tau_ in [.15, .2, .25, .3, .4, .5]:
    kb = min(((n_*m_, n_, m_) for (n_, m_), u_ in known.items() if u_ < tau_), default=None); sb = min(((n_*m_, n_, m_) for (n_, m_), u_ in stud.items() if u_ < tau_), default=None)
    rowsD.append(dict(tau=tau_, known_cost=kb[0], known_nm=f"{kb[1]}×{kb[2]}", studentised_cost=sb[0] if sb else np.nan, studentised_nm=f"{sb[1]}×{sb[2]}" if sb else "—", extra_cost_pct=100*(sb[0]/kb[0] - 1) if sb else np.nan))
TD = pd.DataFrame(rowsD)
print("\nTable D — cheapest design for U0 < τ (L = 2, σ = 0.1, α = γ = 0.05; planning values at σ̂ = σ)"); print(TD.round({"extra_cost_pct": 1}).to_string(index=False))
'''),
M("## 5. Results tables\nTables B–D are printed above. Summary:"),
C(r'''
print(TC.to_string()); print(); print(TD.round({"extra_cost_pct": 1}).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original charts (re-drawn)"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
ax[0].bar([r_["stage"] for r_ in manifest], [r_["images"] for r_ in manifest]); ax[0].set(xlabel="source stage", ylabel="stored PNG outputs", title="Archive inventory")
ax[1].plot([r_[0] for r_ in out], [r_[3] for r_ in out], "o-"); ax[1].set(xlabel="amplitude threshold τ", ylabel="minimum cost", yscale="log", title="Joint certificate cost (known σ)")
B_ = np.array([32, 64, 80, 128, 256, 512]); ax[2].plot(B_, [U0[C <= b_].min() for b_ in B_], "o-"); ax[2].axhline(.3, ls="--", color="k"); ax[2].set(xlabel="budget", ylabel="best no-alarm bound", title="Precision vs budget")
fig.suptitle("Fig. 1 — MCI-050 as originally executed"); savefig("MCI-050_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Negative results: MCI-050's list vs the audit record (H1)"),
C(r'''
cnt = nr_df.groupby("stage").size().reindex(range(1, 51), fill_value=0); fig, ax = plt.subplots(figsize=(13, 3.8))
ax.bar(cnt.index, cnt.values, color=["#55A868" if s_ in covered else "#C44E52" for s_ in cnt.index]); ax.set(xlabel="stage", ylabel="negative-result records", title="Green: stage named in MCI-050's list; red: not named")
savefig("MCI-050_fig2_negative")
'''),
interp("F2", I),
M("### Figure 3 — Evidential status by paper (H2)"),
C(r'''
st = TC.drop(index="All", columns="All"); st = st.loc[[p_ for p_ in ["Paper I", "Paper II", "Paper III", "Programme"] if p_ in st.index]]
fig, ax = plt.subplots(figsize=(12, 4.2)); bottom = np.zeros(len(st)); cols = plt.cm.tab10(np.arange(st.shape[1]))
for j_, c_ in enumerate(st.columns): ax.bar(st.index, st[c_], bottom=bottom, color=cols[j_], label=c_); bottom += st[c_].values
nrp = nr_df.paper.value_counts(); ax.plot(st.index, [nrp.get(p_, 0) for p_ in st.index], "kD", ms=8, label="negative results")
ax.set(ylabel="registered claims"); ax.legend(fontsize=7, ncol=2); savefig("MCI-050_fig3_status")
'''),
interp("F3", I),
M("### Figure 4 — Price of unknown noise (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(TD.tau, TD.known_cost, "o-", label="known σ (original)"); ax.plot(TD.tau, TD.studentised_cost, "s-", label="studentised (σ estimated)")
for t_, k_, s_ in zip(TD.tau, TD.known_nm, TD.studentised_nm): ax.annotate(f"{k_} → {s_}", (t_, TD.studentised_cost[TD.tau == t_].iloc[0]), fontsize=7, xytext=(4, 6), textcoords="offset points")
ax.set(xlabel="amplitude threshold τ", ylabel="minimum observations", yscale="log"); ax.legend(fontsize=8)
fig.suptitle("Fig. 4 — Not knowing σ costs most for loose thresholds"); savefig("MCI-050_fig4_price")
'''),
interp("F4", I),
M("## 7. Counterexamples\nMCI-050's own logical implication (U₀ < τ ⇒ miss ≤ γ) holds on the full grid (its assertion passes). Added: (i) a preserved negative result whose wording the stage audit overturned (MCI-041); (ii) a design recommendation whose cost rises by a third once σ must be estimated (τ = 0.5: 5 × 3 → 4 × 5)."),
C(r'''
print("(i) ", qualified[qualified.stage == "041"].iloc[0].audit)
r_ = TD[TD.tau == .5].iloc[0]; print("(ii) τ = 0.5: known σ", r_.known_nm, "=", int(r_.known_cost), "obs; studentised", r_.studentised_nm, "=", int(r_.studentised_cost), "obs")
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** Both cells reproduce exactly (version line excepted).

**Strengths of the original.**
- An honest headline (no universal principle, no verified novel theorem).
- A correct logical implication.
- Explicit publication gates and open problems.
- A manifesto that matches the programme's integrity rules.

**Findings.**
1. *Incomplete list:* the preserved negative results cover only part of the record, and four items have been qualified or overturned by the stage audits.
2. *No originality claim:* none of the 153 registered claims reaches "Potential Original Contribution" or "Independently Replicated" (Part C).
3. *Unknown σ:* the design table changes once σ must be estimated (Part D).
4. *Text-only audit statement:* the printed line "MCI-049 current audit: stream equality = True …" is hard-coded in the code. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Record-based counts; design costs from declared formulas |
| Standard baseline | Known-σ design (original) vs studentised design |
| Misses and false discoveries | Negative results counted per stage and paper |
| Uncertainty, seeds, saved figures | Deterministic (quadrature checked against MC); figures saved |

**Limitations.**
- The paper assignment is a topical judgement.
- Claim counts weight stages by how many claims were registered, not by importance.
- The studentised design uses planning values at σ̂ = σ.
"""),
interp("CONC", I),
M(r"""
## 10. References

The verified references of the programme are collected in the stage notebooks (MCI-001 to MCI-049) and in MCI-048 (with corrections). Key ones for the synthesis:
- Berger, R. L. (1982). *Technometrics, 24*(4), 295–300 (intersection–union tests).
- Clopper, C. J., & Pearson, E. S. (1934). *Biometrika, 26*(4), 404–413.
- Gonzalez, T. F. (1985). *Theoretical Computer Science, 38*, 293–306.
- Hochbaum, D. S., & Shmoys, D. B. (1986). *Journal of the ACM, 33*(3), 533–550.
- McShane, E. J. (1934). *Bull. Amer. Math. Soc., 40*(12), 837–842.
- Micchelli, C. A., Rivlin, T. J., & Winograd, S. (1976). *Numer. Math., 26*, 191–200.
- Novak, E., & Woźniakowski, H. (2008). *Tractability of multivariate problems, Vol. I.* EMS.

**MCI records.** Audit: `quarantine/MCI-050/AUDIT.md` · Programme synthesis report and papers: `synthesis/`.
"""),
]
