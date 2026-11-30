from common import *

def cells(I):
    return [
identity("MCI-005", "Adaptive Representation Expansion", "MCI-005_Adaptive_Representation_Expansion.ipynb",
         "Can a model expand its own representation, by building new candidate terms from what it has already found, to capture structure missing from its initial dictionary?",
         {"pillar": "III — Expanding knowledge (growing the hypothesis space)",
          "provenance": "Stage 5 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-004 showed that a search can only find what its dictionary contains. Pillar III asks the next question: can a model **expand** its dictionary when the current one is not enough?

MCI-005 tested one simple expansion rule. First select one base term, the *parent*. Then generate new candidates as products of that parent with each base function, and add at most one of them. It was compared with a *fixed* expansion: six predetermined extra terms. Both scored 12 candidates and used a validation test to accept each term.

The original design was careful and honest. It included a case built to favour the fixed list (`fixed_advantage`) and a case outside both grammars. Its results show each method winning exactly where the truth lies in its own candidate set. An audit (§8) asks what that does and does not show:
- The adaptive rule is an instance of the established **heredity** (or marginality) principle for interactions (Bien, Taylor & Tibshirani, 2013).
- There is no standard baseline that searches a full second-order dictionary.
- There is no test in which the truth is not chosen by the designer.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | When the truth is drawn at random from a broad family of plausible terms (not chosen to favour either method), adaptive expansion predicts better on average than the fixed list. | Main test |
| **H2** | A standard search over the full second-order dictionary with BIC (training data only) predicts at least as well as adaptive expansion, at a higher evaluation cost. | Cost–accuracy test |
| **H3** | Adaptive expansion fails when the interaction's parent is not the dominant main effect. | Counterexample test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Setting
$x\sim U[-2,2]$; 128 training, 128 validation and 512 test points. Base dictionary $\mathcal B = \{x, \sin x, \cos x, \sin 2x, \cos 2x, \sin 3x\}$. True laws are $y = f(x) + \varepsilon$ with $\varepsilon\sim N(0,\sigma^2)$.

### 2.2 Exact gain of a new term
With current design $A$, residual $r = (I-P_A)y$ and candidate $g$, let $w = (I-P_A)g$. Adding $g$ lowers the training SSE by $\Delta = (r^\top w)^2/(w^\top w)$ when $w\neq 0$. This is the same identity as in MCI-004, verified numerically at every step.

### 2.3 Three expansion grammars
| Grammar | Second-stage candidates after parent $b_i$ is selected | Count |
|---|---|---|
| Fixed (original) | $\{x^2, x^3, \sin 4x, \cos 4x, \sin 5x, \cos 5x\}$ | 6 |
| Adaptive (original) | $\{b_i\cdot b_k : k = 1,\dots,6\}$ | 6 |
| Full second order (baseline) | all $b_i b_k$ with $i\le k$ (21) plus the 6 fixed terms, without duplicates | 26 |

The adaptive grammar allows an interaction only if one of its factors is already in the model. This is the **weak heredity** principle, known in statistics under the names heredity, marginality and hierarchical well-formulation (Bien, Taylor & Tibshirani, 2013).

### 2.4 When must adaptive expansion fail? (H3)
Adaptive expansion can reach $b_j b_k$ only if $b_j$ or $b_k$ is selected first. The first selection maximises $\Delta$, i.e. the squared correlation of the base term with $y$. If the dominant main effect is a third function $b_m$ ($m\neq j,k$), the parent is $b_m$ and the interaction is **unreachable**, whatever the noise level. Example: $y = 1.5\cos x + 0.8\,\sin x\cos 2x$.

### 2.5 Expected average performance (H1)
Let $\pi$ be a distribution over possible true terms. A grammar $\mathcal G$ can only recover terms in $\mathcal G$. Its expected recovery is at most $\pi(\mathcal G)$, the prior probability that the truth lies in its candidate set. **Which grammar is better on average therefore depends on $\pi$, not on the grammar alone.** In MCI-005's designed cases, $\pi$ was chosen by the experimenter. Here we use a neutral $\pi$: one extra term drawn uniformly from the 21 base products, the 6 fixed terms and one term outside every grammar ($\sin 11x$).

*Status: §2.2 is exact; §2.3 restates an established principle; §2.4–2.5 are elementary arguments tested below.*
"""),
M("## 3. Conceptual illustration\nLeft: which second-stage candidates each grammar can propose, assuming the parent is $x$. Right: the hidden interaction $x\\sin 2x$ and the best approximation that the fixed list can offer."),
C(SETUP),
C(r'''
from scipy.stats import t as tdist
import scipy; print("SciPy", scipy.__version__)
BN = ["x", "sin x", "cos x", "sin 2x", "cos 2x", "sin 3x"]; FN = ["x^2", "x^3", "sin 4x", "cos 4x", "sin 5x", "cos 5x"]
def base(x): return np.column_stack([x, np.sin(x), np.cos(x), np.sin(2*x), np.cos(2*x), np.sin(3*x)])
def fixed(x): return np.column_stack([x*x, x**3, np.sin(4*x), np.cos(4*x), np.sin(5*x), np.cos(5*x)])
def pname(i, k):
    i, k = min(i, k), max(i, k); return "x^2" if (i, k) == (0, 0) else f"{BN[i]}·{BN[k]}"
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
M_ = np.zeros((6, 6)); M_[np.triu_indices(6)] = 1; M_[0, :] = 2
im = ax[0].imshow(M_, cmap=matplotlib.colors.ListedColormap(["white", "#BBD3EA", "#C44E52"]))
ax[0].set_xticks(range(6), BN, rotation=40); ax[0].set_yticks(range(6), BN); ax[0].grid(False)
ax[0].set_title("Products b_i·b_k: red = adaptive (parent x), blue = full 2nd order", fontsize=9)
g = np.linspace(-2, 2, 801); target = 0.8*g*np.sin(2*g); D = np.column_stack([np.ones_like(g), g, fixed(g)])
approx = D@np.linalg.lstsq(D, target, rcond=None)[0]
ax[1].plot(g, target, label="hidden interaction 0.8·x·sin 2x"); ax[1].plot(g, approx, "--", label=f"best fit from {{1, x}} + fixed list (RMS gap {np.sqrt(np.mean((target - approx)**2)):.3f})")
ax[1].legend(fontsize=8); ax[1].set_xlabel("x"); ax[1].set_title("What the fixed list cannot express")
savefig("MCI-005_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-005 experiment (H0)
Code copied from the original (seed 5): 5 cases × 3 noise levels × 150 repetitions; one base term then one extra, each accepted by a one-sided paired $t$ test on validation data.
"""),
C(r'''
rng = np.random.default_rng(5); N = 150
def fit(A, y): return np.linalg.lstsq(A, y, rcond=None)[0]
def select(A, y, B):                                           # verbatim from MCI-005
    r = y - A@fit(A, y); W = B - A@np.linalg.lstsq(A, B, rcond=None)[0]; norm = (W*W).sum(0)
    gain = np.divide((r@W)**2, norm, out=np.zeros_like(norm), where=norm > 1e-12); j = int(np.argmax(gain)); C_ = np.column_stack([A, B[:, j]])
    assert np.isclose(r@r - np.sum((y - C_@fit(C_, y))**2), gain[j], atol=1e-7)
    return j
def accept(y, p0, p1):
    d = (y - p0)**2 - (y - p1)**2
    return d.mean() > tdist.ppf(.975, len(d) - 1)*d.std(ddof=1)/np.sqrt(len(d))
cases = ['null', 'base_only', 'interaction', 'fixed_advantage', 'outside_grammar']
def truth(x, k): return [0*x, 1.5*x, 1.5*x + .8*x*np.sin(2*x), 1.5*x + .8*np.sin(5*x), 1.5*x + .8*np.sin(11*x)][k]
rows = []
for k, case in enumerate(cases):
    for sigma in [.1, .5, 1.]:
        for trial in range(N):
            x, z, w = [rng.uniform(-2, 2, n) for n in (128, 128, 512)]
            y = truth(x, k) + rng.normal(0, sigma, len(x)); v = truth(z, k) + rng.normal(0, sigma, len(z)); actual = truth(w, k)
            B = [base(q) for q in (x, z, w)]; O = [np.ones((len(q), 1)) for q in (x, z, w)]
            i = select(O[0], y, B[0]); A = [np.column_stack([o, b[:, i]]) for o, b in zip(O, B)]
            b0 = fit(O[0], y); b1 = fit(A[0], y); first = accept(v, O[1]@b0, A[1]@b1)
            for mode in ['fixed', 'adaptive']:
                E = [fixed(q) for q in (x, z, w)] if mode == 'fixed' else [b*b[:, i, None] for b in B]
                j = select(A[0], y, E[0]); C_ = [np.column_stack([a, e[:, j]]) for a, e in zip(A, E)]
                b2 = fit(C_[0], y); second = first and accept(v, A[1]@b1, C_[1]@b2)
                pred = C_[2]@b2 if second else A[2]@b1 if first else O[2]@b0
                recovery = (k == 2 and mode == 'adaptive' and i == 0 and j == 3 and second) or (k == 3 and mode == 'fixed' and i == 0 and j == 4 and second)
                rows.append((case, sigma, trial, mode, np.mean((actual - pred)**2), first, second, recovery))
dfA = pd.DataFrame(rows, columns=['case', 'noise', 'trial', 'method', 'mse', 'first', 'second', 'recovery'])
tabA = dfA.groupby(['case', 'noise', 'method']).agg(mse=('mse', 'mean'), second_accepted=('second', 'mean'), recovery=('recovery', 'mean'))
print("Table A — Original experiment reproduced"); print(tabA.round(4).to_string())
'''),
M(r"""
### 4.2 Part B — corrected experiment with baselines and a neutral truth distribution (H1–H3)
Seed 505; σ ∈ {0.1, 0.5}; 100 data sets per case. Four methods:
- `fixed` and `adaptive`: the original procedures, unchanged.
- `union`: the same validated procedure, with the fixed and adaptive candidates pooled (12 second-stage candidates).
- `full BIC`: forward selection over the full 26-term dictionary of §2.3 plus base terms, stopped by BIC on **training data only**, up to 3 terms.

Cases are the original five, plus `wrong_parent` (§2.4) and `random_truth`: $1.5x + 0.8\,g(x)$, with $g$ drawn uniformly from the 21 base products, the 6 fixed terms and $\sin 11x$.

**Recovery** means the selected term set equals the true term set. **Evaluations** counts candidate scores.
"""),
C(r'''
rng = np.random.default_rng(505)
PAIRS = [(i, k) for i in range(6) for k in range(i, 6)]
FULL_NAMES, FULL_FUN = [], []
for (i, k) in PAIRS: FULL_NAMES.append(pname(i, k)); FULL_FUN.append(lambda X, i=i, k=k: base(X)[:, i]*base(X)[:, k])
for j, nm in enumerate(FN):
    if nm not in FULL_NAMES: FULL_NAMES.append(nm); FULL_FUN.append(lambda X, j=j: fixed(X)[:, j])
def full_dict(X): return np.column_stack([base(X)] + [f(X)[:, None] for f in FULL_FUN])
ALL_NAMES = BN + FULL_NAMES
EXTRA = [(pname(i, k), (lambda X, i=i, k=k: base(X)[:, i]*base(X)[:, k])) for (i, k) in PAIRS] + \
        [(nm, (lambda X, j=j: fixed(X)[:, j])) for j, nm in enumerate(FN) if nm != "x^2"] + [("sin 11x (outside)", lambda X: np.sin(11*X))]
SPEC = {"null": (lambda X: 0*X, set()), "base_only": (lambda X: 1.5*X, {"x"}),
        "interaction": (lambda X: 1.5*X + .8*X*np.sin(2*X), {"x", "x·sin 2x"}), "fixed_advantage": (lambda X: 1.5*X + .8*np.sin(5*X), {"x", "sin 5x"}),
        "outside_grammar": (lambda X: 1.5*X + .8*np.sin(11*X), None), "wrong_parent": (lambda X: 1.5*np.cos(X) + .8*np.sin(X)*np.cos(2*X), {"cos x", "sin x·cos 2x"})}

def validated(x, z, w, y, v, mode):
    B = [base(q) for q in (x, z, w)]; O = [np.ones((len(q), 1)) for q in (x, z, w)]
    i = select(O[0], y, B[0]); A = [np.column_stack([o, b[:, i]]) for o, b in zip(O, B)]
    b0, b1 = fit(O[0], y), fit(A[0], y); first = accept(v, O[1]@b0, A[1]@b1)
    if mode == "fixed": E, names = [fixed(q) for q in (x, z, w)], FN
    elif mode == "adaptive": E, names = [b*b[:, i, None] for b in B], [pname(i, k) for k in range(6)]
    else: E, names = [np.column_stack([fixed(q), b*b[:, i, None]]) for q, b in zip((x, z, w), B)], FN + [pname(i, k) for k in range(6)]
    j = select(A[0], y, E[0]); C_ = [np.column_stack([a, e[:, j]]) for a, e in zip(A, E)]; b2 = fit(C_[0], y)
    second = first and accept(v, A[1]@b1, C_[1]@b2)
    S = ({BN[i], names[j]} if second else {BN[i]} if first else set())
    pred = C_[2]@b2 if second else A[2]@b1 if first else O[2]@b0
    return S, pred, 6 + E[0].shape[1]

def full_bic(x, w, y, max_terms=3):
    X, Xw = full_dict(x), full_dict(w); n = len(y); S = []; one = np.ones((n, 1)); evals = 0
    def bic(S_): A_ = np.column_stack([one] + [X[:, [j]] for j in S_]); r = y - A_@fit(A_, y); return n*np.log(r@r/n) + (len(S_) + 1)*np.log(n)
    cur = bic(S)
    for _ in range(max_terms):
        A_ = np.column_stack([one] + [X[:, [j]] for j in S]); rem = [j for j in range(X.shape[1]) if j not in S]
        jn = rem[select(A_, y, X[:, rem])]; evals += len(rem); new = bic(S + [jn])
        if new >= cur: break
        S, cur = S + [jn], new
    A_ = np.column_stack([one] + [X[:, [j]] for j in S]); Aw = np.column_stack([np.ones((len(w), 1))] + [Xw[:, [j]] for j in S])
    return {ALL_NAMES[j] for j in S}, Aw@fit(A_, y), evals

METH = ["fixed", "adaptive", "union", "full BIC"]
def run_case(case, f, target, sigma, extra_name=None):
    x, z, w = [rng.uniform(-2, 2, n) for n in (128, 128, 512)]; y = f(x) + rng.normal(0, sigma, 128); v = f(z) + rng.normal(0, sigma, 128); act = f(w)
    out = []
    for m in METH:
        S, pred, ev = full_bic(x, w, y) if m == "full BIC" else validated(x, z, w, y, v, m)
        out.append(dict(case=case, noise=sigma, method=m, mse=np.mean((act - pred)**2), terms=len(S), evaluations=ev, extra=extra_name,
                        recovered=(S == target) if target is not None else np.nan,
                        spurious=len(S - target) if target is not None else np.nan))
    return out
rows = []
for sigma in [0.1, 0.5]:
    for case, (f, target) in SPEC.items():
        for t in range(100): rows += run_case(case, f, target, sigma)
    for t in range(300):
        nm, g = EXTRA[rng.integers(len(EXTRA))]; tgt = None if "outside" in nm else {"x", nm}
        rows += run_case("random_truth", (lambda X, g=g: 1.5*X + .8*g(X)), tgt, sigma, nm)
RB = pd.DataFrame(rows)
tabB = RB.groupby(["case", "noise", "method"]).agg(mse=("mse", "mean"), recovered_pct=("recovered", lambda s: 100*s.mean()),
                                                     spurious=("spurious", "mean"), terms=("terms", "mean"), evaluations=("evaluations", "mean"))
print("Table B — Corrected comparison (100 data sets per case; 300 for random_truth)"); print(tabB.round(4).to_string())
'''),
M("## 5. Results tables\nTable A (reproduction) and Table B (main test) are printed above. The summary isolates H1 and H2 on the neutral `random_truth` distribution."),
C(r'''
rt = tabB.loc["random_truth"]
summary = rt[["mse", "recovered_pct", "evaluations"]].unstack(0)
print("Summary — random_truth (neutral distribution over 28 possible extra terms)"); print(summary.round(4).to_string())
se = RB[RB.case == "random_truth"].groupby(["noise", "method"]).mse.agg(lambda s: s.std()/np.sqrt(len(s))).unstack()[METH]
print("\nStandard error of mean MSE"); print(se.round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4))
tabA.mse.xs(0.5, level="noise").unstack()[["fixed", "adaptive"]].plot(kind="bar", ax=ax, rot=15, logy=True)
ax.set_ylabel("Mean clean test MSE (log)"); ax.set_xlabel(""); ax.set_title("Fig. 1 — Original MCI-005 cases, σ = 0.5")
savefig("MCI-005_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — All methods on all cases (σ = 0.5)"),
C(r'''
m5 = tabB.mse.xs(0.5, level="noise").unstack()[METH]
ax = m5.plot(kind="bar", figsize=(11, 4.2), rot=15, logy=True)
ax.set_ylabel("Mean clean test MSE (log)"); ax.set_xlabel(""); ax.set_title("Fig. 2 — Prediction error by case and method, σ = 0.5")
savefig("MCI-005_fig2_all_cases")
'''),
interp("F2", I),
M("### Figure 3 — Exact structure recovery"),
C(r'''
r5 = tabB.recovered_pct.xs(0.1, level="noise").unstack()[METH].drop(index=["outside_grammar"], errors="ignore")
ax = r5.plot(kind="bar", figsize=(11, 4.2), rot=15); ax.set_ylabel("Exact term set recovered (%)"); ax.set_ylim(0, 105); ax.set_xlabel("")
ax.set_title("Fig. 3 — Exact recovery of the true term set, σ = 0.1"); savefig("MCI-005_fig3_recovery")
'''),
interp("F3", I),
M("### Figure 4 — Accuracy versus search cost on the neutral distribution (H1, H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
for a, sigma in zip(ax, [0.1, 0.5]):
    d = rt.xs(sigma, level="noise")
    for m, mk in zip(METH, "osd^"):
        a.errorbar(d.loc[m, "evaluations"], d.loc[m, "mse"], yerr=se.loc[sigma, m], marker=mk, ms=9, capsize=3, label=m, ls="none")
    a.set_xlabel("Candidate evaluations per data set"); a.set_ylabel("Mean clean test MSE"); a.set_title(f"σ = {sigma}"); a.legend(fontsize=8)
fig.suptitle("Fig. 4 — random_truth: error versus search cost (±1 SE)"); savefig("MCI-005_fig4_cost_accuracy")
'''),
interp("F4", I),
M("### Figure 5 — Which hidden terms does each method recover? (random_truth, σ = 0.1)"),
C(r'''
rr = RB[(RB.case == "random_truth") & (RB.noise == 0.1) & RB.recovered.notna()].copy()
rr["kind"] = np.where(rr.extra.str.startswith("x·") | (rr.extra == "x^2"), "product with x (adaptive reach)",
                      np.where(rr.extra.isin(FN), "fixed-list term", "other product"))
kk = rr.groupby(["kind", "method"]).recovered.mean().mul(100).unstack()[METH]
ax = kk.plot(kind="bar", figsize=(9, 4), rot=0); ax.set_ylabel("Exact recovery (%)"); ax.set_ylim(0, 105); ax.set_xlabel("Type of hidden term")
ax.set_title("Fig. 5 — Recovery by type of hidden term"); savefig("MCI-005_fig5_by_kind"); print(kk.round(1).to_string()); print(rr.groupby("kind").size().rename("data sets per kind (x4 methods)"))
'''),
interp("F5", I),
M("## 7. Counterexamples\n**7.1 Wrong parent (H3).** $y = 1.5\\cos x + 0.8\\sin x\\cos 2x$: the dominant main effect is not a factor of the interaction. **7.2 Outside every grammar.** $y = 1.5x + 0.8\\sin 11x$. **7.3 Null.** No structure: how often is any term accepted?"),
C(r'''
for case in ["wrong_parent", "outside_grammar", "null"]:
    print(f"\n{case}"); print(tabB.loc[case][["mse", "recovered_pct", "spurious", "terms"]].round(4).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original SciPy 1.17.0) matched every printed value exactly. Part A reproduces it here.

**Strengths of the original.** It had matched candidate counts, independent validation and test sets, and an exact gain identity verified at every step. It deliberately included a counterexample to its own method (`fixed_advantage`) and a case outside both grammars. Its limitations were stated honestly, including reuse of validation data and the fact that the grammar was supplied by the researcher.

**Findings**
1. *The designed cases decide the winner.* Each method wins exactly where the truth lies in its own candidate set. This shows that each grammar works when the truth is inside it, not that one grammar is better.
2. *The adaptive grammar is established.* It is the weak-heredity principle for interactions (Bien, Taylor & Tibshirani, 2013), which should be cited.
3. *No standard baseline* searched the full second-order dictionary.
4. *Parent-selection risk* was not tested (§2.4).

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (original procedures verbatim) |
| No oracle in selection | Yes |
| Standard baselines | Full second-order dictionary with BIC (training only); union of grammars |
| True term absent tested | Yes (`outside_grammar`, `random_truth` with sin 11x) |
| Misses and false discoveries | Exact recovery, spurious terms, null case |
| Cost | Candidate evaluations reported (not wall-clock) |
| Uncertainty, seeds, ties, saved figures | Yes |

**Limitations.** One input variable; a small base dictionary; at most two true terms; synthetic Gaussian noise; the "neutral" distribution in `random_truth` is itself a modelling choice; evaluation counts are a proxy for cost.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Bien, J., Taylor, J., & Tibshirani, R. (2013). A lasso for hierarchical interactions. *The Annals of Statistics, 41*(3), 1111–1141. https://doi.org/10.1214/13-AOS1096
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2), 461–464. https://doi.org/10.1214/aos/1176344136
- Miller, A. (2002). *Subset selection in regression* (2nd ed.). Chapman & Hall/CRC. https://doi.org/10.1201/9781420035933

**MCI records.** Audit: `quarantine/MCI-005/AUDIT.md` · Decision D-011.
"""),
]
