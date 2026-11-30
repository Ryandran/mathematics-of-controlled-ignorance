from common import *

def cells(I):
    return [
identity("MCI-004", "Residual-Driven Discovery: Search Failure or Identifiability?", "MCI-004_Residual_Driven_Discovery.ipynb",
         "Can residual-guided selection distinguish real structure from noise in a non-orthogonal dictionary, and when it fails, is the cause the data or the search?",
         {"pillar": "II–III — Reducing ignorance and recognising the limits of a representation",
          "provenance": "Stage 4 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

A classic discovery move is to look at what the current model fails to explain (the residual) and add the term that explains most of it. MCI-004 tested this with a 12-term **non-orthogonal** dictionary on $[-2,2]$: $x, x^2, x^3, x^4, \sin x, \cos x, \sin 2x, \cos 2x, e^{x}, e^{-x}, \sin 3x, \cos 3x$. The true law was $y = 1.2x + 0.8\sin 3x$.

The original compared random, greedy and validated-greedy selection. It reproduced exactly but showed a striking pattern. At low noise (σ = 0.1), the two true terms were both included in only about a third of trials, although prediction error was almost zero. The original also had no standard training-only baseline, and its validated procedure used 100 more observations than plain greedy.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | The true structure is **identifiable**: $\{x, \sin 3x\}$ is the best two-term model for these data. | Identifiability |
| **H2** | Best-subset selection with BIC recovers the exact structure more often than the original greedy procedures, and adds spurious terms under the null less often than greedy-4. | Main test |
| **H3** *(exploratory)* | When the true law contains a term **outside** the dictionary, the size of the BIC-selected model keeps growing with $n$; when it does not, the size stabilises. | Exploratory |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Exact gain of a residualized candidate
Let $Q_S=[\mathbf 1, A_S]$ be the current design and $P_S$ the projection onto its column space. For candidate column $a_j$, define its residualized version $w_j = (I-P_S)a_j$. Adding $a_j$ and refitting by least squares lowers the residual sum of squares by
$$\Delta_j = \frac{(r^\top w_j)^2}{w_j^\top w_j}, \qquad r=(I-P_S)y.$$
*Proof sketch:* the new fitted space is $\operatorname{span}(Q_S)\oplus\operatorname{span}(w_j)$, an orthogonal sum. The extra fitted component is the projection of $r$ onto $w_j$, whose squared norm is $\Delta_j$. Greedy selection adds $\arg\max_j \Delta_j$.

### 2.2 Why greedy search is myopic under collinearity
At the first step, $\Delta_j \propto \operatorname{corr}(y, a_j)^2$. If some single column correlates with the *whole* signal better than either true term does, greedy picks that column first and never removes it. The true pair can still be the best two-term model. **Identifiability (H1) and greedy success are different questions.**

### 2.3 Best-subset BIC
Among all subsets $S$ with $|S|\le 4$ ($\sum_{k\le4}\binom{12}{k} = 794$ models), choose
$$\mathrm{BIC}(S) = n\log\frac{\mathrm{RSS}_S}{n} + (|S|+1)\log n$$
(Schwarz, 1978). Exhaustive search is feasible here, but not for large dictionaries (Miller, 2002).

### 2.4 A symptom of a missing term (H3, exploratory)
If the truth lies inside the dictionary, BIC is consistent and the selected size converges to the true size. If a component is missing, every finite model is misspecified. As $n$ grows, the evidence for adding more proxy terms keeps increasing, so the selected size tends to grow. *This argument is informal and the effect may be known in the literature on BIC under misspecification; it is tested only as an exploratory signal.*

*Status: §2.1 is an exact derivation (verified numerically in the original). §2.2–2.4 are explanatory arguments.*
"""),
M("## 3. Conceptual illustration\nLeft: correlations between dictionary columns on $[-2,2]$. Right: how much of the true signal each single column explains, which is what the first greedy step sees."),
C(SETUP),
C(r'''
from itertools import combinations
from scipy.stats import t as tdist
import scipy; print("SciPy", scipy.__version__)
names = ['x','x^2','x^3','x^4','sin(x)','cos(x)','sin(2x)','cos(2x)','exp(x)','exp(-x)','sin(3x)','cos(3x)']
def design(x):
    return np.column_stack([x,x*x,x**3,x**4,np.sin(x),np.cos(x),np.sin(2*x),np.cos(2*x),np.exp(x),np.exp(-x),np.sin(3*x),np.cos(3*x)])
g = np.linspace(-2, 2, 2001); G = design(g); R = np.corrcoef(G.T); sig = 1.2*g + 0.8*np.sin(3*g)
r2 = np.array([np.corrcoef(sig, G[:, j])[0, 1]**2 for j in range(12)])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
im = ax[0].imshow(np.abs(R), cmap="magma_r", vmin=0, vmax=1); ax[0].set_xticks(range(12), names, rotation=60, fontsize=8); ax[0].set_yticks(range(12), names, fontsize=8)
ax[0].grid(False); plt.colorbar(im, ax=ax[0], fraction=.046, label="|correlation|"); ax[0].set_title("Dictionary collinearity on [−2, 2]")
o = np.argsort(-r2); ax[1].barh([names[j] for j in o][::-1], r2[o][::-1], color=["#C44E52" if names[j] in ("x", "sin(3x)") else "#999999" for j in o][::-1])
ax[1].set_xlabel("Share of true-signal variance explained alone (r²)"); ax[1].set_title("What the first greedy step sees (red = true terms)")
savefig("MCI-004_fig0_concept")
print("Top single-column r² with the true signal:", {names[j]: round(r2[j], 3) for j in o[:4]})
print("Condition number of standardized dictionary:", f"{np.linalg.cond((G - G.mean(0))/G.std(0)):.3g}")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-004 experiment (H0)
Code copied from the original (seed 4): independent train (100), validation (100) and test (300) locations on $[-2,2]$. Cases: null, in-dictionary truth, out-of-dictionary truth ($1.2x+0.8\sin 9x$). Noise σ ∈ {0.1, 0.5, 1}, 200 trials.
"""),
C(r'''
def matrix(A, S): return np.column_stack([np.ones(len(A)), A[:, S]])
def fit(A, y, S): return np.linalg.lstsq(matrix(A, S), y, rcond=None)[0]
def pred(A, S, b): return matrix(A, S)@b
rng = np.random.default_rng(4)
def search(A, y, V, v, mode, rng):                          # verbatim from MCI-004
    S = []; scores = 0
    for step in range(4):
        b = fit(A, y, S); r = y - pred(A, S, b); rem = [j for j in range(A.shape[1]) if j not in S]
        if mode == 'random': j = int(rng.choice(rem)); scores += 1
        else:
            Qm = matrix(A, S); W = A[:, rem] - Qm@np.linalg.lstsq(Qm, A[:, rem], rcond=None)[0]
            gain = (r@W)**2/np.maximum(np.sum(W*W, axis=0), 1e-30); scores += len(rem); j = rem[int(np.argmax(gain))]
        T = S + [j]; bn = fit(A, y, T)
        if mode != 'random': assert np.isclose(np.sum(r*r) - np.sum((y - pred(A, T, bn))**2), max(gain), atol=1e-8)
        if mode == 'validated':
            d = (v - pred(V, S, b))**2 - (v - pred(V, T, bn))**2; se = d.std(ddof=1)/np.sqrt(len(d))
            if d.mean() <= tdist.ppf(1 - .05/4, len(d) - 1)*se: break
        S = T
    return S, fit(A, y, S), scores
TRUTH = {'null': lambda u: np.zeros_like(u), 'in_dictionary': lambda u: 1.2*u + 0.8*np.sin(3*u), 'out_of_dictionary': lambda u: 1.2*u + 0.8*np.sin(9*u)}
rows = []
for case in ['null', 'in_dictionary', 'out_of_dictionary']:
    for sigma in [.1, .5, 1.]:
        for trial in range(200):
            x, z, w = [rng.uniform(-2, 2, k) for k in (100, 100, 300)]; A, V, T = map(design, (x, z, w)); truth = TRUTH[case]
            y = truth(x) + rng.normal(0, sigma, len(x)); v = truth(z) + rng.normal(0, sigma, len(z))
            for mode in ['random', 'greedy', 'validated']:
                S, b, cost = search(A, y, V, v, mode, rng)
                rows.append((case, sigma, mode, len(S), cost, {0, 10} <= set(S) if case == 'in_dictionary' else np.nan, np.mean((pred(T, S, b) - truth(w))**2)))
rawA = pd.DataFrame(rows, columns=['case', 'sigma', 'mode', 'terms', 'scores', 'both_true_included', 'test_clean_mse'])
tabA = rawA.groupby(['case', 'sigma', 'mode']).agg(terms=('terms', 'mean'), scores=('scores', 'mean'), included_pct=('both_true_included', lambda s: 100*s.mean()), test_mse=('test_clean_mse', 'mean'))
print("Table A — Original experiment reproduced"); print(tabA.round(4).to_string())
'''),
M("### 4.2 Part B — H1: is the true pair the best two-term model?\nSeed 404. Noise-free and σ = 0.1; 200 data sets each; all 66 two-term models compared by residual sum of squares."),
C(r'''
rng = np.random.default_rng(404)
def sse(A, y, S): b = fit(A, y, S); return np.sum((y - pred(A, S, b))**2)
rows = []
for sigma in [0.0, 0.1]:
    for trial in range(200):
        x = rng.uniform(-2, 2, 100); A = design(x); y = 1.2*x + 0.8*np.sin(3*x) + rng.normal(0, sigma, 100)
        best = min((list(c) for c in combinations(range(12), 2)), key=lambda S: sse(A, y, S))
        rows.append(dict(sigma=sigma, best_pair=" + ".join(names[j] for j in best), true_is_best=set(best) == {0, 10}))
H1 = pd.DataFrame(rows)
print("Table B — % of data sets in which {x, sin 3x} is the best two-term model"); print(H1.groupby("sigma").true_is_best.mean().mul(100).to_string())
'''),
M(r"""
### 4.3 Part C — H2: comparison with standard training-only baselines
Original procedures (`greedy4`, `validated`) plus three baselines: forward greedy stopped by BIC (`greedy+BIC`), best-subset BIC on the 100 training points (`subset BIC`), and best-subset BIC on training + validation (`subset BIC pooled`, the same 200-point data budget as `validated`). Ties go to the first subset in size-then-lexicographic order.
"""),
C(r'''
TRUE = {0, 10}; SUBSETS = [list(c) for k in range(5) for c in combinations(range(12), k)]
def greedy(A, y, V=None, v=None, validated=False):
    S = []
    for step in range(4):
        b = fit(A, y, S); r = y - pred(A, S, b); rem = [j for j in range(A.shape[1]) if j not in S]
        Qm = matrix(A, S); W = A[:, rem] - Qm@np.linalg.lstsq(Qm, A[:, rem], rcond=None)[0]
        j = rem[int(np.argmax((r@W)**2/np.maximum(np.sum(W*W, axis=0), 1e-30)))]; T = S + [j]; bn = fit(A, y, T)
        if validated:
            d = (v - pred(V, S, b))**2 - (v - pred(V, T, bn))**2; se_ = d.std(ddof=1)/np.sqrt(len(d))
            if d.mean() <= tdist.ppf(1 - .05/4, len(d) - 1)*se_: break
        S = T
    return S
def bic(A, y, S): n = len(y); return n*np.log(max(sse(A, y, S)/n, 1e-300)) + (len(S) + 1)*np.log(n)
def greedy_bic(A, y):
    S = []; cur = bic(A, y, S)
    for step in range(4):
        rem = [j for j in range(A.shape[1]) if j not in S]; cand = min(rem, key=lambda j: sse(A, y, S + [j])); new = bic(A, y, S + [cand])
        if new >= cur: break
        S, cur = S + [cand], new
    return S
def subset_bic(A, y): return min(SUBSETS, key=lambda S: bic(A, y, S))
METH = ['greedy4 (original)', 'validated (original)', 'greedy+BIC', 'subset BIC', 'subset BIC pooled']
rows = []; first_pick = []
for case in ['null', 'in_dictionary', 'out_of_dictionary']:
    for sigma in [.1, .5, 1.]:
        for trial in range(200):
            x, z, w = [rng.uniform(-2, 2, k) for k in (100, 100, 300)]; A, V, T = map(design, (x, z, w)); truth = TRUTH[case]
            y = truth(x) + rng.normal(0, sigma, 100); v = truth(z) + rng.normal(0, sigma, 100); AP, yP = np.vstack([A, V]), np.r_[y, v]
            g4 = greedy(A, y)
            if case == 'in_dictionary': first_pick.append(dict(sigma=sigma, first=names[g4[0]]))
            sel = {'greedy4 (original)': (g4, A, y), 'validated (original)': (greedy(A, y, V, v, True), A, y),
                   'greedy+BIC': (greedy_bic(A, y), A, y), 'subset BIC': (subset_bic(A, y), A, y), 'subset BIC pooled': (subset_bic(AP, yP), AP, yP)}
            for m, (S, Af, yf) in sel.items():
                Ss = set(S); b = fit(Af, yf, S)
                rows.append(dict(case=case, sigma=sigma, method=m, terms=len(S), exact=Ss == TRUE if case == 'in_dictionary' else np.nan,
                                 included=TRUE <= Ss if case == 'in_dictionary' else np.nan,
                                 spurious=len(Ss - TRUE) if case == 'in_dictionary' else (len(Ss) if case == 'null' else np.nan),
                                 test_mse=np.mean((pred(T, S, b) - truth(w))**2)))
RC = pd.DataFrame(rows); FP = pd.DataFrame(first_pick)
tabC = RC.groupby(['case', 'sigma', 'method']).agg(terms=('terms', 'mean'), exact_pct=('exact', lambda s: 100*s.mean()), included_pct=('included', lambda s: 100*s.mean()),
       spurious=('spurious', 'mean'), any_spurious_pct=('spurious', lambda s: 100*(s > 0).mean()), test_mse=('test_mse', 'mean'))
print("Table C — Comparison of selection procedures (200 data sets per row)"); print(tabC.round(4).to_string())
'''),
M("### 4.4 Part D — H3 (exploratory): does the selected model keep growing when a term is missing?\nBest-subset BIC; σ = 0.5; $n$ = 100, 200, 400, 800; 50 data sets each; in-dictionary versus out-of-dictionary truth."),
C(r'''
rows = []
for case in ['in_dictionary', 'out_of_dictionary']:
    for n_ in [100, 200, 400, 800]:
        for t in range(50):
            x = rng.uniform(-2, 2, n_); A = design(x); y = TRUTH[case](x) + rng.normal(0, 0.5, n_)
            rows.append(dict(case=case, n=n_, terms=len(subset_bic(A, y))))
HD = pd.DataFrame(rows); tabD = HD.groupby(['n', 'case']).terms.agg(['mean', 'sem']).unstack()
print("Table D — Mean size of the BIC-selected model (± SE)"); print(tabD.round(3).to_string())
'''),
M("## 5. Results tables\nTables A–D are printed under their code. The summary collects H2."),
C(r'''
ind = tabC.loc['in_dictionary']; nul = tabC.loc['null']
summary = pd.concat({"exact structure (%)": ind.exact_pct.unstack()[METH], "null: any spurious term (%)": nul.any_spurious_pct.unstack()[METH]}, axis=1)
print("Summary"); print(summary.round(1).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tabA.loc['in_dictionary'].included_pct.unstack().plot(marker="o", ax=ax[0]); ax[0].set_ylabel("Both true terms included (%)"); ax[0].set_title("In-dictionary truth"); ax[0].set_ylim(-3, 103)
tabA.loc['in_dictionary'].test_mse.unstack().plot(marker="o", ax=ax[1], logy=True); ax[1].set_ylabel("Clean test MSE (log)"); ax[1].set_title("Prediction error, same runs")
for a in ax: a.set_xlabel("Noise σ")
fig.suptitle("Fig. 1 — MCI-004 as originally executed"); savefig("MCI-004_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Exact structural recovery (H2)"),
C(r'''
e = ind.exact_pct.unstack()[METH]; fig, ax = plt.subplots(figsize=(8, 4.2))
for m, mk in zip(METH, "osd^v"): ax.errorbar(e.index, e[m], yerr=pct_se(e[m]/100, 200), marker=mk, capsize=3, label=m)
ax.set_xlabel("Noise σ"); ax.set_ylabel("Exact structure {x, sin 3x} selected (%)"); ax.set_ylim(-3, 103); ax.legend(fontsize=8)
ax.set_title("Fig. 2 — Recovering the exact structure (±1 SE)"); savefig("MCI-004_fig2_exact")
'''),
interp("F2", I),
M("### Figure 3 — False discoveries when there is nothing to find"),
C(r'''
nf = nul.any_spurious_pct.unstack()[METH]; ax = nf.plot(kind="bar", figsize=(8, 4), rot=0, yerr=pct_se(nf/100, 200), capsize=3)
ax.set_xlabel("Noise σ"); ax.set_ylabel("Data sets with ≥ 1 spurious term (%)"); ax.set_ylim(0, 105); ax.legend(fontsize=8)
ax.set_title("Fig. 3 — Null case: how often each procedure invents structure"); savefig("MCI-004_fig3_null")
'''),
interp("F3", I),
M("### Figure 4 — Where greedy search goes wrong: its first choice"),
C(r'''
fp = pd.crosstab(FP.sigma, FP.first, normalize="index")*100; ax = fp.plot(kind="bar", stacked=True, figsize=(8, 4), rot=0, colormap="tab20")
ax.set_xlabel("Noise σ"); ax.set_ylabel("Share of data sets (%)"); ax.legend(title="first term chosen", fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_title("Fig. 4 — First term chosen by greedy search (truth: x + sin 3x)"); savefig("MCI-004_fig4_first_pick")
print(fp.round(1).to_string())
'''),
interp("F4", I),
M("### Figure 5 — Exploratory: model size versus sample size (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for case, mk in [('in_dictionary', 'o'), ('out_of_dictionary', 's')]:
    ax.errorbar(tabD.index, tabD['mean'][case], yerr=tabD['sem'][case], marker=mk, capsize=3, label=case.replace('_', ' '))
ax.axhline(2, color="grey", ls=":", label="true size (in-dictionary)"); ax.axhline(4, color="crimson", ls="--", lw=.8, label="search limit: 4 terms"); ax.set_xscale("log"); ax.set_xlabel("Sample size n (log)"); ax.set_ylabel("Mean number of terms selected")
ax.set_title("Fig. 5 — Does a missing term make BIC keep adding proxies?"); ax.legend(fontsize=8); savefig("MCI-004_fig5_size_vs_n")
'''),
interp("F5", I),
M("## 7. Counterexamples\n**7.1 Identifiable but greedily unreachable.** On noise-free data, the true pair is optimal, yet greedy search does not find it. **7.2 Missing term.** With $\\sin 9x$ absent, every procedure must compensate with proxies (Table C, out-of-dictionary rows)."),
C(r'''
x = np.linspace(-2, 2, 100); A = design(x); y = 1.2*x + 0.8*np.sin(3*x)
g4 = greedy(A, y); best2 = min((list(c) for c in combinations(range(12), 2)), key=lambda S: sse(A, y, S))
print("7.1 Noise-free, evenly spaced data")
print("   greedy-4 selects        :", [names[j] for j in g4], " RSS =", f"{sse(A, y, g4):.2e}")
print("   best two-term model     :", [names[j] for j in best2], " RSS =", f"{sse(A, y, best2):.2e}")
print("   best-subset BIC selects :", [names[j] for j in subset_bic(A, y + np.random.default_rng(1).normal(0, 1e-3, 100))])
oo = tabC.loc['out_of_dictionary'][['terms', 'test_mse']].unstack(0)
print("\n7.2 Out-of-dictionary truth (1.2x + 0.8 sin 9x): mean terms and clean test MSE"); print(oo.round(4).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original SciPy 1.17.0) matched every printed value exactly. Part A reproduces it here.

**Strengths of the original.** It used a non-orthogonal dictionary, separated train, validation and test locations, and verified the exact SSE gain at every step. It stated honestly that validation data were reused adaptively and that no familywise guarantee holds.

**Findings**
1. Very low structural recovery coexisted with near-zero prediction error.
2. No standard training-only baseline.
3. Unequal data budgets: validated greedy used 200 observations, plain greedy 100.
4. The original "selection rate" column was uninformative for non-null cases.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (original procedures verbatim) |
| No oracle in selection | Yes |
| Standard baselines | Greedy+BIC, best-subset BIC, pooled best-subset BIC (matched data) |
| True term absent tested | Yes (out-of-dictionary case, H3) |
| Misses and false discoveries | Exact recovery, inclusion, spurious terms, null false selection |
| Cost | Data budget reported; exhaustive search feasible only because the dictionary is small |
| Uncertainty, seeds, ties, saved figures | Yes |

**Limitations.** One 12-term dictionary on one interval, one true structure, 200 trials per setting (50 for H3). H3 is exploratory: it uses one missing term, one noise level and one selection rule.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Mallat, S. G., & Zhang, Z. (1993). Matching pursuits with time-frequency dictionaries. *IEEE Transactions on Signal Processing, 41*(12), 3397–3415. https://doi.org/10.1109/78.258082
- Miller, A. (2002). *Subset selection in regression* (2nd ed.). Chapman & Hall/CRC. https://doi.org/10.1201/9781420035933
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2), 461–464. https://doi.org/10.1214/aos/1176344136

**MCI records.** Audit: `quarantine/MCI-004/AUDIT.md` · Negative result: `negative_results/NR-007.md` · Claims CLAIM-014–017 · Decision D-011.
"""),
]
