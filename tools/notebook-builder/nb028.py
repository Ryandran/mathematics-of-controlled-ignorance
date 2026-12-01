from common import *

def cells(I):
    return [
identity("MCI-028", "Meta-Law Discovery", "MCI-028_Meta_Law_Discovery.ipynb",
         "Can sparse structure selection recover the rules that generate a family of laws, and how far can the selected structure be trusted?",
         {"pillar": "III — Expanding knowledge (selecting meta-law structure)",
          "provenance": "Stage 28 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-028 observes the coefficients of $\dot x = c_0 + c_1x + c_2x^2$ on a 5 × 5 × 5 grid of descriptors $(a, b, c)$. For each coefficient it selects terms from a degree-2 dictionary of 10 candidates by forward selection with BIC (Schwarz, 1978). Each coefficient truly has 3 active terms, including an interaction. The original reports:
- **prediction:** forward BIC beats full OLS and additive OLS on held-out coefficients;
- **exact recovery:** exact joint recovery of all three supports is only 30–42% with noise, yet *every* noiseless run is exact;
- **counterexamples:** a cubic term outside the dictionary that vanishes on the training levels, and a greedy "interaction trap" (described, not run).

The original is candid that the true terms are in the dictionary and that BIC guarantees nothing in finite samples. Its own numbers contain the main open question: **why is exact recovery so low when every term is large relative to the noise?** The mean model size (9.8–10 terms against 9 true) points to *false inclusions*, not misses.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *False inclusions.* BIC's structural errors are almost entirely spurious extra terms. Two established remedies raise exact joint recovery without hurting prediction: a stronger model-space penalty (extended BIC; Chen & Chen, 2008) and stability selection (Meinshausen & Bühlmann, 2010). | Test |
| **H2** | *Post-selection inference.* Naive 95% confidence intervals computed on the selected meta-law undercover; for spurious terms coverage is essentially 0%, because they were selected for appearing significant. Sample splitting (select on one half, estimate on the other) restores nominal coverage (Cox, 1975; Berk et al., 2013). | Test |
| **H3** | *Grammar assumptions.* A hierarchical grammar that admits an interaction only after its parent main effects (effect heredity; Hamada & Wu, 1992) *cannot* express the original meta-law. Its $c_0$ contains $ac$ without $c$, and its $c_2$ contains $ab$ without $a$ or $b$. Heredity-constrained selection then never recovers the structure, and its prediction error is an order of magnitude larger. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original criterion (established)
For a support $S$ (intercept forced),
$$\mathrm{BIC}(S) = n\log(\mathrm{RSS}_S/n) + |S|\log n.$$
Forward selection adds the term that most reduces BIC while it decreases.

### 2.2 Why BIC over-selects here
After the 3 true terms (BIC needs at least the intercept plus 2), 7 null candidates remain for each coefficient. Adding one lowers $n\log\mathrm{RSS}$ by about $\chi^2_1$ in distribution, and it enters if that exceeds $\log n = \log 80 \approx 4.38$. The probability is $P(\chi^2_1 > 4.38) \approx 0.036$ per candidate, but forward selection takes the *best* of 7. Hence
$$P(\text{at least one false entry}) \approx 1 - (1 - 0.036)^7 \approx 0.23$$
per coefficient, and the probability that all 3 coefficients are exact is about $0.77^3 \approx 0.45$. This is close to the original's 0.42.

The extended BIC adds $2\gamma\log\binom{p - 1}{k}$, a prior that is uniform over model *sizes* instead of models (Chen & Chen, 2008). Stability selection keeps only terms selected in at least a fraction π of half-size subsamples; it bounds the expected number of false selections under exchangeability assumptions (Meinshausen & Bühlmann, 2010).

### 2.3 Post-selection inference (H2)
If term $j$ is selected *because* its $t$-statistic is large, then conditional on selection $|t_j|$ is no longer $t$-distributed. Nominal intervals are too narrow and, for null terms, they exclude zero by construction. Splitting gives exact inference: selection on $D_1$, then OLS intervals on an independent $D_2$ for the selected support.

### 2.4 Effect heredity (H3)
- **Strong heredity:** an interaction $ab$ may enter only if both $a$ and $b$ are present.
- **Weak heredity:** at least one parent must be present.

Squares $a^2$ require $a$. These are grammar constraints, i.e. a prior on structure. When the truth violates them, no amount of data recovers it within the grammar.

*Status: §2.1–2.4 established; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nWhere BIC's structural errors come from: each null candidate has a small chance of entering, but forward selection gives it seven chances per coefficient and three coefficients."),
C(SETUP),
C(r'''
import sys
from itertools import product
from math import comb, log
from scipy.stats import chi2, t as tdist
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6)); nn = np.array([20, 40, 80, 160, 320, 640])
p1 = chi2.sf(np.log(nn), 1); ax[0].plot(nn, p1, "o-", label="one null term enters: P(χ²₁ > log n)"); ax[0].plot(nn, 1 - (1 - p1)**7, "s-", label="any of 7 null terms (per coefficient)"); ax[0].plot(nn, (1 - p1)**21, "^-", label="all 3 coefficients clean")
ax[0].set_xscale("log"); ax[0].set_xlabel("training laws n"); ax[0].set_ylabel("probability (independence approx.)"); ax[0].legend(fontsize=8); ax[0].set_title("BIC false inclusions")
ax[1].axis("off"); ax[1].set_title("Effect heredity versus the original meta-law")
for y_, txt in [(.8, "c₀ = 0.2 + 0.7a − 0.5ac     (ac without c)"), (.5, "c₁ = 1 + 0.6b + 0.4a²       (a² without a)"), (.2, "c₂ = −0.5 + 0.5c − 0.8ab    (ab without a, b)")]: ax[1].text(.02, y_, txt, fontsize=11, family="monospace")
savefig("MCI-028_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-028 experiment (H0)
Code copied from the original (seed 28), with plot commands moved to Figure 1.
"""),
C(r'''
print('Python', sys.version.split()[0], 'NumPy', np.__version__)
rng = np.random.default_rng(28)
abc = np.array(list(product(np.linspace(-1, 1, 5), repeat=3)))
a, b, c = abc.T
names = ['1', 'a', 'b', 'c', 'a²', 'b²', 'c²', 'ab', 'ac', 'bc']
X = np.column_stack([np.ones(len(a)), a, b, c, a*a, b*b, c*c, a*b, a*c, b*c])
T = np.zeros((10, 3)); T[[0, 1, 8], 0] = [.2, .7, -.5]; T[[0, 2, 4], 1] = [1, .6, .4]; T[[0, 3, 7], 2] = [-.5, .5, -.8]
Y = X@T
truth = [set(np.flatnonzero(T[:, j])) for j in range(3)]
def fit(A, y, S): return np.linalg.lstsq(A[:, S], y, rcond=None)[0]
def score(A, y, S):
    e = y - A[:, S]@fit(A, y, S); return len(y)*np.log(max(np.mean(e**2), 1e-24)) + len(S)*np.log(len(y))
def forward(A, y):
    S = [0]
    while len(S) < A.shape[1]:
        j = min((j for j in range(A.shape[1]) if j not in S), key=lambda j: score(A, y, S + [j]))
        if score(A, y, S + [j]) >= score(A, y, S) - 1e-10: break
        S.append(j)
    return S
rows = []; supports = {}
for split in ['random', 'blocked']:
    for sigma in [0, .03, .15]:
        errors = []; exact = []; sizes = []; counts = np.zeros((10, 3))
        for rep in range(100):
            tr = rng.choice(len(X), 80, replace=False) if split == 'random' else np.flatnonzero(a <= 0)
            te = np.setdiff1d(np.arange(len(X)), tr)
            A = X[tr]; Z = Y[tr] + sigma*rng.normal(size=(len(tr), 3)); B = X[te]
            pred = np.empty_like(Y[te]); ss = []
            for j in range(3):
                S = forward(A, Z[:, j]); ss.append(set(S)); counts[S, j] += 1; pred[:, j] = B[:, S]@fit(A, Z[:, j], S)
            exact.append(ss == truth); sizes.append(sum(map(len, ss)))
            full = B@fit(A, Z, list(range(10))); add = B[:, :4]@fit(A, Z, list(range(4)))
            errors.append([np.sqrt(np.mean((q - Y[te])**2)) for q in [pred, full, add]])
        E = np.array(errors); supports[split, sigma] = counts/100
        rows.append((split, sigma, *E.mean(0), np.mean(exact), np.mean(sizes)))
print('split noise BIC_RMSE full_RMSE additive_RMSE exact_joint mean_terms')
for r in rows: print(r[0], *(f'{v:.6f}' for v in r[1:]))
assert all(np.isfinite(r[2:]).all() for r in rows)
tr = np.flatnonzero(a <= 0); te = np.flatnonzero(a > 0)
g = a*(a + .5)*(a + 1); Y2 = Y.copy(); Y2[:, 2] += g
assert np.array_equal(Y[tr], Y2[tr])
dist = np.sqrt(np.mean((Y2[te] - Y[te])**2)); print('Two-world held-out RMSE distance', dist, 'minimax lower bound', dist/2)
'''),
M(r"""
### 4.2 Part B — where structural errors come from, and two remedies (H1)
Seed 2821; 100 replicates per cell; the original's splits and noise levels 0.03 and 0.15. Selectors:
- **BIC forward** (original);
- **EBIC forward** with γ = 1;
- **stability selection:** 50 half-size subsamples, BIC forward on each, keep terms with selection frequency ≥ 0.7.

Reported per replicate: exact joint recovery, false inclusions and misses (summed over the 3 coefficients), and held-out RMSE (refit on the selected support).
"""),
C(r'''
def score_g(A, y, S, gam):
    return score(A, y, S) + 2*gam*log(comb(A.shape[1] - 1, len(S) - 1))
def forward_g(A, y, gam=0.):
    S = [0]
    while len(S) < A.shape[1]:
        j = min((j for j in range(A.shape[1]) if j not in S), key=lambda j: score_g(A, y, S + [j], gam))
        if score_g(A, y, S + [j], gam) >= score_g(A, y, S, gam) - 1e-10: break
        S.append(j)
    return S
def stability(A, y, rng_, B_=50, thr=.7):
    f_ = np.zeros(A.shape[1]); n_ = len(y)
    for _ in range(B_): i_ = rng_.choice(n_, n_//2, replace=False); f_[forward(A[i_], y[i_])] += 1
    return sorted({0} | set(np.flatnonzero(f_/B_ >= thr).tolist()))
SEL = {"BIC (original)": lambda A, y, r_: forward(A, y), "EBIC γ=1": lambda A, y, r_: forward_g(A, y, 1.), "stability selection": stability}
rng = np.random.default_rng(2821); rowsB = []
for split in ["random", "blocked"]:
    for sigma in [.03, .15]:
        for rep in range(100):
            tr = rng.choice(len(X), 80, replace=False) if split == "random" else np.flatnonzero(a <= 0); te = np.setdiff1d(np.arange(len(X)), tr)
            A = X[tr]; Z = Y[tr] + sigma*rng.normal(size=(len(tr), 3))
            for nm, fn in SEL.items():
                ss = [fn(A, Z[:, j], rng) for j in range(3)]; pred = np.column_stack([X[te][:, S]@fit(A, Z[:, j], S) for j, S in enumerate(ss)])
                rowsB.append(dict(split=split, sigma=sigma, selector=nm, exact=[set(s_) for s_ in ss] == truth, false_inclusions=sum(len(set(ss[j]) - truth[j]) for j in range(3)),
                                  misses=sum(len(truth[j] - set(ss[j])) for j in range(3)), rmse=np.sqrt(np.mean((pred - Y[te])**2))))
TB = pd.DataFrame(rowsB)
summB = TB.groupby(["split", "sigma", "selector"]).agg(exact_joint=("exact", "mean"), false_inclusions=("false_inclusions", "mean"), misses=("misses", "mean"), rmse=("rmse", "mean"))
print("Table B — structural recovery (100 replicates per cell)"); print(summB.round(4).to_string())
print("\nApproximate prediction from §2.2: P(all three exact) ≈", round((1 - chi2.sf(np.log(80), 1))**21, 3))
'''),
M(r"""
### 4.3 Part C — confidence intervals after selection (H2)
Seed 2822; 300 replicates per noise level (random split, 80 training laws). For every term that BIC selects, a naive 95% $t$-interval is computed from the same data. Its target is the true coefficient, which is 0 for spurious terms. The comparison is sample splitting: select on 40 laws, compute intervals for the selected terms on the other 40.
"""),
C(r'''
rng = np.random.default_rng(2822); rowsC = []
def ci_hits(A_sel, y_sel, A_est, y_est, j_):
    S = forward(A_sel, y_sel); b_ = fit(A_est, y_est, S); r_ = y_est - A_est[:, S]@b_; df_ = len(y_est) - len(S)
    se_ = np.sqrt(np.diag(np.linalg.inv(A_est[:, S].T@A_est[:, S]))*(r_@r_/df_)); hw = tdist.ppf(.975, df_)*se_
    return [(q_ not in truth[j_], abs(b_[k_] - T[q_, j_]) <= hw[k_], 2*hw[k_]) for k_, q_ in enumerate(S)]
for sigma in [.03, .15]:
    for rep in range(300):
        tr = rng.choice(len(X), 80, replace=False); A = X[tr]; Z = Y[tr] + sigma*rng.normal(size=(80, 3)); perm = rng.permutation(80); h1, h2 = perm[:40], perm[40:]
        for j in range(3):
            for sp, hit, w_ in ci_hits(A, Z[:, j], A, Z[:, j], j): rowsC.append(dict(sigma=sigma, method="naive (select and estimate on same 80)", spurious=sp, covered=hit, width=w_))
            for sp, hit, w_ in ci_hits(A[h1], Z[h1, j], A[h2], Z[h2, j], j): rowsC.append(dict(sigma=sigma, method="sample splitting (40 + 40)", spurious=sp, covered=hit, width=w_))
TC = pd.DataFrame(rowsC)
summC = TC.groupby(["sigma", "method"]).agg(intervals=("covered", "size"), coverage_all=("covered", "mean"), spurious_terms=("spurious", "sum"), mean_width=("width", "mean"))
summC["coverage_spurious"] = TC[TC.spurious].groupby(["sigma", "method"]).covered.mean(); summC["coverage_true_terms"] = TC[~TC.spurious].groupby(["sigma", "method"]).covered.mean()
print("Table C — 95% interval coverage for selected meta-law terms"); print(summC.round(3).to_string())
'''),
M(r"""
### 4.4 Part D — effect heredity as a grammar constraint (H3)
Seed 2823; 100 replicates per noise level, random split. Forward BIC with:
- no constraint (original);
- **weak heredity:** an interaction or square needs at least one parent present;
- **strong heredity:** all parents present.

Also the original's described "interaction trap": $y = ab$ on balanced binary ±1 descriptors (n = 80, σ = 0.1).
"""),
C(r'''
PARENTS = {4: (1,), 5: (2,), 6: (3,), 7: (1, 2), 8: (1, 3), 9: (2, 3)}
def forward_h(A, y, mode):
    S = [0]
    ok = lambda j_, S_: j_ not in PARENTS or (all if mode == "strong" else any)(q_ in S_ for q_ in PARENTS[j_])
    while True:
        cand = [j_ for j_ in range(A.shape[1]) if j_ not in S and ok(j_, S)]
        if not cand: break
        j_ = min(cand, key=lambda j__: score(A, y, S + [j__]))
        if score(A, y, S + [j_]) >= score(A, y, S) - 1e-10: break
        S.append(j_)
    return S
rng = np.random.default_rng(2823); rowsD = []
for sigma in [.03, .15]:
    for rep in range(100):
        tr = rng.choice(len(X), 80, replace=False); te = np.setdiff1d(np.arange(len(X)), tr); A = X[tr]; Z = Y[tr] + sigma*rng.normal(size=(80, 3))
        for mode in ["none (original)", "weak heredity", "strong heredity"]:
            ss = [forward(A, Z[:, j]) if mode.startswith("none") else forward_h(A, Z[:, j], mode.split()[0]) for j in range(3)]
            pred = np.column_stack([X[te][:, S]@fit(A, Z[:, j], S) for j, S in enumerate(ss)])
            rowsD.append(dict(sigma=sigma, grammar=mode, exact=[set(s_) for s_ in ss] == truth, misses=sum(len(truth[j] - set(ss[j])) for j in range(3)),
                              false_inclusions=sum(len(set(ss[j]) - truth[j]) for j in range(3)), rmse=np.sqrt(np.mean((pred - Y[te])**2))))
TD = pd.DataFrame(rowsD); summD = TD.groupby(["sigma", "grammar"]).mean(numeric_only=True)
print("Table D1 — heredity-constrained selection on the original meta-law"); print(summD.round(4).to_string())
rng2 = np.random.default_rng(2824); ab_ = rng2.choice([-1., 1.], size=(80, 2)); Xb = np.column_stack([np.ones(80), ab_[:, 0], ab_[:, 1], np.zeros(80), np.ones(80), np.ones(80), np.zeros(80), ab_[:, 0]*ab_[:, 1], np.zeros(80), np.zeros(80)])
yb = ab_[:, 0]*ab_[:, 1] + .1*rng2.normal(size=80); keep = [0, 1, 2, 7]
print("\nInteraction trap, y = ab on balanced ±1 descriptors: correlation of y with a, b:", np.round([np.corrcoef(yb, ab_[:, 0])[0, 1], np.corrcoef(yb, ab_[:, 1])[0, 1]], 3))
def forward_small(A, y, mode):
    S_ = [0]
    while True:
        cand = [j_ for j_ in [1, 2, 3] if j_ not in S_ and (j_ != 3 or mode == "none" or (all if mode == "strong" else any)(q_ in S_ for q_ in (1, 2)))]
        if not cand: break
        j_ = min(cand, key=lambda j__: score(A, y, S_ + [j__]))
        if score(A, y, S_ + [j_]) >= score(A, y, S_) - 1e-10: break
        S_.append(j_)
    return S_
for mode in ["none", "weak", "strong"]:
    S_ = forward_small(Xb[:, keep], yb, mode)
    print(f"  {mode:6s} grammar selects:", [["1", "a", "b", "ab"][k_] for k_ in S_])
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Part B:"),
C(r'''
print(summB[["exact_joint", "false_inclusions", "misses", "rmse"]].unstack("selector").round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for j, split in enumerate(['random', 'blocked']):
    R = np.array([r[1:] for r in rows if r[0] == split])
    for k, label in enumerate(['Forward BIC', 'Full OLS', 'Additive OLS']): ax[j].plot(R[:, 0], R[:, k + 1], '-o', label=label)
    ax[j].set(title=split, xlabel='training noise SD', ylabel='mean held-out RMSE'); ax[j].legend(fontsize=7)
for j, split in enumerate(['random', 'blocked']):
    im = ax[2 + j].imshow(supports[split, .15], vmin=0, vmax=1, aspect='auto'); ax[2 + j].set(yticks=range(10), yticklabels=names, xticks=range(3), xticklabels=['c0', 'c1', 'c2'], title=split + ' selection frequency (σ=0.15)')
fig.colorbar(im, ax=ax[3], label='frequency', fraction=.05, pad=.02); fig.suptitle("Fig. 1 — MCI-028 as originally executed"); savefig("MCI-028_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — False inclusions and remedies (H1)"),
C(r'''
CS = {"BIC (original)": "#4C72B0", "EBIC γ=1": "#DD8452", "stability selection": "#55A868"}
fig, ax = plt.subplots(1, 3, figsize=(16, 3.9)); cells_ = [f"{s_}\nσ={g_}" for s_, g_ in summB.xs("BIC (original)", level="selector").index]; xx_ = np.arange(4); w_ = .26
for k_, (nm, col) in enumerate(CS.items()):
    g = summB.xs(nm, level="selector"); off = (k_ - 1)*w_
    ax[0].bar(xx_ + off, g.exact_joint.values, w_, color=col, label=nm); ax[1].bar(xx_ + off, g.false_inclusions.values, w_, color=col); ax[1].bar(xx_ + off, -g.misses.values, w_, color=col, alpha=.5, hatch="//")
    ax[2].bar(xx_ + off, g.rmse.values, w_, color=col)
for a_, t_ in zip(ax, ["exact joint recovery", "false inclusions (up) / misses (down, hatched)", "held-out RMSE"]): a_.set_xticks(xx_, cells_, fontsize=8); a_.set_title(t_)
ax[1].axhline(0, color="k", lw=.8); ax[0].legend(fontsize=8); ax[0].set_ylim(0, 1.05)
fig.suptitle("Fig. 2 — 100 replicates per cell"); savefig("MCI-028_fig2_remedies")
'''),
interp("F2", I),
M("### Figure 3 — Post-selection intervals (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, sg in zip(ax, [.03, .15]):
    g = summC.loc[sg]; xx_ = np.arange(len(g)); a_.bar(xx_ - .2, g.coverage_true_terms, .4, color="#4C72B0", label="true terms"); a_.bar(xx_ + .2, g.coverage_spurious.fillna(0), .4, color="#C44E52", label="spurious terms")
    a_.axhline(.95, color="grey", ls=":"); a_.set_xticks(xx_, [m_.split(" (")[0] for m_ in g.index]); a_.set_title(f"σ = {sg}"); a_.legend(fontsize=8)
ax[0].set_ylabel("coverage of nominal 95% intervals")
fig.suptitle("Fig. 3 — 300 replicates × 3 coefficients per panel"); savefig("MCI-028_fig3_postselection")
'''),
interp("F3", I),
M("### Figure 4 — Effect heredity (H3)"),
C(r'''
CG = {"none (original)": "#4C72B0", "weak heredity": "#DD8452", "strong heredity": "#C44E52"}
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for k_, (gm, col) in enumerate(CG.items()):
    g = summD.xs(gm, level="grammar")
    for a_, colname in zip(ax, ["exact", "misses", "rmse"]): a_.bar(np.arange(2) + (k_ - 1)*.26, g[colname].values, .26, color=col, label=gm)
for a_, t_ in zip(ax, ["exact joint recovery", "true terms missed (of 9)", "held-out RMSE (log)"]): a_.set_xticks(range(2), ["σ = 0.03", "σ = 0.15"]); a_.set_title(t_)
ax[2].set_yscale("log"); ax[0].legend(fontsize=8)
fig.suptitle("Fig. 4 — A grammar the truth violates cannot be overcome by data"); savefig("MCI-028_fig4_heredity")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: an out-of-dictionary cubic that vanishes on the blocked levels (two-world distance 1.26), and the interaction trap (now executed in Part D). Added: correct selection *fails* to be exact because of false inclusions; selected spurious terms come with confident intervals; a heredity grammar excludes the truth."),
C(r'''
print(summC[["coverage_spurious", "spurious_terms"]].round(3).to_string()); print(); print(summD[["exact", "misses"]].round(3).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, 2.3.5) matched every printed value exactly except the version line. Part A reproduces it here. Note: the original's own previous-stage audit honestly reported "exact text match = False" for MCI-027, consistent with the round-off found in that notebook.

**Strengths of the original.**
- Selection, prediction and exact-recovery are reported separately.
- Paired comparison with full and additive OLS.
- A clean minimax counterexample; a candid statement that the dictionary contains the truth.

**Findings**
1. *Low exact recovery is unexplained in the original.* It is due to BIC false inclusions (≈ 1 spurious term per replicate), predictable from the χ² argument. EBIC and stability selection fix most of it.
2. *No inference for the selected meta-law.* Naive intervals give spurious terms 0% coverage; splitting restores validity at the cost of power.
3. *The interaction trap is described but not run,* and the original's own meta-law violates heredity, so any heredity-based grammar would fail on it.
4. *Not new:* BIC/EBIC, stability selection, post-selection inference, effect heredity.
5. *The previous-stage audit was a text claim* (honestly reporting a mismatch). In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; the same forward routine in Parts B–D) |
| No oracle in selection | All selectors use training data only; thresholds fixed in advance (γ = 1, π = 0.7) |
| Standard baseline | Full OLS, additive OLS (original); EBIC, stability selection |
| Misses and false discoveries | Both counted per replicate |
| Uncertainty, seeds, saved figures | 100–300 replicates; seeds 28, 2821–2824 |

**Limitations.**
- Gridded descriptors; the true terms are in the dictionary.
- Stability threshold not tuned; one dictionary size.
- Splitting halves the sample (wider intervals, more misses); PoSI-type simultaneous intervals not computed.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Berk, R., Brown, L., Buja, A., Zhang, K., & Zhao, L. (2013). Valid post-selection inference. *The Annals of Statistics, 41*(2), 802–837. https://doi.org/10.1214/12-AOS1077
- Chen, J., & Chen, Z. (2008). Extended Bayesian information criteria for model selection with large model spaces. *Biometrika, 95*(3), 759–771. https://doi.org/10.1093/biomet/asn034
- Cox, D. R. (1975). A note on data-splitting for the evaluation of significance levels. *Biometrika, 62*(2), 441–444. https://doi.org/10.1093/biomet/62.2.441
- Hamada, M., & Wu, C. F. J. (1992). Analysis of designed experiments with complex aliasing. *Journal of Quality Technology, 24*(3), 130–137. https://doi.org/10.1080/00224065.1992.11979383
- Meinshausen, N., & Bühlmann, P. (2010). Stability selection. *Journal of the Royal Statistical Society: Series B, 72*(4), 417–473. https://doi.org/10.1111/j.1467-9868.2010.00740.x
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2), 461–464. https://doi.org/10.1214/aos/1176344136

**MCI records.** Audit: `quarantine/MCI-028/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-010 (SINDy selection), MCI-014 (selection optimism, Cox splitting), MCI-026 (libraries), MCI-027 (meta-law misspecification).
"""),
]
