from common import *

def cells(I):
    return [
identity("MCI-045", "Optimal Experimental Design and Its Fundamental Limitations", "MCI-045_Optimal_Experimental_Design_and_Its_Fundamental_Limitations.ipynb",
         "Does locally maximal coverage improvement yield globally good experimental designs, and what changes when observations have unequal costs or must be added sequentially?",
         {"pillar": "II — Reducing ignorance (design under budgets)",
          "provenance": "Stage 45 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-045 casts design for the Lipschitz certificate $U(S) = \epsilon + L\max_x d(x,S)$ as the metric k-center problem.

**Results in the original.**
1. **Greedy is a 2-approximation.** Farthest-first insertion is within a factor 2 of optimal (Gonzalez, 1985). On 300 random 12-point instances with k = 3:
   - the first-start greedy averages 1.31× optimal;
   - best-of-12 starts averages 1.07× and is optimal in 46% of instances;
   - random designs reach 3.14×.
2. **Optimal designs need not be nested.** On [0, 1] the 1-point optimum {0.5} is not contained in the 2-point optimum {0.25, 0.75}.
3. **Unequal costs break the cost-naive greedy.** A family with an expensive far endpoint makes the greedy radius m times the optimum.

**Open points.**
- Do *cost-aware* rules repair the failure?
- How much does cheap local search add to greedy?
- How often are optimal designs nested at all? Sequential experimentation forces nesting.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Cost-aware design.* On random budgeted instances, the Hochbaum–Shmoys algorithm (3-approximation) and a gain-per-cost greedy stay close to the exact optimum. The cost-naive greedy is markedly worse on average, not only on the adversarial family. | Test |
| **H2** | *Local search.* One-swap local search started from the best greedy design reaches the exact k-center optimum in most random instances and closes most of the remaining gap. | Test |
| **H3** | *Nestedness.* Exact optimal designs for consecutive budgets k, k+1 are rarely nested. A nested (sequential) greedy design is therefore regularly worse than the per-budget optimum, by up to the factor 2 the theory allows. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
- *k-center:* choose $S \subseteq X$ with $|S| = k$ to minimise $r(S) = \max_x \min_{s\in S} d(x,s)$.
- *Farthest-first:* gives $r \le 2r^*$ (Gonzalez, 1985); the factor is tight.
- *Certificate:* the excess $L\,r_g$ is at most twice optimal.

### 2.2 Budgeted (knapsack/weighted) center (H1)
Each site has a cost $c_x$, and the selection must satisfy $\sum_{s\in S} c_s \le B$. Hochbaum & Shmoys (1986) give a 3-approximation that is best possible unless P = NP. Their rule, for a candidate radius r:
1. Repeatedly take an uncovered point v.
2. Open the cheapest site within r of v.
3. Mark everything within 2r of v as covered.

If the total cost is at most B, the radius is ≤ 3r, and the smallest such r among pairwise distances gives the guarantee.

Comparators:
- **cost-naive greedy** (original rule: farthest affordable point);
- **gain-per-cost greedy** (the point maximising radius reduction per unit cost);
- **exact optimum** by enumeration.

### 2.3 Local search (H2)
**One-swap:** replace one chosen site by one unchosen site if this lowers the radius, and repeat until no swap improves. Local optima can be suboptimal; the question is empirical.

### 2.4 Nestedness (H3)
A sequential experimenter commits to $S_1 \subset S_2 \subset \dots$. Farthest-first is 2-competitive simultaneously for every k (Gonzalez' argument applies at each step). The per-budget optima $S_k^*$ need not form a chain. Measured: how often $S_k^* \subset S_{k+1}^*$ for some optimal choice, and the ratio $r(\text{nested}_k)/r_k^*$.

*Status: §2.1–2.2 established (Gonzalez, 1985; Hochbaum & Shmoys, 1986); §2.3–2.4 computed here.*
"""),
M("## 3. Conceptual illustration\nLeft: the original's cost trap — the expensive far endpoint swallows the budget. Right: optimal 1-, 2- and 3-point designs on [0, 1] are not nested."),
C(SETUP),
C(r'''
import scipy, itertools, platform
from scipy.spatial.distance import cdist
print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4)); m0 = 6; x0 = np.arange(2*m0 + 1)
ax[0].scatter(x0, np.zeros_like(x0), s=np.r_[np.full(2*m0, 30), 200], c=["#4C72B0"]*(2*m0) + ["#C44E52"]); ax[0].plot([0, 2*m0], [.3, .3], "s", color="#DD8452", label="cost-naive: {0, 2m} (radius m)")
ax[0].plot(list(range(0, 2*m0, 2)) + [2*m0 - 1], [-.3]*(m0 + 1), "^", color="#55A868", label="optimal: {0, 2, …, 2m−2, 2m−1} (radius 1)"); ax[0].set(ylim=(-1, 1), yticks=[], xlabel="site (large red: cost m)", title=f"Cost trap, m = {m0}, budget m + 1"); ax[0].legend(fontsize=8)
for k_, y_ in zip([1, 2, 3], [.6, 0, -.6]): ax[1].plot((np.arange(k_) + .5)/k_, np.full(k_, y_), "o", ms=9, label=f"optimal k = {k_}")
ax[1].set(xlim=(0, 1), ylim=(-1, 1), yticks=[], xlabel="x", title="Optimal designs are not nested"); ax[1].legend(fontsize=8); savefig("MCI-045_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-045 experiment (H0)
Code copied from the original (seed 45), with plot commands moved to Figure 1.
"""),
C(r'''
rng=np.random.default_rng(45)
def radius(D,S): return D[:,S].min(axis=1).max()
def greedy(D,k,start):
    S=[start]
    while len(S)<k:
        v=D[:,S].min(axis=1); v[S]=-1
        S.append(int(np.argmax(v)))
    return S
comb=np.array(list(itertools.combinations(range(12),3)))
rows=[]
for trial in range(300):
    X=rng.random((12,2)); D=cdist(X,X)
    vals=D[:,comb].min(axis=2).max(axis=0); opt=vals.min(); Sopt=comb[vals.argmin()]
    g=np.array([radius(D,greedy(D,3,s)) for s in range(12)])
    rand=radius(D,rng.choice(12,3,replace=False))
    rows.append([g[0]/opt,g.min()/opt,g.max()/opt,rand/opt])
    if trial==0: example=(X,D,Sopt,greedy(D,3,0))
R=np.array(rows)
print('300 instances, exact subsets', len(comb)*300, 'greedy runs', 300*12)
for name,v in zip(['first','best of 12','worst of 12','random'],R.T):
    print(name, 'mean',v.mean(),'median',np.median(v),'max',v.max(),'optimal fraction',np.mean(np.isclose(v,1)))
assert R[:,:3].max()<=2+1e-12
for m in [2,4,8,16,32]:
    x=np.arange(2*m+1); D=np.abs(x[:,None]-x); cost=np.ones(len(x),int);cost[-1]=m
    S=[0,len(x)-1]; T=list(range(0,2*m,2))+[2*m-1]
    assert cost[S].sum()==cost[T].sum()==m+1
    print('m',m,'greedy radius',radius(D,S),'optimal radius',radius(D,T))
for m in [2,3,4,5]:
    x=np.arange(2*m+1); D=np.abs(x[:,None]-x); cost=np.ones(len(x),int);cost[-1]=m
    feasible=[(0,)+s for k in range(len(x)) for s in itertools.combinations(range(1,len(x)),k) if cost[list((0,)+s)].sum()<=m+1]
    assert min(radius(D,list(s)) for s in feasible)==1
print('Exact cost enumeration passed for m=2..5')
'''),
M(r"""
### 4.2 Part B — cost-aware design (H1)
300 random instances (seed 4511): 12 sites uniform in the unit square, integer costs uniform on {1, 2, 3}, budget B = 6. The exact optimum is found by enumerating all affordable subsets. All heuristics start from the best affordable single site (exact 1-center).
- **cost-naive greedy:** add the farthest affordable site.
- **gain-per-cost greedy:** add the affordable site with the largest radius reduction per unit cost.
- **Hochbaum–Shmoys:** smallest feasible r over pairwise distances.

Also: the original adversarial family under each rule, m = 2…32.
"""),
C(r'''
def exact_budget(D, cost, B):
    best = (np.inf, None); n_ = len(cost)
    for k_ in range(1, n_ + 1):
        for S_ in itertools.combinations(range(n_), k_):
            if cost[list(S_)].sum() <= B:
                r_ = D[:, list(S_)].min(1).max()
                if r_ < best[0]: best = (r_, S_)
    return best
def start_site(D, cost, B):
    ok = np.flatnonzero(cost <= B); return int(ok[np.argmin(D[:, ok].max(0))])
def naive_greedy(D, cost, B, s0=None):
    S_ = [start_site(D, cost, B) if s0 is None else s0]; spent = cost[S_].sum()
    while True:
        v = D[:, S_].min(1).copy(); v[S_] = -1; v[cost > B - spent] = -1
        if v.max() <= 0: return S_
        j = int(v.argmax()); S_.append(j); spent += cost[j]
def ratio_greedy(D, cost, B, s0=None):
    S_ = [start_site(D, cost, B) if s0 is None else s0]; spent = cost[S_].sum()
    while True:
        r0 = D[:, S_].min(1).max(); best_, bj = 0., None
        for j in range(len(cost)):
            if j in S_ or cost[j] > B - spent: continue
            g_ = (r0 - np.minimum(D[:, S_].min(1), D[:, j]).max())/cost[j]
            if g_ > best_ + 1e-15: best_, bj = g_, j
        if bj is None: return S_
        S_.append(bj); spent += cost[bj]
def hochbaum_shmoys(D, cost, B):
    for r_ in np.unique(D):
        U_ = list(range(len(cost))); S_ = []
        while U_:
            v = U_[0]; nb = np.flatnonzero(D[v] <= r_ + 1e-12); u = int(nb[np.argmin(cost[nb])]); S_.append(u)
            U_ = [x_ for x_ in U_ if D[v, x_] > 2*r_ + 1e-12]
        if cost[S_].sum() <= B: return S_
rngB = np.random.default_rng(4511); rowsB = []
for t_ in range(300):
    X_ = rngB.random((12, 2)); D_ = cdist(X_, X_); c_ = rngB.integers(1, 4, 12); opt_ = exact_budget(D_, c_, 6)[0]
    rad = lambda S_: D_[:, S_].min(1).max()
    rowsB.append(dict(naive=rad(naive_greedy(D_, c_, 6))/opt_, ratio=rad(ratio_greedy(D_, c_, 6))/opt_, HS=rad(hochbaum_shmoys(D_, c_, 6))/opt_))
TB = pd.DataFrame(rowsB)
summB = pd.DataFrame({k_: dict(mean=v_.mean(), median=v_.median(), p95=v_.quantile(.95), max=v_.max(), optimal_frac=np.mean(np.isclose(v_, 1))) for k_, v_ in TB.items()}).T
print("Table B1 — radius / exact optimum, 300 budgeted instances (12 sites, costs 1–3, B = 6)"); print(summB.round(4).to_string())
rowsB2 = []
for m_ in [2, 4, 8, 16, 32]:
    x_ = np.arange(2*m_ + 1).astype(float); D_ = np.abs(x_[:, None] - x_); c_ = np.ones(len(x_), int); c_[-1] = m_; B_ = m_ + 1
    rowsB2.append(dict(m=m_, naive_from_0=D_[:, naive_greedy(D_, c_, B_, s0=0)].min(1).max(), ratio_from_0=D_[:, ratio_greedy(D_, c_, B_, s0=0)].min(1).max(), HS=D_[:, hochbaum_shmoys(D_, c_, B_)].min(1).max(), optimum=1.))
print("\nTable B2 — the original's cost trap (start fixed at site 0 for the greedy rules, as in the original)"); print(pd.DataFrame(rowsB2).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — one-swap local search (H2)
300 fresh equal-cost instances (12 sites, k = 3, seed 4521). Starting points: the best-of-12 greedy and a single random design. One-swap local search runs to a local optimum. Reported: ratio to the exact optimum, the fraction of instances reaching the optimum, and the number of swaps.
"""),
C(r'''
def one_swap(D, S_):
    S_ = list(S_); r0 = D[:, S_].min(1).max(); swaps = 0; improved = True
    while improved:
        improved = False
        for i_ in range(len(S_)):
            for j in range(len(D)):
                if j in S_: continue
                T_ = S_.copy(); T_[i_] = j; r1 = D[:, T_].min(1).max()
                if r1 < r0 - 1e-12: S_, r0, swaps, improved = T_, r1, swaps + 1, True; break
            if improved: break
    return S_, r0, swaps
rngC = np.random.default_rng(4521); rowsC = []
for t_ in range(300):
    X_ = rngC.random((12, 2)); D_ = cdist(X_, X_); vals_ = D_[:, comb].min(axis=2).max(axis=0); opt_ = vals_.min()
    gs = [greedy(D_, 3, s_) for s_ in range(12)]; gb = gs[int(np.argmin([radius(D_, g_) for g_ in gs]))]
    _, rg, sw = one_swap(D_, gb); _, rr, sw2 = one_swap(D_, list(rngC.choice(12, 3, replace=False)))
    rowsC.append(dict(greedy_best=radius(D_, gb)/opt_, greedy_plus_swap=rg/opt_, random_plus_swap=rr/opt_, swaps_from_greedy=sw, swaps_from_random=sw2))
TCt = pd.DataFrame(rowsC)
summC = pd.DataFrame({k_: dict(mean=TCt[k_].mean(), max=TCt[k_].max(), optimal_frac=np.mean(np.isclose(TCt[k_], 1))) for k_ in ["greedy_best", "greedy_plus_swap", "random_plus_swap"]}).T
print("Table C — local search, 300 instances (12 sites, k = 3)"); print(summC.round(4).to_string()); print("mean swaps from greedy / random:", TCt.swaps_from_greedy.mean().round(2), TCt.swaps_from_random.mean().round(2))
'''),
M(r"""
### 4.4 Part D — are optimal designs nested? (H3)
200 instances (seed 4531), 20 sites in the unit square, k = 1…6, exact optima by enumeration (all optimal subsets kept, with ties within 1e-12). Reported:
- **nested optimum:** the fraction of instances in which some optimal $S_k^*$ is contained in some optimal $S_{k+1}^*$;
- **nested greedy:** the ratio $r(\text{greedy}_k)/r_k^*$ for the farthest-first sequence started at the exact 1-center.
"""),
C(r'''
rngD = np.random.default_rng(4531); K_ = 6; rowsD = []
combs = {k_: np.array(list(itertools.combinations(range(20), k_))) for k_ in range(1, K_ + 1)}
for t_ in range(200):
    X_ = rngD.random((20, 2)); D_ = cdist(X_, X_); opts = {}
    for k_ in range(1, K_ + 1):
        v_ = D_[:, combs[k_]].min(axis=2).max(axis=0); r_ = v_.min(); opts[k_] = (r_, [set(c_) for c_ in combs[k_][v_ <= r_ + 1e-12]])
    seq = greedy(D_, K_, int(list(opts[1][1][0])[0]))
    for k_ in range(1, K_ + 1):
        row = dict(inst=t_, k=k_, greedy_ratio=radius(D_, seq[:k_])/opts[k_][0])
        if k_ < K_: row["nested_opt"] = any(a_ <= b_ for a_ in opts[k_][1] for b_ in opts[k_ + 1][1])
        rowsD.append(row)
TD = pd.DataFrame(rowsD)
summD = TD.groupby("k").agg(nested_opt_frac=("nested_opt", "mean"), greedy_ratio_mean=("greedy_ratio", "mean"), greedy_ratio_p95=("greedy_ratio", lambda v: v.quantile(.95)), greedy_ratio_max=("greedy_ratio", "max"), greedy_optimal_frac=("greedy_ratio", lambda v: np.mean(np.isclose(v, 1))))
print("Table D — nestedness of exact optima and nested greedy, 200 instances (20 sites)"); print(summD.round(4).to_string())
chain = TD[TD.k < K_].groupby("inst").nested_opt.all().mean(); print("instances whose optima form a chain for all k = 1..6:", round(chain, 4))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(summB.round(4).to_string()); print(); print(summC.round(4).to_string()); print(); print(summD.round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.9)); X_, D_, O_, G_ = example
ax[0].scatter(*X_.T, s=15, color="grey"); ax[0].scatter(*X_[O_].T, marker="x", s=90, color="#55A868", label=f"exact optimum (r = {radius(D_, O_):.3f})"); ax[0].scatter(*X_[G_].T, marker="+", s=110, color="#C44E52", label=f"greedy start 0 (r = {radius(D_, G_):.3f})")
ax[0].set(aspect="equal", title="Instance 0, k = 3"); ax[0].legend(fontsize=7)
ax[1].boxplot(R, tick_labels=["first", "best of 12", "worst of 12", "random"]); ax[1].axhline(2, ls="--", color="k", label="greedy guarantee"); ax[1].set(ylabel="radius / optimum", title="300 instances"); ax[1].legend(fontsize=7)
mm_ = np.array([2, 4, 8, 16, 32]); ax[2].plot(mm_, mm_, "o-", label="cost-naive greedy"); ax[2].plot(mm_, np.ones_like(mm_), "s-", label="optimal"); ax[2].set(xlabel="m", ylabel="covering radius", title="Cost trap"); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-045 as originally executed"); savefig("MCI-045_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Cost-aware design (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].boxplot([TB.naive, TB.ratio, TB.HS], tick_labels=["cost-naive greedy", "gain-per-cost greedy", "Hochbaum–Shmoys"]); ax[0].axhline(3, ls=":", color="k", label="H–S guarantee 3"); ax[0].axhline(1, color="grey", lw=.6)
ax[0].set(ylabel="radius / exact optimum", title="300 random budgeted instances"); ax[0].legend(fontsize=8)
t2 = pd.DataFrame(rowsB2); ax[1].plot(t2.m, t2.naive_from_0, "o-", color="#C44E52", label="cost-naive greedy"); ax[1].plot(t2.m, t2.ratio_from_0, "s-", color="#55A868", label="gain-per-cost greedy"); ax[1].plot(t2.m, t2.HS, "^-", color="#4C72B0", label="Hochbaum–Shmoys")
ax[1].plot(t2.m, t2.optimum, "k:", label="optimum"); ax[1].set(xscale="log", yscale="log", xlabel="m", ylabel="radius", title="Original cost trap"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — Cost-aware rules remove the cost trap"); savefig("MCI-045_fig2_costs")
'''),
interp("F2", I),
M("### Figure 3 — Local search (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4)); ax.boxplot([TCt.greedy_best, TCt.greedy_plus_swap, TCt.random_plus_swap], tick_labels=["best-of-12 greedy", "greedy + 1-swap", "random + 1-swap"])
ax.axhline(1, color="grey", lw=.6); ax.set(ylabel="radius / exact optimum", title="300 instances, k = 3")
fig.suptitle("Fig. 3 — One-swap local search on top of greedy"); savefig("MCI-045_fig3_swap")
'''),
interp("F3", I),
M("### Figure 4 — Nestedness (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].bar(summD.index[:-1], summD.nested_opt_frac[:-1], color="#4C72B0"); ax[0].set(xlabel="k", ylabel="fraction with S*_k ⊂ S*_{k+1}", ylim=(0, 1), title="Are consecutive optima nested?")
ax[1].plot(summD.index, summD.greedy_ratio_mean, "o-", label="mean"); ax[1].plot(summD.index, summD.greedy_ratio_p95, "s--", label="95th percentile"); ax[1].plot(summD.index, summD.greedy_ratio_max, "^:", label="max"); ax[1].axhline(2, color="k", ls=":", lw=.8)
ax[1].set(xlabel="k", ylabel="nested greedy / per-k optimum", title="Price of sequential (nested) design"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — Sequential designs pay for nesting"); savefig("MCI-045_fig4_nested")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples hold (tight factor 2 on {0, 1, 2}; non-nested optima on [0, 1]; the cost trap). Added: the worst instances found for each heuristic in Parts B–D."),
C(r'''
for k_ in ["naive", "ratio", "HS"]: print(f"worst {k_}: ratio {TB[k_].max():.3f}")
print("worst greedy + 1-swap:", round(TCt.greedy_plus_swap.max(), 3), "| worst nested greedy (any k):", round(TD.greedy_ratio.max(), 3))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A correct 2-approximation proof and tight example.
- Exact enumeration on 300 instances.
- A clean non-nestedness example.
- A cost counterexample verified by exhaustive enumeration.
- Correctly limits its claim: "not a lower bound for all cost-aware algorithms".

**Findings.**
1. *Cost-aware rules work.* Both Hochbaum–Shmoys and gain-per-cost greedy avoid the trap.
2. *Local search closes most of the greedy gap cheaply.*
3. *Non-nestedness is the rule rather than the exception for exact optima.* Sequential design pays a measurable premium.
4. *Text-only audit statement* about MCI-044. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Heuristics never see the optimum; it is used for evaluation only |
| Standard baseline | Exact enumeration; Gonzalez; Hochbaum–Shmoys |
| Misses and false discoveries | Not applicable (design quality); worst cases reported |
| Uncertainty, seeds, saved figures | 200–300 instances per part; seeds 45, 4511, 4521, 4531 |

**Limitations.**
- Small instances (12–20 sites) so that exact optima are available.
- Random uniform sites; finite candidate sets (continuous domains need the probe correction of MCI-043).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science, 38*, 293–306. https://doi.org/10.1016/0304-3975(85)90224-5
- Hochbaum, D. S., & Shmoys, D. B. (1986). A unified approach to approximation algorithms for bottleneck problems. *Journal of the ACM, 33*(3), 533–550. https://doi.org/10.1145/5925.5933

**MCI records.** Audit: `quarantine/MCI-045/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-023 (allocation), MCI-042 (adaptive nested designs), MCI-043 (covering geometry).
"""),
]
