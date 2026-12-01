from common import *

def cells(I):
    return [
identity("MCI-024", "Discovery Leverage", "MCI-024_Discovery_Leverage.ipynb",
         "Can the downstream value that a discovery enables improve how discovery projects are prioritised?",
         {"pillar": "II — Reducing ignorance (prioritising projects on a dependency network)",
          "provenance": "Stage 24 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-024 models projects as nodes with values $v_j$, linked by enabling edges that are "live" independently with probability $q_{ij}$. A successful seed activates everything reachable from it. Leverage is the expected value reached, $F(S) = \mathbb E\bigl[\sum_{j \in R(S)} v_j\bigr]$. On a six-node toy graph the original:
- compares direct value, a one-hop score and the multi-hop single-seed value;
- solves a two-seed portfolio exactly by enumeration;
- checks submodularity on all 1,458 subset pairs;
- records two counterexamples: the cost-ratio greedy failure, and AND-type synergy breaking submodularity (the latter in words only).

**Literature check.** The model is the independent-cascade (live-edge) model of influence maximisation. There, $F$ is monotone submodular, and greedy marginal-gain selection achieves $1 - 1/e$ under a cardinality constraint (Nemhauser, Wolsey & Fisher, 1978; Kempe, Kleinberg & Tardos, 2003). Kempe et al. also report that greedy selection beats degree- and distance-centrality heuristics in experiments. The original acknowledges this background and claims no novelty. Its evidence, however, is a single hand-chosen six-node graph on which greedy is trivially exact. Three questions are open:
1. How do the original's scores rank on graphs it did not choose?
2. Is leverage-based planning robust to wrong edge probabilities?
3. Does the AND-gate concern matter in practice?

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Scale.* On random layered dependency graphs, marginal greedy is near-optimal. Ranking by single-seed multi-hop value is clearly worse because it ignores overlap, the one-hop score worse again, and direct value worst. The toy result that static multi-hop scores *below* direct value is not representative. | Test |
| **H2** | *Wrong edge probabilities.* Planning with mis-estimated $q$ (logit noise, over- or under-confidence) costs leverage-based policies a few percent, but they remain far better than ignoring the network. | Test |
| **H3** | *Synergy.* When downstream nodes require all their prerequisites (AND gates) and only upstream projects can be funded, $F$ has supermodular pairs. Greedy then becomes suboptimal more often and can lose substantially in individual graphs. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Leverage as coverage (established)
For a fixed live-edge world ω and fixed seed outcomes, $R_\omega(S) = \bigcup_{i \in S,\ \text{seed } i \text{ succeeds}} R_\omega(i)$, and $\sum_{j \in R_\omega(S)} v_j$ is a weighted coverage function: monotone and submodular. Expectation preserves both properties, so greedy guarantees $F(S_{\mathrm{greedy}}) \ge (1 - 1/e)\max_{|S| = k} F(S)$ (Nemhauser et al., 1978; Kempe et al., 2003).

### 2.2 Why single-seed ranking fails
Ranking by $F(\{i\})$ treats the seeds' contributions as additive, but $F(\{i, j\}) = F(\{i\}) + F(\{j\}) - \text{overlap}$. Two highly ranked seeds that reach the same descendants waste budget. In the toy graph, B and C are ranked first and second, but C is downstream of B; that pair is worth 20.39, below the direct-value pair (23.0).

### 2.3 AND gates (H3)
If node $j$ activates only when *all* its parents are active and their edges are live, then in a fixed world $R_\omega(S)$ is no longer a union of per-seed sets. For parents $a, b$ of an AND node,
$$F(\{a, b\}) - F(\{a\}) > F(\{b\}) - F(\{\emptyset\}) = F(\{b\}),$$
which violates submodularity. The greedy guarantee no longer applies. Whether this matters depends on how often the best portfolio needs a synergy that no single seed reveals.

### 2.4 Experimental design (D-011)
- **Graphs.** Random layered DAGs with 4 layers × 5 nodes. Each pair of consecutive-layer nodes is joined with probability $p_e$; edge probabilities $q \sim U(0.3, 0.9)$; values lognormal times $2^{\text{layer}}$ (deeper results are worth more); seed success $\sim U(0.5, 1)$.
- **Selection** uses 2,000 sampled worlds. The optimum is found by exhaustive enumeration of all $k$-sets *on these same worlds*.
- **Evaluation** uses 20,000 *fresh* worlds, so selection noise cannot flatter any policy, including the "optimum". All values are reported as ratios to the optimum's fresh-world value.

*Status: §2.1 established; §2.2–2.3 elementary; §2.4 experimental design.*
"""),
M("## 3. Conceptual illustration\nLeft: the original toy graph (one diamond). Right: overlap — two seeds whose reachable sets coincide add little."),
C(SETUP),
C(r'''
import itertools as it, platform
from scipy.special import expit, logit
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
pos = {"A": (0, 2), "B": (1, 1), "C": (2, 1.6), "D": (2, .4), "E": (3, 1), "F": (0, 0)}; vals = {"A": 9, "B": 2, "C": 3, "D": 3, "E": 14, "F": 8}
for s_, t_ in [("B", "C"), ("B", "D"), ("C", "E"), ("D", "E")]: ax[0].annotate("", xy=pos[t_], xytext=pos[s_], arrowprops=dict(arrowstyle="->", color="grey", lw=1.5)); ax[0].text((pos[s_][0] + pos[t_][0])/2, (pos[s_][1] + pos[t_][1])/2 + .08, "q=0.8", fontsize=7, color="grey")
for k_, (x_, y_) in pos.items(): ax[0].scatter(x_, y_, s=60*vals[k_], color="#4C72B0", alpha=.7, zorder=3); ax[0].text(x_, y_ - .32, f"{k_} (v={vals[k_]})", ha="center", fontsize=9)
ax[0].set_xlim(-.5, 3.5); ax[0].set_ylim(-.6, 2.4); ax[0].axis("off"); ax[0].set_title("Original toy graph (marker size ∝ value)")
th = np.linspace(0, 2*np.pi, 200)
for cx, col, lab in [(0, "#4C72B0", "reach of seed i"), (.5, "#C44E52", "reach of seed j")]: ax[1].fill(cx + np.cos(th), np.sin(th), alpha=.3, color=col, label=lab)
ax[1].text(.25, 0, "overlap\ncounted once", ha="center", fontsize=9); ax[1].set_aspect("equal"); ax[1].axis("off"); ax[1].legend(fontsize=8, loc="upper right"); ax[1].set_title("F({i,j}) = F({i}) + F({j}) − overlap")
savefig("MCI-024_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-024 experiment (H0)
Code copied from the original (seed 24), with plot commands moved to Figure 1. The variable `B` (budget) is kept as in the original.
"""),
C(r'''
print(platform.python_version(), np.__version__)
names = ['A', 'B', 'C', 'D', 'E', 'F']; v = np.array([9, 2, 3, 3, 14, 8.]); edges = [(1, 2, .8), (1, 3, .8), (2, 4, .8), (3, 4, .8)]
worlds = []
for bits in it.product([0, 1], repeat=len(edges)):
    prob = np.prod([q if b else 1 - q for b, (_, _, q) in zip(bits, edges)])
    reach = np.eye(len(v), dtype=bool)
    for b, (i, j, q) in zip(bits, edges):
        if b: reach[i, j] = True
    for j in range(len(v)): reach |= reach[:, j, None] & reach[None, j, :]
    worlds.append((prob, reach))
def F(S):
    return sum(prob*np.dot(reach[list(S)].any(axis=0), v) for prob, reach in worlds) if len(S) else 0.
assert abs(sum(p for p, _ in worlds) - 1) < 1e-12
one = v.copy()
for i, j, q in edges: one[i] += q*v[j]
full = np.array([F([i]) for i in range(len(v))])
for i in range(len(v)): print(names[i], 'direct', v[i], 'one-hop', round(one[i], 4), 'multi-hop', round(full[i], 4))
print('Diamond terminal probability', 1 - (1 - .8**2)**2, 'naive sum', 2*.8**2)
B = 2
sets = list(it.combinations(range(len(v)), B)); scores = np.array([F(s) for s in sets]); optimal = sets[np.argmax(scores)]
direct = tuple(np.argsort(-v)[:B]); static = tuple(np.argsort(-full)[:B]); onehop = tuple(np.argsort(-one)[:B]); greedy = []
for _ in range(B): greedy.append(max((i for i in range(len(v)) if i not in greedy), key=lambda i: F(greedy + [i]) - F(greedy)))
policies = {'Direct': direct, 'One-hop': onehop, 'Static multi-hop': static, 'Marginal greedy': greedy, 'Exact optimum': optimal}
for label, S in policies.items(): print(label, [names[i] for i in S], round(F(S), 6))
print('Random pair mean', scores.mean()); print('Pairs enumerated', len(sets))
allsets = [set(s) for k in range(len(v) + 1) for s in it.combinations(range(len(v)), k)]
cache = {frozenset(s): F(list(s)) for s in allsets}; checks = 0
for S in allsets:
    for T in allsets:
        if S <= T:
            for i in set(range(len(v))) - T:
                assert cache[frozenset(S | {i})] - cache[frozenset(S)] >= cache[frozenset(T | {i})] - cache[frozenset(T)] - 1e-10
                checks += 1
print('Submodularity checks', checks)
rng = np.random.default_rng(24); N = 30000
samples = rng.choice(len(worlds), N, p=[p for p, _ in worlds]); vals_ = np.array([np.dot(r[list(optimal)].any(axis=0), v) for _, r in worlds]); data = vals_[samples]
print('MC trials', N, 'mean', data.mean(), 'SE', data.std(ddof=1)/np.sqrt(N), 'exact', F(optimal))
cost = np.array([3, 2, 2]); val = np.array([5, 3, 3]); remaining = 4; chosen = []
for i in np.argsort(-val/cost):
    if cost[i] <= remaining: chosen.append(i); remaining -= cost[i]
feasible = [s for n in range(4) for s in it.combinations(range(3), n) if cost[list(s)].sum() <= 4]
best = max(feasible, key=lambda s: val[list(s)].sum()); print('Ratio greedy', chosen, val[chosen].sum(), 'optimal', best, val[list(best)].sum())
assert val[chosen].sum() < val[list(best)].sum()
'''),
M(r"""
### 4.2 Simulator for random dependency graphs
Live-edge worlds are sampled per edge, and seed successes per node. Activation propagates layer by layer:
- an **OR** node activates if *any* active parent has a live edge;
- an **AND** node activates only if *all* parents are active with live edges.

A funded node also activates when its own seed succeeds.
"""),
C(r'''
def make_graph(rng, L=4, w=5, pe=.35, and_frac=0.):
    n = L*w; layer = np.repeat(np.arange(L), w); parents = [[] for _ in range(n)]; q = {}
    for i in range(n):
        for j in range(n):
            if layer[j] == layer[i] + 1 and rng.random() < pe: parents[j].append(i); q[(i, j)] = rng.uniform(.3, .9)
    val = rng.lognormal(0, .5, n)*2.0**layer
    isand = np.array([len(parents[j]) >= 2 and rng.random() < and_frac for j in range(n)])
    return dict(n=n, parents=parents, q=q, v=val, isand=isand, ps=rng.uniform(.5, 1, n), layer=layer)
def sample_worlds(G, rng, W):
    return {e: rng.random(W) < qq for e, qq in G['q'].items()}, rng.random((W, G['n'])) < G['ps']
def value(G, S, wl):
    live, succ = wl; W = succ.shape[0]; act = np.zeros((W, G['n']), bool)
    for j in range(G['n']):
        seeded = succ[:, j] if j in S else np.zeros(W, bool); ps_ = G['parents'][j]
        if ps_:
            ins = [act[:, i] & live[(i, j)] for i in ps_]; inh = np.all(ins, 0) if G['isand'][j] else np.any(ins, 0)
        else: inh = np.zeros(W, bool)
        act[:, j] = seeded | inh
    return act @ G['v']
def select(G, wl, elig, k=3):
    Fh = lambda S: value(G, set(S), wl).mean(); n = G['n']
    one_ = {i: G['ps'][i]*(G['v'][i] + sum(G['q'][(i, j)]*G['v'][j] for j in range(n) if (i, j) in G['q'])) for i in elig}
    single = {i: Fh([i]) for i in elig}; gr = []
    for _ in range(k): gr.append(max((i for i in elig if i not in gr), key=lambda i: Fh(gr + [i])))
    return {"direct": sorted(elig, key=lambda i: -G['v'][i]*G['ps'][i])[:k], "one-hop": sorted(elig, key=lambda i: -one_[i])[:k],
            "static multi-hop": sorted(elig, key=lambda i: -single[i])[:k], "marginal greedy": gr, "optimum (selection worlds)": list(max(it.combinations(elig, k), key=Fh))}
POL = ["direct", "one-hop", "static multi-hop", "marginal greedy", "optimum (selection worlds)"]
print("Simulator defined; check on a 2-node chain: value with q = 1 equals v1 + v2 when seed succeeds")
Gt = dict(n=2, parents=[[], [0]], q={(0, 1): 1.}, v=np.array([1., 2.]), isand=np.array([False, False]), ps=np.array([1., 1.]), layer=np.array([0, 1]))
assert np.allclose(value(Gt, {0}, sample_worlds(Gt, np.random.default_rng(0), 10)), 3.)
'''),
M(r"""
### 4.3 Part B — random graphs, all nodes fundable (H1)
Seed 2421; 100 graphs ($p_e$ = 0.35, all OR nodes); $k$ = 3 seeds out of 20; selection on 2,000 worlds, evaluation on 20,000 fresh worlds. The random baseline is the mean of 5 random 3-sets.
"""),
C(r'''
rowsB = []
for g in range(100):
    rng = np.random.default_rng([2421, g]); G = make_graph(rng); wsel = sample_worlds(G, rng, 2000); wev = sample_worlds(G, rng, 20000)
    P = select(G, wsel, list(range(G['n']))); ev = {k_: value(G, set(S), wev).mean() for k_, S in P.items()}
    ev["random"] = np.mean([value(G, set(rng.choice(G['n'], 3, replace=False)), wev).mean() for _ in range(5)])
    o = ev["optimum (selection worlds)"]; rowsB.append({k_: e_/o for k_, e_ in ev.items()} | {"opt_value": o})
TB = pd.DataFrame(rowsB); cols = POL + ["random"]
summB = pd.DataFrame({"mean ratio": TB[cols].mean(), "SE": TB[cols].std(ddof=1)/np.sqrt(len(TB)), "min ratio": TB[cols].min(), "share ≥ 0.99": (TB[cols] >= .99).mean()})
print("Table B — value on fresh worlds as a ratio to the enumerated optimum (100 graphs)"); print(summB.round(4).to_string())
print("Paired difference greedy − static multi-hop: mean", round((TB["marginal greedy"] - TB["static multi-hop"]).mean(), 4), "SE", round((TB["marginal greedy"] - TB["static multi-hop"]).std(ddof=1)/10, 4))
print("Static multi-hop below direct in", int((TB["static multi-hop"] < TB["direct"]).sum()), "of 100 graphs")
'''),
M(r"""
### 4.4 Part C — mis-estimated edge probabilities (H2)
Seed 2422; 40 graphs per condition. Policies are selected with a *believed* graph whose edge probabilities are distorted on the logit scale:
- noise: $N(0, 1)$;
- overconfidence: $+1$;
- underconfidence: $-1$.

They are evaluated on fresh worlds of the *true* graph. The reference is the optimum computed with the true probabilities.
"""),
C(r'''
rowsC = []
for mode, shift in [("logit noise sd 1", None), ("overconfident +1 logit", 1.), ("underconfident −1 logit", -1.)]:
    for g in range(40):
        rng = np.random.default_rng([2422, g]); G = make_graph(rng); wev = sample_worlds(G, rng, 20000)
        Gb = dict(G); Gb['q'] = {e: float(expit(logit(q_) + (rng.normal() if shift is None else shift))) for e, q_ in G['q'].items()}
        Pb = select(Gb, sample_worlds(Gb, rng, 2000), list(range(G['n']))); wt = sample_worlds(G, rng, 2000)
        o = value(G, set(max(it.combinations(range(G['n']), 3), key=lambda S: value(G, set(S), wt).mean())), wev).mean()
        rowsC.append({"condition": mode} | {k_: value(G, set(S), wev).mean()/o for k_, S in Pb.items()})
TC = pd.DataFrame(rowsC)
print("Table C — ratio to the true-probability optimum, policies planned with distorted q (mean / min over 40 graphs)")
print(pd.concat({"mean": TC.groupby("condition")[POL].mean(), "min": TC.groupby("condition")[POL].min()}, axis=1).round(3).to_string())
'''),
M(r"""
### 4.5 Part D — AND gates with upstream-only funding (H3)
Seed 2423; 40 graphs per condition ($p_e$ = 0.5). A share of the multi-parent nodes (0, 50% or 100%) are AND nodes. Only the first two layers (10 nodes) can be funded; downstream results must be enabled. $k$ = 3.
- **Supermodular pairs:** the fraction of (a, c) pairs with $F(\{a, c\}) - F(\{a\}) > F(\{c\})$, computed on the selection worlds.
- **Greedy suboptimal:** the count of graphs where greedy falls below the enumerated optimum on the selection worlds.
"""),
C(r'''
rowsD = []
for af in [0., .5, 1.]:
    for g in range(40):
        rng = np.random.default_rng([2423, int(10*af), g]); G = make_graph(rng, pe=.5, and_frac=af); wsel = sample_worlds(G, rng, 2000); wev = sample_worlds(G, rng, 20000)
        elig = list(range(10)); P = select(G, wsel, elig); Fh = lambda S: value(G, set(S), wsel).mean(); single = {i: Fh([i]) for i in elig}
        sup = np.mean([(Fh([a_, c_]) - single[a_]) > single[c_] + 1e-9 for a_ in elig for c_ in elig if a_ != c_])
        o = value(G, set(P["optimum (selection worlds)"]), wev).mean()
        rowsD.append(dict(and_share=af, n_AND=int(G['isand'].sum()), supermodular_pairs=sup, greedy_subopt_sel=Fh(P["marginal greedy"]) < Fh(P["optimum (selection worlds)"]) - 1e-9,
                          **{k_: value(G, set(S), wev).mean()/o for k_, S in P.items() if k_ != "optimum (selection worlds)"}))
TD = pd.DataFrame(rowsD)
summD = TD.groupby("and_share").agg(AND_nodes=("n_AND", "mean"), supermodular_pairs=("supermodular_pairs", "mean"), greedy_suboptimal=("greedy_subopt_sel", "sum"),
                                    greedy_mean=("marginal greedy", "mean"), greedy_min=("marginal greedy", "min"), static_mean=("static multi-hop", "mean"), onehop_mean=("one-hop", "mean"), direct_mean=("direct", "mean"))
print("Table D — upstream-only funding, k = 3 of 10 (40 graphs per row; ratios to optimum on fresh worlds)"); print(summD.round(4).to_string())
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Part B:"),
C(r'''
print(summB.round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8)); x_ = np.arange(len(v))
for off, arr, label in [(-.25, v, 'direct'), (0, one, 'one-hop'), (.25, full, 'multi-hop')]: ax[0].bar(x_ + off, arr, .24, label=label)
ax[0].set_xticks(x_, names); ax[0].set_ylabel('expected value'); ax[0].legend(fontsize=8); ax[0].set_title('Single-project scores')
labs = list(policies) + ['random pair']; ax[1].bar(labs, [F(s) for s in policies.values()] + [scores.mean()], color=["#999999", "#DD8452", "#8172B3", "#55A868", "#4C72B0", "#CCCCCC"])
ax[1].set_ylabel('expected unique value'); ax[1].tick_params(axis='x', rotation=25); ax[1].set_title('Two-seed portfolios')
qs = np.linspace(0, 1, 101); ax[2].plot(qs, 2 + 6*qs + 14*(1 - (1 - qs**2)**2), label='B multi-hop'); ax[2].plot(qs, 2 + 6*qs, label='B one-hop'); ax[2].axhline(14, ls='--', color="grey", label='direct E')
ax[2].set(xlabel='edge probability q', ylabel='expected value', title='Root value vs edge probability'); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-024 as originally executed"); savefig("MCI-024_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Random dependency graphs (H1)"),
C(r'''
CP = {"direct": "#999999", "one-hop": "#DD8452", "static multi-hop": "#8172B3", "marginal greedy": "#55A868", "random": "#CCCCCC"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].boxplot([TB[c_] for c_ in CP], tick_labels=list(CP), showfliers=True); ax[0].axhline(1, color="#4C72B0", ls=":", label="enumerated optimum"); ax[0].set_ylabel("value ÷ optimum (fresh worlds)"); ax[0].tick_params(axis="x", rotation=20); ax[0].legend(fontsize=8); ax[0].set_title("100 random graphs, k = 3 of 20")
ax[1].scatter(TB["static multi-hop"], TB["marginal greedy"], s=14, color="#55A868"); ax[1].plot([.6, 1.02], [.6, 1.02], color="grey", ls=":"); ax[1].set_xlabel("static multi-hop ÷ optimum"); ax[1].set_ylabel("marginal greedy ÷ optimum"); ax[1].set_title("Accounting for overlap (paired by graph)")
fig.suptitle("Fig. 2 — Leverage ranking on graphs not chosen by the investigator"); savefig("MCI-024_fig2_random_graphs")
'''),
interp("F2", I),
M("### Figure 3 — Mis-estimated edge probabilities (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4)); conds = TC.condition.unique(); wd = .2
for j, p_ in enumerate(["direct", "one-hop", "static multi-hop", "marginal greedy"]):
    m_ = [TC[TC.condition == c_][p_].mean() for c_ in conds]; s_ = [TC[TC.condition == c_][p_].std(ddof=1)/np.sqrt(40) for c_ in conds]
    ax.bar(np.arange(len(conds)) + (j - 1.5)*wd, m_, wd, yerr=[2*e_ for e_ in s_], color=CP[p_], label=p_, capsize=2)
ax.axhline(1, color="#4C72B0", ls=":"); ax.set_xticks(np.arange(len(conds)), conds); ax.set_ylabel("value ÷ true optimum (±2 SE)"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, ncol=4, loc="lower center")
ax.set_title("Fig. 3 — Planning with distorted q, evaluated under the true q (40 graphs each)"); savefig("MCI-024_fig3_misspecified")
'''),
interp("F3", I),
M("### Figure 4 — AND gates (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for j, p_ in enumerate(["direct", "one-hop", "static multi-hop", "marginal greedy"]):
    ax[0].plot(summD.index, TD.groupby("and_share")[p_].mean(), "o-", color=CP[p_], label=p_)
ax[0].axhline(1, color="#4C72B0", ls=":"); ax[0].set_xlabel("share of multi-parent nodes that are AND gates"); ax[0].set_ylabel("mean value ÷ optimum"); ax[0].legend(fontsize=8); ax[0].set_title("Upstream-only funding, k = 3 of 10")
for af, col in zip([0., .5, 1.], ["#4C72B0", "#DD8452", "#C44E52"]):
    d_ = np.sort(TD[TD.and_share == af]["marginal greedy"].values); ax[1].step(d_, np.arange(1, len(d_) + 1)/len(d_), where="post", color=col, label=f"AND share {af:.1f}")
ax[1].set_xlabel("greedy ÷ optimum"); ax[1].set_ylabel("cumulative share of graphs"); ax[1].legend(fontsize=8); ax[1].set_title("Distribution of greedy's shortfall")
fig.suptitle("Fig. 4 — Synergy (AND gates) breaks submodularity"); savefig("MCI-024_fig4_and_gates")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: summing path probabilities over-counts shared descendants; cost-ratio greedy fails even for additive values; AND gates break submodularity. Added: on the toy graph single-seed ranking picks two overlapping seeds; under AND gates greedy can lose a large share in individual graphs."),
C(r'''
worst = TD.loc[TD["marginal greedy"].idxmin()]; print("Worst greedy case under AND gates:"); print(worst.apply(lambda z: round(float(z), 4) if not isinstance(z, (bool, np.bool_)) else z).to_string())
print("\nToy graph: static multi-hop pair", [names[i] for i in static], round(F(static), 3), "vs direct pair", [names[i] for i in direct], round(F(direct), 3))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, 2.3.5) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Exact enumeration on the toy graph; exhaustive submodularity check (1,458 inequalities).
- Correct treatment of shared descendants (diamond: 0.8704, not 1.28).
- Explicit counterexamples, and a clear statement of assumptions and of the lack of novelty.

**Findings**
1. *Evidence from one hand-chosen graph.* Greedy is trivially exact there, and static multi-hop ranks below direct value, which does not hold for random graphs.
2. *Not new.* The model and the greedy guarantee are influence maximisation (Kempe et al., 2003; Nemhauser et al., 1978). Kempe et al. already report that greedy beats centrality heuristics; Part B confirms the analogue here, not a new result.
3. *The seed-success and cost terms of the one-hop score ($p_i$, $C_i$) are defined but never exercised* (all equal to 1). Part B uses heterogeneous seed success; heterogeneous costs remain untested here (see MCI-012 for budgeted selection).
4. *The AND-gate concern is stated but not quantified.* Part D quantifies it.
5. *Text-only audit statement* about MCI-023. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same scores in Parts B–D) |
| No oracle in selection | Selection on 2,000 worlds; evaluation on 20,000 fresh worlds; optimum also selected, then evaluated fresh |
| Standard baseline | Direct value, one-hop, single-seed ranking, random; enumerated optimum |
| Misses and false discoveries | Not applicable (value model); worst cases reported |
| Uncertainty, seeds, saved figures | Paired SEs over graphs; seeds 24, 2421–2423 |

**Limitations.**
- Synthetic layered graphs; independent edges; known values.
- Free downstream activation; no costs; small graphs (enumeration).
- AND gates only as "all parents needed"; real synergies may be partial.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Kempe, D., Kleinberg, J., & Tardos, É. (2003). Maximizing the spread of influence through a social network. In *Proceedings of the 9th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 137–146). ACM. https://doi.org/10.1145/956750.956769
- Khuller, S., Moss, A., & Naor, J. (1999). The budgeted maximum coverage problem. *Information Processing Letters, 70*(1), 39–45. https://doi.org/10.1016/S0020-0190(99)00031-9
- Nemhauser, G. L., Wolsey, L. A., & Fisher, M. L. (1978). An analysis of approximations for maximizing submodular set functions—I. *Mathematical Programming, 14*(1), 265–294. https://doi.org/10.1007/BF01588971

**MCI records.** Audit: `quarantine/MCI-024/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-012 (budgeted submodular selection), MCI-023 (exploration as stopping).
"""),
]
