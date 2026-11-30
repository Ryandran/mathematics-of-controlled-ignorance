from common import *

def cells(I):
    return [
identity("MCI-012", "Discovery Gain", "MCI-012_Discovery_Gain.ipynb",
         "Which experiment, or set of experiments, gives the most knowledge for a given cost, and does choosing them one at a time by gain per cost work?",
         {"pillar": "II — Choosing experiments to reduce ignorance under a budget",
          "provenance": "Stage 12 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-011 measured the *minimum* number of observations needed to identify a law. MCI-012 asks a budgeting question: given experiments with different costs, which should be run? The original defines two measures of an experiment's value under a Bayesian model:
- **Expected information gain (IG)** (Lindley, 1956): the expected reduction in posterior entropy.
- **Decision gain:** the expected reduction in Bayes risk for a specified decision.

The model is a uniform 5-bit state with three experiments:
- **A** reads bits 1–2 (cost 2);
- **B** reads bits 3–5 (cost 4);
- **C** reads bit 1 through a binary symmetric channel with error 0.2 (cost 1).

The decision concerns bit 1 only. All values are exact. The original shows that the two measures rank experiments differently, and that choosing by IG per cost can miss the best budgeted set. It labels this an illustration of established theory.

Selecting experiments under a budget is a budgeted maximisation problem. For IG with conditionally independent observations, the objective is *submodular* (diminishing returns), which is what makes greedy selection provably reasonable (Krause & Guestrin, 2005). Decision value need not have this property: the marginal value of information can be zero and then positive (Radner & Stiglitz, 1984).

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | For IG, ranking experiments once by stand-alone IG per cost (the original's rule) is clearly worse than re-ranking by *marginal* IG per cost after each choice. Marginal greedy is near-optimal on average but not in the worst case. | Test |
| **H2** | Decision gain is not submodular: repeating experiment C has marginal values 0.3, 0, 0.096, 0, … Marginal greedy therefore *stalls* on some instances. Comparing its result with the best single affordable experiment repairs most of this. | Test |
| **H3** | Using IG as a surrogate for a decision objective is reasonable on average but can be clearly suboptimal. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Definitions (established)
For a prior $p(\theta)$ and an experiment with likelihood $L(y\mid\theta)$:
$$\mathrm{IG} = H(p) - \mathbb E_y\big[H(p(\cdot\mid y))\big], \qquad \mathrm{DG} = R(p) - \mathbb E_y\big[R(p(\cdot\mid y))\big],$$
where $R(p) = \min_a \mathbb E_p[\ell(a,\theta)]$ is the Bayes risk; under 0–1 loss on one bit, $R = \min(P(\text{bit}=1), P(\text{bit}=0))$. The value of a *set* of experiments is the same expression for their joint outcome.

### 2.2 The budgeted problem
Choose a set $S$ with $\sum_{i\in S} c_i \le B$ maximising $F(S)$. Two cases:
- If experiments read *different* independent bits, $F$ is additive and the problem is a 0–1 knapsack. Greedy by value per cost can then be arbitrarily bad; the original's A/B example is the textbook case.
- If several experiments read the *same* bit, IG has diminishing returns (submodularity; Krause & Guestrin, 2005).

For budgeted submodular maximisation, the plain cost-ratio greedy has no constant guarantee. Taking the better of the greedy set and the best single affordable experiment restores a constant-factor guarantee. Adding partial enumeration attains $1 - 1/e$ for coverage functions (Khuller, Moss & Naor, 1999).

### 2.3 Decision gain is not submodular
With uniform prior on bit 1 and $n$ independent reads through a BSC with error $q$, the Bayes risk is the probability that the majority is wrong. **Ties carry no information**, so it is a 50/50 guess. For $q = 0.2$:
$$R_0 = 0.5,\ R_1 = 0.2,\ R_2 = 0.2,\ R_3 = 0.104,\ R_4 = 0.104,\ \dots$$
Every even-numbered read has marginal decision value exactly zero; the next read has positive value. This is the kind of non-concavity described by Radner and Stiglitz (1984). A greedy rule that stops when no single additional experiment helps can therefore stop too early.

*Status: §2.1–2.2 established; §2.3 an elementary calculation, verified numerically in §4.*
"""),
M("## 3. Conceptual illustration\nMarginal value of each additional read of bit 1 through the noisy channel C: information gain decreases smoothly; decision gain alternates between positive and zero."),
C(SETUP),
C(r'''
import itertools
from math import comb
q = .2
def h2(p): p = np.clip(p, 1e-300, 1); r = np.clip(1 - p, 1e-300, 1); return -(p*np.log2(p) + r*np.log2(r))
OUT = {k: np.array(list(itertools.product([0, 1], repeat=k)), dtype=bool) for k in range(1, 13)}
def post(qs, prior1=.5):                                  # outcome probabilities and posterior P(bit = 1) for independent BSC reads
    qs = np.asarray(qs, float)
    if len(qs) == 0: return np.array([1.]), np.array([prior1])
    Y = OUT[len(qs)]; l1 = np.prod(np.where(Y, 1 - qs, qs), 1); l0 = np.prod(np.where(Y, qs, 1 - qs), 1)
    m = prior1*l1 + (1 - prior1)*l0; return m, prior1*l1/m
def ig(qs): m, p = post(qs); return float(1 - np.sum(m*h2(p)))
def risk(qs): m, p = post(qs); return float(np.sum(m*np.minimum(p, 1 - p)))
n = np.arange(0, 11); IGn = np.array([ig([q]*k) for k in n]); Rn = np.array([risk([q]*k) for k in n])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(n[1:], np.diff(IGn), color="#4C72B0"); ax[0].set_xlabel("Read number k"); ax[0].set_ylabel("Marginal information gain (bits)"); ax[0].set_title("Information gain: diminishing returns")
ax[1].bar(n[1:], -np.diff(Rn), color="#C44E52"); ax[1].set_xlabel("Read number k"); ax[1].set_ylabel("Marginal risk reduction"); ax[1].set_title("Decision gain: zero on every even read")
savefig("MCI-012_fig0_concept")
print("Risk after k reads:", np.round(Rn, 4)); print("Marginal decision gain:", np.abs(np.round(-np.diff(Rn), 4))); print("Marginal IG:", np.round(np.diff(IGn), 4))
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-012 computations (H0)
Code copied from the original: exact gains of A, B and C, the greedy-versus-exhaustive budget example, and prior sensitivity.
"""),
C(r'''
states = np.array(list(itertools.product([0, 1], repeat=5))); p = np.ones(len(states))/len(states)
def entropy(p): qq = p[p > 0]; return -np.sum(qq*np.log2(qq))
def risk5(p): qq = p[states[:, 0] == 1].sum(); return min(qq, 1 - qq)
def likelihood(bits, noise=0):
    outcomes = np.array(list(itertools.product([0, 1], repeat=len(bits))))
    mismatch = (states[:, None, bits] != outcomes[None, :, :]).sum(axis=2)
    return noise**mismatch*(1 - noise)**(len(bits) - mismatch)
def gain(p, L, value):
    mass = p@L; total = 0.
    for j, w in enumerate(mass):
        if w > 0: total += w*value(p*L[:, j]/w)
    return value(p) - total
A = likelihood([0, 1]); B = likelihood([2, 3, 4]); C_ = likelihood([0], .2)
actions = {'A': (A, 2), 'B': (B, 4), 'C': (C_, 1)}
for name, (L, cost) in actions.items():
    assert np.allclose(L.sum(axis=1), 1)
    print(name, 'IG=', round(gain(p, L, entropy), 6), 'IG/cost=', round(gain(p, L, entropy)/cost, 6), 'risk reduction=', round(gain(p, L, risk5), 6), 'risk reduction/cost=', round(gain(p, L, risk5)/cost, 6))
assert np.isclose(gain(p, A, entropy), 2) and np.isclose(gain(p, B, entropy), 3)
assert np.isclose(gain(p, B, risk5), 0) and np.isclose(gain(p, C_, risk5), .3)
budget = 4; options = []
for subset in [(), ('A',), ('B',), ('A', 'B')]:
    cost = sum(actions[a][1] for a in subset)
    if cost <= budget:
        bits = sum(gain(p, actions[a][0], entropy) for a in subset); options.append((subset, cost, bits)); print(subset, cost, bits)
best = max(options, key=lambda x: x[2]); assert best[0] == ('B',)
for prior in [.5, .1, .01]:
    pp = np.where(states[:, 0] == 1, prior/16, (1 - prior)/16); print(prior, 'IG at q=.2:', round(gain(pp, C_, entropy), 6))
'''),
M(r"""
### 4.2 Part B — budgeted selection on random instances (H1, H2, H3)
Seed 1212; 500 random instances per objective. Selection rules:
- **static ratio (original):** rank experiments once by stand-alone value per cost, then add in that order while affordable;
- **marginal greedy:** repeatedly add the affordable experiment with the largest *marginal* value per cost; stop when none adds value;
- **modified greedy:** the better of marginal greedy and the best single affordable experiment;
- **optimum:** exact, by enumeration or dynamic programming.

**B1, information objective.** The state is 10 independent uniform bits. There are 12 experiments, each reading one random bit through a BSC with error drawn from U[0, 0.35], with integer cost 1–6; the budget is 6–15. IG is additive across bits, so the optimum is an exact dynamic program over bits.

**B2, decision objective.** Only bit 1 matters (0–1 loss). There are 8 noisy reads of bit 1 (error U[0.05, 0.4], cost 1–5) and one perfect read (cost 4–8); the budget is 3–12. The optimum is found by enumerating all 512 subsets. For H3, the set chosen by marginal greedy on **IG** is scored on decision gain.
"""),
C(r'''
rng = np.random.default_rng(1212)
def greedy(val, n, c, B):
    S, spent, cur = [], 0, 0.
    while True:
        best = None
        for i in range(n):
            if i in S or spent + c[i] > B: continue
            g = (val(S + [i]) - cur)/c[i]
            if best is None or g > best[0]: best = (g, i)
        if best is None or best[0] <= 1e-15: break
        S.append(best[1]); spent += c[best[1]]; cur = val(S)
    return cur, S, B - spent
def static_ratio(val, n, c, B):
    order = sorted(range(n), key=lambda i: -val([i])/c[i]); S, spent = [], 0
    for i in order:
        if spent + c[i] <= B and val([i]) > 0: S.append(i); spent += c[i]
    return val(S)
def best_single(val, n, c, B): return max([val([i]) for i in range(n) if c[i] <= B] + [0.])
rows = []
for inst in range(500):                                                    # B1: information objective
    bits = rng.integers(0, 10, 12); qs = rng.uniform(0, .35, 12); c = rng.integers(1, 7, 12); B = int(rng.integers(6, 16))
    val = lambda S: sum(ig(qs[[i for i in S if bits[i] == b]]) for b in set(bits[list(S)])) if S else 0.
    dp = {0: 0.}
    for b in set(bits):
        E = [i for i in range(12) if bits[i] == b]
        opts = [(int(c[list(S)].sum()) if S else 0, ig(qs[list(S)])) for r in range(len(E) + 1) for S in itertools.combinations(E, r)]
        nd = {}
        for cost, v in dp.items():
            for cc, vv in opts:
                if cost + cc <= B: nd[cost + cc] = max(nd.get(cost + cc, -1), v + vv)
        dp = nd
    opt = max(dp.values()); g, _, _ = greedy(val, 12, c, B)
    rows.append(dict(objective="information", instance=inst, **{"static ratio (original)": static_ratio(val, 12, c, B)/opt, "marginal greedy": g/opt,
                                                                "modified greedy": max(g, best_single(val, 12, c, B))/opt}))
for inst in range(500):                                                    # B2: decision objective
    qs = np.r_[rng.uniform(.05, .4, 8), 0.]; c = np.r_[rng.integers(1, 6, 8), rng.integers(4, 9)]; B = int(rng.integers(3, 13))
    val = lambda S: .5 - risk(qs[list(S)]); ival = lambda S: ig(qs[list(S)])
    opt = max(val(list(S)) for r in range(10) for S in itertools.combinations(range(9), r) if c[list(S)].sum() <= B)
    g, Sg, left = greedy(val, 9, c, B); _, Sig, _ = greedy(ival, 9, c, B)
    rows.append(dict(objective="decision", instance=inst, **{"static ratio (original)": static_ratio(val, 9, c, B)/opt, "marginal greedy": g/opt,
                     "modified greedy": max(g, best_single(val, 9, c, B))/opt, "IG surrogate": val(Sig)/opt},
                     stalled=any(c[i] <= left for i in range(9) if i not in Sg) and g < opt - 1e-12))
RB = pd.DataFrame(rows); METH = ["static ratio (original)", "marginal greedy", "modified greedy", "IG surrogate"]
summ = []
for obj, d in RB.groupby("objective"):
    for m in METH:
        if d[m].notna().any():
            v = d[m].dropna(); summ.append(dict(objective=obj, rule=m, mean_fraction_of_optimum=v.mean(), se=v.std(ddof=1)/np.sqrt(len(v)), worst=v.min(), pct_optimal=100*np.mean(v > 1 - 1e-9)))
SB = pd.DataFrame(summ); print("Table B — Value achieved as a fraction of the optimum (500 instances per objective)"); print(SB.round(4).to_string(index=False))
st = RB[RB.objective == "decision"]; print(f"\nDecision objective: marginal greedy stopped early with budget left and below optimum in {100*st.stalled.mean():.1f}% of instances")
'''),
M("## 5. Results tables\nTables A and B are printed above. Below: the two objectives side by side."),
C(r'''
print(SB.pivot(index="rule", columns="objective", values="mean_fraction_of_optimum").reindex(METH).round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original computations reproduced"),
C(r'''
names = list(actions); fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(names, [gain(p, L, entropy)/k for L, k in actions.values()]); ax[0].set_ylabel("bits / cost"); ax[0].set_title("Information gain per cost")
ax[1].bar(names, [gain(p, L, risk5)/k for L, k in actions.values()], color="#C44E52"); ax[1].set_ylabel("risk reduction / cost"); ax[1].set_title("Decision gain per cost")
fig.suptitle("Fig. 1 — MCI-012 as originally computed"); savefig("MCI-012_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — How close each selection rule comes to the optimum (H1–H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a, obj in zip(ax, ["information", "decision"]):
    d = RB[RB.objective == obj]; ms = [m for m in METH if d[m].notna().any()]
    for m in ms:
        v = np.sort(d[m].values); a.plot(v, np.arange(1, len(v) + 1)/len(v), label=m)
    a.set_xlabel("Fraction of optimum achieved"); a.set_title(f"{obj} objective"); a.set_xlim(.35, 1.01)
ax[0].set_ylabel("Cumulative fraction of instances"); ax[1].legend(fontsize=8, loc="upper left")
fig.suptitle("Fig. 2 — Distribution over 500 random instances (curves further right are better)"); savefig("MCI-012_fig2_rules")
'''),
interp("F2", I),
M("## 7. Counterexamples\n**7.1** The original's: with budget 4, IG-per-cost picks A (2 bits) instead of B (3 bits). **7.2** Decision gain with budget 2, using C twice versus A once."),
C(r'''
print("Budget 2: two reads of C -> decision gain", round(.5 - risk([.2, .2]), 4), "| one read of A (perfect) -> decision gain", round(.5 - risk([0.]), 4))
print("Marginal-greedy on decision gain, budget 2: picks C (0.3 per unit cost); a second C adds", f"{abs(risk([.2]) - risk([.2, .2])):.4f}", "; A is no longer affordable -> total 0.3 vs optimum 0.5")
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, 2.3.5) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Exact enumeration and assertion-checked identities.
- A clear distinction between information value and decision value.
- An honest scope statement, citing Lindley (1956) and Cover & Thomas (2006).
- It corrects the η = 0.25 vs. capacity inconsistency of MCI-011.

**Findings**
1. *The greedy counterexample is the knapsack textbook case.* It shows that ratio greedy *can* fail, not how often or by how much. Part B quantifies this.
2. *The selection rule ranks experiments once by stand-alone value.* This ignores diminishing returns (several experiments on the same quantity) and, for decisions, the non-submodular case of §2.3.
3. *Missing literature.* Budgeted submodular selection (Khuller et al., 1999; Krause & Guestrin, 2005) and the non-concavity of decision value (Radner & Stiglitz, 1984) are directly relevant.
4. *Text-only audit claim.* The audit cell asserts that MCI-011 reproduced ("Stream outputs identical: True") without code. Per decision D-012 it has been replaced in the vault copy by the computed check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; static ratio rule in Part B) |
| No oracle in selection | Yes; the optimum is used only for scoring |
| Standard baseline | Marginal greedy, modified greedy (Khuller et al., 1999); exact optimum |
| Misses | Shortfall from the optimum; stalled-greedy rate |
| Uncertainty, seeds, saved figures | Yes; 500 instances, standard errors |

**Limitations.**
- Binary states, independent bits and BSC experiments; non-adaptive (batch) selection only.
- Random instance distributions chosen by the analyst.
- 0–1 loss on a single bit for the decision objective.
- Costs assumed known.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Khuller, S., Moss, A., & Naor, J. (1999). The budgeted maximum coverage problem. *Information Processing Letters, 70*(1), 39–45. https://doi.org/10.1016/S0020-0190(99)00031-9
- Krause, A., & Guestrin, C. (2005). Near-optimal nonmyopic value of information in graphical models. In *Proceedings of the 21st Conference on Uncertainty in Artificial Intelligence (UAI)* (pp. 324–331).
- Lindley, D. V. (1956). On a measure of the information provided by an experiment. *Annals of Mathematical Statistics, 27*(4), 986–1005.
- Radner, R., & Stiglitz, J. E. (1984). A nonconcavity in the value of information. In M. Boyer & R. E. Kihlstrom (Eds.), *Bayesian models in economic theory* (pp. 33–52). Elsevier.

**MCI records.** Audit: `quarantine/MCI-012/AUDIT.md` · Decisions D-011, D-012.
"""),
]
