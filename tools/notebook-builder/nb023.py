from common import *

def cells(I):
    return [
identity("MCI-023", "Exploration Allocation", "MCI-023_Exploration_Allocation.ipynb",
         "How should a fixed budget be split between exploiting current knowledge and exploring for a possible discovery?",
         {"pillar": "II — Reducing ignorance (allocating effort under uncertainty)",
          "provenance": "Stage 23 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-023 splits a budget $B$ into exploration $x$ and exploitation $B - x$, with
$$U(x) = a\ln(1 + B - x) + V\bigl(1 - e^{-px}\bigr).$$
The first term is diminishing returns from exploitation. The second is a one-time discovery of value $V$ whose waiting time (in units of effort) is exponential with rate $p$. Because $U$ is strictly concave, the optimum is unique: a corner, or an interior root given by Lambert W.

The original checks the optimum on a grid, validates the expectation by Monte Carlo, and compares static allocations (mean-optimal, minimax-regret, maximin) across three illustrative scenarios. It flags its own main limitation: *no sequential reallocation is modelled*.

Two features of the model make that limitation decisive.
1. The reward is **one-time**: after the discovery, further exploration is worth nothing.
2. Before the discovery, the only observation is "not yet" — the all-miss-path structure of MCI-021.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Stopping.* Exploring until discovery or a cutoff $c$, then returning the unspent budget to exploitation, beats the static optimum whenever exploration is worthwhile. Since "no discovery yet" is the only information, every adaptive policy is a cutoff policy, so the optimal cutoff is the optimal adaptive policy. | Proof + test |
| **H2** | *Uncertain opportunities.* Over the original's three scenarios, sequential cutoff policies dominate their static counterparts in mean utility and worst-case regret. The Bayes cutoff (optimised on the mixture) learns implicitly, because each "not yet" shifts belief towards the low-rate scenario. | Test |
| **H3** | *Concavity.* If discovery needs accumulated effort (Erlang-$k$ waiting time, same mean), $U$ is no longer concave. The original's first-order rule ("if $U'(0) \le 0$ explore nothing") then gives zero exploration in many configurations where substantial exploration is optimal, losing up to almost the full discovery value. | Counterexample |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original static optimum (established)
$U'(x) = Vpe^{-px} - a/(1 + B - x)$ and $U''(x) < 0$. Hence $x^* = 0$ if $Vp \le a/(1 + B)$, $x^* = B$ if $Vpe^{-pB} \ge a$, and otherwise
$$x^* = 1 + B - W_0\!\bigl((a/V)\,e^{p(1+B)}\bigr)/p.$$

### 2.2 Sequential cutoff policies (H1)
Let $T$ be the effort at which the discovery occurs. The policy explores until $\min(T, c)$ and then exploits the rest:
$$U_{\mathrm{seq}}(c) = \mathbb E\bigl[a\ln(1 + B - \min(T, c))\bigr] + V\,P(T \le c)$$
$$= \int_0^c a\ln(1 + B - t)\,f_T(t)\,dt + \bigl(1 - F_T(c)\bigr)\,a\ln(1 + B - c) + V F_T(c).$$

**Every adaptive policy is a cutoff policy.** Before discovery the policy observes only "no discovery so far". Fix its internal randomness: the amount of exploration it is willing to spend before giving up is a fixed number $c$. After discovery, further exploration has zero value, so stopping immediately is optimal. Randomised policies are mixtures of cutoffs and cannot beat the best cutoff.

**Comparison with the static policy.** The static policy with $x = c$ earns the same discovery term $VF_T(c)$. Its exploitation term $a\ln(1 + B - c)$ is never larger than the sequential one, and strictly smaller whenever $0 < c$ and $P(T < c) > 0$. So $\max_c U_{\mathrm{seq}} \ge \max_x U$, with strict inequality when the static optimum is interior or full.

### 2.3 Uncertain rate (H2)
With scenarios $(V_s, p_s)$ and prior weights $w_s$, the Bayes-optimal adaptive policy is again a cutoff: it maximises $\sum_s w_s U_{\mathrm{seq}}(c; V_s, p_s)$. Learning is implicit: conditional on no discovery by $t$, the posterior weight of scenario $s$ is proportional to $w_s e^{-p_s t}$, and the cutoff is where continuing stops paying. Regret here is measured against the scenario-wise *sequential* oracle.

### 2.4 Accumulated effort (H3)
With $T \sim \mathrm{Gamma}(k, \text{rate } kp)$ (mean $1/p$ for every $k$), $F_T(x)$ is S-shaped for $k \ge 2$. Then $U$ is not concave, and its derivative at 0 is $-a/(1 + B) < 0$ *always*, since $f_T(0) = 0$. A first-order rule therefore always answers "explore nothing", even when the global optimum is interior.

The cutoff plays the role of a reservation rule in sequential search: stop when continuing is no longer worth its cost (cf. Weitzman, 1979, for the multi-alternative case).

*Status: §2.1 established; §2.2–2.3 elementary optimal-stopping consequences (the cutoff reduction is the all-miss-path argument of MCI-021); §2.4 a standard non-concavity counterexample.*
"""),
M("## 3. Conceptual illustration\nStatic allocation commits $x$ to exploration regardless of outcome; the sequential policy returns the unspent exploration budget when discovery comes early."),
C(SETUP),
C(r'''
from scipy.optimize import brentq, minimize_scalar
from scipy.special import lambertw, gammainc
from scipy.integrate import quad
from scipy.stats import gamma as gamma_dist
from itertools import product
import scipy; print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 2.4))
for a_, ttl, tdisc in [(ax[0], "static: x = 56 committed", None), (ax[1], "sequential: stop at discovery (T = 20)", 20)]:
    used = 56 if tdisc is None else tdisc
    a_.barh([0], [used], color="#C44E52", label="exploration spent"); a_.barh([0], [100 - used], left=[used], color="#4C72B0", label="exploitation")
    if tdisc is not None: a_.axvline(tdisc, color="k", ls="--"); a_.text(tdisc + 1, .25, "discovery", fontsize=9, color="white")
    a_.set_xlim(0, 100); a_.set_yticks([]); a_.set_xlabel("budget (B = 100)"); a_.set_title(ttl); a_.legend(fontsize=8, loc="lower right")
savefig("MCI-023_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-023 experiment (H0)
Code copied from the original (seed 23), with plot commands moved to Figure 1.
"""),
C(r'''
print(sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__)
def U(x, B, a, V, p): return a*np.log1p(B - x) - V*np.expm1(-p*x)
def opt(B, a, V, p):
    g = lambda x: V*p*np.exp(-p*x) - a/(1 + B - x)
    if g(0) <= 0: return 0.
    if g(B) >= 0: return float(B)
    return brentq(g, 0, B)
B, a, V, p = 100, 10, 40, .03
x = opt(B, a, V, p)
for xx in [0, 25, 50, 75, 100, x]: print(f'x={xx:.6f}, U={U(xx, B, a, V, p):.6f}')
print('success probability', -np.expm1(-p*x))
assert abs(x - (1 + B - lambertw(a/V*np.exp(p*(1 + B))).real/p)) < 1e-9
max_gap = 0; counts = [0, 0, 0]
for bb, aa, vv, pp in product([10, 50, 100], [1, 10, 50], [1, 10, 100], [.001, .03, .3]):
    xx = opt(bb, aa, vv, pp); gg = np.linspace(0, bb, 10001)
    gap = U(xx, bb, aa, vv, pp) - U(gg, bb, aa, vv, pp).max()
    assert gap >= -1e-10
    max_gap = max(max_gap, gap); counts[0 if xx == 0 else 2 if xx == bb else 1] += 1
print('81 cases; zero/interior/full:', counts, 'max grid utility gap:', max_gap)
for pp in [.001, .003, .01, .03, .1, .3, 1]: print(f'p={pp:.3f}, exploration={opt(B, a, V, pp):.4f}')
assert opt(100, 10, 0, .1) == 0 and opt(10, 1, 100, .1) == 10
rng = np.random.default_rng(23); N = 100000; z = rng.random(N)
for xx in [0, 25, 50, 75, 100, x]:
    reward = a*np.log1p(B - xx) + V*(z < -np.expm1(-p*xx))
    se = reward.std(ddof=1)/np.sqrt(N)
    print(f'x={xx:.3f} MC={reward.mean():.5f} SE={se:.5f} theory={U(xx, B, a, V, p):.5f}')
    assert abs(reward.mean() - U(xx, B, a, V, p)) <= 5*se + 1e-10
sc = [(5, .002), (40, .03), (150, .08)]; grid = np.linspace(0, B, 10001)
mat = np.array([U(grid, B, a, v, r) for v, r in sc]); oracle = np.array([opt(B, a, v, r) for v, r in sc]); best = np.array([U(xx, B, a, v, r) for xx, (v, r) in zip(oracle, sc)])
reg = best[:, None] - mat
choices = {'zero': 0, 'nominal': np.argmin(abs(grid - x)), 'mean': mat.mean(axis=0).argmax(), 'minimax regret': reg.max(axis=0).argmin(), 'maximin utility': mat.min(axis=0).argmax()}
print('oracle allocations:', oracle)
for name, i in choices.items(): print(f'{name:17s} x={grid[i]:.2f} mean={mat[:, i].mean():.4f} worst regret={reg[:, i].max():.4f} worst utility={mat[:, i].min():.4f}')
def threshold_U(xx): return a*np.log1p(B - xx) + V*(np.asarray(xx) >= 80)
print('Threshold world: nominal', threshold_U(x), 'at 80', threshold_U(80), 'zero', threshold_U(0))
assert threshold_U(80) > threshold_U(0) > threshold_U(x)
'''),
M(r"""
### 4.2 Part B — sequential stopping (H1)
Exact expected utility by numerical integration (§2.2). The optimum is found on a 2,001-point grid of cutoffs, then refined with a bounded scalar search. Monte Carlo check with seed 2321: 400,000 simulated discovery times per policy.
"""),
C(r'''
def U_seq(c, B, a, V, p, k=1):
    F = (lambda t: gammainc(k, k*p*t)); f_ = (lambda t: gamma_dist.pdf(t, k, scale=1/(k*p)))
    if c <= 0: return a*np.log1p(B)
    return quad(lambda t: a*np.log1p(B - t)*f_(t), 0, c, limit=200)[0] + (1 - F(c))*a*np.log1p(B - c) + V*F(c)
def maximise(fun, lo=0., hi=100., n=2001):
    g = np.linspace(lo, hi, n); vals = np.array([fun(c) for c in g]); i = vals.argmax()
    r = minimize_scalar(lambda c: -fun(c), bounds=(max(lo, g[i] - (hi - lo)/(n - 1)), min(hi, g[i] + (hi - lo)/(n - 1))), method="bounded")
    return (r.x, -r.fun) if -r.fun >= vals[i] else (g[i], vals[i])
rowsB = []
for V_, p_ in [(5, .002), (40, .01), (40, .03), (100, .003), (150, .08), (10, .3)]:
    xs = opt(B, a, V_, p_); us = U(xs, B, a, V_, p_); cq, uq = maximise(lambda c: U_seq(c, B, a, V_, p_))
    rowsB.append(dict(V=V_, p=p_, static_x=xs, static_U=us, seq_cutoff=cq, seq_U=uq, gain=uq - us, P_discover_static=-np.expm1(-p_*xs), P_discover_seq=-np.expm1(-p_*cq),
                      mean_exploration_spent_seq=quad(lambda t: p_*np.exp(-p_*t)*t, 0, cq)[0] + np.exp(-p_*cq)*cq))
TB = pd.DataFrame(rowsB); print("Table B1 — static optimum versus optimal sequential cutoff (B = 100, a = 10)"); print(TB.round(3).to_string(index=False))
rng = np.random.default_rng(2321); NB = 400000; T_ = rng.exponential(1/p, NB); cnom = TB.loc[(TB.V == 40) & (TB.p == .03), "seq_cutoff"].item()
for lab, cc in [("static x*", None), ("sequential c*", cnom)]:
    if cc is None: r_ = a*np.log1p(B - x) + V*(T_ <= x); th_ = U(x, B, a, V, p)
    else: spent = np.minimum(T_, cc); r_ = a*np.log1p(B - spent) + V*(T_ <= cc); th_ = U_seq(cc, B, a, V, p)
    print(f"Table B2 — MC {lab}: mean {r_.mean():.4f} ± {r_.std(ddof=1)/np.sqrt(NB):.4f} (SE); exact {th_:.4f}")
'''),
M(r"""
### 4.3 Part C — uncertain opportunities (H2)
The original's three equally weighted scenarios: low (V = 5, p = 0.002), medium (40, 0.03), high (150, 0.08). Policies:
- **static:** the original's allocations (nominal, mean-optimal, minimax-regret);
- **sequential:** cutoff policies with the nominal cutoff (optimal for medium), the Bayes cutoff (optimal for the mixture) and the minimax-regret cutoff.

Regret is measured against each scenario's sequential oracle, the best achievable by any policy that knows the scenario. Cutoff grid: 1,001 points.
"""),
C(r'''
cg = np.linspace(0, B, 1001)
seq_mat = np.array([[U_seq(c, B, a, v, r) for c in cg] for v, r in sc]); seq_best = np.array([maximise(lambda c: U_seq(c, B, a, v, r))[1] for v, r in sc])
stat_mat = np.array([U(cg, B, a, v, r) for v, r in sc])
reg_seq, reg_stat = seq_best[:, None] - seq_mat, seq_best[:, None] - stat_mat
pol = {"static nominal (x = 56.12)": ("stat", np.argmin(abs(cg - x))), "static mean-optimal": ("stat", stat_mat.mean(0).argmax()), "static minimax-regret": ("stat", reg_stat.max(0).argmin()),
       "sequential nominal cutoff": ("seq", np.argmin(abs(cg - cnom))), "sequential Bayes cutoff": ("seq", seq_mat.mean(0).argmax()), "sequential minimax-regret": ("seq", reg_seq.max(0).argmin())}
rowsC = []
for name, (kind, i) in pol.items():
    m_ = stat_mat if kind == "stat" else seq_mat; r_ = reg_stat if kind == "stat" else reg_seq
    rowsC.append(dict(policy=name, x_or_cutoff=cg[i], U_low=m_[0, i], U_medium=m_[1, i], U_high=m_[2, i], mean_U=m_[:, i].mean(), worst_regret=r_[:, i].max()))
TC = pd.DataFrame(rowsC); print("Sequential oracle per scenario:", seq_best.round(4)); print("\nTable C — policies under three scenarios (regret vs sequential oracle)"); print(TC.round(3).to_string(index=False))
cb = cg[seq_mat.mean(0).argmax()]; tt = np.array([0, 10, 25, 50, cb])
post = np.array([[w*np.exp(-r*t) for (v, r), w in zip(sc, [1/3]*3)] for t in tt]); post /= post.sum(1, keepdims=True)
print("\nPosterior scenario weights after no discovery by effort t (low/medium/high):"); print(pd.DataFrame(post, index=[f"t = {t:.1f}" for t in tt], columns=["low", "medium", "high"]).round(3).to_string())
'''),
M(r"""
### 4.4 Part D — accumulated effort (H3)
Waiting time Erlang-$k$ with the same mean $1/p$ ($k = 1$ is the original). For the original's 81 configurations:
- apply the original first-order rule (with the Erlang density in $U'$);
- compare it with the global optimum on a 10,001-point grid.

Also report how the static optimum responds to $V$ in the nominal setting.
"""),
C(r'''
def U_k(x, B, a, V, p, k): return a*np.log1p(B - x) + V*gammainc(k, k*p*np.asarray(x))
def opt_rule_k(B, a, V, p, k):
    g = lambda x: V*gamma_dist.pdf(x, k, scale=1/(k*p)) - a/(1 + B - x)
    if g(0) <= 0: return 0.
    if g(B) >= 0: return float(B)
    return brentq(g, 0, B)
rowsD = []
for k_ in [1, 2, 3, 5]:
    wrong = 0; losses = []; vfrac = []
    for bb, aa, vv, pp in product([10, 50, 100], [1, 10, 50], [1, 10, 100], [.001, .03, .3]):
        gg = np.linspace(0, bb, 10001); uu = U_k(gg, bb, aa, vv, pp, k_); xr = opt_rule_k(bb, aa, vv, pp, k_); loss = uu.max() - U_k(xr, bb, aa, vv, pp, k_)
        losses.append(loss); wrong += loss > 1e-6
        if loss > 1e-6: vfrac.append(loss/vv)
    rowsD.append(dict(k=k_, configs_wrong=wrong, of=81, max_loss=max(losses), mean_loss=np.mean(losses), max_loss_over_V=max(vfrac) if vfrac else 0.))
TD = pd.DataFrame(rowsD); print("Table D1 — first-order rule versus global optimum (81 configurations)"); print(TD.round(4).to_string(index=False))
Vs = np.linspace(0, 120, 241); gg = np.linspace(0, B, 10001)
xstar = {k_: np.array([gg[U_k(gg, B, a, v_, p, k_).argmax()] for v_ in Vs]) for k_ in [1, 2, 5]}
for k_ in [1, 2, 5]:
    jumps = np.diff(xstar[k_]); j = jumps.argmax(); print(f"k = {k_}: largest jump in x*(V) is {jumps[j]:.2f} between V = {Vs[j]:.1f} and {Vs[j + 1]:.1f}")
print("Table D2 — nominal (V = 40, p = 0.03): global optimum by k:", {k_: round(gg[U_k(gg, B, a, V, p, k_).argmax()], 2) for k_ in [1, 2, 3, 5]})
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Part C:"),
C(r'''
print(TC[["policy", "x_or_cutoff", "mean_U", "worst_regret"]].round(3).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8)); xs_ = np.linspace(0, B, 501)
ax[0].plot(xs_, a*np.log1p(B - xs_), label='knowledge (exploitation)'); ax[0].plot(xs_, -V*np.expm1(-p*xs_), label='expected discovery'); ax[0].plot(xs_, U(xs_, B, a, V, p), label='total'); ax[0].axvline(x, ls='--', color="grey", label=f'optimum {x:.2f}')
ax[0].set(xlabel='exploration x (B = 100)', ylabel='utility', title='Static model, nominal'); ax[0].legend(fontsize=8)
rates = np.geomspace(.0001, 1, 300)
for vv in [10, 40, 100]: ax[1].semilogx(rates, [opt(B, a, vv, pp) for pp in rates], label=f'V={vv}')
ax[1].set(xlabel='discovery rate p', ylabel='optimal exploration', title='Non-monotone in p'); ax[1].legend(fontsize=8)
for j, nm in enumerate(['low', 'medium', 'high']): ax[2].plot(grid, reg[j], label=nm)
ax[2].plot(grid, reg.max(0), ls='--', color="k", label='worst regret'); ax[2].axvline(grid[choices['minimax regret']], ls=':', color="grey"); ax[2].set(xlabel='exploration x', ylabel='regret (static oracle)', title='Scenario regret', ylim=(0, 60)); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-023 as originally executed"); savefig("MCI-023_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Static versus sequential (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); cc_ = np.linspace(0, B, 401)
ax[0].plot(cc_, U(cc_, B, a, V, p), color="#4C72B0", label="static: x committed"); ax[0].plot(cc_, [U_seq(c, B, a, V, p) for c in cc_], color="#C44E52", label="sequential: cutoff c")
ax[0].axvline(x, color="#4C72B0", ls=":"); ax[0].axvline(cnom, color="#C44E52", ls=":"); ax[0].set_xlabel("x or cutoff c"); ax[0].set_ylabel("expected utility"); ax[0].legend(fontsize=8); ax[0].set_title("Nominal scenario (V = 40, p = 0.03)")
lab = [f"V={r.V}, p={r.p}" for r in TB.itertuples()]; xx_ = np.arange(len(TB)); w_ = .38
ax[1].bar(xx_ - w_/2, TB.static_U, w_, color="#4C72B0", label="static optimum"); ax[1].bar(xx_ + w_/2, TB.seq_U, w_, color="#C44E52", label="sequential optimum")
for i_, g_ in enumerate(TB.gain): ax[1].text(i_, max(TB.static_U[i_], TB.seq_U[i_]) + 3, f"+{g_:.1f}", ha="center", fontsize=8)
ax[1].set_xticks(xx_, lab, rotation=20, fontsize=8); ax[1].set_ylabel("expected utility"); ax[1].legend(fontsize=8); ax[1].set_title("Gain from stopping at discovery")
fig.suptitle("Fig. 2 — Returning unspent exploration budget"); savefig("MCI-023_fig2_sequential")
'''),
interp("F2", I),
M("### Figure 3 — Uncertain opportunities (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(cg, reg_stat.max(0), color="#4C72B0", label="static: worst regret"); ax[0].plot(cg, reg_seq.max(0), color="#C44E52", label="sequential: worst regret")
ax[0].plot(cg, stat_mat.mean(0).max() - stat_mat.mean(0), color="#4C72B0", ls="--", label="static: mean shortfall"); ax[0].plot(cg, seq_mat.mean(0).max() - seq_mat.mean(0), color="#C44E52", ls="--", label="sequential: mean shortfall")
ax[0].set_ylim(0, 40); ax[0].set_xlabel("x or cutoff c"); ax[0].set_ylabel("utility units"); ax[0].legend(fontsize=8); ax[0].set_title("Regret (vs. sequential oracle) and mean shortfall")
tt2 = np.linspace(0, 100, 201); P2 = np.array([[np.exp(-r*t)/3 for v, r in sc] for t in tt2]); P2 /= P2.sum(1, keepdims=True)
for j, (nm, col) in enumerate(zip(["low", "medium", "high"], ["#999999", "#DD8452", "#55A868"])): ax[1].plot(tt2, P2[:, j], color=col, label=nm)
ax[1].axvline(cb, color="#C44E52", ls=":", label=f"Bayes cutoff {cb:.1f}"); ax[1].set_xlabel("exploration spent without discovery"); ax[1].set_ylabel("posterior weight"); ax[1].legend(fontsize=8); ax[1].set_title("Implicit learning from 'not yet'")
fig.suptitle("Fig. 3 — Three equally weighted scenarios (illustrative)"); savefig("MCI-023_fig3_uncertain")
'''),
interp("F3", I),
M("### Figure 4 — Accumulated effort (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); CK = {1: "#4C72B0", 2: "#DD8452", 5: "#C44E52"}
for k_, col in CK.items(): ax[0].plot(gg, U_k(gg, B, a, V, p, k_), color=col, label=f"k = {k_}")
ax[0].set_xlabel("exploration x"); ax[0].set_ylabel("expected utility"); ax[0].set_title("Nominal: concave only for k = 1"); ax[0].legend(fontsize=8)
for k_, col in CK.items(): ax[1].plot(Vs, xstar[k_], color=col, label=f"k = {k_}")
ax[1].set_xlabel("discovery value V"); ax[1].set_ylabel("globally optimal exploration"); ax[1].set_title("Smooth for k = 1, jumps for k ≥ 2"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — Erlang-k waiting times with equal mean"); savefig("MCI-023_fig4_erlang")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: zero value or rate gives zero exploration; full exploration is possible; a threshold world can reverse the ranking. Added: the first-order rule fails for any $k \\ge 2$, and static allocation is never better than stopping at discovery."),
C(r'''
print(TD.round(3).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Correct concavity argument, corner conditions and Lambert W solution, all verified on 81 configurations.
- Monte Carlo validation of the expectation.
- Explicit robust-decision comparison.
- Candid limitations: no sequential reallocation, no learning, synthetic units, no novelty review.

**Findings**
1. *The omitted sequential reallocation is first-order, not a refinement.* Under the model's own assumptions (one-time reward, observable discovery), stopping at discovery raises expected utility by 7.9 units at the nominal setting.
2. *Every adaptive policy is a cutoff,* so the original's robust-decision analysis can be redone exactly over cutoffs.
3. *The first-order solution method depends on concavity,* which is a property of the memoryless (exponential) assumption. With cumulative effort it fails systematically.
4. *Regret measured against the static oracle* overstates how close the static robust choices are to the achievable optimum.
5. *Text-only audit statement* about MCI-022. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Sequential policies use only "discovery yet?"; oracles are used only as regret references |
| Standard baseline | Static optimum, original's robust static choices |
| Misses and false discoveries | Discovery probabilities reported; no false discoveries in the model |
| Uncertainty, seeds, saved figures | Exact integrals; MC check with SE ≤ 0.03; seeds 23, 2321 |

**Limitations.**
- Synthetic utility units and illustrative scenario weights.
- Discovery is assumed observable without error. A noisy discovery signal would bring back the false-discovery problems of MCI-014/015.
- A single discovery; log-utility exploitation; no discounting.
- The cutoff reduction does not hold when exploration yields partial information (e.g. intermediate results).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Corless, R. M., Gonnet, G. H., Hare, D. E. G., Jeffrey, D. J., & Knuth, D. E. (1996). On the Lambert W function. *Advances in Computational Mathematics, 5*, 329–359. https://doi.org/10.1007/BF02124750
- Weitzman, M. L. (1979). Optimal search for the best alternative. *Econometrica, 47*(3), 641–654. https://doi.org/10.2307/1910412

**MCI records.** Audit: `quarantine/MCI-023/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-012 (decision gain), MCI-019 (adaptive exploration), MCI-021 (all-miss-path argument).
"""),
]
