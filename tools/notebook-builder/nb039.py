from common import *

def cells(I):
    return [
identity("MCI-039", "Adaptive Discovery and the Limits of Adaptivity", "MCI-039_Adaptive_Discovery_and_the_Limits_of_Adaptivity.ipynb",
         "When does feedback reduce the risk of missing a mechanism, and how should a searcher use clues of unknown reliability?",
         {"pillar": "II — Reducing ignorance (adaptive search)",
          "provenance": "Stage 39 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-039 proves a **no-clue theorem**: with hit/miss feedback from point queries and a single fixed target, adaptivity cannot beat the best non-adaptive design. The all-negative path of any adaptive policy is a fixed sequence (given its seed). It then studies an **informative clue**: 8 cells, a budget of 3 actions, and an optional diagnostic that names the correct cell with probability q (otherwise a uniform wrong cell). Results:
- the diagnostic pays only when q > 13/48 ≈ 0.27;
- if q is unknown in [0, 1], fixed search (hit 3/8) is the minimax choice, because at q = 1/8 the clue carries no information.

Both results are correct; the derivations check out (we verified, e.g., that "query, then diagnose, then query" gives the same hit probability (1 + 6q)/7 as "diagnose first"). They answer *worst-case* questions for a *single* search with *binary* feedback. Three natural questions remain:
- What if the goal is not to lose much relative to what was possible (regret)?
- What if the same clue source is used again and again?
- What if feedback says more than hit or miss?

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Minimax regret.* Fixed search is minimax for hit probability but has a worst-case regret of 0.625 (when the clue is perfect). Mixing fixed search and clue-trusting cuts the worst-case regret to about 0.17. | Test |
| **H2** | *Learning the clue across tasks.* When the same clue source serves many searches, a Thompson-sampling searcher learns q from verified clues. Its cumulative regret stays far below both "always fixed" and "always trust" across environments with q from 0.05 to 0.9. | Test |
| **H3** | *Adaptivity's limit is a property of the feedback.* If a miss also reveals the direction of the target (correct with probability p), adaptive bisection finds a target of width w in about log₂(1/w) queries instead of 1/w. With noisy directions (p = 0.8, 0.65) probabilistic bisection still beats the minimax grid by a wide margin. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
For binary hit/miss feedback the all-negative path is fixed given the seed, so $R^*_{\text{adaptive}} = R^*_{\text{fixed}} = \max(1 - nw, 0)$. In the clue model, the posterior after clue $S = s$ is $q$ on $s$ and $(1-q)/7$ on each other cell, so the best diagnostic-first policy hits with probability $\max((1+6q)/7,\ 2(1-q)/7)$; fixed search hits 3/8. Diagnosis pays iff $q > 13/48$.

### 2.2 Minimax regret (H1)
Regret $= \mathrm{best}(q) - \mathrm{hit}(q)$ with $\mathrm{best}(q) = \max(3/8, (1+6q)/7)$. For the mixture "fixed with probability λ, trust otherwise",
$$\max_q \mathrm{regret} = \max\big((1-\lambda)\tfrac{13}{56},\ \lambda\tfrac58\big),$$
attained at q = 0 and q = 1. It is minimised at $\lambda^* = 13/48$, with worst regret $\tfrac58\cdot\tfrac{13}{48} = 65/384 \approx 0.169$. Fixed search (λ = 1) has worst regret 5/8; always trusting (λ = 0) has 13/56 ≈ 0.232.

### 2.3 Learning across tasks (H2)
Each trusting search queries the clue cell first, which reveals whether the clue was correct: a Bernoulli(q) observation. With a Beta(1, 1) prior on q, Thompson sampling (Thompson, 1933) draws $\tilde q$ from the posterior and trusts the clue iff $(1 + 6\tilde q)/7 > 3/8$. Fixed searches reveal nothing about q.

### 2.4 Directional feedback (H3)
On [0, 1] with a target interval of width w and centre c, a missed query at x also reports whether c is left or right of x, correctly with probability p.
- **p = 1:** bisection halves the candidate set at each miss, so a hit is certain after about $\lceil\log_2(1/w)\rceil$ queries.
- **p < 1:** the probabilistic bisection algorithm queries the posterior median and multiplies the posterior by p on the indicated side and by 1 − p on the other (Waeber, Frazier & Henderson, 2013).
- **Non-adaptive grid:** ignores directions, so its miss risk stays $\max(1 - nw, 0)$.

The no-clue theorem does not apply here because the all-negative path now branches on the reported directions.

*Status: §2.1–2.2 analytic; §2.3–2.4 standard algorithms, evaluated by simulation.*
"""),
M("## 3. Conceptual illustration\nLeft: hit probability of each pure policy against clue reliability q, and the regret of fixed search. Right: with directional feedback, each miss halves the region that can still contain the target."),
C(SETUP),
C(r'''
import sys
print(sys.version.split()[0], np.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); qq = np.linspace(0, 1, 201)
ax[0].plot(qq, np.full_like(qq, 3/8), label="fixed search 3/8"); ax[0].plot(qq, (1 + 6*qq)/7, label="trust clue (1+6q)/7"); ax[0].plot(qq, 2*(1 - qq)/7, label="avoid clue 2(1−q)/7")
ax[0].fill_between(qq, 3/8, np.maximum(3/8, (1 + 6*qq)/7), color="#C44E52", alpha=.15, label="regret of fixed search"); ax[0].axvline(13/48, color="grey", ls=":"); ax[0].set(xlabel="clue reliability q", ylabel="hit probability", title="Clue model (8 cells, 3 actions)"); ax[0].legend(fontsize=8)
c0 = .59; lo, hi = 0., 1.
for k_ in range(5):
    x_ = (lo + hi)/2; ax[1].plot([lo, hi], [k_, k_], color="#4C72B0", lw=6, alpha=.5); ax[1].plot(x_, k_, "k|", ms=12)
    lo, hi = (x_, hi) if c0 > x_ else (lo, x_)
ax[1].axvline(c0, color="#C44E52", ls="--", label="target"); ax[1].set_yticks(range(5)); ax[1].invert_yaxis(); ax[1].set(xlabel="position", ylabel="query number", title="Directional feedback: bisection"); ax[1].legend(fontsize=8)
savefig("MCI-039_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-039 experiment (H0)
Code copied from the original (seed 39), with plot commands moved to Figure 1.
"""),
C(r'''
rng=np.random.default_rng(39)
N=50000
ns=[4,8,16,32,64]; ws=[.01,.03,.05,.1]
U=rng.random(N); X=rng.random((N,max(ns)))
res=[]
for n in ns:
 for w in ws:
  iid=np.mean(~(X[:,:n]<w).any(1))
  grid=np.mean(~(((U[:,None]+np.arange(n)/n)%1)<w).any(1))
  res.append((n,w,iid,grid,(1-w)**n,max(1-n*w,0)))
print('circle max abs error',max(max(abs(r[2]-r[4]),abs(r[3]-r[5])) for r in res))
print('n,w,iid,grid,theory iid,theory grid')
for r in res:
 if r[1]==.03: print(r)
qvals=np.array([0,.05,.125,.25,13/48,.4,.6,.8,1.])
U=rng.random(N); wrong=rng.integers(1,8,N); order=np.argsort(rng.random((N,8)),axis=1)
base=(order[:,:3]==0).any(1)
results=[]
for q in qvals:
 s=np.where(U<q,0,wrong)
 other=order[order!=s[:,None]].reshape(N,7)
 trust=(s==0)|(other[:,0]==0)
 reverse=(other[:,:2]==0).any(1)
 optimal=max(3/8,(1+6*q)/7,2*(1-q)/7)
 chosen=base if optimal==3/8 else (trust if q>=1/8 else reverse)
 results.append([q,base.mean(),trust.mean(),reverse.mean(),chosen.mean(),optimal])
print('q, fixed hit, trust hit, reverse hit, optimal-policy MC hit, optimal exact hit')
for r in results:print(' '.join(f'{v:.6f}' for v in r))
qgrid=np.linspace(0,1,201); tgrid=np.linspace(0,1,201)
hits=tgrid[:,None]*(1+6*qgrid)/7+(1-tgrid[:,None])*2*(1-qgrid)/7
worst=hits.min(1); i=worst.argmax(); print('diagnostic-only robust trust weight, worst hit',tgrid[i],worst[i]);print('fixed robust hit',3/8)
assert np.isclose(worst[i],.25)
'''),
M(r"""
### 4.2 Part B — minimax regret (H1)
Deterministic. Mixtures "fixed search with probability λ, trust the clue otherwise" for λ on a grid of 4801 points and q on a grid of 2001 points; worst-case regret and worst-case hit for each λ. Also checked by simulation (seed 3921, 200,000 searches at q = 0 and q = 1 for λ*).
"""),
C(r'''
lg = np.linspace(0, 1, 4801); qg = np.linspace(0, 1, 2001); best_q = np.maximum(3/8, (1 + 6*qg)/7)
hitm = lg[:, None]*3/8 + (1 - lg[:, None])*(1 + 6*qg)/7; regm = best_q - hitm
wr = regm.max(1); wh = hitm.min(1); il = wr.argmin()
TBr = pd.DataFrame([dict(policy="fixed search (λ = 1)", worst_regret=wr[-1], worst_hit=wh[-1]), dict(policy="always trust (λ = 0)", worst_regret=wr[0], worst_hit=wh[0]),
                    dict(policy=f"minimax-regret mix (λ = {lg[il]:.4f}; theory 13/48 = {13/48:.4f})", worst_regret=wr[il], worst_hit=wh[il])])
print("Table B — worst-case regret and worst-case hit over q ∈ [0, 1]"); print(TBr.round(4).to_string(index=False)); print("theory: worst regret of the mix = 65/384 =", round(65/384, 4))
rng = np.random.default_rng(3921); NS = 200000; lam = 13/48
for qv in [0., 1.]:
    tgt = rng.integers(0, 8, NS); use_fixed = rng.random(NS) < lam
    fixed_hit = np.array([t_ in c_ for t_, c_ in zip(tgt, np.argsort(rng.random((NS, 8)), axis=1)[:, :3])])
    clue = np.where(rng.random(NS) < qv, tgt, (tgt + rng.integers(1, 8, NS)) % 8); other = (clue + rng.integers(1, 8, NS)) % 8
    trust_hit = (clue == tgt) | (other == tgt); h_ = np.where(use_fixed, fixed_hit, trust_hit).mean()
    print(f"simulated mix at q = {qv:.0f}: hit {h_:.4f}, regret {max(3/8, (1 + 6*qv)/7) - h_:.4f}")
'''),
M(r"""
### 4.3 Part C — learning the clue's reliability across searches (H2)
Seed 3931. An environment has a fixed unknown q ∈ {0.05, 0.2, 0.3, 0.5, 0.9}. A searcher faces 300 independent searches (new target each time) with the same clue source. Policies: always fixed, always trust, Thompson sampling (§2.3), and the oracle that knows q. 500 replications per environment. Reported: cumulative regret relative to the oracle after 300 searches (expected-hit regret, so it has no sampling noise from the target draws) and the share of searches in which Thompson trusted the clue.
"""),
C(r'''
rng = np.random.default_rng(3931); T_, R_ = 300, 500; rowsC = []; CURV = {}
for qv in [.05, .2, .3, .5, .9]:
    hit_trust = (1 + 6*qv)/7; best_ = max(3/8, hit_trust); a_ = np.ones(R_); b_ = np.ones(R_); reg_ts = np.zeros((R_, T_)); ntrust = np.zeros(R_)
    for t_ in range(T_):
        tr_ = (1 + 6*rng.beta(a_, b_))/7 > 3/8; ntrust += tr_
        reg_ts[:, t_] = best_ - np.where(tr_, hit_trust, 3/8)
        ok = rng.random(R_) < qv; a_ += tr_ & ok; b_ += tr_ & ~ok
    cum = reg_ts.cumsum(1); CURV[qv] = cum.mean(0)
    rowsC.append(dict(q=qv, oracle_policy="trust" if hit_trust > 3/8 else "fixed", regret_always_fixed=T_*(best_ - 3/8), regret_always_trust=T_*(best_ - hit_trust),
                      regret_thompson=cum[:, -1].mean(), regret_thompson_p95=np.quantile(cum[:, -1], .95), thompson_trust_share=ntrust.mean()/T_))
TC = pd.DataFrame(rowsC); print(f"Table C — cumulative expected-hit regret after {T_} searches (500 replications)"); print(TC.round(3).to_string(index=False))
print("Worst case over environments:", TC[["regret_always_fixed", "regret_always_trust", "regret_thompson"]].max().round(2).to_dict())
'''),
M(r"""
### 4.4 Part D — directional feedback (H3)
Seed 3941. Target interval of width w = 0.01 with centre uniform on [w/2, 1 − w/2]. A query at x hits iff |x − c| < w/2; otherwise it reports the side of c, correct with probability p ∈ {1, 0.8, 0.65}. Policies:
- non-adaptive randomly shifted grid (exact: max(1 − nw, 0));
- (probabilistic) bisection: query the posterior median on a 4000-point grid and update by p / (1 − p).

Budgets n = 1…40; 4000 targets per (p, n).
"""),
C(r'''
rng = np.random.default_rng(3941); wD = .01; G_ = (np.arange(4000) + .5)/4000; NT = 4000; rowsD = []
inside = (G_ >= wD/2) & (G_ <= 1 - wD/2)
for p_ in [1., .8, .65]:
    c_ = rng.uniform(wD/2, 1 - wD/2, NT); post = np.tile(inside/inside.sum(), (NT, 1)); found = np.full(NT, 41)
    for k_ in range(1, 41):
        act = found > 40
        if not act.any(): break
        cdf = post[act].cumsum(1); x_ = G_[(cdf < .5).sum(1)]; hit_ = np.abs(x_ - c_[act]) < wD/2
        idx = np.where(act)[0]; found[idx[hit_]] = k_
        right = c_[act] > x_; say_right = np.where(rng.random(act.sum()) < p_, right, ~right)
        lik = np.where((G_[None, :] > x_[:, None]) == say_right[:, None], p_, 1 - p_) if p_ < 1 else ((G_[None, :] > x_[:, None]) == say_right[:, None]).astype(float)
        upd = post[act]*lik*(np.abs(G_[None, :] - x_[:, None]) >= wD/2); post[act] = upd/upd.sum(1, keepdims=True)
    for n_ in [5, 7, 10, 15, 20, 30, 40]: rowsD.append(dict(p=p_, n=n_, adaptive_miss=(found > n_).mean(), grid_miss=max(1 - n_*wD, 0)))
    rowsD.append(dict(p=p_, n="median queries to hit", adaptive_miss=np.median(found), grid_miss=np.nan))
TD = pd.DataFrame(rowsD); print("Table D — miss probability with directional feedback (w = 0.01; grid needs 100 queries for certainty)"); print(TD.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts B and C:"),
C(r'''
print(TBr.round(4).to_string(index=False)); print(); print(TC[["q", "regret_always_fixed", "regret_always_trust", "regret_thompson"]].round(2).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8)); rows_ = np.array([r_ for r_ in res if r_[1] == .03])
ax[0].plot(rows_[:, 0], rows_[:, 2], "o", label="IID MC"); ax[0].plot(rows_[:, 0], rows_[:, 3], "s", label="grid MC"); ax[0].plot(rows_[:, 0], rows_[:, 4], label="IID exact"); ax[0].plot(rows_[:, 0], rows_[:, 5], label="minimax exact")
ax[0].set(xlabel="point queries", ylabel="miss probability", title="No clue: fixed grid attains adaptive minimax (w = 0.03)"); ax[0].legend(fontsize=8)
R_ = np.array(results); ax[1].plot(qvals, 1 - R_[:, 1], "o-", label="fixed"); ax[1].plot(qvals, 1 - R_[:, 2], "o-", label="trust clue"); ax[1].plot(qvals, 1 - R_[:, 3], "o-", label="avoid clue"); ax[1].plot(qvals, 1 - R_[:, 5], "k--", label="optimal exact")
ax[1].set(xlabel="clue reliability q", ylabel="miss probability", title="Adaptivity needs informative feedback"); ax[1].legend(fontsize=8)
ax[2].plot(tgrid, worst, label="worst hit over q (diagnostic policies)"); ax[2].axhline(3/8, ls="--", color="grey", label="fixed search"); ax[2].set(xlabel="probability of trusting the clue", ylabel="worst-case hit", title="Unknown q: fixed search is minimax"); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-039 as originally executed"); savefig("MCI-039_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Minimax hit versus minimax regret (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(lg, wr, color="#C44E52", label="worst-case regret"); ax[0].plot(lg, wh, color="#4C72B0", label="worst-case hit"); ax[0].axvline(13/48, color="grey", ls=":", label="λ* = 13/48")
ax[0].set(xlabel="probability λ of fixed search", ylabel="probability", title="Two criteria, two optimal policies"); ax[0].legend(fontsize=8)
for lv, cc, lb_ in [(1, "#4C72B0", "fixed (λ = 1)"), (0, "#DD8452", "trust (λ = 0)"), (13/48, "#55A868", "mix (λ = 13/48)")]: ax[1].plot(qg, best_q - (lv*3/8 + (1 - lv)*(1 + 6*qg)/7), color=cc, label=lb_)
ax[1].set(xlabel="clue reliability q", ylabel="regret", title="Regret profiles"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — 'Never lose much' prefers a hedge, not fixed search"); savefig("MCI-039_fig2_regret")
'''),
interp("F2", I),
M("### Figure 3 — Learning a clue source across searches (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); tt_ = np.arange(1, T_ + 1)
for qv, cc in zip(CURV, ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#C44E52"]): ax[0].plot(tt_, CURV[qv], color=cc, label=f"q = {qv}")
ax[0].set(xlabel="search number", ylabel="cumulative regret (Thompson)", title="Regret flattens as q is learned"); ax[0].legend(fontsize=8)
xx_ = np.arange(len(TC));
for k_, (c_, cc, lb_) in enumerate([("regret_always_fixed", "#4C72B0", "always fixed"), ("regret_always_trust", "#DD8452", "always trust"), ("regret_thompson", "#55A868", "Thompson")]): ax[1].bar(xx_ + (k_ - 1)*.27, TC[c_], .27, color=cc, label=lb_)
ax[1].set_xticks(xx_, [f"q = {q_}" for q_ in TC.q]); ax[1].set_yscale("symlog", linthresh=1); ax[1].set(ylabel="cumulative regret after 300 searches", title="Across environments"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — Clues of unknown reliability become valuable when reused"); savefig("MCI-039_fig3_learning")
'''),
interp("F3", I),
M("### Figure 4 — Directional feedback (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4)); nn_ = np.arange(1, 101); ax.plot(nn_, np.maximum(1 - nn_*wD, 0), "k--", label="non-adaptive minimax (grid)")
for p_, cc in [(1., "#55A868"), (.8, "#4C72B0"), (.65, "#C44E52")]:
    g_ = TD[(TD.p == p_) & (TD.n != "median queries to hit")]; ax.plot(g_.n.astype(int), g_.adaptive_miss, "o-", color=cc, label=f"(probabilistic) bisection, p = {p_}")
ax.set_xscale("log"); ax.set(xlabel="queries n", ylabel="miss probability", ylim=(-.02, 1.02), title="w = 0.01"); ax.legend(fontsize=8)
fig.suptitle("Fig. 4 — Adaptivity is limited by the feedback, not by adaptivity itself"); savefig("MCI-039_fig4_direction")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's results remain valid within their scope (binary feedback; single search; worst-case hit). Added: a policy that is minimax for hits but has large regret; an unreliable clue source that becomes valuable when reused; feedback under which adaptivity gives an exponential gain."),
C(r'''
print(TBr.round(4).to_string(index=False)); print(); print(TD[TD.n == "median queries to hit"].to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, 2.3.5) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A correct no-clue theorem (the all-negative-path argument) including imperfect detection with the integer convex envelope.
- An exact analysis of the clue model, with the reversal case and the 13/48 threshold; we additionally verified that querying before diagnosing gives the same (1 + 6q)/7.
- A correct minimax conclusion for unknown q, with the uninformative case q = 1/8 identified as decisive.

**Findings**
1. *Minimax hit is one criterion;* under minimax regret the optimal policy is a hedge, with worst regret 0.169 instead of 0.625.
2. *The single-search framing hides the value of learning;* across repeated searches an unknown clue source is learned quickly.
3. *The no-clue theorem's scope is the feedback type;* richer feedback (direction) makes adaptivity exponentially valuable, even when noisy.
4. *Text-only audit statement* about MCI-038. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; fixed and trust policies reused in B–C) |
| No oracle in selection | Thompson uses only verified clues; the oracle policy is the regret reference |
| Standard baseline | Fixed search, always-trust, Thompson sampling, (probabilistic) bisection, non-adaptive grid |
| Misses and false discoveries | Miss probabilities and regrets; no false positives (as in the original) |
| Uncertainty, seeds, saved figures | 500 replications (C), 4000 targets (D), 200,000 searches (B check); seeds 39, 3921, 3931, 3941 |

**Limitations.**
- The clue model is the original's (one clue, 8 cells, budget 3); learning assumes a stationary clue source.
- Directional feedback assumes a known, symmetric error rate p; misspecified p is not studied.
- No costs for diagnostics beyond one action; no moving targets.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in view of the evidence of two samples. *Biometrika, 25*(3/4), 285–294. https://doi.org/10.1093/biomet/25.3-4.285
- Waeber, R., Frazier, P. I., & Henderson, S. G. (2013). Bisection search with noisy responses. *SIAM Journal on Control and Optimization, 51*(3). https://doi.org/10.1137/120861898

**MCI records.** Audit: `quarantine/MCI-039/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-019 (adaptive expansion), MCI-023 (exploration allocation), MCI-035 (adaptive interventions), MCI-038 (coverage).
"""),
]
