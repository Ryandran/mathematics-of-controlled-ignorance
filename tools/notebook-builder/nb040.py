from common import *

def cells(I):
    return [
identity("MCI-040", "Hybrid Exploration and Robust Discovery", "MCI-040_Hybrid_Exploration_and_Robust_Discovery.ipynb",
         "Can randomising between systematic and random exploration improve worst-case discovery when the target's geometry is uncertain, and is such 'robustness' robust outside the class it was optimised for?",
         {"pillar": "II — Reducing ignorance (robust exploration designs)",
          "provenance": "Stage 40 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-040 searches the unit circle with a budget B = 16 for a target of total measure w = 0.05 whose geometry is uncertain: k evenly spaced fragments (k = 1 … 16; k = 1 is contiguous).

**Designs.** Each design spends the budget on three kinds of action:
- an m-point randomly shifted grid;
- r IID points;
- optionally one diagnostic of reliability q, which costs two units.

**Results.**
- A linear programme over this finite library gives a mixed design with worst-case miss 0.4352 at q = 0.05, slightly below IID (0.4401). The pure 16-point grid has a worst case of 0.95.
- For q ≥ 0.3 the diagnostic alone is best.
- A stress test shows the mixed design failing outside its class: held-out periodicities give 0.51, and k = lcm(1,…,16) gives 0.72, whereas IID stays at 0.44 for every measurable target.

The original states that the LP is optimal only within the library and that it is not uniformly better than IID. Its own numbers raise a sharper question: is a 0.5-point gain inside the class worth a 28-point exposure outside it? MCI-038 (H3) showed that **stratified sampling** is never worse than IID for any measurable target, and it is not in the library.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Stratified sampling is the safe robust design.* Its worst case over k = 1…16 equals the IID bound (1 − w)^B. This bound holds for every measurable target, including held-out and LCM periodicities. Its average miss over the class is clearly lower than IID's. | Test |
| **H2** | *The price of out-of-class safety is small.* Among designs with a universal guarantee, the best in-class worst case is the stratified/IID value, only about 0.5 points above the original LP mix. Adding stratified sampling to the LP library changes the in-class optimum little. | Test |
| **H3** | *The trade-off persists with budget.* For B ∈ {8, 16, 32}, the LP mix's in-class gain over IID stays at about a point or less. Its loss on held-out periodicities and on the LCM target stays large. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
Target $H_{k,u} = \{x: \{k(x - u)\} < w\}$. An m-point shifted grid becomes $m/\gcd(m,k)$ distinct points under $x \mapsto kx$, so its miss is $G_k(m) = (1 - wm/\gcd(m,k))_+$. The risk of a design $(m, a)$ is $G_k(m)(1-w)^{B-m-2a}(1-q)^a$. The LP minimises $v$ subject to $\sum_j p_j R_{kj} \le v$ for all k.

### 2.2 Stratified sampling (H1)
One independent uniform point in each cell $[i/B, (i+1)/B)$. For any target with measure $m_i$ in cell $i$, the miss is $\prod_i(1 - Bm_i)$. Since $\log(1 - Bm_i)$ is concave, the product subject to $\sum m_i = w$ is maximised by the even split, giving $(1 - w)^B$, the IID value (MCI-038, §2.4). The guarantee therefore covers *every* measurable target of measure w, not only the k-periodic class. For a fixed target the miss depends on the phase u, and the worst over u is used.

### 2.3 Universal guarantee and its price (H2)
Call a design *universally safe* if its miss is at most $(1-w)^B$ for every measurable target of measure w. IID and stratified sampling are universally safe. Any design that puts positive weight on an m-point grid with m ≥ 2 is not: the target $k = \mathrm{lcm}(1,\dots,B)$ makes every grid act as a single point. The best in-class worst case among universally safe designs is therefore the IID/stratified value. The **price of safety** is its excess over the unrestricted LP value.

### 2.4 Budget (H3)
For each B, the class is k = 1…B, the held-out set k = B+1 … 4B, and the resonant target k = lcm(1,…,B), for which every grid has miss 1 − w per grid (one distinct point).

*Status: §2.1 established in the original; §2.2–2.3 analytic (concavity) and checked by simulation; §2.4 computed.*
"""),
M("## 3. Conceptual illustration\nLeft: one k-periodic target (k = 5) with an 8-point grid, IID points and one stratified point per cell. Right: why stratification cannot resonate — each cell contributes an independent chance proportional to the target measure inside it."),
C(SETUP),
C(r'''
import sys, scipy
from scipy.optimize import linprog
from math import gcd, lcm
print(sys.version.split()[0], np.__version__, scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6)); rng0 = np.random.default_rng(0); k0, w0, u0 = 5, .05, .02
for j_ in range(k0): ax[0].axvspan((u0 + j_/k0) % 1, (u0 + j_/k0) % 1 + w0/k0, color="#C44E52", alpha=.5, label="target (k = 5, measure 0.05)" if j_ == 0 else None)
ax[0].plot((rng0.random() + np.arange(8)/8) % 1, np.full(8, .75), "s", color="#55A868", label="8-point shifted grid"); ax[0].plot(rng0.random(8), np.full(8, .5), "o", color="#4C72B0", label="8 IID points")
ax[0].plot((np.arange(8) + rng0.random(8))/8, np.full(8, .25), "^", color="#DD8452", label="8 stratified points")
for i_ in range(9): ax[0].axvline(i_/8, color="#DD8452", lw=.4, ls=":")
ax[0].set(xlim=(0, 1), ylim=(0, 1), yticks=[], xlabel="position on the circle", title="Three ways to spend 8 probes"); ax[0].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.18))
mm_ = np.linspace(0, 1/8, 50); ax[1].plot(mm_*8, 1 - 8*mm_, color="#DD8452"); ax[1].set(xlabel="share of a cell covered by the target", ylabel="probability the cell's point misses", title="Stratified: each cell misses with prob. 1 − B·mᵢ")
savefig("MCI-040_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-040 experiment (H0)
Code copied from the original (seed 40), with plot commands moved to Figure 1.
"""),
C(r'''
B=16; w=.05; ks=np.arange(1,17)
pol=[(m,a) for a in [0,1] for m in range(B-2*a+1)]
def risk(ks,q):
 return np.array([[max(1-w*m/gcd(int(k),m),0) if m else 1 for m,a in pol] for k in ks]) * np.array([(1-w)**(B-m-2*a)*(1-q)**a for m,a in pol])
def solve(q,allowed=None):
 M=risk(ks,q); allowed=np.arange(len(pol)) if allowed is None else np.array(allowed); A=M[:,allowed]; d=len(allowed)
 opt=linprog(np.r_[np.zeros(d),1],A_ub=np.c_[A,-np.ones(len(ks))],b_ub=np.zeros(len(ks)),A_eq=[np.r_[np.ones(d),0]],b_eq=[1],bounds=[(0,None)]*d+[(0,1)],method='highs'); assert opt.success
 p=np.zeros(len(pol)); p[allowed]=opt.x[:-1]; assert np.max(M@p)<=opt.fun+1e-8
 return p,opt.fun
qs=[.05,.3,.8]; solutions={q:solve(q) for q in qs}
for q,(p,v) in solutions.items():
 print('q',q,'worst',v,'pure best',risk(ks,q).max(0).min(),'support',[(pol[i],round(x,8)) for i,x in enumerate(p) if x>1e-8])
p0,v0=solutions[.05]; iid=np.eye(len(pol))[pol.index((0,0))]; grid=np.eye(len(pol))[pol.index((16,0))]; diag=np.eye(len(pol))[pol.index((0,1))]
strategies={'IID':iid,'Grid16':grid,'Diagnostic+IID':diag,'Robust mixed':p0,'Optimistic mixed':solutions[.8][0]}
for q in qs:
 print('q',q,[(name,round((risk(ks,q)@p).max(),8)) for name,p in strategies.items()])
N=20000; rng=np.random.default_rng(40); out=[]; q=.05
for k in ks:
 for name,p in strategies.items():
  choices=rng.choice(len(pol),size=N,p=p); phase=rng.random(N); X=rng.random((N,B)); cue=rng.random(N); miss=np.ones(N,dtype=bool)
  for j,(m,a) in enumerate(pol):
   idx=np.flatnonzero(choices==j); r=B-m-2*a
   if not len(idx): continue
   if m: miss[idx]&=~((k*(phase[idx,None]+np.arange(m)/m)%1)<w).any(1)
   if r: miss[idx]&=~((k*X[idx,:r]%1)<w).any(1)
   if a: miss[idx]&=cue[idx]>=q
  exact=risk([k],q)[0]@p; out.append((k,name,miss.mean(),exact))
print('MC independent scenario-policy trials',len(out)*N,'max abs error',max(abs(z[2]-z[3]) for z in out))
for name in strategies: print(name,'MC worst',max(z[2] for z in out if z[1]==name),'exact worst',max(z[3] for z in out if z[1]==name))
K=lcm(*range(1,B+1)); hold=np.arange(17,65)
for name,p in strategies.items(): print(name,'held-out worst',round((risk(hold,.05)@p).max(),8),'LCM',round((risk([K],.05)@p)[0],8))
print('LCM period',K)
'''),
M(r"""
### 4.2 Part B — stratified sampling inside and outside the class (H1)
Exact. For each k the stratified miss is computed from the exact target measure in each of the B cells (interval arithmetic), for 400 phases u ∈ [0, 1); the worst and the average over u are reported. Classes: k = 1…16 (in-class), k = 17…64 (held out), k = lcm(1,…,16) = 720720 (exact evaluation at 3 phases; the bound of §2.2 covers all phases). Compared with IID, the original robust mix (q = 0.05) and the 16-point grid. A Monte Carlo check (seed 4021, 100,000 draws) is run for k = 1, 5 and 16 at the worst phase.
"""),
C(r'''
def strata_measure(k_, u_, n_, w_):
    m_ = np.zeros(n_); L_ = w_/k_
    for j_ in range(k_):
        a_ = (u_ + j_/k_) % 1; segs = [(a_, a_ + L_)] if a_ + L_ <= 1 else [(a_, 1.), (0., a_ + L_ - 1)]
        for s_, e_ in segs:
            for i_ in range(int(np.floor(s_*n_)), min(int(np.floor((e_ - 1e-15)*n_)), n_ - 1) + 1): m_[i_] += max(0., min(e_, (i_ + 1)/n_) - max(s_, i_/n_))
    return m_
def strat_miss(k_, u_, n_=16, w_=.05): return float(np.prod(1 - n_*strata_measure(k_, u_, n_, w_)))
U400 = np.linspace(0, 1, 401)[:-1]; rowsB = []
for k_ in list(range(1, 65)):
    v_ = np.array([strat_miss(k_, u_) for u_ in U400]); rp = (risk([k_], .05)@p0)[0]
    rowsB.append(dict(k=k_, set="in-class" if k_ <= 16 else "held-out", stratified_worst=v_.max(), stratified_mean=v_.mean(), worst_u=U400[v_.argmax()], iid=(1 - w)**B, robust_mix=rp, grid16=(risk([k_], .05)@grid)[0]))
TBk = pd.DataFrame(rowsB)
chk = max(strat_miss(K, u_) for u_ in [0., .1234567, .5])
summB = TBk.groupby("set")[["stratified_worst", "iid", "robust_mix", "grid16"]].max(); summB.loc["LCM k = 720720"] = [chk, (1 - w)**B, (risk([K], .05)@p0)[0], (risk([K], .05)@grid)[0]]
summB.loc["mean over in-class k (stratified: mean over u)"] = [TBk[TBk.set == "in-class"].stratified_mean.mean(), (1 - w)**B, TBk[TBk.set == "in-class"].robust_mix.mean(), TBk[TBk.set == "in-class"].grid16.mean()]
print("Table B1 — worst-case miss (rows 1–3) and mean miss (row 4)"); print(summB.round(4).to_string())
print("\nTable B2 — stratified worst and mean over phases, selected k"); print(TBk[TBk.k.isin([1, 2, 3, 4, 5, 8, 12, 16, 17, 24, 32, 64])][["k", "stratified_worst", "stratified_mean", "iid", "robust_mix"]].round(4).to_string(index=False))
rng = np.random.default_rng(4021)
for k_ in [1, 5, 16]:
    u_ = TBk.loc[TBk.k == k_, "worst_u"].iloc[0]; Xs = (np.arange(B) + rng.random((100000, B)))/B
    print(f"MC check k = {k_}, u = {u_:.4f}: simulated {(~((((k_*(Xs - u_)) % 1) < w).any(1))).mean():.4f}, exact {strat_miss(k_, u_):.4f}")
'''),
M(r"""
### 4.3 Part C — the price of out-of-class safety (H2)
Exact LPs at q = 0.05:
1. the original library (as in Part A);
2. the original library plus stratified sampling, with constraints for every (k, u) on a grid of 100 phases per k (grid, IID and diagnostic risks do not depend on u);
3. only universally safe designs (IID, stratified).

Reported: in-class worst case, held-out worst case and LCM risk.
"""),
C(r'''
U100 = np.linspace(0, 1, 101)[:-1]; Sk = np.array([[strat_miss(k_, u_) for u_ in U100] for k_ in ks]); Rorig = risk(ks, .05)
Arows = np.repeat(Rorig, len(U100), axis=0); Acol = Sk.reshape(-1, 1); A2 = np.c_[Arows, Acol]; d2 = A2.shape[1]
opt2 = linprog(np.r_[np.zeros(d2), 1], A_ub=np.c_[A2, -np.ones(len(A2))], b_ub=np.zeros(len(A2)), A_eq=[np.r_[np.ones(d2), 0]], b_eq=[1], bounds=[(0, None)]*d2 + [(0, 1)], method="highs"); assert opt2.success
p2 = opt2.x[:-1]; w_strat = p2[-1]; pg = p2[:-1]
def mix_risk_k(k_, pvec, ws_, phases=U100):
    base_ = (risk([k_], .05)@pvec)[0]
    return base_ + ws_*max(strat_miss(k_, u_) for u_ in phases) if ws_ > 0 else base_
rowsC = [dict(library="original (Part A)", in_class_worst=v0, held_out_worst=(risk(hold, .05)@p0).max(), LCM=(risk([K], .05)@p0)[0], stratified_weight=0.),
         dict(library="original + stratified", in_class_worst=opt2.fun, held_out_worst=max(mix_risk_k(k_, pg, w_strat) for k_ in hold), LCM=(risk([K], .05)@pg)[0] + w_strat*(1 - w)**B, stratified_weight=w_strat),
         dict(library="universally safe only (IID, stratified)", in_class_worst=min((1 - w)**B, TBk[TBk.set == "in-class"].stratified_worst.max()), held_out_worst=TBk[TBk.set == "held-out"].stratified_worst.max(), LCM=(1 - w)**B, stratified_weight=1.)]
TC = pd.DataFrame(rowsC); TC["price_vs_original_LP"] = TC.in_class_worst - v0
print("Table C — in-class optimum vs out-of-class exposure (q = 0.05)"); print(TC.round(4).to_string(index=False))
print("Support of LP with stratified:", [(pol[i_], round(x_, 4)) for i_, x_ in enumerate(pg) if x_ > 1e-6] + [("stratified", round(w_strat, 4))])
'''),
M(r"""
### 4.4 Part D — does the trade-off change with budget? (H3)
Exact, q = 0.05, w = 0.05. For B ∈ {8, 16, 32}: the original-style library (grid size m, optional diagnostic, rest IID), class k = 1…B. Reported: LP in-class worst case; IID / stratified bound $(1-w)^B$; LP worst case on held-out k = B+1…4B; LP risk on k = lcm(1,…,B), where every grid is a single effective point.
"""),
C(r'''
rowsD = []
for Bb in [8, 16, 32]:
    polB = [(m_, a_) for a_ in [0, 1] for m_ in range(Bb - 2*a_ + 1)]
    def riskB(kk, q_=.05):
        return np.array([[max(1 - w*m_/gcd(int(k_), m_), 0) if m_ else 1 for m_, a_ in polB] for k_ in kk])*np.array([(1 - w)**(Bb - m_ - 2*a_)*(1 - q_)**a_ for m_, a_ in polB])
    kc = np.arange(1, Bb + 1); Mb = riskB(kc); d_ = len(polB)
    o_ = linprog(np.r_[np.zeros(d_), 1], A_ub=np.c_[Mb, -np.ones(len(kc))], b_ub=np.zeros(len(kc)), A_eq=[np.r_[np.ones(d_), 0]], b_eq=[1], bounds=[(0, None)]*d_ + [(0, 1)], method="highs"); pb = o_.x[:-1]
    Kb = lcm(*range(1, Bb + 1)); lcm_risk = sum(pb[j_]*((1 - w if m_ else 1)*(1 - w)**(Bb - m_ - 2*a_)*(.95)**a_) for j_, (m_, a_) in enumerate(polB))
    rowsD.append(dict(B=Bb, iid_and_stratified_bound=(1 - w)**Bb, LP_in_class=o_.fun, in_class_gain=(1 - w)**Bb - o_.fun, LP_held_out_worst=(riskB(np.arange(Bb + 1, 4*Bb + 1))@pb).max(), LP_LCM=lcm_risk))
TD = pd.DataFrame(rowsD); TD["held_out_loss"] = TD.LP_held_out_worst - TD.iid_and_stratified_bound; TD["LCM_loss"] = TD.LP_LCM - TD.iid_and_stratified_bound
print("Table D — in-class gain vs out-of-class loss of the LP mix, by budget"); print(TD.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts B and C:"),
C(r'''
print(summB.round(4).to_string()); print(); print(TC.round(4).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for nm, p_ in strategies.items(): ax[0].plot(ks, risk(ks, .05)@p_, "o-", ms=3, label=nm)
ax[0].set(xlabel="target periodicity k", ylabel="exact miss probability", title="q = 0.05"); ax[0].legend(fontsize=7)
for nm in strategies:
    a_ = np.array([[z_[0], z_[2] - z_[3]] for z_ in out if z_[1] == nm]); ax[1].plot(a_[:, 0], 100*a_[:, 1], ".-", label=nm)
ax[1].axhline(0, color="grey"); ax[1].set(xlabel="target periodicity", ylabel="MC − exact (pp)", title="Simulation check"); ax[1].legend(fontsize=7)
qc = np.linspace(0, 1, 51)
for nm, p_ in strategies.items(): ax[2].plot(qc, [(risk(ks, q_)@p_).max() for q_ in qc], label=nm)
ax[2].plot(qc, [solve(q_)[1] for q_ in qc], "k--", label="LP (known lower q)"); ax[2].set(xlabel="diagnostic reliability q", ylabel="worst risk, k = 1…16", title="Reliability"); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-040 as originally executed"); savefig("MCI-040_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Stratified sampling across periodicities (H1)"),
C(r'''
fig, ax = plt.subplots(figsize=(13, 4.2))
ax.plot(TBk.k, TBk.robust_mix, "o-", ms=3, color="#8172B3", label="LP robust mix (original)"); ax.plot(TBk.k, TBk.stratified_worst, "s-", ms=3, color="#DD8452", label="stratified, worst phase"); ax.plot(TBk.k, TBk.stratified_mean, ":", color="#DD8452", label="stratified, mean over phase")
ax.axhline((1 - w)**B, color="#4C72B0", ls="--", label="IID = universal bound (1 − w)^B"); ax.axvspan(.5, 16.5, color="grey", alpha=.08); ax.text(8, .2, "optimisation class", ha="center", fontsize=8)
ax.set(xlabel="target periodicity k", ylabel="miss probability", ylim=(.15, .75), title="In-class (shaded) and held-out periodicities"); ax.legend(fontsize=8)
fig.suptitle("Fig. 2 — Stratification never exceeds the IID bound; the LP mix does outside its class"); savefig("MCI-040_fig2_stratified")
'''),
interp("F2", I),
M("### Figure 3 — The price of safety (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4)); xx_ = np.arange(len(TC))
for k_, (c_, cc, lb_) in enumerate([("in_class_worst", "#55A868", "in-class worst"), ("held_out_worst", "#DD8452", "held-out worst"), ("LCM", "#C44E52", "LCM target")]): ax.bar(xx_ + (k_ - 1)*.27, TC[c_], .27, color=cc, label=lb_)
ax.axhline((1 - w)**B, color="k", ls=":", label="universal bound"); ax.set_xticks(xx_, TC.library, fontsize=8); ax.set(ylabel="miss probability", ylim=(0, .8)); ax.legend(fontsize=8)
fig.suptitle("Fig. 3 — Half a point in-class buys up to 28 points of exposure"); savefig("MCI-040_fig3_price")
'''),
interp("F3", I),
M("### Figure 4 — Budget dependence (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4)); xx_ = np.arange(len(TD))
for k_, (c_, cc, lb_) in enumerate([("in_class_gain", "#55A868", "in-class gain of LP over IID"), ("held_out_loss", "#DD8452", "held-out loss"), ("LCM_loss", "#C44E52", "LCM loss")]): ax.bar(xx_ + (k_ - 1)*.27, 100*TD[c_], .27, color=cc, label=lb_)
ax.axhline(0, color="k", lw=.6); ax.set_xticks(xx_, [f"B = {b_}" for b_ in TD.B]); ax.set(ylabel="percentage points"); ax.legend(fontsize=8)
fig.suptitle("Fig. 4 — Small in-class gains, large out-of-class losses at every budget"); savefig("MCI-040_fig4_budget")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexample (k = lcm(1,…,16) defeats every grid) remains valid and is the key to H2. Added: a design that is 'robust' by LP but loses to IID on 18 of the 48 held-out periodicities; a design (stratified) that is never beaten by the LP mix by more than half a point inside the class and beats it by up to 28 points outside."),
C(r'''
print(TBk[TBk.set == "held-out"][["k", "robust_mix", "stratified_worst"]].sort_values("robust_mix", ascending=False).head(6).round(4).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here. The original's Monte Carlo maximum error (0.0098 with 20,000 draws) is the largest of 80 deviations, each with SE ≈ 0.0035, so about 2.8 SE, plausible as a maximum.

**Strengths of the original.**
- An exact risk formula for grids on periodic targets (via gcd) and a correct finite LP with verified constraints.
- An honest stress test (held-out and LCM periodicities) that reveals the limit of the LP design.
- Clear statement that optimality is relative to the library.

**Findings**
1. *The library omits the design that dominates the trade-off:* stratified sampling, universally safe and better than IID on average.
2. *The LP's in-class gain is small (≈ 0.5 points) relative to its out-of-class exposure (7–28 points).*
3. *The trade-off is stable across budgets.*
4. *Text-only audit statement* about MCI-039. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; LP and risk functions reused in C–D) |
| No oracle in selection | Designs are fixed before targets; worst case over phase for stratified |
| Standard baseline | IID, stratified sampling, LP over the original library |
| Misses and false discoveries | Miss probabilities; perfect detectors without false alarms (as in the original) |
| Uncertainty, seeds, saved figures | Exact computations; Monte Carlo check (100,000 draws) for stratified; seeds 40, 4021 |

**Limitations.**
- Periodic targets only (plus the universal bound); phase grid of 100–400 values for worst-case u (the true worst case over u can be marginally higher).
- Diagnostic reliability fixed at q = 0.05 in Parts C–D; for q ≥ 0.3 the diagnostic dominates, as in the original.
- No adaptive policies beyond the original's single diagnostic.
"""),
interp("CONC", I),
M(r"""
## 10. References

No external sources beyond linear programming and elementary measure arguments are used; the stratified bound is derived in MCI-038.

**MCI records.** Audit: `quarantine/MCI-040/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-021 (systematic vs random), MCI-037 (certificates and out-of-class mechanisms), MCI-038 (stratified sampling), MCI-039 (clue reliability).
"""),
]
