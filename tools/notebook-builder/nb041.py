from common import *

def cells(I):
    return [
identity("MCI-041", "Epistemic Risk Certificate", "MCI-041_Epistemic_Risk_Certificate.ipynb",
         "Can a search procedure certify, with a stated confidence, an upper bound on its probability of missing a specified mechanism, and which design choices make such a certificate valid and attainable?",
         {"pillar": "I — Quantifying ignorance (certified miss bounds)",
          "provenance": "Stage 41 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-041 proposes an **Epistemic Risk Certificate (ERC)**. An ERC is a declared record containing:
- the alternative class and the observation model;
- the frozen policy, budget and target miss bound δ;
- the confidence parameter γ, the validation evidence, the scope and the review triggers.

It certifies a *conditional* miss probability inside the declared class. It is not a posterior probability of absence.

**Original demonstration.**
- *Policy:* the MCI-040 LP mix (grids and IID points, B = 16, w = 0.05) over k = 1…16.
- *Validation:* N = 2000 simulated searches per scenario, with one-sided Clopper–Pearson upper bounds at level γ/K (Bonferroni, K = 16).
- *Result:* the true worst-case miss is 0.4352, below the target δ = 0.48. The largest Bonferroni bound, however, is 0.4818, so the certificate reads **NOT CERTIFIED**.
- *Further sections:*
  - marginal and simultaneous coverage;
  - zero-miss validation budgets;
  - a two-hit detector model in which a single-hit calibration cannot distinguish independent from shared failures.

The original remarks that a bound on the *maximum* risk may not need Bonferroni, yet its PASS/FAIL rule uses Bonferroni. That remark has a precise basis: certifying "every scenario has miss ≤ δ" is an **intersection–union test** (Berger, 1982), which needs no multiplicity adjustment.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Multiplicity.* For the decision "max_j r_j ≤ δ", unadjusted per-scenario bounds at level γ (IUT) keep the false-certification probability ≤ γ for every configuration in the null. They are much more powerful than Bonferroni. The original's NOT CERTIFIED is mainly a power loss from an unnecessary adjustment. | Test |
| **H2** | *Optional stopping.* Repeating validation in batches and certifying at the first pass inflates false certification well above γ. Splitting γ across the planned looks restores control. | Test |
| **H3** | *Dependence.* A two-hit bound computed from single-hit calibration under independence undercovers when detector failures are positively dependent. The Fréchet bound (one minus the calibrated single-hit probability) and direct validation of the joint event are valid for any dependence. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
In scenario j, $X_j \sim \mathrm{Bin}(N, r_j)$ misses are observed. The one-sided Clopper–Pearson upper bound at level α is $U_j(\alpha) = \mathrm{Beta}^{-1}(1-\alpha;\, X_j+1,\, N-X_j)$, with $U_j = 1$ if $X_j = N$ (Clopper & Pearson, 1934). It satisfies $P(U_j(\alpha) \ge r_j) \ge 1-\alpha$. By the union bound, $P(U_j(\gamma/K) \ge r_j\ \forall j) \ge 1-\gamma$, whatever the dependence across scenarios.

### 2.2 Certifying the maximum (H1)
The certificate decides between $H_0: \max_j r_j > \delta$ (a *union* of the sets $\{r_j > \delta\}$) and $H_1: r_j \le \delta$ for all j. The intersection–union test rejects $H_0$ (certifies) iff $U_j(\gamma) \le \delta$ for every j.

**Size.** If $H_0$ holds, pick $j^*$ with $r_{j^*} > \delta$. Then
$$P(\text{certify}) \le P(U_{j^*}(\gamma) \le \delta) \le P(U_{j^*}(\gamma) < r_{j^*}) \le \gamma .$$
No adjustment for K is needed, and no independence assumption (Berger, 1982).

**What is lost.** The individual bounds $U_j(\gamma)$ are then only *marginal* 95% bounds. A list of them is not a simultaneous statement, which still needs γ/K.

**Power.** With a common N, the pass probability is $\prod_j F_{\mathrm{Bin}(N,r_j)}(c)$, where c is the largest count with $U(c) \le \delta$ (independent scenarios). The zero-miss budget falls from $\lceil \log(\gamma/K)/\log(1-\delta)\rceil$ to $\lceil \log\gamma/\log(1-\delta)\rceil$.

### 2.3 Optional stopping (H2)
If validation is extended in batches and the certificate is issued at the first look where all bounds pass, the false-certification probability is $P(\exists \ell: \text{pass at look } \ell)$. This can exceed γ. With L planned looks, testing each look at γ/L restores $\le \gamma$ by the union bound. Anytime-valid confidence sequences (Howard et al., 2021) avoid fixing L but are not implemented here.

### 2.4 Dependence between hits (H3)
Two hits, each detected with probability p. Under the mixture model, with probability λ the two outcomes are a single shared draw, otherwise they are independent. The joint miss is then
$$m(\lambda) = \lambda(1-p) + (1-\lambda)(1-p)^2 .$$
For any dependence, $m \le 1-p$ (Fréchet bound). With a lower calibration bound $L$ on p:
- $(1-L)^2$ is valid only if $\lambda = 0$;
- $1-L$ is valid for every λ;
- a Clopper–Pearson bound on directly observed joint misses is valid for every λ.

*Status: §2.1 established; §2.2 established (Berger, 1982), applied here; §2.3 union bound (established); §2.4 Fréchet bound (established). All are computed exactly below and checked by simulation.*
"""),
M("## 3. Conceptual illustration\nLeft: for two scenarios, the observed miss counts that lead to certification under the IUT rule (each bound at γ) and under Bonferroni (each at γ/2). Right: the number of zero-miss validation runs per scenario needed to certify a bound δ."),
C(SETUP),
C(r'''
import scipy, json
from scipy.stats import beta, binom
from scipy.optimize import linprog
from math import gcd, ceil, log, lcm
print("SciPy", scipy.__version__)
def cp_up(x, n, a):
    x = np.asarray(x); return np.where(x >= n, 1., beta.ppf(1 - a, x + 1, np.maximum(n - x, 1)))
def crit(n, a, d):
    """Largest miss count whose Clopper-Pearson upper bound at level a is <= d (-1 if none)."""
    ok = np.flatnonzero(cp_up(np.arange(n + 1), n, a) <= d); return int(ok[-1]) if len(ok) else -1
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); n0, d0 = 100, .3
cI, cB = crit(n0, .05, d0), crit(n0, .025, d0)
ax[0].add_patch(plt.Rectangle((0, 0), cI + .5, cI + .5, color="#55A868", alpha=.35, label=f"IUT: each bound at γ (count ≤ {cI})"))
ax[0].add_patch(plt.Rectangle((0, 0), cB + .5, cB + .5, color="#4C72B0", alpha=.45, label=f"Bonferroni: each at γ/2 (count ≤ {cB})"))
ax[0].plot(n0*d0, n0*d0, "k*", ms=10, label="both scenarios exactly at δ"); ax[0].set(xlim=(0, 40), ylim=(0, 40), xlabel="misses in scenario 1 (of 100)", ylabel="misses in scenario 2 (of 100)", title="Certify iff the point lies in the box (δ = 0.30)"); ax[0].legend(fontsize=8, loc="upper right")
dd = np.logspace(-3, -.3, 60)
for K_, ls_, lb_ in [(1, "-", "IUT (any K) / one scenario"), (16, "--", "Bonferroni, K = 16"), (100, ":", "Bonferroni, K = 100")]: ax[1].loglog(dd, np.ceil(np.log(.05/K_)/np.log(1 - dd)), ls_, label=lb_)
ax[1].set(xlabel="certified miss bound δ", ylabel="zero-miss runs per scenario", title="Validation budget with no observed misses (γ = 0.05)"); ax[1].legend(fontsize=8)
savefig("MCI-041_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-041 experiment (H0)
Code copied from the original (seed 41), with plot commands moved to Figure 1. **Note on random streams:** the stored outputs were produced with NumPy 2.3.5. Under NumPy 2.5.3 the draws of `Generator.binomial` differ (checked in the audit), so the coverage figure in the second block and the detector calibration in the third block change slightly. Exact reproduction was confirmed in a NumPy 2.3.5 / SciPy 1.17.0 environment. NumPy's policy permits such changes for `Generator` distributions (NEP 19).
"""),
C(r'''
gamma=.05; B=16; w=.05; K=16; N=2000; delta=.48
rng=np.random.default_rng(41)
def upper(x,n,g):
 x=np.asarray(x); return np.where(x==n,1,beta.ppf(1-g,x+1,np.maximum(n-x,1)))
ms=np.arange(B+1)
def matrix(ks):
 return np.array([[(max(1-w*m/gcd(int(m),int(k)),0) if m else 1)*(1-w)**(B-m) for m in ms] for k in ks])
M=matrix(range(1,K+1)); res=linprog(np.r_[np.zeros(B+1),1],A_ub=np.c_[M,-np.ones(K)],b_ub=np.zeros(K),A_eq=[np.r_[np.ones(B+1),0]],b_eq=[1],bounds=[(0,None)]*(B+2),method='highs'); assert res.success
p=res.x[:-1]; truth=M@p
x=[]
for k in range(1,K+1):
 choices=rng.choice(ms,N,p=p); miss=np.ones(N,dtype=bool)
 for m in ms:
  idx=np.flatnonzero(choices==m); z=len(idx)
  if m: miss[idx]&=~((k*(rng.random((z,1))+np.arange(m)/m)%1)<w).any(axis=1)
  if B-m: miss[idx]&=~(rng.random((z,B-m))<w).any(axis=1)
 x.append(miss.sum())
x=np.array(x); U=upper(x,N,gamma/K)
print('counts',x.tolist()); print('max true, empirical, upper',truth.max(),(x/N).max(),U.max(),'pass',bool(U.max()<=delta))
print('holdout worst',max(matrix(range(17,65))@p),'LCM risk',(matrix([lcm(*range(1,17))])@p)[0])
R=20000; n=200; r=.45
counts=rng.binomial(n,r,(R,K)); u1=upper(counts,n,gamma); u2=upper(counts,n,gamma/K)
print('joint coverage marginal, adjusted',np.mean((u1>=r).all(1)),np.mean((u2>=r).all(1)))
print('max-risk coverage marginal, adjusted',np.mean(u1.max(1)>=r),np.mean(u2.max(1)>=r))
print('exact joint coverage',[(binom.sf(np.flatnonzero(upper(np.arange(n+1),n,g)>=r)[0]-1,n,r))**K for g in [gamma,gamma/K]])
for d in [.1,.05,.01,.001]: print('zero miss budget',d,ceil(log(gamma)/log(1-d)),ceil(log(gamma/K)/log(1-d)))
nc=100; successes=rng.binomial(nc,.8); lower=beta.ppf(gamma,successes,nc-successes+1) if successes else 0
print('detector successes, lower p, independent bound, shared bound',successes,lower,(1-lower)**2,1-lower)
J=50000; independent=(rng.random((J,2))>=.8).all(1); shared=rng.random(J)>=.8
print('MC independent/shared misses',independent.mean(),shared.mean())
print('certificate status:', 'PASS within declared synthetic model' if U.max()<=delta else 'NOT CERTIFIED', '| upper_risk', float(U.max()))
'''),
M(r"""
### 4.2 Part B — certifying the maximum: IUT vs Bonferroni (H1)
Exact binomial computations with the original's true risk profile (`truth`, max 0.4352), δ = 0.48, γ = 0.05, K = 16:
- **B1:** probability of certifying as a function of N, and the N needed for 80% and 95% probability.
- **B2:** false-certification probability at N = 2000 for four configurations in the null (max_j r_j ≥ δ).
- **B3:** zero-miss budgets.
- **B4:** Monte Carlo check of B1–B2 (seed 4111, 200,000 replications).
- **B5:** a fresh, pre-declared validation run (seed 4121, N = 2000) with the IUT rule fixed *before* the data are generated. Applying IUT to the original's counts after seeing NOT CERTIFIED would be a post hoc rule change; it is reported only as an illustration.
"""),
C(r'''
def pass_prob(rs, n, a, d=delta):
    c = crit(n, a, d); return 0. if c < 0 else float(np.prod(binom.cdf(c, n, np.asarray(rs))))
Ns = [500, 1000, 1500, 2000, 3000, 4000]
TB1 = pd.DataFrame([dict(N=n_, crit_IUT=crit(n_, gamma, delta), crit_Bonf=crit(n_, gamma/K, delta), P_certify_IUT=pass_prob(truth, n_, gamma), P_certify_Bonf=pass_prob(truth, n_, gamma/K)) for n_ in Ns])
print("Table B1 — probability of certifying max miss <= 0.48 (true max 0.4352)"); print(TB1.round(4).to_string(index=False))
grid_N = np.arange(200, 8001, 50); PI = np.array([pass_prob(truth, n_, gamma) for n_ in grid_N]); PB = np.array([pass_prob(truth, n_, gamma/K) for n_ in grid_N])
need = {lvl: (int(grid_N[np.argmax(PI >= lvl)]), int(grid_N[np.argmax(PB >= lvl)])) for lvl in [.8, .95]}
print("N per scenario needed (IUT, Bonferroni), step 50:", need)
jst = int(np.argmax(truth))
cfg = {"(a) worst scenario at δ, others 0": np.r_[np.zeros(K - 1), delta],
       "(b) original profile scaled to max = δ": truth*delta/truth.max(),
       "(c) all 16 scenarios at δ": np.full(K, delta),
       "(d) worst at δ + 0.01, others original": np.where(np.arange(K) == jst, delta + .01, truth)}
TB2 = pd.DataFrame([dict(configuration=k_, P_false_cert_IUT=pass_prob(v_, N, gamma), P_false_cert_Bonf=pass_prob(v_, N, gamma/K)) for k_, v_ in cfg.items()])
print("\nTable B2 — false-certification probability at N = 2000 (null: max miss >= δ); IUT must be <= 0.05"); print(TB2.round(5).to_string(index=False))
TB3 = pd.DataFrame([dict(delta=d_, IUT_any_K=ceil(log(gamma)/log(1 - d_)), Bonferroni_K16=ceil(log(gamma/K)/log(1 - d_))) for d_ in [.1, .05, .01, .001]])
print("\nTable B3 — zero-miss runs per scenario"); print(TB3.to_string(index=False))
rngB = np.random.default_rng(4111); Rb = 200000
for lab_, rs_ in [("truth (power)", truth), ("config (a)", cfg["(a) worst scenario at δ, others 0"]), ("config (b)", cfg["(b) original profile scaled to max = δ"])]:
    Xb = rngB.binomial(N, rs_, (Rb, K))
    sI = (Xb <= crit(N, gamma, delta)).all(1).mean()
    sB = (Xb <= crit(N, gamma/K, delta)).all(1).mean()
    print(f"B4 MC check {lab_}: IUT {sI:.4f} (exact {pass_prob(rs_, N, gamma):.4f}), Bonferroni {sB:.4f} (exact {pass_prob(rs_, N, gamma/K):.4f}), SE <= {np.sqrt(.25/Rb):.4f}")
def validate(n_, rng_):
    """Simulated validation of the frozen MCI-040 policy, as in the original (actual grid phases and IID points)."""
    out_ = []
    for k_ in range(1, K + 1):
        ch_ = rng_.choice(ms, n_, p=p); miss_ = np.ones(n_, dtype=bool)
        for m_ in ms:
            idx_ = np.flatnonzero(ch_ == m_); z_ = len(idx_)
            if m_: miss_[idx_] &= ~((k_*(rng_.random((z_, 1)) + np.arange(m_)/m_) % 1) < w).any(axis=1)
            if B - m_: miss_[idx_] &= ~(rng_.random((z_, B - m_)) < w).any(axis=1)
        out_.append(int(miss_.sum()))
    return np.array(out_)
print("\nB5 — post hoc illustration on the ORIGINAL counts: max IUT bound", round(float(cp_up(x, N, gamma).max()), 4), "vs Bonferroni", round(float(U.max()), 4))
DECLARED = dict(rule="IUT: certify iff every one-sided CP upper bound at level gamma <= delta", gamma=gamma, delta=delta, N=N, seed=4121)
xf = validate(N, np.random.default_rng(DECLARED["seed"])); Uf = cp_up(xf, N, gamma)
print("B5 — pre-declared fresh run:", DECLARED); print("   counts", xf.tolist()); print("   max empirical", xf.max()/N, "| max IUT bound", round(float(Uf.max()), 4), "| decision:", "CERTIFIED" if Uf.max() <= delta else "NOT CERTIFIED")
print("   scenarios whose marginal bound lies below the true risk: k =", (np.flatnonzero(Uf < truth) + 1).tolist(), "| secondary (Bonferroni, simultaneous list) max", round(float(cp_up(xf, N, gamma/K).max()), 4))
'''),
M(r"""
### 4.3 Part C — optional stopping (H2)
Validation in batches of 250 runs per scenario, up to L = 8 looks (N ≤ 2000). Monte Carlo, seed 4131, 100,000 replications per configuration. Procedures:
1. **naive** — IUT at γ at every look, certify at the first pass;
2. **looks-Bonferroni** — IUT at γ/L at every look;
3. **single look** — IUT at γ once, at N = 2000.

Configurations: the null at its boundary (the worst scenario's miss set to exactly δ, the others at the original truth) and the original truth (power). Reported: false-certification or certification rate (SE ≈ 0.0007–0.0016) and mean runs used per scenario.
"""),
C(r'''
L_, bs_ = 8, 250; looks = bs_*np.arange(1, L_ + 1)
critN = {a_: np.array([crit(int(n_), a_, delta) for n_ in looks]) for a_ in [gamma, gamma/L_]}
def seq_sim(rs, reps=100000, seed=4131):
    rng_ = np.random.default_rng(seed); inc = rng_.binomial(bs_, rs, (reps, L_, K)); cum = inc.cumsum(1)
    res_ = {}
    for nm_, a_, allowed in [("naive (γ each look)", gamma, range(L_)), ("looks-Bonferroni (γ/8 each look)", gamma/L_, range(L_)), ("single look at N = 2000", gamma, [L_ - 1])]:
        okl = np.zeros((reps, L_), bool)
        for l_ in allowed: okl[:, l_] = (cum[:, l_, :] <= critN[a_][l_]).all(1)
        any_ = okl.any(1); first = np.where(any_, okl.argmax(1), L_ - 1)
        res_[nm_] = (any_.mean(), looks[first].mean())
    return res_
null_b = np.where(np.arange(K) == jst, delta, truth)
rowsC = []
for lab_, rs_ in [("null boundary (worst = δ)", null_b), ("original truth (power)", truth)]:
    for nm_, (pr_, en_) in seq_sim(rs_).items(): rowsC.append(dict(configuration=lab_, procedure=nm_, P_certify=pr_, mean_runs_per_scenario=en_))
TC = pd.DataFrame(rowsC)
print("Table C — optional stopping: up to 8 looks of 250 runs per scenario"); print(TC.round(4).to_string(index=False))
Lgrid = [1, 2, 4, 8, 16]; rowsC2 = []
for Lg in Lgrid:
    bsg = 2000//Lg; lk = bsg*np.arange(1, Lg + 1); rng_ = np.random.default_rng(4132); cum = rng_.binomial(bsg, null_b, (60000, Lg, K)).cumsum(1)
    for nm_, a_ in [("naive", gamma), ("looks-Bonferroni", gamma/Lg)]:
        cr_ = np.array([crit(int(n_), a_, delta) for n_ in lk]); rowsC2.append(dict(looks=Lg, procedure=nm_, P_false_cert=(cum <= cr_[None, :, None]).all(2).any(1).mean()))
TC2 = pd.DataFrame(rowsC2).pivot(index="looks", columns="procedure", values="P_false_cert")
print("\nTable C2 — false certification at the null boundary vs number of equally spaced looks (N_max = 2000; 60,000 reps, seed 4132)"); print(TC2.round(4).to_string())
'''),
M(r"""
### 4.4 Part D — dependence between hits (H3)
Exact. True single-hit probability p = 0.8. Calibration: 100 independent single-hit trials and the one-sided lower Clopper–Pearson bound L at γ = 0.05 (as in the original). Dependence parameter λ ∈ [0, 1] (λ = 0 independent, λ = 1 fully shared). Three two-hit miss certificates:
1. **independence** $(1-L)^2$ (the original's "independent bound");
2. **Fréchet** $1-L$;
3. **direct** — a CP upper bound from n_pair = 100 or 400 observed two-hit trials.

Reported: exact coverage $P(\text{bound} \ge m(\lambda))$ and expected bound. A simulation check of $m(\lambda)$ uses seed 4141.
"""),
C(r'''
pd_, nc_ = .8, 100; s_ = np.arange(nc_ + 1); ps_ = binom.pmf(s_, nc_, pd_)
Lc = np.where(s_ > 0, beta.ppf(gamma, np.maximum(s_, 1), nc_ - s_ + 1), 0.)
def m_joint(l_): return l_*(1 - pd_) + (1 - l_)*(1 - pd_)**2
def direct(l_, npair):
    xs_ = np.arange(npair + 1); pm_ = binom.pmf(xs_, npair, m_joint(l_)); u_ = cp_up(xs_, npair, gamma)
    return (pm_*(u_ >= m_joint(l_))).sum(), (pm_*u_).sum()
lams = np.linspace(0, 1, 21); rowsD = []
for l_ in lams:
    mt = m_joint(l_); bi, bf = (1 - Lc)**2, 1 - Lc; d1, d4 = direct(l_, 100), direct(l_, 400)
    rowsD.append(dict(lam=l_, true_joint_miss=mt, cov_independence=(ps_*(bi >= mt)).sum(), cov_Frechet=(ps_*(bf >= mt)).sum(), cov_direct100=d1[0], cov_direct400=d4[0],
                      E_independence=(ps_*bi).sum(), E_Frechet=(ps_*bf).sum(), E_direct100=d1[1], E_direct400=d4[1]))
TD = pd.DataFrame(rowsD)
print("Table D — two-hit miss certificates: exact coverage and expected bound"); print(TD[np.isin(np.round(TD.lam, 2), [0, .05, .1, .2, .3, .5, 1])].round(4).to_string(index=False))
lam_break = TD.lam[TD.cov_independence < 1 - gamma].min(); print("smallest λ on the grid where the independence bound covers < 95%:", lam_break)
rngD = np.random.default_rng(4141); Jd = 200000; sh_ = rngD.random(Jd) < .5; a1, a2, c1 = rngD.random(Jd) >= pd_, rngD.random(Jd) >= pd_, rngD.random(Jd) >= pd_
print("MC check m(0.5):", np.where(sh_, c1, a1 & a2).mean().round(4), "exact", m_joint(.5))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of the main comparisons:"),
C(r'''
print(TB1.round(4).to_string(index=False)); print(); print(TB2.round(5).to_string(index=False)); print(); print(TC.round(4).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.9))
ax[0].plot(range(1, 17), truth, "o-", label="exact"); ax[0].plot(range(1, 17), x/N, "s", label="observed"); ax[0].plot(range(1, 17), U, "^", label="Bonferroni upper (γ/16)")
ax[0].axhline(delta, ls="--", color="k", label="target δ = 0.48"); ax[0].set(xlabel="fragmentation k", ylabel="miss probability", title="Validation: NOT CERTIFIED"); ax[0].legend(fontsize=7)
nn_ = np.arange(1, 2001); ax[1].loglog(nn_, 1 - gamma**(1/nn_), label="one scenario"); ax[1].loglog(nn_, 1 - (gamma/K)**(1/nn_), label="16, Bonferroni"); ax[1].set(xlabel="validation runs per scenario", ylabel="upper bound, zero misses", title="Zero-miss bounds"); ax[1].legend(fontsize=7)
pp_ = np.linspace(0, 1, 201); ax[2].plot(pp_, (1 - pp_)**2, label="independent"); ax[2].plot(pp_, 1 - pp_, label="shared"); ax[2].axvline(lower, ls="--", color="grey", label="calibrated lower p")
ax[2].set(xlabel="single-hit detection probability", ylabel="two-hit miss probability", title="Detector dependence"); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-041 as originally executed (NumPy 2.5.3 stream for the binomial draws)"); savefig("MCI-041_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — IUT vs Bonferroni: power and size (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].plot(grid_N, PI, color="#55A868", label="IUT (each bound at γ)"); ax[0].plot(grid_N, PB, color="#4C72B0", label="Bonferroni (each at γ/16)")
ax[0].axvline(N, color="grey", ls=":", label="original N = 2000"); ax[0].axhline(.8, color="k", lw=.5); ax[0].set(xlabel="validation runs per scenario", ylabel="P(certify) when true max = 0.4352", xlim=(200, 6000), title="Power"); ax[0].legend(fontsize=8)
xx_ = np.arange(len(TB2)); ax[1].bar(xx_ - .2, TB2.P_false_cert_IUT, .4, color="#55A868", label="IUT"); ax[1].bar(xx_ + .2, TB2.P_false_cert_Bonf, .4, color="#4C72B0", label="Bonferroni")
ax[1].axhline(gamma, color="#C44E52", ls="--", label="γ = 0.05"); ax[1].set_xticks(xx_, ["(a) one at δ", "(b) scaled profile", "(c) all at δ", "(d) worst δ+0.01"], fontsize=8); ax[1].set(ylabel="P(false certification)", title="Size at N = 2000 (null configurations)"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — Certifying the maximum needs no multiplicity adjustment"); savefig("MCI-041_fig2_iut")
'''),
interp("F2", I),
M("### Figure 3 — Optional stopping (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(TC2.index, TC2["naive"], "o-", color="#C44E52", label="naive: γ at every look"); ax[0].plot(TC2.index, TC2["looks-Bonferroni"], "s-", color="#55A868", label="γ / L at every look")
ax[0].axhline(gamma, color="k", ls="--", lw=.8, label="γ = 0.05"); ax[0].set_xscale("log", base=2); ax[0].set(xlabel="number of equally spaced looks L (N_max = 2000)", ylabel="P(false certification)", title="Null boundary: worst scenario at δ"); ax[0].legend(fontsize=8)
pw_ = TC[TC.configuration == "original truth (power)"]; ax[1].bar(np.arange(3), pw_.P_certify, color=["#C44E52", "#55A868", "#4C72B0"])
for i_, (pc_, en_) in enumerate(zip(pw_.P_certify, pw_.mean_runs_per_scenario)): ax[1].text(i_, pc_ + .02, f"mean N {en_:.0f}", ha="center", fontsize=8)
ax[1].set_xticks(np.arange(3), ["naive", "γ/8 per look", "single look"], fontsize=9); ax[1].set(ylabel="P(certify), true max 0.4352", ylim=(0, 1.1), title="Power and runs used (8 looks of 250)")
fig.suptitle("Fig. 3 — Re-validating until it passes inflates false certification"); savefig("MCI-041_fig3_stopping")
'''),
interp("F3", I),
M("### Figure 4 — Dependence between hits (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for c_, cl_, lb_ in [("independence", "#C44E52", "(1 − L)² — assumes independence"), ("Frechet", "#4C72B0", "1 − L — Fréchet, any dependence"), ("direct100", "#55A868", "direct CP, 100 pairs"), ("direct400", "#8172B3", "direct CP, 400 pairs")]:
    ax[0].plot(TD.lam, TD["cov_" + c_], "o-", ms=3, color=cl_, label=lb_); ax[1].plot(TD.lam, TD["E_" + c_], "-", color=cl_, label=lb_)
ax[0].axhline(1 - gamma, color="k", ls="--", lw=.8); ax[0].set(xlabel="dependence λ (0 independent, 1 shared)", ylabel="coverage", ylim=(-.03, 1.03), title="Coverage of the two-hit miss bound"); ax[0].legend(fontsize=8)
ax[1].plot(TD.lam, TD.true_joint_miss, "k:", lw=2, label="true two-hit miss"); ax[1].set(xlabel="dependence λ", ylabel="expected bound", title="Tightness"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — A single-hit calibration cannot certify a two-hit miss under dependence"); savefig("MCI-041_fig4_dependence")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's own examples hold: the detector models with equal marginals but different joint misses, and the gap between marginal and simultaneous coverage. Added: (i) a certificate that fails only because of an unnecessary adjustment; (ii) repeated validation that certifies a policy whose worst miss is exactly at the bound; (iii) the independence bound covering almost never under full dependence."),
C(r'''
print("(i)  original N = 2000: P(certify) IUT", round(pass_prob(truth, N, gamma), 3), "vs Bonferroni", round(pass_prob(truth, N, gamma/K), 3))
print("(ii) null boundary, 8 naive looks: P(false certification)", round(TC.loc[(TC.configuration.str.startswith("null")) & (TC.procedure.str.startswith("naive")), "P_certify"].iloc[0], 4))
print("(iii) λ = 1: coverage of (1 - L)^2 =", round(TD.cov_independence.iloc[-1], 4), "; true joint miss", m_joint(1.))
print("(iv) marginal bounds are not a simultaneous list: exact joint coverage of 16 marginal 95% bounds (n = 200, r = 0.45) =", round((binom.sf(np.flatnonzero(cp_up(np.arange(201), 200, gamma) >= .45)[0] - 1, 200, .45))**16, 4))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.**
- Under Python 3.13.18 / NumPy 2.5.3 / SciPy 1.18.1, the first block (validation and certificate) and the zero-miss budgets matched exactly.
- The coverage estimate (0.5474 → 0.5478) and the detector calibration (82 → 84 successes) changed. The cause is the `Generator.binomial` stream, which differs between NumPy 2.3.5 and 2.5.3; draws from `random()` and `choice()` were unaffected.
- In a NumPy 2.3.5 / SciPy 1.17.0 environment, every printed value matched except the Python patch version. Part A therefore reproduces the original exactly in the original environment and approximately in the current one; no conclusion changes.

**Strengths of the original.**
- A correct Clopper–Pearson implementation and union-bound argument, and correct zero-miss budgets.
- A clear separation of marginal from simultaneous coverage.
- A demonstration that single-hit calibration cannot identify dependence between hits.
- Explicit scope, review triggers and refusal to claim a posterior absence probability.

**Findings.**
1. *The PASS/FAIL rule uses an unnecessary adjustment.* Certifying the maximum is an intersection–union test. At N = 2000 the IUT certifies with probability 0.94, while Bonferroni certifies with probability 0.51. The original's NOT CERTIFIED is therefore close to a coin flip, not evidence against the policy.
2. *The certificate format mixes two claims.* The PASS decision is one claim; a list of per-scenario bounds is a second claim, which needs simultaneous (adjusted) bounds. They should be reported separately.
3. *Optional stopping.* The original warns against it; Part C quantifies the inflation.
4. *Dependence.* The independence bound fails quickly as λ grows. The Fréchet and direct bounds remain valid.
5. *Text-only audit statement* about MCI-040. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same policy, counts and bounds reused) |
| No oracle in selection | The certification rule is declared before the fresh validation run (B5); the post hoc IUT result on the original counts is labelled as illustration only |
| Standard baseline | Bonferroni (original), IUT, looks-Bonferroni, Fréchet bound, direct CP |
| Misses and false discoveries | False certification (type I) and certification probability (power) reported for each rule |
| Uncertainty, seeds, saved figures | Exact binomial computations; Monte Carlo checks with SE; seeds 41, 4111, 4121, 4131, 4132, 4141 |

**Limitations.**
- Synthetic validation only; independent Bernoulli trials within a scenario are assumed (true by construction here).
- The null configurations are a selection; the IUT size bound holds for all, but the power figures are for the original truth profile.
- Anytime-valid confidence sequences are named, not implemented.
- The dependence model is a one-parameter mixture; other dependence structures give other numbers but the Fréchet bound covers all.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Berger, R. L. (1982). Multiparameter hypothesis testing and acceptance sampling. *Technometrics, 24*(4), 295–300. https://doi.org/10.2307/1267823
- Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika, 26*(4), 404–413. https://doi.org/10.1093/biomet/26.4.404
- Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *The Annals of Statistics, 49*(2), 1055–1080. https://doi.org/10.1214/20-AOS1991
- NumPy Developers. NEP 19 — Random number generator policy. https://numpy.org/neps/nep-0019-rng-policy.html
- NIST/SEMATECH. Exact binomial confidence limits (Dataplot reference manual), cited by the original: https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm (not re-verified here).

**MCI records.** Audit: `quarantine/MCI-041/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-037 (certificates and misspecification), MCI-040 (the certified policy and its out-of-class exposure).
"""),
]
