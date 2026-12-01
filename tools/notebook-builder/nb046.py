from common import *

def cells(I):
    return [
identity("MCI-046", "Universal Discovery Engine", "MCI-046_Universal_Discovery_Engine.ipynb",
         "Can a restricted engine detect model mismatch, expand its hypothesis library, choose discriminating experiments and validate a candidate on fresh data, and how reliable are its acceptances?",
         {"pillar": "III — Expanding knowledge (prototype discovery engine)",
          "provenance": "Stage 46 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-046 builds a minimal discovery engine on [−1, 1] with known noise σ = 0.08.

**Pipeline.**
1. A 6-point pilot.
2. A χ² lack-of-fit test on the baseline library {x, x²}. If it rejects, the library expands with {sin πx, eˣ − 1}.
3. Six diagnostic points, placed either adaptively (maximal prediction disagreement) or on a fixed grid.
4. The best one-amplitude family is selected and validated on 12 fresh points with a χ² threshold. The original calls this threshold *heuristic*, because the fitted amplitude's uncertainty is ignored.

**Results.**
- The correct family is always identified for in-library targets.
- Validation accepts 90–97% of them.
- The out-of-library target sin 3πx is never accepted.
- The adaptive design accepts slightly more often (94.3% vs 92.3% on average).

**Open points.** The out-of-library target was chosen far from the library. The validation threshold is uncalibrated. The adaptive advantage was not tested statistically.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Near-library mechanisms are falsely accepted.* When the truth is a library member plus a small unmodelled term (sin πx + c·x², a single-amplitude mismatch), validation accepts the wrong model at high rates for small c. The false-acceptance rate falls with c and with validation size, so "accepted" does not mean "correct". | Test |
| **H2** | *Calibration.* Using the exact residual covariance $\sigma^2(I + f_v f_v^\top/\|f_t\|^2)$ of a one-amplitude least-squares prediction, the validation statistic is $\chi^2_{12}$ under the correct model. Its false-rejection rate is then close to 5%, whereas the original heuristic threshold rejects correct models at 3–10% depending on family and design. | Test |
| **H3** | *Adaptive vs fixed.* The adaptive design's small advantage in correct-and-accepted rate (≈ 2 points in the original 300 trials) is not statistically significant when tested properly, and it shrinks under the calibrated test. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
- *Model:* $y = a f_k(x) + \varepsilon$, with $\varepsilon \sim N(0, \sigma^2)$ and one amplitude per family.
- *Least squares:* $\hat a = f_t^\top y_t/\|f_t\|^2$.
- *Lack of fit:* $\mathrm{SSE}/\sigma^2 \sim \chi^2_{5}$ on the pilot for the correct family.
- *Validation (heuristic):* $Q = \|y_v - \hat a f_v\|^2/\sigma^2 \le \chi^2_{12, 0.95}$.

### 2.2 Exact validation statistic (H2)
For fixed training sites, $\hat a - a \sim N(0, \sigma^2/\|f_t\|^2)$, independent of the validation noise. Hence the residual is
$$r = y_v - \hat a f_v \sim N\big(0,\ \sigma^2(I + f_v f_v^\top/\|f_t\|^2)\big)$$
under the correct family, and
$$Q_{cal} = r^\top\big[\sigma^2(I + f_v f_v^\top/\|f_t\|^2)\big]^{-1}r \sim \chi^2_{12}.$$
The heuristic Q ignores the rank-one term, so its true distribution is $\chi^2_{11} + (1 + \|f_v\|^2/\|f_t\|^2)\chi^2_1$. It is stochastically larger, so the heuristic test over-rejects, by an amount that depends on the ratio $\|f_v\|^2/\|f_t\|^2$.

Two caveats:
- Family selection and adaptive design make the training sites data-dependent, so the χ² law is approximate there. The size is checked empirically.
- By the Sherman–Morrison formula, $Q_{cal} = \|r\|^2/\sigma^2 - (f_v^\top r)^2/\big(\sigma^2(\|f_t\|^2 + \|f_v\|^2)\big)$.

### 2.3 Near-library mismatch (H1)
For the truth $a\sin\pi x + c x^2$, the best single-family fit leaves a systematic residual whose size grows with c. Validation can detect it only when that residual exceeds the noise level over the validation points (power ∝ c²·n_val/σ²).

*Status: §2.1 established; §2.2 standard linear-model theory, applied here; §2.3 standard power argument.*
"""),
M("## 3. Conceptual illustration\nLeft: a near-library truth (sin πx + 0.15x²) and the best single-family fit — differences smaller than the noise band are invisible to 12 validation points. Right: the heuristic and calibrated validation statistics under a correct model."),
C(SETUP),
C(r'''
import scipy, json
from scipy.stats import chi2
print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8)); xx = np.linspace(-1, 1, 400); tr = np.sin(np.pi*xx) + .15*xx**2; fit = (tr@np.sin(np.pi*xx))/(np.sin(np.pi*xx)@np.sin(np.pi*xx))*np.sin(np.pi*xx)
ax[0].plot(xx, tr, "k-", label="truth: sin πx + 0.15x²"); ax[0].plot(xx, fit, "--", color="#C44E52", label="best sine fit"); ax[0].fill_between(xx, fit - .16, fit + .16, color="#C44E52", alpha=.12, label="± 2σ noise band")
ax[0].set(xlabel="x", title="Near-library mechanism"); ax[0].legend(fontsize=8)
qq = np.linspace(0, 45, 300); ax[1].plot(qq, chi2.pdf(qq, 12), label="χ²₁₂ (calibrated statistic)"); ax[1].axvline(chi2.ppf(.95, 12), color="k", ls="--", label="95% threshold")
rng0 = np.random.default_rng(0); sim = rng0.chisquare(11, 200000) + 1.8*rng0.chisquare(1, 200000); ax[1].hist(sim, bins=120, density=True, alpha=.35, color="#DD8452", label="heuristic Q, ‖f_v‖²/‖f_t‖² = 0.8")
ax[1].set(xlabel="statistic", title="Ignoring amplitude uncertainty inflates Q"); ax[1].legend(fontsize=8); savefig("MCI-046_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-046 experiment (H0)
Code copied from the original (seed 46), with plot commands moved to Figure 1.
"""),
C(r'''
rng=np.random.default_rng(46); sigma=.08
names=['linear','quadratic','sine','exponential','OOD sine3']
def features(x):
 x=np.asarray(x); return np.stack([x,x*x,np.sin(np.pi*x),np.expm1(x),np.sin(3*np.pi*x)],axis=-1)
pilot=np.linspace(-1,1,6); fixed=np.linspace(-.9,.9,6); val=np.linspace(-.97,.97,12); grid=np.linspace(-1,1,101)
def fit(x,y,ids):
 F=features(x)[:,ids]; a=(F.T@y)/np.maximum((F*F).sum(0),1e-12); s=((y[:,None]-F*a)**2).sum(0); return a,s
def engine(obs,eps,adaptive):
 x=pilot.copy(); y=obs(x)+eps[:6]; ids=np.arange(2); a,s=fit(x,y,ids); expanded=min(s)/sigma**2>chi2.ppf(.95,5)
 if expanded: ids=np.arange(4)
 for j in range(6):
  a,s=fit(x,y,ids)
  if adaptive:
   pred=features(grid)[:,ids]*a; loc=grid[np.argmax(np.var(pred,axis=1))]
  else: loc=fixed[j]
  x=np.append(x,loc); y=np.append(y,obs(loc)+eps[6+j])
 a,s=fit(x,y,ids); k=np.argmin(s); pred=features(val)[:,ids[k]]*a[k]; residual=obs(val)+eps[12:]-pred
 Q=np.sum(residual**2)/sigma**2; accepted=Q<=chi2.ppf(.95,12)
 return int(ids[k]),bool(accepted),bool(expanded),x,float(a[k]),float(Q)
N=300; result=np.zeros((5,2,4)); traces=[]
for h in range(5):
 for t in range(N):
  amp=rng.uniform(.7,1.3); eps=rng.normal(0,sigma,24); obs=lambda x:amp*features(x)[...,h]
  for j in range(2):
   k,ok,expanded,x,a,Q=engine(obs,eps,bool(j)); result[h,j]+= [k==h,ok,k==h and ok,expanded]
   if t==0 and j==1: traces.append(dict(truth=names[h],candidate=names[k],accepted=ok,expanded=expanded,locations=x.tolist(),amplitude=a,Q=Q))
result/=N
for h in range(5):
 print(names[h], 'fixed/adaptive [family correct, accepted, correct+accepted, expanded]', np.round(result[h],4).tolist())
print('Trials',5*N,'paired policy evaluations',10*N,'observations per policy',24)
print('Example trace',json.dumps(traces[2]))
print('OOD acceptance fixed/adaptive:',result[4,:,1]); print('Mean known correct+accepted fixed/adaptive:',result[:4,:,2].mean(0))
'''),
M(r"""
### 4.2 Shared engine with both validation statistics
`engine2` reproduces `engine` exactly (same pilot, expansion rule, designs, fit and selection). It accepts any truth function and validation set, and returns both the heuristic Q and the calibrated $Q_{cal}$ of §2.2, computed with the final training sites of the selected family. A check confirms that `engine2` gives the same decisions as `engine` on the original trials.
"""),
C(r'''
def engine2(obs, eps_, adaptive, vset=val):
    x_ = pilot.copy(); y_ = obs(x_) + eps_[:6]; ids = np.arange(2); a_, s_ = fit(x_, y_, ids); expanded_ = min(s_)/sigma**2 > chi2.ppf(.95, 5)
    if expanded_: ids = np.arange(4)
    for j_ in range(6):
        a_, s_ = fit(x_, y_, ids)
        loc = grid[np.argmax(np.var(features(grid)[:, ids]*a_, axis=1))] if adaptive else fixed[j_]
        x_ = np.append(x_, loc); y_ = np.append(y_, obs(loc) + eps_[6 + j_])
    a_, s_ = fit(x_, y_, ids); k_ = int(np.argmin(s_)); kk = int(ids[k_]); fv = features(vset)[:, kk]; ft = features(x_)[:, kk]
    r_ = obs(vset) + eps_[12:12 + len(vset)] - a_[k_]*fv; Qh = np.sum(r_**2)/sigma**2
    Qc = Qh - (fv@r_)**2/(sigma**2*(ft@ft + fv@fv)); nv = len(vset)
    return kk, bool(Qh <= chi2.ppf(.95, nv)), bool(Qc <= chi2.ppf(.95, nv)), Qh, Qc
rngchk = np.random.default_rng(46); same = 0; tot = 0
for h_ in range(5):
    for t_ in range(N):
        amp_ = rngchk.uniform(.7, 1.3); e_ = rngchk.normal(0, sigma, 24); ob = lambda v, a=amp_, hh=h_: a*features(v)[..., hh]
        for j_ in range(2):
            k1, ok1, *_ = engine(ob, e_, bool(j_)); k2, ok2, *_ = engine2(ob, e_, bool(j_)); same += (k1 == k2) and (ok1 == ok2); tot += 1
print("engine2 reproduces engine decisions:", same, "of", tot)
'''),
M(r"""
### 4.3 Part B — near-library mechanisms (H1)
Truth $y = a\sin(\pi x) + c\,x^2$, with a uniform on [0.7, 1.3] and c ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}. No single library family is correct for c > 0. 2000 trials per c and design (seed 4611). Validation sets of 12 points (original) and 48 points (equally spaced on [−0.97, 0.97]). Reported: the acceptance rate of the selected (wrong) model under the heuristic and calibrated tests. For c > 0 every acceptance is a false acceptance.
"""),
C(r'''
rngB = np.random.default_rng(4611); val48 = np.linspace(-.97, .97, 48); rowsB = []
for c_ in [0, .05, .1, .2, .3, .5]:
    acc = {k_: [] for k_ in ["h12", "c12", "h48", "c48"]}; fam_ = []
    for t_ in range(2000):
        amp_ = rngB.uniform(.7, 1.3); e_ = rngB.normal(0, sigma, 12 + 48); ob = lambda v, a=amp_, cc=c_: a*np.sin(np.pi*np.asarray(v)) + cc*np.asarray(v)**2
        for adaptive in [False, True]:
            k1, h12, c12, *_ = engine2(ob, e_, adaptive, val); _, h48, c48, *_ = engine2(ob, e_, adaptive, val48)
            acc["h12"].append(h12); acc["c12"].append(c12); acc["h48"].append(h48); acc["c48"].append(c48); fam_.append(names[k1])
    rowsB.append(dict(c=c_, selected_sine=np.mean(np.array(fam_) == "sine"), accept_heuristic_12=np.mean(acc["h12"]), accept_calibrated_12=np.mean(acc["c12"]), accept_heuristic_48=np.mean(acc["h48"]), accept_calibrated_48=np.mean(acc["c48"])))
TB = pd.DataFrame(rowsB)
print("Table B — acceptance of the selected model when the truth is sin πx + c·x² (c > 0: false acceptance); 4000 runs per row"); print(TB.round(4).to_string(index=False))
'''),
M(r"""
### 4.4 Part C — calibrated validation (H2)
In-library truths (linear, quadratic, sine, exponential), a uniform on [0.7, 1.3], 2000 trials per family and design (seed 4621), 12 validation points. Reported:
- the false-rejection rate of the correct model under the heuristic and calibrated tests, with SE ≈ 0.5 pp;
- the mean of $Q_{cal}$, which equals 12 if the χ² law holds.

A fixed-design check without selection (sine family known, fixed 12 training sites) verifies exact size.
"""),
C(r'''
rngC = np.random.default_rng(4621); rowsC = []; store = {}
for h_ in range(4):
    for adaptive in [False, True]:
        rej_h, rej_c, qc, corr = [], [], [], []
        for t_ in range(2000):
            amp_ = rngC.uniform(.7, 1.3); e_ = rngC.normal(0, sigma, 24); ob = lambda v, a=amp_, hh=h_: a*features(v)[..., hh]
            k_, okh, okc, Qh, Qc = engine2(ob, e_, adaptive); corr.append(k_ == h_); rej_h.append(not okh); rej_c.append(not okc); qc.append(Qc)
        store[(h_, adaptive)] = (np.array(corr), ~np.array(rej_h), ~np.array(rej_c))
        rowsC.append(dict(truth=names[h_], design="adaptive" if adaptive else "fixed", correct_family=np.mean(corr), false_reject_heuristic=np.mean(rej_h), false_reject_calibrated=np.mean(rej_c), mean_Qcal=np.mean(qc)))
TCt = pd.DataFrame(rowsC)
print("Table C — false rejection of in-library truths (nominal 5%), 2000 trials per row"); print(TCt.round(4).to_string(index=False))
xt = np.r_[pilot, fixed]; ft_ = np.sin(np.pi*xt); fv_ = np.sin(np.pi*val); rej = []
for t_ in range(20000):
    a_ = rngC.uniform(.7, 1.3); yt = a_*ft_ + rngC.normal(0, sigma, 12); yv = a_*fv_ + rngC.normal(0, sigma, 12); ah = ft_@yt/(ft_@ft_); r_ = yv - ah*fv_
    Qc = r_@r_/sigma**2 - (fv_@r_)**2/(sigma**2*(ft_@ft_ + fv_@fv_)); rej.append(Qc > chi2.ppf(.95, 12))
print("size check (known family, fixed sites, 20,000 trials): calibrated rejection", round(np.mean(rej), 4), "(nominal 0.05, SE 0.0015)")
'''),
M(r"""
### 4.5 Part D — adaptive vs fixed, tested (H3)
The Part C trials are paired: the same truth, amplitude and noise for both designs. For each test, the difference in correct-and-accepted rate (adaptive − fixed) is reported per family and pooled, with a McNemar exact test on the pooled discordant pairs and a 95% Wald interval.
"""),
C(r'''
from scipy.stats import binomtest
rowsD = []
for test_ix, test_nm in [(1, "heuristic"), (2, "calibrated")]:
    b_tot = c_tot = 0; n_tot = 0; diffs = []
    for h_ in range(4):
        f_ = store[(h_, False)][0] & store[(h_, False)][test_ix]; a_ = store[(h_, True)][0] & store[(h_, True)][test_ix]
        b_ = int((a_ & ~f_).sum()); c_ = int((f_ & ~a_).sum()); b_tot += b_; c_tot += c_; n_tot += len(f_); diffs.append(a_.astype(int) - f_.astype(int))
        rowsD.append(dict(test=test_nm, truth=names[h_], fixed=f_.mean(), adaptive=a_.mean(), diff=a_.mean() - f_.mean()))
    d_ = np.concatenate(diffs); se = d_.std(ddof=1)/np.sqrt(len(d_)); p_ = binomtest(b_tot, b_tot + c_tot).pvalue
    rowsD.append(dict(test=test_nm, truth="POOLED", fixed=np.nan, adaptive=np.nan, diff=d_.mean(), CI_low=d_.mean() - 1.96*se, CI_high=d_.mean() + 1.96*se, McNemar_p=p_, discordant=f"{b_tot}/{c_tot}"))
TD = pd.DataFrame(rowsD)
print("Table D — correct-and-accepted: adaptive minus fixed (paired, 2000 trials per family)"); print(TD.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(TB.round(4).to_string(index=False)); print(); print(TCt.round(4).to_string(index=False)); print(); print(TD[TD.truth == "POOLED"].round(4).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.9)); xx_ = np.arange(5)
ax[0].bar(xx_ - .18, result[:, 0, 2], .36, label="fixed"); ax[0].bar(xx_ + .18, result[:, 1, 2], .36, label="adaptive"); ax[0].set_xticks(xx_, names, fontsize=8); ax[0].set(ylabel="correct family and accepted", title="Discovery success"); ax[0].legend(fontsize=7)
ax[1].bar(xx_ - .18, result[:, 0, 3], .36, label="fixed"); ax[1].bar(xx_ + .18, result[:, 1, 3], .36, label="adaptive"); ax[1].set_xticks(xx_, names, fontsize=8); ax[1].set(ylabel="expansion rate", title="Library expansion"); ax[1].legend(fontsize=7)
ax[2].plot(grid, features(grid)[:, 2], label="sine shape"); ax[2].scatter(pilot, np.zeros(6), label="pilot"); ax[2].scatter(traces[2]["locations"][6:], np.full(6, -.15), marker="x", label="adaptive diagnostics"); ax[2].scatter(val, np.full(12, -.3), marker="|", label="validation")
ax[2].set(xlabel="x", title="Design of one trial"); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-046 as originally executed"); savefig("MCI-046_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Near-library mechanisms (H1)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4.2))
for col, ls_, lb_ in [("accept_heuristic_12", "o-", "heuristic, 12 validation pts"), ("accept_calibrated_12", "s-", "calibrated, 12 pts"), ("accept_heuristic_48", "o--", "heuristic, 48 pts"), ("accept_calibrated_48", "s--", "calibrated, 48 pts")]: ax.plot(TB.c, TB[col], ls_, label=lb_)
ax.axvspan(.001, .5, color="#C44E52", alpha=.05); ax.text(.25, .9, "c > 0: every acceptance is false", ha="center", fontsize=9, color="#C44E52")
ax.set(xlabel="unmodelled term c (truth = a·sin πx + c·x²)", ylabel="acceptance rate", ylim=(0, 1)); ax.legend(fontsize=8)
fig.suptitle("Fig. 2 — Validation accepts near-library mechanisms"); savefig("MCI-046_fig2_nearOOD")
'''),
interp("F2", I),
M("### Figure 3 — Calibrated validation (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(11, 4)); lab = [f"{r_.truth}\n{r_.design}" for r_ in TCt.itertuples()]; xx_ = np.arange(len(TCt))
ax.bar(xx_ - .2, 100*TCt.false_reject_heuristic, .4, color="#DD8452", label="heuristic (original)"); ax.bar(xx_ + .2, 100*TCt.false_reject_calibrated, .4, color="#55A868", label="calibrated")
ax.axhline(5, color="k", ls="--", label="nominal 5%"); ax.set_xticks(xx_, lab, fontsize=7); ax.set(ylabel="false rejection of the correct model (%)"); ax.legend(fontsize=8)
fig.suptitle("Fig. 3 — Accounting for amplitude uncertainty restores the nominal error rate"); savefig("MCI-046_fig3_calibration")
'''),
interp("F3", I),
M("### Figure 4 — Adaptive vs fixed (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4)); t_ = TD[TD.truth != "POOLED"]
for k_, (tn, c_) in enumerate([("heuristic", "#DD8452"), ("calibrated", "#55A868")]):
    s_ = t_[t_.test == tn]; ax.bar(np.arange(4) + (k_ - .5)*.38, 100*s_["diff"], .38, color=c_, label=tn)
    p_ = TD[(TD.test == tn) & (TD.truth == "POOLED")].iloc[0]; ax.errorbar(4.4 + (k_ - .5)*.38, 100*p_["diff"], yerr=[[100*(p_["diff"] - p_.CI_low)], [100*(p_.CI_high - p_["diff"])]], fmt="o", color=c_)
ax.axhline(0, color="k", lw=.6); ax.set_xticks(list(range(4)) + [4.4], names[:4] + ["pooled ± 95% CI"]); ax.set(ylabel="adaptive − fixed (pp)"); ax.legend(fontsize=8)
fig.suptitle("Fig. 4 — The adaptive advantage under paired testing"); savefig("MCI-046_fig4_adaptive")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's OOD case (sin 3πx, never accepted) is a favourable counterexample. Added: (i) a near-library truth accepted as 'sine'; (ii) a correct model rejected more often than nominal by the heuristic test."),
C(r'''
r_ = TB[TB.c == .1].iloc[0]; print("(i)  c = 0.1: selected 'sine' in", round(r_.selected_sine, 3), "of runs; accepted (falsely) by heuristic", round(r_.accept_heuristic_12, 3), "and calibrated", round(r_.accept_calibrated_12, 3))
w_ = TCt.loc[TCt.false_reject_heuristic.idxmax()]; print("(ii) heuristic false rejection up to", round(w_.false_reject_heuristic, 4), "for", w_.truth, w_.design, "| calibrated", round(w_.false_reject_calibrated, 4))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here; `engine2` reproduces every decision of `engine`.

**Strengths of the original.**
- Explicit, honest scope ("not universal discovery", heuristic validation flagged).
- Paired noise across designs.
- A clear separation of rejection from identification ("rejecting a model does not identify the missing mechanism").

**Findings.**
1. *Validation acceptance is not evidence of correctness for near-library mechanisms* (Part B).
2. *The validation threshold can be calibrated exactly* for one-amplitude fits (Part C).
3. *The adaptive advantage is small and must be tested with paired statistics* (Part D).
4. *Text-only audit statement* about MCI-045. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; `engine2` equivalent and verified) |
| No oracle in selection | The engine never sees the truth; c and the family are used for evaluation only |
| Standard baseline | Fixed design; heuristic vs calibrated χ² tests |
| Misses and false discoveries | False acceptance (Part B) and false rejection (Part C) both reported |
| Uncertainty, seeds, saved figures | 2000 trials per cell; SE stated; seeds 46, 4611, 4621 |

**Limitations.**
- One-amplitude families; known σ.
- Selection and adaptive design make the χ² law approximate. The fixed-design size check is exact.
- The near-library family (x²) is one choice; other perturbations give other power curves.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Standard linear-model theory (distribution of least-squares prediction residuals); Sherman–Morrison identity.
- McNemar's test for paired proportions (exact binomial form, via `scipy.stats.binomtest`).
- MCI-048's screened literature on discovery systems (Schmidt & Lipson, 2009; King et al., 2009; Brunton et al., 2016); not re-verified here.

**MCI records.** Audit: `quarantine/MCI-046/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-013 (hypothesis generation), MCI-019 (adaptive expansion), MCI-047 (objective).
"""),
]
