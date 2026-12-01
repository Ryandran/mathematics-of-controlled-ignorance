from common import *

def cells(I):
    return [
identity("MCI-047", "Unified Discovery Objective", "MCI-047_Unified_Discovery_Objective.ipynb",
         "Can one scalar objective balance fit, complexity, discovery risk, cost and out-of-domain prediction, and what does such an objective actually decide?",
         {"pillar": "II–III — Reducing ignorance / expanding knowledge (decision objective)",
          "provenance": "Stage 47 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-047 scores 16 (polynomial degree, search budget) pairs on five normalised losses:
- **fit:** training MSE/σ²;
- **complexity:** parameters/6;
- **risk:** miss probability $(1-w)^n$;
- **cost:** n/32;
- **OOD:** extrapolation MSE, an *oracle* quantity.

**Results.**
- All 16 pairs are Pareto-efficient, and each is chosen by some of 20,000 random weight vectors.
- Equal weights violate a risk cap of 0.25, which a constrained formulation respects.
- A three-point example shows that a nondominated point (B) can be unsupported by any weighted sum.

The original notes that the two tasks are separable and that the OOD term is unavailable prospectively.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *The objective is separable.* The weighted optimum over (degree, budget) equals the separate optimum over degree (fit, complexity, OOD) combined with the separate optimum over budget (risk, cost), for every weight vector. The unified objective therefore makes no joint decision. | Test |
| **H2** | *Prospective proxies do not recover the oracle choice.* Without the oracle OOD loss, the standard selectors (AIC, BIC, leave-one-out CV within the training range) choose degrees whose extrapolation error is substantially worse than the oracle-best degree. | Test |
| **H3** | *Normalisation decides.* Rescaling one loss's normalisation by a factor 10 (a units choice) changes the selected pair for a large share of weight vectors. The Pareto set is unchanged. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
- *Scalarisation:* with $J(p) = w^\top z(p)$ and $w > 0$, any minimiser is Pareto-efficient.
- *Equivalence of scales and weights:* rescaling a loss by s is equivalent to multiplying its weight by s.
- *Unsupported points:* nonconvex fronts can contain nondominated points that no weighted sum selects. Constraints (ε-constraint) can select them.

### 2.2 Separability (H1)
If $z(d, b) = (z_f(d), z_m(d), z_r(b), z_c(b), z_o(d))$, then
$$J(d,b) = \underbrace{w_f z_f(d) + w_m z_m(d) + w_o z_o(d)}_{J_1(d)} + \underbrace{w_r z_r(b) + w_c z_c(b)}_{J_2(b)},$$
and $\arg\min J = (\arg\min J_1) \times (\arg\min J_2)$. A unified objective is meaningful only when some term couples d and b, for example when the same observations are used to fit the model and to search for the mechanism (MCI-049).

### 2.3 Prospective selectors (H2)
For Gaussian errors with σ known:
- $\mathrm{AIC} = n\log(\mathrm{RSS}/n) + 2k$;
- $\mathrm{BIC} = n\log(\mathrm{RSS}/n) + k\log n$;
- LOO-CV mean squared error (exact for linear smoothers via the hat matrix).

All of these use data inside [−0.5, 0.5] only. They target interpolation, not extrapolation.

*Status: §2.1–2.2 elementary; §2.3 standard model selection.*
"""),
M("## 3. Conceptual illustration\nLeft: the separable structure — the 4 × 4 grid of choices factorises into a degree decision and a budget decision. Right: training range vs extrapolation range for the cubic truth."),
C(SETUP),
C(r'''
import scipy
from scipy.stats import norm
print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for i_ in range(4):
    for j_ in range(4): ax[0].add_patch(plt.Rectangle((j_, i_), .9, .9, color="#4C72B0" if (i_ == 1 and j_ == 1) else "#DDDDDD"))
ax[0].set(xlim=(-.2, 4), ylim=(-.2, 4), xticks=np.arange(4) + .45, yticks=np.arange(4) + .45, xticklabels=[4, 8, 16, 32], yticklabels=[1, 2, 3, 5], xlabel="budget b (risk, cost)", ylabel="degree d (fit, complexity, OOD)", title="J(d, b) = J₁(d) + J₂(b)")
xx = np.linspace(-1, 1, 400); ax[1].plot(xx, xx + .4*xx**2 + .3*xx**3, "k-", label="truth x + 0.4x² + 0.3x³"); ax[1].axvspan(-.5, .5, color="#55A868", alpha=.15, label="training range"); ax[1].set(xlabel="x", title="Extrapolation outside the training range"); ax[1].legend(fontsize=8)
savefig("MCI-047_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-047 experiment (H0)
Code copied from the original (seed 47), with plot commands moved to Figure 1.
"""),
C(r'''
rng=np.random.default_rng(47)
x=np.linspace(-.5,.5,24); t=np.r_[np.linspace(-1,-.51,100),np.linspace(.51,1,100)]
degs=[1,2,3,5]; budgets=[4,8,16,32]; pairs=[(d,b) for d in degs for b in budgets]
sigma=.08; truth=lambda x: x+.4*x*x+.3*x**3
N=1000; Z=np.zeros((N,16,5))
for i in range(N):
 y=truth(x)+rng.normal(0,sigma,len(x))
 for j,(d,b) in enumerate(pairs):
  a=np.polynomial.polynomial.polyfit(x,y,d); pred=lambda v:np.polynomial.polynomial.polyval(v,a)
  Z[i,j]=[np.mean((y-pred(x))**2)/sigma**2,(d+1)/6,.95**b,b/32,np.mean((truth(t)-pred(t))**2)]
A=Z.mean(0)
def pareto(a):
 return np.array([not np.any(np.all(a<=v,axis=1)&np.any(a<v,axis=1)) for v in a])
P=pareto(A)
print('degree budget fit complexity risk cost OOD Pareto')
for j,p in enumerate(pairs):print(p,np.round(A[j],6),P[j])
weights=np.array([[1,1,1,1,1],[1,.1,10,.1,1],[1,.1,.1,10,1],[1,.1,1,1,10]])
for w in weights:
 j=np.argmin(A@w); print('weights',w,'choice',pairs[j],'loss',np.round(A[j],6))
W=rng.dirichlet(np.ones(5),20000); choices=np.argmin(W@A.T,axis=1)
print('weight sensitivity counts',list(zip(pairs,np.bincount(choices,minlength=16).tolist())))
print('Pareto count',P.sum(),'weighted winners',len(set(choices)))
feasible=A[:,2]<=.25; j=np.where(feasible)[0][np.argmin(A[feasible]@np.array([1,1,0,1,1]))]
print('constrained choice',pairs[j],A[j]); print('equal weight violates .25?',A[np.argmin(A.sum(1)),2]>.25)
V=np.array([[0,1],[.6,.6],[1,0]])
wl=np.linspace(0,1,1001); score=np.c_[wl,1-wl]@V.T
print('counterexample Pareto',pareto(V),'weighted selections',np.bincount(score.argmin(1),minlength=3))
print('constraint feasible',np.all(V<=.6,axis=1))
for width in [.05,.02,.01]:
 print('width',width,'risk of constrained choice', (1-width)**pairs[j][1])
'''),
M(r"""
### 4.2 Part B — separability (H1)
For the 20,000 Dirichlet weight vectors of Part A: the joint argmin over 16 pairs is compared with the product of the separate argmins, degree by $w_f z_f + w_m z_m + w_o z_o$ and budget by $w_r z_r + w_c z_c$. Exact (deterministic given A and W).
"""),
C(r'''
Ad = A[[pairs.index((d_, 4)) for d_ in degs]][:, [0, 1, 4]]; Ab = A[[pairs.index((1, b_)) for b_ in budgets]][:, [2, 3]]
agree = 0
for w_ in W:
    jd = degs[int(np.argmin(Ad@w_[[0, 1, 4]]))]; jb = budgets[int(np.argmin(Ab@w_[[2, 3]]))]; agree += pairs[int(np.argmin(A@w_))] == (jd, jb)
print("joint argmin equals (separate degree choice, separate budget choice):", agree, "of", len(W))
print("degree losses identical across budgets:", bool(np.allclose(A.reshape(4, 4, 5)[:, :, [0, 1, 4]], A.reshape(4, 4, 5)[:, :1, [0, 1, 4]])),
      "| budget losses identical across degrees:", bool(np.allclose(A.reshape(4, 4, 5)[:, :, [2, 3]], A.reshape(4, 4, 5)[:1, :, [2, 3]])))
'''),
M(r"""
### 4.3 Part C — prospective selectors vs the oracle (H2)
1000 fresh datasets (seed 4721, same design and noise). For each dataset, the degree in {1, 2, 3, 5} is chosen by AIC, BIC, LOO-CV and the *oracle* (true extrapolation error, unavailable in practice). Reported: selection frequencies and the realised extrapolation MSE (mean and median) of each selector, against a fixed choice of each degree.
"""),
C(r'''
rngC = np.random.default_rng(4721); sel = {k_: [] for k_ in ["AIC", "BIC", "LOO-CV", "oracle"]}; ood = {k_: [] for k_ in sel}; fixed_ood = {d_: [] for d_ in degs}
for i_ in range(1000):
    y_ = truth(x) + rngC.normal(0, sigma, len(x)); crit = {k_: [] for k_ in sel}; oo = []
    for d_ in degs:
        V_ = np.vander(x, d_ + 1, increasing=True); a_ = np.linalg.lstsq(V_, y_, rcond=None)[0]; r_ = y_ - V_@a_; rss = r_@r_; k_ = d_ + 1; n_ = len(x)
        Hd = np.diag(V_@np.linalg.pinv(V_)); loo = np.mean((r_/(1 - Hd))**2); e_ = np.mean((truth(t) - np.polynomial.polynomial.polyval(t, a_))**2)
        crit["AIC"].append(n_*np.log(rss/n_) + 2*k_); crit["BIC"].append(n_*np.log(rss/n_) + k_*np.log(n_)); crit["LOO-CV"].append(loo); crit["oracle"].append(e_); oo.append(e_); fixed_ood[d_].append(e_)
    for k_ in sel: j_ = int(np.argmin(crit[k_])); sel[k_].append(degs[j_]); ood[k_].append(oo[j_])
TCt = pd.DataFrame({k_: {**{f"P(d={d_})": np.mean(np.array(sel[k_]) == d_) for d_ in degs}, "OOD_mean": np.mean(ood[k_]), "OOD_median": np.median(ood[k_])} for k_ in sel}).T
for d_ in degs: TCt.loc[f"always d={d_}"] = [float(d_ == dd) for dd in degs] + [np.mean(fixed_ood[d_]), np.median(fixed_ood[d_])]
print("Table C — degree selected and realised extrapolation MSE (1000 datasets)"); print(TCt.round(4).to_string())
'''),
M(r"""
### 4.4 Part D — normalisation sensitivity (H3)
For the 20,000 weight vectors of Part A, the selected pair is recomputed after rescaling one loss's normalisation by s ∈ {0.1, 10} (OOD, cost, risk, fit, complexity in turn). This is equivalent to choosing other units. Reported: the fraction of weight vectors whose choice changes, and confirmation that the Pareto set is unchanged.
"""),
C(r'''
base = np.argmin(W@A.T, axis=1); rowsD = []; lossn = ["fit", "complexity", "risk", "cost", "OOD"]
for li, ln in enumerate(lossn):
    for s_ in [.1, 10]:
        A2 = A.copy(); A2[:, li] *= s_; ch = np.argmin(W@A2.T, axis=1)
        rowsD.append(dict(loss=ln, scale=s_, changed_frac=np.mean(ch != base), pareto_unchanged=bool(np.all(pareto(A2) == P)), distinct_winners=len(set(ch))))
TD = pd.DataFrame(rowsD)
print("Table D — share of weight vectors whose choice changes when one loss is rescaled"); print(TD.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(TCt.round(4).to_string()); print(); print(TD.round(4).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.9))
for d_ in degs:
    ix = [jj for jj, p_ in enumerate(pairs) if p_[0] == d_]; ax[0].plot(A[ix, 3], A[ix, 2], "o-", label=f"degree {d_}")
ax[0].axhline(.25, ls="--", color="k"); ax[0].set(xlabel="normalised cost", ylabel="miss probability", title="Risk vs cost"); ax[0].legend(fontsize=7)
ax[1].bar(np.arange(16), np.bincount(choices, minlength=16)); ax[1].set_xticks(np.arange(16), [str(p_) for p_ in pairs], rotation=65, fontsize=7); ax[1].set(ylabel="selections of 20,000", title="Weight sensitivity")
ax[2].scatter(*V.T); ax[2].plot([0, 1], [1, 0], ls="--")
for nm_, (a_, b_) in zip("ABC", V): ax[2].annotate(nm_, (a_, b_), xytext=(5, 5), textcoords="offset points")
ax[2].set(xlabel="loss 1", ylabel="loss 2", title="Unsupported Pareto point B")
fig.suptitle("Fig. 1 — MCI-047 as originally executed"); savefig("MCI-047_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Separability (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); jd_all = [degs[int(np.argmin(Ad@w_[[0, 1, 4]]))] for w_ in W]; jb_all = [budgets[int(np.argmin(Ab@w_[[2, 3]]))] for w_ in W]
M_ = np.zeros((4, 4))
for d_, b_ in zip(jd_all, jb_all): M_[degs.index(d_), budgets.index(b_)] += 1
J_ = np.zeros((4, 4))
for c_ in choices: J_[degs.index(pairs[c_][0]), budgets.index(pairs[c_][1])] += 1
for a_, Mx, tt in [(ax[0], J_, "joint argmin"), (ax[1], M_, "separate argmins combined")]:
    im = a_.imshow(Mx, cmap="Blues"); a_.set(xticks=range(4), xticklabels=budgets, yticks=range(4), yticklabels=degs, xlabel="budget", ylabel="degree", title=tt)
    for i_ in range(4):
        for j_ in range(4): a_.text(j_, i_, int(Mx[i_, j_]), ha="center", va="center", fontsize=8)
fig.suptitle("Fig. 2 — The unified objective is two separate decisions"); savefig("MCI-047_fig2_separable")
'''),
interp("F2", I),
M("### Figure 3 — Prospective selectors vs the oracle (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2)); ks_ = ["AIC", "BIC", "LOO-CV", "oracle"]; bottom = np.zeros(4)
for d_, c_ in zip(degs, ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]):
    v_ = TCt.loc[ks_, f"P(d={d_})"].values; ax[0].bar(ks_, v_, bottom=bottom, color=c_, label=f"degree {d_}"); bottom += v_
ax[0].set(ylabel="selection frequency", title="Which degree is chosen"); ax[0].legend(fontsize=8)
rows_ = ks_ + [f"always d={d_}" for d_ in degs]; ax[1].bar(range(len(rows_)), TCt.loc[rows_, "OOD_median"], color=["#8172B3"]*4 + ["#BBBBBB"]*4); ax[1].set_xticks(range(len(rows_)), rows_, rotation=30, fontsize=8); ax[1].set(yscale="log", ylabel="median extrapolation MSE", title="Realised extrapolation error")
fig.suptitle("Fig. 3 — Interpolation criteria do not target extrapolation"); savefig("MCI-047_fig3_selectors")
'''),
interp("F3", I),
M("### Figure 4 — Normalisation (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4)); xx_ = np.arange(5)
for k_, (s_, c_) in enumerate([(.1, "#4C72B0"), (10, "#C44E52")]): ax.bar(xx_ + (k_ - .5)*.38, 100*TD[TD.scale == s_].changed_frac, .38, color=c_, label=f"loss scaled by {s_}")
ax.set_xticks(xx_, lossn); ax.set(ylabel="weight vectors whose choice changes (%)"); ax.legend(fontsize=8)
fig.suptitle("Fig. 4 — Units choices change the decision; the Pareto set does not"); savefig("MCI-047_fig4_scaling")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's unsupported point B holds. Added: (i) separability means the unified objective cannot express any trade-off between model choice and search budget; (ii) the selector that picks the true model (degree 3) extrapolates worse than the misspecified degree 2."),
C(r'''
print("(i)  joint = separate in", agree, "of", len(W), "weight vectors")
print("(ii) median extrapolation MSE: always d=2", round(TCt.loc["always d=2", "OOD_median"], 4), "vs always d=3 (true degree)", round(TCt.loc["always d=3", "OOD_median"], 4))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Correct statements on scalarisation, Pareto invariance and constraints, and a valid unsupported-point counterexample.
- Honest flags: the OOD term is an oracle; the tasks are separable; reused datasets are not independent.

**Findings.**
1. *The objective is exactly separable.* The unified score makes two independent decisions.
2. *Prospective selectors cannot replace the oracle OOD term* (Part C).
3. *Units matter.* Rescaling a single normalisation changes many decisions (Part D).
4. *Text-only audit statement* about MCI-046. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | The oracle OOD is labelled and compared against prospective selectors |
| Standard baseline | AIC, BIC, LOO-CV, fixed degrees |
| Misses and false discoveries | Not applicable (decision study); realised extrapolation error reported |
| Uncertainty, seeds, saved figures | 1000 datasets; 20,000 weight vectors; seeds 47, 4721 |

**Limitations.**
- One polynomial truth and one extrapolation region.
- Selectors restricted to classic criteria.
- Weight distributions (Dirichlet(1)) are illustrative.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Akaike information criterion and Bayesian information criterion (standard model-selection criteria); leave-one-out CV via the hat matrix (standard).
- MCI-048's screened literature on Pareto optimisation, MDL (Rissanen, 1978) and Bayesian design (Chaloner & Verdinelli, 1995); not re-verified here.

**MCI records.** Audit: `quarantine/MCI-047/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-001 (discovery score), MCI-049 (coupled objective).
"""),
]
