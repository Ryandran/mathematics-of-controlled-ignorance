from common import *

def cells(I):
    return [
identity("MCI-034", "Temporal Scaling and Structural Equivalence", "MCI-034_Temporal_Scaling_and_Structural_Equivalence.ipynb",
         "Can time-scale normalisation identify reusable dynamical structure, and what does it cost in information about rates?",
         {"pillar": "I — Quantifying ignorance (what a dimensionless key keeps and loses)",
          "provenance": "Stage 34 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-034 adds positive time rescaling $s = ct$ to the equivalence group. For the damped oscillator family, the damping ratio $\zeta = -\mathrm{tr}A/(2\sqrt{\det A})$ is a complete key under similarity plus time rescaling, while the natural frequency ω is lost. The original:
- shows exact collapse of normalised trajectories;
- classifies four damping classes from randomly rotated, noisy matrices with ω log-uniform on [0.25, 4];
- shows that a normalised decay curve cannot identify its rate, and computes the best single observation time to tell two known rates apart.

At noise σ = 0.2 its normalised key (71.5%) is *worse* than the non-invariant spectral match (75.6%), and 8.5% of cases are abstentions because det < 0. Three questions follow:
- Why does an exactly invariant key lose to a non-invariant one?
- Is the plug-in key the best use of the data?
- Does the two-hypothesis observation time carry over to estimating an unknown rate?

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Normalisation equalises shape, not information.* Additive entry noise does not rescale with ω, so the key's error grows like σ/ω: slow systems are classified much worse than fast ones at the same σ, and key error collapses onto one curve in σ/ω. | Test |
| **H2** | *Use the orbit, not a plug-in key.* Classifying by distance to each class's orbit (rotation × frequency, i.e. the generalised likelihood ratio for Gaussian entry noise) is more accurate than the plug-in ζ key, especially at high noise. | Test |
| **H3** | *Rates need their own design.* For an unknown rate k ∈ [0.1, 1], the original's two-hypothesis time is a good static design but is beaten by a two-stage adaptive design that approaches the Cramér–Rao bound evaluated at the best time for each k. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
With $\tau = \omega t$ and $v = \dot x/\omega$, the oscillator becomes $d(x, v)/d\tau = \begin{pmatrix}0 & 1\\ -1 & -2\zeta\end{pmatrix}(x, v)^\top$, so ζ is invariant and ω is lost. For $x = e^{-kt}$, $\tau = kt$ removes $k$. To distinguish two known rates from one observation, the best time is $t^* = \ln(k_2/k_1)/(k_2 - k_1)$.

### 2.2 Why the key degrades for slow systems (H1)
$A(\omega, \zeta) = \begin{pmatrix}0 & 1\\ -\omega^2 & -2\zeta\omega\end{pmatrix}$ has $\mathrm{tr} = -2\zeta\omega$ and $\det = \omega^2$. With entry noise $E$, to first order $\delta\,\mathrm{tr} = O(\sigma)$ and $\delta\det = O(\sigma\|A\|)$, so
$$\delta\zeta \approx \frac{\delta\,\mathrm{tr}}{2\omega} + \zeta\,\frac{\delta\det}{2\omega^2} = O\!\left(\frac{\sigma}{\omega}\right)\ \text{(for } \omega \lesssim 1\text{)}.$$
The key is invariant, but its noise is not: rescaling time divides the signal by ω and leaves the additive noise unchanged. When $\omega^2 < $ noise in det, the determinant can become negative and the key is undefined (the abstentions).

### 2.3 Orbit distance (H2)
The generating model is $M = R_\theta A(\omega, \zeta_j)R_\theta^\top + \sigma E$ with unknown θ and ω. The generalised likelihood ratio rule picks the class minimising
$$\beta_j(M) = \min_{\theta,\ \omega > 0}\ \|M - R_\theta A(\omega, \zeta_j)R_\theta^\top\|_F ,$$
computed here by Nelder–Mead over (θ, log ω), started from ω̂ = √|det M| and four angles (an upper bound on the minimum).

### 2.4 Design for an unknown rate (H3)
Observations $y_i = e^{-kt_i} + \sigma\varepsilon_i$. The Fisher information for log k from one observation at time t is $(kt\,e^{-kt}/\sigma)^2$, maximised at $t = 1/k$ with value $e^{-2}/\sigma^2$. With $n$ observations the Cramér–Rao bound on the SD of an unbiased estimate of log k is therefore at least $e\,\sigma/\sqrt n$ (0.068 for σ = 0.05, n = 4). This bound requires knowing k. A two-stage design estimates k from a first observation and places the remaining ones at $1/\hat k$.

*Status: §2.1 and the Cramér–Rao bound are established; §2.2 is a first-order derivation; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: same damping ratio, three frequencies — identical after rescaling, but the same absolute noise is relatively larger for the slow system. Right: Fisher information for log k against observation time, for three rates."),
C(SETUP),
C(r'''
import platform, scipy
from scipy.linalg import expm
from scipy.stats import norm
from scipy.optimize import minimize, minimize_scalar
print("Versions:", platform.python_version(), np.__version__, scipy.__version__, matplotlib.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); tt_ = np.linspace(0, 12, 300); rng0 = np.random.default_rng(0)
for w_, col in [(.25, "#C44E52"), (1, "#DD8452"), (4, "#4C72B0")]:
    Ah = np.array([[0., 1.], [-w_*w_, -2*.2*w_]]); resp = np.array([(expm(Ah*t_/w_)@[1., 0.])[0] for t_ in tt_])
    ax[0].plot(tt_, resp, color=col, label=f"ω = {w_}: ω-carrying entries ω² = {w_*w_:.3g}, 2ζω = {.4*w_:.2g}")
ax[0].set(xlabel="dimensionless time τ = ωt", ylabel="displacement", title="Identical shape after rescaling (ζ = 0.2)"); ax[0].legend(fontsize=7)
tg = np.geomspace(.1, 50, 300)
for k_, col in [(.1, "#4C72B0"), (.3, "#DD8452"), (1, "#C44E52")]: ax[1].semilogx(tg, (k_*tg*np.exp(-k_*tg)/.05)**2, color=col, label=f"k = {k_} (peak at t = 1/k)")
ax[1].axvline(np.log(10)/.9, color="grey", ls=":", label="two-rate optimum t* = 2.56"); ax[1].set(xlabel="observation time t", ylabel="Fisher information for log k (σ = 0.05)", title="The best time depends on the unknown rate"); ax[1].legend(fontsize=8)
savefig("MCI-034_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-034 experiment (H0)
Code copied from the original (seed 34), with plot commands moved to Figure 1.
"""),
C(r'''
rng=np.random.default_rng(34)
def A(w,z): return np.array([[0.,1.],[-w*w,-2*z*w]])
def key(M): return -np.trace(M,axis1=-2,axis2=-1)/(2*np.sqrt(np.linalg.det(M)))
tau=np.linspace(0,12,301); z=.2; ws=[.5,1,2,4]
ref=np.array([(expm(A(1,z)*t)@np.array([1.,0.]))[0] for t in tau])
errors=[]; RESP={}
for w in ws:
    resp=np.array([(expm(A(w,z)*t/w)@np.array([1.,0.]))[0] for t in tau]); errors.append(np.max(abs(resp-ref))); RESP[w]=resp
print('Maximum normalized trajectory discrepancy:',max(errors))
print('Periods of undamped oscillators:',2*np.pi/np.array(ws))
zs=np.array([.1,.3,.7,1.2]); labels=np.repeat(np.arange(4),1000); N=len(labels)
refs=np.array([A(1,z) for z in zs]); eigref=np.linalg.eigvals(refs)
w=np.exp(rng.uniform(np.log(.25),np.log(4),N)); angle=rng.uniform(0,2*np.pi,N)
T=np.stack([np.cos(angle),-np.sin(angle),np.sin(angle),np.cos(angle)],axis=-1).reshape(N,2,2)
base=T@np.array([A(a,zs[b]) for a,b in zip(w,labels)])@T.transpose(0,2,1)
noise=rng.normal(size=base.shape); levels=[0,.01,.05,.2]; results=[]
print('noise raw spectral normalized abstention (percent)')
for s in levels:
    M=base+s*noise
    raw=np.argmin(np.linalg.norm(M[:,None]-refs,axis=(2,3)),axis=1)
    ev=np.linalg.eigvals(M); ds=np.minimum(np.sum(abs(ev[:,None]-eigref)**2,axis=-1),np.sum(abs(ev[:,None,::-1]-eigref)**2,axis=-1)); spec=ds.argmin(axis=1)
    valid=np.linalg.det(M)>0; pred=np.full(N,-1); pred[valid]=np.argmin(abs(key(M[valid])[:,None]-zs),axis=1)
    row=100*np.array([(raw==labels).mean(),(spec==labels).mean(),(pred==labels).mean(),(~valid).mean()]); results.append(row)
    print(s,*np.round(row,3))
results=np.array(results)
k1,k2=.1,1.; sig=.05; tstar=np.log(k2/k1)/(k2-k1)
threshold=np.log(10)/np.array([k1,k2]); print('Threshold times:',threshold,'minimax absolute error lower bound:',np.ptp(threshold)/2)
print('Optimal observation time:',tstar)
Nmc=40000; e=rng.normal(size=Nmc); truth=rng.integers(0,2,Nmc)
print('time theoretical_error empirical_error')
for t in [.01,.1,tstar,10.,50.]:
    m=np.exp(-np.array([k1,k2])*t); obs=m[truth]+sig*e; pred=(obs<(m[0]+m[1])/2).astype(int)
    print(f'{t:.6f} {norm.cdf(-abs(np.diff(m)[0])/(2*sig)):.8f} {(pred!=truth).mean():.8f}')
'''),
M(r"""
### 4.2 Part B — where the key loses accuracy (H1)
The **same 4000 matrices and noise** as Part A (seed 34), at σ ∈ {0.05, 0.2, 0.5}. For each matrix: the plug-in ζ̂ (or "undefined" if det ≤ 0), whether the key classifies it correctly, and its true ω. Accuracy is reported by ω quartile; the median absolute error of ζ̂ (defined cases; the mean is dominated by near-zero determinants) is reported against σ/ω.
"""),
C(r'''
rowsB = []
for s_ in [.05, .2, .5]:
    M_ = base + s_*noise; dt = np.linalg.det(M_); ok_ = dt > 0; zh = np.full(N, np.nan); zh[ok_] = key(M_[ok_])
    pk = np.full(N, -1); pk[ok_] = np.argmin(abs(zh[ok_][:, None] - zs), axis=1)
    ev = np.linalg.eigvals(M_); dsp = np.minimum(np.sum(abs(ev[:, None] - eigref)**2, axis=-1), np.sum(abs(ev[:, None, ::-1] - eigref)**2, axis=-1)).argmin(1)
    for i_ in range(N): rowsB.append(dict(sigma=s_, omega=w[i_], cls=labels[i_], zeta=zs[labels[i_]], zeta_hat=zh[i_], key_correct=int(pk[i_] == labels[i_]), spec_correct=int(dsp[i_] == labels[i_]), undefined=int(not ok_[i_])))
TB = pd.DataFrame(rowsB); TB["omega_quartile"] = pd.qcut(TB.omega, 4, labels=["ω 0.25–0.5", "ω 0.5–1", "ω 1–2", "ω 2–4"]); TB["s_over_w"] = TB.sigma/TB.omega
print("Table B1 — key accuracy, spectral accuracy and undefined share by ω quartile")
print(TB.groupby(["sigma", "omega_quartile"], observed=True)[["key_correct", "spec_correct", "undefined"]].mean().round(3).to_string())
TB["abs_err"] = (TB.zeta_hat - TB.zeta).abs(); bins_ = np.geomspace(.0125, 2, 9); TB["sw_bin"] = pd.cut(TB.s_over_w, bins_)
coll = TB.dropna(subset=["zeta_hat"]).groupby(["sw_bin", "sigma"], observed=True).abs_err.median().unstack()
print("\nTable B2 — median absolute error of ζ̂ (defined cases) by σ/ω bin and σ (the mean is dominated by near-zero determinants)"); print(coll.round(3).to_string())
'''),
M(r"""
### 4.3 Part C — orbit distance versus plug-in key (H2)
The first 250 matrices of each class from Part A (1000 in total, same noise), σ ∈ {0.05, 0.2, 0.5}. Rules: plug-in key (undefined counted wrong), spectral match (original), orbit distance (§2.3).
"""),
C(r'''
def Rm(a_): return np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]])
def orbit_class(M_):
    lw0 = .5*np.log(max(abs(np.linalg.det(M_)), 1e-4)); d_ = []
    for z_ in zs:
        f_ = lambda p_: np.sum((M_ - Rm(p_[0])@A(np.exp(p_[1]), z_)@Rm(p_[0]).T)**2)
        d_.append(min(minimize(f_, [a0, lw0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10}).fun for a0 in np.linspace(0, np.pi, 4, endpoint=False)))
    return int(np.argmin(d_))
sub = np.concatenate([np.where(labels == c_)[0][:250] for c_ in range(4)]); rowsC = []
for s_ in [.05, .2, .5]:
    M_ = base[sub] + s_*noise[sub]; dt = np.linalg.det(M_); ok_ = dt > 0
    pk = np.full(len(sub), -1); pk[ok_] = np.argmin(abs(key(M_[ok_])[:, None] - zs), axis=1)
    ev = np.linalg.eigvals(M_); ps = np.minimum(np.sum(abs(ev[:, None] - eigref)**2, axis=-1), np.sum(abs(ev[:, None, ::-1] - eigref)**2, axis=-1)).argmin(1)
    po = np.array([orbit_class(m_) for m_ in M_])
    for i_, idx in enumerate(sub): rowsC.append(dict(sigma=s_, omega=w[idx], key=int(pk[i_] == labels[idx]), spectrum=int(ps[i_] == labels[idx]), orbit=int(po[i_] == labels[idx])))
TC = pd.DataFrame(rowsC); TC["omega_quartile"] = pd.qcut(TC.omega, 4, labels=["ω 0.25–0.5", "ω 0.5–1", "ω 1–2", "ω 2–4"])
print("Table C1 — overall accuracy (1000 matrices per σ)"); print(TC.groupby("sigma")[["key", "spectrum", "orbit"]].mean().round(3).to_string())
print("\nTable C2 — accuracy by ω quartile"); print(TC.groupby(["sigma", "omega_quartile"], observed=True)[["key", "spectrum", "orbit"]].mean().round(3).to_string())
'''),
M(r"""
### 4.4 Part D — designing observations for an unknown rate (H3)
Seed 3441. k log-uniform on [0.1, 1], σ = 0.05, n = 4 observations, 4000 replicates per design. The rate is estimated by least squares (= maximum likelihood) over log k ∈ [log 0.02, log 5]. Designs: all four at the original's t* = 2.56; all at 1/√(k₁k₂) = 3.16; geometric spreads over [1, 10] and [0.5, 20]; two-stage adaptive (one observation at 3.16, invert for k̂, three at 1/k̂). Reported: RMSE of log k overall and in rate quintiles, against the oracle Cramér–Rao bound eσ/√n = 0.068.
"""),
C(r'''
def fit_logk(ts, ys):
    return minimize_scalar(lambda lk: np.sum((ys - np.exp(-np.exp(lk)*ts))**2), bounds=(np.log(.02), np.log(5)), method="bounded").x
rng = np.random.default_rng(3441); n_obs, s_ = 4, .05; R_ = 4000; kk = np.exp(rng.uniform(np.log(.1), np.log(1), R_))
DES = {"all at t* = 2.56 (original)": np.full(n_obs, tstar), "all at 3.16": np.full(n_obs, 1/np.sqrt(k1*k2)), "spread 1–10": np.geomspace(1, 10, n_obs), "spread 0.5–20": np.geomspace(.5, 20, n_obs)}
ERR = {nm: np.array([fit_logk(ts, np.exp(-k_*ts) + s_*rng.normal(size=n_obs)) - np.log(k_) for k_ in kk]) for nm, ts in DES.items()}
ea = []
for k_ in kk:
    t1 = 1/np.sqrt(k1*k2); y1 = np.exp(-k_*t1) + s_*rng.normal(); kh = np.clip(-np.log(np.clip(y1, 1e-3, 1))/t1, .05, 2)
    ts = np.r_[t1, np.full(n_obs - 1, 1/kh)]; ys = np.r_[y1, np.exp(-k_*ts[1:]) + s_*rng.normal(size=n_obs - 1)]; ea.append(fit_logk(ts, ys) - np.log(k_))
ERR["adaptive: 1 at 3.16, 3 at 1/k̂"] = np.array(ea)
qb = np.quantile(np.log(kk), np.linspace(0, 1, 6)); qi = np.clip(np.digitize(np.log(kk), qb[1:-1]), 0, 4)
TD = pd.DataFrame({nm: [np.sqrt(np.mean(e_**2))] + [np.sqrt(np.mean(e_[qi == q_]**2)) for q_ in range(5)] for nm, e_ in ERR.items()}, index=["overall"] + [f"k quintile {q_ + 1}" for q_ in range(5)]).T
TD["worst quintile"] = TD.iloc[:, 1:].max(axis=1); crb = np.e*s_/np.sqrt(n_obs)
print(f"Table D — RMSE of log k (n = {n_obs}, σ = {s_}); oracle Cramér–Rao bound eσ/√n = {crb:.3f}"); print(TD.round(3).to_string())
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts C and D:"),
C(r'''
print(TC.groupby("sigma")[["key", "spectrum", "orbit"]].mean().round(3).to_string()); print(); print(TD[["overall", "worst quintile"]].round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for w_ in ws: ax[0].plot(tau, RESP[w_], label=f"ω = {w_}")
ax[0].set(xlabel="dimensionless time", ylabel="displacement", title="Normalised trajectories coincide"); ax[0].legend(fontsize=8)
for j_, nm in enumerate(["raw", "spectrum", "normalised key", "abstention"]): ax[1].plot(levels, results[:, j_], "o-", label=nm)
ax[1].set(xlabel="entry noise SD", ylabel="percent", ylim=(0, 105), title="Damping-class recognition"); ax[1].legend(fontsize=8)
tg = np.linspace(0, 50, 501); ax[2].plot(tg, norm.cdf(-abs(np.exp(-k1*tg) - np.exp(-k2*tg))/(2*sig))); ax[2].axvline(tstar, ls=":", color="grey"); ax[2].set(xlabel="observation time", ylabel="optimal error", title="Two known rates: best time t*")
fig.suptitle("Fig. 1 — MCI-034 as originally executed"); savefig("MCI-034_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Invariant shape, non-invariant noise (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
g_ = TB.groupby(["sigma", "omega_quartile"], observed=True).key_correct.mean().unstack(0); g_.plot(kind="bar", ax=ax[0], color=["#4C72B0", "#DD8452", "#C44E52"], rot=0)
ax[0].set(ylabel="key accuracy", xlabel="", ylim=(0, 1.05), title="Same key, same σ, different frequencies"); ax[0].legend([f"σ = {c_}" for c_ in g_.columns], fontsize=8)
for s_c, col in zip(coll.columns, ["#4C72B0", "#DD8452", "#C44E52"]):
    c_ = coll[s_c].dropna(); ax[1].loglog([iv.mid for iv in c_.index], c_.values, "o-", color=col, label=f"σ = {s_c}")
ax[1].set(xlabel="σ / ω", ylabel="median |ζ̂ − ζ| (defined cases)", title="Key error collapses onto σ/ω"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — Normalisation equalises shape, not signal-to-noise"); savefig("MCI-034_fig2_snr")
'''),
interp("F2", I),
M("### Figure 3 — Orbit distance versus plug-in key (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); CR = {"key": "#DD8452", "spectrum": "#4C72B0", "orbit": "#55A868"}
g_ = TC.groupby("sigma")[list(CR)].mean(); xx_ = np.arange(len(g_))
for k_, (nm, col) in enumerate(CR.items()): ax[0].bar(xx_ + (k_ - 1)*.27, g_[nm], .27, color=col, label=nm)
ax[0].set_xticks(xx_, [f"σ = {s_}" for s_ in g_.index]); ax[0].set(ylim=(0, 1.05), ylabel="accuracy", title="Overall (1000 matrices per σ)"); ax[0].legend(fontsize=8)
h_ = TC[TC.sigma == .5].groupby("omega_quartile", observed=True)[list(CR)].mean()
for nm, col in CR.items(): ax[1].plot(range(4), h_[nm], "o-", color=col, label=nm)
ax[1].set_xticks(range(4), h_.index); ax[1].set(ylim=(0, 1.05), ylabel="accuracy", title="σ = 0.5, by frequency quartile"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — The likelihood over the orbit uses the data better than the key"); savefig("MCI-034_fig3_orbit")
'''),
interp("F3", I),
M("### Figure 4 — Designing for an unknown rate (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); cols_ = ["#4C72B0", "#8172B3", "#DD8452", "#C44E52", "#55A868"]
ax[0].barh(range(len(TD)), TD.overall, color=cols_); ax[0].set_yticks(range(len(TD)), TD.index, fontsize=8); ax[0].axvline(crb, color="k", ls="--", label=f"oracle Cramér–Rao bound {crb:.3f}"); ax[0].set(xlabel="RMSE of log k", title="Overall"); ax[0].legend(fontsize=8)
for (nm, r_), col in zip(TD.iterrows(), cols_): ax[1].plot(range(1, 6), r_.iloc[1:6].values, "o-", color=col, label=nm)
ax[1].axhline(crb, color="k", ls="--"); ax[1].set(xlabel="rate quintile (slow → fast)", ylabel="RMSE of log k", title="Across the range of rates"); ax[1].legend(fontsize=7)
fig.suptitle("Fig. 4 — The rate that normalisation removes must be measured by design"); savefig("MCI-034_fig4_design")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid (normalised curves hide rates; two independent rates cannot both be normalised). Added: an exactly invariant key that loses to a non-invariant one under realistic noise; a classifier whose accuracy depends on the very quantity normalisation removes."),
C(r'''
print(TB.groupby(["sigma", "omega_quartile"], observed=True)[["key_correct", "undefined"]].mean().round(3).loc[[.05, .2]].to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) reproduced every printed value except the version line and the last digits of one round-off value (trajectory discrepancy 2.99e-14 vs 2.98e-14). Equal within tolerance. Part A reproduces it here.

**Strengths of the original.**
- Exact nondimensionalisation with a correctly scoped completeness claim (this family only).
- An explicit statement of what normalisation loses (absolute rates) with a minimax bound.
- A correct two-hypothesis design with Monte Carlo confirmation; all methods compared on the same matrices.

**Findings**
1. *The invariant key's weakness under noise is unexplained in the original:* it comes from the σ/ω scaling of its error (slow systems), including the undefined cases.
2. *The plug-in key is not the best use of the data;* orbit-distance classification is more accurate, at higher cost.
3. *Rate estimation needs design;* the original's two-hypothesis time is a good static choice, and adaptive sampling approaches the oracle bound.
4. *Text-only audit statement* about MCI-033. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; key and spectral rules reused in B–C) |
| No oracle in selection | Orbit rule uses only the matrix (ω and θ estimated); Cramér–Rao bound is labelled oracle |
| Standard baseline | Likelihood-ratio (orbit) classification; Cramér–Rao bound; adaptive design |
| Misses and false discoveries | Undefined keys counted wrong; per-quartile accuracy reported |
| Uncertainty, seeds, saved figures | 1000–4000 cases per cell; seeds 34, 3441; orbit distances are optimiser upper bounds |

**Limitations.**
- Entry noise on the matrix, not trajectory-based estimation; rotations only (as in the original).
- Part C uses 1000 of the 4000 matrices for computational cost.
- Part D uses one noise level, n = 4 and a log-uniform prior on k; the adaptive rule is a simple two-stage heuristic.
"""),
interp("CONC", I),
M(r"""
## 10. References

No external sources beyond standard nondimensionalisation, Gaussian decision theory and the Cramér–Rao bound (textbook material) are used.

**MCI records.** Audit: `quarantine/MCI-034/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-030 (backward error, larger invariance group), MCI-031 (estimand-dependent design), MCI-033 (family-relative keys).
"""),
]
