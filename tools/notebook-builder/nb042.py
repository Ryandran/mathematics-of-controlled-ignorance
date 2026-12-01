from common import *

def cells(I):
    return [
identity("MCI-042", "Deterministic Bounds on Undetected Mechanisms", "MCI-042_Deterministic_Bounds_on_Undetected_Mechanisms.ipynb",
         "How large can a hidden residual be between observations when its regularity is bounded, and how should the observations be placed and used to make that bound as small as possible?",
         {"pillar": "I — Quantifying ignorance (deterministic amplitude bounds)",
          "provenance": "Stage 42 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-042 bounds a hidden residual h on a metric space. If $|h(s)| \le \epsilon$ at every sample site and h is L-Lipschitz, then $\|h\|_\infty \le \epsilon + L\rho$, where ρ is the fill distance (covering radius) of the sites. The bound is sharp: $h_*(x) = \epsilon + L\,d(x,S)$ attains it.

**Experiments in the original.**
1. Exact fill distances on [0, 1] for midpoint, endpoint and clustered designs (n = 8, L = 2, ε = 0.02).
2. 100,000 random IID designs, which are far from the optimum $\epsilon + L/(2n)$.
3. The minimum n for a target bound, and a smooth-bump counterexample: smoothness without a derivative cap gives no bound.

**Three limits of the original.**
- The bound uses only $|h(s)| \le \epsilon$. The observed *values* of the residual are not used.
- The design is fixed in advance.
- The random-design gap is reported but not explained.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Use the data.* Given observed residuals $y_i$ with $|h(s_i) - y_i| \le \epsilon$, the exact supremum of $\|h\|_\infty$ over all consistent L-Lipschitz h is given by the McShane–Whitney envelopes. It is never larger than the crude bound $\max_i|y_i| + \epsilon + L\rho$, and it is substantially smaller when the residual varies. | Test |
| **H2** | *Adaptivity.* Sequentially querying where the current envelope bound is attained (a Piyavskii–Shubert rule) gives a much tighter certified bound than the midpoint design on typical functions. It gives no gain, and can even lose, on the zero-data path that defines the worst case. | Test |
| **H3** | *Random designs.* The IID fill distance exceeds the optimum by a factor that grows like log n, consistent with the maximal-spacing law. A jittered (one point per cell) design stays within a factor 2 deterministically. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
For $|h(s)| \le \epsilon$ on S and $\mathrm{Lip}(h) \le L$: $|h(x)| \le \epsilon + L\,d(x,S)$, and the bound is sharp. On [0, 1], $\rho = \max(s_1,\ 1 - s_n,\ \max_i(s_{i+1} - s_i)/2) \ge 1/(2n)$, with equality for midpoints $(i + 1/2)/n$. The target bound δ needs $n \ge \lceil L/(2(\delta - \epsilon)) \rceil$.

### 2.2 Data-dependent sharp bound (H1)
Data: $y_i$ with $|h(s_i) - y_i| \le \epsilon$. Define the envelopes
$$\overline U(x) = \min_i\big(y_i + \epsilon + L|x - s_i|\big), \qquad \underline U(x) = \max_i\big(y_i - \epsilon - L|x - s_i|\big).$$

**Consistency.** The data are consistent with some admissible h iff $|y_i - y_j| \le 2\epsilon + L|s_i - s_j|$ for all i, j.

**Exact supremum.** If the data are consistent, both envelopes are admissible: they are L-Lipschitz, and each takes a value in $[y_i - \epsilon,\ y_i + \epsilon]$ at $s_i$ (McShane, 1934). Every admissible h lies between them. Hence
$$\sup_{h\ \mathrm{consistent}} \|h\|_\infty = \max\Big(\sup_x \overline U(x),\ \sup_x\big(-\underline U(x)\big)\Big).$$
Since $\overline U(x) \le \min_i |y_i| + \epsilon + L|x - s_{i^*}|$ for the nearest site, the exact supremum is $\le \max_i|y_i| + \epsilon + L\rho$.

**Computation on [0, 1].** On $[s_i, s_{i+1}]$, $\overline U$ is the minimum of an increasing and a decreasing line of slope ±L. Its maximum therefore lies at their crossing, clipped to the interval; on the two end segments it lies at 0 or 1. The supremum is evaluated exactly at these candidate points.

The midpoint $(\overline U + \underline U)/2$ is the optimal (Chebyshev-centre) reconstruction, with worst-case error $\sup(\overline U - \underline U)/2$ (optimal recovery; Micchelli & Rivlin).

### 2.3 Adaptive rule (H2)
Query next at $\arg\max_x \max(\overline U(x), -\underline U(x))$, the point where the certified amplitude bound is attained. For the upper envelope alone this is the Piyavskii–Shubert rule for Lipschitz global maximisation (Shubert, 1972).

**Worst case.** For the zero-data path ($y \equiv 0$), the rule is farthest-point insertion. It produces nested designs whose fill distance can be up to twice the optimal non-nested one (MCI-045). For recovery in a convex, symmetric class, adaption can improve the worst-case error by at most a factor of 2 (Novak & Woźniakowski, 2008).

### 2.4 Random designs (H3)
For n IID uniform points, the maximal spacing is $(\log n + O_p(\log\log n))/n$ (Devroye, 1981), so $\rho_{IID} \approx \log n/(2n)$, about log n times the optimum. A jittered design (one uniform point per cell of width 1/n) has all gaps ≤ 2/n and boundary gaps ≤ 1/n, so $\rho \le 1/n = 2\rho_{opt}$.

*Status: §2.1 established; §2.2 established (McShane extension, optimal recovery), applied here; §2.3 Piyavskii–Shubert (established); §2.4 established asymptotics, checked numerically.*
"""),
M("## 3. Conceptual illustration\nLeft: observed residuals (with ±ε error bars) and the McShane–Whitney envelopes. The certified amplitude is the larger of max $\\overline U$ and max $-\\underline U$, not $\\max|y| + \\epsilon + L\\rho$. Right: on zero data the envelope is the cone $\\epsilon + L\\,d(x,S)$ of the original."),
C(SETUP),
C(r'''
import scipy, math, json
print("SciPy", scipy.__version__)
def envelopes(s, y, eps_, L_, x):
    """Upper and lower McShane-Whitney envelopes at points x."""
    D = np.abs(np.asarray(x)[:, None] - np.asarray(s)[None, :])
    return np.min(y + eps_ + L_*D, axis=1), np.max(y - eps_ - L_*D, axis=1)
def candidates(s, y, eps_, L_):
    """Points where sup of the upper envelope or of -lower envelope can be attained on [0,1] (exact)."""
    o = np.argsort(s); s, y = np.asarray(s)[o], np.asarray(y)[o]; c = [0., 1.] + list(s)
    for sign in (1, -1):
        cu = sign*y + eps_
        for i in range(len(s) - 1):
            A = np.min(cu[:i + 1] + L_*(s[i] - s[:i + 1])); Bv = np.min(cu[i + 1:] + L_*(s[i + 1:] - s[i + 1]))
            c.append(float(np.clip((Bv - A + L_*(s[i] + s[i + 1]))/(2*L_), s[i], s[i + 1])))
    return np.array(c)
def sharp_bound(s, y, eps_, L_):
    """Exact sup of ||h|| over L-Lipschitz h with |h(s_i)-y_i|<=eps_. Returns (bound, argmax, recovery radius)."""
    c = candidates(s, y, eps_, L_); U_, l_ = envelopes(s, y, eps_, L_, c); v = np.maximum(U_, -l_)
    return float(v.max()), float(c[v.argmax()]), float(((U_ - l_)/2).max())
def rho1(s):
    s = np.sort(s); return max(s[0], 1 - s[-1], (np.diff(s).max()/2 if len(s) > 1 else 0))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8)); rng0 = np.random.default_rng(0); L0, e0 = 2., .02
s0 = (np.arange(8) + .5)/8; h0 = lambda x: .12*np.sin(2*np.pi*x) + .05*np.cos(6*np.pi*x); y0 = h0(s0) + rng0.uniform(-e0, e0, 8)
xx = np.linspace(0, 1, 1001); U0_, l0_ = envelopes(s0, y0, e0, L0, xx); b0 = sharp_bound(s0, y0, e0, L0)[0]
ax[0].fill_between(xx, l0_, U0_, color="#4C72B0", alpha=.2, label="all consistent functions lie in this band"); ax[0].plot(xx, h0(xx), "k-", lw=1, label="true residual (unknown)")
ax[0].errorbar(s0, y0, yerr=e0, fmt="o", color="#C44E52", ms=4, label="observed residual ± ε"); ax[0].axhline(b0, color="#55A868", ls="--", label=f"exact bound {b0:.3f}")
ax[0].axhline(np.abs(y0).max() + e0 + L0*rho1(s0), color="#8172B3", ls=":", label=f"crude bound {np.abs(y0).max() + e0 + L0*rho1(s0):.3f}"); ax[0].axhline(-b0, color="#55A868", ls="--")
ax[0].set(xlabel="x", ylabel="residual", title="Envelopes from observed values (L = 2, ε = 0.02)"); ax[0].legend(fontsize=7, loc="lower left")
U1_, l1_ = envelopes(s0, np.zeros(8), e0, L0, xx); ax[1].fill_between(xx, l1_, U1_, color="#DD8452", alpha=.25); ax[1].plot(s0, np.zeros(8), "ko", ms=4)
ax[1].set(xlabel="x", title="Zero data: band = ε + L·d(x, S) (original MCI-042)"); savefig("MCI-042_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-042 experiment (H0)
Code copied from the original (seed 42), with plot commands moved to Figure 1. The audit check that follows recomputes the minimum n for each target in exact rational arithmetic.
"""),
C(r'''
L,eps=2.,.02
n=8
sites={'Midpoint':(np.arange(n)+.5)/n,'Endpoints':np.linspace(0,1,n),'Clustered':np.linspace(0,.4,n)}
def rho(s):
 s=np.sort(s,axis=-1); return np.maximum(np.maximum(s[...,0],1-s[...,-1]),np.max(np.diff(s,axis=-1),axis=-1)/2) if s.shape[-1]>1 else np.maximum(s[...,0],1-s[...,0])
x=np.linspace(0,1,4001)
for label,s in sites.items():
 print(label,'rho',round(float(rho(s)),9),'sharp bound',round(float(eps+L*rho(s)),9))
rng=np.random.default_rng(42); ns=[4,8,16,32,64]; rows=[]; N=20000
for n_ in ns:
 s=np.sort(rng.random((N,n_)),axis=1); r=rho(s)
 candidates_=np.concatenate([np.zeros((N,1)),(s[:,1:]+s[:,:-1])/2,np.ones((N,1))],axis=1)
 gaps=np.concatenate([s[:,:1],np.diff(s,axis=1)/2,1-s[:,-1:]],axis=1)
 far=candidates_[np.arange(N),np.argmax(gaps,axis=1)]
 achieved=eps+L*np.min(abs(s-far[:,None]),axis=1)
 assert np.allclose(achieved,eps+L*r,atol=1e-14,rtol=0)
 b=eps+L*r; row=[n_,eps+L/(2*n_),np.median(b),np.quantile(b,.95),np.mean(b>.10)]
 rows.append(row); print('n, optimum, median IID, p95 IID, P(bound>.10):',np.round(row,7))
for target in [.25,.10,.05,.03]:
 n_=math.ceil(L/(2*(target-eps))); print('target',target,'minimum n',n_,'bound',eps+L/(2*n_))
s=sites['Endpoints']; a,b=s[3],s[4]; mid=(a+b)/2
def bump(x,M):
 z=(2*np.asarray(x)-a-b)/(b-a); out=np.zeros_like(z,dtype=float); inside=abs(z)<1; out[inside]=M*np.exp(1-1/(1-z[inside]**2)); return out
for M in [1,10,100]:
 assert np.all(bump(s,M)==0); print('bump amplitude',M,'observed max',np.max(bump(s,M)),'true max',bump(np.array([mid]),M)[0])
'''),
C(r'''
from fractions import Fraction as Fr
print("Audit check — minimum n in exact arithmetic (n >= L / (2 (target - eps))):")
for t_ in ["0.25", "0.10", "0.05", "0.03"]:
    need = Fr(2)/(2*(Fr(t_) - Fr("0.02"))); n_exact = math.ceil(need)
    n_float = math.ceil(L/(2*(float(t_) - eps)))
    print(f"  target {t_}: exact n = {n_exact} (bound {float(Fr('0.02') + Fr(2)/(2*n_exact)):.6f}), float n = {n_float}{'   <-- floating-point error' if n_exact != n_float else ''}")
'''),
M(r"""
### 4.2 Part B — the data-dependent sharp bound (H1)
Test residuals:
- *Family.* Random trigonometric functions $h(x) = \sum_{k=1}^5 a_k \sin(2\pi k x + \phi_k)$, with $a_k \sim N(0, 1/k^2)$, scaled so that the certified Lipschitz bound $\sum_k 2\pi k|a_k|$ equals 1.8 ≤ L = 2.
- *Data.* Midpoint designs n ∈ {8, 16, 32, 64}; observations $y_i = h(s_i) + e_i$, with $e_i \sim U(-\epsilon, \epsilon)$ and ε = 0.02.
- *Runs.* 1000 functions (seed 4211).

Reported:
- the true $\|h\|_\infty$ (fine grid, for evaluation only);
- the exact bound of §2.2 and the crude bound $\max|y| + \epsilon + L\rho$, with their excess over the truth;
- the optimal-recovery radius.

Validity check: the exact bound is never below the true amplitude, and is attained by the envelope function itself.
"""),
C(r'''
rngB = np.random.default_rng(4211); xf = np.linspace(0, 1, 20001); kk = np.arange(1, 6)
def rand_fun(rng_):
    a_ = rng_.normal(0, 1/kk); ph = rng_.uniform(0, 2*np.pi, 5); a_ *= 1.8/np.sum(2*np.pi*kk*np.abs(a_))
    return lambda x_: np.sum(a_*np.sin(2*np.pi*kk*np.asarray(x_)[..., None] + ph), axis=-1)
rowsB = []; viol = 0
for n_ in [8, 16, 32, 64]:
    s_ = (np.arange(n_) + .5)/n_
    for t_ in range(1000):
        f_ = rand_fun(rngB); y_ = f_(s_) + rngB.uniform(-eps, eps, n_); tru = np.abs(f_(xf)).max()
        sb, xm, rr = sharp_bound(s_, y_, eps, L); crude = np.abs(y_).max() + eps + L/(2*n_)
        viol += sb < tru - 1e-12
        rowsB.append(dict(n=n_, true=tru, exact=sb, crude=crude, exact_excess=sb - tru, crude_excess=crude - tru, recovery_radius=rr))
TB = pd.DataFrame(rowsB); TB["excess_ratio"] = TB.exact_excess/TB.crude_excess
summB = TB.groupby("n").agg(true_amp=("true", "median"), exact_bound=("exact", "median"), crude_bound=("crude", "median"), exact_excess=("exact_excess", "median"),
                           crude_excess=("crude_excess", "median"), excess_ratio_median=("excess_ratio", "median"), recovery_radius=("recovery_radius", "median"), exact_le_crude=("excess_ratio", lambda v: float(np.mean(v <= 1 + 1e-12))))
print("Table B — medians over 1000 random residuals per n (ε = 0.02, L = 2)"); print(summB.round(4).to_string())
print("violations (exact bound < true amplitude):", int(viol), "of", len(TB))
s8 = (np.arange(8) + .5)/8; f8 = rand_fun(np.random.default_rng(1)); y8 = f8(s8) + np.random.default_rng(2).uniform(-eps, eps, 8); sb8, xm8, _ = sharp_bound(s8, y8, eps, L)
Ue, le = envelopes(s8, y8, eps, L, np.array([xm8])); chk_env = envelopes(s8, y8, eps, L, s8)
print("attainment check: envelope value at argmax", round(float(max(Ue[0], -le[0])), 6), "= bound", round(sb8, 6),
      "| upper envelope within [y-ε, y+ε] at all sites:", bool(np.all(np.abs(chk_env[0] - y8) <= eps + 1e-12)), "| lower:", bool(np.all(np.abs(chk_env[1] - y8) <= eps + 1e-12)))
'''),
M(r"""
### 4.3 Part C — adaptive (Piyavskii–Shubert-type) sampling (H2)
- *Adaptive rule:* start at x = 0.5, then repeatedly query the point where the current exact amplitude bound is attained (§2.3).
- *Nonadaptive comparator:* the n-point midpoint design.
- *Functions:* the same random family (500 functions, seed 4221), plus the zero function with zero data, which is the worst case for the bound.

Reported at n = 4, 8, 16, 32: median certified bound and its excess over the true amplitude. The zero function gives the worst-case comparison exactly.
"""),
C(r'''
def adaptive_path(f_, nmax, rng_, eps_=eps, L_=L, noise=True):
    s_, y_ = [0.5], [float(f_(np.array([0.5]))[0]) + (rng_.uniform(-eps_, eps_) if noise else 0.)]; out = {}
    for k_ in range(2, nmax + 1):
        b_, xm_, _ = sharp_bound(np.array(s_), np.array(y_), eps_, L_)
        if xm_ in s_: xm_ = float(np.clip(xm_ + 1e-9, 0, 1))
        s_.append(xm_); y_.append(float(f_(np.array([xm_]))[0]) + (rng_.uniform(-eps_, eps_) if noise else 0.))
        out[k_] = (sharp_bound(np.array(s_), np.array(y_), eps_, L_)[0], rho1(np.array(s_)))
    return out
rngC = np.random.default_rng(4221); checkpoints = [4, 8, 16, 32]; rowsC = []
for t_ in range(500):
    f_ = rand_fun(rngC); tru = np.abs(f_(xf)).max(); ap = adaptive_path(f_, 32, rngC)
    for n_ in checkpoints:
        s_ = (np.arange(n_) + .5)/n_; nb_ = sharp_bound(s_, f_(s_) + rngC.uniform(-eps, eps, n_), eps, L)[0]
        rowsC.append(dict(n=n_, true=tru, adaptive=ap[n_][0], midpoint=nb_))
TCt = pd.DataFrame(rowsC); TCt["adaptive_excess"] = TCt.adaptive - TCt.true; TCt["midpoint_excess"] = TCt.midpoint - TCt.true
summC = TCt.groupby("n").agg(adaptive_excess_median=("adaptive_excess", "median"), midpoint_excess_median=("midpoint_excess", "median"),
                            adaptive_better_frac=("adaptive_excess", lambda v: float(np.mean(v.values < TCt.loc[v.index, "midpoint_excess"].values))))
summC["excess_ratio_adaptive_over_midpoint"] = summC.adaptive_excess_median/summC.midpoint_excess_median
zero = adaptive_path(lambda v: np.zeros(len(v)), 32, rngC, noise=False)
summC["zero_data_adaptive_bound"] = [zero[n_][0] for n_ in checkpoints]; summC["zero_data_midpoint_bound"] = [eps + L/(2*n_) for n_ in checkpoints]
print("Table C — certified-bound excess over the true amplitude (medians, 500 functions) and the zero-data worst case"); print(summC.round(4).to_string())
zero_ratio = pd.Series({n_: (zero[n_][0] - eps)/(L/(2*n_)) for n_ in range(2, 33)})
print("zero data: (adaptive bound - ε)/(midpoint bound - ε) for n = 2..32: min", round(zero_ratio.min(), 3), "max", round(zero_ratio.max(), 3))
'''),
M(r"""
### 4.4 Part D — random and jittered designs (H3)
Exact fill distance for n ∈ {4, 16, 64, 256, 1024, 4096}, 4000 designs per n and family (seed 4231). Families:
- **IID** uniform;
- **jittered** — one uniform point per cell of width 1/n.

Reported:
- median and 95th percentile of $\rho\cdot 2n$ (the ratio to the optimum);
- for IID, the ratio of the median to log n;
- the jittered maximum, which the theory caps at 2.
"""),
C(r'''
rngD = np.random.default_rng(4231); rowsD = []
for n_ in [4, 16, 64, 256, 1024, 4096]:
    R_ = 4000 if n_ <= 1024 else 1000
    si = np.sort(rngD.random((R_, n_)), axis=1); sj = (np.arange(n_) + rngD.random((R_, n_)))/n_
    ri, rj = rho(si)*2*n_, rho(sj)*2*n_
    rowsD.append(dict(n=n_, reps=R_, IID_median=np.median(ri), IID_p95=np.quantile(ri, .95), IID_median_over_logn=np.median(ri)/np.log(n_), jitter_median=np.median(rj), jitter_max=rj.max()))
TD = pd.DataFrame(rowsD)
print("Table D — fill distance relative to the optimum 1/(2n)"); print(TD.round(3).to_string(index=False))
TDn = pd.DataFrame([dict(target=t_, midpoint_n=math.ceil(L/(2*(t_ - eps)) - 1e-9), jitter_n_guaranteed=math.ceil(L/(t_ - eps) - 1e-9)) for t_ in [.25, .10, .05, .03]])
print("\nn needed for a guaranteed bound (midpoint: ρ = 1/(2n); jitter: ρ ≤ 1/n)"); print(TDn.to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(summB.round(4).to_string()); print(); print(summC.round(4).to_string()); print(); print(TD.round(3).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for label, s_ in sites.items(): ax[0].plot(x, eps + L*np.min(abs(x[:, None] - s_), axis=1), label=label); ax[0].scatter(s_, np.full(8, eps), s=13)
ax[0].set(xlabel="location", ylabel="extremal hidden amplitude", title="Sharp envelopes, n = 8"); ax[0].legend(fontsize=7)
a_ = np.array(rows)
for j_, lb_ in [(1, "optimal midpoint"), (2, "IID median"), (3, "IID 95th percentile")]: ax[1].plot(a_[:, 0], a_[:, j_], "-o", label=lb_)
ax[1].axhline(.10, ls="--", color="k", label="tolerance"); ax[1].set(xscale="log", xlabel="budget n", ylabel="sharp bound", title="Random designs"); ax[1].legend(fontsize=7)
xx_ = np.sort(np.append(x, mid))
for M_ in [1, 10, 100]: ax[2].plot(xx_, bump(xx_, M_), label=f"M = {M_}")
ax[2].scatter(s, np.zeros(len(s)), color="k"); ax[2].set(yscale="symlog", xlabel="location", ylabel="hidden amplitude", title="Smoothness without a cap"); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-042 as originally executed"); savefig("MCI-042_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Using the observed values (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].plot(summB.index, summB.crude_excess, "o-", color="#8172B3", label="crude: max|y| + ε + Lρ"); ax[0].plot(summB.index, summB.exact_excess, "s-", color="#55A868", label="exact envelope bound")
ax[0].plot(summB.index, summB.recovery_radius, "^:", color="#4C72B0", label="optimal-recovery radius"); ax[0].set(xscale="log", yscale="log", xlabel="n (midpoint design)", ylabel="median excess over true amplitude", title="Excess of the certified bound"); ax[0].legend(fontsize=8)
for n_, c_ in zip([8, 64], ["#DD8452", "#4C72B0"]): ax[1].hist(TB[TB.n == n_].excess_ratio, bins=40, alpha=.6, color=c_, label=f"n = {n_}")
ax[1].set(xlabel="exact excess / crude excess", ylabel="functions", title="Ratio per function (≤ 1 always)"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — The observed values tighten the certified bound"); savefig("MCI-042_fig2_data")
'''),
interp("F2", I),
M("### Figure 3 — Adaptive vs fixed design (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].plot(summC.index, summC.midpoint_excess_median, "o-", color="#4C72B0", label="midpoint design"); ax[0].plot(summC.index, summC.adaptive_excess_median, "s-", color="#C44E52", label="adaptive (Shubert-type)")
ax[0].set(xscale="log", yscale="log", xlabel="queries n", ylabel="median excess over true amplitude", title="Typical functions (500)"); ax[0].legend(fontsize=8)
nn_ = np.arange(2, 33); ax[1].plot(nn_, [zero[k_][0] for k_ in nn_], "s-", ms=3, color="#C44E52", label="adaptive"); ax[1].plot(nn_, eps + L/(2*nn_), "o-", ms=3, color="#4C72B0", label="midpoint (optimal)")
ax[1].set(xlabel="queries n", ylabel="certified bound", yscale="log", title="Zero data (worst case)"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — Adaptivity helps on typical functions, not on the worst case"); savefig("MCI-042_fig3_adaptive")
'''),
interp("F3", I),
M("### Figure 4 — Random designs (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(TD.n, TD.IID_median, "o-", color="#C44E52", label="IID, median ρ·2n"); ax.fill_between(TD.n, TD.IID_median, TD.IID_p95, color="#C44E52", alpha=.15, label="IID, median to 95th percentile")
ax.plot(TD.n, np.log(TD.n), "k:", label="log n"); ax.plot(TD.n, TD.jitter_median, "s-", color="#55A868", label="jittered, median"); ax.plot(TD.n, TD.jitter_max, "^--", color="#55A868", label="jittered, maximum")
ax.axhline(2, color="#55A868", lw=.6); ax.axhline(1, color="#4C72B0", lw=.8, label="optimum (midpoint)"); ax.set(xscale="log", xlabel="n", ylabel="fill distance / optimum"); ax.legend(fontsize=8)
fig.suptitle("Fig. 4 — Random designs lose a log n factor; jitter loses at most 2"); savefig("MCI-042_fig4_random")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples hold: the clustered design (bound 1.22) and the smooth bump of arbitrary height. Added: (i) a floating-point error in the original's minimum budget; (ii) an adaptive rule that is worse than the fixed design on the worst-case path; (iii) a crude bound that can exceed the exact one several-fold."),
C(r'''
print("(i)  target 0.03: original prints n = 101; exact minimum is 100 (bound 0.02 + 2/200 = 0.03 meets the target)")
print("(ii) zero data, n = 2: adaptive bound", round(zero[2][0], 4), "vs midpoint", eps + L/4)
w_ = TB.loc[TB.excess_ratio.idxmin()]; print("(iii) most favourable case: n =", int(w_.n), "true", round(w_.true, 4), "exact", round(w_.exact, 4), "crude", round(w_.crude, 4))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A correct, sharp Lipschitz bound with an explicit extremiser.
- Exact one-dimensional fill distances (computed from gaps, not from grid sampling).
- An explicit statement that the certificate is conditional.
- A valid smooth-bump counterexample showing that smoothness alone is not enough.

**Findings.**
1. *Floating-point error:* for target 0.03 the original computes n = 101 because 0.03 − 0.02 is not exact in binary. The exact minimum is 100.
2. *The data are not used.* The exact envelope bound is never larger than the original's and is much tighter when residuals vary (Part B).
3. *Adaptivity is not free.* It tightens the bound on typical functions but not in the worst case (Part C).
4. *The IID gap is the classical log n maximal-spacing effect.* Jittering removes it (Part D).
5. *Text-only audit statement* about MCI-041. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same L, ε and designs) |
| No oracle in selection | The adaptive rule uses only observed values; the true amplitude is used for evaluation only |
| Standard baseline | Midpoint (optimal nonadaptive) design; crude bound; IID and jittered designs |
| Misses and false discoveries | Validity: number of exact bounds below the true amplitude (must be 0); excess over truth |
| Uncertainty, seeds, saved figures | Medians over 500–4000 replications; seeds 42, 4211, 4221, 4231 |

**Limitations.**
- One dimension; L and ε assumed known and valid.
- The random trigonometric family is one choice of "typical" function.
- The adaptive rule's advantage is family-dependent; the worst-case statement is exact.
- Floating-point evaluation (no interval arithmetic).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Devroye, L. (1981). Laws of the iterated logarithm for order statistics of uniform spacings. *The Annals of Probability, 9*(5), 860–867. https://doi.org/10.1214/aop/1176994313
- McShane, E. J. (1934). Extension of range of functions. *Bulletin of the American Mathematical Society, 40*(12), 837–842. https://doi.org/10.1090/S0002-9904-1934-05978-0
- Micchelli, C. A., & Rivlin, T. J. Optimal recovery — cited through MCI-048's screened list (Micchelli, Rivlin & Winograd, 1976); not re-verified here.
- Novak, E., & Woźniakowski, H. (2008). *Tractability of multivariate problems, Volume I: Linear information.* European Mathematical Society (adaption gains at most a factor 2 for linear problems on convex symmetric classes).
- Shubert, B. O. (1972). A sequential method seeking the global maximum of a function. *SIAM Journal on Numerical Analysis, 9*(3), 379–388. https://doi.org/10.1137/0709036

**MCI records.** Audit: `quarantine/MCI-042/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-021 and MCI-038 (coverage designs), MCI-043 (higher dimensions), MCI-044 (unknown regularity), MCI-045 (farthest-point designs).
"""),
]
