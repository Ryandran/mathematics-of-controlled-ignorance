from common import *

def cells(I):
    return [
identity("MCI-049", "Unified Mathematical Framework", "MCI-049_Unified_Mathematical_Framework.ipynb",
         "Can detection, amplitude certification and cost be coupled on the same observations in one constrained design problem, and how robust is the resulting certificate to its declared assumptions?",
         {"pillar": "I–II — Quantifying and reducing ignorance (coupled framework)",
          "provenance": "Stage 49 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-049 couples three guarantees on the *same* observations: n midpoint sites on [0, 1], each measured m times with Gaussian noise of known σ = 0.1, for a residual with known Lipschitz cap L = 2.
- **Detection:** alarm if $T = \max_i|\bar Y_i| > q_\alpha s$, where $s = \sigma/\sqrt m$ and $q_t$ is the exact quantile of the maximum of n independent |N(0, 1)|.
- **Amplitude certificate:** $U = T + q_\gamma s + L/(2n)$, valid with probability ≥ 1 − γ.
- **Miss bound:** an explicit Gaussian bound for alternatives with $\|h\| \ge \tau$.

**Results.**
- Enumerating (n, m) ≤ 100 with target τ = 0.30 and α = γ = 0.05, δ = 0.10, the cheapest joint design is **n = 8, m = 10 (80 observations)**. Detection alone would need only 44.
- A stress test confirms false alarm ≈ 5%, no undercoverage in scope, failure for a narrow out-of-scope tent (L = 20: undercoverage 96%), and conservatism under shared noise.

**Open points.** The framework assumes σ and L are known exactly. A realistic certificate must survive estimated σ, misspecified σ and a wrong L.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Estimated σ.* Plugging the pooled replicate estimate $\hat\sigma$ into the Gaussian quantiles inflates false alarm (and possibly undercoverage) when m is small (m = 2, 3). A studentised maximum-modulus quantile (pivotal, calibrated by simulation) restores nominal levels at every m. | Test |
| **H2** | *Misspecified σ.* If the true noise exceeds the declared σ by a factor κ, false alarm grows rapidly (beyond 2× nominal at κ = 1.25). If σ is overstated, the certificate becomes conservative. The studentised version is immune. | Test |
| **H3** | *Misspecified L.* If the true Lipschitz constant is κL, the amplitude certificate can fail with probability near 1 for κ ≥ 2. Its violation is bounded deterministically by $(\kappa - 1)L\rho$, so the certificate degrades gracefully *in magnitude* while its *coverage probability* collapses. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
$q_t = \Phi^{-1}\big((1 + (1-t)^{1/n})/2\big)$ gives $P(\max_i|Z_i| \le q_t) = 1 - t$. The amplitude certificate follows from the triangle inequality and MCI-042. The miss bound follows from monotonicity of $P(|N(\mu, 1)| \le q)$ in |μ| and from independence across sites.

### 2.2 Studentised version (H1–H2)
With m ≥ 2 replicates, the pooled variance $\hat\sigma^2$ has $n(m-1)$ degrees of freedom and is independent of the site means. The statistic $\max_i|\bar Y_i - h(x_i)|/(\hat\sigma/\sqrt m)$ is pivotal: its law depends only on (n, m), not on σ or h. Its quantiles $\tilde q_t(n, m)$ are computed by simulation; this is the *studentised maximum modulus*. The rules become:
- *Alarm:* $T > \tilde q_\alpha\,\hat\sigma/\sqrt m$.
- *Certificate:* $U = T + \tilde q_\gamma\,\hat\sigma/\sqrt m + L/(2n)$.

Both are exact for any σ, up to Monte Carlo error in $\tilde q$.

### 2.3 Lipschitz misspecification (H3)
If $\mathrm{Lip}(h) = L' > L$, then $\|h\| \le \max_i|h(x_i)| + L'\rho$, so the certificate's deficit is at most $(L' - L)\rho$ plus the noise term. Its coverage probability, however, can drop to 0 for a function that reaches its maximum between sites.

*Status: §2.1 established; §2.2 standard (studentisation); §2.3 elementary.*
"""),
M("## 3. Conceptual illustration\nLeft: the declared-σ certificate uses a fixed quantile, the studentised one rescales by the observed noise. Right: a steeper-than-declared tent between two sites — the certificate's shortfall is at most (L′ − L)·ρ."),
C(SETUP),
C(r'''
import scipy, json
from scipy.stats import norm, chi2
print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8)); zz = np.linspace(0, 5, 300)
for n0, c_ in [(8, "#4C72B0")]:
    ax[0].plot(zz, (2*norm.cdf(zz) - 1)**n0, color=c_, label="max of 8 |N(0,1)| (known σ)")
    rng0 = np.random.default_rng(0); Zs = np.abs(rng0.normal(size=(100000, 8))).max(1)/np.sqrt(rng0.chisquare(8, 100000)/8); ax[0].plot(np.sort(Zs), np.linspace(0, 1, 100000), color="#DD8452", label="studentised, m = 2 (df = 8)")
ax[0].axhline(.95, color="k", lw=.6); ax[0].set(xlabel="quantile", ylabel="CDF", xlim=(0, 6), title="Heavier tail when σ is estimated"); ax[0].legend(fontsize=8)
xx = np.linspace(0, 1, 1001); s0 = (np.arange(8) + .5)/8; ax[1].plot(xx, np.maximum(.3 - 4*np.abs(xx - .5), 0), "k-", label="true tent, slope L′ = 4"); ax[1].plot(s0, np.maximum(.3 - 4*np.abs(s0 - .5), 0), "o", color="#C44E52", label="site values")
ax[1].axhline(.3, color="grey", ls=":"); ax[1].set(xlabel="x", title="Declared L = 2 underestimates the peak"); ax[1].legend(fontsize=8); savefig("MCI-049_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-049 experiment (H0)
Code copied from the original (seed 49), with plot commands moved to Figure 1.
"""),
C(r'''
L,sigma,tau,alpha,gamma,delta=2.,.1,.30,.05,.05,.10
N,M=np.meshgrid(np.arange(1,101),np.arange(1,101),indexing='ij')
s=sigma/np.sqrt(M); rho=1/(2*N)
q=lambda t,n: norm.ppf((1+(1-t)**(1/n))/2)
qa=q(alpha,N); qg=q(gamma,N); a=np.maximum(tau-L*rho,0)
U0=(qa+qg)*s+L*rho
R=(norm.cdf(qa-a/s)-norm.cdf(-qa-a/s))*(1-alpha)**((N-1)/N)
C_=N*M
joint=(U0<=tau)&(R<=delta); risk=(R<=delta)
def pick(mask):
 idx=np.argmin(np.where(mask,C_,np.inf)); i,j=np.unravel_index(idx,C_.shape)
 return dict(n=int(N[i,j]),m=int(M[i,j]),cost=int(C_[i,j]),U0=float(U0[i,j]),R=float(R[i,j]))
best=pick(joint); riskbest=pick(risk)
print('joint',best,'risk only',riskbest,'feasible',int(joint.sum()))
for B in [32,64,128,256,512]:
 mask=C_<=B; idx=np.argmin(np.where(mask,U0,np.inf)); i,j=np.unravel_index(idx,C_.shape)
 print('budget',B,'min U0',float(U0[i,j]),'n,m',int(N[i,j]),int(M[i,j]),'joint feasible',bool(np.any(mask&joint)))
rng=np.random.default_rng(49); n,m=best['n'],best['m']; x=(np.arange(n)+.5)/n; se=sigma/np.sqrt(m); Q=q(alpha,n); G=q(gamma,n); draws=30000
Z=rng.normal(size=(draws,n)); shared=Z[:,:1]
scenarios=[('null',np.zeros(n),0,Z),('constant',np.full(n,tau),tau,Z),('left tent',np.maximum(tau-L*x,0),tau,Z),('right tent',np.maximum(tau-L*(1-x),0),tau,Z),('center tent',np.maximum(tau-L*np.abs(x-.5),0),tau,Z),('narrow OOD',np.maximum(tau-20*np.abs(x-1/n),0),tau,Z),('shared null',np.zeros(n),0,shared),('shared constant',np.full(n,tau),tau,shared)]
results=[]
for label,h,amp,z in scenarios:
 T=np.max(np.abs(h+se*z),axis=1); alarm=T>Q*se; U=T+G*se+L/(2*n)
 row=(label,float(alarm.mean()),float((U<amp).mean()),float((~alarm & (U<=tau)).mean()))
 results.append(row); print(row)
'''),
M(r"""
### 4.2 Shared simulator
For a design (n, m), a true site-mean vector h(x), true noise SD σ_true and a declared σ, `simulate` draws raw replicates and returns three quantities:
- the false-alarm or detection indicator;
- the certificate U;
- its coverage of the true amplitude.

It does this under three rules:
1. **declared** — the original, with known σ;
2. **plug-in** — Gaussian quantiles with the pooled $\hat\sigma$;
3. **studentised** — simulated quantiles of the pivot.

The studentised quantiles use 400,000 pivot draws per (n, m), with seed 4900.
"""),
C(r'''
def stud_q(n_, m_, t_, R_=400000, seed=4900):
    r_ = np.random.default_rng(seed + 1000*n_ + m_); Zs = np.abs(r_.normal(size=(R_, n_))).max(1); S_ = np.sqrt(r_.chisquare(n_*(m_ - 1), R_)/(n_*(m_ - 1)))
    return float(np.quantile(Zs/S_, 1 - t_))
def simulate(n_, m_, hvals, amp, sig_true, sig_decl=sigma, Lc=L, reps=20000, seed=0):
    r_ = np.random.default_rng(seed); Y = hvals[None, :, None] + sig_true*r_.normal(size=(reps, n_, m_)); Yb = Y.mean(2); T_ = np.abs(Yb).max(1)
    sh = np.sqrt(((Y - Yb[:, :, None])**2).sum((1, 2))/(n_*(m_ - 1))) if m_ > 1 else np.full(reps, np.nan)
    out = {}
    for rule in ["declared", "plug-in", "studentised"]:
        if rule == "declared": se_, qa_, qg_ = sig_decl/np.sqrt(m_), q(alpha, n_), q(gamma, n_)
        elif rule == "plug-in": se_, qa_, qg_ = sh/np.sqrt(m_), q(alpha, n_), q(gamma, n_)
        else: se_, qa_, qg_ = sh/np.sqrt(m_), stud_q(n_, m_, alpha), stud_q(n_, m_, gamma)
        alarm = T_ > qa_*se_; U_ = T_ + qg_*se_ + Lc/(2*n_); out[rule] = dict(alarm=alarm.mean(), undercover=(U_ < amp).mean(), U_median=np.median(U_))
    return out
print("studentised quantiles q̃_0.05(n=8, m): ", {m_: round(stud_q(8, m_, .05), 3) for m_ in [2, 3, 5, 10]}, "| Gaussian q_0.05(8) =", round(float(q(.05, 8)), 3))
'''),
M(r"""
### 4.3 Part B — estimated σ (H1)
n = 8 midpoint sites; m ∈ {2, 3, 5, 10} replicates; true σ = 0.1. Two truths:
- the null (h = 0), which gives false alarm and the certificate's size;
- the original's centre tent, which gives undercoverage of amplitude 0.3. Coverage of a zero amplitude is trivial, so it is not reported.

20,000 replications per cell (seed 4911). SE ≈ 0.15 pp at 5%.
"""),
C(r'''
xs8 = (np.arange(8) + .5)/8; tent = np.maximum(tau - L*np.abs(xs8 - .5), 0); rowsB = []
for m_ in [2, 3, 5, 10]:
    o0 = simulate(8, m_, np.zeros(8), 0., sigma, seed=4911 + m_); o1 = simulate(8, m_, tent, tau, sigma, seed=4921 + m_)
    for rule in ["declared", "plug-in", "studentised"]: rowsB.append(dict(m=m_, rule=rule, false_alarm=o0[rule]["alarm"], undercover_tent=o1[rule]["undercover"], U_median_null=o0[rule]["U_median"]))
TB = pd.DataFrame(rowsB)
print("Table B — n = 8, true σ = declared σ = 0.1; nominal α = γ = 0.05"); print(TB.round(4).to_string(index=False))
'''),
M(r"""
### 4.4 Part C — misspecified σ (H2)
Design n = 8, m = 10 (the original's joint optimum). True σ = κ · 0.1 with κ ∈ {0.5, 0.8, 1, 1.25, 1.5, 2}; declared σ = 0.1. Null truth, 20,000 replications per κ (seed 4931). Reported: false alarm and the median certificate under the declared and studentised rules.
"""),
C(r'''
rowsC = []
for kap in [.5, .8, 1., 1.25, 1.5, 2.]:
    o = simulate(8, 10, np.zeros(8), 0., kap*sigma, seed=4931 + int(100*kap))
    for rule in ["declared", "studentised"]: rowsC.append(dict(kappa=kap, rule=rule, false_alarm=o[rule]["alarm"], U_median=o[rule]["U_median"]))
TC = pd.DataFrame(rowsC)
print("Table C — false alarm under σ_true = κ·σ_declared (n = 8, m = 10, null)"); print(TC.pivot(index="kappa", columns="rule", values=["false_alarm", "U_median"]).round(4).to_string())
'''),
M(r"""
### 4.5 Part D — misspecified L (H3)
Design n = 8, m = 10, known σ. Truth: a tent of height 0.3 and slope L′ = κ · 2 centred at x = 0.5, the midpoint between two sites, so the peak is never sampled. κ ∈ {1, 1.25, 1.5, 2, 3, 4}. The certificate uses the declared L = 2. Reported:
- undercoverage;
- the median shortfall max(0, 0.3 − U);
- the deterministic bound (L′ − L)·ρ on the shortfall.

20,000 replications per κ (seed 4941).
"""),
C(r'''
rowsD = []
for kap in [1., 1.25, 1.5, 2., 3., 4.]:
    hv = np.maximum(tau - kap*L*np.abs(xs8 - .5), 0); r_ = np.random.default_rng(4941 + int(100*kap)); Yb = hv[None, :] + (sigma/np.sqrt(10))*r_.normal(size=(20000, 8))
    U_ = np.abs(Yb).max(1) + q(gamma, 8)*sigma/np.sqrt(10) + L/16; short = np.maximum(tau - U_, 0)
    rowsD.append(dict(kappa=kap, L_true=kap*L, undercover=(U_ < tau).mean(), shortfall_median=np.median(short), shortfall_max=short.max(), shortfall_bound=(kap - 1)*L/16))
TD = pd.DataFrame(rowsD)
print("Table D — certificate with declared L = 2 when the true slope is κ·2 (peak between sites)"); print(TD.round(4).to_string(index=False))
print("shortfall within (κ−1)Lρ + noise term in every replicate:", bool((TD.shortfall_max <= TD.shortfall_bound + 1e-12).all()))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(TB.round(4).to_string(index=False)); print(); print(TD.round(4).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(15, 3.9))
ax[0].scatter(C_.ravel(), U0.ravel(), s=3, alpha=.12); ax[0].axhline(tau, ls="--", color="k"); ax[0].scatter(best["cost"], best["U0"], s=60, color="#C44E52", label="joint optimum (8 × 10)"); ax[0].set(xscale="log", ylim=(0, 1), xlabel="observations n·m", ylabel="no-alarm amplitude bound U₀", title="Design enumeration"); ax[0].legend(fontsize=8)
xx_ = np.arange(len(results)); ax[1].bar(xx_ - .18, [1 - r_[1] for r_ in results], .36, label="no alarm"); ax[1].bar(xx_ + .18, [r_[2] for r_ in results], .36, label="amplitude undercoverage")
ax[1].set_xticks(xx_, [r_[0] for r_ in results], rotation=30, ha="right", fontsize=8); ax[1].legend(fontsize=8); ax[1].set(title="Stress test (30,000 draws)")
fig.suptitle("Fig. 1 — MCI-049 as originally executed"); savefig("MCI-049_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Estimated σ (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for rule, c_, mk in [("declared", "#4C72B0", "o"), ("plug-in", "#C44E52", "s"), ("studentised", "#55A868", "^")]:
    t_ = TB[TB.rule == rule]; ax[0].plot(t_.m, 100*t_.false_alarm, mk + "-", color=c_, label=rule); ax[1].plot(t_.m, t_.U_median_null, mk + "-", color=c_, label=rule)
ax[0].axhline(5, color="k", ls="--", lw=.8); ax[0].set(xlabel="replicates per site m", ylabel="%", title="false alarm (null)"); ax[0].legend(fontsize=8)
ax[1].set(xlabel="replicates per site m", ylabel="median certificate U (null)", title="Price of studentisation"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — Studentisation restores nominal levels when σ is estimated"); savefig("MCI-049_fig2_sigmahat")
'''),
interp("F2", I),
M("### Figure 3 — Misspecified σ (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4))
for rule, c_ in [("declared", "#4C72B0"), ("studentised", "#55A868")]: t_ = TC[TC.rule == rule]; ax.plot(t_.kappa, 100*t_.false_alarm, "o-", color=c_, label=rule)
ax.axhline(5, color="k", ls="--", lw=.8); ax.set(xlabel="κ = σ_true / σ_declared", ylabel="false alarm (%)", yscale="log"); ax.legend(fontsize=8)
fig.suptitle("Fig. 3 — A declared σ that is too small inflates false alarms"); savefig("MCI-049_fig3_sigma")
'''),
interp("F3", I),
M("### Figure 4 — Misspecified L (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].plot(TD.L_true, TD.undercover, "o-", color="#C44E52"); ax[0].axhline(.05, color="k", ls="--", lw=.8); ax[0].set(xlabel="true Lipschitz constant (declared 2)", ylabel="undercoverage probability", title="Coverage collapses")
ax[1].plot(TD.L_true, TD.shortfall_median, "o-", color="#DD8452", label="median shortfall"); ax[1].plot(TD.L_true, TD.shortfall_max, "s:", color="#DD8452", label="max shortfall"); ax[1].plot(TD.L_true, TD.shortfall_bound, "k--", label="(L′ − L)·ρ")
ax[1].set(xlabel="true Lipschitz constant", ylabel="0.3 − U (when positive)", title="Magnitude stays bounded"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — Wrong regularity: probability fails, magnitude degrades gracefully"); savefig("MCI-049_fig4_L")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's narrow out-of-scope tent (undercoverage 96%) holds. Added: (i) a plug-in-σ certificate with inflated false alarm at m = 2; (ii) a declared σ only 25% too small that doubles the false-alarm rate."),
C(r'''
t_ = TB[(TB.m == 2) & (TB.rule == "plug-in")].iloc[0]; print("(i)  m = 2, plug-in σ̂: false alarm", round(t_.false_alarm, 4), "| tent undercoverage", round(t_.undercover_tent, 4))
t_ = TC[(TC.kappa == 1.25) & (TC.rule == "declared")].iloc[0]; print("(ii) κ = 1.25, declared σ: false alarm", round(t_.false_alarm, 4))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A genuinely coupled framework: the same observations serve detection, amplitude certification and cost.
- Exact max-quantiles and a valid miss bound.
- A stress test that includes out-of-scope cases.
- A careful distinction between confidence bounds and conditional coverage.

**Findings.**
1. *Known σ is a strong assumption.* A plug-in fails at small m; studentisation repairs it (Part B).
2. *Understating σ inflates false alarms quickly; overstating it wastes power* (Part C).
3. *A wrong L destroys coverage probability but bounds the error magnitude* (Part D).
4. *Text-only audit statement* about MCI-048. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same design 8 × 10) |
| No oracle in selection | Rules use declared or estimated quantities; truth for evaluation only |
| Standard baseline | Declared-σ rule (original) vs plug-in vs studentised |
| Misses and false discoveries | False alarm and undercoverage reported for every rule |
| Uncertainty, seeds, saved figures | 20,000 replications per cell; 400,000 pivot draws; seeds 49, 4900–4941 |

**Limitations.**
- Gaussian independent noise; midpoint designs only.
- The studentised quantile carries Monte Carlo error (≈ 0.005 in the quantile).
- L misspecification is tested with one adversarial tent.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Standard normal theory, Student-type studentisation and the studentised maximum modulus distribution (classical multiple-comparison theory); not re-verified here.
- McShane (1934) and MCI-042 for the Lipschitz step.

**MCI records.** Audit: `quarantine/MCI-049/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-041 (certificates), MCI-042–044 (regularity), MCI-047 (objective).
"""),
]
