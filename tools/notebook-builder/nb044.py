from common import *

def cells(I):
    return [
identity("MCI-044", "Unknown Regularity and the Fundamental Limits of Certification", "MCI-044_Unknown_Regularity_and_the_Fundamental_Limits_of_Certification.ipynb",
         "Can a finite set of point observations certify an upper bound on a hidden residual when its regularity is not known in advance?",
         {"pillar": "I — Quantifying ignorance (limits of data-only certification)",
          "provenance": "Stage 44 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-044 shows that without a known regularity bound, finitely many point values certify nothing.

**Results in the original.**
1. **Analytic impossibility.** $h_A = A\,p/\|p\|_\infty$, with $p = \prod_i (x - x_i)$, is analytic, vanishes at all sites and has any norm A. This holds for adaptive deterministic queries too.
2. **Empirical regularity is a lower bound.**
   - A plug-in certificate $\max|y| + \widehat L\rho$, with $\widehat L$ the largest sample secant, undercovers a triangular bump of height 1. Undercoverage reaches 88% for half-width 0.01 with 8 points and falls with n.
   - The oracle with the true L never undercovers.
3. **Randomised impossibility.** Translated smooth bumps of support width w force undercoverage of at least $1 - nw - \eta$ for any randomised policy.
4. **Restoration with bounded curvature.** $|h''| \le M$ gives $\epsilon + M\Delta^2/8$, sharp on a gap.
5. **Noise inflates secants.** Pure noise produces large maximal secants.

**Open points.**
- Can the plug-in certificate be rescued by a safety factor?
- Is the randomised lower bound $1 - nw$ attainable, or only a bound?
- What does the plug-in do in the realistic case of noisy data from a smooth function?

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *No safety factor rescues the plug-in.* For every inflation c, the certificate $\max|y| + c\widehat L\rho$ undercovers with probability at least the probability that no site lands in the bump's support. Undercoverage therefore converges to that miss probability, not to 0, as c → ∞. | Test |
| **H2** | *The randomised lower bound is attained.* For support width $w \le 1/n$, a randomly shifted n-point grid touches the support with probability exactly nw. Its worst-case miss probability is $1 - nw$, which is the original lower bound, so the bound is the exact minimax value for this class. IID sites miss with the larger probability $(1-w)^n$. | Test |
| **H3** | *Noise makes the plug-in unpredictable, not safe.* For a smooth function with known L observed with Gaussian noise, plug-in coverage is non-monotone in n. It undercovers at small n and becomes conservative by accident once noise dominates the secants. A known-L, known-σ bound covers at its nominal level for all n. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
- *Analytic impossibility:* polynomial annihilators (§1).
- *Secants:* for exact data, $\widehat L = \max_{i\neq j}|y_i - y_j|/|x_i - x_j| \le L_{true}$.
- *Randomised bound:* a translated bump of width w on the circle is touched by n queries with probability at most nw, by the union bound.
- *Curvature:* interpolation remainder $|h(x)| \le \epsilon + M(x-a)(b-x)/2$.

### 2.2 Why inflation cannot help (H1)
If no site lies in the support of the bump, then $y \equiv 0$ and $\widehat L = 0$. The certificate is then $\max|y| + c\cdot 0\cdot\rho = 0 < 1$ for every c. Hence
$$P(\text{undercover}) \ge P(\text{all sites outside the support}),$$
uniformly in c. For IID uniform sites and a support of length 2a inside [0, 1], this probability is $(1 - 2a)^n$.

### 2.3 Attainment of the randomised bound (H2)
On the circle, the grid $\{(u + i)/n\}$ with $u \sim U[0, 1)$ touches an arc of length $w \le 1/n$ in at most one point. Each grid point lands in the arc with probability w, so $P(\text{touch}) = nw$ exactly. The miss probability $1 - nw$ equals the lower bound of §2.1, so it is the minimax value. IID sites touch with probability $1 - (1 - w)^n < nw$.

### 2.4 Noisy plug-in (H3)
For $y_i = h(x_i) + \sigma Z_i$, the noisy secant between neighbours at distance Δ has a noise term of size about $\sigma\sqrt2/\Delta$. As n grows, Δ shrinks and the noise term dominates, so $\widehat L$ eventually exceeds $L_{true}$ by chance.

**Reference certificate.** With known L and σ:
$$U = \max|y| + q_\gamma\sigma + L\rho, \qquad \Phi(q_\gamma) = \tfrac12\big(1 + (1 - \gamma)^{1/n}\big).$$
Its coverage is at least 1 − γ (simultaneous Gaussian bound, as in MCI-049).

*Status: §2.1 established; §2.2–2.3 elementary, derived here; §2.4 standard.*
"""),
M("## 3. Conceptual illustration\nLeft: a missed narrow bump — every plug-in certificate, however inflated, reports 0. Right: the shifted grid touches an arc of width w ≤ 1/n with probability exactly nw."),
C(SETUP),
C(r'''
import scipy, json
from numpy.polynomial import Polynomial
from scipy.stats import beta, norm
print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8)); xx = np.linspace(0, 1, 2001); s0 = np.array([.05, .17, .29, .38, .52, .64, .79, .93]); c0, a0 = .43, .02
ax[0].plot(xx, np.maximum(1 - np.abs(xx - c0)/a0, 0), "k-", label="hidden bump (height 1)"); ax[0].plot(s0, np.zeros(8), "o", color="#C44E52", label="8 sites: all y = 0")
ax[0].axhline(0, color="#55A868", lw=3, alpha=.5, label="plug-in certificate (any c) = 0"); ax[0].set(xlabel="x", ylabel="h", title="Missed support: L̂ = 0, so c·L̂·ρ = 0"); ax[0].legend(fontsize=8)
th = np.linspace(0, 2*np.pi, 400); ax[1].plot(np.cos(th), np.sin(th), "k-", lw=.6); u0 = .07; g = 2*np.pi*((u0 + np.arange(8))/8); ax[1].plot(np.cos(g), np.sin(g), "o", color="#4C72B0", label="shifted 8-point grid")
ar = np.linspace(2*np.pi*.30, 2*np.pi*(.30 + .1), 50); ax[1].plot(np.cos(ar), np.sin(ar), color="#C44E52", lw=5, label="target arc, w = 0.1 ≤ 1/8"); ax[1].set(aspect="equal", xticks=[], yticks=[], title="P(touch) = n·w exactly"); ax[1].legend(fontsize=8, loc="lower left")
savefig("MCI-044_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-044 experiment (H0)
Code copied from the original (seed 44), with plot commands moved to Figure 1.
"""),
C(r'''
sites=np.linspace(0,1,9); p=Polynomial.fromroots(sites)
crit=p.deriv().roots(); crit=crit[np.isreal(crit)].real; crit=crit[(crit>=0)&(crit<=1)]
def factored(x): return np.prod(np.asarray(x)[...,None]-sites,axis=-1)
scale=np.max(np.abs(factored(np.r_[0,crit,1])))
x=np.linspace(0,1,4001)
for A in [1,10,100]:
    print('A',A,'observed max',np.max(np.abs(A*factored(sites)/scale)),'critical-point max',np.max(np.abs(A*factored(np.r_[0,crit,1])/scale)))
rng=np.random.default_rng(44); N=5000
rows=[]
for a in [.01,.05,.15]:
    for n in [8,32,128,512]:
        s=np.sort(rng.random((N,n)),axis=1); c=rng.uniform(a,1-a,(N,1)); y=np.maximum(1-np.abs(s-c)/a,0)
        rho=np.maximum.reduce([s[:,0],1-s[:,-1],np.diff(s,axis=1).max(axis=1)/2])
        est=(np.abs(np.diff(y,axis=1))/np.diff(s,axis=1)).max(axis=1)
        naive=y.max(axis=1)+est*rho; oracle=y.max(axis=1)+rho/a
        row=(a,n,np.mean(y.max(axis=1)==0),np.mean(naive<1-1e-10),np.mean(oracle<1-1e-10),np.median(est*a)); rows.append(row); print(row)
        assert np.all(oracle>=1-1e-10)
eps=.02; L=2; M=8
for n in [5,9,17,33,65]:
    delta=1/(n-1); xg=np.linspace(0,delta,1001); h=eps+M*xg*(delta-xg)/2
    print('n',n,'L bound',eps+L*delta/2,'curvature bound',eps+M*delta**2/8,'gap extremal',h.max())
for n in [8,32,128]:
    y=rng.normal(0,.01,(5000,n)); sec=np.max(np.abs(np.diff(y,axis=1)),axis=1)*(n-1); print('noise-only n',n,'median max secant',np.median(sec))
'''),
M(r"""
### 4.2 Part B — inflating the plug-in (H1)
Same model as the original (triangular bump of height 1, half-width a, centre uniform in [a, 1 − a], IID sites, exact data). Seed 4411, 5000 trials per (a, n). Certificates $\max|y| + c\widehat L\rho$ for c ∈ {1, 2, 5, 10, 100, 10⁶}. Reported: undercoverage for each c and the empirical probability that no site lies in the support. A check verifies that each undercovering trial with c = 10⁶ is a missed-support trial.
"""),
C(r'''
rngB = np.random.default_rng(4411); cs = [1, 2, 5, 10, 100, 1e6]; rowsB = []
for a_ in [.01, .05, .15]:
    for n_ in [8, 32, 128, 512]:
        s_ = np.sort(rngB.random((N, n_)), axis=1); c_ = rngB.uniform(a_, 1 - a_, (N, 1)); y_ = np.maximum(1 - np.abs(s_ - c_)/a_, 0)
        rh = np.maximum.reduce([s_[:, 0], 1 - s_[:, -1], np.diff(s_, axis=1).max(axis=1)/2]); est_ = (np.abs(np.diff(y_, axis=1))/np.diff(s_, axis=1)).max(axis=1)
        missed = (np.abs(s_ - c_) >= a_).all(1); row = dict(a=a_, n=n_, P_missed_support=missed.mean(), exact_missed=(1 - 2*a_)**n_)
        for cc in cs:
            under = (y_.max(1) + cc*est_*rh) < 1 - 1e-10; row[f"c={cc:g}"] = under.mean()
            if cc == 1e6: row["undercover_but_hit"] = int((under & ~missed).sum())
        rowsB.append(row)
TB = pd.DataFrame(rowsB)
print("Table B — undercoverage of max|y| + c·L̂·ρ (5000 trials each)"); print(TB.round(4).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — attaining the randomised lower bound (H2)
On the circle of circumference 1, arcs of width w ∈ {0.005, 0.01, 0.02, 0.05} and budgets n ∈ {4, 8, 16} with nw ≤ 1. Exact touch probabilities: nw for the shifted grid and $1 - (1 - w)^n$ for IID. Monte Carlo check: seed 4421, 200,000 random arc positions and design draws per case.
"""),
C(r'''
rngC = np.random.default_rng(4421); rowsC = []
for n_ in [4, 8, 16]:
    for w_ in [.005, .01, .02, .05]:
        if n_*w_ > 1: continue
        R_ = 200000; t0 = rngC.random(R_); u_ = rngC.random(R_)
        gpts = (u_[:, None] + np.arange(n_)/n_) % 1; ipts = rngC.random((R_, n_))
        hit_g = (((gpts - t0[:, None]) % 1) < w_).any(1).mean(); hit_i = (((ipts - t0[:, None]) % 1) < w_).any(1).mean()
        rowsC.append(dict(n=n_, w=w_, lower_bound_miss=1 - n_*w_, grid_miss_exact=1 - n_*w_, grid_miss_MC=1 - hit_g, IID_miss_exact=(1 - w_)**n_, IID_miss_MC=1 - hit_i))
TCt = pd.DataFrame(rowsC)
print("Table C — worst-case miss probability vs the randomised lower bound 1 − n·w (MC SE ≤ 0.0011)"); print(TCt.round(4).to_string(index=False))
'''),
M(r"""
### 4.4 Part D — noisy data and the plug-in (H3)
- *Function:* $h(x) = A\sin(2\pi k x)$ with A = 0.3 and k = 2, so $L_{true} = 2\pi k A = 3.77$ and $\|h\|_\infty = 0.3$.
- *Data:* noise σ ∈ {0.003, 0.01, 0.03}; IID sites, n ∈ {4, 8, 16, 32, 64, 128, 512}.
- *Runs:* 4000 trials per case (seed 4431).

Certificates:
1. **plug-in** $\max|y| + \widehat L\rho$;
2. **known-L, known-σ** $\max|y| + q_\gamma\sigma + L_{true}\rho$, with γ = 0.05.

Reported: coverage $P(U \ge 0.3)$ and the median U.
"""),
C(r'''
rngD = np.random.default_rng(4431); A_, k_ = .3, 2; Ltrue = 2*np.pi*k_*A_; rowsD = []
for sg in [.003, .01, .03]:
    for n_ in [4, 8, 16, 32, 64, 128, 512]:
        s_ = np.sort(rngD.random((4000, n_)), axis=1); y_ = A_*np.sin(2*np.pi*k_*s_) + sg*rngD.normal(size=s_.shape)
        rh = np.maximum.reduce([s_[:, 0], 1 - s_[:, -1], np.diff(s_, axis=1).max(axis=1)/2]); est_ = (np.abs(np.diff(y_, axis=1))/np.diff(s_, axis=1)).max(axis=1)
        Up = np.abs(y_).max(1) + est_*rh; qg = norm.ppf((1 + (1 - .05)**(1/n_))/2); Uk = np.abs(y_).max(1) + qg*sg + Ltrue*rh
        rowsD.append(dict(sigma=sg, n=n_, plugin_coverage=np.mean(Up >= A_), known_coverage=np.mean(Uk >= A_), median_Lhat_over_L=np.median(est_)/Ltrue, plugin_U_median=np.median(Up), known_U_median=np.median(Uk)))
TD = pd.DataFrame(rowsD)
print("Table D — coverage of the true amplitude 0.3 (4000 trials each)"); print(TD.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(TB[["a", "n", "P_missed_support", "c=1", "c=10", "c=1e+06", "undercover_but_hit"]].round(4).to_string(index=False)); print(); print(TCt.round(4).to_string(index=False)); print(); print(TD[TD.sigma == .01].round(4).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for A_p in [1, 10, 100]: ax[0].plot(x, A_p*factored(x)/scale, label=f"A = {A_p}")
ax[0].scatter(sites, np.zeros_like(sites), c="k", s=15); ax[0].set(yscale="symlog", xlabel="x", ylabel="h(x)", title="Analytic functions, identical samples"); ax[0].legend(fontsize=7)
for a_ in [.01, .05, .15]:
    t_ = np.array([r_ for r_ in rows if r_[0] == a_]); ax[1].plot(t_[:, 1], 100*t_[:, 3], marker="o", label=f"half-width = {a_}")
ax[1].set(xscale="log", xlabel="sample count", ylabel="naive undercoverage (%)", title="Plug-in regularity"); ax[1].legend(fontsize=7)
ns_ = np.arange(2, 129); ax[2].loglog(ns_, L/(2*(ns_ - 1)), label="Lipschitz excess"); ax[2].loglog(ns_, M/(8*(ns_ - 1)**2), label="curvature excess"); ax[2].set(xlabel="n incl. endpoints", ylabel="bound − ε", title="Restoring a guarantee"); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-044 as originally executed"); savefig("MCI-044_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — No safety factor rescues the plug-in (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for a_, c_ in zip([.01, .05], ["#C44E52", "#4C72B0"]):
    t_ = TB[TB.a == a_]
    for cc, ls_ in [(1, "-"), (10, "--"), (1e6, ":")]: ax[0].plot(t_.n, 100*t_[f"c={cc:g}"], ls_, marker="o", ms=3, color=c_, label=f"a = {a_}, c = {cc:g}")
    ax[0].plot(t_.n, 100*t_.exact_missed, "k_", ms=12)
ax[0].set(xscale="log", xlabel="n", ylabel="undercoverage (%)", title="Inflated plug-in (black: P(missed support))"); ax[0].legend(fontsize=7, ncol=2)
t_ = TB[(TB.a == .01) & (TB.n == 32)]; ax[1].bar(range(len(cs)), [100*t_[f"c={cc:g}"].iloc[0] for cc in cs], color="#DD8452"); ax[1].axhline(100*t_.P_missed_support.iloc[0], color="k", ls="--", label="P(no site in support)")
ax[1].set_xticks(range(len(cs)), [f"{cc:g}" for cc in cs]); ax[1].set(xlabel="inflation factor c", ylabel="undercoverage (%)", title="a = 0.01, n = 32"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — Undercoverage converges to the miss probability, not to zero"); savefig("MCI-044_fig2_inflation")
'''),
interp("F2", I),
M("### Figure 3 — The randomised lower bound is attained (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4))
for n_, c_ in zip([4, 8, 16], ["#4C72B0", "#55A868", "#C44E52"]):
    t_ = TCt[TCt.n == n_]; ax.plot(t_.w, t_.lower_bound_miss, "-", color=c_, label=f"n = {n_}: lower bound 1 − nw"); ax.plot(t_.w, t_.grid_miss_MC, "o", color=c_, label=f"n = {n_}: shifted grid (MC)"); ax.plot(t_.w, t_.IID_miss_exact, "^--", color=c_, alpha=.6, label=f"n = {n_}: IID")
ax.set(xlabel="support width w", ylabel="worst-case miss probability", title="Shifted grid attains 1 − nw; IID does not"); ax.legend(fontsize=7, ncol=3)
fig.suptitle("Fig. 3 — The randomised impossibility bound is the exact minimax value"); savefig("MCI-044_fig3_minimax")
'''),
interp("F3", I),
M("### Figure 4 — Noisy data (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for sg, c_ in zip([.003, .01, .03], ["#4C72B0", "#55A868", "#C44E52"]):
    t_ = TD[TD.sigma == sg]; ax[0].plot(t_.n, t_.plugin_U_median, "o-", color=c_, label=f"plug-in, σ = {sg}"); ax[0].plot(t_.n, t_.known_U_median, "s--", color=c_, alpha=.6, label=f"known L and σ, σ = {sg}")
    ax[1].plot(t_.n, t_.median_Lhat_over_L, "o-", color=c_, label=f"σ = {sg}")
ax[0].axhline(.3, color="k", lw=.8, label="true amplitude 0.3"); ax[0].set(xscale="log", yscale="log", xlabel="n", ylabel="median certified bound U", title="Certificate size (coverage ≈ 1 for both; Table D)"); ax[0].legend(fontsize=7)
ax[1].axhline(1, color="k", lw=.6); ax[1].set(xscale="log", yscale="log", xlabel="n", ylabel="median L̂ / L_true", title="Noisy secants overshoot as n grows"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — With noise the plug-in certificate grows with n; the declared one shrinks"); savefig("MCI-044_fig4_noise")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's constructions hold (polynomial annihilator; translated bumps; noise secants). Added: (i) a plug-in certificate inflated by 10⁶ that still undercovers in most trials; (ii) the shifted grid as an exact minimax design for the bump class."),
C(r'''
t_ = TB[(TB.a == .01) & (TB.n == 8)]; print("(i)  a = 0.01, n = 8: undercoverage with c = 1e6:", round(t_["c=1e+06"].iloc[0], 4), "| trials undercovering although a site hit the support:", int(t_.undercover_but_hit.iloc[0]))
t_ = TCt[(TCt.n == 16) & (TCt.w == .05)]; print("(ii) n = 16, w = 0.05: shifted-grid miss (MC)", round(t_.grid_miss_MC.iloc[0], 4), "= 1 − nw =", round(t_.lower_bound_miss.iloc[0], 4), "| IID", round(t_.IID_miss_exact.iloc[0], 4))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Correct impossibility results, separated cleanly into the deterministic analytic case and the randomised smooth case, with scope stated.
- A sharp curvature-based restoration.
- An honest statement that secants are lower bounds and that noise breaks even that.

**Findings.**
1. *Inflation does not rescue the plug-in.* Its failure set contains the missed-support event for every c.
2. *The randomised lower bound is exact.* A randomly shifted grid attains it.
3. *With noise the plug-in's coverage depends on n and σ in a non-monotone way.* It is safe at large n only because noise inflates the secants, which is an accident, not a guarantee.
4. *Text-only audit statement* about MCI-043. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same bump model in Part B) |
| No oracle in selection | Certificates use data only (plug-in) or declared assumptions (known L, σ); truth used for evaluation |
| Standard baseline | Oracle and known-L certificates; IID vs shifted grid |
| Misses and false discoveries | Undercoverage (certificate below the truth) counted in every part |
| Uncertainty, seeds, saved figures | 4000–200,000 trials per case; seeds 44, 4411, 4421, 4431 |

**Limitations.**
- Triangular and sinusoidal test functions; IID sites in Parts B and D.
- The known-L comparison assumes L and σ are correct.
- One-dimensional throughout.
"""),
interp("CONC", I),
M(r"""
## 10. References

- MCI-048's screened literature on optimal recovery and nonparametric confidence bounds (Micchelli, Rivlin & Winograd, 1976; Low, 1997) is the relevant prior art for the impossibility of data-only uniform bounds; not re-verified here.
- Standard results used: polynomial interpolation remainder; union bound; Gaussian maximum quantile.

**MCI records.** Audit: `quarantine/MCI-044/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-038 (shifted grids), MCI-040 (stratified safety), MCI-042 (known-L bounds), MCI-049 (Gaussian certificate).
"""),
]
