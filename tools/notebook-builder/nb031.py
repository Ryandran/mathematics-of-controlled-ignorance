from common import *

def cells(I):
    return [
identity("MCI-031", "Nonlinear Structural Fingerprint", "MCI-031_Nonlinear_Structural_Fingerprint.ipynb",
         "Can local equilibrium invariants identify nonlinear laws under coordinate changes, how should they be measured, and what can no local measurement reveal?",
         {"pillar": "I — Quantifying ignorance (local versus global structure)",
          "provenance": "Stage 31 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-031 extends MCI-030 to nonlinear laws. Under a time-preserving diffeomorphism $y = T(x)$, the Jacobian at an equilibrium transforms by similarity, so equilibrium eigenvalues (and stability type) are invariant. The original:
- classifies four 1-D cubic laws in random monotone coordinates from finite-difference slopes at **oracle-supplied** equilibria;
- derives the MSE-optimal finite-difference step for slope estimation in identity coordinates;
- gives a 2-D counterexample: two systems with the same equilibrium and Jacobian, one with two limit cycles.

Its own limitations are stated candidly (oracle locations, unequal budgets, identity-coordinate step rule). Three questions remain open:
- its accuracy falls to 0.75 at noise 0.2 with a fixed step h = 0.05, although its own step analysis gives an optimum near 0.17 (σ = 0.01) and larger for more noise;
- the equilibrium inventory is never discovered from data;
- the counterexample shows the Jacobian is insufficient, but not whether a *richer* local fingerprint (higher derivatives) would suffice.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *The step should serve the estimand.* The accuracy loss with noise is a step-size artefact: classification needs only the slope's sign pattern, so accuracy keeps rising with h far beyond the MSE-optimal step. For slope *estimation*, the MSE-optimal step depends on the unknown transform. | Test |
| **H2** | *The inventory can be discovered, but only inside the scanned domain.* Without the oracle, raw sign changes over-count equilibria under noise; light smoothing fixes this. A scan that does not cover all equilibria gives confident wrong classes, not abstentions. | Test |
| **H3** | *No local fingerprint of any finite order detects the limit cycles.* At a non-resonant hyperbolic equilibrium the two systems are locally smoothly conjugate (Sternberg, 1957); an explicit coordinate change makes their Taylor expansions agree to any chosen order. The cycles are detectable only by observations that reach them. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
If $G(T(x)) = DT(x)F(x)$ and $F(x_*) = 0$, then $J_G(T(x_*)) = DT(x_*)J_F(x_*)DT(x_*)^{-1}$: equilibrium eigenvalues are invariant. In 1-D, the slope $G'(y_*) = F'(x_*)$ itself is invariant. Templates: $F_0 = -x - x^3$ (slope −1), $F_1 = x + x^3$ (+1), $F_2 = x - x^3$ (−2, +1, −2), $F_3 = -x + x^3$ (+2, −1, +2).

### 2.2 Step size and estimand (H1)
A central difference with step $h$ has error $b(h) + \varepsilon$, with bias $b(h) = G'''(y_*)h^2/6 + O(h^4)$ and noise SD $\sigma/(\sqrt2 h)$. For **slope estimation** the MSE-optimal step balances the two; since $G'''$ depends on the unknown $T$, so does the optimum. For **classification among these templates**, only the sign pattern matters. The secant $[G(y_*+h) - G(y_*-h)]/2h$ keeps the sign of $G'(y_*)$ for all $h$ up to the neighbouring equilibria, while its noise falls as $1/h$. Larger steps are then better, well beyond the MSE optimum.

### 2.3 Inventory from data (H2)
Equilibria are estimated as sign changes of $G$ on a grid of $n$ = 64 noisy evaluations over $T([-\rho, \rho])$, with or without a moving-average smoother (window 7). The slope at each detected root is a local linear fit within ±0.25 (in $x$-units). Noise of SD σ near a simple root of slope $s$ creates spurious crossings within a band of width about $\sigma/|s|$. A scan over $\rho < 1$ cannot see the equilibria at $x = \pm 1$.

### 2.4 Local smooth conjugacy (H3)
In polar coordinates, system 0 is $\dot r = -r$ and system 1 is $\dot r = -r + 3r^3 - 2r^5$, both with $\dot\theta = 1$. The eigenvalues $-1 \pm i$ are non-resonant (no relation $\lambda_j = \sum_k m_k\lambda_k$ with $|m| \ge 2$ holds). By Sternberg's theorem (Sternberg, 1957) each system is therefore locally $C^\infty$-linearisable, so the two are locally smoothly conjugate: **no local invariant at the origin, of any order, can separate them**. Constructively, the radial change $R = r(1 + a r^2 + b r^4)$, $\Theta = \theta$ transforms system 0 into $\dot R = -R + c_3R^3 + c_5R^5 + \dots$; choosing $a, b$ makes $c_3 = 3$, $c_5 = -2$, matching system 1 to fifth order. The limit cycles at $r = 1/\sqrt2$ and $r = 1$ are global objects: a trajectory started at radius $r_0$ reveals them only if $r_0 > 1/\sqrt2$. For initial conditions uniform in a disc of radius $\rho$ the detection probability is $\max(0, 1 - 1/(2\rho^2))$.

*Status: §2.1 and §2.4 (Sternberg) are established results; the constructive order-matching and the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: two estimands for the same finite difference — the slope's MSE has an interior optimum, the sign error keeps falling with h. Right: the local region where any fingerprint is computed versus the global limit cycles."),
C(SETUP),
C(r'''
import sys, scipy
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from scipy.stats import norm
print(sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); hh = np.geomspace(.01, 1, 200); s0 = .2
ax[0].loglog(hh, hh**4 + s0**2/(2*hh**2), label="slope MSE (identity coords, F₀)"); ax[0].loglog(hh, norm.cdf(-1/(s0/(np.sqrt(2)*hh))), label="P(sign error) for slope ±1")
ax[0].axvline((s0**2/4)**(1/6), ls=":", color="grey"); ax[0].set_xlabel("finite-difference step h"); ax[0].set_title(f"Same data, two estimands (σ = {s0})"); ax[0].legend(fontsize=8)
th = np.linspace(0, 2*np.pi, 200)
for rr, st, lb in [(1/np.sqrt(2), ":", "unstable cycle r = 1/√2"), (1, "-", "stable cycle r = 1")]: ax[1].plot(rr*np.cos(th), rr*np.sin(th), st, color="#C44E52", label=lb)
ax[1].fill(.3*np.cos(th), .3*np.sin(th), color="#4C72B0", alpha=.3, label="local fingerprint region"); ax[1].plot(0, 0, "ko"); ax[1].set_aspect("equal"); ax[1].legend(fontsize=8, loc="upper right"); ax[1].set_title("System 1: structure the origin cannot see")
savefig("MCI-031_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-031 experiment (H0)
Code copied from the original (seed 31), with plot commands moved to Figure 1.
"""),
C(r'''
from itertools import product
rng=np.random.default_rng(31)
roots=[np.array([0.]),np.array([0.]),np.array([-1.,0.,1.]),np.array([-1.,0.,1.])]
lin=np.array([-1,1,1,-1]); cub=np.array([-1,1,-1,1]); names=['-x-x³','x+x³','x-x³','-x+x³']
slopes=[lin[i]+3*cub[i]*r*r for i,r in enumerate(roots)]
def T(x,u,v,q): return u+v*x+q*x**3
def G(y,i,u,v,q):
    x=(y-u)/v
    if q>0:
        bound=abs(x)+1
        x=brentq(lambda x:T(x,u,v,q)-y,-bound,bound,xtol=1e-14)
    return (v+3*q*x*x)*(lin[i]*x+cub[i]*x**3)
def estimate(i,u,v,q,h,noise):
    y=T(roots[i],u,v,q)
    return np.array([(G(t+h,i,u,v,q)-G(t-h,i,u,v,q)+e)/(2*h) for t,e in zip(y,noise)])
errs=[]
for i in range(4):
    for _ in range(100):
        u=rng.uniform(-2,2); v=rng.uniform(.5,2); q=rng.uniform(0,1)
        errs.append(np.max(np.abs(estimate(i,u,v,q,1e-4,np.zeros(len(roots[i])))-slopes[i])))
print('400 transform checks; max finite-difference error:',max(errs))
assert max(errs)<1e-6
levels=[0,.01,.05,.2]; results=[]; confusion=np.zeros((4,4,4),int)
for j,s in enumerate(levels):
    hits=np.zeros(3)
    for i in range(4):
        for _ in range(250):
            u=rng.uniform(-2,2); v=rng.uniform(.5,2); q=rng.uniform(0,1)
            est=estimate(i,u,v,q,.05,rng.normal(0,np.sqrt(2)*s,len(roots[i])))
            center=est[len(est)//2]
            central=int(np.argmin(abs(lin-center)))
            candidates=[k for k in range(4) if len(roots[k])==len(est)]
            count=candidates[0]
            full=min(candidates,key=lambda k:np.linalg.norm(est-slopes[k]))
            hits+=np.array([central,count,full])==i
            confusion[j,i,full]+=1
    results.append(hits/1000)
results=np.array(results)
print('noise | central | count | full')
for s,row in zip(levels,results): print(s,*row)
print('full confusion at highest noise:\n',confusion[-1])
h=np.geomspace(.005,.8,30); s=.01
z=rng.normal(size=20000)
emp=np.mean((-h[:,None]**2+s*z[None,:]/(np.sqrt(2)*h[:,None]))**2,axis=1)
exact=h**4+s*s/(2*h*h); opt=(s*s/4)**(1/6)
print('analytic optimal h',opt,'grid empirical optimum',h[np.argmin(emp)],'max relative discrepancy',np.max(abs(emp/exact-1)))
def field(t,X,j):
    r2=X@X; g=-1 if j==0 else -1+3*r2-2*r2*r2
    return g*X+np.array([-X[1],X[0]])
t=np.linspace(0,25,501); initial=[.4,.8,1.2]; radii={}
for j in range(2):
    finals=[]
    for r in initial:
        sol=solve_ivp(lambda t,X:field(t,X,j),(0,25),[r,0],t_eval=t,rtol=1e-10,atol=1e-12)
        rad=np.linalg.norm(sol.y,axis=0); finals.append(rad[-1]); radii[(j,r)]=rad
    print('system',j,'final radii',finals)
'''),
M(r"""
### 4.2 Part B — which step for which estimand? (H1)
Seed 3121. **B1 (classification):** the original task (four classes, random transforms, oracle equilibria, two evaluations per equilibrium) for σ ∈ {0.05, 0.2, 1}, h ∈ {0.02, 0.05, 0.1, 0.2, 0.5, 1, 2}, 200 trials per class. The original's step was h = 0.05. **B2 (estimation):** for class 0 at its equilibrium and σ = 0.2, the exact bias of the central difference is computed noise-free for 1000 random transforms; the MSE-optimal h for each transform is found on a grid and compared with the identity-coordinate rule $(\sigma^2/4)^{1/6}$ = 0.46.
"""),
C(r'''
rng = np.random.default_rng(3121); rowsB = []
for sigma in [.05, .2, 1.]:
    for hstep in [.02, .05, .1, .2, .5, 1., 2.]:
        for i in range(4):
            for _ in range(200):
                u = rng.uniform(-2, 2); v = rng.uniform(.5, 2); q = rng.uniform(0, 1)
                est = estimate(i, u, v, q, hstep, rng.normal(0, np.sqrt(2)*sigma, len(roots[i])))
                cand = [k for k in range(4) if len(roots[k]) == len(est)]
                rowsB.append(dict(sigma=sigma, h=hstep, cls=i, correct=int(min(cand, key=lambda k: np.linalg.norm(est - slopes[k])) == i)))
TB = pd.DataFrame(rowsB); accB = TB.pivot_table(index="h", columns="sigma", values="correct", aggfunc="mean")
print("Table B1 — classification accuracy by step h and noise σ (800 trials per cell)"); print(accB.round(3).to_string())
hgrid = np.geomspace(.02, 2, 120); s_ = .2; hopt = []; mse_at_rule = []; mse_at_opt = []
for _ in range(1000):
    u = rng.uniform(-2, 2); v = rng.uniform(.5, 2); q = rng.uniform(0, 1); y0 = T(0., u, v, q)
    bias = np.array([(G(y0 + hh_, 0, u, v, q) - G(y0 - hh_, 0, u, v, q))/(2*hh_) + 1 for hh_ in hgrid]); mse = bias**2 + s_**2/(2*hgrid**2)
    hopt.append(hgrid[np.argmin(mse)]); mse_at_opt.append(mse.min()); mse_at_rule.append(np.interp((s_**2/4)**(1/6), hgrid, mse))
hopt = np.array(hopt); ratio = np.array(mse_at_rule)/np.array(mse_at_opt)
print(f"\nB2 — class 0, σ = {s_}: identity-coordinate rule h = {(s_**2/4)**(1/6):.3f}")
print("MSE-optimal h across 1000 transforms: quantiles 5/25/50/75/95% =", np.round(np.quantile(hopt, [.05, .25, .5, .75, .95]), 3))
print("MSE(rule h)/MSE(optimal h): median", round(float(np.median(ratio)), 3), "| 95th percentile", round(float(np.quantile(ratio, .95)), 3), "| max", round(float(ratio.max()), 3))
'''),
M(r"""
### 4.3 Part C — discovering the equilibrium inventory (H2)
Seed 3122. No oracle: 64 noisy evaluations of $G$ on an even grid over $T([-\rho, \rho])$ (the domain is given in $x$-units, as the original requires "corresponding domains"). Scan half-width ρ ∈ {0.8, 1.2, 1.6}, σ ∈ {0.05, 0.2}, raw sign changes vs moving average (window 7), 150 trials per class. Classification uses the full template rule when 1 or 3 roots are found; any other count is "no decision" and is scored wrong. Note the budget: 64 evaluations here against 2–6 in the oracle method.
"""),
C(r'''
def smooth(g_, k_): return g_ if k_ <= 1 else np.convolve(np.pad(g_, (k_//2, k_//2), mode="edge"), np.ones(k_)/k_, mode="valid")
def find_roots(yg, gv):
    sc = np.where(np.sign(gv[:-1])*np.sign(gv[1:]) < 0)[0]
    return np.array([yg[k_] - gv[k_]*(yg[k_ + 1] - yg[k_])/(gv[k_ + 1] - gv[k_]) for k_ in sc])
def local_slope(yg, g_, y0, w_):
    m_ = np.abs(yg - y0) <= w_
    return np.polyfit(yg[m_] - y0, g_[m_], 1)[0] if m_.sum() >= 3 else np.nan
rng = np.random.default_rng(3122); rowsC = []
for rho in [.8, 1.2, 1.6]:
    for sigma in [.05, .2]:
        for k_ in [1, 7]:
            for i in range(4):
                for _ in range(150):
                    u = rng.uniform(-2, 2); v = rng.uniform(.5, 2); q = rng.uniform(0, 1)
                    yg = np.linspace(T(-rho, u, v, q), T(rho, u, v, q), 64); g_ = np.array([G(t_, i, u, v, q) for t_ in yg]) + rng.normal(0, sigma, 64)
                    rts = find_roots(yg, smooth(g_, k_)); pred = -1
                    if len(rts) in (1, 3):
                        w_ = .25*(yg[-1] - yg[0])/(2*rho); est = np.array([local_slope(yg, g_, y0, w_) for y0 in rts])
                        cand = [c for c in range(4) if len(roots[c]) == len(rts)]; pred = min(cand, key=lambda c: np.nansum((est - slopes[c])**2))
                    rowsC.append(dict(rho=rho, sigma=sigma, smoother="none" if k_ == 1 else "moving avg (7)", cls=i, n_roots=len(rts), count_ok=int(len(rts) == len(roots[i])), pred=pred, correct=int(pred == i), no_decision=int(pred == -1)))
TC = pd.DataFrame(rowsC)
summC = TC.groupby(["rho", "sigma", "smoother"]).agg(accuracy=("correct", "mean"), count_correct=("count_ok", "mean"), mean_roots=("n_roots", "mean"), no_decision=("no_decision", "mean"))
print("Table C1 — oracle-free inventory (600 trials per row)"); print(summC.round(3).to_string())
print("\nTable C2 — confusion (rows true, columns predicted; −1 = no decision) for ρ = 0.8, σ = 0.05, moving average")
print(pd.crosstab(TC[(TC.rho == .8) & (TC.sigma == .05) & (TC.smoother != "none")].cls, TC[(TC.rho == .8) & (TC.sigma == .05) & (TC.smoother != "none")].pred).to_string())
'''),
M(r"""
### 4.4 Part D — what no local fingerprint can see (H3)
Seed 3123. **D1:** solve for $a, b$ in $R = r(1 + ar^2 + br^4)$ so that system 0 in the new radial coordinate has the same Taylor coefficients as system 1 up to $R^5$ (symbolic series). **D2:** numerically, fit $\dot R/R$ as a polynomial in $R^2$ on $0 < R \le 0.25$ for system 1 and for transformed system 0 (exact field, no noise), and confirm the transformed system 0 has no periodic orbit within the range of the transform. **D3:** initial conditions uniform in a disc of radius ρ ∈ {0.5, 0.7, 0.75, 1, 1.5, 2}, 400 per ρ; a trajectory "reveals" a non-trivial attractor if it does not converge to the origin.
"""),
C(r'''
import sympy as sp
r_, a_, b_ = sp.symbols("r a b", real=True)
R_of_r = r_*(1 + a_*r_**2 + b_*r_**4); Rdot = sp.diff(R_of_r, r_)*(-r_)      # system 0: rdot = -r
Rs = sp.symbols("R", positive=True); r_ser = Rs                                   # invert R(r) as a series to order R^5
for _ in range(3): r_ser = sp.expand(Rs - (R_of_r.subs(r_, r_ser) - r_ser)); r_ser = sp.series(r_ser, Rs, 0, 6).removeO()
Rdot_R = sp.expand(sp.series(Rdot.subs(r_, r_ser), Rs, 0, 6).removeO())
c3, c5 = Rdot_R.coeff(Rs, 3), Rdot_R.coeff(Rs, 5); sol = sp.solve([sp.Eq(c3, 3), sp.Eq(c5, -2)], [a_, b_], dict=True)[0]
print(f"Transformed system 0: dR/dt = -R + ({sp.simplify(c3)})·R^3 + ({sp.simplify(c5)})·R^5 + O(R^7)")
print("Match to system 1 (-R + 3R^3 - 2R^5) requires a =", sol[a_], ", b =", sol[b_])
aN, bN = float(sol[a_]), float(sol[b_]); rr = np.linspace(1e-4, .6, 6000); dRdr = 1 + 3*aN*rr**2 + 5*bN*rr**4
r_max = rr[np.argmax(dRdr <= 0)] if (dRdr <= 0).any() else rr[-1]; print(f"R(r) is a diffeomorphism for r < {r_max:.3f} (dR/dr > 0)")
Rv = rr*(1 + aN*rr**2 + bN*rr**4); Rdot0 = dRdr*(-rr); keep = (rr < r_max) & (Rv <= .25) & (Rv > 0)
fitA = np.polyfit(Rv[keep]**2, Rdot0[keep]/Rv[keep], 4); Rg = np.linspace(1e-4, .25, 3000); fitB = np.polyfit(Rg**2, -1 + 3*Rg**2 - 2*Rg**4, 4)
print("Polynomial fit of (dR/dt)/R in R² on 0 < R ≤ 0.25, coefficients [R⁰, R², R⁴, R⁶]:")
print("  transformed system 0:", np.round(fitA[::-1][:4], 4)); print("  system 1            :", np.round(fitB[::-1][:4], 4))
print("Transformed system 0 radial rate (dR/dt)/R < 0 on its whole domain:", bool((Rdot0[rr < r_max]/Rv[rr < r_max] < 0).all()))
rng = np.random.default_rng(3123); rowsD = []
for rho in [.5, .7, .75, 1., 1.5, 2.]:
    r0 = rho*np.sqrt(rng.uniform(size=400)); hit = 0
    for r00 in r0:
        sol_ = solve_ivp(lambda t_, X: field(t_, X, 1), (0, 30), [r00, 0], rtol=1e-9, atol=1e-12); hit += np.linalg.norm(sol_.y[:, -1]) > .5
    rowsD.append(dict(rho=rho, detected=hit/400, theory=max(0, 1 - 1/(2*rho**2))))
TD3 = pd.DataFrame(rowsD); print("\nTable D3 — share of trajectories revealing the stable cycle (400 per ρ)"); print(TD3.round(3).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Part B (accuracy by step) and Part C:"),
C(r'''
print(accB.round(3).to_string()); print(); print(summC[["accuracy", "count_correct", "no_decision"]].round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for k_, lb in enumerate(["central slope", "equilibrium count", "full fingerprint"]): ax[0].plot(levels, results[:, k_], "o-", label=lb)
ax[0].set(xlabel="noise SD on vector field", ylabel="accuracy", ylim=(0, 1.05), title="Classification (h = 0.05, oracle equilibria)"); ax[0].legend(fontsize=8)
ax[1].loglog(h, exact, label="exact MSE"); ax[1].loglog(h, emp, "o", ms=3, label="Monte Carlo"); ax[1].axvline(opt, ls="--", color="grey", label="analytic optimum"); ax[1].set(xlabel="step h", ylabel="slope MSE", title="Step-size trade-off (σ = 0.01)"); ax[1].legend(fontsize=8)
for (j, r0), rad in radii.items(): ax[2].plot(t, rad, ls="-" if j == 1 else ":", label=f"system {j}, r(0) = {r0}")
ax[2].set(xlabel="time", ylabel="radius", title="Same Jacobian, different global structure"); ax[2].legend(fontsize=7, ncol=2)
fig.suptitle("Fig. 1 — MCI-031 as originally executed"); savefig("MCI-031_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — The step should serve the estimand (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for s_c, col in zip(accB.columns, ["#4C72B0", "#DD8452", "#C44E52"]): ax[0].plot(accB.index, accB[s_c], "o-", color=col, label=f"σ = {s_c}")
ax[0].axvline(.05, color="grey", ls=":"); ax[0].text(.052, .3, "original h", fontsize=8); ax[0].set_xscale("log"); ax[0].set(xlabel="step h", ylabel="classification accuracy", ylim=(0, 1.05), title="Classification: larger steps keep helping"); ax[0].legend(fontsize=8)
ax[1].hist(hopt, bins=np.geomspace(.02, 2, 40), color="#55A868"); ax[1].axvline((.2**2/4)**(1/6), color="k", ls="--", label="identity-coordinate rule"); ax[1].set_xscale("log"); ax[1].set(xlabel="MSE-optimal h for the slope (σ = 0.2)", ylabel="transforms", title="Estimation: the optimum depends on the unknown T"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — One finite difference, two estimands"); savefig("MCI-031_fig2_step")
'''),
interp("F2", I),
M("### Figure 3 — Inventory without the oracle (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for (sig_, sm_), g_ in summC.reset_index().groupby(["sigma", "smoother"]):
    ax[0].plot(g_.rho, g_.accuracy, "o-" if sm_ != "none" else "s:", label=f"σ = {sig_}, {sm_}")
ax[0].axvline(1, color="grey", ls=":"); ax[0].text(1.02, .1, "outer equilibria\nat x = ±1", fontsize=8); ax[0].set(xlabel="scan half-width ρ (x-units)", ylabel="accuracy", ylim=(0, 1.05), title="Oracle-free classification"); ax[0].legend(fontsize=7)
sub_ = TC[(TC.rho == 1.6) & (TC.cls >= 2)]; bins_ = np.arange(0, 12) - .5
for sm_, col in [("none", "#C44E52"), ("moving avg (7)", "#55A868")]:
    for sig_, al in [(.2, .7)]: ax[1].hist(sub_[(sub_.smoother == sm_) & (sub_.sigma == sig_)].n_roots, bins=bins_, alpha=al, color=col, label=f"{sm_}, σ = {sig_}")
ax[1].axvline(3, color="k", ls="--", label="true count (3)"); ax[1].set(xlabel="detected equilibria", ylabel="trials", title="Classes 2–3, ρ = 1.6: spurious roots"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — An inventory is only as complete as its scan"); savefig("MCI-031_fig3_inventory")
'''),
interp("F3", I),
M("### Figure 4 — Local fingerprints cannot see global structure (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
keep2 = rr < r_max; ax[0].plot(Rv[keep2], Rdot0[keep2]/Rv[keep2], color="#4C72B0", label="system 0 in coordinates R(r)"); Rl = np.linspace(1e-3, 1.1, 400); ax[0].plot(Rl, -1 + 3*Rl**2 - 2*Rl**4, color="#C44E52", label="system 1")
ax[0].plot(Rl, -np.ones_like(Rl), ":", color="grey", label="system 0 (original coordinates)"); ax[0].axhline(0, color="k", lw=.6); ax[0].axvspan(0, .25, color="#4C72B0", alpha=.08)
ax[0].set(xlabel="radius", ylabel="radial rate  ṙ / r", title="Identical to 5th order near 0; differ only far away", ylim=(-1.6, .5)); ax[0].legend(fontsize=8)
ax[1].plot(TD3.rho, TD3.detected, "o", color="#55A868", label="simulated"); rg_ = np.linspace(.3, 2.1, 200); ax[1].plot(rg_, np.maximum(0, 1 - 1/(2*rg_**2)), "k--", label="1 − 1/(2ρ²)")
ax[1].axvline(1/np.sqrt(2), color="grey", ls=":"); ax[1].set(xlabel="radius ρ of the observed initial region", ylabel="P(reveal the cycles)", ylim=(-.03, 1.03), title="Detection needs observations that reach the cycles"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — Global structure is invisible to local data"); savefig("MCI-031_fig4_local_global")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexample (same Jacobian, different periodic orbits) remains valid. Added: a large step that is 'wrong' for estimation but right for classification; a domain-limited inventory that yields confident wrong labels; a coordinate change that makes a system with no cycles match a system with two cycles to fifth order at the equilibrium."),
C(r'''
print(accB.loc[[.05, .5, 2.]].round(3).to_string()); print()
print(summC.xs(.05, level="sigma")[["accuracy", "no_decision"]].round(3).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Correct invariance derivation (the $D^2T$ term vanishes at equilibria) and a valid global counterexample.
- Candid disclosure of the oracle, the unequal measurement budget and the identity-coordinate step rule.
- A Monte Carlo check of the step-size formula with common random numbers.

**Findings**
1. *The noise degradation is a step-size artefact.* With h = 0.05, accuracy at σ = 0.2 is 0.75; with h ≥ 0.5 it is 1.00. The original's own MSE analysis pointed to a larger step but was not used, and it targets the wrong estimand for classification.
2. *The oracle is not needed for this family,* but an oracle-free inventory requires smoothing and, above all, a scan that covers the equilibria; otherwise the method returns confident wrong classes.
3. *The counterexample is stronger than stated:* not only the Jacobian but every finite-order local fingerprint fails (Sternberg linearisation).
4. *Text-only audit statement* about MCI-030 ("identical: True"). The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; template rule reused in B–C) |
| No oracle in selection | Part C removes the equilibrium oracle; the scan domain is given in x-units (stated) |
| Standard baseline | Original oracle method at its own and at tuned steps; Sternberg's theorem for H3 |
| Misses and false discoveries | Spurious and missed roots counted; no-decision cases scored wrong |
| Uncertainty, seeds, saved figures | 150–200 trials per class per cell; seeds 31, 3121–3123 |

**Limitations.**
- 1-D cubic templates with very different sign patterns; classification is easy once noise is controlled. Templates differing only in slope *magnitude* would make the step trade-off bite.
- Gaussian evaluation noise in target coordinates; no trajectory-based estimation of the vector field.
- Part D uses the exact field and a radial transform; it illustrates Sternberg's theorem, it does not prove it.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Sternberg, S. (1957). Local contractions and a theorem of Poincaré. *American Journal of Mathematics, 79*, 809–824. https://doi.org/10.2307/2372437

**MCI records.** Audit: `quarantine/MCI-031/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-008 (open-space discovery), MCI-021 (scan design), MCI-030 (linear invariants, backward error).
"""),
]
