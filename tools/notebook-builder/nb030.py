from common import *

def cells(I):
    return [
identity("MCI-030", "Universal Invariants", "MCI-030_Universal_Invariants.ipynb",
         "Can coordinate-invariant fingerprints recognise equivalent linear dynamical laws, and how robust are they when the law is observed with error?",
         {"pillar": "I — Quantifying ignorance (which equivalences can be recognised from data)",
          "provenance": "Stage 30 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-030 asks whether two linear laws $\dot x = Ax$ and $\dot y = By$ are "the same law in different coordinates", i.e. $B = TAT^{-1}$. It uses similarity invariants: trace, determinant, characteristic polynomial and the eigenvalue multiset. Its correct points:
- these quantities are exact invariants;
- the spectrum is a complete invariant when eigenvalues are distinct;
- repeated eigenvalues need Jordan information (its $-I$ vs $-I+N$ counterexample);
- time rescaling changes eigenvalues.

In its retrieval experiment, spectral accuracy drops from 1.00 to 0.47 as the condition number of $T$ rises to 100 at noise 0.5. The original attributes this to noise. This notebook asks *why*, *what would do better*, and whether its two qualitative remarks (Jordan structure is "threshold-sensitive"; fingerprints are "not invariant to time rescaling") can be made quantitative.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Invariant is not the same as robust.* The spectral classifier's errors are governed by the eigenvector conditioning of the observed matrix (Bauer & Fike, 1960), not by the transformation's condition number as such: accuracies from all conditions fall on one curve when plotted against κ(V)·σ. | Test |
| **H2** | *Backward error beats forward error.* Classifying by the smallest perturbation that puts the observation into a reference's similarity orbit (the generalised likelihood ratio for Gaussian entry noise with unknown T) recovers much of the accuracy lost by spectral distance under ill-conditioning. | Test |
| **H3** | *Jordan structure is not identifiable from noisy data.* $-I + cN$ is similar to $-I + N$ for every $c \ne 0$, yet no test can tell it from $-I$ better than $\Phi(c/2\sigma)$. The original's rank fingerprint with default tolerance fails under any noise. | Test |
| **H4** | *The group must be chosen.* Adding time rescaling to the invariance group (normalised spectrum) makes time-scaled queries recognisable, but merges laws that differ only in time scale. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
If $B = TAT^{-1}$ then $\lambda I - B = T(\lambda I - A)T^{-1}$, so $\det(\lambda I - B) = \det(\lambda I - A)$. Trace, determinant, spectrum and the ranks of $(A-\lambda I)^j$ are invariant. With distinct eigenvalues the spectrum determines the similarity class; with repeated eigenvalues the nullity sequence $d_j = \dim\ker(A-\lambda I)^j$ is also needed.

### 2.2 Forward error of eigenvalues (H1)
Let the observed matrix be $\tilde B = B + E$ with $B = V\Lambda V^{-1}$. The Bauer–Fike theorem (Bauer & Fike, 1960) gives, for every eigenvalue $\mu$ of $\tilde B$,
$$\min_{\lambda\in\Lambda(B)} |\mu-\lambda| \le \kappa_2(V)\,\|E\|_2 .$$
Here $V = TV_A$, so $\kappa(V)$ grows with the conditioning of $T$ (and of $A$'s own eigenvectors). Entry noise of fixed size therefore moves the spectrum by an amount proportional to $\kappa(V)\sigma$. Misclassification starts when this reaches half the smallest distance between reference spectra (here 1.41, between $\{-1,-2,-3\}$ and $\{-1,-3,-4\}$).

### 2.3 Backward error (H2)
With i.i.d. Gaussian entry noise and an unknown nuisance $T$, the generalised likelihood ratio rule picks the reference $R_j$ minimising
$$\beta_j(\tilde B) = \min_{T\ \text{invertible}} \|\tilde B - TR_jT^{-1}\|_F ,$$
the distance from the observation to the similarity orbit of $R_j$ (a structured backward error; cf. pseudospectra, Trefethen & Embree, 2005). For the true class, $\beta_j \le \|E\|_F$ regardless of $T$: the backward error does not inherit the factor κ(V). It is computed here by BFGS over the 9 entries of $T$ from five starting points (eigenvector-matched start, two perturbations of it, two random). The result is an *upper bound* on $\beta_j$; the notebook reports how often the true-class value exceeds $\|E\|_F$, which can only be an optimiser failure.

### 2.4 Jordan structure (H3)
$B_c = -I + cN$ ($N$ = nilpotent shift) is similar to $B_1$ for all $c\ne0$ ($T = \mathrm{diag}(1, c)$ gives $TB_cT^{-1} = B_1$), yet $\|B_c - (-I)\|_F = c$. With one observation $M = X + E$, $E_{ij}\sim N(0,\sigma^2)$, the best test between $X = -I$ and $X = B_c$ (equal priors) has accuracy $\Phi(c/(2\sigma))$ (Neyman–Pearson for two Gaussians with equal covariance). The flows differ by at most $c\,e^{-1}|x_2(0)|$ (the maximum of $c\,t\,e^{-t}$). Jordan structure is a discontinuous function of the matrix (Golub & Wilkinson, 1976).

### 2.5 Larger groups (H4)
Time rescaling $t\to ct$ maps $A\to A/c$. The normalised spectrum $\Lambda/\|\Lambda\|_2$ is invariant under similarity *and* rescaling, but cannot separate $A$ from $2A$.

*Status: §2.1–2.5 established results; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: Bauer–Fike — the same entry noise moves eigenvalues further when eigenvectors are ill-conditioned. Right: the Jordan family $-I+cN$ approaches $-I$ while staying in a different similarity class."),
C(SETUP),
C(r'''
import sys
from scipy.optimize import linear_sum_assignment, minimize
from scipy.linalg import expm
from scipy.stats import norm
print(sys.version.split()[0], np.__version__, matplotlib.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); rng0 = np.random.default_rng(0)
for kc, col in [(100, "#C44E52"), (1, "#4C72B0")]:
    u_, _ = np.linalg.qr(rng0.normal(size=(3, 3))); v_, _ = np.linalg.qr(rng0.normal(size=(3, 3))); T_ = u_@np.diag([1, np.sqrt(kc), kc])@v_.T; B_ = T_@np.diag([-1., -2., -3.])@np.linalg.inv(T_)
    ev_ = np.array([np.linalg.eigvals(B_ + .1*rng0.normal(size=(3, 3))) for _ in range(300)]).ravel()
    ax[0].scatter(ev_.real, ev_.imag, s=4, alpha=.4, color=col, label=f"cond(T) = {kc}")
ax[0].scatter([-1, -2, -3], [0, 0, 0], marker="x", color="k", s=60, zorder=3, label="true eigenvalues"); ax[0].set_xlabel("Re λ"); ax[0].set_ylabel("Im λ"); ax[0].legend(fontsize=8); ax[0].set_title("Same entry noise (σ = 0.1), different conditioning")
cs_ = np.logspace(-3, 0, 100); ax[1].loglog(cs_, cs_, label="‖B_c − (−I)‖_F = c"); ax[1].loglog(cs_, cs_/np.e, "--", label="max flow difference c/e")
ax[1].axvline(.01, color="grey", ls=":"); ax[1].text(.011, .3, "noise σ = 0.01", fontsize=8); ax[1].set_xlabel("c (off-diagonal of −I + cN)"); ax[1].set_ylabel("distance"); ax[1].legend(fontsize=8)
ax[1].set_title("Every c ≠ 0 is the same Jordan class")
savefig("MCI-030_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-030 experiment (H0)
Code copied from the original (seed 30), with plot commands moved to Figure 1.
"""),
C(r'''
from scipy.optimize import linear_sum_assignment
from scipy.linalg import expm
rng=np.random.default_rng(30)
A=np.array([np.diag([-1.,-2.,-3.]),np.diag([-1.,-2.,1.]),np.diag([-1.,-3.,-4.]),[[-1.,-2.,0.],[2.,-1.,0.],[0.,0.,-3.]]])
def Tgen(k):
 u,_=np.linalg.qr(rng.normal(size=(3,3))); v,_=np.linalg.qr(rng.normal(size=(3,3)))
 return u@np.diag([1,np.sqrt(k),k])@v.T
def eigdist(a,b):
 cost=abs(np.linalg.eigvals(a)[:,None]-np.linalg.eigvals(b)[None,:])**2
 i,j=linear_sum_assignment(cost); return np.sqrt(cost[i,j].sum())
errors=[]
for k in [1,10,100]:
 e=[]
 for a in A:
  for _ in range(100):
   t=Tgen(k); b=t@a@np.linalg.inv(t)
   e.append([abs(np.trace(b)-np.trace(a)),abs(np.linalg.det(b)-np.linalg.det(a)),eigdist(a,b),np.max(abs(np.poly(b)-np.poly(a)))])
 errors.append(np.max(e,axis=0))
print('max errors [trace, determinant, spectrum, charpoly]')
print(np.array(errors))
rows=[]
for k in [1,10,100]:
 for noise in [0,.01,.1,.5]:
  hit=np.zeros(2); distances=[]
  for j,a in enumerate(A):
   for _ in range(250):
    t=Tgen(k); b=t@a@np.linalg.inv(t)+noise*rng.normal(size=(3,3))
    raw=[np.linalg.norm(b-r) for r in A]; eig=[eigdist(b,r) for r in A]
    hit += [np.argmin(raw)==j,np.argmin(eig)==j]; distances.append(eig[j])
  rows.append([k,noise,*(hit/1000),np.mean(distances)])
print('condition, noise, raw accuracy, spectral accuracy, mean true-class spectral distance')
for r in rows: print('%3d %4.2f %6.3f %6.3f %9.5f'%tuple(r))
a=-np.eye(2); b=a+np.array([[0.,1.],[0.,0.]])
for m in [a,b]: print('spectrum',np.linalg.eigvals(m),'trace',np.trace(m),'det',np.linalg.det(m),'ranks', [np.linalg.matrix_rank(np.linalg.matrix_power(m+np.eye(2),j)) for j in [1,2]])
times=np.linspace(0,5,201); x=np.array([0.,1.]); ya=np.array([expm(a*t)@x for t in times]); yb=np.array([expm(b*t)@x for t in times]); print('max first-coordinate difference',np.max(abs(ya[:,0]-yb[:,0])))
eps=np.logspace(-12,-1,12); delta=np.array([eigdist(b,b+np.array([[0,0],[e,0]])) for e in eps]); print('sqrt sensitivity ratio range',min(delta/np.sqrt(2*eps)),max(delta/np.sqrt(2*eps)))
'''),
M(r"""
### 4.2 Part B — what drives the spectral classifier's errors? (H1)
Seed 3021. The original's design (four references, $T$ with condition number $k$ ∈ {1, 10, 100}, entry noise added after transformation) with σ ∈ {0.01, 0.1, 0.5} and 250 queries per class. For every query we record the eigenvector condition number $\kappa_2(V)$ of the clean matrix $TAT^{-1}$ (unit-norm eigenvectors) and whether the spectral classifier is correct. We also check the Bauer–Fike bound for each query.
"""),
C(r'''
rng = np.random.default_rng(3021); rowsB = []
def kappaV(M_):
    _, V_ = np.linalg.eig(M_); V_ = V_/np.linalg.norm(V_, axis=0); return np.linalg.cond(V_)
for k in [1, 10, 100]:
    for sigma in [.01, .1, .5]:
        for j, a_ in enumerate(A):
            for _ in range(250):
                t_ = Tgen(k); Bc = t_@a_@np.linalg.inv(t_); E_ = sigma*rng.normal(size=(3, 3)); Bn = Bc + E_
                d_ = [eigdist(Bn, r_) for r_ in A]; mu = np.linalg.eigvals(Bn); lam = np.linalg.eigvals(Bc)
                fe = max(np.min(np.abs(m_ - lam)) for m_ in mu); kv = kappaV(Bc)
                rowsB.append(dict(k=k, sigma=sigma, cls=j, kappaV=kv, correct=int(np.argmin(d_) == j), fwd_err=fe, bf_bound=kv*np.linalg.norm(E_, 2)))
TB = pd.DataFrame(rowsB); TB["kappa_sigma"] = TB.kappaV*TB.sigma
print("Table B1 — spectral accuracy and median κ(V) by condition number and noise")
print(TB.groupby(["k", "sigma"]).agg(accuracy=("correct", "mean"), median_kappaV=("kappaV", "median"), median_kappa_sigma=("kappa_sigma", "median")).round(3).to_string())
print("\nBauer–Fike bound satisfied in", f"{(TB.fwd_err <= TB.bf_bound*(1 + 1e-9)).mean():.4f}", "of", len(TB), "queries")
bins = np.logspace(-2.5, 2.5, 11); TB["bin"] = pd.cut(TB.kappa_sigma, bins)
coll = TB.groupby(["bin", "k"], observed=True).correct.agg(["mean", "size"]).reset_index(); coll = coll[coll["size"] >= 30]
print("\nTable B2 — accuracy by κ(V)·σ bin (cells with ≥ 30 queries)"); print(coll.pivot(index="bin", columns="k", values="mean").round(3).to_string())
'''),
M(r"""
### 4.3 Part C — backward error instead of forward error (H2)
Seed 3022. Same design, $k$ ∈ {1, 10, 100}, σ ∈ {0.1, 0.5}, 100 queries per class (400 per cell). Both classifiers see the same queries. Backward error is computed as in §2.3 (analytic gradient; five starts per reference).
"""),
C(r'''
def _fg(tv, B_, R_):
    T_ = tv.reshape(3, 3)
    try: Ti = np.linalg.inv(T_)
    except np.linalg.LinAlgError: return 1e6, np.zeros(9)
    Mm = R_@Ti; Cm = T_@Mm; Rz = B_ - Cm
    return (Rz**2).sum(), (-2*(Rz@Mm.T - Cm.T@Rz@Ti.T)).ravel()
def _T0(B_, R_):
    lb, Vb = np.linalg.eig(B_); lr, Vr = np.linalg.eig(R_); i_, j_ = linear_sum_assignment(np.abs(lb[:, None] - lr[None, :]))
    return np.real(Vb[:, i_]@np.linalg.inv(Vr[:, j_]))
def backward_error(B_, R_, rng_):
    T0 = _T0(B_, R_); s_ = np.linalg.norm(T0); best = np.inf
    for t0 in [T0] + [T0 + .1*s_*rng_.normal(size=(3, 3)) for _ in range(2)] + [rng_.normal(size=(3, 3)) for _ in range(2)]:
        res = minimize(_fg, t0.ravel(), args=(B_, R_), jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 3000}); best = min(best, np.sqrt(res.fun))
    return best
rng = np.random.default_rng(3022); rng_opt = np.random.default_rng(30220); rowsC = []
for k in [1, 10, 100]:
    for sigma in [.1, .5]:
        for j, a_ in enumerate(A):
            for _ in range(100):
                t_ = Tgen(k); E_ = sigma*rng.normal(size=(3, 3)); Bn = t_@a_@np.linalg.inv(t_) + E_
                fe = [eigdist(Bn, r_) for r_ in A]; be = [backward_error(Bn, r_, rng_opt) for r_ in A]
                rowsC.append(dict(k=k, sigma=sigma, cls=j, spectral=int(np.argmin(fe) == j), backward=int(np.argmin(be) == j), opt_fail=int(be[j] > np.linalg.norm(E_) + 1e-9), be_true=be[j], noiseF=np.linalg.norm(E_)))
TC = pd.DataFrame(rowsC)
summC = TC.groupby(["k", "sigma"]).agg(spectral=("spectral", "mean"), backward=("backward", "mean"), optimiser_bound_violations=("opt_fail", "sum"), n=("spectral", "size"))
print("Table C — accuracy of spectral (forward-error) vs backward-error classification, 400 queries per cell"); print(summC.round(3).to_string())
print("Per-class accuracy at k = 100, σ = 0.5:"); print(TC[(TC.k == 100) & (TC.sigma == .5)].groupby("cls")[["spectral", "backward"]].mean().round(3).to_string())
'''),
M(r"""
### 4.4 Part D — can Jordan structure be learned from noisy data? (H3)
Seed 3023. One noisy observation $M = X + E$ of either $X = -I$ (scalar class) or $X = -I + cN$ (Jordan class), equal priors, $c \in [10^{-3}, 1]$, σ ∈ {0.001, 0.01}, 400 trials per point. Three rules:
1. **Original fingerprint:** rank of $M - \bar\lambda I$ with NumPy's default tolerance ($\bar\lambda$ = trace/2); rank 1 → Jordan, rank 0 → scalar, rank 2 → no decision (counted as wrong).
2. **Calibrated rank:** largest singular value of $M - \bar\lambda I$ above the 95th percentile of its null distribution under $X = -I$ (requires knowing σ).
3. **Bayes rule with c known:** nearer of $-I$ and $-I + cN$; its expected accuracy is $\Phi(c/2\sigma)$, an upper bound for any rule.
"""),
C(r'''
rng = np.random.default_rng(3023); Nn = np.array([[0., 1.], [0., 0.]]); rowsD = []
def s1(M_): return np.linalg.svd(M_ - np.trace(M_)/2*np.eye(2), compute_uv=False)[0]
for sigma in [.001, .01]:
    tau = np.quantile([s1(-np.eye(2) + sigma*rng.normal(size=(2, 2))) for _ in range(20000)], .95)
    for c in np.logspace(-3, 0, 13):
        acc = np.zeros(3)
        for trial in range(400):
            jord = trial % 2 == 1; X = -np.eye(2) + (c*Nn if jord else 0); M_ = X + sigma*rng.normal(size=(2, 2))
            r_ = np.linalg.matrix_rank(M_ - np.trace(M_)/2*np.eye(2)); orig = {0: False, 1: True}.get(r_, None)
            cal = s1(M_) > tau; bay = np.linalg.norm(M_ - (-np.eye(2) + c*Nn)) < np.linalg.norm(M_ + np.eye(2))
            acc += [orig is not None and orig == jord, cal == jord, bay == jord]
        rowsD.append(dict(sigma=sigma, c=c, c_over_sigma=c/sigma, original_rank=acc[0]/400, calibrated_rank=acc[1]/400, bayes_c_known=acc[2]/400, bayes_theory=norm.cdf(c/(2*sigma))))
TD = pd.DataFrame(rowsD)
print("Table D — accuracy of distinguishing −I from −I + cN (400 trials per row)"); print(TD.round(3).to_string(index=False))
print("Original rule: share of 'no decision' (rank 2) at σ = 0.01, c = 1:", end=" ")
cnt = sum(np.linalg.matrix_rank((M_ := -np.eye(2) + Nn + .01*rng.normal(size=(2, 2))) - np.trace(M_)/2*np.eye(2)) == 2 for _ in range(1000)); print(cnt/1000)
'''),
M(r"""
### 4.5 Part E — which invariance group? (H4)
Seed 3024. Five references: the original four and a fifth, $2A_1$ (spectrum {−2, −4, −6}), the same law as $A_1$ on a time scale twice as fast. Queries: $k$ = 10, σ = 0.1, 200 per class, either **unscaled** or **time-rescaled** by $c \sim$ log-uniform[0.5, 2] before noise. Fingerprints: the spectrum (similarity only) and the normalised spectrum $\Lambda/\|\Lambda\|_2$ (similarity + rescaling).
"""),
C(r'''
rng = np.random.default_rng(3024); REF = np.concatenate([A, 2*A[:1]])
def ndist(a_, b_): la = np.linalg.eigvals(a_); lb = np.linalg.eigvals(b_); return eigdist(np.diag(la/np.linalg.norm(la)), np.diag(lb/np.linalg.norm(lb)))
rowsE = []
for scen in ["unscaled", "time-rescaled"]:
    for j, a_ in enumerate(REF):
        for _ in range(200):
            c = np.exp(rng.uniform(np.log(.5), np.log(2))) if scen == "time-rescaled" else 1.
            t_ = Tgen(10); Bn = t_@(a_/c)@np.linalg.inv(t_) + .1*rng.normal(size=(3, 3))
            rowsE.append(dict(scenario=scen, cls=j, spectrum=int(np.argmin([eigdist(Bn, r_) for r_ in REF]) == j), normalised=int(np.argmin([ndist(Bn, r_) for r_ in REF]) == j),
                              norm_pred=int(np.argmin([ndist(Bn, r_) for r_ in REF]))))
TE = pd.DataFrame(rowsE)
print("Table E1 — accuracy by fingerprint (200 queries per class)"); print(TE.pivot_table(index="cls", columns="scenario", values=["spectrum", "normalised"], aggfunc="mean").round(3).to_string())
print("\nOverall:"); print(TE.groupby("scenario")[["spectrum", "normalised"]].mean().round(3).to_string())
print("\nNormalised fingerprint: share of class-0 and class-4 queries assigned to class 0 or 4 =", round(TE[TE.cls.isin([0, 4])].norm_pred.isin([0, 4]).mean(), 3))
'''),
M("## 5. Results tables\nTables A–E are printed above. Summary of Parts C and E:"),
C(r'''
print(summC[["spectral", "backward"]].round(3).to_string()); print(); print(TE.groupby("scenario")[["spectrum", "normalised"]].mean().round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
R_ = np.array(rows); fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
for k_, mk in zip([1, 10, 100], "os^"):
    r_ = R_[R_[:, 0] == k_]; ax[0].plot(r_[:, 1], r_[:, 3], marker=mk, label=f"spectrum, cond(T) = {k_}"); ax[0].plot(r_[:, 1], r_[:, 2], marker=mk, ls=":", color="grey")
ax[0].plot([], [], ":", color="grey", label="raw Frobenius (all conditions)"); ax[0].set(xlabel="entry noise SD", ylabel="accuracy", ylim=(0, 1.05), title="Retrieval"); ax[0].legend(fontsize=7)
ax[1].bar(["trace", "det", "spectrum", "charpoly"], np.array(errors)[2], color="#4C72B0"); ax[1].set_yscale("log"); ax[1].set_title("Max invariant error, cond(T) = 100")
ax[2].plot(times, ya[:, 0], label="A: first coordinate"); ax[2].plot(times, yb[:, 0], label="B: first coordinate"); ax[2].plot(times, ya[:, 1], "--", label="both: second"); ax[2].set(xlabel="time", title="Same spectrum, different Jordan structure"); ax[2].legend(fontsize=7)
ax[3].loglog(eps, delta, "o-", label="measured"); ax[3].loglog(eps, np.sqrt(2*eps), "--", label="√(2ε)"); ax[3].set(xlabel="perturbation ε", ylabel="spectral distance", title="Defective eigenvalue sensitivity"); ax[3].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-030 as originally executed"); savefig("MCI-030_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Errors follow eigenvector conditioning (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for k_, col in zip([1, 10, 100], ["#4C72B0", "#DD8452", "#C44E52"]):
    g = TB[TB.k == k_].groupby("sigma").correct.mean(); ax[0].plot(g.index, g.values, "o-", color=col, label=f"cond(T) = {k_}")
    c_ = coll[coll.k == k_]; ax[1].plot([iv.mid for iv in c_.bin], c_["mean"], "o-", color=col, label=f"cond(T) = {k_}")
ax[0].set_xscale("log"); ax[0].set(xlabel="entry noise σ", ylabel="spectral accuracy", ylim=(0, 1.05), title="Against noise: three curves"); ax[0].legend(fontsize=8)
ax[1].set_xscale("log"); ax[1].axvline(1.41/2, color="grey", ls=":"); ax[1].text(.75, .1, "half the smallest\nspectral gap", fontsize=8); ax[1].set(xlabel="κ(V)·σ (binned)", ylim=(0, 1.05), title="Against κ(V)·σ: approximately one curve"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — Invariant is not the same as robust"); savefig("MCI-030_fig2_conditioning")
'''),
interp("F2", I),
M("### Figure 3 — Backward versus forward error (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
lab_ = [f"k={k_}\nσ={s_}" for k_, s_ in summC.index]; xx_ = np.arange(len(lab_))
ax[0].bar(xx_ - .2, summC.spectral, .4, color="#4C72B0", label="spectral distance (forward)"); ax[0].bar(xx_ + .2, summC.backward, .4, color="#55A868", label="orbit distance (backward)")
ax[0].set_xticks(xx_, lab_, fontsize=8); ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("accuracy"); ax[0].legend(fontsize=8, loc="lower left"); ax[0].set_title("Same 400 queries per cell")
sub_ = TC[TC.k == 100]; ax[1].scatter(sub_.noiseF, sub_.be_true, s=6, alpha=.5, color="#55A868"); mx_ = sub_.noiseF.max(); ax[1].plot([0, mx_], [0, mx_], "k--", lw=.8, label="‖E‖_F (guaranteed upper bound)")
ax[1].set(xlabel="‖E‖_F (actual noise)", ylabel="true-class backward error", title="cond(T) = 100: backward error ≤ noise"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — Measure distance to the orbit, not between spectra"); savefig("MCI-030_fig3_backward")
'''),
interp("F3", I),
M("### Figure 4 — Jordan structure and the choice of group (H3, H4)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for s_, mk in [(.001, "o"), (.01, "s")]:
    g = TD[TD.sigma == s_]; ax[0].plot(g.c_over_sigma, g.calibrated_rank, mk + "-", color="#DD8452", label=f"calibrated rank, σ = {s_}"); ax[0].plot(g.c_over_sigma, g.bayes_c_known, mk + "-", color="#55A868", label=f"Bayes (c known), σ = {s_}"); ax[0].plot(g.c_over_sigma, g.original_rank, mk + ":", color="#4C72B0", label=f"original rank rule, σ = {s_}")
cs_ = np.logspace(-1, 3, 200); ax[0].plot(cs_, norm.cdf(cs_/2), "k--", lw=.8, label="Φ(c/2σ)"); ax[0].set_xscale("log"); ax[0].set(xlabel="c / σ", ylabel="accuracy", ylim=(0, 1.05), title="Telling −I from −I + cN"); ax[0].legend(fontsize=7)
g = TE.groupby("scenario")[["spectrum", "normalised"]].mean().loc[["unscaled", "time-rescaled"]]; xx_ = np.arange(2)
ax[1].bar(xx_ - .2, g.spectrum, .4, color="#4C72B0", label="spectrum (similarity)"); ax[1].bar(xx_ + .2, g.normalised, .4, color="#8172B3", label="normalised spectrum (+ time rescaling)"); ax[1].set_xticks(xx_, g.index); ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("accuracy (5 classes)"); ax[1].legend(fontsize=8, loc="lower left"); ax[1].set_title("Bigger group: recognise more, distinguish less")
fig.suptitle("Fig. 4 — What the data can and cannot certify"); savefig("MCI-030_fig4_jordan_group")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid ($-I$ vs $-I+N$; time rescaling; similarity ≠ same mechanism). Added: perfect invariance with poor robustness; a Jordan class containing matrices arbitrarily close to another class; a larger group that merges distinct laws."),
C(r'''
print(TB.groupby(["k", "sigma"]).correct.mean().unstack().round(3).to_string()); print()
print(TD[TD.sigma == .01][["c", "original_rank", "calibrated_rank", "bayes_c_known"]].round(3).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 3.10.8) reproduced the retrieval table exactly. Differences: machine-precision invariant errors (e.g. 1.30e-12 vs 9.69e-13), the last digit of one value, and NumPy now printing real eigenvalues of a real matrix with a zero imaginary part (`-1.+0.j`). The automated D-012 comparison (atol 1e-12, rtol 1e-6) therefore reports **not** equal within tolerance: the differing numbers are themselves round-off errors of size 1e-15 to 1e-11, whose relative variation exceeds 1e-6, and the eigenvalue display changed. No result-level value differs. Part A reproduces it here.

**Strengths of the original.**
- Correct, clearly scoped statements: "universal" means invariant within a specified group.
- Complete-invariant condition stated (distinct eigenvalues), with the real-similarity case for complex pairs.
- An exact counterexample for repeated eigenvalues, and the √ε sensitivity of a defective eigenvalue.
- Candid limitations: the raw baseline is deliberately coordinate-dependent; noise is not coordinate-invariant.

**Findings**
1. *The loss of accuracy is explained, not just observed:* it follows κ(V)·σ (Bauer–Fike).
2. *The classifier uses forward error;* a backward-error (orbit-distance) classifier is the likelihood-based choice for this noise model and is more accurate under ill-conditioning.
3. *"Threshold-sensitive" understates the Jordan problem:* the default-tolerance rank fingerprint never returns a decision under noise, and no rule can beat Φ(c/2σ).
4. *The invariance group is a modelling choice,* with a cost in resolution.
5. *Text-only audit statement* about MCI-029; in the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; spectral classifier reused in B, C, E) |
| No oracle in selection | Classifiers see only the observation and references; the calibrated rank rule uses σ and is labelled as such; the Bayes rule uses c and is labelled an upper bound |
| Standard baseline | Bauer–Fike bound, likelihood-ratio (orbit-distance) classification, Neyman–Pearson bound |
| Misses and false discoveries | Per-class accuracy; Jordan and scalar errors counted symmetrically |
| Uncertainty, seeds, saved figures | 250–400 trials per cell; seeds 30, 3021–3024; optimiser failures reported |

**Limitations.**
- 3×3 (and 2×2) linear systems, a four- or five-class library known in advance, entrywise Gaussian noise on the matrix rather than on trajectories (system identification is not modelled).
- The backward error is an optimiser upper bound; true-class bound violations are reported.
- No nonlinear equivalence (topological conjugacy) is studied.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Bauer, F. L., & Fike, C. T. (1960). Norms and exclusion theorems. *Numerische Mathematik, 2*(1), 137–141. https://doi.org/10.1007/BF01386217
- Golub, G. H., & Wilkinson, J. H. (1976). Ill-conditioned eigensystems and the computation of the Jordan canonical form. *SIAM Review, 18*(4), 578–619. https://doi.org/10.1137/1018113
- Trefethen, L. N., & Embree, M. (2005). *Spectra and pseudospectra: The behavior of nonnormal matrices and operators.* Princeton University Press.

**MCI records.** Audit: `quarantine/MCI-030/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-006 (discovery invariance), MCI-007 (law distinguishability), MCI-029 (latent axes identifiable only under assumptions).
"""),
]
