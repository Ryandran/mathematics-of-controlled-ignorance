from common import *

def cells(I):
    return [
identity("MCI-032", "Invariant Incompleteness", "MCI-032_Invariant_Incompleteness.ipynb",
         "Can an invariant fingerprint distinguish similarity classes, how does measurement noise affect it, and which distinctions can data never certify?",
         {"pillar": "I — Quantifying ignorance (incomplete invariants and false structural equivalence)",
          "provenance": "Stage 32 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-032 uses the five Jordan structures of a 4×4 matrix with a single eigenvalue: nilpotent parts with partitions (4), (3,1), (2,2), (2,1,1), (1,1,1,1). The spectrum is identical for all five, so it is an **incomplete** invariant. The nullity sequence $d_j = \dim\ker N^j$ is complete, and two terms ($d_1, d_2$) already separate all five.

It defines three error measures for "two observed laws are structurally equivalent":
- false acceptance (FAR);
- false rejection (FRR);
- false structural-equivalence risk, P(different | accepted) (FSER).

In exact arithmetic, refining the fingerprint lowers FSER from 0.80 to 0. Under noise (random orthogonal coordinates, entry noise σ, fixed rank tolerance 0.1) the refined fingerprint collapses: at σ = 0.1 its FSER is 0.65 with FRR 0.69. The original concludes that a reliable library needs "uncertainty and an abstention option", but implements neither, and leaves non-orthogonal coordinate changes untested.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *The collapse is mainly a threshold artefact.* Matching the full singular-value profile of $N$ and $N^2$ to the five templates (no rank threshold) keeps FAR, FRR and FSER near zero at σ = 0.05–0.1 on the original's own pairs. A classifier trained on simulated data at the known σ extends this further. | Test |
| **H2** | *Abstention lowers risk but needs calibration.* Accepting equivalence only when the posterior P(same class) exceeds a threshold lowers FSER at a cost in coverage. At high noise the model-based posterior is over-confident, so the nominal risk level is not achieved. | Test |
| **H3** | *Some distinctions can never be certified under unrestricted similarity.* Each less generic Jordan class lies in the closure of every more generic one (dominance order; Gerstenhaber, 1961). Its distance to the more generic orbit shrinks as the allowed condition number κ of the coordinate change grows, whereas the reverse distance stays bounded away from zero. With non-orthogonal coordinates both the rank fingerprint and the singular-value fingerprint lose accuracy. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
For a nilpotent $N$ with block sizes $b$, $d_j = \sum_b \min(j, b)$, and $d_j - d_{j-1}$ counts blocks of size ≥ $j$. The five partitions give $(d_1, d_2)$ = (1,2), (2,3), (2,4), (3,4), (4,4): all distinct. For $A = -I + N$ and $B_\epsilon = -I + \epsilon E_{12}$, the classes differ for every $\epsilon \ne 0$, yet $\|A - B_\epsilon\|_F = |\epsilon|$. The equal-prior Bayes error from one observation with entry noise σ is $\Phi(-|\epsilon|/2\sigma)$.

### 2.2 Singular-value profile (H1)
Under **orthogonal** similarity $QNQ^\top$, the singular values of $N$ and $N^2$ are invariant. For the canonical forms they are 0/1 vectors: $N_{(4)}$ has singular values (1,1,1,0) and $N_{(4)}^2$ has (1,1,0,0), and so on. The rank fingerprint thresholds these at 0.1. The template rule instead assigns the nearest template in $\mathbb R^8$, so a noisy singular value of 0.15 is still recognised as "closer to 0 than to 1". A fixed rank threshold of 0.1 lies inside the spread of the noisy "zero" singular values once σ reaches a few hundredths (Figure 0, right).

### 2.3 Posterior and abstention (H2)
A Gaussian (quadratic discriminant) model of the 8 features per class, fitted to 20,000 simulated matrices at the known σ, gives posteriors $p_1(c), p_2(c)$ for the two observations. The posterior that they are equivalent is $P(\text{same}) = \sum_c p_1(c)p_2(c)$. Accepting only if $P(\text{same}) \ge 1-\alpha$ bounds FSER by about α *if the posteriors are calibrated*.

### 2.4 Orbit closures and conditioning (H3)
The closure of the similarity orbit of a nilpotent $N_\lambda$ contains $N_\mu$ if and only if λ dominates μ (Gerstenhaber, 1961). For partitions of 4 the dominance order is a chain: (4) ▷ (3,1) ▷ (2,2) ▷ (2,1,1) ▷ (1,1,1,1). Example: $D\,N_{(4)}D^{-1}$ with $D = \mathrm{diag}(1, 1, 1, \epsilon^{-1})$ has superdiagonal (1, 1, ε), so it is in the class (4) yet within ε of $N_{(3,1)}$, at cond(D) = 1/ε.

We compute the **conditioning-bounded orbit distance**
$$\delta_\kappa(\mu \to \lambda) = \min_{\mathrm{cond}(T) \le \kappa} \|N_\mu - TN_\lambda T^{-1}\|_F$$
with $T = U\,\mathrm{diag}(e^{s})\,V$ ($U, V$ orthogonal via matrix exponentials of skew matrices, $s \in [0, \log\kappa]$), using L-BFGS from 8 random starts. The result is an upper bound on the true minimum.

*Status: §2.1, §2.4 (Gerstenhaber) established; §2.2–2.3 standard; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: the five Jordan structures and their nullity fingerprints, ordered by dominance (arrows: \"lies in the closure of\"). Right: singular values of noisy $QNQ^\\top$ against a fixed rank threshold of 0.1."),
C(SETUP),
C(r'''
import sys, scipy
from scipy.stats import norm
from scipy.linalg import expm
from scipy.optimize import minimize
print(sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__)
parts_ = ["(4)", "(3,1)", "(2,2)", "(2,1,1)", "(1,1,1,1)"]; dd_ = [(1, 2), (2, 3), (2, 4), (3, 4), (4, 4)]
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
for k_, (p_, d_) in enumerate(zip(parts_, dd_)):
    ax[0].text(k_, 0, f"{p_}\n(d₁,d₂)={d_}", ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round", fc="#EAF0F8", ec="#4C72B0"))
    if k_ < 4: ax[0].annotate("", xy=(k_ + .62, 0), xytext=(k_ + .38, 0), arrowprops=dict(arrowstyle="<-", color="#C44E52"))
ax[0].set_xlim(-.6, 4.6); ax[0].set_ylim(-1, 1); ax[0].axis("off"); ax[0].set_title("More generic ← → less generic (each is a limit of those to its left)")
rng0 = np.random.default_rng(0); Nr = np.diag([1., 1., 1.], 1)
for s_, col in [(.01, "#4C72B0"), (.05, "#DD8452"), (.1, "#C44E52")]:
    sv_ = np.array([np.linalg.svd((Q_ := np.linalg.qr(rng0.normal(size=(4, 4)))[0])@Nr@Q_.T + s_*rng0.normal(size=(4, 4)), compute_uv=False) for _ in range(400)])
    ax[1].hist(sv_[:, 3], bins=40, range=(0, .45), alpha=.6, color=col, label=f"smallest singular value, σ = {s_}")
ax[1].axvline(.1, color="k", ls="--", label="original rank tolerance 0.1"); ax[1].set_xlabel("singular value (true value 0)"); ax[1].legend(fontsize=8); ax[1].set_title("N₍₄₎ in random orthogonal coordinates")
savefig("MCI-032_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-032 experiment (H0)
Code copied from the original (seed 32), with plot commands moved to Figure 1.
"""),
C(r'''
from itertools import product
parts=[(4,), (3,1), (2,2), (2,1,1), (1,1,1,1)]
N=[]
for part in parts:
    M=np.zeros((4,4)); start=0
    for b in part:
        for i in range(start,start+b-1): M[i,i+1]=1
        start+=b
    N.append(M)
N=np.array(N); A=N-np.eye(4)
d=np.array([[sum(min(j,b) for b in p) for j in range(1,5)] for p in parts])
print('partition | nullities:', list(zip(parts,d.tolist())))
same=np.eye(5,dtype=bool); exact_fser=[]
for k in range(4):
    eq=np.all(d[:,None,:k]==d[None,:,:k],axis=2)
    print('depth',k,'accepted',eq.sum(),'false', (eq&~same).sum(),'FSER', (eq&~same).sum()/eq.sum()); exact_fser.append((eq&~same).sum()/eq.sum())
assert len(set(map(tuple,d)))==5
rng=np.random.default_rng(32); n=20000
labels=rng.integers(0,5,(2,n)); truth=labels[0]==labels[1]
Q=np.linalg.qr(rng.normal(size=(2,n,4,4)))[0]
base=Q@N[labels]@Q.swapaxes(-1,-2); noise=rng.normal(size=base.shape)
levels=[0,.001,.01,.05,.1]; results=[]
for sigma in levels:
    obs=base+sigma*noise
    ds=np.stack([(np.linalg.svd(obs,compute_uv=False)<=.1).sum(-1),(np.linalg.svd(obs@obs,compute_uv=False)<=.1).sum(-1)],axis=-1)
    for k in [0,1,2]:
        eq=np.all(ds[0,:,:k]==ds[1,:,:k],axis=1)
        far=np.mean(eq[~truth]); frr=np.mean(~eq[truth]); fse=np.mean(~truth[eq]) if eq.any() else np.nan
        results.append((sigma,k,far,frr,fse,int(eq.sum())))
        print(f'{sigma:5.3f} depth={k}: FAR={far:.5f} FRR={frr:.5f} FSER={fse:.5f} accepted={eq.sum()}')
print('same-class pairs',truth.sum())
sigma=.01; eps=np.logspace(-6,-1,101)
for e in [0.0001,.001,.01,.1]:
    print(f'epsilon={e:g}, Bayes error n=1: {norm.cdf(-e/(2*sigma)):.8f}')
'''),
M(r"""
### 4.2 Part B — threshold or template? (H1)
The **same 20,000 pairs** as Part A (seed 32, same `base` and `noise`), extended to σ ∈ {0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3}. Three rules decide equivalence when both matrices get the same class:
1. **rank threshold** (original, depth 2, tolerance 0.1; equivalence = equal $(d_1, d_2)$ tuples, exactly as in Part A; per-matrix accuracy counts a matrix as correct only if its tuple equals its true class's tuple);
2. **SV template**: nearest noise-free singular-value template, no knowledge of σ;
3. **QDA (σ known)**: Gaussian class model of the same 8 features, trained on 20,000 matrices simulated at the true σ (seed 3221, independent of the test pairs).
"""),
C(r'''
TMPL = np.array([np.concatenate([np.linalg.svd(m_, compute_uv=False), np.linalg.svd(m_@m_, compute_uv=False)]) for m_ in N])
def feats(M_): return np.concatenate([np.linalg.svd(M_, compute_uv=False), np.linalg.svd(M_@M_, compute_uv=False)], -1)
DTRUE = d[:, :2]
def rank_class(M_):
    dd = np.stack([(np.linalg.svd(M_, compute_uv=False) <= .1).sum(-1), (np.linalg.svd(M_@M_, compute_uv=False) <= .1).sum(-1)], -1)
    hit = np.all(dd[..., None, :] == DTRUE, -1); return np.where(hit.any(-1), hit.argmax(-1), -1)
class QDA:
    def fit(self, X, y):
        self.m = [X[y == c].mean(0) for c in range(5)]; self.C = [np.cov(X[y == c].T) + 1e-6*np.eye(X.shape[1]) for c in range(5)]; return self
    def proba(self, X):
        L = np.stack([-.5*np.einsum("...i,ij,...j", X - m_, np.linalg.inv(C_), X - m_) - .5*np.linalg.slogdet(C_)[1] for m_, C_ in zip(self.m, self.C)], -1)
        L -= L.max(-1, keepdims=True); P = np.exp(L); return P/P.sum(-1, keepdims=True)
def simulate(sig, n_, rng_):
    lab = rng_.integers(0, 5, n_); Q_ = np.linalg.qr(rng_.normal(size=(n_, 4, 4)))[0]
    return feats(Q_@N[lab]@Q_.swapaxes(-1, -2) + sig*rng_.normal(size=(n_, 4, 4))), lab
def pair_metrics(pred, eq_=None):
    if eq_ is None: eq_ = (pred[0] == pred[1]) & (pred[0] >= 0)
    return dict(FAR=eq_[~truth].mean(), FRR=(~eq_[truth]).mean(), FSER=(~truth[eq_]).mean() if eq_.any() else np.nan, accepted=int(eq_.sum()), per_matrix_acc=(pred == labels).mean())
rng_train = np.random.default_rng(3221); rowsB = []; QDAS = {}; FEATS = {}
for sig in [0, .001, .01, .05, .1, .2, .3]:
    obs = base + sig*noise; F_ = feats(obs); FEATS[sig] = F_
    pr_rank = rank_class(obs); pr_tmpl = np.linalg.norm(F_[..., None, :] - TMPL, axis=-1).argmin(-1)
    dsr = np.stack([(np.linalg.svd(obs, compute_uv=False) <= .1).sum(-1), (np.linalg.svd(obs@obs, compute_uv=False) <= .1).sum(-1)], -1)
    rowsB.append(dict(sigma=sig, rule="rank threshold (original)", **pair_metrics(pr_rank, np.all(dsr[0] == dsr[1], axis=1))))  # original rule: equal (d1, d2) tuples
    rowsB.append(dict(sigma=sig, rule="SV template", **pair_metrics(pr_tmpl)))
    if sig > 0:
        Xs, ys = simulate(sig, 20000, rng_train); QDAS[sig] = QDA().fit(Xs, ys)
        rowsB.append(dict(sigma=sig, rule="QDA (σ known)", **pair_metrics(QDAS[sig].proba(F_).argmax(-1))))
TB = pd.DataFrame(rowsB)
print("Table B — pair metrics on the original's 20,000 pairs (3,919 same-class)"); print(TB.round(4).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — abstention and calibration (H2)
QDA posteriors from Part B. Equivalence is **accepted** if P(same) ≥ 1 − α, **rejected** if P(same) ≤ α, otherwise the pair is left undecided. α ∈ {0.5, 0.1, 0.01}, σ ∈ {0.1, 0.2, 0.3}. Reported: FSER among accepted pairs, recall (share of same-class pairs accepted), share decided, error among decided pairs, and a calibration table of predicted vs observed equivalence frequency.
"""),
C(r'''
rowsC = []; CAL = {}
for sig in [.1, .2, .3]:
    P_ = QDAS[sig].proba(FEATS[sig]); ps = (P_[0]*P_[1]).sum(-1)
    for alpha in [.5, .1, .01]:
        acc_ = ps >= 1 - alpha; rej_ = ps <= alpha; dec_ = acc_ | rej_
        rowsC.append(dict(sigma=sig, alpha=alpha, accepted=int(acc_.sum()), FSER=(~truth[acc_]).mean() if acc_.any() else np.nan, recall=acc_[truth].mean(), decided=dec_.mean(),
                          error_among_decided=((acc_ & ~truth) | (rej_ & truth))[dec_].mean()))
    bins_ = np.array([0, .01, .1, .3, .5, .7, .9, .99, 1.0001]); idx_ = np.digitize(ps, bins_) - 1
    CAL[sig] = pd.DataFrame(dict(bin=[f"[{bins_[i]:.2f},{min(bins_[i + 1], 1):.2f})" for i in range(len(bins_) - 1)], n=[int((idx_ == i).sum()) for i in range(len(bins_) - 1)],
                                 mean_predicted=[ps[idx_ == i].mean() if (idx_ == i).any() else np.nan for i in range(len(bins_) - 1)], observed=[truth[idx_ == i].mean() if (idx_ == i).any() else np.nan for i in range(len(bins_) - 1)]))
TC = pd.DataFrame(rowsC); print("Table C1 — abstention by posterior threshold"); print(TC.round(4).to_string(index=False))
for sig in [.2, .3]: print(f"\nTable C2 — calibration of P(same), σ = {sig}"); print(CAL[sig].round(3).to_string(index=False))
'''),
M(r"""
### 4.4 Part D — closures, conditioning and non-orthogonal coordinates (H3)
**D1** (seed 3231): conditioning-bounded orbit distance $\delta_\kappa(\mu\to\lambda)$ for all ordered pairs of the five classes, κ ∈ {1, 10, 100, 1000}, 8 random starts each (upper bounds). **D2** (seed 3232): per-matrix accuracy of the rank-threshold and SV-template rules when $N$ is transformed by $T$ with condition number κ ∈ {1, 10, 100} (singular values geometric between 1 and κ), σ ∈ {0, 0.01}, 1000 matrices per cell.
"""),
C(r'''
iu = np.triu_indices(4, 1)
def _skew(v_): S_ = np.zeros((4, 4)); S_[iu] = v_; return S_ - S_.T
def _T(z_, L_): return expm(_skew(z_[:6]))@np.diag(np.exp(L_/(1 + np.exp(-z_[12:16]))))@expm(_skew(z_[6:12]))
def orbit_dist(q_, p_, kappa, rng_, starts=8):
    L_ = np.log(kappa); best = np.inf
    for _ in range(starts):
        f_ = lambda z_: (lambda T_: np.linalg.norm(N[q_] - T_@N[p_]@np.linalg.inv(T_))**2)(_T(z_, L_))
        best = min(best, np.sqrt(minimize(f_, 1.5*rng_.normal(size=16), method="L-BFGS-B").fun))
    return best
rng = np.random.default_rng(3231); PN = ["(4)", "(3,1)", "(2,2)", "(2,1,1)", "(1⁴)"]; DIST = {}
for kappa in [1, 10, 100, 1000]:
    DIST[kappa] = pd.DataFrame([[orbit_dist(q_, p_, kappa, rng) if p_ != q_ else 0. for p_ in range(5)] for q_ in range(5)], index=[f"target {x}" for x in PN], columns=[f"orbit {x}" for x in PN])
    print(f"Table D1 — δ_κ(target → orbit), κ = {kappa}"); print(DIST[kappa].round(3).to_string()); print()
def Tcond(kappa, rng_):
    u_, _ = np.linalg.qr(rng_.normal(size=(4, 4))); v_, _ = np.linalg.qr(rng_.normal(size=(4, 4))); return u_@np.diag(np.geomspace(1, kappa, 4))@v_.T
rng = np.random.default_rng(3232); rowsD = []
for kappa in [1, 10, 100]:
    for sig in [0, .01]:
        hit = np.zeros(2); smin = []
        for _ in range(1000):
            c_ = rng.integers(5); T_ = Tcond(kappa, rng); Mc = T_@N[c_]@np.linalg.inv(T_); M_ = Mc + sig*rng.normal(size=(4, 4))
            hit += [rank_class(M_) == c_, np.linalg.norm(feats(M_) - TMPL, axis=1).argmin() == c_]
            if c_ < 4: sv_ = np.linalg.svd(Mc, compute_uv=False); smin.append(sv_[sv_ > 1e-9].min())
        rowsD.append(dict(kappa=kappa, sigma=sig, rank_threshold=hit[0]/1000, SV_template=hit[1]/1000, smallest_nonzero_sv_5pct=np.quantile(smin, .05)))
TD = pd.DataFrame(rowsD); print("Table D2 — per-matrix accuracy under non-orthogonal coordinates"); print(TD.round(3).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Part B (FSER) and Part C:"),
C(r'''
print(TB.pivot(index="sigma", columns="rule", values="FSER").round(4).to_string()); print(); print(TC[["sigma", "alpha", "FSER", "recall", "decided"]].round(3).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
R_ = np.array(results); fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
ax[0].plot(range(4), exact_fser, "o-"); ax[0].set(xlabel="number of nullities used", ylabel="conditional false-equivalence risk", ylim=(0, 1), title="Exact fingerprints")
for k_ in [0, 1, 2]:
    r_ = R_[R_[:, 1] == k_]; ax[1].plot(r_[:, 0], r_[:, 2], "o-", label=f"depth {k_}"); ax[2].plot(r_[:, 0], r_[:, 3], "o-", label=f"depth {k_}")
ax[1].set(xlabel="noise SD", ylabel="probability", title="False acceptance", ylim=(-.03, 1.03)); ax[1].legend(fontsize=8); ax[2].set(xlabel="noise SD", title="False rejection", ylim=(-.03, 1.03)); ax[2].legend(fontsize=8)
for cnt in [1, 10, 100]: ax[3].semilogx(eps, norm.cdf(-np.sqrt(cnt)*eps/(2*sigma)), label=f"n = {cnt}")
ax[3].set(xlabel="Jordan coupling ε", ylabel="optimal error", ylim=(0, .52), title="Arbitrarily close classes (σ = 0.01)"); ax[3].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-032 as originally executed"); savefig("MCI-032_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Threshold versus template (H1)"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8)); CR = {"rank threshold (original)": "#4C72B0", "SV template": "#DD8452", "QDA (σ known)": "#55A868"}
for k_, met in enumerate(["FAR", "FRR", "FSER"]):
    for rule, col in CR.items():
        g = TB[TB.rule == rule]; g = g[g.sigma > 0]; ax[k_].plot(g.sigma, g[met], "o-", color=col, label=rule)
    ax[k_].set_xscale("log"); ax[k_].set(xlabel="noise σ", title=met, ylim=(-.03, 1.03))
ax[0].set_ylabel("rate"); ax[0].legend(fontsize=8)
fig.suptitle("Fig. 2 — Same pairs, three decision rules"); savefig("MCI-032_fig2_rules")
'''),
interp("F2", I),
M("### Figure 3 — Abstention and calibration (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for sig, col in zip([.1, .2, .3], ["#4C72B0", "#DD8452", "#C44E52"]):
    g = TC[TC.sigma == sig]; ax[0].plot(g.recall, g.FSER, "o-", color=col, label=f"σ = {sig}")
    for _, r_ in (g.iterrows() if sig > .1 else []): ax[0].annotate(f"α={r_.alpha:g}", (r_.recall, r_.FSER), fontsize=7, xytext=(3, 3), textcoords="offset points")
    if sig > .1: c_ = CAL[sig].dropna(); ax[1].plot(c_.mean_predicted, c_.observed, "o-", color=col, label=f"σ = {sig}")
ax[0].set(xlabel="recall (same-class pairs accepted)", ylabel="FSER among accepted", title="Risk–coverage"); ax[0].legend(fontsize=8)
ax[1].plot([0, 1], [0, 1], "k--", lw=.8, label="perfect calibration"); ax[1].set(xlabel="predicted P(same)", ylabel="observed frequency of same class", title="Calibration of the posterior"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — Abstaining helps only as much as the posterior is honest"); savefig("MCI-032_fig3_abstention")
'''),
interp("F3", I),
M("### Figure 4 — Closures and conditioning (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); KS = [1, 10, 100, 1000]
pairs_dn = [(1, 0), (2, 1), (3, 2), (4, 3), (4, 0)]; pairs_up = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
for (q_, p_), col in zip(pairs_dn, ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#C44E52"]):
    ax[0].loglog(KS, [max(DIST[k_].iloc[q_, p_], 1e-4) for k_ in KS], "o-", color=col, label=f"{PN[q_]} → orbit {PN[p_]}")
    ax[0].loglog(KS, [DIST[k_].iloc[p_, q_] for k_ in KS], "s:", color=col)
ax[0].loglog([], [], "k-o", label="less generic → more generic (solid)"); ax[0].loglog([], [], "k:s", label="reverse direction (dotted)")
ax[0].set(xlabel="allowed condition number κ", ylabel="distance to orbit (upper bound)", title="Closure: one direction vanishes, the other does not"); ax[0].legend(fontsize=7)
for met, mk in [("rank_threshold", "o-"), ("SV_template", "s--")]:
    for sig, col in [(0, "#4C72B0"), (.01, "#C44E52")]:
        g = TD[TD.sigma == sig]; ax[1].semilogx(g.kappa, g[met], mk, color=col, label=f"{met.replace('_', ' ')}, σ = {sig}")
ax[1].set(xlabel="condition number of T", ylabel="per-matrix accuracy", ylim=(0, 1.05), title="Non-orthogonal coordinates"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — Degenerate structure is never certified against generic structure"); savefig("MCI-032_fig4_closure")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexample ($-I$ vs $-I+\\epsilon E_{12}$) remains valid. Added: a rule whose failure is caused by its threshold rather than by the data; an abstention rule whose nominal risk is not its actual risk; a less generic structure that is a limit of every more generic one as the coordinate change becomes ill-conditioned."),
C(r'''
print(TB[TB.sigma.isin([.05, .1])].round(4).to_string(index=False)); print(); print(TD.round(3).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Clear separation of three error measures (FAR, FRR, FSER), with the dependence of FSER on the class prior stated.
- Correct exact theory (nullity sequences, complete at depth 2 for n = 4) and a correct Bayes bound for arbitrarily close classes.
- Paired design (the same base draws for every noise level) and a fixed, untuned threshold.

**Findings**
1. *The noisy collapse is mostly a property of the threshold,* not of the data: a template rule on the same pairs keeps FSER at 0 for σ ≤ 0.05.
2. *Abstention was recommended but not tested;* it works where posteriors are calibrated and fails silently where they are not.
3. *Non-orthogonal coordinates (stated as untested) matter, and in a structured way:* Jordan classes are ordered by orbit closure, so a degenerate structure can always be explained as a generic one in ill-conditioned coordinates.
4. *Text-only audit statement* about MCI-031. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; rank rule reused in B and D) |
| No oracle in selection | Template rule uses no σ; QDA uses σ (labelled) and is trained on independent simulations; eigenvalue known (as in the original) |
| Standard baseline | Template matching, quadratic discriminant, posterior abstention, Gerstenhaber's closure order |
| Misses and false discoveries | FAR, FRR, FSER, recall and undecided share reported |
| Uncertainty, seeds, saved figures | 20,000 pairs; 1000 matrices per cell; seeds 32, 3221, 3231, 3232; D1 values are optimiser upper bounds |

**Limitations.**
- 4×4 nilpotent family with a known eigenvalue; equal class priors.
- QDA is a convenient, not optimal, likelihood model; its miscalibration at high noise is part of the result.
- D1 distances come from local optimisation (upper bounds); the asymptotic rates are not derived here.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Gerstenhaber, M. (1961). On dominance and varieties of commuting matrices. *Annals of Mathematics*. https://doi.org/10.2307/1970336

**MCI records.** Audit: `quarantine/MCI-032/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-030 (Jordan identifiability, backward error), MCI-031 (local vs global), MCI-033 (canonical representation).
"""),
]
