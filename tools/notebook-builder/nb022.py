from common import *

def cells(I):
    return [
identity("MCI-022", "Dimension Reduction Paradox", "MCI-022_Dimension_Reduction_Paradox.ipynb",
         "Can variance-preserving compression (PCA) conceal a scientifically relevant mechanism, and how should discarded directions be monitored?",
         {"pillar": "I/II — Ignorance created by representation choices",
          "provenance": "Stage 22 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-022 shows the following in $d = 20$ dimensions, with four components of variance 100 retained and sixteen of variance 0.1 discarded (99.6% of variance kept).
1. **Worst-case loss.** A rank-$k$ projection can lose a mechanism entirely: the worst-case fraction of signal lost is 1.
2. **Block tests.** Chi-square tests on the retained block, the discarded block, the full space, and a Šidák union of the two blocks detect a shift with the power that theory predicts.
3. **Prediction.** A low-variance coordinate can carry all the predictive signal (test MSE 0.111 with 4 PCs against 0.010 with all coordinates).

It proposes a "dual-track architecture": keep the main track, and check the discarded directions before deleting them.

**Literature check.** This architecture is the standard design of PCA-based multivariate statistical process monitoring. Hotelling's $T^2$ is computed on the retained scores, and a residual statistic (SPE, or $Q$) on the discarded part (Jackson & Mudholkar, 1979; Qin, 2003). That low-variance components can matter for regression is also established (Jolliffe, 1982). The block-test experiment largely repeats MCI-018 (known subspace and complement). The original's conclusions are therefore sound but not new. What remains open:
- the units in which "variance retained" should be judged;
- calibration when the covariance is estimated;
- which residual statistic to use.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Duality.* For shifts of fixed raw size in a random direction, PCA keeps the directions where detection is *weakest*: shift noncentrality scales as $h_i^2/\lambda_i$, so almost all of it falls in the discarded block. For regression coefficients of fixed raw size the same PCA keeps almost all of the *predictive* variance, since that scales as $\beta_i^2\lambda_i$. One representation can be good for prediction and bad for detection. | Analysis + check |
| **H2** | *Finite reference data.* With covariance and PCs estimated from $n_{\mathrm{ref}}$ samples, nominal χ² thresholds on the whitened discarded block give large false-alarm rates, because the smallest eigenvalues are underestimated. Exact $F$ limits (full test) and held-out rank calibration (any test) restore the 5% level, at a measurable cost in power. | Test |
| **H3** | *Residual statistic.* When discarded variances are unequal, the classical unwhitened SPE and the whitened residual test detect different things. SPE misses shifts in the smallest-variance directions; the whitened test is weaker for shifts in the larger residual directions. Neither dominates. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Duality of variance and detectability (H1)
Write $X \sim N(\mu, \Sigma)$ with $\Sigma = V\Lambda V^\top$ and score coordinates $z = V^\top x$.
- **Detection.** A mean shift $h$ (in score coordinates) gives the whitened block statistic $\sum_{i\in B} z_i^2/\lambda_i$ a noncentrality of $\sum_{i \in B} h_i^2/\lambda_i$. A raw shift of fixed size is therefore most visible along the *smallest*-variance directions, exactly the ones PCA discards.
- **Prediction.** For $y = \beta^\top z + \varepsilon$, the variance explained by block $B$ is $\sum_{i \in B} \beta_i^2\lambda_i$. Coefficients of fixed raw size are most influential along the *largest*-variance directions.

For a direction drawn uniformly at random, with $d = 20$, $k = 4$, $\lambda = (100^{\times 4}, 0.1^{\times 16})$:
- **share of expected noncentrality kept by PCA:** $\dfrac{4/100}{4/100 + 16/0.1} \approx 0.025\%$;
- **share of expected predictive variance kept by PCA:** $\dfrac{4\cdot 100}{4\cdot 100 + 16\cdot 0.1} \approx 99.6\%$.

These are elementary consequences of the Mahalanobis form. The point for MCI is that "variance retained" is a statement about *one* use of the representation.

### 2.2 Estimated covariance (H2)
With $\hat\mu, \hat\Sigma$ from $n$ reference samples and a new independent observation $x$:
$$\frac{n(n - d)}{d(n + 1)(n - 1)}\,(x - \hat\mu)^\top\hat\Sigma^{-1}(x - \hat\mu) \sim F_{d,\,n-d}.$$
This is the standard distribution of a Hotelling-type statistic for a future observation. For the whitened block tests based on *estimated* eigenvectors and eigenvalues, no such simple exact law exists. The smallest sample eigenvalues are biased downwards, which inflates the whitened residual statistic.

A model-free remedy is rank calibration on $m$ held-out reference points: reject if the statistic exceeds the $\lceil (m + 1)(1 - \alpha)\rceil$-th smallest calibration value. Under exchangeability with the new point this has level at most α (the split-conformal argument; Vovk, Gammerman & Shafer, 2005).

### 2.3 SPE versus whitened residual (H3)
The classical residual statistic is $Q = \sum_{i > k} z_i^2$ (unwhitened), with the Jackson–Mudholkar (1979) approximate limit. The whitened version $\sum_{i > k} z_i^2/\lambda_i$ is χ²$_{d-k}$ under the null.
- $Q$ is dominated by the larger residual variances, so a shift along a tiny-variance direction barely moves it.
- The whitened statistic spreads its attention evenly across the $d - k$ directions, and so loses power for shifts in the larger residual directions.

*Status: §2.1–2.3 established results; the specific comparisons are evaluated here.*
"""),
M("## 3. Conceptual illustration\nThe same spectrum seen three ways: variance per direction (what PCA ranks by), detection weight $1/\\lambda_i$ for a raw shift, and prediction weight $\\lambda_i$ for a raw coefficient."),
C(SETUP),
C(r'''
from scipy.stats import chi2, ncx2, f, norm
import scipy; print("SciPy", scipy.__version__)
d, k = 20, 4; v = np.r_[np.repeat(100., k), np.repeat(.1, d - k)]; cols = ["#4C72B0"]*k + ["#C44E52"]*(d - k)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6)); x_ = np.arange(1, d + 1)
for a_, val, ttl in [(ax[0], v/v.sum(), "variance share (PCA keeps blue)"), (ax[1], (1/v)/(1/v).sum(), "detection weight 1/λ (raw shift)"), (ax[2], v/v.sum(), "prediction weight λ (raw coefficient)")]:
    a_.bar(x_, val, color=cols); a_.set_title(ttl); a_.set_xlabel("principal component")
ax[0].set_ylabel("share of total")
for a_, kept in [(ax[0], (v[:k]/v.sum()).sum()), (ax[1], (1/v[:k]).sum()/(1/v).sum()), (ax[2], (v[:k]/v.sum()).sum())]:
    a_.text(.5, 1.0, f"kept by PCA: {100*kept:.3g}%", transform=a_.transAxes, ha="center", va="top", fontsize=9, bbox=dict(facecolor="white", edgecolor="grey"))
savefig("MCI-022_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-022 experiment (H0)
Code copied from the original (seed 22). Plot commands are moved to Figure 1; the random-number stream is unchanged.
"""),
C(r'''
print('Versions:', np.__version__, scipy.__version__, matplotlib.__version__)
rng = np.random.default_rng(22)
d, k, N, alpha = 20, 4, 40000, .05
v = np.r_[np.repeat(100., k), np.repeat(.1, d - k)]
print('Retained population variance:', v[:k].sum()/v.sum())
X = rng.normal(size=(5000, d))*np.sqrt(v)
_, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
P = Vt[:k].T@Vt[:k]
h = np.eye(d)[-1]
print('Fitted PCA variance fraction:', sum(s[:k]**2)/sum(s**2))
print('Fitted PCA discarded fraction for low-variance unit shift:', np.linalg.norm(h - P@h)**2)
assert np.allclose(P@P, P)
z = rng.normal(size=(N, d)); local = 1 - np.sqrt(1 - alpha)
th = np.array([chi2.ppf(1 - alpha, k), chi2.ppf(1 - alpha, d - k), chi2.ppf(1 - alpha, d), chi2.ppf(1 - local, k), chi2.ppf(1 - local, d - k)])
rows = []
for side, idx in [('retained', 0), ('discarded', d - 1)]:
    for a in [0, 2, 4, 6]:
        y = z.copy(); y[:, idx] += a
        u = (y[:, :k]**2).sum(1); w = (y[:, k:]**2).sum(1)
        obs = np.array([(u > th[0]).mean(), (w > th[1]).mean(), (u + w > th[2]).mean(), ((u > th[3]) | (w > th[4])).mean()])
        l1 = a*a if side == 'retained' else 0; l2 = a*a - l1
        exact = np.array([ncx2.sf(th[0], k, l1), ncx2.sf(th[1], d - k, l2), ncx2.sf(th[2], d, a*a), 1 - ncx2.cdf(th[3], k, l1)*ncx2.cdf(th[4], d - k, l2)])
        rows.append((side, a, obs, exact))
        print(side, a, 'MC %', np.round(100*obs, 3), 'exact %', np.round(100*exact, 3))
err = max(np.max(np.abs(o - e)) for _, _, o, e in rows); print('Max absolute discrepancy (percentage points):', 100*err)
assert err < .02
train = rng.normal(size=(3000, d))*np.sqrt(v); test = rng.normal(size=(10000, d))*np.sqrt(v)
yt = train[:, -1] + rng.normal(0, .1, len(train)); yv = test[:, -1] + rng.normal(0, .1, len(test))
mu = train.mean(0); _, ss, vt = np.linalg.svd(train - mu, full_matrices=False)
def mse(A, B):
    A = np.c_[np.ones(len(A)), A]; B = np.c_[np.ones(len(B)), B]; b = np.linalg.lstsq(A, yt, rcond=None)[0]; return np.mean((yv - B@b)**2)
errors = [np.mean((yv - yt.mean())**2), mse((train - mu)@vt[:k].T, (test - mu)@vt[:k].T), mse(train, test)]
print('Test MSE baseline, PCA4, full:', errors)
'''),
M(r"""
### 4.2 Part B — duality: detection versus prediction (H1)
Exact computation; seed 2221 is used only to draw 4,000 random unit directions in score coordinates.
- **Detection:** a shift $h = c\,u$ with raw size $c$. Exact power of the retained-block, discarded-block and full χ² tests (5%), averaged over directions.
- **Prediction:** coefficients $\beta = u$ (raw size 1). Population share of predictable variance in the retained block, plus an empirical check: test $R^2$ of OLS on 4 training-only PCs against all 20 coordinates ($n_{\mathrm{train}}$ = 3,000, $n_{\mathrm{test}}$ = 10,000, noise sd 1, 20 coefficient draws).
"""),
C(r'''
rng = np.random.default_rng(2221); U = rng.normal(size=(4000, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
lam_ret = (U[:, :k]**2/v[:k]).sum(1); lam_dis = (U[:, k:]**2/v[k:]).sum(1)
pred_share = (U[:, :k]**2*v[:k]).sum(1)/(U**2*v).sum(1); det_share = lam_ret/(lam_ret + lam_dis)
print(f"Share of shift noncentrality kept by PCA: mean {100*det_share.mean():.4f}%, 95th pct {100*np.quantile(det_share, .95):.4f}%")
print(f"Share of predictive variance kept by PCA: mean {100*pred_share.mean():.2f}%, 5th pct {100*np.quantile(pred_share, .05):.2f}%")
rowsB = []
for c in [.1, .2, .3, .5, 1, 2, 5, 10]:
    rowsB.append(dict(raw_size=c, retained=ncx2.sf(chi2.ppf(.95, k), k, c*c*lam_ret).mean(), discarded=ncx2.sf(chi2.ppf(.95, d - k), d - k, c*c*lam_dis).mean(),
                      full=ncx2.sf(chi2.ppf(.95, d), d, c*c*(lam_ret + lam_dis)).mean()))
TB = pd.DataFrame(rowsB); print("\nTable B1 — Average exact power for a raw shift of size c in a random direction"); print(TB.round(4).to_string(index=False))
r2 = []
for j in range(20):
    b = U[j]; Xtr = rng.normal(size=(3000, d))*np.sqrt(v); Xte = rng.normal(size=(10000, d))*np.sqrt(v)
    ytr = Xtr@b + rng.normal(size=3000); yte = Xte@b + rng.normal(size=10000); m_ = Xtr.mean(0); _, _, W = np.linalg.svd(Xtr - m_, full_matrices=False)
    def r2_(A, B): A = np.c_[np.ones(len(A)), A]; B = np.c_[np.ones(len(B)), B]; cf = np.linalg.lstsq(A, ytr, rcond=None)[0]; return 1 - np.mean((yte - B@cf)**2)/np.var(yte)
    r2.append((r2_((Xtr - m_)@W[:k].T, (Xte - m_)@W[:k].T), r2_(Xtr, Xte)))
r2 = np.array(r2); print(f"\nTable B2 — Test R² over 20 random coefficient directions: PCA-4 mean {r2[:, 0].mean():.4f} (min {r2[:, 0].min():.4f}); full mean {r2[:, 1].mean():.4f}; ratio mean {np.mean(r2[:, 0]/r2[:, 1]):.4f}")
'''),
M(r"""
### 4.3 Part C — estimated covariance and calibration (H2)
Seed 2222. For each reference size $n_{\mathrm{ref}} \in \{30, 50, 100, 300, 1000\}$:
1. Estimate the mean, covariance and PCs from the reference sample.
2. Draw a separate calibration sample of $m = 199$.
3. Test 4,000 new null observations and 4,000 observations shifted by standardized amplitude 4 along the last discarded component (raw $4\sqrt{0.1}$).

This is repeated 300 times (1.2 million test points per cell). Tests at nominal 5%:
- retained $T^2$, χ²$_k$;
- whitened residual, χ²$_{d-k}$;
- full, χ²$_d$;
- full with the exact $F$ limit (§2.2);
- whitened residual with rank calibration (§2.2).

Known-covariance reference powers: residual 69.9%, full 64.8%.
"""),
C(r'''
rng = np.random.default_rng(2222); R, Mt, mcal = 300, 4000, 199; kcal = int(np.ceil((mcal + 1)*.95)); rowsC = []
for nref in [30, 50, 100, 300, 1000]:
    acc = {}
    for _ in range(R):
        Xr = rng.normal(size=(nref, d))*np.sqrt(v); mu_ = Xr.mean(0); lam, V = np.linalg.eigh(np.cov(Xr.T)); lam, V = lam[::-1], V[:, ::-1]
        Xc = rng.normal(size=(mcal, d))*np.sqrt(v); Sc = (Xc - mu_)@V; thr_cal = np.sort((Sc[:, k:]**2/lam[k:]).sum(1))[kcal - 1]
        cF = d*(nref + 1)*(nref - 1)/(nref*(nref - d))*f.ppf(.95, d, nref - d)
        Y0 = rng.normal(size=(Mt, d))*np.sqrt(v); Y1 = Y0 + 0; Y1[:, -1] += 4*np.sqrt(.1)
        for lab, Y in [("null", Y0), ("alt", Y1)]:
            S_ = (Y - mu_)@V; t2 = (S_[:, :k]**2/lam[:k]).sum(1); qw = (S_[:, k:]**2/lam[k:]).sum(1)
            for name, rej in [("retained T² (χ²)", t2 > chi2.ppf(.95, k)), ("residual (χ²)", qw > chi2.ppf(.95, d - k)), ("full (χ²)", t2 + qw > chi2.ppf(.95, d)),
                              ("full (exact F)", t2 + qw > cF), ("residual (rank-calibrated)", qw > thr_cal)]:
                acc[(lab, name)] = acc.get((lab, name), 0) + rej.mean()/R
    for (lab, name), val in acc.items(): rowsC.append(dict(n_ref=nref, kind=lab, test=name, rate=val))
TC = pd.DataFrame(rowsC); TESTS = ["retained T² (χ²)", "residual (χ²)", "full (χ²)", "full (exact F)", "residual (rank-calibrated)"]
print("Table C1 — False-alarm rate (nominal 5%)"); print(TC[TC.kind == "null"].pivot(index="n_ref", columns="test", values="rate")[TESTS].round(4).to_string())
print("\nTable C2 — Power, standardized shift 4 on the last discarded component"); print(TC[TC.kind == "alt"].pivot(index="n_ref", columns="test", values="rate")[TESTS].round(4).to_string())
print("\nMC SE of each false-alarm cell ≈", round(np.sqrt(.05*.95/(R*Mt)), 5), "(ignoring between-reference variation)")
'''),
M(r"""
### 4.4 Part D — SPE versus whitened residual (H3)
Seed 2223; 400,000 null and alternative draws per case. Residual space of 16 directions with variances log-spaced from 1 to 0.001 (known covariance, to isolate the statistic). Shifts of raw size $c$ along the smallest (0.001) and the largest (1) residual direction.
- **SPE:** Jackson–Mudholkar limit, and an empirical 95% limit from the null draws.
- **Whitened:** exact χ²$_{16}$ limit, with exact noncentral power.
"""),
C(r'''
rng = np.random.default_rng(2223); vr = np.logspace(0, -3, 16); ND = 400000
def jm_limit(lams, a=.05):
    t1, t2, t3 = [(lams**i).sum() for i in (1, 2, 3)]; h0 = 1 - 2*t1*t3/(3*t2**2); ca = norm.ppf(1 - a)
    return t1*(ca*np.sqrt(2*t2*h0**2)/t1 + 1 + t2*h0*(h0 - 1)/t1**2)**(1/h0)
Z0 = rng.normal(size=(ND, 16))*np.sqrt(vr); Q0 = (Z0**2).sum(1); qJM = jm_limit(vr); qEMP = np.quantile(Q0, .95)
print(f"SPE limit: Jackson–Mudholkar {qJM:.4f}, empirical {qEMP:.4f}; null rejection with JM limit {np.mean(Q0 > qJM):.4f}")
rowsD = []; thW = chi2.ppf(.95, 16)
for j, lab in [(15, "smallest residual direction (var 0.001)"), (0, "largest residual direction (var 1)")]:
    for c in [.05, .1, .2, .5, 1, 2, 3]:
        Z1 = rng.normal(size=(ND, 16))*np.sqrt(vr); Z1[:, j] += c; Q1 = (Z1**2).sum(1)
        rowsD.append(dict(direction=lab, raw_size=c, SPE_JM=np.mean(Q1 > qJM), SPE_empirical=np.mean(Q1 > qEMP), whitened_exact=ncx2.sf(thW, 16, c*c/vr[j]), whitened_MC=np.mean((Z1**2/vr).sum(1) > thW)))
TD = pd.DataFrame(rowsD); print("\nTable D — power of residual statistics"); print(TD.round(4).to_string(index=False))
print("Max |whitened MC − exact|:", np.abs(TD.whitened_MC - TD.whitened_exact).max().round(4))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary: false alarms and power at $n_{\\mathrm{ref}} = 50$ (Part C)."),
C(r'''
print(TC[TC.n_ref == 50].pivot(index="test", columns="kind", values="rate").loc[TESTS].round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for i_, side in enumerate(['retained', 'discarded']):
    r = [r_ for r_ in rows if r_[0] == side]
    for j_, lab in enumerate(['retained test', 'discarded test', 'full test', 'Šidák union']):
        l, = ax[i_].plot([x_[1] for x_ in r], [x_[3][j_] for x_ in r], label=lab); ax[i_].scatter([x_[1] for x_ in r], [x_[2][j_] for x_ in r], s=14, color=l.get_color())
    ax[i_].set(title=f'{side} shift (lines exact, dots MC)', xlabel='standardized amplitude', ylim=(0, 1.03)); ax[i_].legend(fontsize=8)
ax[0].set_ylabel('rejection probability')
ax[2].bar(['mean baseline', 'PCA 4', 'full 20'], errors, color=["#999999", "#4C72B0", "#55A868"]); ax[2].set_ylabel('independent test MSE'); ax[2].set_title('Low-variance predictive signal')
fig.suptitle("Fig. 1 — MCI-022 as originally executed"); savefig("MCI-022_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Detection versus prediction (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for c_, col, lab in [("retained", "#4C72B0", "retained block (PCA scores)"), ("discarded", "#C44E52", "discarded block"), ("full", "#55A868", "full space")]:
    ax[0].plot(TB.raw_size, TB[c_], "o-", color=col, label=lab)
ax[0].axhline(.05, color="grey", ls=":"); ax[0].set_xscale("log"); ax[0].set_xlabel("raw shift size c (random direction)"); ax[0].set_ylabel("average exact power"); ax[0].legend(fontsize=8); ax[0].set_title("Detecting a raw shift")
ax[1].hist(100*pred_share, bins=40, color="#4C72B0", alpha=.8, label="predictive variance kept"); ax[1].hist(100*det_share, bins=40, color="#C44E52", alpha=.8, label="shift noncentrality kept")
ax[1].set_yscale("log"); ax[1].set_xlabel("% kept by the 4 retained PCs (4,000 random directions)"); ax[1].set_ylabel("count (log)"); ax[1].legend(fontsize=8); ax[1].set_title("Same PCA, opposite verdicts")
fig.suptitle("Fig. 2 — Variance retained measures prediction, not detectability"); savefig("MCI-022_fig2_duality")
'''),
interp("F2", I),
M("### Figure 3 — Estimated covariance (H2)"),
C(r'''
CT = {"retained T² (χ²)": "#4C72B0", "residual (χ²)": "#C44E52", "full (χ²)": "#DD8452", "full (exact F)": "#55A868", "residual (rank-calibrated)": "#8172B3"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for t_, col in CT.items():
    g0 = TC[(TC.kind == "null") & (TC.test == t_)]; g1 = TC[(TC.kind == "alt") & (TC.test == t_)]
    ax[0].plot(g0.n_ref, g0.rate, "o-", color=col, label=t_); ax[1].plot(g1.n_ref, g1.rate, "o-", color=col, label=t_)
ax[0].axhline(.05, color="grey", ls=":"); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("reference sample size"); ax[0].set_ylabel("false-alarm rate (log)"); ax[0].set_title("Level"); ax[0].legend(fontsize=7)
ax[1].axhline(ncx2.sf(chi2.ppf(.95, 16), 16, 16), color="#C44E52", ls=":", label="residual, known Σ"); ax[1].set_xscale("log"); ax[1].set_xlabel("reference sample size"); ax[1].set_ylabel("power"); ax[1].set_title("Power (only calibrated tests are comparable)")
fig.suptitle("Fig. 3 — 300 references × 4,000 test points per cell"); savefig("MCI-022_fig3_calibration")
'''),
interp("F3", I),
M("### Figure 4 — SPE versus whitened residual (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, lab in zip(ax, TD.direction.unique()):
    g = TD[TD.direction == lab]; a_.plot(g.raw_size, g.SPE_JM, "o-", color="#DD8452", label="SPE (Jackson–Mudholkar)"); a_.plot(g.raw_size, g.whitened_exact, "s-", color="#4C72B0", label="whitened residual (exact)")
    a_.axhline(.05, color="grey", ls=":"); a_.set_xscale("log"); a_.set_xlabel("raw shift size"); a_.set_title(lab); a_.legend(fontsize=8)
ax[0].set_ylabel("power")
fig.suptitle("Fig. 4 — Residual variances log-spaced 1 … 0.001; 400,000 draws per point"); savefig("MCI-022_fig4_spe")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: a shift orthogonal to the retained subspace is invisible to the retained test, and a low-variance coordinate can carry all the predictive signal. Added: the nominal χ² residual test is badly miscalibrated with estimated covariance, and SPE is blind to shifts along tiny-variance residual directions."),
C(r'''
print(TC[(TC.kind == "null") & (TC.n_ref.isin([30, 100]))].pivot(index="n_ref", columns="test", values="rate")[TESTS].round(3).to_string())
print(TD[TD.raw_size.isin([.2, 3])].round(3).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 2.3.5, 1.17.0, 3.10.8) matched every printed value except the version line and a last-digit floating-point difference (4 × 10⁻¹⁸) in the full-model test MSE. Part A reproduces it here.

**Strengths of the original.**
- Exact worst-case argument; exact noncentral χ² power checked by simulation.
- The predictive counterexample is evaluated on independent test data.
- Clear limitations: the original itself states that the oracle power experiment does not establish finite-sample calibration.

**Findings**
1. *Not new.* The "dual-track architecture" is standard PCA monitoring ($T^2$ plus SPE/$Q$; Jackson & Mudholkar, 1979; Qin, 2003), and the regression point is Jolliffe (1982). The original cites only Jolliffe & Cadima (2016) "for orientation".
2. *Overlap with MCI-018.* The block/union power experiment is essentially MCI-018's known-subspace analysis.
3. *Standardized units hide the main effect.* In raw units, PCA keeps about 0.03% of shift detectability while keeping 99.6% of variance.
4. *Calibration untested.* With estimated covariance the nominal residual test is badly anti-conservative; exact $F$ or rank calibration fixes this.
5. *Choice of residual statistic.* Not discussed in the original; SPE and the whitened statistic have complementary blind spots.
6. *Text-only audit statement* about MCI-021. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Part C estimates everything from reference data; calibration on a separate sample |
| Standard baseline | $T^2$/SPE monitoring with Jackson–Mudholkar limit; exact $F$ limit |
| Misses and false discoveries | Both reported for every test |
| Uncertainty, seeds, saved figures | Exact where possible; MC SE ≤ 0.0008; seeds 22, 2221–2223 |

**Limitations.**
- Gaussian data; one spectrum (plus one log-spaced residual spectrum); mean shifts only.
- No covariance changes or nonlinear structure (e.g. kernel or autoencoder compression).
- Calibration is studied for one shift; the cost of rank calibration depends on $m$.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Jackson, J. E., & Mudholkar, G. S. (1979). Control procedures for residuals associated with principal component analysis. *Technometrics, 21*(3), 341–349.
- Jolliffe, I. T. (1982). A note on the use of principal components in regression. *Journal of the Royal Statistical Society, Series C (Applied Statistics), 31*(3), 300–303. https://doi.org/10.2307/2348005
- Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. *Philosophical Transactions of the Royal Society A, 374*(2065), 20150202. https://doi.org/10.1098/rsta.2015.0202
- Qin, S. J. (2003). Statistical process monitoring: Basics and beyond. *Journal of Chemometrics, 17*(8–9), 480–502. https://doi.org/10.1002/cem.800
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic learning in a random world*. Springer.

**MCI records.** Audit: `quarantine/MCI-022/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-009 (representation dimension), MCI-018 (blind spots and calibration drift).
"""),
]
