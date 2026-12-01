from common import *

def cells(I):
    return [
identity("MCI-029", "Latent Meta-Law Discovery", "MCI-029_Latent_Meta_Law_Discovery.ipynb",
         "When family coordinates are not given, can a latent low-dimensional structure behind a collection of laws be recovered, and what can be learned about it?",
         {"pillar": "III — Expanding knowledge (latent structure of law families)",
          "provenance": "Stage 29 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-029 models each law's 10 coefficients as $c_i = \mu + Az_i + \varepsilon_i$, with a 2-dimensional latent $z$ (SDs 2 and 1), orthonormal loadings $A$ and isotropic noise σ. It recovers the latent subspace by SVD (Eckart–Young), selects the rank by the **largest ratio of adjacent singular values**, and denoises held-out laws by projection. Its correct points:
- latent axes are identifiable only up to invertible transforms;
- a nonlinear 1-D curve can have linear rank 2;
- a weak direction can be missed.

Its own numbers raise questions:
- Exact rank recovery is **non-monotone in noise**: 100%, 100%, 48.5%, 3.5%, 18.5% for σ = 0, 0.1, 0.5, 1, 2. Should more noise really help?
- At σ = 1, the "estimated rank" denoiser beats the oracle rank 2.
- The weak-direction test gives 0% recovery from scale 0.3 down.

These are symptoms of the ratio heuristic and of using *hard projection* as the denoiser.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Rank selection.* The weak latent direction is detectable only above the spiked-covariance phase transition (Baik, Ben Arous & Péché, 2005): latent-to-noise variance ratio $> \sqrt{d/N}$, i.e. σ < 1.68 here. Established selectors (Gavish–Donoho threshold, Horn's parallel analysis) recover rank 2 reliably where the signal is clear (σ ≤ 0.5), where the ratio heuristic fails about half the time. Beyond the threshold, the ratio heuristic's "rank-2 recoveries" do not recover the true weak direction. | Test |
| **H1b** | *Exact rank is the wrong target for denoising:* near the threshold, the MSE-optimal rank is 1. | Corollary |
| **H2** | *Shrink, don't project.* An eigenvalue-shrinkage (Wiener-type) denoiser with noise variance estimated from the Marchenko–Pastur median needs no rank choice. It beats projection at the oracle rank, and the original's estimated-rank projection, at every noise level, by up to half the MSE. | Test |
| **H3** | *Which axes are learnable.* PCA recovers the generating axes only when loadings are orthogonal and latent variances distinct. With oblique loadings its axes are wrong by tens of degrees. ICA (Comon, 1994) recovers oblique axes to within a few degrees when the latents are non-Gaussian, but not when they are Gaussian, the case the original's rotation-ambiguity argument covers. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
Noiseless centred coefficients $C = ZA^\top$ have rank ≤ 2, and the truncated SVD gives the best rank-$k$ approximation (Eckart & Young, 1936). $Az = (AQ)(Q^{-1}z)$ for any invertible $Q$, so axes and scales are not identified without further assumptions.

### 2.2 Detectability of a weak direction (H1)
In the spiked covariance model $\Sigma = \sigma^2 I + \sum_k \lambda_k a_ka_k^\top$, with $N$ samples in $d$ dimensions ($\gamma = d/N$), a population spike $\ell = \lambda/\sigma^2$ separates a sample eigenvalue from the noise bulk asymptotically only if $\ell > \sqrt\gamma$ (Baik et al., 2005). Here $\lambda_2 = 1$, $\gamma = 10/80$, so detection requires $\sigma < \gamma^{-1/4} \approx 1.68$. Below the threshold no method can estimate the second direction better than chance as $N, d \to \infty$; at finite size the transition is gradual.

**Selectors compared.**
- **Ratio (original):** $\arg\max_k s_k/s_{k+1}$ over $k \le 5$.
- **Gavish–Donoho:** keep $s_k > \omega(\beta)\,\mathrm{median}(s)$, with $\omega(\beta) \approx 0.56\beta^3 - 0.95\beta^2 + 1.82\beta + 1.43$ for unknown noise (Gavish & Donoho, 2014).
- **Parallel analysis:** keep components whose eigenvalue exceeds the 95th percentile of eigenvalues from column-permuted data. This is the permutation variant of Horn's (1965) method, which compared the data's eigenvalues with those of random normal data of the same size; here it is applied to the covariance matrix.

### 2.3 Shrinkage denoising (H2)
For Gaussian latents, the best linear estimate of the clean vector is $\mu + \Sigma_s(\Sigma_s + \sigma^2 I)^{-1}(x - \mu)$. With training eigenpairs $(\hat\lambda_i, v_i)$ and $\hat\sigma^2 = \mathrm{median}(\hat\lambda)/m_{\mathrm{MP}}(\gamma)$ (where $m_{\mathrm{MP}}$ is the median of the Marchenko–Pastur law), the plug-in denoiser weights each component by $w_i = \max(0,\ 1 - \hat\sigma^2/\hat\lambda_i)$. Hard projection uses $w_i \in \{0, 1\}$, which over-trusts noisy kept components and discards everything else.

### 2.4 Identifiability of axes (H3)
- **PCA** returns orthogonal eigenvectors. It equals the true loading columns only if these are orthogonal and the latent variances are distinct.
- **ICA** identifies the mixing matrix up to permutation and scale when at most one latent is Gaussian (Comon, 1994).

Recovery is measured as the mean angle between estimated and true loading columns, after optimal matching.

*Status: §2.1–2.4 established results; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: the spiked-model phase transition for the weak latent direction. Right: PCA's orthogonal axes versus oblique generating axes."),
C(SETUP),
C(r'''
import sys
from scipy.integrate import quad
from scipy.optimize import brentq
print(sys.version.split()[0], np.__version__, matplotlib.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8)); sg = np.linspace(.05, 2.5, 300); gam = 10/80
ax[0].plot(sg, 1/sg**2, label="weak spike ℓ = 1/σ²"); ax[0].axhline(np.sqrt(gam), color="#C44E52", ls="--", label="detection threshold √(d/N)"); ax[0].axvline(gam**-.25, color="grey", ls=":")
ax[0].set_yscale("log"); ax[0].set_xlabel("noise SD σ"); ax[0].set_ylabel("spike / noise variance"); ax[0].text(gam**-.25 + .03, 10, f"σ* ≈ {gam**-.25:.2f}"); ax[0].legend(fontsize=8); ax[0].set_title("When can the weak direction be seen?")
rng0 = np.random.default_rng(0); th = np.radians(60); Ao = np.array([[1, np.cos(th)], [0, np.sin(th)]]); z0 = rng0.uniform(-np.sqrt(3), np.sqrt(3), (400, 2))*[2., 1.]; x0 = z0@Ao.T
ax[1].scatter(x0[:, 0], x0[:, 1], s=4, alpha=.4, color="grey"); ev, V0 = np.linalg.eigh(np.cov(x0.T))
for k_ in range(2): ax[1].arrow(0, 0, *(3.5*Ao[:, k_]/np.linalg.norm(Ao[:, k_])), color="#55A868", width=.04, label="generating axes" if k_ == 0 else None); ax[1].arrow(0, 0, *(3.5*V0[:, k_]), color="#4C72B0", width=.04, label="PCA axes" if k_ == 0 else None)
ax[1].set_aspect("equal"); ax[1].legend(fontsize=8); ax[1].set_title("Oblique loadings: PCA axes are not the generating axes")
savefig("MCI-029_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-029 experiment (H0)
Code copied from the original (seed 29), with plot commands moved to Figure 1.
"""),
C(r'''
rng = np.random.default_rng(29)
d, r, N, T = 10, 2, 80, 200
A = np.linalg.qr(rng.normal(size=(d, r)))[0]; mu = np.linspace(-.5, .5, d)
noise_levels = [0, .1, .5, 1., 2.]; rows = []; spectra = []
for sigma in noise_levels:
    results = []; spec = []
    for trial in range(T):
        clean = mu + (rng.normal(size=(N, r))*[2., 1.])@A.T
        train = clean + sigma*rng.normal(size=clean.shape)
        mean = train.mean(0); _, s, Vt = np.linalg.svd(train - mean, full_matrices=False)
        rank = int(np.argmax(s[:5]/np.maximum(s[1:6], 1e-12)) + 1)
        test = mu + (rng.normal(size=(N, r))*[2., 1.])@A.T
        noisy = test + sigma*rng.normal(size=test.shape)
        def mse(k):
            U = Vt[:k].T; pred = mean + (noisy - mean)@U@U.T
            return np.mean((pred - test)**2)
        U = Vt[:2].T; err = np.linalg.norm(U@U.T - A@A.T, 'fro')/2
        results.append([rank == 2, err, mse(1), mse(2), mse(rank), np.mean((noisy - test)**2)])
        spec.append(s/np.sqrt(N - 1))
    rows.append(np.mean(results, axis=0)); spectra.append(np.mean(spec, axis=0))
rows = np.array(rows); spectra = np.array(spectra)
print('sigma | rank2 recovery | subspace error | rank1 MSE | rank2 MSE | estimated MSE | raw MSE')
for sig, row in zip(noise_levels, rows): print(f'{sig:4.1f}', ' '.join(f'{v:.6f}' for v in row))
assert rows[0, 0] == 1 and rows[0, 3] < 1e-25
z = rng.normal(size=(100, 2)); Q = np.array([[2., 1.], [0., .5]])
err = np.max(np.abs(z@A.T - (z@np.linalg.inv(Q).T)@(A@Q).T))
t = np.linspace(-1, 1, 101); curve = np.column_stack([t, t*t]); cr = np.linalg.matrix_rank(curve - curve.mean(0))
print('Factor transformation max error:', err, '; nonlinear curve rank:', cr)
assert err < 1e-12 and cr == 2
weak = []
for scale in [1., .3, .1, .03]:
    count = 0
    for _ in range(T):
        X = mu + (rng.normal(size=(N, r))*[2., scale])@A.T + .5*rng.normal(size=(N, d))
        s = np.linalg.svd(X - X.mean(0), compute_uv=False)
        count += np.argmax(s[:5]/np.maximum(s[1:6], 1e-12)) + 1 == 2
    weak.append(count/T)
print('Weak direction scales [1,.3,.1,.03], rank recovery:', weak)
for k in [0, 1, 2, 4]:
    M_ = A[:k]; obs = z@M_.T
    zhat = obs@np.linalg.pinv(M_).T if k else np.zeros_like(z)
    print('Observed coefficients', k, 'rank', np.linalg.matrix_rank(M_) if k else 0, 'latent MSE', np.mean((z - zhat)**2))
'''),
M(r"""
### 4.2 Part B — rank selection versus the detection limit (H1)
Seed 2921; 200 trials per noise level σ ∈ {0.1, 0.5, 1, 1.25, 1.5, 2, 2.5}; the original's model ($N$ = 80, $d$ = 10, orthonormal $A$, latent SDs 2 and 1).

For each selector: the rate of choosing rank 2, the mean selected rank, and, *when rank 2 is chosen*, the |cosine| between the second estimated direction and the true weak direction. For a random unit vector in 10 dimensions this is about 0.25. The table also reports the MSE-optimal rank among {0, 1, 2} for denoising held-out laws.
"""),
C(r'''
beta_ = d/N; lo_, hi_ = (1 - np.sqrt(beta_))**2, (1 + np.sqrt(beta_))**2
mp_pdf = lambda x_: np.sqrt((hi_ - x_)*(x_ - lo_))/(2*np.pi*beta_*x_); mp_median = brentq(lambda m_: quad(mp_pdf, lo_, m_)[0] - .5, lo_, hi_)
def r_ratio(s): return int(np.argmax(s[:5]/np.maximum(s[1:6], 1e-12)) + 1)
def r_gd(s): w_ = .56*beta_**3 - .95*beta_**2 + 1.82*beta_ + 1.43; return int((s > w_*np.median(s)).sum())
def r_pa(Xc, rng_, B_=20):
    s = np.linalg.svd(Xc, compute_uv=False); sp = np.array([np.linalg.svd(np.column_stack([rng_.permutation(Xc[:, j]) for j in range(Xc.shape[1])]), compute_uv=False) for _ in range(B_)])
    q_ = np.quantile(sp, .95, axis=0); k_ = 0
    while k_ < len(s) and s[k_] > q_[k_]: k_ += 1
    return k_
rng = np.random.default_rng(2921); rowsB = []
for sigma in [.1, .5, 1., 1.25, 1.5, 2., 2.5]:
    for trial in range(200):
        tr = mu + (rng.normal(size=(N, r))*[2., 1.])@A.T + sigma*rng.normal(size=(N, d)); m_ = tr.mean(0); Xc = tr - m_
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False); cos2 = abs(Vt[1]@A[:, 1])
        te = mu + (rng.normal(size=(N, r))*[2., 1.])@A.T; no = te + sigma*rng.normal(size=te.shape)
        mses = [np.mean((m_ + (no - m_)@Vt[:k_].T@Vt[:k_] - te)**2) for k_ in range(3)]
        for nm, k_ in [("ratio (original)", r_ratio(s)), ("Gavish–Donoho", r_gd(s)), ("parallel analysis", r_pa(Xc, rng))]:
            rowsB.append(dict(sigma=sigma, selector=nm, rank=k_, is2=k_ == 2, cos_weak_if2=cos2 if k_ == 2 else np.nan, mse_opt_rank=int(np.argmin(mses))))
TB = pd.DataFrame(rowsB)
summB = TB.groupby(["sigma", "selector"]).agg(P_rank2=("is2", "mean"), mean_rank=("rank", "mean"), cos_weak_when_rank2=("cos_weak_if2", "mean"))
print(f"Detection threshold σ* = (d/N)^(-1/4) = {beta_**-.25:.3f}")
print("Table B1 — rank selection (200 trials per σ)"); print(summB.round(3).unstack("selector").to_string())
mo = TB[TB.selector == "ratio (original)"].groupby("sigma").mse_opt_rank.value_counts(normalize=True).unstack(fill_value=0)
print("\nTable B2 — share of trials in which rank k minimises held-out MSE"); print(mo.round(3).to_string())
print("Random-direction baseline for |cos| in 10 dimensions ≈", round(np.mean(np.abs(np.random.default_rng(1).normal(size=(20000, 10))/np.linalg.norm(np.random.default_rng(1).normal(size=(20000, 10)), axis=1, keepdims=True))[:, 0]), 3))
'''),
M(r"""
### 4.3 Part C — shrinkage versus projection (H2)
Seed 2922; 200 trials per σ ∈ {0.1, 0.5, 1, 1.5, 2}. All denoisers are fitted on 80 training laws and applied to the same 80 noisy held-out laws, then scored against the clean values. Denoisers:
- raw (no denoising);
- projection with the original's ratio rank;
- projection with the Gavish–Donoho rank;
- projection at oracle rank 2;
- eigenvalue shrinkage (§2.3, no rank choice, $\hat\sigma^2$ from the Marchenko–Pastur median).
"""),
C(r'''
rng = np.random.default_rng(2922); rowsC = []
for sigma in [.1, .5, 1., 1.5, 2.]:
    for trial in range(200):
        tr = mu + (rng.normal(size=(N, r))*[2., 1.])@A.T + sigma*rng.normal(size=(N, d)); m_ = tr.mean(0)
        te = mu + (rng.normal(size=(N, r))*[2., 1.])@A.T; no = te + sigma*rng.normal(size=te.shape)
        lam, V = np.linalg.eigh(np.cov((tr - m_).T)); lam, V = lam[::-1], V[:, ::-1]; s = np.sqrt(lam*(N - 1))
        proj = lambda k_: np.mean((m_ + (no - m_)@V[:, :k_]@V[:, :k_].T - te)**2)
        s2 = np.median(lam)/mp_median; W = V@np.diag(np.maximum(0, 1 - s2/lam))@V.T
        rowsC.append(dict(sigma=sigma, raw=np.mean((no - te)**2), projection_ratio_rank=proj(r_ratio(s)), projection_GD_rank=proj(r_gd(s)), projection_oracle_rank2=proj(2),
                          shrinkage=np.mean((m_ + (no - m_)@W - te)**2), sigma_hat_ratio=np.sqrt(s2)/sigma))
TC = pd.DataFrame(rowsC); DEN = ["raw", "projection_ratio_rank", "projection_GD_rank", "projection_oracle_rank2", "shrinkage"]
summC = TC.groupby("sigma")[DEN + ["sigma_hat_ratio"]].mean(); summC["shrinkage / oracle-rank projection"] = summC.shrinkage/summC.projection_oracle_rank2
print("Table C — held-out clean-coefficient MSE (200 trials per σ)"); print(summC.round(4).to_string())
print("Shrinkage ≤ oracle projection in share of trials:", TC.assign(w=TC.shrinkage <= TC.projection_oracle_rank2).groupby("sigma").w.mean().round(3).to_dict())
'''),
M(r"""
### 4.4 Part D — can the generating axes be learned? (H3)
Seed 2923; 100 trials per cell. Loadings are either **orthogonal** (the original) or **oblique** (unit columns at 60°), in $d$ = 10, with noise σ = 0.1. Latents have SDs 2 and 1 and are Gaussian, uniform or Laplace. $N$ ∈ {80, 500}. Axis recovery error is the mean angle (degrees) between estimated and true loading columns after optimal matching:
- **PCA:** top-2 eigenvectors;
- **ICA:** FastICA with tanh nonlinearity (Hyvärinen & Oja, 2000) on the whitened top-2 scores.
"""),
C(r'''
def fastica2(Zw, rng_, it=200):
    Wm = np.linalg.qr(rng_.normal(size=(2, 2)))[0]
    for _ in range(it):
        Yv = Zw@Wm.T; g_ = np.tanh(Yv); Wn = (g_.T@Zw)/len(Zw) - np.diag((1 - g_**2).mean(0))@Wm; Uu, _, Vv = np.linalg.svd(Wn); Wm = Uu@Vv
    return Wm
def axis_err(Best, Atrue):
    Bn = Best/np.linalg.norm(Best, axis=0); An = Atrue/np.linalg.norm(Atrue, axis=0); Cm = np.clip(np.abs(An.T@Bn), 0, 1)
    return np.degrees(min(np.arccos(Cm[0, 0]) + np.arccos(Cm[1, 1]), np.arccos(Cm[0, 1]) + np.arccos(Cm[1, 0]))/2)
rng = np.random.default_rng(2923); Qd = np.linalg.qr(rng.normal(size=(d, 2)))[0]; th = np.radians(60)
LOADINGS = {"orthogonal": Qd, "oblique (60°)": Qd@np.array([[1, np.cos(th)], [0, np.sin(th)]])}
LAT = {"Gaussian": lambda n_: rng.normal(size=(n_, 2)), "uniform": lambda n_: rng.uniform(-np.sqrt(3), np.sqrt(3), (n_, 2)), "Laplace": lambda n_: rng.laplace(size=(n_, 2))/np.sqrt(2)}
rowsD = []
for ln, Atrue in LOADINGS.items():
    for dist, gen in LAT.items():
        for n_ in [80, 500]:
            for trial in range(100):
                Xc = (gen(n_)*[2., 1.])@Atrue.T + .1*rng.normal(size=(n_, d)); Xc -= Xc.mean(0)
                _, s, Vt = np.linalg.svd(Xc, full_matrices=False); V2 = Vt[:2].T; sc = s[:2]/np.sqrt(n_)
                Wm = fastica2(Xc@V2/sc, rng); Bica = V2@np.diag(sc)@Wm.T
                rowsD.append(dict(loadings=ln, latent=dist, N=n_, PCA=axis_err(V2, Atrue), ICA=axis_err(Bica, Atrue)))
TD = pd.DataFrame(rowsD); summD = TD.groupby(["loadings", "latent", "N"])[["PCA", "ICA"]].agg(["mean", "max"])
print("Table D — axis recovery error (degrees), 100 trials per cell"); print(summD.round(2).to_string())
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Part C (MSE):"),
C(r'''
print(summC[DEN].round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for sig, s in zip(noise_levels, spectra): ax[0].plot(range(1, d + 1), s, 'o-', ms=3, label=f'noise {sig}')
ax[0].set(xlabel='component', ylabel='mean singular value / √(n−1)', title='Training spectrum'); ax[0].legend(fontsize=7)
ax[1].plot(noise_levels, rows[:, 0], 'o-', label='exact rank recovery (ratio rule)'); ax[1].plot(noise_levels, rows[:, 1], 's-', label='rank-2 subspace error'); ax[1].set(xlabel='noise SD', ylim=(-.03, 1.03), title='Identification'); ax[1].legend(fontsize=7)
for j, label in enumerate(['rank 1', 'oracle rank 2', 'estimated rank', 'raw'], 2): ax[2].plot(noise_levels, rows[:, j], 'o-', label=label)
ax[2].set(xlabel='noise SD', ylabel='held-out clean MSE', title='Denoising by projection'); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-029 as originally executed"); savefig("MCI-029_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Rank selection and the detection limit (H1)"),
C(r'''
CS = {"ratio (original)": "#4C72B0", "Gavish–Donoho": "#DD8452", "parallel analysis": "#55A868"}
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for nm, col in CS.items():
    g = summB.xs(nm, level="selector"); ax[0].plot(g.index, g.P_rank2, "o-", color=col, label=nm); ax[1].plot(g.index, g.cos_weak_when_rank2, "o-", color=col, label=nm)
for a_ in ax[:2]: a_.axvline(beta_**-.25, color="grey", ls=":"); a_.set_xlabel("noise SD σ")
ax[0].set_ylabel("P(selected rank = 2)"); ax[0].legend(fontsize=8); ax[0].set_title("Selecting the true rank")
ax[1].axhline(.25, color="k", ls="--", lw=.8, label="random direction"); ax[1].set_ylabel("|cos| (2nd direction, true weak axis)"); ax[1].legend(fontsize=8); ax[1].set_title("Is a 'rank-2' answer real?")
mo.plot(kind="bar", stacked=True, ax=ax[2], color=["#999999", "#DD8452", "#4C72B0"]); ax[2].set_xlabel("noise SD σ"); ax[2].set_ylabel("share of trials"); ax[2].set_title("MSE-optimal rank for denoising"); ax[2].legend(title="rank", fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.suptitle(f"Fig. 2 — Detection threshold σ* ≈ {beta_**-.25:.2f} (dotted)"); savefig("MCI-029_fig2_rank")
'''),
interp("F2", I),
M("### Figure 3 — Shrinkage versus projection (H2)"),
C(r'''
CD = {"raw": "#CCCCCC", "projection_ratio_rank": "#4C72B0", "projection_GD_rank": "#DD8452", "projection_oracle_rank2": "#8172B3", "shrinkage": "#55A868"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for k_, col in CD.items(): ax[0].plot(summC.index, summC[k_], "o-", color=col, label=k_.replace("_", " "))
ax[0].set_yscale("log"); ax[0].set_xlabel("noise SD σ"); ax[0].set_ylabel("held-out clean MSE (log)"); ax[0].legend(fontsize=7); ax[0].set_title("Mean over 200 trials")
ax[1].plot(summC.index, summC["shrinkage / oracle-rank projection"], "o-", color="#55A868"); ax[1].axhline(1, color="grey", ls=":"); ax[1].set_xlabel("noise SD σ"); ax[1].set_ylabel("MSE ratio"); ax[1].set_title("Shrinkage ÷ oracle-rank projection")
fig.suptitle("Fig. 3 — No rank choice needed"); savefig("MCI-029_fig3_shrinkage")
'''),
interp("F3", I),
M("### Figure 4 — Axis identifiability (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, ln in zip(ax, LOADINGS):
    g = TD[(TD.loadings == ln) & (TD.N == 500)].groupby("latent")[["PCA", "ICA"]].mean().loc[["Gaussian", "uniform", "Laplace"]]
    xx_ = np.arange(3); a_.bar(xx_ - .2, g.PCA, .4, color="#4C72B0", label="PCA"); a_.bar(xx_ + .2, g.ICA, .4, color="#55A868", label="ICA"); a_.set_xticks(xx_, g.index); a_.set_title(f"{ln} loadings, N = 500")
ax[0].set_ylabel("mean axis error (degrees)"); ax[0].legend(fontsize=8)
fig.suptitle("Fig. 4 — Which latent axes can be learned"); savefig("MCI-029_fig4_axes")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: shear invariance, a nonlinear curve of linear rank 2, a missed weak direction, and partial observation. Added: the ratio rule's success beyond the threshold is spurious; PCA axes differ from oblique generating axes; Gaussian latents defeat ICA."),
C(r'''
print(summB.xs("ratio (original)", level="selector").round(3).to_string()); print(); print(TD[TD.N == 500].groupby(["loadings", "latent"])[["PCA", "ICA"]].mean().round(2).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 3.10.8) matched every printed value except the version line and four machine-precision values: two round-off errors (6.7e-16 vs 4.4e-16; latent MSE of order 1e-31 vs 1e-32, both zero in exact arithmetic) and one last-digit difference (0.5122910312930931 vs …093). Equal within tolerance (atol 1e-12, rtol 1e-6), not bit-exact. Part A reproduces it here.

**Strengths of the original.**
- Correct linear-algebra statements: Eckart–Young, invariance under invertible transforms, a nonlinear curve with linear rank 2, partial-observation identifiability.
- An oracle rank used as a diagnostic, not a selector.
- Clean held-out evaluation.

**Findings**
1. *The rank heuristic is non-standard and unreliable.* Its non-monotone recovery with noise is an artefact: beyond the threshold it selects ever larger ranks from pure noise. The Gavish–Donoho threshold is reliable where the signal is clear and tracks the MSE-optimal rank; permutation parallel analysis is not reliable in this design (Part B).
2. *Exact rank is the wrong target* for denoising near the limit.
3. *Projection is a sub-optimal denoiser;* shrinkage needs no rank choice.
4. *Identifiability is discussed only for Gaussian latents and orthogonal loadings.* Oblique loadings break PCA's axes; non-Gaussian latents allow ICA to recover them.
5. *Text-only audit statement* about MCI-028. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; the ratio rule reused in Parts B–C) |
| No oracle in selection | Selectors and shrinkage use training data only; σ estimated |
| Standard baseline | Gavish–Donoho threshold, parallel analysis, Wiener shrinkage, ICA |
| Misses and false discoveries | Under- and over-estimated ranks; spurious rank-2 answers |
| Uncertainty, seeds, saved figures | 100–200 trials per cell; seeds 29, 2921–2923 |

**Limitations.**
- Linear latent model; isotropic noise; one dimension ratio (d/N = 1/8).
- ICA is shown only in its ideal setting (independent latents, low noise).
- No nonlinear manifold learning; coefficients in comparable units.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Baik, J., Ben Arous, G., & Péché, S. (2005). Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices. *The Annals of Probability, 33*(5), 1643–1697. https://doi.org/10.1214/009117905000000233
- Comon, P. (1994). Independent component analysis, a new concept? *Signal Processing, 36*(3), 287–314. https://doi.org/10.1016/0165-1684(94)90029-9
- Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika, 1*(3), 211–218. https://doi.org/10.1007/BF02288367
- Gavish, M., & Donoho, D. L. (2014). The optimal hard threshold for singular values is 4/√3. *IEEE Transactions on Information Theory, 60*(8), 5040–5053. https://doi.org/10.1109/TIT.2014.2323359
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika, 30*(2), 179–185. https://doi.org/10.1007/BF02289447
- Hyvärinen, A., & Oja, E. (2000). Independent component analysis: Algorithms and applications. *Neural Networks, 13*(4–5), 411–430. https://doi.org/10.1016/S0893-6080(00)00026-5

**MCI records.** Audit: `quarantine/MCI-029/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-009 (Gavish–Donoho threshold, weak modes), MCI-022 (PCA and detection), MCI-028 (meta-law selection).
"""),
]
