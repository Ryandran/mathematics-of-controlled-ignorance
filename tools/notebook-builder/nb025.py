from common import *

def cells(I):
    return [
identity("MCI-025", "Structural Knowledge Transfer", "MCI-025_Structural_Knowledge_Transfer.ipynb",
         "Can a known mathematical structure reduce the data needed to discover a target law, and how should the risk of wrong transfer be controlled?",
         {"pillar": "III — Expanding knowledge (reusing structure across systems)",
          "provenance": "Stage 25 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-025 transfers a known law, the logistic template $t(z) = z(1 - z)$, to a target system. A coordinate and time change (checked by the chain rule) maps the source dynamics onto the target. Three target laws are compared:
- **matched:** $0.5\,t(z)$;
- **cubic mismatch:** $+0.5z^3$;
- **offset mismatch:** $+0.25$.

Four estimators fit noisy derivative observations:
- **transfer:** the template with one coefficient;
- **polynomial:** a cubic, four coefficients;
- **validation-gated transfer:** keep the template unless an exact χ² test on 16 validation points rejects it;
- **pooled polynomial:** the equal-acquisition benchmark.

The original concludes that transfer should be a *revisable prior, not a hard constraint*, but it implements only the hard version: accept or reject.

**Literature check.** The gated estimator is a *preliminary-test (pre-test) estimator*, whose bias and risk properties have been studied since Bancroft (1944). Its known weakness is a risk "hump" for moderate violations that the test detects only sometimes. The soft alternative, shrinking towards the template, is ridge-type regularisation (Hoerl & Kennard, 1970). "Negative transfer" is a recognised failure mode in machine learning (Pan & Yang, 2010).

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Pre-test hump.* As the mismatch grows continuously from zero, the gated estimator's risk exceeds that of the pooled polynomial by a large factor in a grey zone where the test has moderate power. This holds even when the gate refits on all data. The original's three scenarios (power 4%, 95%, 99.8%) miss this zone. | Test |
| **H2** | *Soft transfer.* Fitting template + polynomial correction, with a ridge penalty on the correction chosen by leave-one-out cross-validation on all acquired data, has a far smaller maximum risk than any gate. Near a correct template it gives up only part of the gain from transfer. | Test |
| **H3** | *Calibration.* The gate assumes the noise SD is known. If the true SD is 0.07 instead of the assumed 0.05, the gate wrongly rejects a correct template most of the time. An F-type gate, with σ estimated from training residuals, keeps exact 5% false rejection. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Transfer by coordinate change (established)
With $y = T(x)$ invertible and differentiable, and time $s = ct$, $\dot y = DT(x)F(x)/c$. The original checks this to $3.7 \times 10^{-16}$. In normalised coordinates the target law is $dz/ds = 0.5z(1 - z)$; the normalisation is supplied, not discovered.

### 2.2 Pre-test estimator (H1)
Let $\hat f_T$ be the template fit and $\hat f_P$ the polynomial fit. The gate gives
$$\hat f_G = \mathbb 1\{\text{reject}\}\,\hat f_P + \mathbb 1\{\text{accept}\}\,\hat f_T.$$
With bias $b_T(\delta)$ of the template under mismatch δ and acceptance probability $\pi(\delta)$, the risk is roughly
$$\pi(\delta)\bigl(\|b_T(\delta)\|^2 + V_T\bigr) + \bigl(1 - \pi(\delta)\bigr)V_P.$$
- When δ is small, $\pi \approx 0.95$ and the bias is small.
- When δ is large, $\pi \approx 0$.
- In between, a sizeable acceptance probability multiplies a sizeable bias: the classic pre-test hump (Bancroft, 1944).

### 2.3 Soft transfer (H2)
Fit $y \approx \beta\,t(z) + \mathbf x(z)^\top c$, penalising only the correction:
$$\min_{\beta, c}\ \|y - \beta t - Xc\|^2 + \lambda\|c\|^2.$$
- $\lambda \to \infty$ recovers transfer;
- $\lambda \to 0$ recovers the polynomial fit.

λ is chosen on a grid by exact leave-one-out residuals $e_i/(1 - H_{ii})$. This is the "revisable prior" the original recommends, implemented as continuous shrinkage instead of a binary decision.

### 2.4 Exact F-gate (H3)
Under the matched law with Gaussian noise:
- the validation quadratic form satisfies $Q/\sigma^2 \sim \chi^2_{16}$;
- the training residual sum of squares of the cubic fit satisfies $\mathrm{RSS}/\sigma^2 \sim \chi^2_{n-4}$, independently, because the template lies in the span of the cubic basis.

Hence $\dfrac{Q/16}{\mathrm{RSS}/(n - 4)} \sim F_{16,\,n-4}$ exactly, without knowing σ.

*Status: §2.1–2.4 established results applied to this setting.*
"""),
M("## 3. Conceptual illustration\nTransfer trades variance for bias; the gate switches abruptly between the two, soft transfer moves continuously."),
C(SETUP),
C(r'''
import platform, scipy
from scipy.stats import chi2, f as fdist
print('Python', platform.python_version(), 'NumPy', np.__version__, 'SciPy', scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8)); zz = np.linspace(0, 1, 200)
for d_, col in [(0, "#4C72B0"), (.15, "#DD8452"), (.5, "#C44E52")]: ax[0].plot(zz, .5*zz*(1 - zz) + d_*zz**3, color=col, label=f"target, cubic mismatch δ = {d_}")
ax[0].plot(zz, .5*zz*(1 - zz), "k:", label="transferred template 0.5·z(1−z)"); ax[0].set_xlabel("state z"); ax[0].set_ylabel("dz/ds"); ax[0].legend(fontsize=8); ax[0].set_title("Matched and mismatched targets")
lam = np.logspace(-3, 3, 200); ax[1].semilogx(lam, 1/(1 + 1/lam), color="#55A868", label="soft: weight on template (illustrative)"); ax[1].step([1e-3, 1, 1, 1e3], [0, 0, 1, 1], color="#8172B3", where="post", label="gate: all or nothing")
ax[1].set_xlabel("strength of belief in the template"); ax[1].set_ylabel("weight on transferred structure"); ax[1].legend(fontsize=8); ax[1].set_title("Hard versus soft transfer")
savefig("MCI-025_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-025 experiment (H0)
Code copied from the original (seed 25; 2,000 trials per configuration), with plot commands moved to Figure 1.
"""),
C(r'''
x = np.linspace(0, 1, 301); y = 2 + 3*x
F = x*(1 - x); G = (y - 2)/2 - (y - 2)**2/6
err = np.max(np.abs(G - 3*F/2)); print('Chain rule max discrepancy:', err); assert err < 1e-12
rng = np.random.default_rng(25); R = 2000; sigma = .05; nv = 16; alpha = .05
sizes = [8, 16, 64]; laws = ['matched', 'cubic', 'offset']; methods = ['Transfer', 'Polynomial', 'Gated', 'Pooled polynomial']
grid = np.linspace(.05, .95, 301)
def basis(z): return np.stack([np.ones_like(z), z, z*z, z**3], axis=-1)
def template(z): return z*(1 - z)
def truth(z, l): return .5*template(z) + (.5*z**3 if l == 'cubic' else .25 if l == 'offset' else 0)
results = {}; rejects = {}
for n in sizes:
    z = rng.uniform(.05, .95, (R, n)); v = rng.uniform(.05, .95, (R, nv)); et = rng.normal(0, sigma, z.shape); ev = rng.normal(0, sigma, v.shape)
    u = template(z); w = template(v); den = np.sum(u*u, axis=1); X = basis(z); W = basis(v); Z = basis(grid)
    for l in laws:
        Y = truth(z, l) + et; Yv = truth(v, l) + ev; beta = np.sum(u*Y, axis=1)/den
        pred = beta[:, None]*template(grid); e = Yv - beta[:, None]*w
        stat = (np.sum(e*e, axis=1) - np.sum(e*w, axis=1)**2/(den + np.sum(w*w, axis=1)))/sigma**2
        reject = stat > chi2.ppf(1 - alpha, nv)
        co = np.einsum('rij,rj->ri', np.linalg.pinv(X), Y); poly = co@Z.T
        poolX = np.concatenate([X, W], axis=1); poolY = np.concatenate([Y, Yv], axis=1)
        pooled = np.einsum('rij,rj->ri', np.linalg.pinv(poolX), poolY)@Z.T
        gated = np.where(reject[:, None], poly, pred)
        mse = np.stack([np.mean((q - truth(grid, l))**2, axis=1) for q in [pred, poly, gated, pooled]], axis=1)
        results[n, l] = mse; rejects[n, l] = reject.mean()
        print(f'n={n:2d} {l:7s} reject={reject.mean():.4f} median=' + str(np.round(np.median(mse, axis=0), 7)) + ' mean=' + str(np.round(mse.mean(axis=0), 7)))
assert all(np.isfinite(v_).all() for v_ in results.values())
print('Trials per configuration:', R, '; total law-training configurations:', len(results), '; method evaluations:', R*len(results)*4)
'''),
M(r"""
### 4.2 Shared simulator for Parts B–C
One function simulates $R$ trials for a cubic mismatch of size δ: $f(z) = 0.5\,t(z) + \delta z^3$, with $n$ training and 16 validation points. All estimators below see the same data. "Pooled" means fitted to all $n + 16$ observations; the gates use the same total acquisition. Integrated squared error is computed on the noiseless truth.
"""),
C(r'''
Zg = basis(grid); Tg = template(grid); Gd = np.concatenate([Tg[:, None], Zg], 1); LAMS = np.logspace(-6, 4, 21)
def simulate(delta, n=16, nv=16, R=4000, sigma=.05, sig_assumed=.05, seed=0):
    rng_ = np.random.default_rng(seed); tr = lambda z_: .5*template(z_) + delta*z_**3
    z_ = rng_.uniform(.05, .95, (R, n)); v_ = rng_.uniform(.05, .95, (R, nv)); Y_ = tr(z_) + rng_.normal(0, sigma, z_.shape); Yv_ = tr(v_) + rng_.normal(0, sigma, v_.shape)
    u_ = template(z_); w_ = template(v_); den_ = (u_*u_).sum(1); b_ = (u_*Y_).sum(1)/den_; e_ = Yv_ - b_[:, None]*w_
    Q = (e_*e_).sum(1) - (e_*w_).sum(1)**2/(den_ + (w_*w_).sum(1))
    X_ = basis(z_); co_ = np.einsum('rij,rj->ri', np.linalg.pinv(X_), Y_); rss = ((Y_ - np.einsum('rij,rj->ri', X_, co_))**2).sum(1)
    rej_chi = Q/sig_assumed**2 > chi2.ppf(.95, nv); rej_F = (Q/nv)/(rss/(n - 4)) > fdist.ppf(.95, nv, n - 4)
    A = np.concatenate([z_, v_], 1); YA = np.concatenate([Y_, Yv_], 1); TA = template(A); XA = basis(A)
    pt = ((TA*YA).sum(1)/(TA*TA).sum(1))[:, None]*Tg; pp = np.einsum('rij,rj->ri', np.linalg.pinv(XA), YA)@Zg.T; ptr = b_[:, None]*Tg; ppo = co_@Zg.T
    D = np.concatenate([TA[..., None], XA], 2); best = np.full(R, np.inf); soft = np.zeros((R, len(grid))); lam_pick = np.zeros(R)
    for lam_ in LAMS:
        Minv = np.linalg.inv(np.einsum('rmi,rmj->rij', D, D) + np.diag([0, lam_, lam_, lam_, lam_])); coef = np.einsum('rij,rmj,rm->ri', Minv, D, YA)
        H = np.einsum('rmi,rij,rmj->rm', D, Minv, D); loo = (((YA - np.einsum('rmi,ri->rm', D, coef))/(1 - H))**2).mean(1); up = loo < best
        best[up] = loo[up]; soft[up] = (coef@Gd.T)[up]; lam_pick[up] = lam_
    est = {"transfer (pooled)": pt, "polynomial (pooled)": pp, "gate, original (training fits)": np.where(rej_chi[:, None], ppo, ptr),
           "gate, refit on pooled data": np.where(rej_chi[:, None], pp, pt), "gate, F-test (training fits)": np.where(rej_F[:, None], ppo, ptr), "soft transfer (LOO ridge)": soft}
    tg = tr(grid); ise = {k_: ((p_ - tg)**2).mean(1) for k_, p_ in est.items()}
    return {k_: v__.mean() for k_, v__ in ise.items()}, {k_: v__.std(ddof=1)/np.sqrt(R) for k_, v__ in ise.items()}, rej_chi.mean(), rej_F.mean(), np.median(lam_pick)
print("Simulator ready; estimators:", list(simulate(0, R=50)[0]))
'''),
M(r"""
### 4.3 Part B — continuous mismatch: pre-test hump and soft transfer (H1, H2)
Seed `[2521, k]` for the k-th value of δ; 21 values of δ from 0 to 0.5; $n$ = 16; 4,000 trials each. Noise SD 0.05, known to the χ² gate.
"""),
C(r'''
deltas = np.round(np.linspace(0, .5, 21), 3); rowsB = []
for k_, d_ in enumerate(deltas):
    m_, s_, rc, rf, lp = simulate(d_, seed=[2521, k_]); rowsB.append({"delta": d_, "reject_chi2": rc, "reject_F": rf, "median_lambda": lp} | m_ | {f"SE {a_}": b_ for a_, b_ in s_.items()})
TB = pd.DataFrame(rowsB); EST = ["transfer (pooled)", "polynomial (pooled)", "gate, original (training fits)", "gate, refit on pooled data", "gate, F-test (training fits)", "soft transfer (LOO ridge)"]
print("Table B1 — mean integrated squared error ×10⁴ (n = 16, + 16 validation)"); print((TB.set_index("delta")[["reject_chi2"] + EST].assign(**{e_: TB.set_index("delta")[e_]*1e4 for e_ in EST})).round(3).to_string())
env = TB[["transfer (pooled)", "polynomial (pooled)"]].min(axis=1)
mx = pd.DataFrame({"max risk ×10⁴": TB[EST].max()*1e4, "δ at max": [TB.delta[TB[e_].idxmax()] for e_ in EST], "max ratio to oracle choice": TB[EST].div(env, axis=0).max(), "risk at δ = 0 ×10⁴": TB.loc[0, EST]*1e4})
print("\nTable B2 — worst case over δ ∈ [0, 0.5]; 'oracle choice' = better of pooled transfer and pooled polynomial at each δ"); print(mx.round(3).to_string())
print("Largest SE over δ, per estimator (×10⁴):", {e_: round(TB[f"SE {e_}"].max()*1e4, 3) for e_ in EST})
'''),
M(r"""
### 4.4 Part C — noise SD not as assumed (H3)
Seed `[2522, k]`; matched law (δ = 0); $n$ = 16; 4,000 trials. The χ² gate assumes σ = 0.05; the true σ varies over 0.03, 0.04, 0.05, 0.06, 0.07 and 0.10. The F-gate needs no σ.
"""),
C(r'''
rowsC = []
for k_, s_ in enumerate([.03, .04, .05, .06, .07, .10]):
    m_, se_, rc, rf, _ = simulate(0., sigma=s_, seed=[2522, k_])
    rowsC.append(dict(true_sigma=s_, false_reject_chi2=rc, false_reject_F=rf, risk_gate_chi2=m_["gate, original (training fits)"], risk_gate_F=m_["gate, F-test (training fits)"], risk_transfer_training=None))
TC = pd.DataFrame(rowsC).drop(columns="risk_transfer_training")
print("Table C — correct template, wrong assumed noise SD (assumed 0.05)"); print(TC.round(5).to_string(index=False))
print("SE of a 5% rejection rate with 4,000 trials ≈", round(np.sqrt(.05*.95/4000), 4))
'''),
M("## 5. Results tables\nTables A–C are printed above. Summary of the worst-case comparison (Part B):"),
C(r'''
print(mx[["max risk ×10⁴", "risk at δ = 0 ×10⁴", "max ratio to oracle choice"]].round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
for ax_, l in zip(axes[:3], laws):
    for j, method in enumerate(methods): ax_.plot(sizes, [np.median(results[n, l][:, j]) for n in sizes], marker='o', label=method)
    ax_.set_title(f"{l} (median ISE)"); ax_.set_yscale('log'); ax_.set_xlabel('training observations')
axes[0].set_ylabel('median integrated squared error'); axes[2].legend(fontsize=7)
for l in laws: axes[3].plot(sizes, [rejects[n, l] for n in sizes], marker='o', label=l)
axes[3].axhline(.05, ls='--', color="grey", label='nominal'); axes[3].set(ylim=(0, 1.05), xlabel='training observations', ylabel='rejection rate', title='Validation gate'); axes[3].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-025 as originally executed"); savefig("MCI-025_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Pre-test hump (H1)"),
C(r'''
CE_ = {"transfer (pooled)": "#4C72B0", "polynomial (pooled)": "#999999", "gate, original (training fits)": "#8172B3", "gate, refit on pooled data": "#DD8452", "gate, F-test (training fits)": "#C44E52", "soft transfer (LOO ridge)": "#55A868"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for e_ in ["transfer (pooled)", "polynomial (pooled)", "gate, original (training fits)", "gate, refit on pooled data"]: ax[0].plot(TB.delta, 1e4*TB[e_], "o-", ms=3, color=CE_[e_], label=e_)
ax[0].set_yscale("log"); ax[0].set_xlabel("cubic mismatch δ"); ax[0].set_ylabel("mean ISE ×10⁴ (log)"); ax[0].legend(fontsize=8); ax[0].set_title("Gate risk exceeds both pure strategies' envelope")
ax[1].plot(TB.delta, TB.reject_chi2, "o-", ms=3, color="#8172B3", label="χ² gate rejection rate"); ax[1].axhline(.05, color="grey", ls=":")
for xv, tx in [(0, "original 'matched'"), (.5, "original 'cubic'")]: ax[1].axvline(xv, color="k", ls="--", lw=.8); ax[1].text(xv + (.01 if xv == 0 else -.14), .5, tx, fontsize=7)
ax[1].axvspan(.075, .275, color="#DD8452", alpha=.12, label="grey zone (power 10–90%)"); ax[1].set_xlabel("cubic mismatch δ"); ax[1].set_ylabel("probability of rejecting the template"); ax[1].legend(fontsize=8); ax[1].set_title("Grey zone of moderate power")
fig.suptitle("Fig. 2 — The original's three scenarios skip the grey zone"); savefig("MCI-025_fig2_pretest")
'''),
interp("F2", I),
M("### Figure 3 — Soft transfer (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for e_ in ["transfer (pooled)", "polynomial (pooled)", "gate, refit on pooled data", "soft transfer (LOO ridge)"]: ax[0].plot(TB.delta, 1e4*TB[e_], "o-", ms=3, color=CE_[e_], label=e_)
ax[0].set_yscale("log"); ax[0].set_xlabel("cubic mismatch δ"); ax[0].set_ylabel("mean ISE ×10⁴ (log)"); ax[0].legend(fontsize=8); ax[0].set_title("Risk across mismatch")
ax[1].barh(mx.index, mx["max risk ×10⁴"], color=[CE_[e_] for e_ in mx.index]); ax[1].set_xscale("log"); ax[1].set_xlabel("worst-case mean ISE over δ ×10⁴ (log)"); ax[1].set_title("Maximum risk")
fig.suptitle("Fig. 3 — Transfer as a prior: shrink, do not switch"); savefig("MCI-025_fig3_soft")
'''),
interp("F3", I),
M("### Figure 4 — Calibration of the gate (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(TC.true_sigma, TC.false_reject_chi2, "o-", color="#8172B3", label="χ² gate (assumes σ = 0.05)"); ax[0].plot(TC.true_sigma, TC.false_reject_F, "s-", color="#C44E52", label="F gate (σ estimated)")
ax[0].axhline(.05, color="grey", ls=":"); ax[0].axvline(.05, color="grey", ls="--", lw=.8); ax[0].set_xlabel("true noise SD"); ax[0].set_ylabel("false rejection of a correct template"); ax[0].legend(fontsize=8); ax[0].set_title("Level")
ax[1].plot(TC.true_sigma, 1e4*TC.risk_gate_chi2, "o-", color="#8172B3", label="χ² gate"); ax[1].plot(TC.true_sigma, 1e4*TC.risk_gate_F, "s-", color="#C44E52", label="F gate")
ax[1].set_yscale("log"); ax[1].set_xlabel("true noise SD"); ax[1].set_ylabel("mean ISE ×10⁴ (log)"); ax[1].legend(fontsize=8); ax[1].set_title("Consequence for the estimate")
fig.suptitle("Fig. 4 — Matched law, n = 16, 4,000 trials per point"); savefig("MCI-025_fig4_calibration")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: a nonlinear coordinate change alters the apparent functional family (logit makes logistic growth constant); non-invertible maps have no single-valued target law; finite data admit many laws. Added: a correctly calibrated gate still has a risk hump; a mis-calibrated gate rejects correct structure."),
C(r'''
print(TB.loc[TB.delta.isin([0, .1, .15, .2, .5]), ["delta", "reject_chi2", "gate, refit on pooled data", "polynomial (pooled)", "soft transfer (LOO ridge)"]].assign(**{c_: lambda d, c_=c_: (1e4*d[c_]).round(3) for c_ in ["gate, refit on pooled data", "polynomial (pooled)", "soft transfer (LOO ridge)"]}).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Exact chain-rule check.
- An exact validation test that accounts for coefficient estimation error (Sherman–Morrison), with nominal false rejection confirmed (4.3–4.4%).
- An equal-acquisition benchmark (pooled polynomial); median and mean risk both reported.
- A clear statement that normalisation and template are supplied, not discovered.

**Findings**
1. *Three scenarios at the extremes of test power* (4%, 95%, 99.8%) hide the pre-test grey zone where the gate is worst.
2. *The gate refits on training data only after deciding,* wasting the validation data. Even refitting on all data does not remove the hump.
3. *The recommended "revisable prior" is not implemented.* Soft transfer (ridge towards the template, LOO-tuned) is a direct implementation.
4. *Known-σ assumption.* The gate's level depends on it; an F-gate removes the dependence.
5. *Not new:* pre-test estimators (Bancroft, 1944), ridge shrinkage (Hoerl & Kennard, 1970), negative transfer (Pan & Yang, 2010).
6. *Text-only audit statement* about MCI-024. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; the gate re-implemented identically in Parts B–C) |
| No oracle in selection | λ chosen by LOO on acquired data; gates use validation only; truth used only for evaluation |
| Standard baseline | Pooled polynomial and pooled transfer at equal acquisition |
| Misses and false discoveries | False rejections (Part C) and missed mismatches (acceptance rate, Part B) |
| Uncertainty, seeds, saved figures | SE reported; seeds 25, 2521, 2522 |

**Limitations.**
- Derivatives observed directly; one template, one mismatch direction (cubic) for the continuous study, one training size.
- Gaussian noise; normalisation supplied.
- The ridge penalty shrinks the correction towards zero in the monomial basis, a choice not optimised here.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Bancroft, T. A. (1944). On biases in estimation due to the use of preliminary tests of significance. *The Annals of Mathematical Statistics, 15*, 190–204.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.2307/1267351
- Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering, 22*(10), 1345–1359. https://doi.org/10.1109/TKDE.2009.191

**MCI records.** Audit: `quarantine/MCI-025/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-005 (representation expansion), MCI-013 (hypothesis generation), MCI-014 (selection effects), MCI-022 (calibration with estimated variance).
"""),
]
