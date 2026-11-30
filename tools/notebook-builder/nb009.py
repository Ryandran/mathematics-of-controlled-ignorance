from common import *

def cells(I):
    return [
identity("MCI-009", "Minimum Predictive Representation Dimension", "MCI-009_Minimum_Predictive_Representation_Dimension.ipynb",
         "How many state dimensions does an observed process need, and can that number be read reliably from data?",
         {"pillar": "I — Quantifying what a representation lacks",
          "provenance": "Stage 9 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-008 showed that predictive information from the past signals that something is missing, but not how much. MCI-009 asks for the **number of state dimensions** an observed signal requires. For noise-free linear dynamics the answer is classical realization theory: the rank of the Hankel matrix of the output equals the dimension of the minimal (observable, excited) state. Ho and Kalman (1966) gave the construction. The original cites them correctly and labels the work as established theory.

The test signal is the sum of two sinusoids (state dimension 4), with the second either strong (amplitude 0.7) or weak (0.015). The original estimates rank by keeping singular values above **5% of the largest**, and calls this "a deliberately simple heuristic". It then describes the prediction error of autoregressions of order 1–8, without selecting an order.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | The 5% cutoff fails because it ignores the noise scale. A noise-calibrated threshold (Gavish & Donoho, 2014) recovers rank 4 for the strong signal at every tested noise level, rarely reports structure in pure noise, and detects the weak mode exactly where theory predicts: when its singular values exceed the noise threshold. | Main test |
| **H2** | A predictively selected autoregressive order (BIC, training data only) does not estimate the state dimension under noise. | Test |
| **H3** | "Minimum dimension" is a property of the system *together with* the criterion, the noise level and the data length, not of the system alone. | Synthesis |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Realization (established)
For $z_{t+1} = A z_t$, $y_t = C z_t$, the $L\times K$ Hankel matrix $H_{ij} = y_{i+j}$ factors as $\mathcal O_L \mathcal R_K$, so $\operatorname{rank} H \le d$, with equality when the system is observable, all modes are excited and $L, K$ are large enough (Ho & Kalman, 1966). Here $L = 32$ and $K = 129$ ($n = 160$ samples).

### 2.2 Singular values of a sinusoid in a Hankel matrix
A sinusoid $a\cos(\omega t + \phi)$ contributes two singular values. For $L, K$ much larger than $1/\omega$ each is approximately
$$s \approx \frac{a}{2}\sqrt{LK}.$$
For $a = 0.015$ this gives about 0.48, which matches the original's exact values (0.485 and 0.474). The 5% cutoff (1.65 for these signals) therefore discards the weak mode even **without** noise.

### 2.3 Noise scale
With independent noise of standard deviation $\sigma$, the singular values of an $L\times K$ matrix of i.i.d. noise concentrate below the bulk edge $\sigma(\sqrt L + \sqrt K) \approx 17.0\,\sigma$. A Hankel matrix repeats each noise value along anti-diagonals, so its entries are not independent, and this edge is only an approximation. The 5% cutoff is fixed at about 1.65. Pure-noise singular values exceed it once $\sigma \gtrsim 0.1$. This explains the original's median rank of 27–32 at $\sigma \ge 0.2$.

### 2.4 Noise-calibrated threshold (established)
Gavish and Donoho (2014) derive the optimal hard threshold for singular values with unknown noise level:
$$\hat\tau = \omega(\beta)\, y_{\mathrm{med}}, \qquad \beta = L/K,$$
where $y_{\mathrm{med}}$ is the median singular value. Here $\omega(\beta) = \lambda^*(\beta)/\sqrt{\mu_\beta}$, with $\lambda^*(\beta) = \sqrt{2(\beta+1) + 8\beta/\big(\beta+1+\sqrt{\beta^2+14\beta+1}\big)}$ and $\mu_\beta$ the median of the Marchenko–Pastur law. We compute $\omega$ numerically (it equals 2.858 for square matrices, the paper's value). The rule assumes i.i.d. noise; its behaviour on Hankel matrices is tested here, not assumed.

**Prediction for the weak mode.** The threshold is approximately $\lambda^*(\beta)\sqrt K\,\sigma \approx 19.9\,\sigma$, so the weak mode (0.48) should be detected only for $\sigma \lesssim 0.024$.

### 2.5 Autoregressive order is not state dimension under noise
Without noise, a sum of two sinusoids satisfies an exact order-4 recurrence. Observation noise turns it into an ARMA(4,4) process, which has an infinite autoregressive representation (Box, Jenkins & Reinsel, 2008). Predictive AR order selection then depends on noise and sample size.

*Status: §2.1, 2.4, 2.5 established; §2.2–2.3 standard approximations, checked numerically below.*
"""),
M("## 3. Conceptual illustration\nLeft: the two signals. Right: their noise-free Hankel spectra against the original 5% cutoff and the approximate noise edge at σ = 0.05 and σ = 0.2."),
C(SETUP),
C(r'''
from numpy.lib.stride_tricks import sliding_window_view
from scipy.integrate import quad
from scipy.optimize import brentq
import scipy; print("SciPy", scipy.__version__)
def omega(beta):                                          # Gavish & Donoho (2014): unknown-noise hard-threshold coefficient
    lam = np.sqrt(2*(beta + 1) + 8*beta/((beta + 1) + np.sqrt(beta*beta + 14*beta + 1)))
    lo, hi = (1 - np.sqrt(beta))**2, (1 + np.sqrt(beta))**2
    dens = lambda x: np.sqrt((hi - x)*(x - lo))/(2*np.pi*beta*x)
    return lam/np.sqrt(brentq(lambda m: quad(dens, lo, m)[0] - .5, lo + 1e-12, hi))
L, n = 32, 160; K = n - L + 1; BETA = L/K; OMEGA = omega(BETA)
print(f"L = {L}, K = {K}, beta = {BETA:.4f}, omega(beta) = {OMEGA:.4f}; check omega(1) = {omega(1.0):.4f}")
tt = np.arange(n); strong0 = np.cos(.37*tt) + .7*np.sin(.81*tt); weak0 = np.cos(.37*tt) + .015*np.sin(.81*tt)
hk = lambda y: sliding_window_view(y, L).T; svs = lambda y: np.linalg.svd(hk(y), compute_uv=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(tt[:80], strong0[:80], label="strong (second amplitude 0.7)"); ax[0].plot(tt[:80], weak0[:80], label="weak (second amplitude 0.015)", alpha=.8)
ax[0].set_xlabel("t"); ax[0].set_ylabel("y"); ax[0].legend(fontsize=8); ax[0].set_title("Observed signals (noise-free)")
for y, lab in [(strong0, "strong"), (weak0, "weak")]: ax[1].semilogy(range(1, 9), svs(y)[:8] + 1e-16, "o-", label=lab)
ax[1].axhline(.05*svs(strong0)[0], color="k", ls="--", label="original 5% cutoff")
for sg, c in [(.05, "#55A868"), (.2, "#C44E52")]: ax[1].axhline(sg*(np.sqrt(L) + np.sqrt(K)), color=c, ls=":", label=f"approx. noise edge, σ = {sg}")
ax[1].set_ylim(1e-3, 100); ax[1].set_xlabel("Singular value index"); ax[1].set_ylabel("Singular value"); ax[1].legend(fontsize=7); ax[1].set_title("Hankel spectra and thresholds")
savefig("MCI-009_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-009 experiment (H0)
Code copied from the original (seed 9): exact Hankel ranks, 200-trial rank Monte Carlo, and AR prediction curves (100 trials).
"""),
C(r'''
rng = np.random.default_rng(9)
t = np.arange(160)
strong = np.cos(.37*t) + .7*np.sin(.81*t); weak = np.cos(.37*t) + .015*np.sin(.81*t)
single = np.cos(.37*t); aliased = np.cos(np.pi*t)
series = {'two oscillators': strong, 'weak second oscillator': weak, 'unobserved second oscillator': single, 'aliased oscillator': aliased}
def hankel(y, L=32): return sliding_window_view(y, L).T
def sv(y): return np.linalg.svd(hankel(y), compute_uv=False)
for name, y in series.items():
    s = sv(y); print(name, 'rank', np.sum(s > s[0]*1e-10), 'first 6', np.round(s[:6], 5))
rows = []
for sigma in [0, .01, .05, .2, .5]:
    for j in range(200):
        e = rng.normal(0, sigma, len(t))
        for name, y in [('strong', strong), ('weak', weak)]:
            s = sv(y + e); rank = int(np.sum(s > .05*s[0])); rows.append((sigma, j, name, rank, rank == 4))
dfA = pd.DataFrame(rows, columns=['sigma', 'trial', 'signal', 'rank', 'correct'])
summaryA = dfA.groupby(['sigma', 'signal']).agg(rank4=('correct', 'mean'), median_rank=('rank', 'median')).reset_index()
print("\nTable A1 — Original rank Monte Carlo (5% cutoff)"); print(summaryA.to_string(index=False))
rows = []
for sigma in [0, .05, .2]:
    for j in range(100):
        e = rng.normal(0, sigma, len(t))
        for name, y in [('strong', strong), ('weak', weak)]:
            obs = y + e
            for k in range(1, 9):
                ix = np.arange(8, len(t)); X = np.column_stack([obs[ix - l] for l in range(1, k + 1)])
                b = np.linalg.lstsq(X[ix < 100], obs[ix[ix < 100]], rcond=1e-10)[0]
                rows.append((sigma, j, name, k, np.mean((X[ix >= 100]@b - y[ix[ix >= 100]])**2)))
predA = pd.DataFrame(rows, columns=['sigma', 'trial', 'signal', 'order', 'mse'])
meansA = predA.groupby(['sigma', 'signal', 'order']).mse.mean().reset_index()
print("\nTable A2 — Original AR prediction curves (clean-target test MSE)"); print(meansA.pivot(index=['signal', 'order'], columns='sigma', values='mse').to_string())
assert np.linalg.matrix_rank(hankel(strong), tol=1e-8) == 4 and np.linalg.matrix_rank(hankel(weak), tol=1e-8) == 4
assert np.linalg.matrix_rank(hankel(single), tol=1e-8) == 2 and np.linalg.matrix_rank(hankel(aliased), tol=1e-8) == 1
'''),
M(r"""
### 4.2 Part B1 — rank rules compared, with a pure-noise control (H1)
Seed 909; 200 noise realizations per signal and noise level (the same noise draw for all signals in a trial). Rules:
- `5% cutoff (original)`;
- `Gavish–Donoho` (§2.4), with a numerical floor of 10⁻¹⁰ × the largest singular value for the noise-free case;
- `largest gap`: the index of the largest ratio $s_i/s_{i+1}$ among the first 12.

A **pure-noise** series (no signal) is included as a control. Any rank above 0 there is a false discovery.
"""),
C(r'''
rng = np.random.default_rng(909); SIG = {"strong": strong0, "weak": weak0, "noise only": np.zeros(n)}
def rank_rules(s):
    gd = int(np.sum(s > max(OMEGA*np.median(s), 1e-10*s[0]))) if s[0] > 0 else 0
    r = s[:13]/np.maximum(s[1:14], 1e-300); gap = int(np.argmax(r[:12]) + 1) if s[0] > 0 else 0
    return {"5% cutoff (original)": int(np.sum(s > .05*s[0])) if s[0] > 0 else 0, "Gavish–Donoho": gd, "largest gap": gap}
rows = []
for sigma in [0, .005, .01, .02, .03, .05, .1, .2, .5]:
    for j in range(200):
        e = rng.normal(0, sigma, n)
        for name, y in SIG.items():
            for rule, r in rank_rules(svs(y + e)).items(): rows.append(dict(sigma=sigma, signal=name, rule=rule, rank=r))
RB = pd.DataFrame(rows); RULES = ["5% cutoff (original)", "Gavish–Donoho", "largest gap"]
target = {"strong": 4, "weak": 4, "noise only": 0}
RB["correct"] = RB.apply(lambda r: r["rank"] == target[r["signal"]], axis=1); RB["rank2"] = RB["rank"] == 2
acc = RB.pivot_table(index=["signal", "sigma"], columns="rule", values="correct")[RULES]*100
med = RB.pivot_table(index=["signal", "sigma"], columns="rule", values="rank", aggfunc="median")[RULES]
print("Table B1 — % of trials with the true rank (4 for signals, 0 for pure noise)"); print(acc.round(1).to_string())
print("\nMedian estimated rank"); print(med.to_string())
print(f"\nPredicted weak-mode detection limit for Gavish–Donoho: sigma ≈ {svs(weak0)[2]/(OMEGA*np.median(np.linalg.svd(np.random.default_rng(0).normal(0, 1, (L, K)), compute_uv=False))):.4f} (i.i.d.-noise approximation)")
'''),
M(r"""
### 4.3 Part B2 — predictive order selection (H2)
Seed 919; 200 trials. Autoregressions of order 1–12 are fitted on the first 100 samples (targets from index 12 onward), and the order is chosen by BIC on the **training** residuals only. Residual sums below 10⁻²⁴ of the target energy are treated as exact fits (equal), so that floating-point noise cannot decide among exact noise-free models. The selected model is evaluated by one-step prediction of the final 60 samples against the clean target, as in the original. We report the distribution of selected orders and the test error of the selected model.
"""),
C(r'''
rng = np.random.default_rng(919); P = 12
rows = []
for sigma in [0, .01, .05, .2, .5]:
    for j in range(200):
        e = rng.normal(0, sigma, n)
        for name, y in [("strong", strong0), ("weak", weak0)]:
            obs = y + e; ix = np.arange(P, n); tr, te = ix < 100, ix >= 100
            best = None
            for k in range(1, P + 1):
                X = np.column_stack([obs[ix - l] for l in range(1, k + 1)])
                b = np.linalg.lstsq(X[tr], obs[ix[tr]], rcond=1e-10)[0]; rss = max(np.sum((X[tr]@b - obs[ix[tr]])**2), 1e-24*np.sum(obs[ix[tr]]**2)); m = tr.sum()   # floor: exact fits are ties
                bic = m*np.log(max(rss/m, 1e-300)) + k*np.log(m)
                if best is None or bic < best[0]: best = (bic, k, np.mean((X[te]@b - y[ix[te]])**2))
            rows.append(dict(sigma=sigma, signal=name, order=best[1], test_mse=best[2]))
RO = pd.DataFrame(rows)
print("Table B2 — BIC-selected AR order (training data only)")
print(RO.groupby(["signal", "sigma"]).order.agg(median="median", q25=lambda v: v.quantile(.25), q75=lambda v: v.quantile(.75), pct_order4=lambda v: 100*np.mean(v == 4)).round(1).to_string())
print("\nTest MSE of the BIC-selected model (clean target)"); print(RO.groupby(["signal", "sigma"]).test_mse.mean().unstack(0).to_string())
'''),
M("## 5. Results tables\nTables A1–A2, B1 and B2 are printed above. The summary shows, for each noise level, the 'dimension' each criterion reports for the same weak-mode signal."),
C(r'''
summ = pd.DataFrame({"exact Hankel rank (noise-free)": [4]*5,
                     "5% cutoff, median": [med.loc[("weak", s), "5% cutoff (original)"] for s in [0, .01, .05, .2, .5]],
                     "Gavish–Donoho, median": [med.loc[("weak", s), "Gavish–Donoho"] for s in [0, .01, .05, .2, .5]],
                     "BIC AR order, median": [RO[(RO.signal == "weak") & (RO.sigma == s)].order.median() for s in [0, .01, .05, .2, .5]]},
                    index=pd.Index([0, .01, .05, .2, .5], name="sigma"))
print("Summary — 'minimum dimension' of the weak-mode signal under different criteria"); print(summ.to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for name, g in summaryA.groupby("signal"): ax[0].plot(g.sigma, g.rank4, marker="o", label=name)
ax[0].set_xlabel("Noise σ"); ax[0].set_ylabel("Fraction rank = 4"); ax[0].set_ylim(-.03, 1.03); ax[0].legend(); ax[0].set_title("5% cutoff rank recovery")
for name, g in summaryA.groupby("signal"): ax[1].plot(g.sigma, g.median_rank, marker="s", label=name)
ax[1].set_xlabel("Noise σ"); ax[1].set_ylabel("Median estimated rank"); ax[1].legend(); ax[1].set_title("Median rank (true value 4)")
fig.suptitle("Fig. 1 — MCI-009 as originally executed"); savefig("MCI-009_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Rank rules across noise levels (H1)"),
C(r'''
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for a, sname in zip(axes, ["strong", "weak", "noise only"]):
    for rule in RULES: a.plot(acc.loc[sname].index, acc.loc[sname][rule], marker="o", label=rule)
    a.set_xscale("symlog", linthresh=.005); a.set_xlabel("Noise σ (symlog)"); a.set_title(f"{sname} (true rank {target[sname]})"); a.set_ylim(-3, 103)
axes[1].axvline(.024, color="crimson", ls=":", lw=1); axes[1].text(.026, 50, "predicted\nlimit", color="crimson", fontsize=8)
axes[0].set_ylabel("% trials with true rank"); axes[0].legend(fontsize=8)
fig.suptitle("Fig. 2 — Rank recovery by rule, 200 trials per point"); savefig("MCI-009_fig2_rank_rules")
'''),
interp("F2", I),
M("### Figure 3 — Predictive order is not state dimension (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4))
pos = 0; ticks = []
for sname, c in [("strong", "#4C72B0"), ("weak", "#DD8452")]:
    data = [RO[(RO.signal == sname) & (RO.sigma == s)].order for s in [0, .01, .05, .2, .5]]
    bp = ax.boxplot(data, positions=np.arange(5) + (0 if sname == "strong" else .35), widths=.3, patch_artist=True)
    for b in bp["boxes"]: b.set_facecolor(c); b.set_alpha(.6)
ax.axhline(4, color="k", ls="--", lw=.8, label="state dimension 4"); ax.set_xticks(np.arange(5) + .175, ["0", "0.01", "0.05", "0.2", "0.5"])
ax.set_xlabel("Noise σ"); ax.set_ylabel("BIC-selected AR order"); ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#4C72B0", alpha=.6), plt.Rectangle((0, 0), 1, 1, color="#DD8452", alpha=.6), ax.lines[-1]], labels=["strong", "weak", "state dimension 4"], fontsize=8)
ax.set_title("Fig. 3 — Selected predictive order, 200 trials per box"); savefig("MCI-009_fig3_ar_order")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's exact counterexamples (Part A): an **unobserved** second oscillator (rank 2) and an **aliased** oscillator sampled at frequency π (rank 1). No output-only rule can recover what the output does not contain. Below, a further one: the same *physical* two-oscillator system, sampled at a frequency where the second oscillator aliases onto the first."),
C(r'''
same = np.cos(.37*tt) + .7*np.cos((2*np.pi - .37)*tt)            # second frequency aliases exactly onto the first after sampling
s = svs(same); print("Second oscillator at 2π − 0.37 rad/sample: exact Hankel rank =", int(np.sum(s > s[0]*1e-10)), "| first 4 singular values:", np.round(s[:4], 4))
print("Gavish–Donoho rank at σ = 0.05:", rank_rules(svs(same + np.random.default_rng(1).normal(0, .05, n)))["Gavish–Donoho"])
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5; original NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3) matched every printed value exactly except the version line. The displayed AR-error table also differs in floating-point round-off for its noise-free entries, which are about 10⁻²⁸ to 10⁻³⁰, i.e. numerically zero; this was found by the computed check of decision D-012. Part A reproduces it here.

**Strengths of the original.**
- It correctly identifies the theory as established and cites Ho and Kalman (1966) and Ljung (1999).
- It gives exact counterexamples (unobserved and aliased modes).
- It states that the 5% rule is a heuristic and that its prediction curves are descriptive, not a selected-model claim.

**Findings**
1. *The cutoff is not scaled to noise.* It discards a genuine noise-free mode, and above σ ≈ 0.1 it counts noise as structure (median rank 27–32).
2. *No calibrated rank rule or order-selection baseline.* The original suggests validation-based selection but does not carry it out.
3. *Carried-over audit claim.* The second cell states "MCI-008 executed successfully; stream outputs identical: True", but no code performs this check. The same pattern appeared in MCI-007 and MCI-008.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes: BIC on training data; thresholds from the data; clean target used for evaluation only |
| Standard baseline | Gavish–Donoho hard threshold; BIC AR order |
| Truth outside the representation | Unobserved and aliased modes |
| Misses and false discoveries | True-rank rates for signals; false-structure rate on pure noise |
| Uncertainty, seeds, saved figures | Yes |

**Limitations.** One pair of frequencies and amplitudes; a single Hankel shape (L = 32); i.i.d. Gaussian measurement noise; the Gavish–Donoho rule is applied outside its i.i.d. assumption (Hankel structure); no subspace or maximum-likelihood state-space identification.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Box, G. E. P., Jenkins, G. M., & Reinsel, G. C. (2008). *Time series analysis: Forecasting and control* (4th ed.). Wiley.
- Gavish, M., & Donoho, D. L. (2014). The optimal hard threshold for singular values is 4/√3. *IEEE Transactions on Information Theory, 60*(8), 5040–5053. https://doi.org/10.1109/TIT.2014.2323359
- Ho, B. L., & Kalman, R. E. (1966). Effective construction of linear state-variable models from input/output functions. *Regelungstechnik, 14*, 545–548.
- Ljung, L. (1999). *System identification: Theory for the user* (2nd ed.). Prentice Hall.

**MCI records.** Audit: `quarantine/MCI-009/AUDIT.md` · Decision D-011.
"""),
]
