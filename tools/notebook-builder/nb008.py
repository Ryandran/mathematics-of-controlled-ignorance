from common import *

def cells(I):
    return [
identity("MCI-008", "Open-Space Discovery", "MCI-008_Open_Space_Discovery.ipynb",
         "Can the predictive value of past observations reveal that the current representation is missing a variable?",
         {"pillar": "I/III — Recognising that a representation is incomplete",
          "provenance": "Stage 8 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-007 ended with a question: a good experiment can choose between candidate laws, but how could we notice that the candidates, or the variables they use, are incomplete? MCI-008 proposes one signal. If past observations still improve prediction after the current observation is known, then the current representation lacks something.

The example is a harmonic oscillator observed through its **position** only. Position alone cannot tell whether the oscillator is moving up or down. The previous position supplies that missing velocity information. The proposed measure is the conditional mutual information
$$\mathrm{KIS} = I(Y; H \mid X),$$
where $Y$ is the next observation, $X$ the current one and $H$ the past. For a single variable predicting its own future, this is the Gaussian *Granger-type* quantity. For Gaussian variables, Granger causality and transfer entropy are known to be equivalent (Barnett, Barrett & Seth, 2009). Using lagged observations to reconstruct unobserved state is the idea behind delay embedding (Takens, 1981).

The original is careful. It labels itself a demonstration, not a theorem. It gives three counterexamples and warns that predictive gain is not proof of a hidden physical variable. It also reports, without comment, a striking pattern: KIS falls from 0.165 (noise 0.2) to 0.0005 (noise 0.5) and *rises* again to 0.015 (noise 1.0). This notebook explains that pattern.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | One-lag KIS is non-monotone in observation noise and is exactly zero at a positive noise level $s^*$, although the velocity is still missing and still predictive. | Counterexample (analytic + computational) |
| **H2** | At $s^*$, longer histories (two or more lags) recover positive information. | Test |
| **H3** | Positive KIS profiles also arise without any hidden dynamic variable, so the profile alone does not reveal whether a variable is missing or how many. | Limit |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Model
Let $x_t = a\cos(\theta t) + b\sin(\theta t)$ with $a, b \sim N(0,1)$ independent and $\theta = 0.4$. Position and scaled velocity at $t$ are then independent standard normals, and the ensemble covariance is $c(\tau) = \operatorname{Cov}(x_t, x_{t+\tau}) = \cos(\theta\tau)$. This is exactly the original's sampling scheme. Observations are $\tilde x_t = x_t + e_t$ with independent $e_t \sim N(0, s^2)$. Without noise, $x_{t+1} = 2\cos\theta\,x_t - x_{t-1}$.

### 2.2 Conditional information for jointly Gaussian variables
With $\Sigma$ the covariance of $(\tilde x_{t+1}, \tilde x_t, \tilde x_{t-1}, \dots, \tilde x_{t-k})$, entries $c(|i-j|) + s^2\delta_{ij}$:
$$\mathrm{KIS}_k = \tfrac12 \log \frac{V[\tilde x_{t+1}\mid \tilde x_t]}{V[\tilde x_{t+1}\mid \tilde x_t, \tilde x_{t-1}, \dots, \tilde x_{t-k}]}.$$
*(Established; Cover & Thomas, 2006.)*

### 2.3 Proposition: one-lag KIS vanishes at a positive noise level
$\mathrm{KIS}_1 = 0$ if and only if the partial covariance of $\tilde x_{t+1}$ and $\tilde x_{t-1}$ given $\tilde x_t$ is zero. With $q = 1+s^2$, that partial covariance is
$$\cos 2\theta - \frac{\cos^2\theta}{q}.$$
For $0 < \theta < \pi/4$ it is negative at $s = 0$ and tends to $\cos 2\theta > 0$ as $s\to\infty$. It vanishes exactly at
$$s^* = \sqrt{\frac{\cos^2\theta}{\cos 2\theta} - 1} \approx 0.467 \quad (\theta = 0.4).$$

*Interpretation.* Two effects of the past observation compete:
- **Velocity effect.** It carries information about the direction of motion, which gives a *negative* coefficient ($x_{t+1} = 2\cos\theta\,x_t - x_{t-1}$).
- **Averaging effect.** It is a second noisy measurement of nearly the same position, which gives a *positive* coefficient.

At $s^*$ the two effects cancel exactly. The velocity is still missing: knowing it exactly would lower the prediction variance from $V[\tilde x_{t+1}\mid\tilde x_t]$ to $\cos^2\theta\,s^2/(1+s^2) + \sin^2\theta\cdot 0 + s^2$. Yet the one-lag test reports nothing.

*Status: §2.1–2.2 established; §2.3 an elementary proposition derived here, not claimed as novel.*
"""),
M("## 3. Conceptual illustration\nLeft: identical position, opposite velocities. Right: the regression coefficient on the past observation changes sign as noise grows, which is the mechanism behind §2.3."),
C(SETUP),
C(r'''
th = 0.4; co, si = np.cos(th), np.sin(th)
def Sigma(cfun, s, k):                                  # order: x_{t+1}, x_t, x_{t-1}, ..., x_{t-k}
    times = np.r_[1, 0, -np.arange(1, k + 1)]; L = np.abs(times[:, None] - times[None, :])
    return cfun(L) + s*s*np.eye(len(times))
def condvar(S, idx):                                    # V[first | idx]
    if len(idx) == 0: return S[0, 0]
    A = S[np.ix_(idx, idx)]; b = S[0, idx]; return S[0, 0] - b@np.linalg.pinv(A, hermitian=True)@b   # pinv: noise-free states can be singular
def kis(cfun, s, k):
    S = Sigma(cfun, s, k); v1 = condvar(S, [1]); vk = condvar(S, list(range(1, k + 2)))
    return 0.5*np.log(v1/vk) if vk > 1e-14 else np.inf, v1, vk
def coefs(cfun, s, k=1):
    S = Sigma(cfun, s, k); idx = list(range(1, k + 2)); return np.linalg.solve(S[np.ix_(idx, idx)], S[0, idx])
OSC = lambda L: np.cos(th*L); STATIC = lambda L: np.ones_like(L, dtype=float); AR = lambda L: 0.9**L
s_star = np.sqrt(co**2/np.cos(2*th) - 1); print(f"s* = {s_star:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); t = np.linspace(-2, 2, 300)
ax[0].plot(t, np.sin(t), label="moving up"); ax[0].plot(t, -np.sin(t), label="moving down"); ax[0].axvline(0, ls=":", color="grey")
ax[0].set_xlabel("time"); ax[0].set_ylabel("position"); ax[0].legend(); ax[0].set_title("Same position, opposite velocity")
ss = np.linspace(0, 1.5, 301); cf = np.array([coefs(OSC, s) for s in ss])
ax[1].plot(ss, cf[:, 1], label="coefficient on past observation"); ax[1].plot(ss, cf[:, 0], label="coefficient on current observation")
ax[1].axhline(0, color="k", lw=.6); ax[1].axvline(s_star, ls="--", color="crimson", label=f"s* = {s_star:.3f}")
ax[1].set_xlabel("Observation noise s"); ax[1].set_ylabel("Best linear coefficient"); ax[1].legend(fontsize=8); ax[1].set_title("The past switches from velocity to averaging")
savefig("MCI-008_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-008 experiment (H0)
Code copied from the original (seed 8): 5 noise levels × 100 repetitions, training 256 and test 1,024 independent trajectories; then the scalar counterexample.
"""),
C(r'''
rng = np.random.default_rng(8)
theta = .4; co = np.cos(theta); si = np.sin(theta)
def sample(n, s):
    x, v = rng.normal(size=(2, n)); h = co*x - si*v; y = co*x + si*v
    return x, h, y, x + rng.normal(0, s, n), h + rng.normal(0, s, n), y + rng.normal(0, s, n)
def fit(train, test, history):
    x, h, y = train[3:]; xt, ht, yt = test[3:]
    A = np.column_stack([np.ones(len(x)), x] + ([h] if history else [])); B = np.column_stack([np.ones(len(xt)), xt] + ([ht] if history else []))
    w = np.linalg.lstsq(A, y, rcond=None)[0]; return np.mean((B@w - yt)**2)
def theoretical(s):
    q = 1 + s*s; u = np.cos(2*theta); cov = np.array([co, u]); A = np.array([[q, co], [co, q]])
    v1 = q - co**2/q; v2 = q - cov@np.linalg.solve(A, cov)
    return v1, v2, .5*np.log(v1/v2) if v2 > 1e-14 else np.inf
rowsA = []
for s in [0, .05, .2, .5, 1.]:
    errors = np.array([[fit(tr, te, k) for k in [False, True]] for tr, te in [(sample(256, s), sample(1024, s)) for _ in range(100)]])
    v1, v2, info = theoretical(s); means = errors.mean(0); se = errors.std(0, ddof=1)/10
    rowsA.append([s, *means, *se, v1, v2, info]); print(f'{s:.2f}: MSE current={means[0]:.6f}, history={means[1]:.6f}; analytic={v1:.6f}, {v2:.6f}; KIS={info:.4f}')
rowsA = np.array(rowsA); assert rowsA[0, 2] < 1e-20
v1 = 2 - 1/2; v2 = 2 - np.ones(2)@np.linalg.solve([[2, 1], [1, 2]], np.ones(2)); print('Scalar state: conditional MI=', .5*np.log(v1/v2))
'''),
M(r"""
### 4.2 Part B — one-lag KIS, its zero, and longer histories (H1, H2)
B1 evaluates the analytic formulas of §2.2–2.3 on a fine noise grid for histories of 1–5 lags, together with the "oracle" variance when the true velocity is known. B2 checks them by simulation (seed 808): 20,000 training and 200,000 test trajectories at three noise levels, KIS estimated as ½·log of the ratio of held-out mean squared errors. B3 repeats the original's small-sample protocol (100 repetitions, 256/1,024) at $s^*$ with 1 and 3 lags, reporting the paired MSE difference.
"""),
C(r'''
grid = np.linspace(0.01, 1.5, 300); LAGS = [1, 2, 3, 5]
prof = pd.DataFrame({f"{k} lag{'s' if k > 1 else ''}": [kis(OSC, s, k)[0] for s in grid] for k in LAGS}, index=grid)
tab = pd.DataFrame([{**{"s": s}, **{f"KIS_{k}": kis(OSC, s, k)[0] for k in LAGS},
                     "V[Y|X]": kis(OSC, s, 1)[1], "V[Y|X, true velocity]": co**2*s*s/(1 + s*s) + s*s} for s in [0.2, 0.4, s_star, 0.5, 0.7, 1.0]])
print("Table B1 — Analytic conditional information (nats) and the oracle variance"); print(tab.round(5).to_string(index=False))

rng = np.random.default_rng(808)
def traj(n, s, k):                                      # columns: x_{t+1}, x_t, x_{t-1}, ..., x_{t-k} (noisy)
    a, b = rng.normal(size=(2, n)); times = np.r_[1, 0, -np.arange(1, k + 1)]
    return a[:, None]*np.cos(th*times) + b[:, None]*np.sin(th*times) + rng.normal(0, s, (n, len(times)))
def heldout(tr, te, m):
    A = np.column_stack([np.ones(len(tr)), tr[:, 1:m + 1]]); B = np.column_stack([np.ones(len(te)), te[:, 1:m + 1]])
    w = np.linalg.lstsq(A, tr[:, 0], rcond=None)[0]; return np.mean((B@w - te[:, 0])**2)
rows = []
for s in [0.3, s_star, 0.7]:
    tr, te = traj(20000, s, 3), traj(200000, s, 3); m0 = heldout(tr, te, 1)
    for k in [1, 2, 3]:
        rows.append(dict(s=round(s, 4), lags=k, KIS_simulated=0.5*np.log(m0/heldout(tr, te, k + 1)), KIS_analytic=kis(OSC, s, k)[0]))
B2 = pd.DataFrame(rows); print("\nTable B2 — Simulation check of the analytic values"); print(B2.round(5).to_string(index=False))

rows = []
for k in [1, 3]:
    d = []
    for _ in range(100):
        tr, te = traj(256, s_star, k), traj(1024, s_star, k); d.append(heldout(tr, te, 1) - heldout(tr, te, k + 1))
    d = np.array(d); rows.append(dict(lags=k, mean_MSE_reduction=d.mean(), se=d.std(ddof=1)/10, ci_low=d.mean() - 1.96*d.std(ddof=1)/10, ci_high=d.mean() + 1.96*d.std(ddof=1)/10))
B3 = pd.DataFrame(rows); print(f"\nTable B3 — Original protocol at s* = {s_star:.4f}: MSE reduction from adding history (positive = history helps)"); print(B3.round(5).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — KIS profiles without a hidden dynamic variable (H3)
Three processes with unit variance, observed with the same noise $s = 0.5$:
- the **oscillator** (two-dimensional state; a variable is genuinely missing from position);
- a **static scalar** ($x_t = u$ for all $t$; one-dimensional state, no dynamics, nothing missing except noise averaging);
- an **AR(1)** process with coefficient 0.9 (one-dimensional state; the current *true* position is a sufficient state).
"""),
C(r'''
GEN = {"oscillator (2-D state)": OSC, "static scalar (1-D, no dynamics)": STATIC, "AR(1), ρ = 0.9 (1-D state)": AR}
C3 = pd.DataFrame({g: [kis(f, 0.5, k)[0] for k in range(1, 7)] for g, f in GEN.items()}, index=pd.Index(range(1, 7), name="lags"))
print("Table C — KIS_k (nats) at s = 0.5"); print(C3.round(5).to_string())
print("\nNoise-free check (s = 0): oscillator KIS_1 =", kis(OSC, 0.0, 1)[0], "| AR(1) KIS_1 =", round(kis(AR, 0.0, 1)[0], 8), "| static scalar: x_{t+1} = x_t exactly, nothing to add")
'''),
M("## 5. Results tables\nTables A (reproduction), B1–B3 and C are printed above. The summary places the original's reported KIS values next to the analytic one-lag curve and the zero $s^*$."),
C(r'''
summ = pd.DataFrame({"noise s": rowsA[:, 0], "original KIS (analytic, 1 lag)": rowsA[:, 7], "recomputed KIS_1": [kis(OSC, s, 1)[0] for s in rowsA[:, 0]],
                     "KIS_2": [kis(OSC, s, 2)[0] for s in rowsA[:, 0]]})
print("Summary"); print(summ.round(5).to_string(index=False)); print(f"KIS_1 at s* = {kis(OSC, s_star, 1)[0]:.2e};  KIS_2 at s* = {kis(OSC, s_star, 2)[0]:.5f}")
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for i, label in [(1, "Current only"), (2, "Current + one past")]: ax[0].errorbar(rowsA[:, 0], rowsA[:, i], yerr=1.96*rowsA[:, i + 2], marker="o", capsize=2, label=label)
ax[0].set_xlabel("Observation noise s"); ax[0].set_ylabel("Test MSE (noisy target)"); ax[0].legend(); ax[0].set_title("Prediction error")
ax[1].plot(rowsA[1:, 0], rowsA[1:, 7], marker="o"); ax[1].set_xlabel("Observation noise s"); ax[1].set_ylabel("KIS (nats)"); ax[1].set_yscale("log"); ax[1].set_title("Reported one-lag KIS (log scale)")
fig.suptitle("Fig. 1 — MCI-008 as originally executed"); savefig("MCI-008_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — One-lag information vanishes at $s^*$; longer histories do not (H1, H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4.2))
for c in prof.columns: ax.plot(prof.index, prof[c], label=c)
ax.axvline(s_star, ls="--", color="crimson", label=f"s* = {s_star:.3f}"); ax.scatter(B2.s, B2.KIS_simulated, color="k", marker="x", zorder=5, label="simulation (Table B2)")
ax.set_yscale("log"); ax.set_ylim(1e-6, 10); ax.set_xlabel("Observation noise s"); ax.set_ylabel("KIS_k (nats, log scale)"); ax.legend(fontsize=8)
ax.set_title("Fig. 2 — Conditional information from k past observations, oscillator"); savefig("MCI-008_fig2_profiles")
'''),
interp("F2", I),
M("### Figure 3 — What the one-lag test misses at $s^*$"),
C(r'''
lab = ["current only", "current + 1 past", "current + 3 past", "current + true velocity"]
vals = [kis(OSC, s_star, 1)[1], kis(OSC, s_star, 1)[2], kis(OSC, s_star, 3)[2], co**2*s_star**2/(1 + s_star**2) + s_star**2]
ax = pd.Series(vals, index=lab).plot(kind="bar", rot=10, figsize=(9, 4), color=["#999999", "#4C72B0", "#55A868", "#C44E52"])
ax.set_ylabel("Prediction variance V[next | information]"); ax.set_title(f"Fig. 3 — Analytic prediction variance at s* = {s_star:.3f}")
for i, v in enumerate(vals): ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
savefig("MCI-008_fig3_oracle")
'''),
interp("F3", I),
M("### Figure 4 — Profiles with and without a missing variable (H3)"),
C(r'''
ax = C3.plot(marker="o", figsize=(9, 4), logy=True); ax.set_ylabel("KIS_k (nats, log)"); ax.set_xlabel("Number of past observations k")
ax.set_title("Fig. 4 — Conditional information profiles at s = 0.5"); ax.legend(fontsize=8); savefig("MCI-008_fig4_generators")
'''),
interp("F4", I),
M("## 7. Counterexamples\n**7.1** The original's three: an independent hidden variable (KIS = 0), coloured noise, and a noisy static scalar (KIS > 0). **7.2** A genuinely missing variable with KIS₁ = 0 (§2.3). **7.3** A one-dimensional Markov state (AR(1)) observed with noise: KIS > 0 at every lag, although the true current position is sufficient."),
C(r'''
print("Oscillator at s*: KIS_1 =", f"{kis(OSC, s_star, 1)[0]:.2e}", "| velocity-oracle variance reduction =", f"{kis(OSC, s_star, 1)[1] - (co**2*s_star**2/(1 + s_star**2) + s_star**2):.4f}")
print("AR(1) with s = 0.5: KIS_1..3 =", np.round([kis(AR, .5, k)[0] for k in [1, 2, 3]], 5), "| noise-free KIS_1 =", np.round(kis(AR, 0.0, 1)[0], 8))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, NumPy 2.3.5) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Analytic values are checked against simulation, on paired training and test data.
- Its counterexamples anticipate the main interpretive risks.
- It does not claim to detect physical mechanisms.

**Findings**
1. *Established quantity.* KIS is the Gaussian conditional mutual information used in Granger causality and transfer entropy (equivalent for Gaussian variables; Barnett et al., 2009). Reconstructing a missing state from lagged observations is the delay-embedding idea (Takens, 1981). Neither is cited, although the original names the concepts.
2. *Unexplained non-monotonicity.* The reported values fall to 0.0005 and then rise. This is not noise: one-lag KIS has an exact zero at $s^*$ ≈ 0.467 (§2.3). Near $s^*$ the one-lag test misses a genuinely missing variable.
3. *One lag is an arbitrary choice.* With noise, a finite history never captures all available information (the noisy process is not finite-order Markov). Information keeps increasing with more lags.
4. *Carried-over audit claim.* The header states "Audit MCI-007: text outputs reproduced = True". No such check appears in this notebook. It should be removed or replaced by the actual check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes; the velocity oracle is used only as a reference variance |
| Standard baseline | Multi-lag (Granger-type) conditional information |
| Truth outside the representation | Yes (velocity missing from position) |
| Misses and false signals | §7.2 miss at $s^*$; §7.3 positive signal without a missing variable |
| Uncertainty, seeds, saved figures | Yes |

**Limitations.** Linear-Gaussian processes, independent trajectories rather than one long series, known covariance in the analytic parts, linear predictors only; KIS estimated by held-out error ratios, not by a dedicated estimator.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Barnett, L., Barrett, A. B., & Seth, A. K. (2009). Granger causality and transfer entropy are equivalent for Gaussian variables. *Physical Review Letters, 103*(23), 238701. https://doi.org/10.1103/PhysRevLett.103.238701
- Cover, T. M., & Thomas, J. A. (2006). *Elements of information theory* (2nd ed.). Wiley.
- Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. *Econometrica, 37*(3), 424–438. https://doi.org/10.2307/1912791
- Takens, F. (1981). Detecting strange attractors in turbulence. In D. Rand & L.-S. Young (Eds.), *Dynamical systems and turbulence, Warwick 1980* (Lecture Notes in Mathematics, Vol. 898, pp. 366–381). Springer. https://doi.org/10.1007/BFb0091924

**MCI records.** Audit: `quarantine/MCI-008/AUDIT.md` · Decision D-011.
"""),
]
