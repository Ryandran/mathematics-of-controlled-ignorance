from common import *

def cells(I):
    return [
identity("MCI-016", "Collective Anomaly Discovery", "MCI-016_Collective_Anomaly_Discovery.ipynb",
         "Can many observers (instruments, models, AI agents) detect a small anomaly by pooling their residuals, and what limits the gain?",
         {"pillar": "I/III — Ignorance that averaging cannot remove",
          "provenance": "Stage 16 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

If $m$ observers each see a weak anomaly $h$ through their own noise, averaging their residuals should reveal it. MCI-016 models each observer's residual as
$$r_i = h + b + \sigma\big(\sqrt\rho\,Z_0 + \sqrt{1-\rho}\,Z_i\big),$$
with a **shared** noise component $Z_0$ (correlation ρ between observers) and a **shared bias** $b$. It derives the variance of the mean, $\sigma^2[\rho + (1-\rho)/m]$, and shows three things:
- correlation creates a variance floor;
- a test that ignores correlation has inflated false alarms;
- a shared bias is indistinguishable from an anomaly.

The effective sample size $m/[1 + (m-1)\rho]$ is Kish's design effect for clustered samples (Kish, 1965). The original is careful: it calls the model a scalar detection problem, not a model of AI collaboration. Its audit note makes no reproduction claim for MCI-015.

One assumption carries the whole calibration: **ρ and σ are known.** In practice they must be estimated. A single session of $m$ observers contains only one draw of the shared noise $Z_0$, so its variance cannot be estimated from that session.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | The variance floor caps power: with ρ > 0 the detection probability tends to a limit below 1 as m grows, and nearly all the attainable precision is reached by $m \approx 9(1-\rho)/\rho$ observers. | Analytic + computational |
| **H2** | If ρ is unknown, a test using the spread *between observers within one session* is as badly calibrated as the naive test. A t-test across independent *sessions* is calibrated for any ρ, and at a fixed budget, more sessions beat more observers when ρ > 0. | Baseline test |
| **H3** | Observer-specific biases average out across observers, but a common bias does not, and repeating sessions does not remove either. Control sessions with a known null (h = 0) restore calibration at a cost in power. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Variance floor (established; Kish, 1965)
$$\operatorname{Var}(\bar r) = \sigma^2\Big[\rho + \frac{1-\rho}{m}\Big] \ \xrightarrow{m\to\infty}\ \rho\sigma^2 .$$
With a two-sided 5% test, the power for an anomaly $h$ tends to $\Phi(-1.96 - h/\sqrt\rho\sigma) + \Phi(h/\sqrt\rho\sigma - 1.96)$. The precision $1/\operatorname{Var}$ reaches 90% of its limit when $(1-\rho)/m \le \rho/9$, i.e. $m \ge 9(1-\rho)/\rho$: 36 observers for ρ = 0.2, and 2–3 for ρ = 0.8.

### 2.2 Estimating the variance
Within one session, the sample variance of the $m$ residuals estimates $(1-\rho)\sigma^2$ only: $Z_0$ is common to all and cancels from deviations. The statistic $\bar r/(s/\sqrt m)$ therefore uses the wrong variance by the factor $1 + (m-1)\rho/(1-\rho)$, the same inflation as the naive test.

With $T$ independent sessions, the session means $\bar r_t$ are i.i.d. $N(h, \sigma^2[\rho + (1-\rho)/m])$, and
$$t = \frac{\bar{\bar r}}{s_{\bar r}/\sqrt T} \sim t_{T-1} \quad \text{under } h = 0,$$
whatever ρ and σ are. This is the classical analysis of clustered data at the cluster level.

### 2.3 Biases
Let observer biases be $b_i = b_0 + \tau u_i$, fixed across sessions. Their mean $b_0 + \tau\bar u$ shifts every session mean by the same amount:
- the **idiosyncratic** part shrinks like $\tau/\sqrt m$;
- the **common** part $b_0$ does not shrink;
- **neither** is reduced by adding sessions.

With $C$ control sessions where $h = 0$ is known, the two-sample t-test of treatment against control session means removes the bias exactly, at the cost of the control observations.

*Status: §2.1 established; §2.2–2.3 standard results for clustered designs, applied here.*
"""),
M("## 3. Conceptual illustration\nLeft: variance of the mean versus number of observers for several correlations. Right: the limiting detection probability for an anomaly h = 0.5 as a function of ρ."),
C(SETUP),
C(r'''
from scipy.stats import norm, t as tdist
import scipy; print("SciPy", scipy.__version__)
z975 = norm.ppf(.975)
def power(mu, s): return norm.cdf(-z975 - mu/s) + norm.sf(z975 - mu/s)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); m_ = np.logspace(0, 3, 200)
for rho in [0, .05, .2, .5, .8]: ax[0].loglog(m_, rho + (1 - rho)/m_, label=f"ρ = {rho}")
ax[0].set_xlabel("Number of observers m"); ax[0].set_ylabel("Var(mean) / σ²"); ax[0].legend(fontsize=8); ax[0].set_title("Shared noise sets a floor")
rr = np.linspace(.001, 1, 300); ax[1].plot(rr, power(.5, np.sqrt(rr))); ax[1].set_xlabel("Correlation ρ"); ax[1].set_ylabel("Power as m → ∞ (h = 0.5, σ = 1)")
ax[1].set_title("Maximum attainable detection probability"); savefig("MCI-016_fig0_concept")
print({rho: round(9*(1 - rho)/rho, 1) for rho in [.05, .2, .5, .8]}, "observers for 90% of the precision limit")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-016 experiment (H0)
Code copied from the original (seed 16): 20,000 draws of the mean per (m, ρ) and scenario (h, b), with calibrated, naive and exact rejection rates.
"""),
C(r'''
rng = np.random.default_rng(16)
N = 20000; ms = [1, 2, 4, 8, 16, 32, 64]; rhos = [0, .2, .8]; z = norm.ppf(.975); rows = []
for m in ms:
    for rho in rhos:
        noise = np.sqrt(rho)*rng.normal(size=N) + np.sqrt((1 - rho)/m)*rng.normal(size=N); v = rho + (1 - rho)/m
        for h, b in [(0, 0), (.5, 0), (0, .3)]:
            y = h + b + noise; correct = np.mean(abs(y) > z*np.sqrt(v)); naive = np.mean(abs(y) > z/np.sqrt(m))
            exact = norm.cdf(-z - (h + b)/np.sqrt(v)) + norm.sf(z - (h + b)/np.sqrt(v)); assert abs(correct - exact) < .02
            rows.append(dict(m=m, rho=rho, h=h, b=b, var_emp=np.var(y), var_exact=v, calibrated=correct, naive=naive, exact=exact))
dfA = pd.DataFrame(rows)
print(dfA[(dfA.m == 64) & (dfA.b == 0)].round(4).to_string(index=False)); print('Max absolute rejection-rate deviation:', abs(dfA.calibrated - dfA.exact).max())
print(dfA[(dfA.m == 64) & (dfA.h == 0)].round(4).to_string(index=False))
'''),
M(r"""
### 4.2 Part B — the variance floor and the power ceiling (H1)
The analytic power for h = 0.5 (σ = 1) is computed for m up to 4,096 and ρ ∈ {0, 0.05, 0.2, 0.8}, together with its m → ∞ limit. The original's simulated calibrated power is shown for comparison.
"""),
C(r'''
mm = 2**np.arange(0, 13); rows = []
for rho in [0, .05, .2, .8]:
    for m in mm: rows.append(dict(rho=rho, m=int(m), power=power(.5, np.sqrt(rho + (1 - rho)/m))))
PB = pd.DataFrame(rows); lim = {rho: (power(.5, np.sqrt(rho)) if rho > 0 else 1.0) for rho in [0, .05, .2, .8]}
print("Table B — Analytic power for h = 0.5 (σ = 1)"); print(PB.pivot(index="m", columns="rho", values="power").round(4).to_string())
print("Limit as m → ∞:", {k: round(v, 4) for k, v in lim.items()})
'''),
M(r"""
### 4.3 Part C — unknown ρ: within-session spread versus session-level t-test (H2)
Seed 1616; 20,000 trials; σ = 1 unknown to the tests; total budget m·T = 64 residuals, arranged as m observers × T sessions. Tests:
- `naive z` (assumes independence and known σ);
- `within-session t` (sample variance across the m observers of each session, pooled across sessions; df = T(m−1));
- `session t` (t-test on the T session means, df = T − 1, defined for T ≥ 2).

Rejection rates are reported for h = 0 (false alarm) and h = 0.5 (power).
"""),
C(r'''
rng = np.random.default_rng(1616); T_ = 20000; rows = []
for rho in [0, .2, .8]:
    for (m, Ts) in [(64, 1), (32, 2), (16, 4), (8, 8), (4, 16)]:
        for h in [0, .5]:
            R = h + np.sqrt(rho)*rng.normal(size=(T_, Ts, 1)) + np.sqrt(1 - rho)*rng.normal(size=(T_, Ts, m))
            grand = R.mean((1, 2)); naive = np.abs(grand) > z975/np.sqrt(m*Ts)
            s_within = np.sqrt(((R - R.mean(2, keepdims=True))**2).sum((1, 2))/(Ts*(m - 1))); tw = grand/(s_within/np.sqrt(m*Ts))
            within = np.abs(tw) > tdist.ppf(.975, Ts*(m - 1))
            if Ts >= 2:
                sm = R.mean(2); ts = sm.mean(1)/(sm.std(1, ddof=1)/np.sqrt(Ts)); sess = np.abs(ts) > tdist.ppf(.975, Ts - 1)
            else: sess = np.full(T_, np.nan)
            rows.append(dict(rho=rho, m=m, T=Ts, h=h, naive_z=naive.mean(), within_session_t=within.mean(), session_t=np.nanmean(sess) if Ts >= 2 else np.nan))
RC = pd.DataFrame(rows)
print("Table C1 — False-alarm rate (h = 0), nominal 0.05"); print(RC[RC.h == 0].drop(columns="h").round(4).to_string(index=False))
print("\nTable C2 — Power (h = 0.5)"); print(RC[RC.h == .5].drop(columns="h").round(4).to_string(index=False))
'''),
M(r"""
### 4.4 Part D — biases: what averaging and repetition cannot remove (H3)
Seed 1617; 20,000 trials; ρ = 0.2; m = 8 observers; budget 64. Observer biases are $b_i = b_0 + \tau u_i$, drawn once per trial and kept across sessions. Three bias settings:
- none ($b_0 = 0$, τ = 0);
- idiosyncratic only (τ = 0.3);
- common ($b_0 = 0.3$).

Two designs:
- `session t, T = 8`: no controls;
- `treatment vs control, 4 + 4`: Welch two-sample t-test on session means, with control sessions at h = 0.

Separately, the idiosyncratic-bias false-alarm rate of the session t-test is shown for m = 4, 16, 64 at T = 8.
"""),
C(r'''
rng = np.random.default_rng(1617); T_ = 20000; rho = .2; m = 8; rows = []
from scipy.stats import ttest_ind
def sessions(h, bvec, Ts):
    return (h + bvec[:, None, :] + np.sqrt(rho)*rng.normal(size=(T_, Ts, 1)) + np.sqrt(1 - rho)*rng.normal(size=(T_, Ts, m))).mean(2)
for label, b0, tau in [("no bias", 0, 0), ("idiosyncratic bias τ = 0.3", 0, .3), ("common bias b0 = 0.3", .3, 0)]:
    for h in [0, .5]:
        bvec = b0 + tau*rng.normal(size=(T_, m))
        s8 = sessions(h, bvec, 8); ts = s8.mean(1)/(s8.std(1, ddof=1)/np.sqrt(8)); rej_s = np.mean(np.abs(ts) > tdist.ppf(.975, 7))
        tr = sessions(h, bvec, 4); ct = sessions(0, bvec, 4); p = ttest_ind(tr, ct, axis=1, equal_var=False).pvalue; rej_c = np.mean(p < .05)
        rows.append(dict(bias=label, h=h, session_t_T8=rej_s, treatment_vs_control_4_4=rej_c))
RD = pd.DataFrame(rows); print("Table D1 — Rejection rates (h = 0: false alarm; h = 0.5: power), ρ = 0.2, m = 8"); print(RD.round(4).to_string(index=False))
rows = []
for mm_ in [4, 16, 64]:
    bvec = .3*rng.normal(size=(T_, mm_)); R = bvec[:, None, :] + np.sqrt(rho)*rng.normal(size=(T_, 8, 1)) + np.sqrt(1 - rho)*rng.normal(size=(T_, 8, mm_))
    sm = R.mean(2); ts = sm.mean(1)/(sm.std(1, ddof=1)/np.sqrt(8)); rows.append(dict(m=mm_, false_alarm_session_t=np.mean(np.abs(ts) > tdist.ppf(.975, 7))))
RD2 = pd.DataFrame(rows); print("\nTable D2 — Idiosyncratic bias τ = 0.3, h = 0, T = 8: false alarm of the session t-test by number of observers"); print(RD2.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of calibration at ρ = 0.2:"),
C(r'''
print(RC[(RC.h == 0) & (RC.rho == .2)][["m", "T", "naive_z", "within_session_t", "session_t"]].round(3).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); col = {0: "#4C72B0", .2: "#DD8452", .8: "#55A868"}
for rho in rhos:
    d = dfA[(dfA.rho == rho) & (dfA.h == 0) & (dfA.b == 0)]; ax[0].plot(d.m, d.var_exact, color=col[rho], label=f"ρ = {rho}"); ax[0].scatter(d.m, d.var_emp, color=col[rho], s=14)
    d = dfA[(dfA.rho == rho) & (dfA.h == .5) & (dfA.b == 0)]; ax[1].plot(d.m, d.calibrated, marker="o", color=col[rho], label=f"ρ = {rho}")
    d = dfA[(dfA.rho == rho) & (dfA.h == 0) & (dfA.b == 0)]; ax[2].plot(d.m, d.naive, marker="o", color=col[rho], label=f"ρ = {rho}")
ax[2].axhline(.05, ls="--", color="grey")
for a_, t_, y_ in zip(ax, ["Variance of the mean", "Power, known covariance (h = 0.5)", "False alarms, naive test"], ["variance", "detection probability", "false-alarm probability"]):
    a_.set_xscale("log"); a_.set_xlabel("observers m"); a_.set_title(t_, fontsize=10); a_.set_ylabel(y_); a_.legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-016 as originally executed"); savefig("MCI-016_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — The power ceiling (H1)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4)); colB = {0: "#4C72B0", .05: "#8172B2", .2: "#DD8452", .8: "#55A868"}
for rho in [0, .05, .2, .8]:
    d = PB[PB.rho == rho]; ax.plot(d.m, d.power, color=colB[rho], label=f"ρ = {rho}")
    if rho > 0: ax.axhline(lim[rho], color=colB[rho], ls=":", lw=1); ax.axvline(9*(1 - rho)/rho, color=colB[rho], ls="--", lw=.8)
for rho in [.2, .8]:
    d = dfA[(dfA.rho == rho) & (dfA.h == .5) & (dfA.b == 0)]; ax.scatter(d.m, d.calibrated, color=colB[rho], s=16, zorder=5)
ax.set_xscale("log", base=2); ax.set_xlabel("observers m"); ax.set_ylabel("Power for h = 0.5"); ax.legend(fontsize=8)
ax.set_title("Fig. 2 — Power (lines), limits (dotted), 9(1−ρ)/ρ (dashed), original simulation (dots)"); savefig("MCI-016_fig2_ceiling")
'''),
interp("F2", I),
M("### Figure 3 — Calibration and power when ρ is unknown (H2)"),
C(r'''
fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True); colC = {"naive_z": "#999999", "within_session_t": "#C44E52", "session_t": "#4C72B0"}
for j, rho in enumerate([0, .2, .8]):
    for i, h in enumerate([0, .5]):
        d = RC[(RC.rho == rho) & (RC.h == h)]
        for k, c_ in colC.items(): ax[i, j].plot(d["T"], d[k], marker="o", color=c_, label=k.replace("_", " "))
        ax[i, j].set_xscale("log", base=2); ax[i, j].set_title(f"ρ = {rho}, h = {h}", fontsize=10)
        if h == 0: ax[i, j].axhline(.05, color="grey", ls=":")
        ax[i, j].set_ylim(0, 1.0)
ax[0, 0].set_ylabel("false-alarm rate"); ax[1, 0].set_ylabel("power"); [a_.set_xlabel("sessions T (observers m = 64/T)") for a_ in ax[1]]; ax[0, 0].legend(fontsize=8)
fig.suptitle("Fig. 3 — Fixed budget of 64 residuals, 20,000 trials per point"); savefig("MCI-016_fig3_unknown_rho")
'''),
interp("F3", I),
M("### Figure 4 — Biases and control sessions (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); x_ = np.arange(3); w = .38
for k, (col_, lab) in enumerate([("session_t_T8", "session t, T = 8 (no controls)"), ("treatment_vs_control_4_4", "treatment vs control, 4 + 4")]):
    ax[0].bar(x_ + (k - .5)*w, RD[RD.h == 0][col_], w, label=lab); ax[1].bar(x_ + (k - .5)*w, RD[RD.h == .5][col_], w, label=lab)
for a_, t_ in zip(ax, ["False alarm (h = 0)", "Rejection when h = 0.5"]):
    a_.set_xticks(x_, RD.bias.unique(), fontsize=8); a_.set_title(t_); a_.set_ylim(0, 1.05)
ax[0].axhline(.05, color="grey", ls=":"); ax[0].legend(fontsize=8); fig.suptitle("Fig. 4 — ρ = 0.2, m = 8, budget 64"); savefig("MCI-016_fig4_bias")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's: (i) h = 0, b = 0.3 and h = 0.3, b = 0 give identical data; (ii) h = 0.5, b = −0.5 looks like nothing; (iii) ρ = 1 makes extra observers worthless. Added: an anomaly and a common bias remain indistinguishable even with many sessions. Only an *external* reference, here control runs with known h = 0, separates them."),
C(r'''
print(RD[RD.bias == "common bias b0 = 0.3"].round(4).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value and table exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A correct variance derivation, with simulation agreeing to within 0.007.
- It demonstrates naive-test inflation and the non-identifiability of shared bias.
- Honest scope: a scalar detection model, not a model of AI collaboration.
- **No unverified reproduction claim** about MCI-015 (consistent with D-012).

**Findings**
1. *Known covariance assumed.* The calibrated test uses the true ρ. Estimating ρ requires repeated, independent sessions. Within-session spread is blind to the shared component (Part C).
2. *Effective sample size is Kish's (1965) design effect*; the original calls it a working synthesis without citation.
3. *The bias analysis stops at non-identifiability.* The standard remedy, an external reference such as control or blank runs, was not tested (Part D).

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | The original's calibrated test uses the true ρ; Part C removes this |
| Standard baseline | Cluster-level (session) t-test; treatment-versus-control design |
| Misses and false discoveries | Power and false-alarm rates for every design |
| Uncertainty, seeds, saved figures | Yes; analytic curves for Parts A–B |

**Limitations.**
- Equicorrelated Gaussian noise with a single shared component.
- Biases fixed across sessions; control sessions assumed to share the same biases as treatment sessions.
- A fixed budget of 64 residuals; Welch's test with few sessions (4 + 4) is approximate.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Kish, L. (1965). *Survey sampling*. Wiley.

**MCI records.** Audit: `quarantine/MCI-016/AUDIT.md` · Decisions D-011, D-012.
"""),
]
