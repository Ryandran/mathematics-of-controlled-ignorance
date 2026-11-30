from common import *

def cells(I):
    return [
identity("MCI-007", "Law Distinguishability", "MCI-007_Law_Distinguishability.ipynb",
         "Where should one measure to tell two competing laws apart, and what changes when the laws have unknown constants?",
         {"pillar": "II — Reducing ignorance by choosing informative experiments",
          "provenance": "Stage 7 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-006 showed that what can be learned depends on which interventions the data contain. MCI-007 asks the constructive question: **if we can choose where to measure, where should we measure to distinguish two candidate laws?**

The original compared $H_2: y = x^2 + \varepsilon$ with $H_4: y = x^4 + \varepsilon$. Both laws agree at $x \in \{-1, 0, 1\}$, so data there cannot separate them. The original derived the exact error of the likelihood-ratio decision and showed that repeating the measurement at the point of largest disagreement, $x = 1/\sqrt2$, minimises it. The derivation is correct and the original states its assumptions carefully.

This is the classical problem of **optimal design for model discrimination**. Its standard criterion is *T-optimality* (Atkinson & Fedorov, 1975), generalised as *KL-optimality* (López-Fidalgo, Tommasi & Trandafir, 2007). The original's laws are **fully specified**: no unknown constant. Real candidate laws almost always contain constants to be estimated. That changes the answer qualitatively.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce, and its exact error formula matches simulation. | Reproduction |
| **H1** | When each law has an unknown amplitude ($y = \theta x^2$ vs. $y = \theta x^4$), the original's optimal design (one repeated point) cannot distinguish the laws at all. | Counterexample (analytic + computational) |
| **H2** | The T-optimal design for the composite problem needs two support points; it depends on which law is assumed true; a maximin compromise loses little under either. | Established method, tested here |
| **H3** | Replicated multi-point designs can reveal that *neither* candidate fits (lack of fit); a single-point design cannot. | Exploratory |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Fully specified laws (the original setting)
With known $\sigma$ and equal priors, the log-likelihood ratio at design points $x_1,\dots,x_n$ is Gaussian with mean $\pm S/2$ and variance $S$, where $S = \sum_i d_i^2/\sigma^2$ and $d_i = x_i^2 - x_i^4$. The Bayes error is
$$P_e = \Phi\!\left(-\tfrac{\sqrt S}{2}\right).$$
$P_e$ is decreasing in $S$, so the best exact design puts every measurement where $|d(x)|$ is largest: $x^2 = 1/2$, $|d| = 1/4$. Here $S = 2\,D_{KL}$, so maximising KL is the same as minimising error. *(Established; correctly derived in the original.)*

### 2.2 Laws with an unknown constant (composite hypotheses)
Now $H_2: y = \theta x^2 + \varepsilon$ and $H_4: y = \theta x^4 + \varepsilon$, with $\theta$ unknown under each law. The natural decision compares residual sums of squares after fitting $\theta$; both models have one parameter, so this is the generalised likelihood-ratio rule.

**Proposition (single-point designs are blind).** If every measurement is taken at one value $x_0 \ne 0$, then $\mathrm{RSS}_2 = \mathrm{RSS}_4$ for every data set.

*Proof.* Under either model the fitted value at $x_0$ is the sample mean $\bar y$, because $\hat\theta_2 = \bar y/x_0^2$ and $\hat\theta_4 = \bar y/x_0^4$. Both residual sums equal $\sum_i (y_i-\bar y)^2$. $\square$

So the original's optimal design has error exactly 1/2 under any noise level and any number of measurements.

### 2.3 T-optimality
For a design $\xi$ with points $x_j$ and weights $w_j$, and $H_2$ assumed true with $\theta = 1$, the T-criterion is the smallest squared distance from the truth to the rival model:
$$\Delta_2(\xi) = \min_{\theta} \sum_j w_j\,(x_j^2 - \theta x_j^4)^2 .$$
$\Delta_4$ is defined symmetrically. With $n$ measurements, the expected log-likelihood-ratio separation grows like $n\,\Delta/\sigma^2$. A single point gives $\Delta = 0$ (§2.2). A design with two distinct non-zero points gives $\Delta > 0$, because two equations cannot be satisfied by one $\theta$ unless the laws agree there.

**Numerical result (computed for this notebook; grid search on $[0,1]$, steps 0.01 in $x$ and 0.05 in weight).**

| Assumed true law | T-optimal support | Weight at the inner point | Efficiency under the other law |
|---|---|---|---|
| $H_2$ | {0.64, 1} | 0.85 | 87% |
| $H_4$ | {0.64, 1} | 0.70 | 90% |
| Maximin compromise | {0.62, 1} | 0.80 | ≥ 95.7% under both |

A coarse search over three-point designs improved $\Delta$ by less than 0.2%, consistent with two points being optimal. A uniform spread of points achieves about 32–39% efficiency. Because the optimum depends on which law is assumed true, the T-optimal design is *locally* optimal. This circularity is well known (Harman & Müller, 2020).

*Status: §2.1 established; §2.2 elementary proposition (proved above); §2.3 established method with numbers computed here.*
"""),
M("## 3. Conceptual illustration\nLeft: the two laws with the original's optimal point. Right: with unknown amplitudes, the best-fitting rescaled $x^4$ curve passes exactly through any single point, but not through two."),
C(SETUP),
C(r'''
from scipy.special import ndtr
from scipy.stats import f as fdist
import scipy; print("SciPy", scipy.__version__)
xx = np.linspace(0, 1, 300); fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(xx, xx**2, label="H2: y = x²"); ax[0].plot(xx, xx**4, label="H4: y = x⁴")
ax[0].axvline(1/np.sqrt(2), ls="--", color="grey"); ax[0].annotate("original optimal point x = 1/√2", (1/np.sqrt(2), .1), xytext=(8, 0), textcoords="offset points", fontsize=8)
ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].legend(); ax[0].set_title("Fully specified laws")
x0 = 1/np.sqrt(2); ax[1].plot(xx, xx**2, label="H2 truth: y = x²")
ax[1].plot(xx, (x0**2/x0**4)*xx**4, ls="--", label="best H4 through one point (θ = 2)")
pts = np.array([.64, 1.]); th = np.sum(pts**2*pts**4)/np.sum(pts**8)
ax[1].plot(xx, th*xx**4, ls=":", label=f"best-fitting H4 for two points (θ = {th:.2f}; misses both)")
ax[1].plot([x0], [x0**2], "ko"); ax[1].plot(pts, pts**2, "s", color="crimson")
ax[1].set_xlabel("x"); ax[1].legend(fontsize=8); ax[1].set_title("Unknown amplitudes: one point is never enough")
savefig("MCI-007_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-007 experiment (H0)
Code copied from the original (seed 7), including its order of random draws: 3 noise levels × 3 budgets × 3 designs × 10,000 trials, then the counterexamples.
"""),
C(r'''
rng = np.random.default_rng(7)
x = np.linspace(-1, 1, 201); gap = x**2 - x**4
assert np.isclose((.5 - .25), .25)
rows = []; N = 10000
for sigma in [.1, .25, .5]:
 for n in [1, 4, 16]:
  truth = rng.integers(0, 2, N); noise = rng.normal(0, sigma, (N, n)); ties = rng.integers(0, 2, N)
  for name, design in [('Random', rng.uniform(-1, 1, (N, n))), ('KL optimal', np.full((N, n), 1/np.sqrt(2))), ('Legacy', np.ones((N, n)))]:
   f = design**2; g = design**4; d = f - g
   y = np.where(truth[:, None] == 0, f, g) + noise
   llr = np.sum(d*(y - (f + g)/2), axis=1)/sigma**2
   pred = np.where(llr > 0, 0, np.where(llr < 0, 1, ties)); err = np.mean(pred != truth)
   S = np.sum(d*d, axis=1)/sigma**2; exact = np.mean(ndtr(-np.sqrt(S)/2))
   rows.append(dict(sigma=sigma, n=n, strategy=name, error=err, exact_error=exact, mean_KL=np.mean(S)/2, mc_se=np.sqrt(err*(1 - err)/N)))
dfA = pd.DataFrame(rows); assert np.all(np.abs(dfA.error - dfA.exact_error) < .025)
print("Table A1 — Original experiment reproduced"); print(dfA.round(5).to_string(index=False))
assert np.all(np.array([-1, 0, 1])**2 == np.array([-1, 0, 1])**4)
z = np.full((N, 16), -1/np.sqrt(2)); f = z**2; g = z**4; y = z**3 + rng.normal(0, .25, z.shape); llr = np.sum((f - g)*(y - (f + g)/2), axis=1)/.25**2
print('\nMisspecified truth: forced-choice error = 1.0; fraction with |LLR| > log(99):', np.mean(abs(llr) > np.log(99)))
x2 = np.linspace(0, 1, 1001); sigma_x = .1 + .8*x2**2; cost = 1 + 4*x2**2; kl = (x2**2 - x2**4)**2/(2*sigma_x**2)
print('Peak raw gap:', x2[np.argmax(x2**2 - x2**4)], 'peak KL:', x2[np.argmax(kl)], 'peak KL/cost:', x2[np.argmax(kl/cost)])
'''),
M(r"""
### 4.2 Part B — laws with unknown amplitudes (H1, H2)
Seed 707; 10,000 trials per setting. The true law is drawn with equal prior; its amplitude is θ = 1 (a robustness run draws θ from U[0.5, 2]). Each design uses exactly $n$ measurements, with weights rounded to whole measurements (at least one per support point). The decision picks the smaller residual sum of squares after fitting θ under each law; residual sums equal up to floating-point rounding (relative difference ≤ 10⁻⁹) are treated as ties and broken at random. Designs:
- `single point (original)`: all at $1/\sqrt2$.
- `random`: uniform on $[-1,1]$, new per trial.
- `T-opt | H2`, `T-opt | H4`, `maximin`: the designs from §2.3.
"""),
C(r'''
rng = np.random.default_rng(707); NB = 10000
def exact_design(points, w, n):
    k = max(1, min(n - 1, int(round(w*n)))); return np.r_[np.full(k, points[0]), np.full(n - k, points[1])]
DES = {"single point (original)": lambda n: np.full(n, 1/np.sqrt(2)), "random": None,
       "T-opt | H2": lambda n: exact_design((.64, 1.), .85, n), "T-opt | H4": lambda n: exact_design((.64, 1.), .70, n),
       "maximin": lambda n: exact_design((.62, 1.), .80, n)}
def rss(Xf, Y):                                           # one-parameter least squares through the origin, row-wise
    th = np.sum(Xf*Y, 1)/np.sum(Xf*Xf, 1); return np.sum((Y - th[:, None]*Xf)**2, 1)
def run(sigma, n, theta_draw=False):
    out = []
    truth = rng.integers(0, 2, NB); theta = rng.uniform(.5, 2, NB) if theta_draw else np.ones(NB)
    noise = rng.normal(0, sigma, (NB, n)); ties = rng.integers(0, 2, NB)
    for name, mk in DES.items():
        X = rng.uniform(-1, 1, (NB, n)) if mk is None else np.tile(mk(n), (NB, 1))
        Y = theta[:, None]*np.where(truth[:, None] == 0, X**2, X**4) + noise
        r2, r4 = rss(X**2, Y), rss(X**4, Y)
        tie = np.abs(r2 - r4) <= 1e-9*np.maximum(r2, r4)      # equal up to floating-point rounding
        pred = np.where(tie, ties, np.where(r2 < r4, 0, 1)); wrong = pred != truth
        out.append(dict(sigma=sigma, n=n, design=name, error=wrong.mean(), err_H2=wrong[truth == 0].mean(), err_H4=wrong[truth == 1].mean(), ties=tie.mean()))
    return out
RB = pd.DataFrame([r for s in [.1, .25, .5] for n in [4, 8, 16] for r in run(s, n)])
RB["se"] = np.sqrt(RB.error*(1 - RB.error)/NB)
print("Table B1 — Probability of choosing the wrong law (θ = 1)"); print(RB.pivot_table(index=["sigma", "n"], columns="design", values="error")[list(DES)].round(4).to_string())
print("\nFraction of ties (residual sums equal up to rounding)"); print(RB.pivot_table(index=["sigma", "n"], columns="design", values="ties")[list(DES)].round(3).to_string())
RT = pd.DataFrame([r for s in [.25] for n in [8, 16] for r in run(s, n, theta_draw=True)])
print("\nTable B2 — Robustness: θ ~ U[0.5, 2], σ = 0.25"); print(RT.pivot_table(index="n", columns="design", values="error")[list(DES)].round(4).to_string())
'''),
M(r"""
### 4.3 Part C — can the design reveal that neither law is right? (H3)
Truth $y = x^3$ (amplitude 1), which is neither candidate. For designs with replicated points, the lack-of-fit F-test compares each fitted law's residuals with pure replication error. We count how often **both** laws are rejected at 5%. A single-point design has zero lack-of-fit degrees of freedom, so the test does not exist. As a control, the same test is applied when $H_2$ is true. Seed 7070; 10,000 trials; designs restricted to $x \ge 0$ so that $x^3$ differs from both even laws.
"""),
C(r'''
rng = np.random.default_rng(7070)
def lof_reject(X, Y, Xf):                                 # pure-error lack-of-fit F-test for y = θ·Xf, row-wise designs with replicates
    th = np.sum(Xf*Y, 1)/np.sum(Xf*Xf, 1); R = np.sum((Y - th[:, None]*Xf)**2, 1)
    levels = np.unique(X[0]); pe = sum(((Y[:, X[0] == v] - Y[:, X[0] == v].mean(1, keepdims=True))**2).sum(1) for v in levels)
    df_pe = X.shape[1] - len(levels); df_lof = len(levels) - 1
    if df_lof == 0 or df_pe == 0: return np.full(len(Y), np.nan)
    F = ((R - pe)/df_lof)/(pe/df_pe); return F > fdist.ppf(.95, df_lof, df_pe)
rows = []
for sigma in [.05, .1, .25]:
    for n in [8, 16]:
        for name in ["single point (original)", "T-opt | H2", "maximin"]:
            X = np.tile(DES[name](n), (NB, 1))
            for truth_name, fy in [("x³ (neither)", X**3), ("x² (H2 true)", X**2)]:
                Y = fy + rng.normal(0, sigma, (NB, n))
                r2, r4 = lof_reject(X, Y, X**2), lof_reject(X, Y, X**4)
                both = np.nan if np.isnan(r2).all() else np.mean(r2.astype(bool) & r4.astype(bool))
                rows.append(dict(sigma=sigma, n=n, design=name, truth=truth_name, both_rejected=both, H2_rejected=np.nanmean(r2) if not np.isnan(r2).all() else np.nan))
RC = pd.DataFrame(rows)
print("Table C — Lack-of-fit: fraction of data sets in which BOTH candidate laws are rejected (NaN: test impossible)")
print(RC.pivot_table(index=["truth", "sigma", "n"], columns="design", values="both_rejected", dropna=False).round(3).to_string())
print("\nControl — fraction rejecting H2 when H2 is true (nominal 0.05)")
print(RC[RC.truth == "x² (H2 true)"].pivot_table(index=["sigma", "n"], columns="design", values="H2_rejected").round(3).to_string())
'''),
M("## 5. Results tables\nTables A1, B1–B2 and C are printed above. The summary below puts the fully specified and the composite problem side by side for the original's optimal design."),
C(r'''
s = pd.DataFrame({"fully specified (Part A, KL optimal)": dfA[dfA.strategy == "KL optimal"].set_index(["sigma", "n"]).error,
                  "unknown amplitudes (Part B, same design)": RB[RB.design == "single point (original)"].set_index(["sigma", "n"]).error})
print("Summary — error of the single-point design (NaN: budget not run in that part)"); print(s.round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for a, (sigma, sub) in zip(axes, dfA.groupby("sigma")):
    for name, g in sub.groupby("strategy"):
        a.plot(g.n, g.exact_error, marker="o", label=f"{name} (exact)"); a.scatter(g.n, g.error, marker="x", color="k", s=18)
    a.set_xscale("log", base=2); a.set_xticks([1, 4, 16], labels=["1", "4", "16"]); a.set_title(f"σ = {sigma}"); a.set_xlabel("Measurements"); a.set_ylim(0, .55)
axes[0].set_ylabel("P(wrong law)"); axes[-1].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-007 as originally executed (lines exact, × Monte Carlo)"); savefig("MCI-007_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Unknown amplitudes: error by design (H1, H2)"),
C(r'''
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, sigma in zip(axes, [.1, .25, .5]):
    for name in DES:
        g = RB[(RB.sigma == sigma) & (RB.design == name)]
        a.errorbar(g.n, g.error, yerr=1.96*g.se, marker="o", capsize=2, label=name)
    a.set_xscale("log", base=2); a.set_xticks([4, 8, 16], labels=["4", "8", "16"]); a.set_title(f"σ = {sigma}"); a.set_xlabel("Measurements"); a.set_ylim(-.02, .55)
axes[0].set_ylabel("P(wrong law)"); axes[-1].legend(fontsize=7)
fig.suptitle("Fig. 2 — Composite laws y = θx² vs y = θx⁴ (bars: 95% MC intervals)"); savefig("MCI-007_fig2_composite")
'''),
interp("F2", I),
M("### Figure 3 — Which law is assumed true matters (H2)"),
C(r'''
sub = RB[(RB.sigma == .25) & (RB.n == 16) & (RB.design != "single point (original)")].set_index("design")[["err_H2", "err_H4"]]
print("Error by true law, σ = 0.25, n = 16"); print(sub.round(4).to_string())
ax = sub.rename(columns={"err_H2": "truth H2", "err_H4": "truth H4"}).plot(kind="bar", rot=0, figsize=(9, 4))
ax.set_ylabel("P(wrong law | truth)"); ax.set_xlabel(""); ax.set_title("Fig. 3 — Error by true law, σ = 0.25, n = 16"); savefig("MCI-007_fig3_by_truth")
'''),
interp("F3", I),
M("### Figure 4 — Detecting that neither law is right (H3)"),
C(r'''
sub = RC[(RC.truth == "x³ (neither)") & (RC.n == 16)].pivot_table(index="sigma", columns="design", values="both_rejected", dropna=False)
ax = sub.fillna(0).plot(kind="bar", rot=0, figsize=(9, 4))
ax.set_ylabel("P(both laws rejected)"); ax.set_xlabel("Noise σ"); ax.set_ylim(0, 1.05)
ax.set_title("Fig. 4 — Truth x³, n = 16 (single point: test impossible, shown as 0)"); savefig("MCI-007_fig4_lack_of_fit")
'''),
interp("F4", I),
M("## 7. Counterexamples\n**7.1** The original's own: designs restricted to $\\{-1,0,1\\}$, and a misspecified truth $x^3$ (Part A). **7.2** Unknown amplitudes make the optimal fully specified design blind (§2.2, Part B). **7.3** The design that is optimal under one assumed truth is not optimal under the other (§2.3)."),
C(r'''
print("Single-point design, unknown amplitudes — error and tie fraction:")
print(RB[RB.design == "single point (original)"][["sigma", "n", "error", "ties"]].round(4).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, NumPy 2.3.5, SciPy 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- The derivation in §2.1 is correct, and its assumptions are stated precisely.
- It explicitly denies a general optimality theorem.
- It includes a negative control, a misspecification counterexample and a cost-sensitivity note.

**Findings**
1. *The method is classical.* It is optimal design for model discrimination (Atkinson & Fedorov, 1975; Box & Hill, 1967); KL-optimality generalises it (López-Fidalgo et al., 2007). The original names "optimal experimental design" but cites no literature.
2. *Fully specified laws hide the main difficulty.* With unknown constants the original's design is provably blind (§2.2).
3. *Local optimality.* The best design depends on which law is assumed true. This is the circularity that Bayesian and maximin criteria address.
4. *Mislabelled audit line.* The original's audit cell reports "MCI-006 source notebook was executed unchanged … True". No such check appears in MCI-007. It is apparently carried over from MCI-006 and should be corrected.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Part A/B designs use the candidate laws only, not the true law of each trial; T-opt designs assume a law, which is stated |
| Standard baseline | T-optimal and maximin designs (Atkinson & Fedorov, 1975) |
| Truth outside the candidates | Yes (Part C, $x^3$) |
| Misses and false discoveries | Error by true law; lack-of-fit rejections and nominal-level control |
| Uncertainty, seeds, saved figures | Yes |

**Limitations.** One input on $[0,1]$ (or $[-1,1]$), one-parameter laws, known Gaussian noise, designs found by grid search (not proven optimal), non-sequential designs only, equal priors.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Atkinson, A. C., & Fedorov, V. V. (1975). The design of experiments for discriminating between two rival models. *Biometrika, 62*(1), 57–70. https://doi.org/10.1093/biomet/62.1.57
- Box, G. E. P., & Hill, W. J. (1967). Discrimination among mechanistic models. *Technometrics, 9*, 57–71.
- Harman, R., & Müller, W. G. (2020). A design criterion for symmetric model discrimination based on flexible nominal sets. *Biometrical Journal, 62*(4), 1090–1104. https://doi.org/10.1002/bimj.201900074
- López-Fidalgo, J., Tommasi, C., & Trandafir, P. C. (2007). An optimal experimental design criterion for discriminating between non-normal models. *Journal of the Royal Statistical Society: Series B, 69*(2), 231–242. https://doi.org/10.1111/j.1467-9868.2007.00586.x

**MCI records.** Audit: `quarantine/MCI-007/AUDIT.md` · Decision D-011.
"""),
]
