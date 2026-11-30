from common import *

def cells(I):
    return [
identity("MCI-013", "Autonomous Hypothesis Generation", "MCI-013_Autonomous_Hypothesis_Generation.ipynb",
         "Can a machine enumerate candidate laws from a grammar, choose informative measurements, update its beliefs and notice when no candidate fits?",
         {"pillar": "III — An elementary discovery loop: generate, measure, update, check",
          "provenance": "Stage 13 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code; original written in Indonesian). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-013 assembles a miniature discovery loop.
1. **Candidate laws.** A grammar generates 72 candidates: one or two terms from {1, x, x², x³, sin πx, cos πx} with coefficients ±1.
2. **Measurement.** The loop chooses where to measure on a grid of 21 points in [−1, 1], using **expected information gain** (EIG; Lindley, 1956).
3. **Update.** Beliefs are updated by Bayes' rule.
4. **Check.** After eight measurements, the leading candidate is tested on 25 fresh points with a χ² goodness-of-fit test.

The original is careful. It says the grammar, prior, noise and rejection rule are human choices, and that this is enumeration within a grammar, not free creation of concepts. It also states that EIG is computed only over the 12 most probable candidates, with ties broken by index at the uniform prior. Its main result: with eight measurements EIG identifies the law in 100% (σ = 0.2) and 78% (σ = 0.5) of trials, against 92.5% and 55% for random locations.

Choosing measurements by EIG is Bayesian adaptive design; choosing by predictive variance is the classical "uncertainty sampling" of active learning (Settles, 2012). Random locations are the weakest possible comparison.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | Against stronger baselines than random, EIG's advantage largely disappears. A fixed spread of points beats random, and a much cheaper adaptive rule (maximum posterior predictive variance) performs as well as EIG. | Baseline test |
| **H2** | Truncating EIG to the 12 most probable candidates changes identification only slightly compared with the full 72-candidate EIG. | Test |
| **H3** | Fresh-data validation detects a law outside the grammar only when its deviation from the nearest candidate exceeds a noise-determined limit. Below that limit the loop is confidently wrong about the exact law. | Limit |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Posterior and EIG (established)
With candidates $f_k$, prior $p_k$ and Gaussian noise $\sigma$, measuring at $x$ gives the predictive mixture $p(y\mid x) = \sum_k p_k\,N(y; f_k(x), \sigma^2)$. Then
$$\mathrm{EIG}(x) = I(\Theta; Y_x) = H\big(p(y\mid x)\big) - \tfrac12\log_2(2\pi e\sigma^2).$$
The original computes this by 12-point Gauss–Hermite quadrature over the 12 most probable candidates.

### 2.2 A cheaper proxy: predictive variance
$$V(x) = \sum_k p_k f_k(x)^2 - \Big(\sum_k p_k f_k(x)\Big)^2$$
is the spread of the candidates' predictions at $x$. With equal noise, EIG is bounded above by the information of a Gaussian with the same variance: $\mathrm{EIG}(x) \le \tfrac12\log_2\!\big(1 + V(x)/\sigma^2\big)$ (Cover & Thomas, 2006, maximum-entropy property). Choosing the largest $V$ therefore maximises an upper bound on EIG. It costs $O(LK)$ operations per decision instead of $O(LK^2Q)$, with $L$ locations, $K$ candidates and $Q$ quadrature nodes.

### 2.3 Detecting a law outside the grammar
If the true law is $f^\* = f_{\mathrm{MAP}} + d$, the validation statistic $\sum_{j=1}^{25} (y_j - f_{\mathrm{MAP}}(x_j))^2/\sigma^2$ is non-central $\chi^2_{25}(\lambda)$ with $\lambda = \sum_j d(x_j)^2/\sigma^2$. For $d(x) = \delta x$ and $x_j \sim U[-1,1]$, $\mathbb E[\lambda] = 25\,\delta^2/(3\sigma^2)$. Rejection at the 99% level has power $P\big(\chi^2_{25}(\lambda) > 44.31\big)$. A deviation therefore becomes detectable only once $\lambda$ is of order 10–20, i.e. $\delta \gtrsim 0.2$–$0.3$ at $\sigma = 0.2$.

*Status: §2.1 established; §2.2 standard bound; §2.3 standard power calculation.*
"""),
M("## 3. Conceptual illustration\nThe first measurement decision: EIG (top-12, as in the original; and full) and predictive variance over the 21 locations at the uniform prior."),
C(SETUP),
C(r'''
from scipy.special import logsumexp
from scipy.stats import chi2, ncx2
from numpy.polynomial.hermite import hermgauss
from itertools import combinations, product
import time, scipy; print("SciPy", scipy.__version__)
names = ['1', 'x', 'x^2', 'x^3', 'sin(pi*x)', 'cos(pi*x)']
def basis(x): x = np.asarray(x); return np.array([np.ones_like(x), x, x*x, x**3, np.sin(np.pi*x), np.cos(np.pi*x)]).T
W, labels = [], []
for k in [1, 2]:
    for inds in combinations(range(6), k):
        for signs in product([-1, 1], repeat=k):
            w = np.zeros(6); w[list(inds)] = signs; W.append(w); labels.append(' '.join(f'{s:+d}*{names[i]}' for i, s in zip(inds, signs)))
W = np.array(W); grid = np.linspace(-1, 1, 21); F = basis(grid)@W.T
q, qw = hermgauss(12); qw = qw/np.sqrt(np.pi)
def eigK(p, sigma, K):
    ix = np.argsort(p)[-K:]; pr = p[ix]; pr = pr/pr.sum(); mu = F[:, ix]
    y = mu[:, :, None] + np.sqrt(2)*sigma*q[None, None, :]
    ll = -.5*((y[:, :, :, None] - mu[:, None, None, :])/sigma)**2
    mix = logsumexp(ll + np.log(np.maximum(pr, 1e-300))[None, None, None, :], axis=-1)
    return np.sum((-q[None, None, :]**2 - mix)*pr[None, :, None]*qw[None, None, :], axis=(1, 2))/np.log(2)
def predvar(p): m = F@p; return (F**2)@p - m**2
p0 = np.ones(72)/72; fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(grid, eigK(p0, .2, 12), "o-", label="EIG, top-12 (original)"); ax[0].plot(grid, eigK(p0, .2, 72), "s-", label="EIG, all 72")
ax[0].set_xlabel("location x"); ax[0].set_ylabel("bits"); ax[0].legend(fontsize=8); ax[0].set_title("Expected information gain, uniform prior, σ = 0.2")
ax[1].plot(grid, predvar(p0), "o-", color="#55A868"); ax[1].set_xlabel("location x"); ax[1].set_ylabel("variance"); ax[1].set_title("Posterior predictive variance")
savefig("MCI-013_fig0_concept")
print("First choice: EIG top-12 x =", grid[np.argmax(eigK(p0, .2, 12))], "| EIG full x =", grid[np.argmax(eigK(p0, .2, 72))], "| max variance x =", grid[np.argmax(predvar(p0))])
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-013 experiment (H0)
Code copied from the original (seed 13): 120 paired trials per noise level, eight measurements by EIG (top-12) or random locations, then the outside-grammar validation experiment.
"""),
C(r'''
SEED = 13
def eig(p, sigma): return eigK(p, sigma, 12)
def update(p, i, y, sigma):
    lp = np.log(np.maximum(p, 1e-300)) - .5*((y - F[i])/sigma)**2; return np.exp(lp - logsumexp(lp))
print('Kandidat:', len(W), 'lokasi:', len(grid)); print('EIG prior min/max:', eig(p0, .2).min(), eig(p0, .2).max())
def run(truefun, sigma, noise, randomloc, active):
    p = np.ones(len(W))/len(W); hist = []; loc = []
    for t in range(len(noise)):
        i = int(np.argmax(eig(p, sigma))) if active else int(randomloc[t]); loc.append(i)
        p = update(p, i, truefun(grid[i]) + noise[t], sigma); hist.append(p.copy())
    return np.array(hist), loc
rng = np.random.default_rng(SEED); rows = []
for sigma in [.2, .5]:
    for trial in range(120):
        truth = int(rng.integers(len(W))); fun = lambda x: basis(x)@W[truth]
        noise = rng.normal(0, sigma, 8); loc = rng.integers(len(grid), size=8)
        for active in [False, True]:
            hist, _ = run(fun, sigma, noise, loc, active)
            for j, p in enumerate(hist): rows.append((sigma, trial, 'EIG' if active else 'Random', j + 1, int(p.argmax() == truth), p[truth], -np.sum(p*np.log2(np.maximum(p, 1e-300)))))
dfA = pd.DataFrame(rows, columns=['sigma', 'trial', 'method', 'n', 'correct', 'p_truth', 'entropy'])
print(dfA[dfA.n == 8].groupby(['sigma', 'method'])[['correct', 'p_truth', 'entropy']].mean().to_string(float_format=lambda x: f'{x:.4f}'))
for sigma in [.2, .5]:
    a = dfA[(dfA.n == 8) & (dfA.sigma == sigma)].pivot(index='trial', columns='method', values='correct'); d = a.EIG - a.Random
    print('sigma', sigma, 'paired difference', d.mean(), 'approx 95% CI', d.mean() + np.array([-1, 1])*1.96*d.std(ddof=1)/np.sqrt(len(d)))
rows2 = []; sigma = .2
for case, fun in [('inside', lambda x: x + x*x), ('outside', lambda x: 2*x*x + .5*np.sin(3*np.pi*x))]:
    for trial in range(100):
        hist, loc = run(fun, sigma, rng.normal(0, sigma, 8), rng.integers(len(grid), size=8), True)
        p = hist[-1]; w = W[p.argmax()]; xv = rng.uniform(-1, 1, 25); yv = fun(xv) + rng.normal(0, sigma, 25)
        stat = np.sum(((yv - basis(xv)@w)/sigma)**2); rows2.append((case, p.max(), stat > chi2.ppf(.99, 25), p.max() > .95))
rA2 = pd.DataFrame(rows2, columns=['case', 'confidence', 'reject', 'high_confidence']); print(rA2.groupby('case').mean().to_string(float_format=lambda x: f'{x:.4f}'))
'''),
M(r"""
### 4.2 Part B — design rules compared (H1, H2)
Seed 1313; 300 paired trials per noise level (σ = 0.2, 0.5). Every rule sees the same true law and the same noise sequence. Rules:
- `random` (original baseline);
- `fixed spread`: 8 evenly spaced grid points, non-adaptive;
- `max variance`: adaptive, the largest posterior predictive variance;
- `EIG top-12` (original);
- `EIG full`: all 72 candidates.

We report exact identification after 4 and 8 measurements, paired differences relative to EIG top-12 with 95% intervals, and wall-clock time per decision.
"""),
C(r'''
rng = np.random.default_rng(1313); FIX = np.round(np.linspace(0, 20, 8)).astype(int)
RULES = ["random", "fixed spread", "max variance", "EIG top-12", "EIG full"]; timing = {r: [] for r in RULES}
def choose(rule, p, sigma, t, rl):
    t0 = time.perf_counter()
    if rule == "random": i = int(rl[t])
    elif rule == "fixed spread": i = int(FIX[t])
    elif rule == "max variance": i = int(np.argmax(predvar(p)))
    elif rule == "EIG top-12": i = int(np.argmax(eigK(p, sigma, 12)))
    else: i = int(np.argmax(eigK(p, sigma, 72)))
    timing[rule].append(time.perf_counter() - t0); return i
rows = []
for sigma in [.2, .5]:
    for trial in range(300):
        truth = int(rng.integers(72)); noise = rng.normal(0, sigma, 8); rl = rng.integers(21, size=8)
        for rule in RULES:
            p = np.ones(72)/72
            for t in range(8):
                i = choose(rule, p, sigma, t, rl); p = update(p, i, F[i, truth] + noise[t], sigma)
                if t + 1 in (4, 8): rows.append(dict(sigma=sigma, trial=trial, rule=rule, n=t + 1, correct=int(p.argmax() == truth)))
RB = pd.DataFrame(rows)
tab = RB.pivot_table(index=["sigma", "n"], columns="rule", values="correct")[RULES]*100
print("Table B1 — Exact identification (%), 300 paired trials"); print(tab.round(1).to_string())
diffs = []
for (s, n), g in RB.groupby(["sigma", "n"]):
    P = g.pivot(index="trial", columns="rule", values="correct")
    for r in RULES:
        if r == "EIG top-12": continue
        d = P[r] - P["EIG top-12"]; diffs.append(dict(sigma=s, n=n, rule=r, diff_pct=100*d.mean(), ci_low=100*(d.mean() - 1.96*d.std(ddof=1)/np.sqrt(len(d))), ci_high=100*(d.mean() + 1.96*d.std(ddof=1)/np.sqrt(len(d)))))
DB = pd.DataFrame(diffs); print("\nTable B2 — Paired difference versus EIG top-12 (percentage points, 95% CI)"); print(DB.round(1).to_string(index=False))
print("\nMean time per decision (ms):", {r: round(1000*np.mean(v), 3) for r, v in timing.items()})
'''),
M(r"""
### 4.3 Part C — how far outside the grammar must a law be to be noticed? (H3)
Seed 1314; σ = 0.2; 200 trials per setting; EIG top-12 with eight measurements (as in the original), then validation on 25 fresh uniform points at the 99% χ² level. Two kinds of departure from the in-grammar law x + x²:
- an **extra term**: + ε·sin(3πx);
- a **wrong coefficient**: (1 + δ)·x + x², since the grammar allows only coefficients ±1.

For the coefficient case, the analytic power of §2.3 is shown alongside the simulation.
"""),
C(r'''
rng = np.random.default_rng(1314); sigma = .2; crit = chi2.ppf(.99, 25); rows = []
for kind, vals in [("extra term ε·sin(3πx)", [0, .05, .1, .2, .3, .5]), ("coefficient (1+δ)·x", [0, .1, .2, .3, .4, .5])]:
    for v in vals:
        fun = (lambda x, v=v: x + x*x + v*np.sin(3*np.pi*x)) if kind.startswith("extra") else (lambda x, v=v: (1 + v)*x + x*x)
        conf, rej, struct = [], [], []
        for _ in range(200):
            p = np.ones(72)/72
            for t in range(8):
                i = int(np.argmax(eig(p, sigma))); p = update(p, i, fun(grid[i]) + rng.normal(0, sigma), sigma)
            w = W[p.argmax()]; xv = rng.uniform(-1, 1, 25); yv = fun(xv) + rng.normal(0, sigma, 25)
            rej.append(np.sum(((yv - basis(xv)@w)/sigma)**2) > crit); conf.append(p.max() > .95); struct.append(labels[p.argmax()] == '+1*x +1*x^2')
        power = float(ncx2.sf(crit, 25, 25*v*v/(3*sigma*sigma))) if (kind.startswith("coef") and v > 0) else np.nan
        rows.append(dict(departure=kind, size=v, posterior_gt_095_pct=100*np.mean(conf), MAP_is_x_plus_x2_pct=100*np.mean(struct), rejected_pct=100*np.mean(rej), analytic_power_pct=100*power))
RC = pd.DataFrame(rows); print("Table C — Confidence versus detection when the law is (slightly) outside the grammar"); print(RC.round({"size": 2, "posterior_gt_095_pct": 1, "MAP_is_x_plus_x2_pct": 1, "rejected_pct": 1, "analytic_power_pct": 1}).to_string(index=False))
'''),
M("## 5. Results tables\nTables A, B1–B2 and C are printed above. Summary for eight measurements:"),
C(r'''
print(tab.xs(8, level="n").round(1).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for i, s in enumerate([.2, .5]):
    for m, g in dfA[dfA.sigma == s].groupby("method"): ax[i].plot(g.groupby("n").correct.mean(), marker="o", label=m)
    ax[i].set_title(f"σ = {s}"); ax[i].set_xlabel("Measurements"); ax[i].set_ylabel("Exact identification"); ax[i].set_ylim(0, 1.05); ax[i].legend()
fig.suptitle("Fig. 1 — MCI-013 as originally executed (120 trials)"); savefig("MCI-013_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Five design rules, eight measurements (H1, H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, s in zip(ax, [.2, .5]):
    v = tab.loc[(s, 8)]; se = np.sqrt(v/100*(1 - v/100)/300)*100
    a.bar(range(5), v.values, yerr=1.96*se.values, capsize=3, color=["#999999", "#8172B2", "#55A868", "#4C72B0", "#DD8452"]); a.set_xticks(range(5), RULES, rotation=20)
    a.set_title(f"σ = {s}"); a.set_ylim(0, 105)
    for j, x in enumerate(v.values): a.text(j, x + 2, f"{x:.0f}", ha="center", fontsize=8)
ax[0].set_ylabel("Exact identification after 8 measurements (%)"); fig.suptitle("Fig. 2 — 300 paired trials (bars: 95% intervals)"); savefig("MCI-013_fig2_rules")
'''),
interp("F2", I),
M("### Figure 3 — Confidently wrong below the detection limit (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, kind in zip(ax, RC.departure.unique()):
    d = RC[RC.departure == kind]; a.plot(d["size"], d.posterior_gt_095_pct, "o-", label="posterior of MAP > 0.95"); a.plot(d["size"], d.rejected_pct, "s-", label="rejected by fresh-data check")
    if d.analytic_power_pct.notna().any(): a.plot(d["size"], d.analytic_power_pct, ":", color="k", label="analytic power (§2.3)")
    a.set_xlabel("size of departure"); a.set_title(kind); a.set_ylim(-3, 103)
ax[0].set_ylabel("% of trials"); ax[1].legend(fontsize=8); fig.suptitle("Fig. 3 — Law x + x² perturbed outside the grammar, σ = 0.2"); savefig("MCI-013_fig3_outside")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's: a law far outside the grammar (2x² + 0.5 sin 3πx) is confidently assigned to a candidate yet always rejected on fresh data. Added here: a law with the right *form* but a coefficient of 1.2 is assigned to x + x² with posterior above 0.95 in essentially every trial, and passes the fresh-data check in most of them."),
C(r'''
print(RC[(RC.departure.str.startswith("coef")) & (RC["size"].isin([.2, .3]))].round({"size": 2, "posterior_gt_095_pct": 1, "MAP_is_x_plus_x2_pct": 1, "rejected_pct": 1, "analytic_power_pct": 1}).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value and table exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A complete miniature loop (generate, measure, update, check), with paired comparisons and stated intervals.
- Fresh-data model checking, which is what MCI-011 showed to be necessary.
- An honest list of limitations, including the top-12 index tie-break.
- No novelty claim.

**Findings**
1. *Random is the only baseline.* Stronger baselines change the conclusion (Part B).
2. *Title versus content.* "Autonomous hypothesis generation" here means enumerating a fixed grammar with unit coefficients, as the original itself states. A discovery claim would need continuous coefficients and grammar growth.
3. *Validation power is not analysed.* A non-rejection is weak evidence when the departure is below the detection limit (Part C).
4. *Text-only audit claim* about MCI-012 ("output stream identik: True"). It has been replaced in the vault copy by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes |
| Standard baseline | Fixed space-filling design; uncertainty sampling (max predictive variance); full EIG |
| Truth outside the candidate set | Yes; graded departures (Part C) |
| Misses and false acceptances | Identification rate; confident-wrong and acceptance rates |
| Uncertainty, seeds, saved figures | Yes; paired 95% intervals |

**Limitations.**
- A fixed grid of 21 locations and a 72-candidate grammar with unit coefficients.
- Known Gaussian noise; eight measurements.
- One validation design (25 uniform points).
- Timings are machine-specific and indicative only.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Cover, T. M., & Thomas, J. A. (2006). *Elements of information theory* (2nd ed.). Wiley.
- Lindley, D. V. (1956). On a measure of the information provided by an experiment. *Annals of Mathematical Statistics, 27*(4), 986–1005.
- Settles, B. (2012). *Active learning* (Synthesis Lectures on Artificial Intelligence and Machine Learning). Morgan & Claypool.

**MCI records.** Audit: `quarantine/MCI-013/AUDIT.md` · Decisions D-011, D-012.
"""),
]
