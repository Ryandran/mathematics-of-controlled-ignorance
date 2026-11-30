from common import *

def cells(I):
    return [
identity("MCI-015", "Adaptive Contradiction Search", "MCI-015_Adaptive_Contradiction_Search.ipynb",
         "Where should one measure to contradict an accepted law, and when does adapting the search to early data pay off?",
         {"pillar": "II/III — Searching actively for evidence against the current model",
          "provenance": "Stage 15 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code; original written in Indonesian). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

A law that has only been confirmed where it was built cannot be trusted elsewhere. MCI-015 formalises a search for **contradictions**. The accepted law is $f(x) = x^2$. Every alternative $g_c(x) = x^2 + c\,q(x)$, with $q(x) = x(x^2-1)$, agrees with it at $x \in \{-1, 0, 1\}$. Repeating "confirmations" there can never reveal a difference.

The original makes two experiments.
1. **Fixed designs** with eight observations: confirmation points, random points, and all points at $x = 1/\sqrt3$, where $|q|$ and the KL divergence are largest. The test is a score test of $c = 0$.
2. **Two-stage adaptive search.** The contradiction lives on one side ($x > 0$ or $x < 0$); two pilot observations choose the side, and six new observations test it. The comparators are a random side and a "balanced" design with Bonferroni correction.

The derivation is correct and the original is explicit that the alternative family and costs are its own choices. The fixed-design result is the same principle as MCI-007 (measure where candidates disagree most).

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | If the accepted law has an unknown coefficient ($y = a x^2$), the single-point design at $1/\sqrt3$ has *zero* power, because the null absorbs the deviation. A symmetric pair $\pm 1/\sqrt3$ with the same budget restores full power. | Counterexample (MCI-007 revisited) |
| **H2** | The original's "balanced" comparator used 6 of the 8 observations. At equal budget, a balanced design with an exact max test is competitive with the two-stage adaptive search when there are only two candidate regions. | Baseline test |
| **H3** | The value of adaptive search grows with the number of regions where a contradiction might lie; the best pilot size depends on the effect size. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Fixed null (the original's setting)
With $y_i = x_i^2 + c\,q(x_i) + \varepsilon_i$, $\varepsilon_i \sim N(0,\sigma^2)$, the score statistic is $Z = \sum q(x_i)(y_i - x_i^2)\big/\big(\sigma\sqrt{\sum q(x_i)^2}\big) \sim N(\mu, 1)$ with $\mu = c\sqrt{\sum q(x_i)^2}/\sigma$. Power is maximised by placing every observation where $|q|$ is largest, at $x = \pm 1/\sqrt3$, where $|q| = 2/(3\sqrt3) \approx 0.385$.

### 2.2 Null with an unknown coefficient
If the accepted law is $y = a x^2$ with $a$ unknown, only the part of $q$ that cannot be absorbed by rescaling $x^2$ is testable:
$$q_\perp = q - x^2\,\frac{\langle x^2, q\rangle}{\langle x^2, x^2\rangle}, \qquad Z = \frac{\langle q_\perp, y\rangle}{\sigma\,\|q_\perp\|}, \qquad \mu = \frac{c\,\|q_\perp\|}{\sigma}.$$
- **Single support point.** $q_\perp = 0$, so the power is zero for every $c$. This is the same proposition as in MCI-007.
- **Symmetric pair** $\{+t, -t\}$ with equal weights. Here $q$ is odd and $x^2$ is even, so $\langle x^2, q\rangle = 0$ and $q_\perp = q$. Such a pair is as powerful as the single point in the fixed-null case.

### 2.3 Several candidate regions: balanced versus two-stage
Suppose a contradiction lies in one of $K$ regions, with per-observation standardised effect $\delta = c\,|q(1/\sqrt3)|/\sigma$, and the total budget is $n$.

**Balanced design.** Allocate $n/K$ observations to each region and reject when $\max_k |Z_k| > c_K$, where $P(\max_k |Z_k| > c_K) = 0.05$ under the null (exact, independent regions). Detection *and* identification require the true region's statistic to be the largest and to exceed $c_K$.

**Two-stage design.** Use $p$ pilot observations per region, choose the largest $|$pilot$|$, and test the chosen region with the remaining $n - pK$ observations at two-sided 5%.

Balancing pays the multiplicity penalty $c_K$ but uses all the data. The two-stage design avoids the penalty but spends $pK$ observations on choosing.

*Status: §2.1 established (score test); §2.2 elementary, as in MCI-007; §2.3 standard design comparison, evaluated numerically below.*
"""),
M("## 3. Conceptual illustration\nLeft: laws that agree at the confirmation points. Right: the testable part of q at one point versus a symmetric pair when the null's coefficient is unknown."),
C(SETUP),
C(r'''
from scipy.stats import norm
from scipy.optimize import brentq
import scipy; print("SciPy", scipy.__version__)
q = lambda x: x*(x*x - 1); opt = 1/np.sqrt(3); xx = np.linspace(-1, 1, 501)
def q_perp_norm(X):                                        # ||q_perp|| for one design (rows of X are designs)
    X = np.atleast_2d(X); Q, G = q(X), X*X
    proj = np.divide((Q*G).sum(1), (G*G).sum(1), out=np.zeros(len(X)), where=(G*G).sum(1) > 0)
    R = Q - proj[:, None]*G; return np.sqrt((R*R).sum(1))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for c0 in [-1, -.5, 0, .5, 1]: ax[0].plot(xx, xx*xx + c0*q(xx), label=f"c = {c0}")
ax[0].scatter([-1, 0, 1], [1, 0, 1], color="k", zorder=5); ax[0].legend(fontsize=7); ax[0].set_title("Agreement at the confirmation points")
designs = {"8 × (1/√3)": np.full(8, opt), "4 × (+1/√3), 4 × (−1/√3)": np.r_[np.full(4, opt), np.full(4, -opt)], "8 × confirmation {−1,0,1}": np.array([-1, 0, 1, -1, 0, 1, -1, 1.])}
vals = [float(np.sqrt((q(d)**2).sum())) for d in designs.values()]; vperp = [float(q_perp_norm(d)[0]) for d in designs.values()]
w = .38; ax[1].bar(np.arange(3) - w/2, vals, w, label="‖q‖: null fully known"); ax[1].bar(np.arange(3) + w/2, vperp, w, label="‖q⊥‖: null coefficient unknown")
ax[1].set_xticks(range(3), designs.keys(), fontsize=8); ax[1].set_ylabel("Testable signal per unit c"); ax[1].legend(fontsize=8); ax[1].set_title("What a design can test")
savefig("MCI-015_fig0_concept"); print({k: (round(a, 4), round(b, 4)) for k, a, b in zip(designs, vals, vperp)})
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-015 experiments (H0)
Code copied from the original (seed 15): fixed designs (10,000 trials per condition, with analytic power) and the two-stage adaptive experiment.
"""),
C(r'''
rng = np.random.default_rng(15)
x = np.linspace(-1, 1, 501); assert np.all(q(np.array([-1., 0., 1.])) == 0)
T = 10000; n = 8; sigma = .25; alpha = .05; crit = norm.ppf(1 - alpha/2); rows = []
for c0 in [0, .1, .25, .5, 1]:
    for strategy in ['Confirmation', 'Random', 'Maximin KL']:
        X = rng.choice([-1., 0., 1.], (T, n)) if strategy == 'Confirmation' else rng.uniform(-1, 1, (T, n)) if strategy == 'Random' else np.full((T, n), opt)
        Q = q(X); S = (Q*Q).sum(1); Z = np.divide((Q*(c0*Q + rng.normal(0, sigma, (T, n)))).sum(1), sigma*np.sqrt(S), out=np.zeros(T), where=S > 0)
        mu = c0*np.sqrt(S)/sigma; power = np.where(S > 0, norm.cdf(-crit - mu) + norm.sf(crit - mu), 0)
        rows.append([c0, strategy, np.mean(abs(Z) > crit), power.mean()])
dfA = pd.DataFrame(rows, columns=['c', 'strategy', 'rejection', 'analytic']); print(dfA.round(5).to_string()); assert np.max(abs(dfA.rejection - dfA.analytic)) < .025
rows = []
for amp in [0, .25, .5, 1]:
    side = rng.integers(0, 2, T); signal = amp*(np.arange(2)[None, :] == side[:, None])*abs(q(opt))
    pilot = signal + rng.normal(0, sigma, (T, 2)); chosen = np.argmax(abs(pilot), axis=1)
    for name, sel in [('Adaptive', chosen), ('Random side', rng.integers(0, 2, T))]:
        z = np.sqrt(6)*signal[np.arange(T), sel]/sigma + rng.normal(size=T); rows.append([amp, name, np.mean(abs(z) > crit), np.mean(sel == side)])
    z = np.sqrt(3)*signal/sigma + rng.normal(size=(T, 2)); rows.append([amp, 'Balanced Bonferroni', np.mean(np.max(abs(z), axis=1) > norm.ppf(1 - alpha/4)), np.nan])
aA = pd.DataFrame(rows, columns=['amplitude', 'strategy', 'rejection', 'correct_side']); print(aA.round(5).to_string())
'''),
M(r"""
### 4.2 Part B — the accepted law has an unknown coefficient (H1)
Seed 1515; 10,000 trials per setting; n = 8; σ = 0.25; true $a = 1$, estimated from the data. The test of §2.2 is used. Designs:
- `single point 1/√3` (the original's optimum);
- `symmetric ±1/√3` (4 + 4);
- `random uniform`;
- `confirmation {−1,0,1}`.

When $q_\perp = 0$ the test cannot be formed, and the design retains the null (power 0). Analytic power is shown alongside.
"""),
C(r'''
rng = np.random.default_rng(1515); T = 10000; rows = []
DES = {"single point 1/√3": lambda: np.full((T, n), opt), "symmetric ±1/√3": lambda: np.tile(np.r_[np.full(4, opt), np.full(4, -opt)], (T, 1)),
       "random uniform": lambda: rng.uniform(-1, 1, (T, n)), "confirmation {−1,0,1}": lambda: rng.choice([-1., 0., 1.], (T, n))}
for c0 in [0, .1, .25, .5, 1]:
    for name, mk in DES.items():
        X = mk(); G = X*X; Q = q(X); y = G*1.0 + c0*Q + rng.normal(0, sigma, (T, n))
        proj = np.divide((Q*G).sum(1), (G*G).sum(1), out=np.zeros(T), where=(G*G).sum(1) > 0); R = Q - proj[:, None]*G; nr = np.sqrt((R*R).sum(1))
        Z = np.divide((R*y).sum(1), sigma*nr, out=np.zeros(T), where=nr > 1e-12); mu = c0*nr/sigma
        rows.append(dict(c=c0, design=name, rejection=np.mean((np.abs(Z) > crit) & (nr > 1e-12)), analytic=np.mean(np.where(nr > 1e-12, norm.cdf(-crit - mu) + norm.sf(crit - mu), 0))))
RB = pd.DataFrame(rows); print("Table B — Rejection rate when the null's coefficient is estimated (n = 8, σ = 0.25)")
print(RB.pivot(index="c", columns="design", values="rejection")[list(DES)].round(4).to_string())
print("\nMax |simulated − analytic| =", round(float(np.max(np.abs(RB.rejection - RB.analytic))), 4))
'''),
M(r"""
### 4.3 Part C — balanced versus two-stage search at equal budget (H2, H3)
Seed 1516; 20,000 trials per setting; σ = 0.25. A contradiction of amplitude $c$ lies in one of $K$ regions, chosen at random; observations are made at the point of maximal $|q|$ in each region. Designs:
- `balanced, exact max test` (n/K per region);
- `two-stage, pilot p = 1` and `p = 2` per region;
- the original's `balanced Bonferroni with 6 obs` (only for K = 2, n = 8).

We report the probability of detecting **and** identifying the right region, and also the plain rejection rate (the original's metric).
"""),
C(r'''
rng = np.random.default_rng(1516); T = 20000; qo = abs(q(opt)); rows = []
def run_regions(K, nbud, amp):
    d = amp*qo/sigma; true = rng.integers(0, K, T); Mk = np.zeros((T, K)); Mk[np.arange(T), true] = 1; out = {}
    cK = brentq(lambda cc: 1 - (2*norm.cdf(cc) - 1)**K - .05, 1, 6)
    z = d*np.sqrt(nbud//K)*Mk + rng.normal(size=(T, K)); hit = np.abs(z).max(1) > cK
    out["balanced, exact max test"] = (np.mean(hit & (np.abs(z).argmax(1) == true)), np.mean(hit))
    for p in [1, 2]:
        if p*K >= nbud: continue
        pil = d*np.sqrt(p)*Mk + rng.normal(size=(T, K)); ch = np.abs(pil).argmax(1)
        zf = d*np.sqrt(nbud - p*K)*(ch == true) + rng.normal(size=T); rej = np.abs(zf) > crit
        out[f"two-stage, pilot p = {p}"] = (np.mean(rej & (ch == true)), np.mean(rej))
    if K == 2 and nbud == 8:
        z6 = d*np.sqrt(3)*Mk + rng.normal(size=(T, K)); hit6 = np.abs(z6).max(1) > norm.ppf(1 - .05/4)
        out["balanced Bonferroni, 6 obs (original)"] = (np.mean(hit6 & (np.abs(z6).argmax(1) == true)), np.mean(hit6))
    return out
for (K, nbud) in [(2, 8), (2, 16), (4, 16), (8, 16)]:
    for amp in [0, .25, .5, 1]:
        for name, (di, rj) in run_regions(K, nbud, amp).items(): rows.append(dict(K=K, n=nbud, amplitude=amp, design=name, detect_and_identify=di, rejection=rj))
RC = pd.DataFrame(rows)
print("Table C — Detect AND identify the region (amplitude 0: false-alarm rate in the 'rejection' column)")
print(RC.pivot_table(index=["K", "n", "amplitude"], columns="design", values="detect_and_identify").round(3).to_string())
print("\nPlain rejection rate (original's metric)"); print(RC.pivot_table(index=["K", "n", "amplitude"], columns="design", values="rejection").round(3).to_string())
'''),
M("## 5. Results tables\nTables A, B and C are printed above. Summary at amplitude 1:"),
C(r'''
print(RC[RC.amplitude == 1].pivot_table(index=["K", "n"], columns="design", values="detect_and_identify").round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiments reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for name, g in dfA.groupby("strategy"): ax[0].plot(g.c, g.rejection, marker="o", label=name)
ax[0].set_xlabel("Alternative amplitude c"); ax[0].set_ylabel("Rejection rate"); ax[0].legend(fontsize=8); ax[0].set_title("Fixed designs, n = 8")
for name, g in aA.groupby("strategy"): ax[1].plot(g.amplitude, g.rejection, marker="o", label=name)
ax[1].set_xlabel("Alternative amplitude"); ax[1].set_ylabel("Rejection rate"); ax[1].legend(fontsize=8); ax[1].set_title("Two-stage adaptive search")
fig.suptitle("Fig. 1 — MCI-015 as originally executed"); savefig("MCI-015_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — When the null's coefficient is unknown (H1)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4))
for name in DES:
    g = RB[RB.design == name]; ax.plot(g.c, g.rejection, "o", label=f"{name} (sim.)"); ax.plot(g.c, g.analytic, "-", alpha=.5, color=ax.lines[-1].get_color())
ax.axhline(.05, color="grey", ls=":"); ax.set_xlabel("Alternative amplitude c"); ax.set_ylabel("Rejection rate"); ax.legend(fontsize=8)
ax.set_title("Fig. 2 — Null y = a·x² with a estimated; n = 8, σ = 0.25 (lines: analytic)"); savefig("MCI-015_fig2_composite_null")
'''),
interp("F2", I),
M("### Figure 3 — Balanced versus two-stage at equal budget (H2, H3)"),
C(r'''
COL = {"balanced, exact max test": "#C44E52", "two-stage, pilot p = 1": "#4C72B0", "two-stage, pilot p = 2": "#55A868", "balanced Bonferroni, 6 obs (original)": "#999999"}
cases = [(2, 8), (2, 16), (4, 16), (8, 16)]; fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
for a_, (K, nb) in zip(ax, cases):
    d = RC[(RC.K == K) & (RC.n == nb) & (RC.amplitude > 0)]
    for name, g in d.groupby("design"): a_.plot(g.amplitude, g.detect_and_identify, marker="o", color=COL[name], label=name)
    a_.set_title(f"K = {K} regions, n = {nb}"); a_.set_xlabel("amplitude")
ax[0].set_ylabel("P(detect and identify)")
fig.legend(handles=[plt.Line2D([], [], color=c, marker="o", label=l) for l, c in COL.items()], loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(.5, -.06))
fig.suptitle("Fig. 3 — 20,000 trials per point (same colour = same design in every panel)"); savefig("MCI-015_fig3_adaptive")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's: for any finite set of observation points, $f(x) + c\\prod_i (x - x_i)$ agrees with $f$ on all of them, so no finite confirmation set guarantees global truth without restricting the function class. Added here: the single-point design that is optimal for a fully known null is blind once the null has one free coefficient (Part B)."),
C(r'''
print(RB[RB.design == "single point 1/√3"][["c", "rejection", "analytic"]].to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value and table exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A correct KL and score-test derivation, with analytic power checked against simulation.
- A clear statement that confirmation points cannot contradict.
- Pilot data are kept separate from the final test.
- Honest scope.

**Findings**
1. *The fixed-design result repeats MCI-007* (measure where the laws differ most), with the same blind spot: a fully specified null.
2. *Unequal budgets in the adaptive comparison.* The balanced comparator used 3 + 3 = 6 observations against 8 for the adaptive search.
3. *Metric.* The plain rejection rate counts rejections caused by a wrongly chosen region as successes. Detection plus identification is the relevant quantity for a contradiction search.
4. *Text-only audit claim* ("Eksekusi ulang MCI-014 berhasil; stream teks identik: True"). It has been replaced in the vault copy by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes; true region and amplitude used only for scoring |
| Standard baseline | Balanced design with exact max test at equal budget; composite-null score test |
| Truth outside the candidate set | Not tested (alternatives are within the family) |
| Misses and false discoveries | Detect-and-identify rate; null rejection rate |
| Uncertainty, seeds, saved figures | Yes; analytic curves for Parts A and B |

**Limitations.**
- Known σ; one alternative direction per region; regions independent.
- Equal costs, two pilot sizes, a fixed total budget.
- The exact max test assumes independent regional statistics.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Atkinson, A. C., & Fedorov, V. V. (1975). The design of experiments for discriminating between two rival models. *Biometrika, 62*(1), 57–70. https://doi.org/10.1093/biomet/62.1.57
- Cover, T. M., & Thomas, J. A. (2006). *Elements of information theory* (2nd ed.). Wiley.
- Cox, D. R. (1975). A note on data-splitting for the evaluation of significance levels. *Biometrika, 62*(2), 441–444.

**MCI records.** Audit: `quarantine/MCI-015/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-007 (composite discrimination), MCI-014 (exact max test).
"""),
]
