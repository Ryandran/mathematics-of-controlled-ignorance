from common import *

def cells(I):
    return [
identity("MCI-019", "Adaptive Epistemic Expansion", "MCI-019_Adaptive_Epistemic_Expansion.ipynb",
         "How should a limited observation budget be spread over unexplored directions when a hidden mechanism may lie anywhere?",
         {"pillar": "II/III — Allocating exploration under a budget",
          "provenance": "Stage 19 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-019 studies exploration under a budget, in two settings.
1. **Noiseless search.** A hidden coordinate among $d = 64$ is found on first visit. Querying without replacement covers $\min(n/d, 1)$, while i.i.d. random queries cover $1 - (1 - 1/d)^n$. These are classical occupancy facts, stated correctly.
2. **Noisy search.** One of 16 coordinates carries a signal of amplitude $a$; the budget is 32 unit-noise measurements. Three policies are compared:
   - **random focus:** 16 pilot measurements, then 16 measurements on a random coordinate;
   - **balanced:** 16 pilot measurements are *discarded*, 16 validation measurements are spread one per coordinate, and a Bonferroni max test is applied;
   - **adaptive focus:** 16 fresh measurements on the coordinate with the largest pilot value.

Adaptive focus wins clearly (at a = 2, 59.4% correct against 22.9% for balanced).

The original states that its balanced and random policies "discard pilot information deliberately … not optimized competitors". This is honest, but it means the main comparison is against a deliberately weakened baseline. MCI-014 and MCI-015 showed what a fair balanced baseline looks like: pool all measurements and use an exact max test.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | Against a balanced design that uses all 32 measurements with an exact max test, adaptive focus loses its advantage at moderate-to-large amplitudes. | Baseline test |
| **H2** | A multi-stage policy that narrows gradually (pilot → top 4 → final 1, with fresh data only for the final test) outperforms both single-stage designs, across d = 4–64. | Test |
| **H3** | Calibration of max-type tests depends on the noise tails. With heavy-tailed noise, the balanced max test's false alarms rise above 5%, while tests based on averages of fresh measurements stay close to nominal. | Limit |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Noiseless coverage (established)
For i.i.d. uniform queries, the probability that a given coordinate is unvisited after $n$ queries is $(1 - 1/d)^n$, so the expected coverage is $C_R(n) = 1 - (1 - 1/d)^n$. A random permutation gives $C_S(n) = \min(n/d, 1)$. Before the first hit all observations are identical, so no policy can beat $\min(n/d, 1)$ against a uniform target. This is classical occupancy and search theory.

### 2.2 Fair balanced baseline
With two measurements per coordinate, $z_j = (y_{j1} + y_{j2})/\sqrt2 \sim N(\sqrt2\,a\,1[j = j^*], 1)$. Declare $\arg\max_j z_j$ if $\max_j z_j > c$, with $P(\max_j Z_j > c) = 0.05$ under the null, i.e. $c = \Phi^{-1}(0.95^{1/d})$. This is the exact one-sided max test (Cox's exact procedure, MCI-014).

### 2.3 Gradual narrowing
1. Measure each of the $d$ coordinates once.
2. Measure the top 4 by pilot value $d/8$ more times each, and choose the best by the pooled mean.
3. Spend the remaining budget on *fresh* measurements of the chosen coordinate, tested at one-sided 5%.

The final test uses only fresh data, so its level is exact under the null. This is a simple instance of successive elimination for best-arm identification (Karnin, Koren & Somekh, 2013), followed by an independent confirmation.

### 2.4 Tails and max statistics
The threshold of a max test over $d$ statistics sits far in the tail of each statistic, where the Gaussian approximation is weakest. An average of $m$ fresh measurements is closer to Gaussian (central limit theorem). Max tests are therefore more sensitive to heavy-tailed noise.

*Status: §2.1 established and in the original; §2.2–2.4 standard constructions applied here.*
"""),
M("## 3. Conceptual illustration\nLeft: noiseless coverage, with and without replacement (d = 64). Right: how the 32 measurements are spent by each policy (d = 16)."),
C(SETUP),
C(r'''
from scipy.stats import norm
from scipy.optimize import brentq
import scipy; print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); x = np.arange(129)
ax[0].plot(x, 1 - (1 - 1/64)**x, label="i.i.d. random queries"); ax[0].plot(x, np.minimum(x/64, 1), label="without replacement"); ax[0].set_xlabel("queries"); ax[0].set_ylabel("discovery probability"); ax[0].legend(); ax[0].set_title("Noiseless coverage, d = 64")
pol = ["random focus", "balanced (orig.)", "adaptive focus", "balanced exact", "gradual narrowing"]
alloc = {"pilot (all coords)": [16, 16, 16, 16, 16], "spread / narrowing": [0, 16, 0, 16, 8], "fresh final test": [16, 0, 16, 0, 8]}
used = {"pilot (all coords)": [0, 0, 0, 1, 0]}
bottom = np.zeros(5)
for lab, v in alloc.items(): ax[1].barh(pol, v, left=bottom, label=lab); bottom += np.array(v)
ax[1].set_xlabel("measurements (budget 32)"); ax[1].legend(fontsize=8, loc="lower right"); ax[1].set_title("Budget allocation, d = 16")
ax[1].text(33, 1, "pilot discarded", va="center", fontsize=8, color="crimson"); ax[1].set_xlim(0, 44)
savefig("MCI-019_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-019 experiment (H0)
Code copied from the original (seed 19): noiseless coverage (20,000 trials), then the three noisy policies (30,000 trials, amplitudes 0–4), and the known-target repetition example.
"""),
C(r'''
rng = np.random.default_rng(19)
d, N = 64, 20000; budgets = np.array([8, 16, 32, 64, 96, 128])
random_draws = rng.integers(d, size=(N, budgets[-1])); target = rng.integers(d, size=N); position = rng.integers(1, d + 1, size=N); rowsA = []
for n in budgets:
    draw = random_draws[:, :n]; hit = (draw == target[:, None]).any(axis=1).mean(); coverage = np.mean([len(np.unique(row))/d for row in draw]); sys_hit = (position <= n).mean()
    rowsA.append([n, coverage, hit, 1 - (1 - 1/d)**n, sys_hit, min(n/d, 1)])
print('n | MC coverage | MC hit | exact random | MC systematic hit | exact systematic')
for row in rowsA: print('%3d %.5f %.5f %.5f %.5f %.5f' % tuple(row))
d2 = 16; N2 = 30000; alpha = .05
j = rng.integers(d2, size=N2); idx = np.arange(N2); pilot_noise = rng.normal(size=(N2, d2)); val_noise = rng.normal(size=(N2, d2)); focus_noise = rng.normal(size=(N2, 16)); random_j = rng.integers(d2, size=N2)
resultsA = []
for a in [0, .5, 1, 2, 3, 4]:
    h = np.zeros((N2, d2)); h[idx, j] = a; pilot = pilot_noise + h; adapt_j = pilot.argmax(1); balanced = val_noise + h; bal_j = balanced.argmax(1)
    for name, chosen, stat, threshold in [('Random focus', random_j, focus_noise.mean(1)*4 + 4*h[idx, random_j], norm.isf(alpha)), ('Balanced', bal_j, balanced[idx, bal_j], norm.isf(alpha/d2)),
                                          ('Adaptive focus', adapt_j, focus_noise.mean(1)*4 + 4*h[idx, adapt_j], norm.isf(alpha))]:
        reject = stat > threshold; correct = reject & (chosen == j) & (a > 0); resultsA.append((a, name, reject.mean(), correct.mean(), (reject & ~correct).mean()))
print('amplitude | policy | reject | correct | false/wrong')
for a, name, reject, correct, wrong in resultsA: print(f'{a:3.1f} {name:15s} {reject:.5f} {correct:.5f} {wrong:.5f}')
print('Exact power at k=1 and k=32:', norm.cdf(.5 - norm.isf(.05)), norm.cdf(.5*np.sqrt(32) - norm.isf(.05)))
'''),
M(r"""
### 4.2 Part B — fair baselines and gradual narrowing (H1, H2)
Seed 1919; 30,000 trials per setting; budget 2d; one signal coordinate of amplitude $a$, chosen uniformly. Policies:
- `balanced (orig.)`: pilot discarded, d validation measurements, Bonferroni max;
- `adaptive focus` (orig.);
- `balanced exact`: 2 per coordinate, exact max test;
- `gradual narrowing` (§2.3; for d ≥ 8).

A discovery counts only if the declared coordinate is the true one. Rejections at the wrong coordinate, or under the null, are reported separately.
"""),
C(r'''
rng = np.random.default_rng(1919); NB = 30000
def run_policies(d_, a, noise):
    jj = rng.integers(d_, size=NB); ix = np.arange(NB); Hm = np.zeros((NB, d_)); Hm[ix, jj] = a; out = {}
    def rec(name, chosen, rej): ok = rej & (chosen == jj) & (a > 0); out[name] = (ok.mean(), (rej & ~ok).mean())
    pil = Hm + noise((NB, d_)); val = Hm + noise((NB, d_))
    rec("balanced (orig.)", val.argmax(1), val.max(1) > norm.isf(alpha/d_))
    ch = pil.argmax(1); z = (d_*Hm[ix, ch] + noise((NB, d_)).sum(1))/np.sqrt(d_); rec("adaptive focus", ch, z > norm.isf(alpha))
    m2 = (pil + val)/np.sqrt(2); c = brentq(lambda cc: 1 - norm.cdf(cc)**d_ - alpha, 0, 10); rec("balanced exact", m2.argmax(1), m2.max(1) > c)
    if d_ >= 8:
        k4 = d_//8; top = np.argsort(-pil, 1)[:, :4]
        s2 = np.take_along_axis(pil, top, 1) + k4*np.take_along_axis(Hm, top, 1) + noise((NB, 4, k4)).sum(2)
        ch2 = top[ix, s2.argmax(1)]; rem = 2*d_ - d_ - 4*k4
        z2 = (rem*Hm[ix, ch2] + noise((NB, rem)).sum(1))/np.sqrt(rem); rec("gradual narrowing", ch2, z2 > norm.isf(alpha))
    return out
gauss = lambda s: rng.normal(size=s); rows = []
for d_ in [4, 16, 64]:
    for a in [0, .5, 1, 2, 3, 4]:
        for name, (ok, wrong) in run_policies(d_, a, gauss).items(): rows.append(dict(d=d_, amplitude=a, policy=name, correct=ok, false_or_wrong=wrong))
RB = pd.DataFrame(rows); POL = ["balanced (orig.)", "adaptive focus", "balanced exact", "gradual narrowing"]
print("Table B1 — Correct validated discovery, budget 2d"); print(RB.pivot_table(index=["d", "amplitude"], columns="policy", values="correct")[[p for p in POL if p in RB.policy.unique()]].round(3).to_string())
print("\nTable B2 — Null false alarm (amplitude 0) and wrong-coordinate rejections"); print(RB.pivot_table(index=["d", "amplitude"], columns="policy", values="false_or_wrong")[[p for p in POL]].round(3).to_string())
'''),
M(r"""
### 4.3 Part C — heavy-tailed noise (H3)
Seed 1920; d = 16, budget 32; noise drawn from Student's t with 3 degrees of freedom, scaled to unit variance, while every test still uses Gaussian thresholds. False alarm (a = 0) and correct discovery (a = 2) are reported for all policies.
"""),
C(r'''
rng = np.random.default_rng(1920); t3 = lambda s: rng.standard_t(3, size=s)/np.sqrt(3); rows = []
for a in [0, 2]:
    for name, (ok, wrong) in run_policies(16, a, t3).items(): rows.append(dict(amplitude=a, policy=name, correct=ok, false_or_wrong=wrong))
RC = pd.DataFrame(rows); print("Table C — t₃ noise (unit variance), Gaussian thresholds, d = 16"); print(RC.pivot(index="policy", columns="amplitude", values=["correct", "false_or_wrong"]).round(4).to_string())
'''),
M("## 5. Results tables\nTables A, B1–B2 and C are printed above. Summary: d = 16, correct discovery."),
C(r'''
print(RB[RB.d == 16].pivot(index="amplitude", columns="policy", values="correct")[POL].round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); r = np.array(rowsA)
ax[0].plot(x, 1 - (1 - 1/64)**x, label="i.i.d. exact"); ax[0].plot(x, np.minimum(x/64, 1), label="no replacement exact")
ax[0].scatter(r[:, 0], r[:, 2], label="i.i.d. MC"); ax[0].scatter(r[:, 0], r[:, 4], marker="x", label="permutation MC"); ax[0].set_xlabel("queries"); ax[0].set_ylabel("discovery probability"); ax[0].legend(fontsize=8)
COLP = {"Random focus": "#999999", "Balanced": "#DD8452", "Adaptive focus": "#4C72B0"}
for name, c_ in COLP.items():
    z = [q for q in resultsA if q[1] == name and q[0] > 0]; ax[1].plot([q[0] for q in z], [q[3] for q in z], "o-", color=c_, label=name)
ax[1].set_xlabel("amplitude"); ax[1].set_ylabel("correct validated discovery"); ax[1].legend(fontsize=8); ax[1].set_title("d = 16, budget 32")
fig.suptitle("Fig. 1 — MCI-019 as originally executed"); savefig("MCI-019_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Fair baseline and gradual narrowing (H1, H2)"),
C(r'''
COL2 = {"balanced (orig.)": "#DD8452", "adaptive focus": "#4C72B0", "balanced exact": "#C44E52", "gradual narrowing": "#55A868"}
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for a_, d_ in zip(ax, [4, 16, 64]):
    g = RB[(RB.d == d_) & (RB.amplitude > 0)]
    for p in POL:
        gg = g[g.policy == p]
        if len(gg): a_.plot(gg.amplitude, gg.correct, marker="o", color=COL2[p], label=p)
    a_.set_title(f"d = {d_}, budget {2*d_}"); a_.set_xlabel("amplitude")
ax[0].set_ylabel("correct validated discovery"); fig.legend(handles=[plt.Line2D([], [], color=c, marker="o", label=l) for l, c in COL2.items()], loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(.5, -.06))
fig.suptitle("Fig. 2 — 30,000 trials per point (same colour = same policy)"); savefig("MCI-019_fig2_policies")
'''),
interp("F2", I),
M("### Figure 3 — Heavy-tailed noise (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4)); g0 = RC[RC.amplitude == 0].set_index("policy").loc[POL]
ax.bar(range(4), g0.false_or_wrong, color=[COL2[p] for p in POL]); ax.axhline(.05, ls=":", color="grey"); ax.set_xticks(range(4), POL, fontsize=8)
for i_, v in enumerate(g0.false_or_wrong): ax.text(i_, v + .003, f"{v:.3f}", ha="center", fontsize=8)
ax.set_ylabel("false-alarm rate under the null"); ax.set_title("Fig. 3 — t₃ noise with Gaussian thresholds, d = 16"); savefig("MCI-019_fig3_tails")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's four remain valid: a known target makes spreading wasteful; repetition helps at a known location (power 12.6% → 88.2% from 1 to 32 measurements at a = 0.5); no clue before the first hit; mechanisms orthogonal to every query are undetectable. Added: the apparent superiority of adaptive focus depended on a baseline that discarded half the data."),
C(r'''
print(RB[(RB.d == 16) & (RB.amplitude.isin([2, 3]))].pivot(index="amplitude", columns="policy", values="correct")[POL].round(3).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Exact occupancy results with simulation checks.
- Equal-budget comparison, with fresh data for final tests.
- Wrong-coordinate declarations are counted separately.
- The original openly says its baselines are not optimised.

**Findings**
1. *Weakened baseline.* The balanced policy discards the pilot. With all data and an exact max test, balanced matches or beats adaptive focus at a ≥ 3.
2. *Single-stage adaptation only.* Gradual narrowing (successive elimination) is the standard improvement and dominates.
3. *Gaussian calibration assumed.* Max tests are fragile to heavy tails.
4. *Text-only audit statement* ("exact match = True; SHA-256 unchanged = True"). It has been replaced in the vault copy by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes |
| Standard baseline | Exact max test on all data; successive elimination |
| Misses and false discoveries | Correct, wrong-coordinate and null rejections |
| Uncertainty, seeds, saved figures | Yes; 30,000 trials per setting (SE ≤ 0.003) |

**Limitations.**
- One signal coordinate; known σ (except Part C); unit costs.
- One fixed narrowing schedule (top 4, then top 1); budget 2d.
- No fully sequential policies (e.g. Thompson sampling, LUCB).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Cox, D. R. (1975). A note on data-splitting for the evaluation of significance levels. *Biometrika, 62*(2), 441–444.
- Karnin, Z., Koren, T., & Somekh, O. (2013). Almost optimal exploration in multi-armed bandits. In *Proceedings of the 30th International Conference on Machine Learning* (PMLR 28(3), pp. 1238–1246).

**MCI records.** Audit: `quarantine/MCI-019/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-014, MCI-015.
"""),
]
