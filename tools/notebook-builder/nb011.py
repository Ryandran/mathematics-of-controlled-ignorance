from common import *

def cells(I):
    return [
identity("MCI-011", "Information-Theoretic Lower Bound of Discovery", "MCI-011_Information_Theoretic_Lower_Bound.ipynb",
         "How many noisy observations are necessary to identify a law among N candidates, and how close can a real experimental strategy come to that minimum?",
         {"pillar": "I/II — Bounding the cost of reducing ignorance",
          "provenance": "Stage 11 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

If a law is one of $N$ equally likely candidates, identifying it means acquiring about $\log_2 N$ bits. If each experiment is a noisy channel delivering at most $C$ bits, at least $\log_2 N / C$ experiments are needed. Fano's inequality makes this precise when some error $\delta$ is allowed (Cover & Thomas, 2006). The original MCI-011 states the bound correctly, labels it as established, and lists the assumptions needed for adaptive stopping.

Its experiment uses a toy world. The law is an unknown $k$-bit word ($N = 2^k$). Each experiment reads **one bit** through a binary symmetric channel with crossover $q = 0.2$ (capacity 0.278 bits), and each bit is read $r$ times with majority voting. For $N = 256$ the bound requires 27 observations, but the first tested design reaching error 0.05 used **120**. The original does not explain this gap of more than four times.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce, and its information values respect both bounds. | Reproduction |
| **H1** | The gap is caused by the *experimental strategy*, not by looseness of the bound. Strategies that stop adaptively, ask more informative questions, or both, need far fewer observations. | Main test |
| **H2** | An adaptive strategy whose questions split the current posterior in half comes within about 10% of the bound for N = 256, but does not reach it (finite-length effect). | Test |
| **H3** | When the true law is outside the candidate set, the adaptive strategy still stops with high stated confidence. A goodness-of-fit check can detect most such cases. | Limit |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Fano lower bound (established)
With a uniform prior over $N$ laws and any estimator with error probability $\delta \le 1 - 1/N$,
$$I(\Theta; \text{data}) \ \ge\ B(N,\delta) = \log_2 N - h_2(\delta) - \delta\log_2(N-1).$$

### 2.2 From information to number of observations
For a memoryless channel, each observation adds at most $C$ bits, *whatever question is asked and even if questions depend on earlier answers*: $I(\Theta; Y_t \mid Y^{t-1}) \le C$. For a fixed number of observations, $n \ge B/C$. For a stopping time $\tau$ with finite mean, summing the increments gives $I(\Theta; Y^\tau, \tau) \le C\,\mathbb E[\tau]$, so $\mathbb E[\tau] \ge B/C$. These are the assumptions the original lists (information per step bounded; the stopping rule included in the record). For $q = 0.2$, $C = 1 - h_2(0.2) = 0.278$ bits.

### 2.3 Four strategies with the same channel
| Strategy | Question asked | Adaptive? |
|---|---|---|
| **Repetition (original)** | one bit of the word, $r$ times each, majority vote | no |
| **Per-bit sequential test** | one bit at a time, until #ones − #zeros reaches ±a (Wald's SPRT) | yes, within each bit |
| **Random parity code** | parity of a random subset of bits; maximum-likelihood decoding over all N words | no |
| **Posterior halving** | "is the law in set S?", with S holding about half of the current posterior mass; stop when one law has posterior ≥ 0.95 | yes (Horstein, 1963) |

The first two can only read single bits. The last two may ask any yes/no question about the law. Asking about one bit gives at most $C$ bits only if the answer is a priori 50/50. Repeated reads of a bit already known with high confidence give almost nothing, which is the original's counterexample 4.

For the sequential test, the per-bit error is $e(a) = q^a/\big(q^a + (1-q)^a\big)$. For $N = 256$ and error ≤ 0.05, $a = 4$ suffices ($e = 1/257$, word error 0.031).

*Status: §2.1–2.2 established; §2.3 standard strategies; their performance is measured below.*
"""),
M("## 3. Conceptual illustration\nLeft: the Fano bound in bits as a function of the target error. Right: the same bound converted into the minimum number of observations through a channel of capacity 0.278 bits."),
C(SETUP),
C(r'''
from scipy.special import xlogy
from scipy.stats import binom, binomtest
import scipy; print("SciPy", scipy.__version__)
def h2(p): p = np.asarray(p, float); return -(xlogy(p, p) + xlogy(1 - p, 1 - p))/np.log(2)
def Bf(N, d): return np.log2(N) - h2(d) - d*np.log2(N - 1)
q = .2; CAP = 1 - h2(q)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for N in [2, 16, 256, 1024]:
    d = np.linspace(0, 1 - 1/N, 300); ax[0].plot(d, Bf(N, d), label=f"N = {N}"); ax[1].plot(d, Bf(N, d)/CAP, label=f"N = {N}")
ax[0].set_xlabel("Target error δ"); ax[0].set_ylabel("Required information (bits)"); ax[0].legend(); ax[0].set_title("Fano lower bound")
ax[1].set_xlabel("Target error δ"); ax[1].set_ylabel("Minimum observations"); ax[1].set_title(f"Divided by capacity C = {float(CAP):.3f} bits"); ax[1].axvline(.05, ls=":", color="grey")
savefig("MCI-011_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-011 experiment (H0)
Code copied from the original (seed 11): Fano bounds, then 20,000 trials per (k, r) for repeated single-bit reads with majority decoding, the exact information acquired, and assertions that it lies between the Fano bound and $n\,C$.
"""),
C(r'''
rng = np.random.default_rng(11)
def h(p): p = np.asarray(p); return -(xlogy(p, p) + xlogy(1 - p, 1 - p))/np.log(2)
def B(N, d): return np.log2(N) - h(d) - d*np.log2(N - 1)
for N in [2, 16, 256, 1024]: print(N, round(float(B(N, .05)), 6), int(np.ceil(B(N, .05)/.25)))
q = .2; cap = 1 - h(q); trials = 20000; rows = []
for k in [1, 4, 8]:
    for r in [1, 3, 5, 9, 15, 25]:
        errors = rng.binomial(r, q, size=(trials, k)) > r//2
        empirical = errors.any(axis=1).mean(); exact = 1 - (1 - binom.sf(r//2, r, q))**k
        j = np.arange(r + 1); a = binom.pmf(j, r, q); b = binom.pmf(j, r, 1 - q); m = (a + b)/2
        info = k*(1 - np.sum(m*h(b/(a + b))))
        assert info + 1e-9 >= B(2**k, exact); assert info <= k*r*cap + 1e-9
        rows.append((k, r, empirical, exact, info)); print(f'k={k} r={r:2d} MC={empirical:.5f} exact={exact:.5f} I={info:.5f}')
print('Capacity', cap)
for k in [1, 4, 8]:
    a = [v for v in rows if v[0] == k and v[3] <= .05]; print('N', 2**k, 'lower bound', int(np.ceil(B(2**k, .05)/cap)), 'first tested budget', k*a[0][1] if a else None)
rowsA = np.array(rows)
'''),
M(r"""
### 4.2 Part B — four strategies against the bound (H1, H2)
Seed 1111; 4,000 independent trials per configuration; uniformly drawn true word; target error 0.05.
- **Repetition:** the smallest odd $r$ with exact word error ≤ 0.05 (computed exactly over all odd $r$, not only the original's grid).
- **Sequential test:** the smallest threshold $a$ with predicted word error ≤ 0.05.
- **Random parity code:** for each trial a fresh random code; the smallest $n$ (in steps of 2) whose simulated error is ≤ 0.05.
- **Posterior halving:** stops at posterior 0.95.

For variable-length strategies we report the mean number of observations and the achieved error. The bound $B(N,\delta)/C$ is evaluated both at δ = 0.05 and at each strategy's achieved error.
"""),
C(r'''
rng = np.random.default_rng(1111); T = 4000
def rep_exact(k):
    for r in range(1, 401, 2):
        e = 1 - (1 - binom.sf(r//2, r, q))**k
        if e <= .05: return k*r, e
def sprt(k):
    a = next(a for a in range(1, 50) if 1 - (1 - q**a/(q**a + (1 - q)**a))**k <= .05)
    n = np.zeros(T); wrong = np.zeros(T, bool)
    for t in range(T):
        for _ in range(k):
            s = 0
            while abs(s) < a: s += 1 if rng.random() > q else -1; n[t] += 1
            wrong[t] |= s < 0
    return n.mean(), wrong.mean(), a
def parity_code(k):
    W = (np.arange(2**k)[:, None] >> np.arange(k)) & 1
    for n in range(max(2, k), 400, 2):
        e = 0
        for _ in range(T):
            R = rng.integers(0, 2, (n, k)); truth = rng.integers(2**k); ans = (W@R.T) % 2
            y = ans[truth] ^ (rng.random(n) < q); d = (ans != y).sum(1); best = np.flatnonzero(d == d.min()); e += rng.choice(best) != truth
        if e/T <= .05: return n, e/T
def halving(k, stop=.95, cap_n=3000, outside=False, holdout=0):
    N = 2**k; ns, wrong, fits = [], [], []
    for _ in range(T):
        lp = np.zeros(N); truth = rng.integers(N); n = 0
        while n < cap_n:
            p = np.exp(lp - lp.max()); p /= p.sum()
            if p.max() >= stop: break
            o = np.argsort(-p, kind="stable"); c = np.cumsum(p[o]); m = int(np.searchsorted(c, .5))
            if m > 0 and abs(c[m - 1] - .5) < abs(c[m] - .5): m -= 1
            S = np.zeros(N, bool); S[o[:m + 1]] = True
            ans = (rng.random() < .5) if outside else S[truth]; y = ans ^ (rng.random() < q)
            lp += np.where(S == y, np.log(1 - q), np.log(q)); n += 1
        best = int(np.argmax(lp)); ns.append(n); wrong.append(best != truth)
        # agreements of the chosen law with the observed answers: lp = a*log(1-q) + (n-a)*log(q)
        a_best = int(round((lp[best] - n*np.log(q))/(np.log(1 - q) - np.log(q)))) if n > 0 else 0
        p_same = binomtest(a_best, n, 1 - q, alternative="less").pvalue if n > 0 else 1.0
        p_fresh = np.nan
        if holdout:                                        # fresh questions: random half-sets S, answered by the same source
            S = rng.random((holdout, N)) < .5; ans = (rng.random(holdout) < .5) if outside else S[:, truth]
            y = ans ^ (rng.random(holdout) < q); p_fresh = binomtest(int(np.sum(S[:, best] == y)), holdout, 1 - q, alternative="less").pvalue
        fits.append((p_same, p_fresh))
    return np.array(ns), np.array(wrong), np.array(fits)
rows = []
for k in [1, 4, 8]:
    N = 2**k; nr, er = rep_exact(k); rows.append(dict(N=N, strategy="repetition (original)", mean_n=nr, error=er))
    ns, es, a = sprt(k); rows.append(dict(N=N, strategy=f"sequential test (a = {a})", mean_n=ns, error=es))
    if k > 1: npc, epc = parity_code(k); rows.append(dict(N=N, strategy="random parity code", mean_n=npc, error=epc))
    hn, hw, _ = halving(k); rows.append(dict(N=N, strategy="posterior halving", mean_n=hn.mean(), error=hw.mean()))
RB = pd.DataFrame(rows)
RB["bound_at_0.05"] = [float(np.ceil(Bf(N, .05)/CAP)) for N in RB.N]
RB["bound_at_achieved"] = [float(Bf(N, min(max(e, 1e-12), 1 - 1/N))/CAP) for N, e in zip(RB.N, RB.error)]
RB["ratio_to_bound"] = RB.mean_n/RB.bound_at_achieved
print("Table B — Observations needed for error ≤ 0.05 (mean for adaptive strategies), 4,000 trials"); print(RB.round(3).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — the true law is not among the candidates (H3)
N = 256, posterior halving, 4,000 trials, seed 1112. In the "outside" condition every answer is a fair coin, which no candidate predicts. After stopping, a one-sided binomial test asks whether the chosen law agrees with the answers less often than the expected 80% (p < 0.01). It is applied twice:
- to the **same data** that selected the law, which biases agreement upward;
- to **30 fresh questions** (random half-sets of candidates), asked after stopping.

As a control, both checks are applied when the law is a candidate.
"""),
C(r'''
rng = np.random.default_rng(1112)
outC = {}
for label, outside in [("law among candidates", False), ("law outside candidates", True)]:
    ns, wrong, fits = halving(8, outside=outside, holdout=30)
    outC[label] = dict(stopped_pct=100*np.mean(ns < 3000), mean_n=ns.mean(), stated_confidence=">= 0.95", wrong_pct=100*wrong.mean() if not outside else 100.0,
                       misfit_flagged_same_data_pct=100*np.mean(fits[:, 0] < .01), misfit_flagged_fresh_30_pct=100*np.mean(fits[:, 1] < .01))
RC = pd.DataFrame(outC).T; print("Table C — Behaviour when the law is outside the candidate set (N = 256)"); print(RC.to_string())
'''),
M("## 5. Results tables\nTables A, B and C are printed above. The summary shows, for N = 256, how many times more observations than the bound each strategy needs."),
C(r'''
print("Summary — N = 256"); print(RB[RB.N == 256][["strategy", "mean_n", "error", "bound_at_0.05", "ratio_to_bound"]].round(2).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for k in [1, 4, 8]:
    a = rowsA[rowsA[:, 0] == k]; ax[0].plot(a[:, 1]*k, a[:, 3], marker="o", label=f"N = {2**k} exact"); ax[0].scatter(a[:, 1]*k, a[:, 2], s=12, color="k")
    ax[1].plot(a[:, 1]*k, a[:, 4], marker="o", label=f"N = {2**k}"); ax[1].plot(a[:, 1]*k, np.minimum(a[:, 1]*k*cap, k), ls=":", color="grey")
ax[0].axhline(.05, ls="--", color="grey"); ax[0].set_xscale("log"); ax[0].set_xlabel("Observations"); ax[0].set_ylabel("Word error"); ax[0].legend(fontsize=8); ax[0].set_title("Error (lines exact, dots Monte Carlo)")
ax[1].set_xscale("log"); ax[1].set_xlabel("Observations"); ax[1].set_ylabel("Information acquired (bits)"); ax[1].legend(fontsize=8); ax[1].set_title("Information vs. n·C cap (dotted)")
fig.suptitle("Fig. 1 — MCI-011 as originally executed"); savefig("MCI-011_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — How far each strategy is from the bound (H1, H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(10, 4.2)); strategies = ["repetition", "sequential", "parity", "halving"]
for i, N in enumerate([2, 16, 256]):
    sub = RB[RB.N == N].reset_index(drop=True)
    ax.bar(np.arange(len(sub)) + 5*i, sub.mean_n, color=["#C44E52", "#DD8452", "#8172B2", "#55A868"][:len(sub)] if N > 2 else ["#C44E52", "#DD8452", "#55A868"])
    ax.hlines(sub["bound_at_0.05"].iloc[0], 5*i - .4, 5*i + len(sub) - .6, color="k", ls="--")
    for j, v in enumerate(sub.mean_n): ax.text(j + 5*i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks([1, 6.5, 11.5], ["N = 2", "N = 16", "N = 256"]); ax.set_ylabel("Observations (mean if adaptive)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(["#C44E52", "#DD8452", "#8172B2", "#55A868"], ["repetition (original)", "sequential test per bit", "random parity code", "posterior halving"])] + [plt.Line2D([], [], color="k", ls="--", label="Fano bound / C at δ = 0.05")], fontsize=8)
ax.set_title("Fig. 2 — Observations needed for error ≤ 0.05"); savefig("MCI-011_fig2_strategies")
'''),
interp("F2", I),
M("### Figure 3 — Confident answers to the wrong question (H3)"),
C(r'''
ax = RC[["stopped_pct", "misfit_flagged_same_data_pct", "misfit_flagged_fresh_30_pct"]].astype(float).plot(kind="bar", rot=0, figsize=(9, 4))
ax.set_ylabel("% of trials"); ax.set_ylim(0, 105); ax.legend(["stopped with posterior ≥ 0.95", "misfit flagged, same data (p < 0.01)", "misfit flagged, 30 fresh questions (p < 0.01)"], fontsize=8)
ax.set_title("Fig. 3 — Posterior halving, N = 256"); savefig("MCI-011_fig3_outside")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's four remain valid and are kept: an uninformative channel ($q = 0.5$), a non-uniform prior, a true law outside the candidate set (now quantified in Part C), and diminishing information from repeated reads (now shown to be the cause of the gap in Part B). One more follows: the bound itself can be beaten by a wrong prior."),
C(r'''
# A strategy that 'knows' a wrong prior: if the experimenter believes law 0 has probability 0.99, it answers 'law 0' with zero observations.
N = 256; true_uniform_error = 1 - 1/N
print("Zero observations, guess law 0: actual error under the true uniform prior =", round(true_uniform_error, 4), "; error the experimenter believes =", 0.01)
print("Fano bound at the believed error (uniform prior):", round(float(Bf(N, .01)), 3), "bits; at the actual error:", round(float(Bf(N, true_uniform_error)), 6), "bits")
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- The bound is stated and proved correctly, and labelled as established.
- The assumptions for adaptive stopping are spelled out.
- Exact and Monte Carlo errors are compared.
- It checks that the acquired information respects both bounds.
- Its four counterexamples are apt.

**Findings**
1. *Gap unexplained.* The original's design needs 3–4.4 times the bound (9 vs. 3, 60 vs. 13, 120 vs. 27). The cause is the experimental strategy, not looseness of the bound (Part B).
2. *Constant from the first cell.* The opening table divides by η = 0.25, not by the capacity 0.278. This gives 30 instead of 27 for N = 256. The second cell corrects it, but the first table should say what η is.
3. *No adaptive or coded baseline.* Feedback strategies for this channel are classical (Horstein, 1963). Finite-length behaviour of codes is well studied (Polyanskiy, Poor & Verdú, 2010).
4. *Carried-over audit claim.* "Output stream identik: True" appears without code (fifth consecutive notebook).

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes; the true word is used only for scoring |
| Standard baseline | Sequential test (Wald), random codes with ML decoding, posterior halving (Horstein) |
| Truth outside the candidate set | Yes (Part C) |
| Misses and false discoveries | Achieved error; confident wrong stops; misfit flags |
| Uncertainty, seeds, saved figures | Yes; 4,000 trials (Monte Carlo SE for an error of 0.05 ≈ 0.0034) |

**Limitations.**
- A binary symmetric channel with known q, and a uniform prior over a small number of candidates.
- A real experiment cannot always ask an arbitrary yes/no question about the law. The *question class* is a physical constraint. The repetition and sequential strategies respect the single-bit constraint; the other two do not.
- The parity-code search uses a step of 2.
- The posterior-halving rule is a simple greedy split, not an optimised scheme.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Cover, T. M., & Thomas, J. A. (2006). *Elements of information theory* (2nd ed.). Wiley.
- Horstein, M. (1963). Sequential transmission using noiseless feedback. *IEEE Transactions on Information Theory, 9*(3), 136–143.
- Polyanskiy, Y., Poor, H. V., & Verdú, S. (2010). Channel coding rate in the finite blocklength regime. *IEEE Transactions on Information Theory, 56*(5), 2307–2359. https://doi.org/10.1109/TIT.2010.2043769
- Wald, A. (1945). Sequential tests of statistical hypotheses. *Annals of Mathematical Statistics, 16*(2), 117–186.

**MCI records.** Audit: `quarantine/MCI-011/AUDIT.md` · Decision D-011.
"""),
]
