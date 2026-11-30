from common import *

def cells(I):
    return [
identity("MCI-003", "Discovery Gradient: Residual-Guided Selection and Expected Gain", "MCI-003_Discovery_Gradient.ipynb",
         "Can choosing the next model term by its expected improvement per unit cost make discovery more efficient?",
         {"pillar": "II — Reducing ignorance (which observation or term to add next)",
          "provenance": "Stage 3 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

Discovery is sequential. At each step a scientist must decide which explanation to add next. MCI-003 proposed a **discovery gradient**: rank each candidate action $a$ by its expected improvement per unit cost,

$$G(a) = \frac{\mathbb{E}\,[\,J_t - J_{t+1} \mid a\,]}{C(a)}.$$

The original notebook tested this with a dictionary of 32 orthonormal Fourier functions, a true signal made of 3 of them, and a procedure that always added 8 terms. An audit found three problems:
- $G(a)$ itself was never computed. Selection used the largest residual projection, which is *matching pursuit* (Mallat & Zhang, 1993).
- Its cost comparison overstated the cost of full search.
- False discoveries were not reported.

| | Hypothesis | Type |
|---|---|---|
| **H0** | For an orthonormal dictionary, 8 greedy steps select exactly the 8 largest coefficients of a single projection. | Analytic + computational check |
| **H1** | $G(a)$ implemented faithfully gives lower prediction error than the original fixed 8-term greedy procedure. | Main test |
| **H2** | Rules that charge for false discoveries (BIC rule, universal threshold) predict better still. | Comparison |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Setting
$n=128$ equally spaced points on $[0,2\pi)$, dictionary $A\in\mathbb{R}^{n\times p}$ of $p=32$ functions $\sqrt2\sin(kx)$, $\sqrt2\cos(kx)$, $k=1,\dots,16$, with $A^\top A/n = I$. Data $y = A\beta + \varepsilon$, $\varepsilon\sim N(0,\sigma^2 I)$, $\beta$ with 3 non-zero entries.

### 2.2 Exact gain of adding one term
For residual $r$ and a candidate column $v$ orthogonal to the current fitted space, refitting reduces the training mean squared error by $(r^\top v)^2/(n\,v^\top v)$ (the projection identity).

### 2.3 H0: greedy search needs one pass
Let $b = A^\top y/n$. If $S$ has been selected, the residual is $r = y - A_S b_S$, and for any $j\notin S$,
$$\frac{A_j^\top r}{n} = b_j - \sum_{i\in S} \underbrace{\tfrac{A_j^\top A_i}{n}}_{=0}\, b_i = b_j.$$
Selecting the projections never changes the remaining ones. The greedy sequence is therefore the list of coefficients sorted by $|b_j|$. **Eight greedy steps cost one projection pass (32 evaluations), not 228.**

### 2.4 Implementing $G(a)$: the expected gain of adding term $j$
Each coefficient estimate is $b_j = \beta_j + e_j$ with $e_j \sim N(0,\sigma^2/n)$. Adding term $j$ to the model removes squared bias $\beta_j^2$ from the prediction error and adds variance $\sigma^2/n$. So the expected gain is $\beta_j^2 - \sigma^2/n$. Since $\mathbb{E}[b_j^2] = \beta_j^2 + \sigma^2/n$, an unbiased estimate of the gain is
$$\widehat{\text{gain}}_j = b_j^2 - 2\sigma^2/n.$$
With unit cost $C(a_j)=1$: $\;G(a_j) > 0 \iff |b_j| > \sqrt{2}\,\sigma/\sqrt n.$

This is exactly the Mallows $C_p$ rule for an orthonormal design (Mallows, 1973), which is equivalent to AIC in Gaussian linear regression (Akaike, 1974). **A faithful discovery gradient rediscovers a 1973 criterion.**

### 2.5 Rules that charge for false discoveries
| Rule | Keep term $j$ if | Origin |
|---|---|---|
| Fixed greedy-8 (original) | among the 8 largest $\lvert b_j\rvert$ | MCI-003 |
| $G(a)$ = $C_p$ | $\lvert b_j\rvert > \sqrt{2}\,\hat\sigma_b$ | §2.4 |
| BIC rule | $\lvert b_j\rvert > \sqrt{\ln n}\,\hat\sigma_b$ | Schwarz (1978) |
| Universal threshold | $\lvert b_j\rvert > \sqrt{2\ln p}\,\hat\sigma_b$ | Donoho & Johnstone (1994) |

Here $\hat\sigma_b = \operatorname{median}_j |b_j| / 0.6745$ estimates $\sigma/\sqrt n$ from the data alone, using the fact that most coefficients are pure noise. Larger thresholds trade missed discoveries for fewer false ones.

*Status: §2.2–2.4 are analytically verified here and are established results; nothing in this section is new.*
"""),
M("## 3. Conceptual illustration\nLeft: with orthonormal atoms, each coefficient is read off independently, so the order of selection cannot matter. Right: the expected gain of adding a term with true size $\\beta$ is positive only when $|\\beta|$ exceeds the noise level of its estimate."),
C(SETUP),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
y = np.array([3.0, 1.4]); ax[0].annotate("", y, (0, 0), arrowprops=dict(arrowstyle="->", lw=2, color="k")); ax[0].text(*(y + .08), "data y")
for e, lab, col in [((1, 0), "atom 1", "#4C72B0"), ((0, 1), "atom 2", "#DD8452")]:
    e = np.array(e, float); pr = (y@e)*e
    ax[0].annotate("", e*0.9, (0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=1)); ax[0].plot(*zip((0, 0), pr), color=col, lw=4, alpha=.5, label=f"projection on {lab} = {y@e:.1f}")
    ax[0].plot(*zip(pr, y), ":", color=col)
ax[0].set_xlim(-.3, 3.6); ax[0].set_ylim(-.3, 2.1); ax[0].set_aspect("equal"); ax[0].legend(loc="upper left", fontsize=8); ax[0].set_title("Orthonormal atoms: projections are independent")
beta = np.linspace(0, 3, 300); s = 1.0
ax[1].plot(beta, beta**2 - s**2, label="expected gain β² − σ²/n (σ/√n = 1)"); ax[1].axhline(0, color="grey", lw=.8)
ax[1].axvline(s, color="crimson", ls="--", label="break-even |β| = σ/√n")
ax[1].set_xlabel("True coefficient size |β| (units of σ/√n)"); ax[1].set_ylabel("Expected reduction in prediction error"); ax[1].legend(fontsize=8)
ax[1].set_title("When is adding a term worth it?")
savefig("MCI-003_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-003 experiment
Code copied from the original (seed 3): random order, full greedy ranking, and ranking of 4 random candidates per step; always 8 additions; noise σ ∈ {0, 0.2, 1, 3}; 200 trials. "Evaluations" counts candidate projections as the original did.
"""),
C(r'''
rng = np.random.default_rng(3)
n = 128; x = np.arange(n)*2*np.pi/n
A = np.column_stack([f(k*x) for k in range(1, 17) for f in (np.sin, np.cos)])*np.sqrt(2); p = A.shape[1]
assert np.allclose(A.T@A/n, np.eye(p))

def run(y, truth, mode, rng, steps=8):                      # verbatim from MCI-003
    r = y.copy(); remaining = list(range(p)); selected = []; evals = 0; history = []
    for t in range(steps):
        if mode == 'random': pool = rng.choice(remaining, 1, replace=False)
        elif mode == 'full': pool = np.array(remaining)
        else: pool = rng.choice(remaining, min(4, len(remaining)), replace=False)
        proj = A[:, pool].T@r/n; evals += len(pool)
        j = int(pool[np.argmax(np.abs(proj))]); b = A[:, j]@r/n; r -= A[:, j]*b
        remaining.remove(j); selected.append(j); history.append((t + 1, evals, len(set(selected) & set(truth)), y - r))
    return history

rows = []
for noise in [0, .2, 1., 3.]:
    for trial in range(200):
        truth = rng.choice(32, 3, replace=False); beta = rng.choice([-1, 1], 3)*np.array([1., .6, .3]); clean = A[:, truth]@beta
        y = clean + rng.normal(0, noise, n); val = clean + rng.normal(0, noise, n)
        for mode in ['random', 'subset', 'full']:
            for step, ev, hits, pred in run(y, truth, mode, rng):
                rows.append((noise, trial, mode, step, ev, hits, hits == 3, np.mean((pred - clean)**2)))
rawA = pd.DataFrame(rows, columns=['noise', 'trial', 'mode', 'step', 'evaluations', 'hits', 'recovered', 'clean_mse'])
tabA = rawA[rawA.step == 8].groupby(['noise', 'mode']).agg(recovery_pct=('recovered', lambda s: 100*s.mean()), hits=('hits', 'mean'), evaluations=('evaluations', 'mean'), clean_mse=('clean_mse', 'mean'))
print("Table A1 — Original experiment after 8 additions"); print(tabA.round(4).to_string())
matched = rawA[rawA.evaluations <= 32].sort_values('step').groupby(['noise', 'trial', 'mode']).tail(1)
print("\nTable A2 — Original 'cost-matched' view (budget of 32 evaluations)")
print(matched.groupby(['noise', 'mode']).agg(recovery_pct=('recovered', lambda s: 100*s.mean()), steps=('step', 'mean')).round(2).to_string())
'''),
M("### 4.2 Part B — H0: is greedy search the same as one sorted projection?"),
C(r'''
rng = np.random.default_rng(2026); same = 0; total = 0
for noise in [.2, 1., 3.]:
    for t in range(200):
        truth = rng.choice(p, 3, replace=False); y = A[:, truth]@(rng.choice([-1, 1], 3)*np.array([1., .6, .3])) + rng.normal(0, noise, n)
        r = y.copy(); S = []
        for _ in range(8):
            pr = np.abs(A.T@r/n); pr[S] = -1; j = int(np.argmax(pr)); S.append(j); r = r - A[:, j]*(A[:, j]@r/n)
        top8 = set(np.argsort(-np.abs(A.T@y/n), kind="stable")[:8].tolist())
        same += set(S) == top8; total += 1
print(f"Greedy selection equals the 8 largest |b_j| of one projection in {same}/{total} trials")
'''),
M(r"""
### 4.3 Part C — corrected experiment (H1, H2)
Seed 303. Every method uses one projection pass (32 evaluations). Noise level is estimated from the data. We report all-three recovery, hits, false positives, precision and clean prediction error (evaluation only). Ties in $|b|$ are broken by column index.
"""),
C(r'''
rng = np.random.default_rng(303)
def select(y):
    b = A.T@y/n; s_b = np.median(np.abs(b))/0.6745; order = np.argsort(-np.abs(b), kind="stable")
    return b, s_b, {"greedy-8 (original)": order[:8], "G(a) = Cp rule": np.flatnonzero(np.abs(b) > np.sqrt(2)*s_b),
                    "BIC rule": np.flatnonzero(np.abs(b) > np.sqrt(np.log(n))*s_b), "universal threshold": np.flatnonzero(np.abs(b) > np.sqrt(2*np.log(p))*s_b)}
METH = ["greedy-8 (original)", "G(a) = Cp rule", "BIC rule", "universal threshold"]
def trial(scenario, noise, extra=0):
    truth = rng.choice(p, 3, replace=False); beta = rng.choice([-1, 1], 3)*np.array([1., .6, .3])
    clean = A[:, truth]@beta + extra; y = clean + rng.normal(0, noise, n); b, s_b, sel = select(y); out = []
    for m, S in sel.items():
        S = sorted(int(j) for j in S); hits = len(set(S) & set(truth.tolist())); pred = A[:, S]@b[S] if S else np.zeros(n)
        out.append(dict(scenario=scenario, noise=noise, method=m, all3=hits == 3, hits=hits, false_pos=len(S) - hits,
                        precision=hits/len(S) if S else np.nan, clean_mse=np.mean((pred - clean)**2)))
    return out
RC = pd.DataFrame([r for noise in [0.2, 1.0, 3.0] for _ in range(200) for r in trial("A", noise)])
tabC = RC.groupby(["noise", "method"]).agg(all3_pct=("all3", lambda s: 100*s.mean()), hits=("hits", "mean"), false_pos=("false_pos", "mean"),
                                           precision=("precision", "mean"), clean_mse=("clean_mse", "mean"), mse_se=("clean_mse", lambda s: s.std()/np.sqrt(len(s))))
print("Table C — Corrected comparison (200 trials per noise level, 32 evaluations for every method)"); print(tabC.round(4).to_string())
'''),
M("## 5. Results tables\nTables A1–A2 (reproduction), the H0 check, and Table C (main test) are printed under their code. The summary isolates H1 and H2."),
C(r'''
mse = tabC.clean_mse.unstack()[METH]
summary = mse.assign(**{"H1: G(a) better than greedy-8": mse["G(a) = Cp rule"] < mse["greedy-8 (original)"],
                        "H2: universal threshold best": mse.idxmin(axis=1) == "universal threshold"})
print("Summary — mean clean prediction error by method"); print(summary.round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tabA.recovery_pct.unstack().plot(marker="o", ax=ax[0]); ax[0].set_xlabel("Noise σ"); ax[0].set_ylabel("All 3 true terms selected (%)"); ax[0].set_title("Recovery after 8 additions")
tabA.evaluations.unstack().plot(kind="bar", ax=ax[1], rot=0); ax[1].set_xlabel("Noise σ"); ax[1].set_ylabel("Candidate evaluations (as counted)"); ax[1].set_title("Cost as counted in the original")
fig.suptitle("Fig. 1 — MCI-003 as originally executed"); savefig("MCI-003_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Prediction error of the four rules (H1, H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for m, mk in zip(METH, "osd^"):
    ax.errorbar(mse.index, mse[m], yerr=tabC.mse_se.unstack()[m], marker=mk, capsize=3, label=m)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Noise σ"); ax.set_ylabel("Mean clean MSE (log)"); ax.legend()
ax.set_title("Fig. 2 — Prediction error, one projection pass per rule (±1 SE)"); savefig("MCI-003_fig2_mse")
'''),
interp("F2", I),
M("### Figure 3 — The trade-off between missed and false discoveries"),
C(r'''
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for m, mk in zip(METH, "osd^"):
    t = tabC.xs(m, level="method"); ax.plot(t.false_pos, t.hits, marker=mk, ms=8, label=m)
    for noise, row in t.iterrows(): ax.annotate(f"σ={noise}", (row.false_pos, row.hits), textcoords="offset points", xytext=(5, -10), fontsize=7)
ax.set_xlabel("Mean false discoveries per data set"); ax.set_ylabel("Mean true terms found (of 3)"); ax.legend(fontsize=8)
ax.set_title("Fig. 3 — Hits versus false discoveries"); savefig("MCI-003_fig3_tradeoff")
'''),
interp("F3", I),
M("### Figure 4 — The four rules applied to one data set"),
C(r'''
rng_ex = np.random.default_rng(7); truth_ex = rng_ex.choice(p, 3, replace=False)
y_ex = A[:, truth_ex]@np.array([1., -.6, .3]) + rng_ex.normal(0, 1.0, n); b_ex, s_ex, sel_ex = select(y_ex)
order = np.argsort(-np.abs(b_ex)); fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(range(p), np.abs(b_ex[order]), color=["#C44E52" if j in truth_ex else "#BBBBBB" for j in order])
for lab, c, ls in [("Cp", np.sqrt(2), "--"), ("BIC", np.sqrt(np.log(n)), "-."), ("universal", np.sqrt(2*np.log(p)), ":")]:
    ax.axhline(c*s_ex, ls=ls, color="k", lw=1); ax.text(p - .5, c*s_ex, f" {lab}", va="bottom", ha="right", fontsize=8)
ax.axvline(7.5, color="#4C72B0", lw=1); ax.text(7.6, ax.get_ylim()[1]*.9, "greedy-8 cut", color="#4C72B0", fontsize=8)
ax.set_xlabel("Candidates sorted by |b_j| (red = true term)"); ax.set_ylabel("|b_j|"); ax.set_title("Fig. 4 — One data set, σ = 1: where each rule stops")
savefig("MCI-003_fig4_example"); print({m: len(S) for m, S in sel_ex.items()})
'''),
interp("F4", I),
M("## 7. Counterexamples\n**7.1 A term outside the dictionary.** $\\sqrt2\\sin(17x)$ is orthogonal to all 32 candidates on this grid, so no rule can find it. **7.2 Pure noise.** With no signal at all, greedy-8 still adds 8 terms. **7.3 Out-of-dictionary component added to a real signal** (scenario B)."),
C(r'''
hidden = np.sqrt(2)*np.sin(17*x); print("7.1 Largest projection of sin(17x) on the dictionary:", float(np.max(np.abs(A.T@hidden/n))))
rng = np.random.default_rng(3030); fp = {m: [] for m in METH}; mse0 = {m: [] for m in METH}
for _ in range(200):
    y0 = rng.normal(0, 1, n); b0, s0, sel0 = select(y0)
    for m, S in sel0.items(): fp[m].append(len(S)); mse0[m].append(np.mean((A[:, list(S)]@b0[list(S)])**2) if len(S) else 0)
print("\n7.2 Pure noise (σ = 1, 200 data sets): mean terms selected and clean MSE (truth = 0)")
print(pd.DataFrame({"terms": {m: np.mean(v) for m, v in fp.items()}, "clean_mse": {m: np.mean(v) for m, v in mse0.items()}}).round(4).to_string())
RB = pd.DataFrame([r for noise in [0.2, 1.0] for _ in range(200) for r in trial("B", noise, 0.5*hidden)])
print("\n7.3 Signal + 0.5·√2·sin(17x) (not in dictionary)")
print(RB.groupby(["noise", "method"]).agg(all3_pct=("all3", lambda s: 100*s.mean()), false_pos=("false_pos", "mean"), clean_mse=("clean_mse", "mean")).round(4).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3) matched every printed value exactly. Part A reproduces it here.

**Strengths of the original.** It states the exact projection identity and its condition, and counts evaluations separately from additions. It includes two clean counterexamples (a missing basis and pure noise), and notes that caching would change the cost.

**Findings**
1. *$G(a)$ was not implemented;* the original used matching pursuit.
2. *The cost-matched table was misleading* (H0: one pass suffices).
3. *Recovery ignored false discoveries.*
4. *Weak baselines:* random selection ignores the data.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes — $G(a)$ derived and implemented (§2.4) |
| No oracle in selection | Yes — σ estimated from data |
| Standard baselines | BIC rule, universal threshold |
| True term absent tested | Yes (§7.1, §7.3) |
| Misses and false discoveries | Hits, false positives, precision |
| Real cost | One projection pass for every rule |
| Uncertainty, seeds, ties, saved figures | Yes |

**Limitations.** Orthonormal dictionary only. Here greedy search and thresholding cost the same and the analysis is exact; non-orthogonal dictionaries are studied in MCI-004. The median-based noise estimate assumes most coefficients are null. Unit cost per term is an assumption.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control, 19*(6), 716–723. https://doi.org/10.1109/TAC.1974.1100705
- Donoho, D. L., & Johnstone, I. M. (1994). Ideal spatial adaptation by wavelet shrinkage. *Biometrika, 81*(3), 425–455. https://doi.org/10.1093/biomet/81.3.425
- Mallat, S. G., & Zhang, Z. (1993). Matching pursuits with time-frequency dictionaries. *IEEE Transactions on Signal Processing, 41*(12), 3397–3415. https://doi.org/10.1109/78.258082
- Mallows, C. L. (1973). Some comments on Cp. *Technometrics, 15*(4), 661–675. https://doi.org/10.1080/00401706.1973.10489103
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2), 461–464. https://doi.org/10.1214/aos/1176344136

**MCI records.** Audit: `quarantine/MCI-003/AUDIT.md` · Claims CLAIM-011–013 · Decision D-011.
"""),
]
