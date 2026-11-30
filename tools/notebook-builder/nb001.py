from common import *

def cells(I):
    return [
identity("MCI-001", "Discovery Quality Score", "MCI-001_Discovery_Quality_Score.ipynb",
         "Can the quality of a candidate scientific law be quantified by a single score that ranks candidates correctly?",
         {"pillar": "I — Quantifying ignorance (evaluation of candidate explanations)",
          "provenance": "Stage 1 of the initial 50-stage exploration. The original was an AI-assisted reconstruction (not historical code), titled 'Universal Discovery Principle'. This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

Scientific discovery repeatedly faces the same decision: among several candidate laws that fit the data, which one should be believed? Statistics has well-established answers for this *model selection* problem — the Akaike information criterion (AIC; Akaike, 1974), the Bayesian information criterion (BIC; Schwarz, 1978) and cross-validation (Stone, 1974). Each balances goodness of fit against complexity.

The MCI programme began with a more intuitive proposal: score a candidate hypothesis $H$ by the product of four desirable qualities,

$$D(H) = C(H)\,P(H)\,U(H)\,T(H),$$

compression (simplicity) $C$, predictive accuracy $P$, universality (validity beyond the data range) $U$ and testability $T$, each in $[0,1]$.

The original notebook (stage MCI-001) reported that the product picked the true law in 95–100% of trials. An audit found that $P$ and $U$ were computed against the **clean true function**, including outside the data range. That information does not exist in real discovery. This notebook therefore tests two hypotheses.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original score, as executed in MCI-001, selects the true law. | Reproduction |
| **H1** | A version of the score computed **from training data only** selects the true law at least as often as BIC. | Main test |
| **H2** | The score's decisions improve with more data, as a consistent selection rule's should. | Mechanism test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Definitions used here
For a polynomial candidate with $k$ coefficients fitted by least squares to $n$ points $(x_i,y_i)$, $x_i\in[-1,1]$:

- $C = \dfrac{1}{1+k}$ (simplicity; does not depend on the data),
- $P = \dfrac{1}{1+\mathrm{RMSE}_P/s}$, $\quad U = \dfrac{1}{1+\mathrm{RMSE}_U/s}$, with $s$ the standard deviation of the observed $y$,
- $T = 1$ for every candidate (all are testable equations), so $T$ cannot discriminate and is dropped below.

| Version | $\mathrm{RMSE}_P$ | $\mathrm{RMSE}_U$ | Available in real discovery? |
|---|---|---|---|
| Original (oracle) | vs. clean truth on $[-1,1]$ | vs. clean truth on $[-3,-1)\cup(1,3]$ | **No** |
| Training-only (this notebook) | 5-fold cross-validation | fit on $\lvert x\rvert\le 0.6$, test on $\lvert x\rvert>0.6$ (an *edge-extrapolation proxy*) | Yes |

### 2.2 Elementary properties
1. **Monotone and zero-vetoing.** $\partial D/\partial C = P\,U\,T \ge 0$, and any zero factor sets $D=0$.
2. **Product and geometric mean rank identically.** $g(D)=D^{1/4}$ is strictly increasing on $[0,1]$, so $D_a>D_b \iff g(D_a)>g(D_b)$. Reporting both adds no information.

### 2.3 When does the score prefer a more complex candidate?
Let $F_k = P_k U_k$ be the fit factor of the candidate with $k$ coefficients. The score prefers $k+1$ over $k$ exactly when
$$\frac{C_{k+1}F_{k+1}}{C_k F_k} > 1 \iff \frac{F_{k+1}}{F_k} > \frac{k+2}{k+1}.$$
For the step from a line ($k=2$) to a parabola ($k=3$) the fit factor must improve by more than $4/3$, i.e. by **33%**.

Now consider what happens to $F$ as noise grows. For any adequate candidate, $\mathrm{RMSE}_P \approx \sigma$ and $s^2 \approx \operatorname{Var}(f) + \sigma^2$. So $P \to 1/(1+\sigma/s)$, which approaches the same value for every adequate *and* every slightly inadequate candidate as $\sigma$ grows. The ratio $F_{k+1}/F_k$ therefore shrinks toward 1, while the required ratio $(k+2)/(k+1)$ stays fixed. **Prediction:** above some noise level the score will choose the simplest candidates.

### 2.4 Why sample size cannot rescue it (informal argument)
$P$ and $U$ converge to constants as $n\to\infty$ (cross-validated errors converge to their population values). The decision rule in §2.3 then compares two fixed numbers, whatever $n$ is. Evidence does not accumulate.

BIC behaves differently. Its fit term $n\log(\mathrm{RSS}/n)$ grows linearly in $n$ for a missing term, while its penalty grows only like $k\log n$. This is why BIC selects the true finite model with probability tending to 1 (Schwarz, 1978).

**Prediction:** the score's accuracy will not improve with $n$; BIC's will. This is tested as H2.

*Status: the derivation in §2.3 is exact (analytically verified). §2.4 is an informal argument, tested computationally below; it is not a proof.*
"""),
M("## 3. Conceptual illustration\nThe left panel shows the iso-score curves of $D = C\\cdot F$. To move one step to the right (one more coefficient), a candidate must climb to a higher curve. The right panel shows the minimum relative improvement in fit that one extra coefficient must buy."),
C(SETUP),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
Cg, Fg = np.meshgrid(np.linspace(0.05, 0.55, 300), np.linspace(0.05, 1, 300))
cs = ax[0].contour(Cg, Fg, Cg*Fg, levels=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3], cmap="viridis")
ax[0].clabel(cs, fmt="D=%.2f", fontsize=8)
for k in range(1, 6):
    ax[0].axvline(1/(1+k), color="grey", lw=0.6, ls=":"); ax[0].text(1/(1+k), 0.97, f"k={k}", ha="center", fontsize=8, backgroundcolor="white")
ax[0].set_xlabel("Simplicity C = 1/(1+k)"); ax[0].set_ylabel("Fit factor F = P·U"); ax[0].set_title("Iso-score curves of D = C·F", pad=10)
k = np.arange(1, 11)
ax[1].bar(k, 100*((k+2)/(k+1) - 1), color="#4C72B0")
ax[1].set_xlabel("Current number of coefficients k"); ax[1].set_ylabel("Required improvement in F (%)")
ax[1].set_title("Fit improvement needed to add one coefficient")
savefig("MCI-001_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-001 experiment (oracle score)
The code below follows the original notebook: true law $y = 2x + x^2 + \varepsilon$; candidate polynomials of degree 0, 1, 2, 3, 5, 9; 100 training points on $[-1,1]$; 100 trials per noise level; seed 1. *Oracle* quantities are labelled as such.
"""),
C(r'''
rng = np.random.default_rng(1)
truth = lambda x: 2*x + x*x
DEG = [0, 1, 2, 3, 5, 9]
xi = np.linspace(-1, 1, 201); xo = np.r_[np.linspace(-3, -1.01, 200), np.linspace(1.01, 3, 200)]
PP = np.polynomial.polynomial

def oracle_scores(x, y):
    s = max(np.std(y), 1e-12); rows = []
    for d in DEG:
        c = PP.polyfit(x, y, d)
        ri = np.sqrt(np.mean((PP.polyval(xi, c) - truth(xi))**2))   # ORACLE: clean truth in range
        ro = np.sqrt(np.mean((PP.polyval(xo, c) - truth(xo))**2))   # ORACLE: clean truth out of range
        rows.append(dict(degree=d, C=1/(2+d), P=1/(1+ri/s), U=1/(1+ro/s), rmse_in=ri, rmse_out=ro))
    df = pd.DataFrame(rows); df["D_oracle"] = df.C*df.P*df.U
    return df

# Consume the random stream exactly as the original notebook did before its repeated trials
_ = rng.uniform(0, 1, (10000, 4)); _ = rng.uniform(-1, 1, 100); _ = rng.normal(0, .1, 100)
orig = []
for noise in [0, .1, .5, 1.]:
    for trial in range(100):
        x = rng.uniform(-1, 1, 100); y = truth(x) + rng.normal(0, noise, 100); q = oracle_scores(x, y)
        orig.append(dict(noise=noise, trial=trial,
                         D_oracle=int(q.loc[q.D_oracle.idxmax(), "degree"]),
                         OOD_RMSE_oracle=int(q.loc[q.rmse_out.idxmin(), "degree"])))
orig = pd.DataFrame(orig)
tabA = orig.melt(id_vars=["noise", "trial"], var_name="method", value_name="degree").assign(correct=lambda d: d.degree == 2)
tabA = tabA.groupby(["noise", "method"]).correct.mean().mul(100).unstack()
print("Table A — Original experiment reproduced: % of trials selecting the true degree (2)")
print(tabA.round(1).to_string())
'''),
M(r"""
### 4.2 Part B — corrected experiment: training data only, with standard baselines (H1)
Same true law and candidates, 200 trials per noise level, seed 101. Every quantity used to *select* a model comes from the 100 training points. The clean truth is used only to *evaluate* the chosen model. Ties go to the smaller degree.
"""),
C(r'''
rng = np.random.default_rng(101)

def evaluate(x, y, f):
    n = len(x); s = max(np.std(y), 1e-12); folds = np.array_split(rng.permutation(n), 5)
    inner, outer = np.abs(x) <= 0.6, np.abs(x) > 0.6; rows = []
    for d in DEG:
        k = d + 1; c = PP.polyfit(x, y, d); rss = np.sum((PP.polyval(x, c) - y)**2)
        cv = np.sqrt(np.mean(np.concatenate([(PP.polyval(x[fo], PP.polyfit(np.delete(x, fo), np.delete(y, fo), d)) - y[fo])**2 for fo in folds])))
        ce = PP.polyfit(x[inner], y[inner], d); edge = np.sqrt(np.mean((PP.polyval(x[outer], ce) - y[outer])**2))
        P, U = 1/(1+cv/s), 1/(1+edge/s)
        rows.append(dict(degree=d, k=k, P=P, U=U, F=P*U,
                         DQS_train=(1/(1+k))*P*U,
                         BIC=-(n*np.log(rss/n) + k*np.log(n)), AIC=-(n*np.log(rss/n) + 2*k), CV=-cv,
                         rmse_in=np.sqrt(np.mean((PP.polyval(xi, c) - f(xi))**2))))
    return pd.DataFrame(rows)          # rows ordered by degree, so idxmax breaks ties toward the smaller degree

METHODS = ["DQS_train", "BIC", "AIC", "CV"]
def run_trials(f, true_deg, noises, trials, n=100):
    rows, comps = [], []
    for noise in noises:
        for t in range(trials):
            x = rng.uniform(-1, 1, n); y = f(x) + rng.normal(0, noise, n); df = evaluate(x, y, f)
            comps.append(df.assign(noise=noise, trial=t, n=n))
            for m in METHODS:
                w = df.loc[df[m].idxmax()]
                rows.append(dict(noise=noise, n=n, trial=t, method=m, degree=int(w.degree),
                                 correct=(int(w.degree) == true_deg) if true_deg is not None else np.nan, rmse_in=w.rmse_in))
    return pd.DataFrame(rows), pd.concat(comps)

B, compsB = run_trials(truth, 2, [0.1, 0.5, 1.0, 2.0], 200)
tabB = B.groupby(["noise", "method"]).correct.mean().mul(100).unstack()[METHODS]
print("Table B — Corrected experiment: % of trials selecting the true degree (200 trials; SE ≤ 3.6 points)")
print(tabB.round(1).to_string())
print("\nTable B2 — Median clean in-range RMSE of the selected model (evaluation only)")
print(B.groupby(["noise", "method"]).rmse_in.median().unstack()[METHODS].round(4).to_string())
print("\nTable B3 — Degrees selected (all noise levels pooled)")
print(pd.crosstab(B.method, B.degree).loc[METHODS].to_string())
'''),
M(r"""
### 4.3 Part C — does more data help? (H2)
Fixed noise $\sigma = 0.5$; sample sizes $n = 50, 100, 400, 1600$; 100 trials each; same random stream.
"""),
C(r'''
C_rows = []
for n in [50, 100, 400, 1600]:
    r, _ = run_trials(truth, 2, [0.5], 100, n=n); C_rows.append(r)
Cdf = pd.concat(C_rows)
tabC = Cdf.groupby(["n", "method"]).correct.mean().mul(100).unstack()[METHODS]
print("Table C — % correct at sigma = 0.5 as the sample size grows (100 trials each)")
print(tabC.round(1).to_string())
'''),
M("## 5. Results tables\nThe tables are printed directly under the code that produced them (Tables A, B, B2, B3, C). The comparison table below collects the main test of H1."),
C(r'''
summary = pd.DataFrame({"Original oracle score (A)": tabA["D_oracle"].reindex([0.1, 0.5, 1.0]),
                        "Training-only score (B)": tabB["DQS_train"], "BIC (B)": tabB["BIC"]})
print("Summary — % correct selection of the true law"); print(summary.round(1).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
ax = tabA.plot(marker="o", figsize=(7, 4))
ax.set_xlabel("Noise σ"); ax.set_ylabel("True degree selected (%)"); ax.set_ylim(-3, 103)
ax.set_title("Fig. 1 — MCI-001 as originally executed (both methods use oracle information)")
savefig("MCI-001_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Training-only score versus standard criteria (H1)"),
C(r'''
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for m, mk in zip(METHODS, "osd^"):
    p = tabB[m]/100; ax.errorbar(tabB.index, tabB[m], yerr=pct_se(p, 200), marker=mk, capsize=3, label=m)
ax.set_xscale("log"); ax.set_xlabel("Noise σ (log scale)"); ax.set_ylabel("True degree selected (%)"); ax.set_ylim(-3, 103)
ax.set_title("Fig. 2 — Selection accuracy without oracle information (±1 SE)"); ax.legend()
savefig("MCI-001_fig2_corrected")
'''),
interp("F2", I),
M("### Figure 3 — Mechanism: compression of the fit factor as noise grows"),
C(r'''
mech = compsB.groupby(["noise", "degree"]).F.mean().unstack()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for noise in mech.index: ax[0].plot(mech.columns, mech.loc[noise], marker="o", label=f"σ = {noise}")
ax[0].set_xlabel("Polynomial degree"); ax[0].set_ylabel("Mean fit factor F = P·U"); ax[0].set_title("Fit factor by degree"); ax[0].legend()
ratio = (mech[2]/mech[1])
ax[1].plot(ratio.index, ratio.values, marker="o", label="observed F(deg 2) / F(deg 1)")
ax[1].axhline(4/3, color="crimson", ls="--", label="required ratio 4/3 (§2.3)")
ax[1].set_xscale("log"); ax[1].set_xlabel("Noise σ (log scale)"); ax[1].set_ylabel("Ratio"); ax[1].set_title("Is the parabola worth its extra coefficient?"); ax[1].legend()
savefig("MCI-001_fig3_mechanism")
print("Mean F(deg2)/F(deg1) by noise:", ratio.round(3).to_dict())
'''),
interp("F3", I),
M("### Figure 4 — Effect of sample size (H2)"),
C(r'''
ax = tabC.plot(marker="o", logx=True, figsize=(7, 4))
ax.set_xlabel("Sample size n (log scale)"); ax.set_ylabel("True degree selected (%)"); ax.set_ylim(-3, 103)
ax.set_title("Fig. 4 — Accuracy versus sample size at σ = 0.5")
savefig("MCI-001_fig4_sample_size")
'''),
interp("F4", I),
M(r"""
## 7. Counterexamples

**7.1 Identical fit, different law.** The original notebook constructed an alternative law that agrees with the true one at five observation points and differs elsewhere. Any score computed only at those points cannot separate them.
"""),
C(r'''
nodes = np.array([-1., -.5, 0, .5, 1.])
alt = lambda x: truth(x) + np.prod(np.asarray(x)[..., None] - nodes, axis=-1)
assert np.allclose(alt(nodes), truth(nodes))
g = np.linspace(-1.5, 1.5, 401)
plt.figure(figsize=(7, 3.8)); plt.plot(g, truth(g), label="true law"); plt.plot(g, alt(g), "--", label="alternative law")
plt.scatter(nodes, truth(nodes), color="k", zorder=3, label="observations"); plt.legend(); plt.title("Counterexample 7.1 — agreement at every observation")
savefig("MCI-001_fig5_counterexample")
print("Difference at x = 1.5:", float(alt(1.5) - truth(1.5)))
'''),
M(r"""
**7.2 Out-of-family truth.** The true law $y=e^x$ is not a polynomial, so no candidate is "correct". Comparing prediction error shows which rule degrades more gracefully when the search space is wrong.
"""),
C(r'''
D7, _ = run_trials(np.exp, None, [0.1, 0.5], 200)
print("Median clean in-range RMSE of the selected model, truth = exp(x)")
print(D7.groupby(["noise", "method"]).rmse_in.median().unstack()[METHODS].round(4).to_string())
print("\nDegrees selected:"); print(pd.crosstab([D7.noise, D7.method], D7.degree).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** Part A reproduces the original notebook's logic. In an independent re-run of the original file (Python 3.13.18, NumPy 2.5.3), every printed value matched except one: the OOD-RMSE baseline at $\sigma=0$ gave 94% instead of 92%. At zero noise, degrees ≥ 2 all fit exactly, so the "winner" is decided by floating-point round-off, which differs between library versions. Ties must be broken explicitly.

**Main methodological findings**
1. *Oracle leakage.* The original $P$ and $U$ used the clean true function. This is the decisive flaw.
2. *No standard baseline* in the original.
3. *$T$ was constant*, so the four-factor hypothesis was never tested.
4. *Non-commensurate factors.* $C$ is a fixed number, while $P$ and $U$ are data-dependent ratios; their product has no units and no calibration (cf. audit-register stage 47).

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (product score; T dropped because constant) |
| No oracle in selection | Yes in Parts B–C; Part A reproduces the oracle version, labelled |
| Standard training-only baselines | BIC, AIC, 5-fold CV |
| True model absent from the search space tested | Yes (§7.2) |
| Misses and false discoveries | Degree confusion table (over- and under-fitting) |
| Uncertainty | Standard errors in Fig. 2 |
| Seeds, explicit ties, saved figures | Yes |

**Limitations.** One polynomial family; one calibration of each factor; one extrapolation proxy; true law usually inside the candidate set; synthetic data only.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control, 19*(6), 716–723. https://doi.org/10.1109/TAC.1974.1100705
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2), 461–464. https://doi.org/10.1214/aos/1176344136
- Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. *Journal of the Royal Statistical Society: Series B, 36*(2), 111–147. https://doi.org/10.1111/j.2517-6161.1974.tb00994.x

**MCI records.** Audit: `quarantine/MCI-001/AUDIT.md` · Negative results: `negative_results/NR-001.md`, `NR-005.md` · Decision D-011: `decisions/D-011.md`.
"""),
]
