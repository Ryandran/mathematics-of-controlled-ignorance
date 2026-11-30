from common import *

def cells(I):
    return [
identity("MCI-002", "Discovery Landscape: Two-Part Description Length", "MCI-002_Discovery_Landscape.ipynb",
         "Does accounting for the cost of the representation itself change which law is selected, and does a hand-built two-part code select well?",
         {"pillar": "I — Quantifying ignorance (description length as a measure of explanation)",
          "provenance": "Stage 2 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

A good explanation compresses data: it lets us describe the observations with fewer bits than listing them one by one. This is the **Minimum Description Length (MDL)** principle, introduced by Rissanen (1978). In its two-part form, the cost of an explanation is

$$J(R,M) = \underbrace{L(R)}_{\text{representation}} + \underbrace{L(M\mid R)}_{\text{model parameters}} + \underbrace{L(D\mid R,M)}_{\text{data given model}} \quad\text{bits.}$$

The point MCI-002 wanted to show is that the first term matters. A "representation" that simply stores every observation (a lookup table) explains the data perfectly, but only because it hides its own size. Counting $L(R)$ exposes this.

The original notebook built an explicit, fully specified binary code and compared it with an *incomplete* accounting that omitted $L(R)$. An audit found two problems:
- The true coefficients (1, 2, 1) lay exactly on the code's 0.125 quantization grid, which produced zero test error even with noisy data.
- The code was never compared with a standard criterion.

| | Hypothesis | Type |
|---|---|---|
| **H0** | Counting $L(R)$ prevents a memorizing lookup table from being selected. | Reproduction (established MDL) |
| **H1** | With off-grid true coefficients, the MCI-002 code recovers the true family at least as often as BIC. | Main test |
| **H2** | Most remaining errors come from near-indistinguishable families, which a wider observation range resolves for every criterion. | Identifiability test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 The code (copied from MCI-002)
- **Representation:** 1-bit prefix + 2-bit dictionary index for one of four shared bases (constant, linear, quadratic, sine): $L(R)=3$. A lookup table instead uses a 1-bit prefix plus one 16-bit value per observation: $L(R)=1+16n$.
- **Parameters:** 2-bit count + 8 bits per coefficient, coefficients in units of $Q=0.125$: $L(M\mid R)=2+8k$.
- **Residuals:** integer residuals $r$ (in units of $Q$) are mapped to positive integers by the zigzag map $z(r) = 2r$ for $r\ge0$, $-2r-1$ for $r<0$, then coded with the Elias gamma code (Elias, 1975):
$$\ell_\gamma(r) = 2\lfloor \log_2 (z(r)+1)\rfloor + 1 \ \text{bits}.$$

### 2.2 What noise model does the residual code assume?
Any prefix code with lengths $\ell(r)$ corresponds to an implied probability $p(r)=2^{-\ell(r)}$, which sums to at most 1 by the Kraft inequality. For Elias gamma, $2^{-\ell_\gamma} \approx \tfrac12 (z+1)^{-2}$: a **power-law** distribution. Real measurement noise here is Gaussian, whose ideal code length is
$$\ell_{G}(r) = -\log_2\!\Big[\Phi\big(\tfrac{r+1/2}{\sigma/Q}\big)-\Phi\big(\tfrac{r-1/2}{\sigma/Q}\big)\Big].$$
When $\sigma/Q$ is large, gamma charges several extra bits for ordinary residuals. When $\sigma/Q$ is small, it under-charges large ones. The residual term therefore weighs misfit differently from a Gaussian likelihood.

### 2.3 Relation to BIC
For regular parametric models, the optimal two-part code length is asymptotically $-\log_2 \hat p(D) + \tfrac{k}{2}\log_2 n$ bits, which is BIC expressed in bits (Rissanen, 1978; Schwarz, 1978). The MCI-002 code differs in two ways: a fixed **8 bits** per coefficient (versus $\tfrac12\log_2 80 \approx 3.2$ bits at $n=80$), and a power-law residual code instead of the Gaussian likelihood.

**Prediction:** the hand-built code will select less accurately than BIC when the noise is Gaussian.

### 2.4 Identifiability of linear versus sine on $[-1,1]$
Since $\sin x = x - x^3/6 + O(x^5)$, the functions $x$ and $\sin x$ differ by at most $1-\sin 1 \approx 0.159$ on $[-1,1]$. After refitting an intercept and slope, the best approximation of $a\,x$ by $c+b\sin x$ is far closer still (computed in §3).

**Prediction:** linear and sine laws will be confused by **every** criterion on $[-1,1]$, and much less on $[-3,3]$.

*Status: §2.1 restates the original code. §2.2 and §2.4 are elementary analytic facts. §2.3 restates established results.*
"""),
M("## 3. Conceptual illustration\nLeft: the bits each residual costs under the Elias gamma code versus the ideal Gaussian code, at two noise levels. Right: how well a sine law can imitate a straight line on a narrow and on a wide observation range."),
C(SETUP),
C(r'''
from math import erf, sqrt
Phi = np.vectorize(lambda u: 0.5*(1 + erf(u/sqrt(2))))
r = np.arange(-12, 13); z = np.where(r >= 0, 2*r, -2*r-1)
l_gamma = 2*np.floor(np.log2(z + 1)) + 1
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].step(r, l_gamma, where="mid", color="k", label="Elias gamma (MCI-002)")
for sq, col in [(1, "#4C72B0"), (4, "#DD8452")]:
    lg = -np.log2(Phi((r + .5)/sq) - Phi((r - .5)/sq)); ax[0].plot(r, lg, "o-", ms=3, color=col, label=f"ideal Gaussian code, σ/Q = {sq}")
ax[0].set_ylim(0, 20); ax[0].set_xlabel("Residual r (units of Q = 0.125)"); ax[0].set_ylabel("Bits"); ax[0].set_title("Cost of one residual"); ax[0].legend(fontsize=8)
for (lo, hi), ls in [((-1, 1), "-"), ((-3, 3), "--")]:
    g = np.linspace(lo, hi, 401); A = np.c_[np.ones_like(g), np.sin(g)]; b = np.linalg.lstsq(A, 2*g, rcond=None)[0]
    ax[1].plot(g, 2*g - A@b, ls, label=f"range [{lo},{hi}]: RMS gap = {np.sqrt(np.mean((2*g - A@b)**2)):.3f}")
ax[1].axhline(0, color="grey", lw=.8); ax[1].set_xlabel("x"); ax[1].set_ylabel("2x − best fit c + a·sin x")
ax[1].set_title("Can a sine law imitate the line y = 2x?"); ax[1].legend(fontsize=8)
savefig("MCI-002_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-002 experiment
Code copied from the original notebook (seed 2): four generating families with on-grid coefficients, three noise levels, 100 trials each, $n=80$. The oracle test RMSE on $[-3,3]$ is labelled.
"""),
C(r'''
rng = np.random.default_rng(2)
Q = .125
BASIS = {'constant': lambda x: np.ones((len(x), 1)), 'linear': lambda x: np.c_[np.ones(len(x)), x],
         'quadratic': lambda x: np.c_[np.ones(len(x)), x, x*x], 'sine': lambda x: np.c_[np.ones(len(x)), np.sin(x)]}
def gamma_len(r):
    r = np.asarray(r, dtype=np.int64); z = np.where(r >= 0, 2*r, -2*r-1) + 1
    return 2*np.floor(np.log2(z)).astype(np.int64) + 1

def compare(x, y, xt, yt):                       # verbatim from MCI-002
    qy = np.rint(y/Q).astype(np.int64); rows = []
    for name, fn in BASIS.items():
        A = fn(x); beta = np.clip(np.rint(np.linalg.lstsq(A, qy*Q, rcond=None)[0]/Q), -128, 127).astype(int)
        pred = np.rint(A@beta).astype(int); resid = qy - pred
        Lr = 3; Lm = 2 + 8*len(beta); Ld = int(gamma_len(resid).sum())
        rows.append([name, Lr, Lm, Ld, np.sqrt(np.mean((fn(xt)@beta*Q - yt)**2))])
    pred = qy[np.abs(xt[:, None] - x).argmin(axis=1)]*Q
    rows.append(['lookup', 1 + 16*len(x), 0, len(x), np.sqrt(np.mean((pred - yt)**2))])
    d = pd.DataFrame(rows, columns=['Representation', 'L_R', 'L_M', 'L_D', 'Test_RMSE_oracle'])
    d['J_full'] = d.L_R + d.L_M + d.L_D; d['J_omit_R'] = d.L_M + d.L_D
    return d

x = rng.uniform(-1, 1, 80); xt = np.linspace(-3, 3, 301); f = lambda x: 1 + 2*x + x*x
single = compare(x, f(x) + rng.normal(0, .125, len(x)), xt, f(xt))
print("Table A1 — One data set (true law 1 + 2x + x², σ = 0.125)"); print(single.round(4).to_string(index=False))

functions = {'constant': lambda x: np.full_like(x, 1.), 'linear': lambda x: 1 + 2*x, 'quadratic': lambda x: 1 + 2*x + x*x, 'sine': lambda x: 1 + 2*np.sin(x)}
rows = []
for name, f in functions.items():
    for noise in [0, .125, .5]:
        for trial in range(100):
            x = rng.uniform(-1, 1, 80); d = compare(x, f(x) + rng.normal(0, noise, len(x)), xt, f(xt))
            for metric in ['J_full', 'J_omit_R', 'Test_RMSE_oracle']:
                w = d.loc[d[metric].idxmin()]; rows.append([name, noise, metric, w.Representation, w.Test_RMSE_oracle])
rawA = pd.DataFrame(rows, columns=['Truth', 'Noise', 'Criterion', 'Selected', 'RMSE']); rawA['Correct'] = rawA.Truth == rawA.Selected
tabA = rawA.groupby(['Noise', 'Criterion']).agg(Recovery_pct=('Correct', lambda s: 100*s.mean()), Median_RMSE=('RMSE', 'median')).unstack()
print("\nTable A2 — Original repeated experiment (400 data sets per noise level)"); print(tabA.round(4).to_string())
'''),
M(r"""
### 4.2 Part B — corrected experiment (H1)
Seed 202. Same code, but true coefficients are drawn **off the grid** (magnitude 0.5–2, random sign). On-grid coefficients are kept as a sensitivity check. Baselines BIC, AIC and 5-fold CV are fitted to the same quantized data and dictionary. The omit-$L(R)$ criterion is dropped, since it wins by construction. Ties go to fewer coefficients, then dictionary order. Test error is measured on $[-1,1]$ against the clean truth, for evaluation only.
"""),
C(r'''
rng = np.random.default_rng(202)
xi = np.linspace(-1, 1, 201)
def evaluate(x, y, truth, grid=xi):
    qy = np.rint(y/Q).astype(np.int64); yq = qy*Q; n = len(x); folds = np.array_split(rng.permutation(n), 5); rows = []
    for order, (name, fn) in enumerate(BASIS.items()):
        A = fn(x); k = A.shape[1]
        beta = np.clip(np.rint(np.linalg.lstsq(A, yq, rcond=None)[0]/Q), -128, 127).astype(int)
        J = 3 + (2 + 8*k) + int(gamma_len(qy - np.rint(A@beta).astype(int)).sum())
        b = np.linalg.lstsq(A, yq, rcond=None)[0]; rss = np.sum((A@b - yq)**2)
        cv = np.mean(np.concatenate([(fn(x[fo])@np.linalg.lstsq(np.delete(A, fo, 0), np.delete(yq, fo), rcond=None)[0] - yq[fo])**2 for fo in folds]))
        rows.append(dict(rep=name, k=k, order=order, J_full=J, BIC=n*np.log(max(rss/n, 1e-300)) + k*np.log(n),
                         AIC=n*np.log(max(rss/n, 1e-300)) + 2*k, CV=cv, rmse_in=np.sqrt(np.mean((fn(grid)@beta*Q - truth(grid))**2))))
    rows.append(dict(rep="lookup", k=n, order=9, J_full=1 + 17*n, BIC=np.inf, AIC=np.inf, CV=np.inf, rmse_in=np.nan))
    return pd.DataFrame(rows)
pick = lambda df, c: df.sort_values([c, "k", "order"]).iloc[0]
draw = lambda: rng.choice([-1, 1], 3)*rng.uniform(0.5, 2.0, 3)
FAM = {"constant": lambda c: (lambda x: c[0] + 0*x), "linear": lambda c: (lambda x: c[0] + c[1]*x),
       "quadratic": lambda c: (lambda x: c[0] + c[1]*x + c[2]*x*x), "sine": lambda c: (lambda x: c[0] + c[1]*np.sin(x))}
ON_GRID = {"constant": [1, 0, 0], "linear": [1, 2, 0], "quadratic": [1, 2, 1], "sine": [1, 2, 0]}
CRIT = ["J_full", "BIC", "AIC", "CV"]
rows = []
for mode in ["off-grid", "on-grid"]:
    for noise in [0.125, 0.5]:
        for fam in FAM:
            for t in range(100):
                c = draw() if mode == "off-grid" else np.array(ON_GRID[fam], float); tr = FAM[fam](c)
                x = rng.uniform(-1, 1, 80); df = evaluate(x, tr(x) + rng.normal(0, noise, 80), tr)
                for cr in CRIT:
                    w = pick(df, cr); rows.append(dict(coef=mode, noise=noise, truth=fam, criterion=cr, selected=w.rep, correct=w.rep == fam, rmse_in=w.rmse_in))
B = pd.DataFrame(rows)
tabB = B.groupby(["coef", "noise", "criterion"]).correct.mean().mul(100).unstack()[CRIT]
print("Table B1 — % true family recovered (400 data sets per row; SE ≤ 2.4 points)"); print(tabB.round(2).to_string())
print("\nTable B2 — Median clean in-range RMSE of the selected model"); print(B.groupby(["coef", "noise", "criterion"]).rmse_in.median().unstack()[CRIT].round(4).to_string())
'''),
M(r"""
### 4.3 Part C — identifiability test: widening the observation range (H2)
Only the two families that are confused (linear and sine). Off-grid coefficients, $\sigma=0.5$, $n=80$, 100 trials each, with $x$ drawn from $[-1,1]$ and from $[-3,3]$.
"""),
C(r'''
rows = []
for lo, hi in [(-1, 1), (-3, 3)]:
    grid = np.linspace(lo, hi, 201)
    for fam in ["linear", "sine"]:
        for t in range(100):
            tr = FAM[fam](draw()); x = rng.uniform(lo, hi, 80); df = evaluate(x, tr(x) + rng.normal(0, 0.5, 80), tr, grid)
            for cr in CRIT:
                w = pick(df, cr); rows.append(dict(range=f"[{lo},{hi}]", truth=fam, criterion=cr, correct=w.rep == fam))
Cdf = pd.DataFrame(rows)
tabC = Cdf.groupby(["range", "criterion"]).correct.mean().mul(100).unstack()[CRIT]
print("Table C — % correct on linear-vs-sine data (200 data sets per row)"); print(tabC.round(1).to_string())
'''),
M("## 5. Results tables\nTables A1–A2 (reproduction), B1–B2 (main test) and C (identifiability) are printed under their code cells. The summary below collects the main comparison."),
C(r'''
s = pd.DataFrame({"J_full (MCI-002 code)": tabB["J_full"], "BIC": tabB["BIC"], "J_full − BIC": tabB["J_full"] - tabB["BIC"]})
print("Summary — % true family recovered"); print(s.round(2).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Where the bits go (original single data set)"),
C(r'''
d = single.set_index("Representation")[["L_R", "L_M", "L_D"]]
ax = d.plot(kind="barh", stacked=True, figsize=(8, 3.8), color=["#C44E52", "#8172B2", "#4C72B0"])
for i, (rep, row) in enumerate(single.set_index("Representation").iterrows()):
    ax.text(row.J_full + 15, i, f"{int(row.J_full)} bits (omit-R: {int(row.J_omit_R)})", va="center", fontsize=8)
ax.set_xlabel("Description length (bits)"); ax.set_xlim(0, 1700); ax.set_title("Fig. 1 — Two-part code lengths, true law 1 + 2x + x²")
savefig("MCI-002_fig1_code_lengths")
'''),
interp("F1", I),
M("### Figure 2 — Recovery by criterion (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4), sharey=True)
for a, mode in zip(ax, ["off-grid", "on-grid"]):
    t = tabB.loc[mode]; t.plot(kind="bar", ax=a, yerr=pct_se(t/100, 400), capsize=3, rot=0)
    a.set_title(f"{mode} coefficients"); a.set_xlabel("Noise σ"); a.set_ylim(0, 105)
ax[0].set_ylabel("True family recovered (%)"); fig.suptitle("Fig. 2 — MCI-002 code versus standard criteria (±1 SE)")
savefig("MCI-002_fig2_recovery")
'''),
interp("F2", I),
M("### Figure 3 — Which families are confused?"),
C(r'''
o = B[(B.coef == "off-grid") & (B.criterion.isin(["J_full", "BIC"]))]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for a, cr in zip(ax, ["J_full", "BIC"]):
    m = pd.crosstab(o[o.criterion == cr].truth, o[o.criterion == cr].selected).reindex(index=list(FAM), columns=list(FAM), fill_value=0)
    im = a.imshow(m.values, cmap="Blues"); a.set_xticks(range(4), m.columns, rotation=30); a.set_yticks(range(4), m.index)
    for i in range(4):
        for j in range(4): a.text(j, i, m.values[i, j], ha="center", va="center", color="white" if m.values[i, j] > 120 else "black")
    a.set_xlabel("Selected"); a.set_ylabel("True family"); a.set_title(cr); a.grid(False)
fig.suptitle("Fig. 3 — Confusion matrices, off-grid coefficients (both noise levels)")
savefig("MCI-002_fig3_confusion")
'''),
interp("F3", I),
M("### Figure 4 — A wider observation range (H2)"),
C(r'''
ax = tabC.T.plot(kind="bar", figsize=(7.5, 4), rot=0, yerr=pct_se(tabC.T/100, 200), capsize=3)
ax.set_ylabel("Correct (%)"); ax.set_ylim(0, 105); ax.set_title("Fig. 4 — Linear vs sine: narrow vs wide observation range (σ = 0.5)")
savefig("MCI-002_fig4_range")
'''),
interp("F4", I),
M(r"""
## 7. Counterexamples

**7.1 The true family is missing from the dictionary.** True law $y=x^3$, absent from the four bases. No accounting of costs can recover a family that is not in the search space.

**7.2 Hiding the representation cost.** When $L(R)$ is omitted, the lookup table wins every time (Table A2, `J_omit_R`). This is the intended illustration of H0, not a benchmark result.
"""),
C(r'''
rows = []
for noise in [0.125, 0.5]:
    for t in range(100):
        tr = lambda x: x**3; x = rng.uniform(-1, 1, 80); df = evaluate(x, tr(x) + rng.normal(0, noise, 80), tr)
        for cr in CRIT: w = pick(df, cr); rows.append(dict(noise=noise, criterion=cr, selected=w.rep, rmse_in=w.rmse_in))
D7 = pd.DataFrame(rows)
print("Counterexample 7.1 — truth x³ (not in dictionary): families selected"); print(pd.crosstab([D7.noise, D7.criterion], D7.selected).to_string())
print("\nMedian clean in-range RMSE"); print(D7.groupby(["noise", "criterion"]).rmse_in.median().unstack()[CRIT].round(4).to_string())
lk = rawA[rawA.Criterion == "J_omit_R"].Selected.value_counts()
print("\nCounterexample 7.2 — selections when L(R) is omitted:", lk.to_dict())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3) matched every printed value exactly. Part A above reproduces the same tables.

**Strengths of the original.** It names MDL as established and claims no novelty. Its code is fully specified. It labels oracle quantities, and its missing-dictionary counterexample separates search-space adequacy from scoring.

**Findings**
1. *Grid alignment.* On-grid true coefficients let rounding recover them exactly (Table B2, on-grid σ = 0.125: zero error). This inflates the original results.
2. *No standard baseline* in the original.
3. *The omit-R comparison is not evidence:* the lookup wins by construction.
4. *Silent ties:* `idxmin` returned the first family in dictionary order.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (code copied verbatim) |
| No oracle in selection | Yes |
| Standard baselines | BIC, AIC, 5-fold CV |
| Special parameter values tested | Off-grid (main) and on-grid (sensitivity) |
| True family absent tested | Yes (§7.1) |
| Misses / confusions reported | Confusion matrices (Fig. 3) |
| Uncertainty, seeds, ties, saved figures | Yes |

**Limitations.** Four-element dictionary; one coding precision; BIC/AIC/CV fitted to quantized targets; 100 trials per family and setting; synthetic Gaussian noise (a power-law noise could favour the gamma code).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Elias, P. (1975). Universal codeword sets and representations of the integers. *IEEE Transactions on Information Theory, 21*(2), 194–203.
- Rissanen, J. (1978). Modeling by shortest data description. *Automatica, 14*(5), 465–471. https://doi.org/10.1016/0005-1098(78)90005-5
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2), 461–464. https://doi.org/10.1214/aos/1176344136
- Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control, 19*(6), 716–723. https://doi.org/10.1109/TAC.1974.1100705
- Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. *Journal of the Royal Statistical Society: Series B, 36*(2), 111–147. https://doi.org/10.1111/j.2517-6161.1974.tb00994.x

**MCI records.** Audit: `quarantine/MCI-002/AUDIT.md` · Negative result: `negative_results/NR-006.md` · Decision D-011.
"""),
]
