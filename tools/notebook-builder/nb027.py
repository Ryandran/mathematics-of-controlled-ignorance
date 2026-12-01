from common import *

def cells(I):
    return [
identity("MCI-027", "Missing Law Prediction", "MCI-027_Missing_Law_Prediction.ipynb",
         "Can a model predict withheld members of a family of laws, and does it know when it cannot?",
         {"pillar": "III — Expanding knowledge (completing families of laws)",
          "provenance": "Stage 27 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-027 considers a family of quadratic ODE laws
$$\dot x = c_0 + c_1x + c_2x^2,$$
whose coefficients depend on two parameters through a bilinear *meta-law* $c(a, b) = \phi(a, b)^\top\Theta$, with $\phi = (1, a, b, ab)$. It withholds 12 of 36 family members, either at random (interpolation) or the two largest $a$ levels (extrapolation). It then predicts their coefficients with four methods: mean, nearest neighbour, additive, bilinear. The bilinear learner wins and is exact without noise. A counterexample shows two families with identical training members and different withheld members.

The original states its limits clearly: the bilinear learner is correctly specified *by construction*, and the result is ordinary regression. What it does not test is what happens when the meta-law is *not* in the assumed class, which is the realistic case for missing-law prediction.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Misspecified meta-law.* When the true meta-law contains a term outside the bilinear class, the bilinear learner's advantage shrinks in interpolation and can reverse in extrapolation: nearest neighbour or a more flexible quadratic can then do better. Flexibility has a price too: when bilinear is correct, the quadratic learner's extrapolation error is about twice as large. | Test |
| **H2** | *Confidence without knowledge.* The bilinear model's standard prediction intervals (nominal 95%) keep their coverage only under correct specification. With mild misspecification their coverage collapses, most severely in extrapolation. Model-based uncertainty does not include structural ignorance. | Test |
| **H3** | *Silent failure.* A lack-of-fit test (bilinear vs. quadratic on the training members) is the natural guard. In extrapolation it has low power for misspecifications that already ruin the intervals. Many trials therefore pass the check while the intervals miss: the failure is silent. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
With full-rank training features $X$, the least-squares meta-law is $\hat\Theta = X^+Y$. Prediction at $\phi_*$ is unique, with variance $\sigma^2\phi_*^\top(X^\top X)^{-1}\phi_*$ per coefficient. Rank deficiency makes predictions outside the row space non-unique.

### 2.2 Misspecification (H1–H3)
Let the true meta-law be $c(a, b) = \phi^\top\Theta + \delta\,h(a)\,d$, with $d = (1, -1, 1)$, for two cases:
- **curvature:** $h(a) = a^2$, which a quadratic feature set contains;
- **saturation:** $h(a) = \tanh 3a$, outside both feature sets.

The bilinear fit then estimates the projection of $h$ onto $\mathrm{span}(\phi)$ *over the training members*. Its prediction bias at a withheld member is the projection residual there, which is largest outside the training range.

### 2.3 Intervals and lack of fit
- **Interval.** For each held-out coefficient, the bilinear prediction ± $t_{0.975,\,\nu}\, s\sqrt{\phi_*^\top(X^\top X)^{-1}\phi_*}$, with $s$ estimated from the training residuals of all three coefficients ($\nu = 3 \times 20 = 60$). Its coverage is exactly 95% when the meta-law is bilinear.
- **Lack-of-fit test.** The F-test compares the bilinear fit with the quadratic $(1, a, b, ab, a^2, b^2)$ on the training members, pooled over the three coefficients ($F_{6,\,54}$).

Under misspecification the interval is centred on a biased prediction with a width that ignores the bias. The lack-of-fit test detects the bias only to the extent that it shows *within* the training range. The original's counterexample $g(a)$ is the extreme case: zero within the range, nonzero outside, and undetectable by any test.

*Status: §2.1–2.3 standard regression results; the experiments quantify them here.*
"""),
M("## 3. Conceptual illustration\nA meta-law with curvature, seen through a bilinear lens: inside the training range the fit is close, outside it the error grows, but the interval does not."),
C(SETUP),
C(r'''
from itertools import product
from scipy.stats import t as tdist, f as fdist
import sys
fig, ax = plt.subplots(figsize=(8, 3.8)); aa = np.linspace(0, 1, 200); tr_a = np.array([0, .2, .4, .6])
true_ = .3 + .6*aa + .4*aa**2; c_ = np.polyfit(tr_a, .3 + .6*tr_a + .4*tr_a**2, 1); fit_ = np.polyval(c_, aa)
ax.plot(aa, true_, "k", label="true meta-law (with curvature)"); ax.plot(aa, fit_, "--", color="#4C72B0", label="linear fit on training levels"); ax.scatter(tr_a, .3 + .6*tr_a + .4*tr_a**2, color="k", zorder=3, label="known members")
ax.fill_between(aa, fit_ - .02, fit_ + .02, color="#4C72B0", alpha=.2, label="model-based interval (ignores structure)"); ax.axvspan(.7, 1, color="#C44E52", alpha=.1, label="withheld")
ax.set_xlabel("family parameter a"); ax.set_ylabel("coefficient"); ax.legend(fontsize=8); ax.set_title("Structural ignorance is not in the interval")
savefig("MCI-027_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-027 experiment (H0)
Code copied from the original (seed 27), with plot commands moved to Figure 1. The representative completion pattern uses the original's next random draws.
"""),
C(r'''
print(sys.version.split()[0], np.__version__)
rng = np.random.default_rng(27)
grid = np.array(list(product(range(6), repeat=2)), float)/5
a, b = grid.T
X = np.column_stack([np.ones(36), a, b, a*b])
T = np.array([[.2, 1., -.5], [.3, .6, -.2], [-.1, .4, -.7], [.5, -.8, .9]])
Y = X@T
methods = ['Mean', 'Nearest', 'Additive', 'Bilinear']
def fit_predict(train, test, obs):
    dist = ((grid[test, None, :] - grid[None, train, :])**2).sum(2)
    return [np.broadcast_to(obs.mean(0), (len(test), 3)), obs[dist.argmin(1)], X[test, :3]@np.linalg.lstsq(X[train, :3], obs, rcond=None)[0], X[test]@np.linalg.lstsq(X[train], obs, rcond=None)[0]]
results = {}; ranks = []
for split in ['random', 'extrapolation']:
    for sigma in [0, .02, .1]:
        errs = []
        for rep in range(500):
            train = np.sort(rng.choice(36, 24, replace=False)) if split == 'random' else np.where(a < .7)[0]
            test = np.setdiff1d(np.arange(36), train)
            ranks.append(np.linalg.matrix_rank(X[train]))
            obs = Y[train] + sigma*rng.normal(size=(24, 3))
            errs.append([np.sqrt(np.mean((z - Y[test])**2)) for z in fit_predict(train, test, obs)])
        results[split, sigma] = np.array(errs)
        print(split, sigma, 'mean RMSE', np.round(np.mean(errs, 0), 6))
print('minimum rank', min(ranks))
assert min(ranks) == 4
assert results['random', 0][:, 3].max() < 1e-12
assert results['extrapolation', 0][:, 3].max() < 1e-12
train = np.sort(rng.choice(36, 24, replace=False)); test = np.setdiff1d(np.arange(36), train)
obs = Y[train] + .02*rng.normal(size=(24, 3)); pred = fit_predict(train, test, obs)[3]
filled = Y[:, 2].copy(); filled[test] = pred[:, 2]; train_rep = train
train = np.where(a < .7)[0]; test = np.setdiff1d(np.arange(36), train)
g = np.prod(a[:, None] - np.arange(4)[None, :]/5, axis=1); g /= g.max()
Yalt = Y.copy(); Yalt[:, 2] += g
assert np.array_equal(Yalt[train], Y[train])
pr = fit_predict(train, test, Y[train])[3]
sep = np.sqrt(np.mean((Yalt[test] - Y[test])**2))
print('identical training:', np.array_equal(Yalt[train], Y[train]))
print('world separation RMSE', sep, 'minimax lower bound', sep/2)
print('bilinear error in original / alternative', np.sqrt(np.mean((pr - Y[test])**2)), np.sqrt(np.mean((pr - Yalt[test])**2)))
'''),
M(r"""
### 4.2 Shared simulation for Parts B–C
Seed 2721; 500 replicates per (meta-law, split, δ); coefficient noise SD 0.02 (the original's middle level); δ ∈ {0, 0.05, 0.1, 0.2, 0.4}. Methods:
- the original four;
- a **quadratic** learner with features $(1, a, b, ab, a^2, b^2)$.

All methods see identical training members.
"""),
C(r'''
X6 = np.column_stack([X, a*a, b*b]); dvec = np.array([1., -1., 1.])
def truth(kind, delta): return Y + delta*np.outer(a*a if kind == "curvature" else np.tanh(3*a), dvec)
rng = np.random.default_rng(2721); rows = []; sig = .02
for kind in ["curvature", "saturation"]:
    for split in ["random", "extrapolation"]:
        for delta in [0, .05, .1, .2, .4]:
            Yt = truth(kind, delta)
            for rep in range(500):
                tr = np.sort(rng.choice(36, 24, replace=False)) if split == "random" else np.where(a < .7)[0]; te = np.setdiff1d(np.arange(36), tr)
                ob = Yt[tr] + sig*rng.normal(size=(24, 3)); P = fit_predict(tr, te, ob); B6 = np.linalg.lstsq(X6[tr], ob, rcond=None)[0]; P.append(X6[te]@B6)
                B4 = np.linalg.lstsq(X[tr], ob, rcond=None)[0]; r4 = ((ob - X[tr]@B4)**2).sum(); r6 = ((ob - X6[tr]@B6)**2).sum()
                s_ = np.sqrt(r4/(3*20)); se = s_*np.sqrt(np.einsum('ij,jk,ik->i', X[te], np.linalg.inv(X[tr].T@X[tr]), X[te]))
                hit = np.abs(P[3] - Yt[te]) <= tdist.ppf(.975, 60)*se[:, None]; lof = ((r4 - r6)/6)/(r6/54) > fdist.ppf(.95, 6, 54)
                rows.append(dict(meta_law=kind, split=split, delta=delta, coverage=hit.mean(), lof_reject=lof, silent_fail=(not lof) and hit.mean() < .8,
                                 **{m_: np.sqrt(np.mean((p_ - Yt[te])**2)) for m_, p_ in zip(methods + ["Quadratic"], P)}))
TS = pd.DataFrame(rows); M5 = methods + ["Quadratic"]
print("Simulated", len(TS), "replicates (each with 12 held-out members × 3 coefficients)")
'''),
M("### 4.3 Part B — prediction error under a misspecified meta-law (H1)"),
C(r'''
TB = TS.groupby(["meta_law", "split", "delta"])[M5].mean()
print("Table B — mean held-out RMSE (noise SD 0.02, 500 replicates)"); print(TB.round(4).to_string())
best = TB.idxmin(axis=1); print("\nBest method per cell:"); print(best.unstack("delta").to_string())
print("Max SE of a cell mean:", round((TS.groupby(["meta_law", "split", "delta"])[M5].std(ddof=1)/np.sqrt(500)).max().max(), 5))
'''),
M("### 4.4 Part C — interval coverage, lack-of-fit power and silent failure (H2, H3)\n'Silent failure' = the lack-of-fit test does *not* reject, yet the bilinear intervals cover fewer than 80% of the held-out coefficients in that replicate (36 correlated intervals per replicate, so this happens occasionally even at δ = 0; that rate is the baseline)."),
C(r'''
TC = TS.groupby(["meta_law", "split", "delta"]).agg(coverage=("coverage", "mean"), lof_power=("lof_reject", "mean"), silent_failure=("silent_fail", "mean"))
cc = TS[~TS.lof_reject].groupby(["meta_law", "split", "delta"]).coverage.mean().rename("coverage_given_LoF_passes")
TC = TC.join(cc); print("Table C — bilinear 95% intervals and the lack-of-fit guard"); print(TC.round(3).to_string())
'''),
M("## 5. Results tables\nSummary, extrapolation split:"),
C(r'''
print(TB.xs("extrapolation", level="split").round(4).to_string()); print(); print(TC.xs("extrapolation", level="split").round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for axis, arr, title in zip(ax[:2], [Y[:, 2], filled], ['True coefficient c2', 'Completed family (σ = 0.02)']):
    im = axis.imshow(arr.reshape(6, 6), origin='lower', vmin=Y[:, 2].min(), vmax=Y[:, 2].max()); axis.set(title=title, xlabel='b index', ylabel='a index'); fig.colorbar(im, ax=axis)
for axis, split in zip(ax[2:], ['random', 'extrapolation']):
    for j, m in enumerate(methods): axis.plot([0, .02, .1], [max(1e-15, results[split, s][:, j].mean()) for s in [0, .02, .1]], 'o-', label=m)
    axis.set(yscale='log', xlabel='coefficient noise SD', ylabel='mean held-out RMSE', title=split); axis.legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-027 as originally executed (bilinear meta-law, correctly specified)"); savefig("MCI-027_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Misspecified meta-law (H1)"),
C(r'''
CM = {"Mean": "#CCCCCC", "Nearest": "#DD8452", "Additive": "#8172B3", "Bilinear": "#4C72B0", "Quadratic": "#55A868"}
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8), sharey=True)
for a_, (kind, split) in zip(ax, [(k_, s_) for k_ in ["curvature", "saturation"] for s_ in ["random", "extrapolation"]]):
    g = TB.loc[(kind, split)]
    for m_ in ["Nearest", "Additive", "Bilinear", "Quadratic"]: a_.plot(g.index, g[m_], "o-", color=CM[m_], label=m_)
    a_.set_yscale("log"); a_.set_xlabel("misspecification δ"); a_.set_title(f"{kind}, {split}")
ax[0].set_ylabel("mean held-out RMSE (log)"); ax[0].legend(fontsize=7)
fig.suptitle("Fig. 2 — When the meta-law leaves the assumed class"); savefig("MCI-027_fig2_misspecified")
'''),
interp("F2", I),
M("### Figure 3 — Coverage of model-based intervals (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, kind in zip(ax, ["curvature", "saturation"]):
    for split, col in [("random", "#4C72B0"), ("extrapolation", "#C44E52")]:
        g = TC.loc[(kind, split)]; a_.plot(g.index, g.coverage, "o-", color=col, label=f"{split}: all trials"); a_.plot(g.index, g.coverage_given_LoF_passes, "s--", color=col, alpha=.7, label=f"{split}: trials passing lack-of-fit")
    a_.axhline(.95, color="grey", ls=":"); a_.set_xlabel("misspecification δ"); a_.set_title(kind); a_.legend(fontsize=7)
ax[0].set_ylabel("coverage of nominal 95% intervals")
fig.suptitle("Fig. 3 — Bilinear prediction intervals under misspecification"); savefig("MCI-027_fig3_coverage")
'''),
interp("F3", I),
M("### Figure 4 — Silent failure (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, kind in zip(ax, ["curvature", "saturation"]):
    for split, col in [("random", "#4C72B0"), ("extrapolation", "#C44E52")]:
        g = TC.loc[(kind, split)]; a_.plot(g.index, g.lof_power, "o-", color=col, label=f"{split}: lack-of-fit power"); a_.plot(g.index, g.silent_failure, "s:", color=col, label=f"{split}: silent failure rate")
    a_.axhline(.05, color="grey", ls=":"); a_.set_xlabel("misspecification δ"); a_.set_title(kind); a_.legend(fontsize=7)
ax[0].set_ylabel("probability")
fig.suptitle("Fig. 4 — The guard rejects late; intervals fail early"); savefig("MCI-027_fig4_silent")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexample (a polynomial $g(a)$ vanishing at every training level) remains the extreme case: no test has power, every interval misses. Added: smooth, ordinary misspecifications produce the same pattern in milder form."),
C(r'''
print("Original counterexample: separation", round(sep, 4), "| bilinear error in world 2:", round(np.sqrt(np.mean((pr - Yalt[test])**2)), 4))
print(TC.loc[("curvature", "extrapolation")].round(3).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, 2.3.5) matched every printed value except the version line and one machine-precision quantity (bilinear error in the original world: 6.9 × 10⁻¹⁶ stored, 2.4 × 10⁻¹⁶ re-run; the alternative-world error agrees to 15 digits). Part A reproduces it here.

**Strengths of the original.**
- Explicit identifiability condition (row space).
- Paired comparison on identical data, with exactness asserted for the noiseless case.
- A minimax counterexample with an exact lower bound.
- Candid limitations (correct specification by construction; standard regression; novelty not established).

**Findings**
1. *The winning learner is the data-generating model.* Its advantage measures correct specification, not the ability to predict missing laws. Under misspecification the ranking changes, and in extrapolation nearest neighbour can beat it.
2. *No uncertainty statement.* Standard intervals are well calibrated only when the meta-law is right; they say nothing about structural ignorance.
3. *No guard against misspecification.* The obvious lack-of-fit check has low power exactly where it is needed (extrapolation), producing silent failures.
4. *Not new:* regression, response surfaces, prediction intervals, lack-of-fit tests.
5. *Text-only audit statement* about MCI-026. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same functions in Parts B–C) |
| No oracle in selection | No selection; the quadratic learner is a fixed alternative |
| Standard baseline | Mean, nearest, additive; quadratic as flexible alternative |
| Misses and false discoveries | Interval misses, false lack-of-fit rejections (≈ 5% at δ = 0) |
| Uncertainty, seeds, saved figures | Cell SEs reported; seeds 27, 2721 |

**Limitations.**
- Coefficients observed directly (no trajectory estimation); one 6 × 6 parameter grid.
- Two misspecification shapes in one direction.
- Noise SD 0.02 only; no model selection (MCI-028).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Box, G. E. P., & Draper, N. R. (2007). *Response surfaces, mixtures, and ridge analyses* (2nd ed.). Wiley.
- Draper, N. R., & Smith, H. (1998). *Applied regression analysis* (3rd ed.). Wiley.

**MCI records.** Audit: `quarantine/MCI-027/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-020 (knowability brackets), MCI-025 (transfer under mismatch), MCI-026 (hidden structural gaps).
"""),
]
