from common import *

def cells(I):
    return [
identity("MCI-014", "Discovery Geometry", "MCI-014_Discovery_Geometry.ipynb",
         "Is the angle between a residual and a candidate direction a measure of discovery, and how should a selected candidate be validated?",
         {"pillar": "I — The geometry of fitting versus evidence for a mechanism",
          "provenance": "Stage 14 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-014 returns to the residual geometry of MCI-003 and MCI-004. When a candidate direction is added to a least-squares fit, the fraction of the residual sum of squares it removes is exactly $\cos^2\theta$, where $\theta$ is the angle between the residual and the candidate (orthogonalised against the current model). The original proves this Pythagorean identity, checks it to machine precision, and says it says nothing about truth. It then studies two things:
- **Pure noise:** the *best* of $m$ directions removes more training error as $m$ grows, and the test error rises by the same amount.
- **A planted signal:** the best of 64 directions is selected on one data set and tested on an independent data set at the 5% level.

The second experiment is exactly the idealised problem that Cox (1975) used to study **data splitting**: m normal means, one possibly non-zero, choose on one part and test on the other. Cox compared it with an *exact* procedure that uses all the data and the distribution of the largest statistic.

The original's audit note is also more careful than in MCI-007 to MCI-013. It says MCI-013 was inspected but **not** re-executed, and so it makes no unverified reproduction claim.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | Under pure noise, the expected training gain of the best of m directions equals the expected test-error increase, and both equal $\mathbb E[\max_{j\le m}\chi^2_{1,j}]/N$. The search therefore costs about 6.9 degrees of freedom for m = 64, not 1. | Analytic + computational |
| **H2** | With the same total data, testing the largest statistic on *all* data against its exact null distribution (Cox's exact procedure) detects and identifies the signal more often than splitting into selection and validation halves. | Baseline test |
| **H3** | The selected direction's training coefficient overstates the true effect ("winner's curse"); the validation estimate does not. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Projection identity (established)
With residual $r = (I-P_M)y$ and $q = (I-P_M)\phi \ne 0$, adding $\phi$ reduces the residual sum of squares by $\langle r, q\rangle^2/\|q\|^2$, i.e. by the fraction $\cos^2\theta$.

### 2.2 Selection optimism under the null
Let the dictionary be orthonormal, $Q^\top Q = I_m$, and $y \sim N(0, I_N)$. The projections $z_j = q_j^\top y$ are then independent $N(0,1)$. Choosing $\hat\jmath = \arg\max_j z_j^2$ and fitting $\hat y = z_{\hat\jmath} q_{\hat\jmath}$:
- **Training error** falls by $z_{\hat\jmath}^2/N$ per observation.
- **Test error.** On an independent replicate $y'$, the test error rises by $\big(z_{\hat\jmath}^2 - 2 z_{\hat\jmath}\,q_{\hat\jmath}^\top y'\big)/N$. The cross term has mean zero because $y'$ is independent.

Both therefore have expectation
$$\frac{\mathbb E[M_m]}{N}, \qquad M_m = \max_{j\le m}\chi^2_{1,j}, \qquad \mathbb E[M_m] = \int_0^\infty \big(1 - F_{\chi^2_1}(x)^m\big)\,dx .$$
In the language of Ye's (1998) generalised degrees of freedom, the search has $\mathbb E[M_m]$ effective degrees of freedom. This is the optimism of a selected fit.

### 2.3 Split versus exact testing (Cox, 1975)
Let the signal $a$ lie along $q_1$, with two independent replicates (training and validation).

**Split procedure (original).** Select by the training projections, then test the selected projection on the validation data at two-sided 5%. Correct detection requires both events:
$$P_{\mathrm{split}} = \Big[\int_0^\infty f_{|N(a,1)|}(t)\,\big(2\Phi(t)-1\big)^{m-1}dt\Big] \cdot P\big(|N(a,1)| > 1.96\big).$$

**Exact procedure.** Average the two replicates, $z = (z^{(1)} + z^{(2)})/\sqrt2$, so the signal becomes $\sqrt2\,a$. Declare $\hat\jmath = \arg\max |z_j|$ if $\max|z_j| > c$, with $P(\max_{j\le m}|Z_j| > c) = 0.05$ under the null:
$$P_{\mathrm{exact}} = \int_c^\infty f_{|N(\sqrt2 a,1)|}(t)\,\big(2\Phi(t)-1\big)^{m-1}dt .$$
Both procedures have family-wise error 5% and use the same total data.

### 2.4 Winner's curse
Conditional on being selected, $|z_{\hat\jmath}|$ is biased upward relative to $a$. An independent validation estimate is unbiased.

*Status: §2.1 established; §2.2 standard result (expected maximum of χ²), derived here; §2.3 Cox's 1975 setting with formulas derived here; §2.4 established.*
"""),
M("## 3. Conceptual illustration\nLeft: the identity, training gain = cos²θ. Right: expected effective degrees of freedom of a best-of-m search under the null."),
C(SETUP),
C(r'''
from scipy.stats import norm, chi2
from scipy.integrate import quad
from scipy.optimize import brentq
import scipy; print("SciPy", scipy.__version__)
def E_max_chi2(m): return quad(lambda x: 1 - chi2.cdf(x, 1)**m, 0, np.inf, limit=200)[0]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); ang = np.linspace(0, 180, 361)
ax[0].plot(ang, np.cos(np.radians(ang))**2); ax[0].set_xlabel("Angle between residual and candidate (degrees)"); ax[0].set_ylabel("Fraction of training SSE removed"); ax[0].set_title("Projection identity")
ms = np.unique(np.round(np.logspace(0, 3, 30)).astype(int)); ax[1].semilogx(ms, [E_max_chi2(m) for m in ms], "o-", ms=3)
ax[1].set_xlabel("Number of candidates searched, m"); ax[1].set_ylabel("Effective degrees of freedom E[max χ²]"); ax[1].set_title("Cost of searching, pure noise")
savefig("MCI-014_fig0_concept")
print({m: round(E_max_chi2(m), 3) for m in [1, 4, 16, 64]})
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-014 experiment (H0)
Code copied from the original (seed 14): the identity check, best-of-m selection under pure noise (4,000 trials), and the planted-signal split-validation experiment.
"""),
C(r'''
rng = np.random.default_rng(14); errors = []
for _ in range(1000):
    X = rng.normal(size=(40, 4)); y = rng.normal(size=40); phi = rng.normal(size=40)
    Q4, _ = np.linalg.qr(X); r = y - Q4@(Q4.T@y); q = phi - Q4@(Q4.T@phi)
    theta = np.dot(r, q)/(np.linalg.norm(r)*np.linalg.norm(q))
    Z = np.column_stack([X, phi]); rr = y - Z@np.linalg.lstsq(Z, y, rcond=None)[0]; errors.append(abs(1 - (rr@rr)/(r@r) - theta**2))
print('Maximum absolute identity error:', max(errors)); assert max(errors) < 1e-12
N = 128; trials = 4000
Q, _ = np.linalg.qr(rng.normal(size=(N, 64)))
r = rng.normal(size=(trials, N)); test = rng.normal(size=(trials, N)); proj = r@Q; rows = []
for m in [1, 4, 16, 64]:
    idx = np.argmax(proj[:, :m]**2, axis=1); a = proj[np.arange(trials), idx]; fit = a[:, None]*Q[:, idx].T
    gain = a*a/np.sum(r*r, axis=1); delta = np.mean((test - fit)**2 - test**2, axis=1); rows.append([m, gain.mean(), delta.mean(), np.mean(gain > .05)])
noise = pd.DataFrame(rows, columns=['candidates', 'train_gain', 'test_mse_increase', 'P_gain_gt_5pct']); print(noise.to_string())
rows = []
for amp in [0, 1, 2, 4, 8]:
    tr = rng.normal(size=(trials, N)) + amp*Q[:, 0]; va = rng.normal(size=(trials, N)) + amp*Q[:, 0]
    scores = tr@Q; idx = np.argmax(abs(scores), axis=1); v = (va@Q)[np.arange(trials), idx]; accept = abs(v) > norm.ppf(.975)
    rows.append([amp, np.mean(idx == 0) if amp else np.nan, accept.mean(), np.mean((idx == 0) & accept) if amp else np.nan])
signal = pd.DataFrame(rows, columns=['amplitude', 'correct_selection', 'validation_accept', 'correct_and_accepted']); print(signal.to_string())
qfull, _ = np.linalg.qr(rng.normal(size=(128, 65))); h = qfull[:, -1]; print('Max alignment with accessible candidates:', max(abs(qfull[:, :64].T@h)))
'''),
M(r"""
### 4.2 Part B — selection optimism against its analytic value (H1)
The original's Table A2 is compared with $\mathbb E[M_m]/N$ (N = 128). The original divides the training gain by each trial's residual norm (≈ N), so the comparison is approximate for the training gain and exact in expectation for the test-error increase.
"""),
C(r'''
noise["analytic_E_max_chi2_over_N"] = [E_max_chi2(m)/N for m in noise.candidates]
noise["effective_df"] = [E_max_chi2(m) for m in noise.candidates]
print("Table B — Selection optimism, pure noise (N = 128, 4,000 trials)"); print(noise.round(5).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — split validation versus the exact max-statistic test, same total data (H2, H3)
Seed 1414; 20,000 trials per amplitude; m = 64 orthonormal directions; two independent replicates per trial. Projections are drawn directly as $N(a\cdot 1[j=1], 1)$, which is exact for an orthonormal dictionary and white noise. Each procedure is reported by simulation and by the formulas of §2.3. The table also gives the mean training and validation estimate of the selected coefficient when the correct direction is chosen (H3).
"""),
C(r'''
rng = np.random.default_rng(1414); m = 64; T = 20000
c_exact = brentq(lambda c: 1 - (2*norm.cdf(c) - 1)**m - .05, 1, 6); print(f"Exact 5% critical value for max|Z| over {m}: c = {c_exact:.4f} (Bonferroni: {norm.ppf(1 - .025/m):.4f})")
def p_select(mu, thr=0.):                                   # P(|N(mu,1)| beats 63 null |Z| and exceeds thr)
    f = lambda t: (norm.pdf(t - mu) + norm.pdf(t + mu))*(2*norm.cdf(t) - 1)**(m - 1)
    return quad(f, thr, np.inf, limit=200)[0]
rows = []
for amp in [0, 1, 2, 3, 4, 6]:
    z1 = rng.normal(size=(T, m)); z2 = rng.normal(size=(T, m)); z1[:, 0] += amp; z2[:, 0] += amp
    i1 = np.argmax(np.abs(z1), 1); v = z2[np.arange(T), i1]; split_ok = (np.abs(v) > norm.ppf(.975)) & ((i1 == 0) if amp else True)
    zp = (z1 + z2)/np.sqrt(2); ip = np.argmax(np.abs(zp), 1); exact_ok = (np.abs(zp[np.arange(T), ip]) > c_exact) & ((ip == 0) if amp else True)
    sel = i1 == 0
    rows.append(dict(amplitude=amp, split_sim=split_ok.mean(), split_analytic=(p_select(amp)*(norm.sf(1.96 - amp) + norm.cdf(-1.96 - amp)) if amp else .05),
                     exact_sim=exact_ok.mean(), exact_analytic=(p_select(np.sqrt(2)*amp, c_exact) if amp else .05),
                     train_estimate_if_correct=(np.abs(z1[sel, 0]).mean() if (amp and sel.any()) else np.nan), validation_estimate_if_correct=(np.abs(z2[sel, 0]).mean() if (amp and sel.any()) else np.nan)))
RC = pd.DataFrame(rows)
print("Table C — Probability of detecting AND identifying the signal (amplitude 0: false detection rate), m = 64"); print(RC.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A, B and C are printed above. Summary at amplitudes 2 and 3, where the two procedures differ most:"),
C(r'''
print(RC[RC.amplitude.isin([2, 3])][["amplitude", "split_sim", "exact_sim"]].round(3).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced, with the analytic optimism (H0, H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(noise.candidates, 100*noise.train_gain, "o-", label="training gain (sim.)"); ax[0].plot(noise.candidates, 100*noise.test_mse_increase, "s--", label="test MSE increase (sim.)")
ax[0].plot(noise.candidates, 100*noise.analytic_E_max_chi2_over_N, "k:", label="E[max χ²]/N (analytic)"); ax[0].set_xscale("log", base=2); ax[0].set_xlabel("Candidates m"); ax[0].set_ylabel("% of MSE"); ax[0].legend(fontsize=8); ax[0].set_title("Pure noise: optimism of the best direction")
ax[1].plot(signal.amplitude, signal.validation_accept, "o-", label="validation accepts"); ax[1].plot(signal.amplitude, signal.correct_and_accepted, "s-", label="correct and accepted")
ax[1].set_xlabel("Signal amplitude"); ax[1].set_ylabel("Fraction"); ax[1].legend(fontsize=8); ax[1].set_title("Planted signal, split validation")
fig.suptitle("Fig. 1 — MCI-014 as originally executed"); savefig("MCI-014_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Splitting versus the exact test (H2)"),
C(r'''
fig, ax = plt.subplots(figsize=(9, 4)); a = RC.amplitude
ax.plot(a, RC.split_sim, "o", color="#4C72B0", label="split: select on half, validate on half (sim.)"); ax.plot(a, RC.split_analytic, "-", color="#4C72B0", alpha=.6)
ax.plot(a, RC.exact_sim, "s", color="#C44E52", label="exact max-|z| test on all data (sim.)"); ax.plot(a, RC.exact_analytic, "-", color="#C44E52", alpha=.6)
ax.axhline(.05, color="grey", ls=":"); ax.set_xlabel("Signal amplitude per replicate"); ax.set_ylabel("P(detect and identify)"); ax.legend(fontsize=8)
ax.set_title("Fig. 2 — Same data, same 5% family-wise error (lines: §2.3 formulas)"); savefig("MCI-014_fig2_split_vs_exact")
'''),
interp("F2", I),
M("### Figure 3 — Winner's curse (H3)"),
C(r'''
d = RC[RC.amplitude > 0]; fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(d.amplitude, d.amplitude, "k:", label="true amplitude"); ax.plot(d.amplitude, d.train_estimate_if_correct, "o-", label="training |estimate| when correctly selected")
ax.plot(d.amplitude, d.validation_estimate_if_correct, "s-", label="validation |estimate| when correctly selected"); ax.set_xlabel("True amplitude"); ax.set_ylabel("Mean |estimate|"); ax.legend(fontsize=8)
ax.set_title("Fig. 3 — Selection inflates the training estimate"); savefig("MCI-014_fig3_winners_curse")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's: a mechanism orthogonal to every candidate has zero alignment however large it is. It cannot be found by projection, only by enlarging the dictionary. A second follows from Part B: under pure noise, the best of 64 directions removes more than 5% of the training error in about half of all trials. That shows a 'large alignment' threshold is meaningless without accounting for the search."),
C(r'''
print("Orthogonal mechanism: max alignment =", f"{max(abs(qfull[:, :64].T@h)):.1e}")
print("Pure noise, m = 64: P(training gain > 5%) =", noise.loc[noise.candidates == 64, "P_gain_gt_5pct"].item())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, 2.3.5) matched every printed value and table exactly except the version line and two values at machine precision (identity error 6.4·10⁻¹⁶ vs. 7.1·10⁻¹⁶; orthogonal alignment 1.7·10⁻¹⁶ vs. 1.5·10⁻¹⁶). Part A reproduces it here.

**Strengths of the original.**
- The identity is proved, checked, and its limits are stated.
- Selection bias under the null is demonstrated.
- Validation uses independent data.
- Its audit note does not claim a reproduction it did not perform.

**Findings**
1. *Repetition within the series.* The residual-projection geometry was already the subject of MCI-003 (greedy = sorted projection) and MCI-004 (residual-driven selection). MCI-014 adds the null optimism and the validation step.
2. *Optimism not quantified analytically.* It equals $\mathbb E[\max\chi^2_1]/N$ (Part B).
3. *The planted-signal design is Cox's (1975) data-splitting problem.* The exact procedure he compared it with is the natural baseline and was not used.
4. *Effect size after selection.* Not reported; it is biased upward (Part C).

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes |
| Standard baseline | Exact max-statistic test on all data (Cox, 1975); analytic optimism |
| Misses and false discoveries | Detection-and-identification rate; null rate 5% |
| Uncertainty, seeds, saved figures | Yes; analytic curves alongside simulation |

**Limitations.**
- Orthonormal dictionary and white Gaussian noise of known variance.
- With correlated candidates the exact threshold must be simulated or bounded (e.g. Bonferroni).
- A single planted signal; equal split only (Cox also studied other split fractions).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Cox, D. R. (1975). A note on data-splitting for the evaluation of significance levels. *Biometrika, 62*(2), 441–444.
- Mallat, S. G., & Zhang, Z. (1993). Matching pursuits with time-frequency dictionaries. *IEEE Transactions on Signal Processing, 41*(12), 3397–3415. https://doi.org/10.1109/78.258082
- Ye, J. (1998). On measuring and correcting the effects of data mining and model selection. *Journal of the American Statistical Association, 93*(441), 120–131. https://doi.org/10.1080/01621459.1998.10474094

**MCI records.** Audit: `quarantine/MCI-014/AUDIT.md` · Decisions D-011, D-012.
"""),
]
