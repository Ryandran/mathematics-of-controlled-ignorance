from common import *

def cells(I):
    return [
identity("MCI-010", "Law Complexity and Chaotic Dynamics", "MCI-010_Law_Complexity_and_Chaotic_Dynamics.ipynb",
         "Is complex behaviour evidence of a complex law, and does it make the law harder to identify from data?",
         {"pillar": "I/II — What makes a law hard to recover from data",
          "provenance": "Stage 10 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

The Lorenz system (Lorenz, 1963) is the classic demonstration that a law with seven terms can generate behaviour that never repeats and amplifies tiny differences in initial conditions. MCI-010 uses it to argue that **complexity of behaviour is not complexity of law**. It recovers the seven terms from a ten-function polynomial dictionary by sequentially thresholded least squares, the SINDy algorithm of Brunton, Proctor and Kutz (2016). Then it studies how measurement noise degrades recovery. Both references are given in the original. The original also states that the oracle experiment shows numerical recovery within a dictionary that already contains the law, not free discovery.

Two results in the original deserve a closer look:
- Without any noise, the coefficient error is 0.036. That is 10¹² times the oracle error, and it hardly changes up to noise 0.01.
- The original says identification failure at an equilibrium is caused by poor excitation. If so, then *less* complex behaviour should make the same law *harder* to identify.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | At low noise the coefficient error is dominated by the truncation error of the central difference, not by noise. A fourth-order difference removes most of it. | Test |
| **H2** | Under noise, an integral formulation that avoids pointwise differentiation (Schaeffer & McCalla, 2017) recovers the correct terms more often than differencing. | Baseline test |
| **H3** | A law of the same complexity whose trajectory is *not* chaotic (Lorenz with ρ = 10, which settles to a fixed point) is *harder* to identify. Rich behaviour helps identification, because it excites the dictionary. | Main test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Model and dictionary
$\dot x = 10(y-x)$, $\dot y = x(\rho - z) - y$, $\dot z = xy - \tfrac83 z$, with $\rho = 28$ (chaotic) or $\rho = 10$ (two stable equilibria). The dictionary is $\Theta(u) = [1, x, y, z, x^2, xy, xz, y^2, yz, z^2]$, and the law has 7 non-zero coefficients out of 30 in both cases.

### 2.2 Error of the central difference
With step $h$, the central difference $\big(u(t+h) - u(t-h)\big)/(2h) = \dot u + \tfrac{h^2}{6}\dddot u + O(h^4)$. Independent noise $\sigma$ contributes variance $\sigma^2/(2h^2)$. The fourth-order formula $\big(-u_{+2} + 8u_{+1} - 8u_{-1} + u_{-2}\big)/(12h)$ has truncation error $O(h^4)$ and noise variance $\tfrac{130}{144}\,\sigma^2/h^2$, about 1.8 times larger. On the Lorenz attractor $\dddot u$ is of order $10^3$, so with $h = 0.01$ the truncation term is of order 0.02. That is comparable to the reported noise-free error. *(Established numerical analysis.)*

### 2.3 Integral (weak) formulation
Integrating the law over $[t_k, t_{k+w}]$ gives
$$u(t_{k+w}) - u(t_k) = \Big(\int_{t_k}^{t_{k+w}} \Theta(u(s))\,ds\Big)\,\Xi,$$
which needs no derivative. The integral (trapezoidal rule) averages noise instead of amplifying it (Schaeffer & McCalla, 2017). Noise still enters the integrated dictionary, which biases the estimate (errors in variables). We use $w = 10$ steps, the same threshold 0.1 and the same STLSQ algorithm.

### 2.4 Excitation
Least squares identifies $\Xi$ only if $\Theta$ evaluated along the data has full column rank and is well conditioned. On the attractor the trajectory visits a wide range of $(x, y, z)$. For $\rho = 10$, after a short transient it spirals into an equilibrium, where $\Theta$ approaches rank 1 (the original's counterexample in the limit). The *information* about the law is concentrated in the transient.

*Status: §2.1–2.4 established. H3 is a direct consequence of §2.4, tested here quantitatively.*
"""),
M("## 3. Conceptual illustration\nLeft: the same seven-term law with ρ = 28 (chaotic) and ρ = 10 (settles to a fixed point), first 20 s. Right: how much of the dictionary each trajectory excites, measured by the singular values of the normalised dictionary matrix."),
C(SETUP),
C(r'''
from scipy.integrate import solve_ivp
import scipy; print("SciPy", scipy.__version__)
def rhs_r(r): return lambda t, u: np.array([10*(u[1] - u[0]), u[0]*(r - u[2]) - u[1], u[0]*u[1] - 8*u[2]/3])
def sim(r, u0, tt): return solve_ivp(rhs_r(r), (tt[0], tt[-1]), u0, t_eval=tt, rtol=1e-10, atol=1e-12).y.T
def lib(U): x, y, z = U.T; return np.column_stack([np.ones(len(x)), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z])
def truth_r(r):
    T = np.zeros((10, 3)); T[1, 0] = -10; T[2, 0] = 10; T[1, 1] = r; T[2, 1] = -1; T[6, 1] = -1; T[5, 2] = 1; T[3, 2] = -8/3; return T
dt = .01; tt = np.arange(0, 20.01, dt); TRAJ = {28: sim(28, [1, 1, 1], tt), 10: sim(10, [1, 1, 1], tt)}
fig = plt.figure(figsize=(13, 4.2)); ax = fig.add_subplot(131, projection="3d"); ax.plot(*TRAJ[28].T, lw=.4); ax.set_title("ρ = 28 (chaotic)")
ax = fig.add_subplot(132, projection="3d"); ax.plot(*TRAJ[10].T, lw=.6, color="#DD8452"); ax.set_title("ρ = 10 (fixed point)")
ax = fig.add_subplot(133)
for r, c in [(28, "#4C72B0"), (10, "#DD8452")]:
    Th = lib(TRAJ[r]); Th = Th/np.linalg.norm(Th, axis=0); s = np.linalg.svd(Th, compute_uv=False); ax.semilogy(range(1, 11), s/s[0], "o-", color=c, label=f"ρ = {r}")
ax.set_xlabel("Singular value index"); ax.set_ylabel("Relative singular value"); ax.set_title("Dictionary excitation (normalised columns)"); ax.legend()
savefig("MCI-010_fig0_concept")
for r in [28, 10]: print(f"rho = {r}: trajectory SD per coordinate = {np.round(TRAJ[r].std(0), 3)}")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-010 experiment (H0)
Code copied from the original (seed 10): sensitivity to a 10⁻⁶ perturbation, the derivative oracle, 50 noise realizations at five levels with central differences, and the equilibrium counterexample.
"""),
C(r'''
rng = np.random.default_rng(10)
def rhs(t, u):
    x, y, z = u; return np.array([10*(y - x), x*(28 - z) - y, x*y - 8*z/3])
def simulate(u, t): return solve_ivp(rhs, (t[0], t[-1]), u, t_eval=t, rtol=1e-10, atol=1e-12).y.T
t = np.arange(0, 40.01, .01); X = simulate([1, 1, 1], t); Y = simulate([1.000001, 1, 1], t)
err = np.linalg.norm(X - Y, axis=1)
for threshold in [.01, 1, 10]:
    ix = np.flatnonzero(err >= threshold); print('first crossing', threshold, t[ix[0]] if len(ix) else None)
names = ['1', 'x', 'y', 'z', 'x²', 'xy', 'xz', 'y²', 'yz', 'z²']
def library(U):
    x, y, z = U.T; return np.column_stack([np.ones(len(x)), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z])
truth = np.zeros((10, 3)); truth[1, 0] = -10; truth[2, 0] = 10; truth[1, 1] = 28; truth[2, 1] = -1; truth[6, 1] = -1; truth[5, 2] = 1; truth[3, 2] = -8/3
assert np.max(np.abs(library(X)@truth - np.array([rhs(0, u) for u in X]))) < 1e-10
def stls(A, B, threshold=.1):
    W = np.linalg.lstsq(A, B, rcond=None)[0]
    for _ in range(10):
        for j in range(B.shape[1]):
            keep = np.abs(W[:, j]) >= threshold; W[:, j] = 0
            if keep.any(): W[keep, j] = np.linalg.lstsq(A[:, keep], B[:, j], rcond=None)[0]
    return W
W = stls(library(X[:2000]), np.array([rhs(0, u) for u in X[:2000]])); print('oracle max coefficient error', np.max(np.abs(W - truth))); print('oracle nonzero', np.count_nonzero(W))
assert np.allclose(W, truth, atol=1e-8)
levels = [0, .001, .01, .05, .1]; resultsA = []; testA = library(X[2001:]); testB = np.array([rhs(0, u) for u in X[2001:]])
for noise in levels:
    rows = []
    for _ in range(50):
        Z = X[:2001] + rng.normal(0, noise, (2001, 3)); D = (Z[2:] - Z[:-2])/.02
        w = stls(library(Z[1:-1]), D)
        rows.append([np.array_equal(w != 0, truth != 0), np.sqrt(np.mean((w - truth)**2)), np.mean((testA@w - testB)**2)])
    a = np.asarray(rows); resultsA.append(a.mean(0)); print(f'{noise:g}: support={a[:, 0].mean():.3f}, coefficient RMSE={a[:, 1].mean():.6g}, derivative MSE={a[:, 2].mean():.6g}')
RA = np.array(resultsA)
zero = np.zeros((100, 3)); A0 = library(zero); w0 = stls(A0, zero); print('library rank at equilibrium:', np.linalg.matrix_rank(A0)); print('recovered terms:', np.count_nonzero(w0))
'''),
M(r"""
### 4.2 Part B — differentiation error versus noise, and the integral formulation (H1, H2)
Seed 1010; 50 noise realizations per level; the training data are the first 20 s (2,001 samples) of the ρ = 28 trajectory from (1, 1, 1), as in the original. Three methods share the same dictionary, STLSQ and threshold 0.1:
- `central diff. (original)`;
- `4th-order diff.`;
- `integral (w = 10)`.

We report exact support recovery, the number of missed and spurious terms, and the coefficient RMSE. A small sensitivity check varies the integral window.
"""),
C(r'''
rng = np.random.default_rng(1010)
def fit_method(Z, m, w=10):
    if m == "central diff. (original)": return stls(lib(Z[1:-1]), (Z[2:] - Z[:-2])/(2*dt))
    if m == "4th-order diff.": return stls(lib(Z[2:-2]), (-Z[4:] + 8*Z[3:-1] - 8*Z[1:-3] + Z[:-4])/(12*dt))
    Th = lib(Z); c = np.vstack([np.zeros(10), np.cumsum((Th[1:] + Th[:-1])/2*dt, axis=0)])
    return stls(c[w:] - c[:-w], Z[w:] - Z[:-w])
METHODS = ["central diff. (original)", "4th-order diff.", "integral (w = 10)"]
def evaluate(r, levels, reps=50):
    X0, T = TRAJ[r], truth_r(r); out = []
    for s in levels:
        for _ in range(reps):
            Z = X0 + rng.normal(0, s, X0.shape)
            for m in METHODS:
                W = fit_method(Z, m)
                out.append(dict(rho=r, sigma=s, method=m, support=np.array_equal(W != 0, T != 0), missed=int(np.sum((W == 0) & (T != 0))),
                                spurious=int(np.sum((W != 0) & (T == 0))), rmse=np.sqrt(np.mean((W - T)**2))))
    return pd.DataFrame(out)
RB = evaluate(28, [0, .001, .01, .05, .1, .2, .5])
tabB = RB.groupby(["sigma", "method"]).agg(support_pct=("support", lambda v: 100*v.mean()), missed=("missed", "mean"), spurious=("spurious", "mean"), coef_RMSE=("rmse", "mean"))
print("Table B1 — ρ = 28 (chaotic), 50 realizations per level"); print(tabB.unstack("method").round(4).to_string())
sens = []
for wv in [5, 10, 20, 40]:
    for _ in range(50):
        Z = TRAJ[28] + rng.normal(0, .1, TRAJ[28].shape); W = fit_method(Z, "integral", w=wv); sens.append(dict(window=wv, support=np.array_equal(W != 0, truth_r(28) != 0), rmse=np.sqrt(np.mean((W - truth_r(28))**2))))
print("\nTable B2 — Integral window sensitivity, σ = 0.1"); print(pd.DataFrame(sens).groupby("window").agg(support_pct=("support", lambda v: 100*v.mean()), coef_RMSE=("rmse", "mean")).round(4).to_string())
'''),
M(r"""
### 4.3 Part C — same law complexity, simpler behaviour (H3)
The same experiment for ρ = 10. The law still has seven terms, but the trajectory from (1, 1, 1) spirals into a fixed point. The same noise levels apply in absolute terms. The trajectory standard deviations printed in §3 show how much signal each case contains; the ρ = 10 trajectory varies about seven times less. Equal absolute noise therefore means a lower signal-to-noise ratio, which confounds the comparison. Table C2 removes this confound by setting the noise to the same fraction of each trajectory's mean standard deviation.
"""),
C(r'''
RC = evaluate(10, [0, .001, .003, .01, .05, .1])
tabC = RC.groupby(["sigma", "method"]).agg(support_pct=("support", lambda v: 100*v.mean()), missed=("missed", "mean"), spurious=("spurious", "mean"), coef_RMSE=("rmse", "mean"))
print("Table C — ρ = 10 (fixed point), 50 realizations per level"); print(tabC.unstack("method").round(4).to_string())
sd = {r: TRAJ[r].std(0).mean() for r in [28, 10]}; print("\nMean trajectory SD:", {r: round(v, 3) for r, v in sd.items()})
print("Relative noise σ/SD at σ = 0.01: ρ=28 →", round(.01/sd[28], 5), "; ρ=10 →", round(.01/sd[10], 5))
rows = []
for rel in [.001, .003, .01, .02, .05]:
    for r in [28, 10]:
        for _ in range(50):
            Z = TRAJ[r] + rng.normal(0, rel*sd[r], TRAJ[r].shape)
            for m in METHODS: rows.append(dict(rel_noise=rel, rho=r, method=m, support=np.array_equal(fit_method(Z, m) != 0, truth_r(r) != 0)))
RC2 = pd.DataFrame(rows)
print("\nTable C2 — Equal RELATIVE noise (σ = rel × trajectory SD): exact support recovery (%)")
print((RC2.pivot_table(index=["rel_noise", "rho"], columns="method", values="support")[METHODS]*100).round(1).to_string())
'''),
M("## 5. Results tables\nTables A, B1–B2 and C are printed above. The summary compares exact support recovery for the two regimes."),
C(r'''
comp = pd.concat({"ρ = 28 (chaotic)": RB.groupby(["sigma", "method"]).support.mean().unstack()[METHODS]*100,
                  "ρ = 10 (fixed point)": RC.groupby(["sigma", "method"]).support.mean().unstack()[METHODS]*100})
print("Summary — exact support recovery (%)"); print(comp.round(1).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].semilogy(t, err); ax[0].set_xlabel("time"); ax[0].set_ylabel("distance"); ax[0].set_title("Separation from a 10⁻⁶ perturbation")
ax[1].plot(levels, RA[:, 0], marker="o"); ax[1].set_xlabel("noise σ"); ax[1].set_ylabel("exact support recovery"); ax[1].set_ylim(-.05, 1.05); ax[1].set_title("Support recovery (central diff.)")
ax[2].plot(levels, RA[:, 1], marker="o"); ax[2].set_xlabel("noise σ"); ax[2].set_ylabel("coefficient RMSE"); ax[2].set_title("Coefficient error (central diff.)")
fig.suptitle("Fig. 1 — MCI-010 as originally executed"); savefig("MCI-010_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Bias versus noise: three ways to handle derivatives (H1, H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
x_ = np.array([0, .001, .01, .05, .1, .2, .5]); xp = np.where(x_ == 0, 3e-4, x_)
for m in METHODS:
    g = RB[RB.method == m].groupby("sigma"); ax[0].plot(xp, g.support.mean().values*100, marker="o", label=m); ax[1].plot(xp, g.rmse.mean().values, marker="o", label=m)
for a in ax: a.set_xscale("log"); a.set_xlabel("noise σ (σ = 0 plotted at 3·10⁻⁴)")
ax[0].set_ylabel("exact support recovery (%)"); ax[1].set_ylabel("coefficient RMSE"); ax[1].set_yscale("log"); ax[0].legend(fontsize=8)
fig.suptitle("Fig. 2 — ρ = 28, 50 realizations per point"); savefig("MCI-010_fig2_methods")
'''),
interp("F2", I),
M("### Figure 3 — Chaotic versus fixed-point behaviour, same law complexity (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a, (r, D) in zip(ax, [(28, RB), (10, RC)]):
    lv = sorted(D.sigma.unique()); xp = [max(v, 3e-4) for v in lv]
    for m in METHODS: a.plot(xp, D[D.method == m].groupby("sigma").support.mean().values*100, marker="o", label=m)
    a.set_xscale("log"); a.set_xlabel("noise σ (σ = 0 at 3·10⁻⁴)"); a.set_title(f"ρ = {r} ({'chaotic' if r == 28 else 'fixed point'})")
ax[0].set_ylabel("exact support recovery (%)"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — Same seven-term law, different behaviour"); savefig("MCI-010_fig3_excitation")
'''),
interp("F3", I),
M("## 7. Counterexamples\n**7.1** The original's equilibrium: data at a fixed point identify nothing (dictionary rank 1). **7.2** Its noisy generalisation: a trajectory that *approaches* a fixed point identifies the law only from its transient (Part C). **7.3** Below: the transient alone, i.e. the ρ = 10 data restricted to the first 2 s versus the last 18 s, without noise and at σ = 0.01."),
C(r'''
T10 = truth_r(10); rows = []
for seg, sl in [("first 2 s", slice(0, 201)), ("last 18 s", slice(201, None))]:
    for s in [0, .01]:
        sup = [np.array_equal(fit_method(TRAJ[10][sl] + rng.normal(0, s, TRAJ[10][sl].shape), "integral (w = 10)") != 0, T10 != 0) for _ in range(50)]
        rows.append(dict(segment=seg, sigma=s, support_pct=100*np.mean(sup), coordinate_SD=TRAJ[10][sl].std(0).mean().round(3)))
print("ρ = 10, integral formulation, 50 realizations"); print(pd.DataFrame(rows).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly. The exceptions are the version line and the oracle's machine-precision error (8.9·10⁻¹⁵ vs. 1.2·10⁻¹⁴). Part A reproduces it here.

**Strengths of the original.**
- It cites the correct sources (Lorenz, 1963; Brunton et al., 2016).
- It distinguishes the oracle from data-driven recovery.
- It states the noise amplification of differencing and the scale sensitivity of the threshold.
- Its equilibrium counterexample is well chosen.

**Findings**
1. *The experiment is SINDy's flagship example.* Brunton et al. (2016) recovered the Lorenz system with the same dictionary and algorithm, so the main result is a reproduction of established work. The original says as much ("no claim of novelty").
2. *Low-noise error is truncation bias, unremarked.* The noise-free coefficient RMSE (0.036) comes from the central difference, not from noise (§2.2, H1).
3. *No noise-robust baseline.* The integral formulation (Schaeffer & McCalla, 2017) is the standard remedy for derivative noise.
4. *The excitation argument was not tested beyond the trivial equilibrium.* Part C tests it.
5. *Carried-over audit claim.* "Eksekusi ulang MCI-009 berhasil. Output stream identik: True" appears without code (fourth consecutive notebook).
6. *Language.* The original is in Indonesian. The project's rule is English for publication material; this research notebook is in English.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes; true coefficients used only for scoring |
| Standard baseline | 4th-order differences; integral formulation (Schaeffer & McCalla, 2017) |
| Misses and false discoveries | Missed and spurious term counts |
| Truth outside the dictionary | Not tested (dictionary contains the law) |
| Uncertainty, seeds, saved figures | Yes |

**Limitations.**
- One trajectory per regime and a fixed threshold of 0.1 (scale-dependent).
- A fixed integral window, with a small sensitivity check.
- Smoothing-based derivatives (e.g. Savitzky–Golay, total variation) and weak forms with general test functions were not tested.
- ρ = 10 differs from ρ = 28 by one coefficient value. The number of terms is the same, but the laws are not identical.
- Training and test data come from the same trajectory.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *Proceedings of the National Academy of Sciences, 113*(15), 3932–3937. https://doi.org/10.1073/pnas.1517384113
- Lorenz, E. N. (1963). Deterministic nonperiodic flow. *Journal of the Atmospheric Sciences, 20*(2), 130–141.
- Schaeffer, H., & McCalla, S. G. (2017). Sparse model selection via integral terms. *Physical Review E, 96*(2), 023302. https://doi.org/10.1103/PhysRevE.96.023302

**MCI records.** Audit: `quarantine/MCI-010/AUDIT.md` · Decision D-011.
"""),
]
