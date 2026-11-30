from common import *

def cells(I):
    return [
identity("MCI-017", "Collective Blindness", "MCI-017_Collective_Blindness.ipynb",
         "Do complementary measurement operators always reduce collective blind spots better than redundant ones?",
         {"pillar": "I/II — Structural blind spots of a set of observers, and how to design around them",
          "provenance": "Stage 17 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-016 showed that observers who share noise or bias cannot average away their common ignorance. MCI-017 turns to a structural version. Each observer measures $y_i = A_i h + \varepsilon_i$. A mechanism $h$ in the common null space $\bigcap_i \ker A_i$ is invisible to all of them, whatever the noise. The original proves this, computes the information matrix $G = \sum_i A_i^\top A_i$, and compares three designs with four unit-norm measurements each:
- **redundant:** four times the same axis;
- **complementary:** the four coordinate axes;
- **near-collinear:** nearly the same axis.

It uses one fixed omnibus test, $\|y\|^2/\sigma^2 > \chi^2_{4,0.95}$. Complementary measurement detects a random direction in 91% of trials, against 61% for the other two, and is E-optimal (largest $\lambda_{\min}(G)$). The original labels this as standard optimal-design theory (E-optimality; Pukelsheim, 2006).

Two choices in the comparison favour the complementary design. First, a single omnibus test with 4 degrees of freedom is used for every design, although the redundant design has only one informative direction. Second, only one signal strength is examined.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | With unit-norm measurements, every design gives the same *average* signal energy for a random direction. Differences in average detection come only from how that energy is spread over directions. | Analytic |
| **H2** | With a test matched to the design (likelihood-ratio test on the measured subspace), the redundant design detects random-direction mechanisms *more often* than the complementary design at low signal-to-noise ratio. The complementary design wins only above a crossover. | Main test |
| **H3** | When prior knowledge makes some directions more likely, the best sensor subset depends on that prior and on the signal strength. The E-optimal (worst-case) choice can then be clearly suboptimal on average. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Blindness and information (established)
$\ker A = \bigcap_i \ker A_i$ and $h^\top G h = \sum_i \|A_i h\|^2$. E-optimal design maximises $\lambda_{\min}(G)$: the worst-case signal energy over unit directions.

### 2.2 Equal average energy
For $h$ uniform on the unit sphere in $\mathbb R^d$, $\mathbb E[hh^\top] = I/d$, so
$$\mathbb E\|Ah\|^2 = \operatorname{tr}(G)/d .$$
With $n$ unit-norm rows, $\operatorname{tr}(G) = n$. Every such design therefore delivers the **same** mean energy, here 4/4 = 1, to a random direction. They differ only in how it is distributed: constant for the orthonormal design, $4h_1^2$ for the redundant one.

### 2.3 Matched test and the role of signal strength
For known $A$ and unknown $h$, the likelihood-ratio test uses $\|P_A y\|^2/\sigma^2 \sim \chi^2_r(\lambda)$ with $r = \operatorname{rank}(A)$ and $\lambda = a^2\|Ah\|^2/\sigma^2$ for a mechanism of amplitude $a$. The original's omnibus test spends 4 degrees of freedom even where $r = 1$.

Average detection is $\mathbb E_h[\beta_r(\lambda(h))]$, where $\beta_r$ is the power function of the χ² test. Since the mean of λ is equal across designs (§2.2), the sign of the difference depends on the curvature of $\beta_r$:
- **convex at low λ:** concentrating energy helps, so the redundant design wins;
- **concave at high λ:** spreading energy helps, so the complementary design wins.

Detection-optimal design therefore depends on the signal-to-noise ratio, not only on $G$.

*Status: §2.1 established; §2.2 elementary (derived here); §2.3 standard power analysis, evaluated numerically below.*
"""),
M("## 3. Conceptual illustration\nLeft: energy received from a random unit direction, $\\|Ah\\|^2$, for the three designs (same mean, different spread). Right: power functions of χ² tests with 1 and 4 degrees of freedom, showing the convex and concave regimes."),
C(SETUP),
C(r'''
from scipy.stats import chi2, ncx2
from itertools import combinations
import scipy; print("SciPy", scipy.__version__)
I4 = np.eye(4)
DES = {'Redundant': np.repeat(I4[[0]], 4, axis=0), 'Complementary': I4.copy(), 'Near-collinear': np.array([[1, 0, 0, 0], [1, .05, 0, 0], [1, 0, .05, 0], [1, 0, 0, .05]])}
DES = {k: a/np.linalg.norm(a, axis=1, keepdims=True) for k, a in DES.items()}
COL = {'Redundant': "#C44E52", 'Complementary': "#4C72B0", 'Near-collinear': "#DD8452"}
rng0 = np.random.default_rng(0); H = rng0.normal(size=(20000, 4)); H /= np.linalg.norm(H, axis=1, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for k, A in DES.items():
    e = np.sum((H@A.T)**2, 1); ax[0].hist(e, bins=np.linspace(0, 4.0001, 61), density=True, histtype="step", lw=1.6, color=COL[k], label=f"{k} (mean {e.mean():.3f})")
ax[0].set_xlabel("energy ‖Ah‖² for a random unit h"); ax[0].set_ylabel("density"); ax[0].set_yscale("log"); ax[0].legend(fontsize=8); ax[0].set_title("Same mean energy, different spread")
lam = np.linspace(0, 40, 400)
for r, ls in [(1, "-"), (4, "--")]: ax[1].plot(lam, ncx2.sf(chi2.ppf(.95, r), r, lam), ls, color="k", label=f"χ² test, {r} df")
ax[1].set_xlabel("non-centrality λ"); ax[1].set_ylabel("power"); ax[1].legend(fontsize=8); ax[1].set_title("Convex at small λ, concave at large λ")
savefig("MCI-017_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-017 experiment (H0)
Code copied from the original (seed 17): eigenvalues of the three designs, the omnibus-test Monte Carlo (20,000 trials) for the null, the weakest direction and a random direction, and the exhaustive selection of 4 sensors from a pool of 8.
"""),
C(r'''
rng = np.random.default_rng(17); Aset = DES
for k, a in Aset.items():
    g = a.T@a; eig = np.linalg.eigvalsh(g); rank = np.linalg.matrix_rank(a); assert np.sum(eig > 1e-10) == rank
    print(k, 'rank', rank, 'blind dimension', 4 - rank, 'eigenvalues', np.round(eig, 6))
N = 20000; sigma = .25; threshold = chi2.ppf(.95, 4)
noise = rng.normal(0, sigma, (N, 4)); h = rng.normal(size=(N, 4)); h /= np.linalg.norm(h, axis=1, keepdims=True); resultsA = []
for name, a in Aset.items():
    _, v = np.linalg.eigh(a.T@a); worst = v[:, 0]
    rates = [np.mean(np.sum(y*y, axis=1)/sigma**2 > threshold) for y in [noise, noise + a@worst, noise + h@a.T]]
    resultsA.append(rates); print(name, 'null, worst, random:', np.round(rates, 5))
pool = np.vstack([np.repeat(I4[[0]], 4, axis=0), I4]); subsets = list(combinations(range(8), 4))
values = np.array([np.linalg.eigvalsh(pool[list(s)].T@pool[list(s)])[0] for s in subsets])
best = subsets[int(np.argmax(values))]; print('Subsets', len(subsets), 'full rank', int(np.sum(values > 1e-10)), 'best', best, 'max lambda_min', values.max(), 'mean random lambda_min', values.mean())
'''),
M(r"""
### 4.2 Part B — average detection versus signal strength, with matched tests (H1, H2)
For amplitudes $a$ from 0.05 to 1.5 (σ = 0.25), average detection of a random unit direction is computed for each design:
- with the original omnibus χ²₄ test;
- with the matched test (χ² on the measured subspace, df = rank).

The average is exact given λ(h), using the non-central χ² survival function over 20,000 random directions. A Monte Carlo check with simulated noise (seed 1717, 20,000 trials) is made at four amplitudes.
"""),
C(r'''
def proj_rank(A):
    U, s, _ = np.linalg.svd(A, full_matrices=False); r = int(np.sum(s > 1e-8*s[0])); return U[:, :r], r
amps = np.r_[np.linspace(.05, 1.5, 59)]; rows = []
for k, A in DES.items():
    U, r = proj_rank(A); e = np.sum((H@A.T)**2, 1)
    for a in amps:
        lam_ = a*a*e/sigma**2
        rows.append(dict(design=k, amplitude=a, omnibus=ncx2.sf(chi2.ppf(.95, 4), 4, lam_).mean(), matched=ncx2.sf(chi2.ppf(.95, r), r, lam_).mean(), rank=r, mean_energy=e.mean()))
PB = pd.DataFrame(rows)
print("Mean energy E‖Ah‖² over random directions:", PB.groupby("design").mean_energy.first().round(4).to_dict())
sel = PB[PB.amplitude.round(3).isin([.1, .2, .3, .4, .5, .6, .75, 1.0, 1.5])]
print("\nTable B1 — Average detection of a random direction (matched test)"); print(sel.pivot(index="amplitude", columns="design", values="matched").round(4).to_string())
print("\nTable B2 — Same, original omnibus χ²₄ test"); print(sel.pivot(index="amplitude", columns="design", values="omnibus").round(4).to_string())
d = PB.pivot(index="amplitude", columns="design", values="matched"); diff = d["Redundant"] - d["Complementary"]
cross = float(amps[np.where(np.diff(np.sign(diff.values)) != 0)[0][0] + 1]); print(f"\nCrossover (matched tests): redundant better below a ≈ {cross:.3f}, complementary better above")
rng = np.random.default_rng(1717); rows = []
for a in [.2, .4, .75, 1.0]:
    hh = rng.normal(size=(20000, 4)); hh /= np.linalg.norm(hh, axis=1, keepdims=True); nz = rng.normal(0, sigma, (20000, 4))
    for k, A in DES.items():
        U, r = proj_rank(A); y = a*hh@A.T + nz; stat = np.sum((y@U)**2, 1)/sigma**2
        rows.append(dict(amplitude=a, design=k, simulated=np.mean(stat > chi2.ppf(.95, r)), analytic=float(PB[(PB.design == k) & np.isclose(PB.amplitude, a)].matched.iloc[0]) if np.isclose(amps, a).any() else np.nan))
MC = pd.DataFrame(rows); print("\nMonte Carlo check (matched test)"); print(MC.round(4).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — the best sensor subset depends on the prior and the signal strength (H3)
The original's pool: four copies of axis 1, plus the four coordinate axes; all 70 subsets of four. The mechanism lies on axis 1 with probability p, and in a uniformly random direction otherwise. For each subset, average detection with its matched test is computed exactly over 20,000 random directions, for p ∈ {0, 0.5, 0.9} and a ∈ {0.3, 0.5, 1.0}. We report the best subset (as its number of axis-1 rows and its rank) and the E-optimal subset's shortfall.
"""),
C(r'''
def avg_detect(A, a, p):
    U, r = proj_rank(A); c = chi2.ppf(.95, r)
    e_rand = np.sum((H@A.T)**2, 1); e_ax = np.sum((I4[0]@A.T)**2)
    return p*ncx2.sf(c, r, a*a*e_ax/sigma**2) + (1 - p)*ncx2.sf(c, r, a*a*e_rand/sigma**2).mean()
eopt = subsets[int(np.argmax(values))]; rows = []
for p in [0, .5, .9]:
    for a in [.3, .5, 1.0]:
        det = np.array([avg_detect(pool[list(s)], a, p) for s in subsets]); b = subsets[int(np.argmax(det))]; Ab = pool[list(b)]
        n_ax1 = int(np.sum(np.isclose(np.abs(Ab@I4[0]), 1))); rows.append(dict(p_axis1=p, amplitude=a, best_detection=det.max(), best_axis1_rows=n_ax1, best_rank=proj_rank(Ab)[1],
                                                                                 E_optimal_detection=det[subsets.index(eopt)], shortfall=det.max() - det[subsets.index(eopt)]))
RC = pd.DataFrame(rows); print("Table C — Best subset by average detection versus the E-optimal subset (0, 5, 6, 7)"); print(RC.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A, B1–B2 and C are printed above. Summary: average detection at a = 0.4 and a = 1.0 with matched tests."),
C(r'''
print(PB[np.isclose(PB.amplitude, .4) | np.isclose(PB.amplitude, 1.0)].pivot(index="amplitude", columns="design", values="matched").round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for k, A in DES.items(): ax[0].plot(np.arange(1, 5), np.linalg.eigvalsh(A.T@A), marker="o", color=COL[k], label=k)
ax[0].set_yscale("symlog", linthresh=1e-3); ax[0].set_xlabel("eigenvalue index (ascending)"); ax[0].set_ylabel("information eigenvalue"); ax[0].legend(fontsize=8); ax[0].set_title("Information matrix spectra")
x_ = np.arange(3)
for j, k in enumerate(DES): ax[1].bar(x_ + (j - 1)*.25, resultsA[j], .25, color=COL[k], label=k)
ax[1].set_xticks(x_, ["null", "weakest direction", "random direction"]); ax[1].set_ylabel("rejection probability"); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=8); ax[1].set_title("Omnibus χ²₄ test, a = 1")
fig.suptitle("Fig. 1 — MCI-017 as originally executed"); savefig("MCI-017_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Who detects more depends on signal strength and on the test (H1, H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, col_, t_ in [(ax[0], "omnibus", "Original omnibus χ²₄ test"), (ax[1], "matched", "Matched test (df = rank)")]:
    for k in DES: g = PB[PB.design == k]; a_.plot(g.amplitude, g[col_], color=COL[k], label=k)
    a_.set_xlabel("mechanism amplitude a (σ = 0.25)"); a_.set_title(t_)
ax[1].axvline(cross, color="grey", ls=":"); ax[1].text(cross + .02, .1, f"crossover\na ≈ {cross:.2f}", fontsize=8)
for k in DES:
    m_ = MC[MC.design == k]; ax[1].scatter(m_.amplitude, m_.simulated, color=COL[k], s=18, zorder=5)
ax[0].set_ylabel("average detection, random direction"); ax[0].legend(fontsize=8)
fig.suptitle("Fig. 2 — Equal budgets and equal mean energy (dots: Monte Carlo)"); savefig("MCI-017_fig2_crossover")
'''),
interp("F2", I),
M("### Figure 3 — Best design depends on what is expected (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for p, mk in [(0, "o"), (.5, "s"), (.9, "^")]:
    g = RC[RC.p_axis1 == p]; ax[0].plot(g.amplitude, g.best_detection, marker=mk, label=f"best subset, p = {p}"); ax[0].plot(g.amplitude, g.E_optimal_detection, marker=mk, ls="--", color=ax[0].lines[-1].get_color(), label=f"E-optimal, p = {p}")
    ax[1].plot(g.amplitude, g.best_axis1_rows, marker=mk, label=f"p = {p}")
ax[0].set_xlabel("amplitude a"); ax[0].set_ylabel("average detection"); ax[0].legend(fontsize=7); ax[0].set_title("Best subset vs E-optimal subset")
ax[1].set_xlabel("amplitude a"); ax[1].set_ylabel("axis-1 rows in best subset"); ax[1].set_yticks([1, 2, 3, 4]); ax[1].legend(fontsize=8); ax[1].set_title("Composition of the best subset")
fig.suptitle("Fig. 3 — 70 subsets of 4 sensors from the original pool (dashed E-optimal curves coincide: its detection does not depend on p)"); savefig("MCI-017_fig3_prior")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's: a direction in the common null space gives identical observations whatever its size. Added here: below the crossover, the 'blind' redundant design detects random mechanisms *more* often than the full-rank complementary design, because its single informative direction collects all the energy that happens to fall on it."),
C(r'''
print(PB[np.isclose(PB.amplitude, .3)][["design", "rank", "omnibus", "matched"]].round(4).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Correct null-space and information-matrix derivations.
- It distinguishes structural identifiability from detection at finite noise.
- It concedes that the pool favours complementary designs and that the result is standard E-optimality.

**Findings**
1. *One test for all designs.* The omnibus χ²₄ test wastes three degrees of freedom on the rank-1 redundant design.
2. *One signal strength.* With equal mean energy (§2.2), the ranking reverses below a crossover (Part B).
3. *Worst-case criterion.* E-optimality guards the weakest direction. When prior knowledge favours some directions, it can lose on average (Part C).
4. *Text-only audit claim* ("MCI-016: executed successfully; exact stream match: True"). It has been replaced in the vault copy by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Yes |
| Standard baseline | Matched likelihood-ratio test; Bayes-average design over the pool |
| Truth outside the model | Not tested (deferred to MCI-018) |
| Misses and false discoveries | Detection averaged over directions; null rate 5% by construction |
| Uncertainty, seeds, saved figures | Yes; analytic averages with Monte Carlo check |

**Limitations.**
- Known operators and σ; Gaussian independent noise; dimension 4.
- Unit-norm rows as the budget constraint.
- A two-component prior (one axis or isotropic).
- Detection only; estimation accuracy is not studied.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Pukelsheim, F. (2006). *Optimal design of experiments* (Classics in Applied Mathematics, Vol. 50). SIAM. https://doi.org/10.1137/1.9780898719109

**MCI records.** Audit: `quarantine/MCI-017/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-016.
"""),
]
