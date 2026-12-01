from common import *

def cells(I):
    return [
identity("MCI-043", "Deterministic Certification and Covering Geometry", "MCI-043_Deterministic_Certification_and_Covering_Geometry.ipynb",
         "How does the deterministic amplitude certificate scale with dimension, and which designs and structural assumptions keep it informative?",
         {"pillar": "I — Quantifying ignorance (covering geometry of certificates)",
          "provenance": "Stage 43 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-043 extends the Lipschitz certificate $\|h\|_\infty \le \epsilon + L\rho$ (MCI-042) to $[0,1]^d$ with the Euclidean metric.

**Results in the original.**
1. **Covering scaling.** A volume argument gives $n\,v_d\,\rho^d \ge 1$, and a midpoint grid gives $\rho = \sqrt d/(2m)$. Certifying a bound of 0.12 needs at least 10, 128, 1910, … points and 6.3·10⁹ at d = 8, against 10, 225, 5832, … for grids.
2. **Certified brackets.** For non-grid designs a probe lattice gives $r_P \le \rho \le r_P + \eta$.
   - IID designs at n = 64 never certify 0.35.
   - Jittered designs certify it 92% of the time.
   - The grid certifies 0.197.
3. **Intrinsic dimension.** If $h$ depends only on $(x_1, x_2)$, a 2-D grid certifies 0.197 in $[0,1]^6$. The full-space minimax lower bound at n = 64 is 0.78. The counterexample $2|x_3 - 1/2|$ shows that the reduced certificate is invalid without the structural assumption.

**Open points.**
- Does the probe bracket actually contain the exact fill distance?
- Is there a *valid* middle ground between full-dimensional and slice designs?
- How do common space-filling designs (Sobol, Halton, Latin hypercube) compare?

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Exact fill distance in 2-D.* Computed from Voronoi vertices and boundary bisector points, it always lies inside the original's probe bracket $[r_P, r_P + \eta]$. The bracket's upper end overstates ρ by only a few per cent. | Test |
| **H2** | *Anisotropic regularity.* With coordinate-wise derivative bounds $|\partial_j h| \le L_j$, an optimised product grid gives a *valid* certificate in $[0,1]^6$ close to the 2-D design when the inactive $L_j$ are small. The slice design is the special case with one level per inactive coordinate, and it stays valid only by paying $L_j/2$ per inactive coordinate. | Test |
| **H3** | *Design families.* At equal n = 64 in 2-D, designs built for discrepancy (scrambled Sobol, Halton) or for 1-D projections (Latin hypercube) have markedly larger fill distance than the grid and the jittered grid. Low discrepancy is not covering. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
- *Sharpness:* $\|h\|_\infty \le \epsilon + L\rho(S)$, attained by $\epsilon + L\,d(x,S)$.
- *Volume bound:* $n\,v_d\,\rho^d \ge 1$ with $v_d = \pi^{d/2}/\Gamma(1 + d/2)$. The balls must cover the unit cube, which has volume 1.
- *Grid:* the midpoint grid with $m^d$ points has $\rho = \sqrt d/(2m)$.
- *Bracket:* for a probe lattice of spacing 1/100, every point of the square is within $\eta = \sqrt2/200$ of a probe. Since $d(\cdot, S)$ is 1-Lipschitz, $r_P \le \rho \le r_P + \eta$.

### 2.2 Exact fill distance in the square (H1)
On each Voronoi cell intersected with the square, $d(x,S)$ is the distance to one site. This is a convex function, so its maximum over the polygon is attained at a vertex. The vertices are:
- Voronoi vertices inside the square;
- points on the boundary equidistant from two sites (bisector crossings);
- the corners.

Taking the maximum of $d(\cdot, S)$ over a candidate superset of these points gives ρ exactly, up to floating point.

### 2.3 Anisotropic regularity (H2)
If $|\partial_j h| \le L_j$, then $|h(x) - h(y)| \le \sum_j L_j|x_j - y_j|$, i.e. h is 1-Lipschitz in the weighted ℓ¹ metric. For a product midpoint grid with $m_j$ levels in coordinate j:
$$\rho_w = \sum_j \frac{L_j}{2m_j}, \qquad U = \epsilon + \sum_j \frac{L_j}{2m_j} .$$
- The bound is exact: the corner of a grid cell attains it.
- Minimise U subject to $\prod_j m_j \le n$ over integers (exact enumeration below).
- **Slice design:** $m_j = 1$ for the inactive coordinates. It is valid in this class with a penalty $L_j/2$ per inactive coordinate. If $L_j = 0$ (exact intrinsic dimension), the penalty vanishes and the original reduced certificate is recovered.

### 2.4 Design families (H3)
Compared at equal n with the exact ρ of §2.2: midpoint grid, jittered grid, IID, scrambled Sobol (Owen scrambling), scrambled Halton, Latin hypercube, and greedy farthest-point selection from a 201 × 201 candidate lattice (Gonzalez' 2-approximation).

*Status: §2.1 established; §2.2 standard computational geometry; §2.3 elementary, derived here; §2.4 standard design families.*
"""),
M("## 3. Conceptual illustration\nLeft: exact fill distance of an IID design — the Voronoi diagram, the candidate points and the largest empty disc. Right: weighted-ℓ¹ grid allocation when one coordinate matters more than the other."),
C(SETUP),
C(r'''
import scipy, json, itertools, math
from scipy.special import gamma
from scipy.spatial import cKDTree, Voronoi
from scipy.stats import qmc
print("SciPy", scipy.__version__)
def exact_fill_2d(S):
    """Exact fill distance of S in the unit square: max of d(., S) over Voronoi vertices, boundary bisector points and corners."""
    S = np.asarray(S, float); cand = [np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)]
    vv = Voronoi(S).vertices; cand.append(vv[(vv >= 0).all(1) & (vv <= 1).all(1)])
    i_, j_ = np.triu_indices(len(S), 1); a, b = S[i_], S[j_]; num = (b**2).sum(1) - (a**2).sum(1)
    for ax_ in (0, 1):
        oth = 1 - ax_; den = 2*(b[:, ax_] - a[:, ax_])
        for c0 in (0., 1.):
            with np.errstate(divide="ignore", invalid="ignore"): t = (num - 2*c0*(b[:, oth] - a[:, oth]))/den
            t = t[np.isfinite(t) & (t >= 0) & (t <= 1)]; P = np.zeros((len(t), 2)); P[:, ax_] = t; P[:, oth] = c0; cand.append(P)
    C_ = np.vstack(cand); d_, _ = cKDTree(S).query(C_); k = d_.argmax(); return float(d_[k]), C_[k]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6)); rng0 = np.random.default_rng(7); S0 = rng0.random((20, 2)); r0, c0 = exact_fill_2d(S0)
from scipy.spatial import voronoi_plot_2d
voronoi_plot_2d(Voronoi(S0), ax=ax[0], show_vertices=False, line_colors="#999999", point_size=6); ax[0].add_patch(plt.Circle(c0, r0, color="#C44E52", alpha=.25)); ax[0].plot(*c0, "r*", ms=12)
ax[0].set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=f"Exact fill distance ρ = {r0:.3f} (largest empty disc)")
g1, g2 = 8, 2; P_ = np.array([[(i + .5)/g1, (j + .5)/g2] for i in range(g1) for j in range(g2)]); ax[1].plot(*P_.T, "o", color="#55A868")
ax[1].set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="x₁ (L₁ = 2)", ylabel="x₂ (L₂ = 0.5)", title="16 points: 8 × 2 grid for weighted regularity"); savefig("MCI-043_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-043 experiment (H0)
Code copied from the original (seed 43), with plot commands moved to Figure 1.
"""),
C(r'''
L, eps, target = 2., .02, .12
r=(target-eps)/L
for d in [1,2,3,4,6,8]:
    v=np.pi**(d/2)/gamma(1+d/2)
    lower=int(np.ceil(1/(v*r**d)))
    m=int(np.ceil(np.sqrt(d)/(2*r)))
    print(d,lower,m,m**d,eps+L*np.sqrt(d)/(2*m))
rng=np.random.default_rng(43)
m=8; n=m*m; trials=300
centers=np.stack(np.meshgrid((np.arange(m)+.5)/m,(np.arange(m)+.5)/m),axis=-1).reshape(-1,2)
probes=np.stack(np.meshgrid(np.linspace(0,1,101),np.linspace(0,1,101)),axis=-1).reshape(-1,2)
eta=np.sqrt(2)/200
results={}; designsA={}
for name in ['IID','Jittered']:
    vals=[]; designsA[name]=[]
    for _ in range(trials):
        S=rng.random((n,2)) if name=='IID' else centers+rng.uniform(-.5/m,.5/m,(n,2))
        designsA[name].append(S); vals.append(cKDTree(S).query(probes)[0].max())
    results[name]=np.array(vals)
exact=np.sqrt(2)/(2*m)
print('grid exact radius',exact,'probe bracket',cKDTree(centers).query(probes)[0].max(),cKDTree(centers).query(probes)[0].max()+eta)
for name,vals in results.items():
    print(name,'median lower/upper',np.median(vals),np.median(vals+eta),'p95 upper',np.quantile(vals+eta,.95),'certified U<=0.35 fraction',np.mean(eps+L*(vals+eta)<=.35))
print('grid exact U',eps+L*exact)
S6=np.column_stack([centers,np.full((64,4),.5)])
h=lambda X: 2*np.abs(X[:,2]-.5)
v6=np.pi**3/gamma(4)
Uactive=eps+L*exact
Ufull_lower=eps+L*(64*v6)**(-1/6)
print('active U',Uactive,'full minimax lower',Ufull_lower,'hidden residual max',h(S6).max(),'hidden max',h(np.zeros((1,6)))[0])
'''),
M(r"""
### 4.2 Part B — exact fill distance vs the probe bracket (H1)
For the 600 designs generated in Part A (the same arrays): the exact ρ (§2.2), the probe value $r_P$ and the containment check $r_P \le \rho \le r_P + \eta$. Reported:
- the number of violations (must be 0);
- the relative overstatement of the bracket's upper end;
- the certified fractions recomputed with the exact ρ.

A brute-force check on 1001 × 1001 probes for 5 designs confirms the exact routine from below.
"""),
C(r'''
rowsB = []
for name in ["IID", "Jittered"]:
    for S_, rp in zip(designsA[name], results[name]):
        ex = exact_fill_2d(S_)[0]; rowsB.append(dict(design=name, r_probe=rp, exact=ex, upper=rp + eta, inside=(rp <= ex + 1e-12) and (ex <= rp + eta + 1e-12)))
TB = pd.DataFrame(rowsB); TB["overstatement_pct"] = 100*(TB.upper - TB.exact)/TB.exact
summB = TB.groupby("design").agg(violations=("inside", lambda v: int((~v).sum())), exact_median=("exact", "median"), upper_median=("upper", "median"),
                                 overstatement_median_pct=("overstatement_pct", "median"), overstatement_max_pct=("overstatement_pct", "max"),
                                 certified_035_bracket=("upper", lambda v: float(np.mean(eps + L*v <= .35))), certified_035_exact=("exact", lambda v: float(np.mean(eps + L*v <= .35))))
print("Table B — probe bracket vs exact fill distance (n = 64, 300 designs each)"); print(summB.round(4).to_string())
fine = np.stack(np.meshgrid(np.linspace(0, 1, 1001), np.linspace(0, 1, 1001)), -1).reshape(-1, 2)
for S_ in designsA["IID"][:5]: print("brute-force 1001² probe max", round(cKDTree(S_).query(fine)[0].max(), 6), "<= exact", round(exact_fill_2d(S_)[0], 6))
print("grid: exact routine", round(exact_fill_2d(centers)[0], 12), "vs formula", round(exact, 12))
'''),
M(r"""
### 4.3 Part C — anisotropic regularity in [0,1]⁶ (H2)
Exact. $L = (2, 2, \lambda, \lambda, \lambda, \lambda)$ with $\lambda \in \{0, 0.02, 0.05, 0.1, 0.25, 0.5, 2\}$; ε = 0.02; budgets n ∈ {64, 729, 4096}. Designs:
1. **optimised product grid** — exact enumeration of all integer level vectors with $\prod m_j \le n$ (non-increasing within the two groups of equal $L_j$, which loses no generality);
2. **slice** — the 2-D grid in $(x_1, x_2)$ with inactive coordinates at 1/2;
3. **isotropic grid** — the same $m$ in every coordinate.

All bounds are exact and valid for the weighted-ℓ¹ class. The counterexample $2|x_3 - 1/2|$ has $L_3 = 2$, so it lies in the class only for λ = 2.
"""),
C(r'''
def tuples_desc(k, budget, cap):
    """All non-increasing k-tuples of positive integers <= cap with product <= budget."""
    if k == 0: yield (); return
    for c in range(min(cap, budget), 0, -1):
        for t in tuples_desc(k - 1, budget//c, c): yield (c,) + t
def best_grid(Lv, n_):
    """Exact minimum of sum L_j/(2 m_j) s.t. prod m_j <= n_ (L_1 = L_2 and L_3..L_6 equal, so non-increasing orderings within each group suffice)."""
    best = (np.inf, None)
    for act in tuples_desc(2, n_, n_):
        rest = n_//(act[0]*act[1])
        for ina in tuples_desc(4, rest, rest):
            v = sum(Lv[j]/(2*c) for j, c in enumerate(act + ina))
            if v < best[0]: best = (v, act + ina)
    return best
rowsC = []
for n_ in [64, 729, 4096]:
    ms = int(np.floor(np.sqrt(n_) + 1e-9)); mi = int(np.floor(n_**(1/6) + 1e-9))
    for lam in [0, .02, .05, .1, .25, .5, 2.]:
        Lv = np.array([2, 2, lam, lam, lam, lam]); v_, levels = best_grid(Lv, n_)
        rowsC.append(dict(n=n_, lam=lam, optimised=eps + v_, levels=levels, slice=eps + 2*2/(2*ms) + 4*lam/2, isotropic=eps + Lv.sum()/(2*mi)))
TC = pd.DataFrame(rowsC)
print("Table C — exact certified bound U in [0,1]^6, weighted-ℓ¹ class L = (2, 2, λ, λ, λ, λ), ε = 0.02"); print(TC.round(4).to_string(index=False))
print("check: slice design, counterexample 2|x3 - 1/2| (λ = 2): certified slice bound", round(TC[(TC.n == 64) & (TC.lam == 2.)].slice.iloc[0], 4), ">= true max 1.0")
'''),
M(r"""
### 4.4 Part D — design families in 2-D (H3)
n = 64, exact ρ (§2.2), 300 randomised replicates per family (seed 4341; scrambled Sobol and Halton with independent seeds, Latin hypercube centred = False). Deterministic: midpoint grid and greedy farthest-point from a 201 × 201 lattice started at the centre. Reported: median and 95th percentile of ρ, ratio to the grid, the certified bound U = ε + Lρ, and the fraction certifying U ≤ 0.35.
"""),
C(r'''
rngD = np.random.default_rng(4341); fam = {"IID": [], "jittered": [], "Sobol (scrambled)": [], "Halton (scrambled)": [], "Latin hypercube": []}
for t_ in range(300):
    sd = int(rngD.integers(2**31)); fam["IID"].append(exact_fill_2d(rngD.random((64, 2)))[0]); fam["jittered"].append(exact_fill_2d(centers + rngD.uniform(-.5/m, .5/m, (64, 2)))[0])
    fam["Sobol (scrambled)"].append(exact_fill_2d(qmc.Sobol(2, scramble=True, seed=sd).random(64))[0]); fam["Halton (scrambled)"].append(exact_fill_2d(qmc.Halton(2, scramble=True, seed=sd).random(64))[0])
    fam["Latin hypercube"].append(exact_fill_2d(qmc.LatinHypercube(2, seed=sd).random(64))[0])
cl = np.stack(np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201)), -1).reshape(-1, 2); Sg = [len(cl)//2]; dmin = np.linalg.norm(cl - cl[Sg[0]], axis=1)
for _ in range(63): k_ = int(dmin.argmax()); Sg.append(k_); dmin = np.minimum(dmin, np.linalg.norm(cl - cl[k_], axis=1))
rg = exact_fill_2d(cl[Sg])[0]
rowsD = [dict(design=k_, median_rho=np.median(v_), p95_rho=np.quantile(v_, .95), ratio_to_grid=np.median(v_)/exact, U_median=eps + L*np.median(v_), certified_035=np.mean(eps + L*np.array(v_) <= .35)) for k_, v_ in fam.items()]
rowsD += [dict(design="greedy farthest-point", median_rho=rg, p95_rho=rg, ratio_to_grid=rg/exact, U_median=eps + L*rg, certified_035=float(eps + L*rg <= .35)), dict(design="midpoint grid", median_rho=exact, p95_rho=exact, ratio_to_grid=1., U_median=eps + L*exact, certified_035=1.)]
TD = pd.DataFrame(rowsD).sort_values("median_rho")
print("Table D — exact fill distance, n = 64 in the unit square"); print(TD.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary:"),
C(r'''
print(summB.round(4).to_string()); print(); print(TC[TC.n == 729].round(4).to_string(index=False)); print(); print(TD.round(4).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8)); ns_ = np.logspace(0, 9, 300)
for d in [1, 2, 3, 4, 6, 8]: ax[0].loglog(ns_, L*np.sqrt(d)/(2*ns_**(1/d)), label=f"d = {d}")
ax[0].axhline(target - eps, color="k", ls="--"); ax[0].set(xlabel="n (grid scaling)", ylabel="U − ε", title="Curse of dimensionality"); ax[0].legend(fontsize=7)
ax[1].boxplot([eps + L*(v + eta) for v in results.values()], tick_labels=list(results)); ax[1].axhline(eps + L*exact, ls="--", label="grid exact"); ax[1].axhline(.35, ls=":", label="target 0.35"); ax[1].set(ylabel="certified upper bound", title="Probe brackets, n = 64"); ax[1].legend(fontsize=7)
bs = np.linspace(0, .5, 101); ax[2].plot(bs, Uactive + 2*bs, label="approximate projection"); ax[2].plot(bs, Uactive + bs, label="slice deviation"); ax[2].axhline(1, ls="--", label="counterexample amplitude"); ax[2].set(xlabel="assumed deviation bound b", ylabel="upper bound", title="Intrinsic dimension"); ax[2].legend(fontsize=7)
fig.suptitle("Fig. 1 — MCI-043 as originally executed"); savefig("MCI-043_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Exact fill distance inside the bracket (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for nm, c_ in [("IID", "#C44E52"), ("Jittered", "#55A868")]:
    t_ = TB[TB.design == nm]; ax[0].scatter(t_.exact, t_.r_probe, s=6, color=c_, label=f"{nm}: probe max r_P"); ax[0].scatter(t_.exact, t_.upper, s=6, color=c_, marker="x", alpha=.5, label=f"{nm}: r_P + η")
lim_ = [.1, .32]; ax[0].plot(lim_, lim_, "k-", lw=.8, label="exact = bound"); ax[0].set(xlabel="exact fill distance ρ", ylabel="bracket ends", title="Bracket always contains ρ"); ax[0].legend(fontsize=7)
ax[1].hist(TB[TB.design == "IID"].overstatement_pct, bins=30, alpha=.6, color="#C44E52", label="IID"); ax[1].hist(TB[TB.design == "Jittered"].overstatement_pct, bins=30, alpha=.6, color="#55A868", label="jittered")
ax[1].set(xlabel="overstatement of the upper end (%)", ylabel="designs", title="Price of the probe bracket"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — The probe bracket is valid and nearly tight"); savefig("MCI-043_fig2_exact")
'''),
interp("F2", I),
M("### Figure 3 — Anisotropic regularity (H2)"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 4), sharey=True)
for a_, n_ in zip(ax, [64, 729, 4096]):
    t_ = TC[TC.n == n_]; a_.plot(t_.lam, t_.optimised, "o-", color="#55A868", label="optimised product grid"); a_.plot(t_.lam, t_.slice, "s--", color="#DD8452", label="slice (valid with penalty)"); a_.plot(t_.lam, t_.isotropic, "^:", color="#4C72B0", label="isotropic grid")
    a_.set(xscale="symlog", xlabel="inactive derivative bound λ", title=f"n = {n_}"); a_.axhline(eps + 2*2/(2*int(np.sqrt(n_))), color="grey", lw=.6)
ax[0].set(ylabel="certified bound U (weighted ℓ¹)", yscale="log"); ax[0].legend(fontsize=7)
fig.suptitle("Fig. 3 — Partial structure gives valid certificates between the 2-D and 6-D extremes"); savefig("MCI-043_fig3_anisotropic")
'''),
interp("F3", I),
M("### Figure 4 — Design families (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(11, 4.2)); keys = [k_ for k_ in fam]; ax.boxplot([eps + L*np.array(fam[k_]) for k_ in keys], tick_labels=keys)
ax.axhline(eps + L*exact, color="#4C72B0", ls="--", label="midpoint grid"); ax.axhline(eps + L*rg, color="#8172B3", ls="-.", label="greedy farthest-point"); ax.axhline(.35, color="k", ls=":", label="target 0.35")
ax.set(ylabel="certified bound U = ε + Lρ (exact ρ)", title="n = 64, 300 replicates per randomised family"); ax.legend(fontsize=8); plt.xticks(fontsize=8)
fig.suptitle("Fig. 4 — Low discrepancy is not low fill distance"); savefig("MCI-043_fig4_families")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexample holds: $2|x_3 - 1/2|$ defeats the slice certificate under pure intrinsic-dimension assumptions. Added: (i) within the weighted class the same slice design is valid, and its bound exceeds 1 when λ = 2; (ii) a scrambled Sobol design that fails the 0.35 target although it is a 'space-filling' design."),
C(r'''
print("(i)  λ = 2, slice bound =", round(TC[(TC.n == 64) & (TC.lam == 2.)].slice.iloc[0], 3), "≥ counterexample amplitude 1.0")
print("(ii) worst scrambled-Sobol replicate: ρ =", round(max(fam["Sobol (scrambled)"]), 4), "→ U =", round(eps + L*max(fam["Sobol (scrambled)"]), 4), "(grid 0.197)")
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here, retaining the generated designs for Part B.

**Strengths of the original.**
- Correct volume lower bound and grid formula, with honest statement that the grid is not optimal in higher dimensions.
- A valid probe bracket built from the 1-Lipschitz property of the distance function.
- An explicit counterexample to unchecked intrinsic-dimension assumptions.

**Findings.**
1. *The bracket is valid and tight.* There are no violations against exact Voronoi computation, and the overstatement is a few per cent.
2. *Middle ground.* Coordinate-wise derivative bounds give valid certificates close to the reduced design without assuming exact inactivity.
3. *Low discrepancy is not covering.* Sobol, Halton and Latin hypercube designs are clearly worse than grid or jitter for worst-case amplitude bounds.
4. *Text-only audit statement* about MCI-042. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same designs reused in Part B) |
| No oracle in selection | Designs fixed before evaluation; exact ρ used only for evaluation |
| Standard baseline | Grid, jitter, IID, Sobol, Halton, LHS, greedy farthest-point |
| Misses and false discoveries | Bracket violations counted (must be 0); certified fractions with exact ρ |
| Uncertainty, seeds, saved figures | Medians and 95th percentiles over 300 replicates; seeds 43, 4341 |

**Limitations.**
- Exact ρ in 2-D only; in higher dimensions the probe bracket's cost grows like $\eta^{-d}$.
- The weighted-ℓ¹ class requires externally justified coordinate-wise bounds.
- Floating-point geometry (no exact predicates).
"""),
interp("CONC", I),
M(r"""
## 10. References

- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science, 38*, 293–306. https://doi.org/10.1016/0304-3975(85)90224-5 (as cited in MCI-045)
- McShane, E. J. (1934). Extension of range of functions. *Bulletin of the American Mathematical Society, 40*(12), 837–842. https://doi.org/10.1090/S0002-9904-1934-05978-0
- SciPy `scipy.stats.qmc` (Sobol, Halton, Latin hypercube) and `scipy.spatial.Voronoi` documentation (software, version printed above).

**MCI records.** Audit: `quarantine/MCI-043/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-022 (dimension reduction), MCI-038 (2-D covering density), MCI-042 (1-D bounds), MCI-045 (k-center).
"""),
]
