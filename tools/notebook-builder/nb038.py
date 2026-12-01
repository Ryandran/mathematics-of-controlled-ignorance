from common import *

def cells(I):
    return [
identity("MCI-038", "Minimax Discovery and Spatial Coverage", "MCI-038_Minimax_Discovery_and_Spatial_Coverage.ipynb",
         "Can a spatial design guarantee detection of an unknown localised mechanism, and how robust is the minimax design to geometry, dimension and prior knowledge?",
         {"pillar": "II — Reducing ignorance (minimax search designs)",
          "provenance": "Stage 38 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-038 places a hidden interval of width w at an unknown position on the unit circle and searches with n point probes. Its results:
- The best worst-case miss probability is $R^* = \max(1 - nw, 0)$. A **randomly shifted grid** attains it, also against adaptive policies with binary feedback. IID uniform probes give $(1-w)^n$.
- With imperfect detection probability p, the shifted grid attains a Jensen lower bound.
- A **fragmented** target of the same total measure defeats the grid (miss 0.9 vs 0.35 for IID).

The proofs are correct and the original lists its limits:
- circle geometry;
- a known contiguous width;
- no prior information;
- no higher-dimensional minimax solution.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Dimension breaks tightness.* On the 2-D torus with a disc-shaped target, a shifted lattice still achieves $1 - n\pi r^2$ while detection regions are disjoint. Certain detection, however, requires more probes than the area bound $n\pi r^2 = 1$: about 1.21× for a hexagonal-type lattice and about 1.57× for a square one. | Test |
| **H2** | *Prior knowledge versus robustness.* If the target position has a known prior, concentrating probes near the mode lowers the Bayes risk but raises the worst-case risk to 1. If the prior is wrong, the concentrated design is worse than the grid. Mixing the two designs traces a trade-off. | Test |
| **H3** | *Robustness across target geometries.* Stratified (jittered) sampling, one uniform probe per cell of width 1/n, is never worse than IID for any target and much better than IID for contiguous targets. The grid is best for contiguous targets but worst for aligned fragments. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
A probe at $x$ detects $H_u = [u, u+w)$ iff $u \in (x - w, x]$. The union of detection arcs has measure ≤ $\min(nw, 1)$, so $\sup_u P(\text{miss}) \ge \max(1 - nw, 0)$; the shifted grid attains it by translation invariance. IID: $(1-w)^n$. Fragmented target: the shifted grid hits all or none of n aligned fragments.

### 2.2 Two dimensions (H1)
On the torus $[0,1)^2$ with a disc of radius $r$, a probe detects iff the disc centre lies within $r$ of it. A randomly shifted lattice $L$ with $n$ points therefore misses with probability equal to the fraction of the torus not covered by discs of radius $r$ around $L$. That fraction is $1 - n\pi r^2$ while the discs are disjoint, and 0 once $r \ge \rho(L)$, the covering radius. Certain detection needs $n\pi\rho^2 \ge \theta(L)$, the covering density: θ = π/2 ≈ 1.571 for the square lattice and $2\pi/(3\sqrt3)$ ≈ 1.209 for the hexagonal lattice (the optimal planar lattice covering; Kershner, 1939). In 1-D the covering density is 1, which is why the original bound is tight all the way to certain detection.

### 2.3 Bayes versus minimax (H2)
With a prior density π(u) for the start, the Bayes miss risk of a design is $1 - \int \pi(u)\,P(\text{detect}\mid u)\,du$. For $nw < 1$, a *block* design whose arcs tile the interval of length nw with the highest prior mass is Bayes-optimal among deterministic designs, but misses every target outside it (worst case 1). A mixture (block with probability λ, shifted grid otherwise) has Bayes risk $\lambda B + (1-\lambda)(1 - nw)$ and worst-case risk $\lambda + (1-\lambda)(1 - nw)$.

### 2.4 Stratified designs (H3)
Stratified sampling places one independent uniform probe in each cell $[i/n, (i+1)/n)$. For any target $H$ with measure $m_i$ in cell $i$, the miss probability is $\prod_i(1 - n m_i)$.
- *Contiguous target, nw ≤ 1:* it meets at most two cells, so the worst case is the even split, $(1 - nw/2)^2$.
- *Any target of total measure m:* since $\log(1 - nm_i)$ is concave, the product is largest when the measure is spread evenly, giving $(1-m)^n$, exactly the IID value.

So stratified sampling is never worse than IID, and the grid's fragmented worst case (1 − m·n/k for k aligned fragments) is avoided.

*Status: §2.1 established; §2.2 uses the classical covering densities; §2.3–2.4 are elementary derivations, checked by simulation.*
"""),
M("## 3. Conceptual illustration\nLeft: a randomly shifted grid on the circle and its detection arcs (nw < 1). Right: 2-D — discs around a square and a staggered (hexagonal-type) lattice at the radius where each first covers the torus."),
C(SETUP),
C(r'''
import sys, scipy
from scipy.stats import vonmises
print(sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2)); th = np.linspace(0, 2*np.pi, 400); ax[0].plot(np.cos(th), np.sin(th), color="grey", lw=.8)
n0, w0, u0 = 8, .06, .03
for i_ in range(n0):
    x_ = (u0 + i_/n0) % 1; arc = np.linspace(2*np.pi*(x_ - w0), 2*np.pi*x_, 30); ax[0].plot(1.05*np.cos(arc), 1.05*np.sin(arc), color="#55A868", lw=4); ax[0].plot(np.cos(2*np.pi*x_), np.sin(2*np.pi*x_), "ko", ms=4)
ax[0].set_aspect("equal"); ax[0].axis("off"); ax[0].set_title(f"Shifted grid, n = {n0}, w = {w0}: detects {n0*w0:.0%} of starts")
def lattice(kind, a_, b_):
    xs, ys = np.meshgrid(np.arange(a_)/a_, np.arange(b_)/b_); xs = xs.copy()
    if kind == "staggered": xs[1::2] += .5/a_
    return np.c_[xs.ravel() % 1, ys.ravel()]
for a_, kind, col in [(ax[1], "square", "#4C72B0"), (ax[2], "staggered", "#DD8452")]:
    P_ = lattice(kind, 7, 8); rc = np.sqrt((1/7)**2 + (1/8)**2)/2 if kind == "square" else None
    if kind == "staggered": dx, dy = 1/7, 1/8; rc = (dy**2 + dx**2/4)/(2*dy)   # circumradius of the lattice triangle
    for p_ in P_:
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1): a_.add_patch(plt.Circle(p_ + [sx, sy], rc, color=col, alpha=.18, lw=0))
    a_.plot(P_[:, 0], P_[:, 1], "k.", ms=3); a_.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=f"{kind} 7×8: covering radius ≈ {rc:.3f}")
savefig("MCI-038_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-038 experiment (H0)
Code copied from the original (seed 38), with plot commands moved to Figure 1.
"""),
C(r'''
print("seed=38; 30,000 paired realizations per configuration")
rng=np.random.default_rng(38)
N=30000
ns=[4,8,16,32,64]; ws=[.01,.03,.05,.1,.2]
u=rng.random((N,1)); raw=rng.random((N,max(ns)))
rows=[]
for n in ns:
    grid=(u+np.arange(n)/n)%1
    for w in ws:
        r=np.mean(~np.any(raw[:,:n]<w,axis=1)); g=np.mean(~np.any(grid<w,axis=1))
        rows.append((n,w,r,g,(1-w)**n,max(1-n*w,0)))
print('n,w,random MC,grid MC,random exact,grid exact')
for r in rows:
    if r[1] in [.03,.05]: print(r)
print('max absolute MC discrepancy:',max(max(abs(r[2]-r[4]),abs(r[3]-r[5])) for r in rows))
print('25 configurations x 30000 x 2 = 1500000 evaluations, shared base arrays')
ps=[.2,.5,.8,1.]; n=32; w=.05
coins=rng.random((N,n)); grid=(u+np.arange(n)/n)%1
k=int(np.floor(n*w)); t=n*w-k
print('p, iid MC, grid MC, iid exact, grid exact, shared-failure grid exact')
for p in ps:
    ri=np.mean(~np.any((raw[:,:n]<w)&(coins<p),axis=1))
    rg=np.mean(~np.any((grid<w)&(coins<p),axis=1))
    print(p,ri,rg,(1-w*p)**n,(1-p)**k*(1-t*p),1-p*min(n*w,1))
print('4 configurations x 30000 x 2 = 240000 evaluations')
n=10; w=.1
rg=(u+np.arange(n)/n)%1
miss_grid=np.mean(~np.any((rg*n)%1<w,axis=1)); miss_iid=np.mean(~np.any((raw[:,:n]*n)%1<w,axis=1))
print('fragmented miss grid MC, exact, iid MC, exact:',miss_grid,.9,miss_iid,.9**10)
print('2 x 30000 = 60000 evaluations')
print('95% detection budgets: w, grid, iid')
for w in [.01,.03,.05,.1,.2]:
    print(w,int(np.ceil(.95/w)),int(np.ceil(np.log(.05)/np.log1p(-w))))
'''),
M(r"""
### 4.2 Part B — two dimensions (H1)
Seed 3821. Torus [0,1)², n = 56 probes: a 7×8 square-type lattice, a 7×8 staggered lattice (alternate rows shifted by half a spacing; row/column spacing ratio 0.875 ≈ √3/2), and IID uniform. Both lattices get a uniformly random shift. Disc target of radius r. Miss probability is the uncovered fraction of the torus for the lattices (estimated with 400,000 uniform centres) and $(1 - \pi r^2)^n$ for IID. The covering radius of each lattice and its covering density $n\pi\rho^2$ are computed from the geometry and checked against the simulation.
"""),
C(r'''
def torus_dist_min(C_, P_):
    out = np.full(len(C_), np.inf)
    for p_ in P_:
        d_ = np.abs(C_ - p_); d_ = np.minimum(d_, 1 - d_); out = np.minimum(out, np.hypot(d_[:, 0], d_[:, 1]))
    return out
rng = np.random.default_rng(3821); n2 = 56; Cs = rng.random((400000, 2))
LAT = {"square 7×8": lattice("square", 7, 8), "staggered 7×8": lattice("staggered", 7, 8)}; DMIN = {k_: torus_dist_min(Cs, P_) for k_, P_ in LAT.items()}
rows2 = []; rgrid = np.linspace(.02, .11, 19)
for r_ in rgrid:
    rows2.append(dict(r=r_, area_bound=max(1 - n2*np.pi*r_**2, 0), iid=(1 - np.pi*r_**2)**n2, **{k_: (DMIN[k_] > r_).mean() for k_ in LAT}))
TB = pd.DataFrame(rows2)
cov = pd.DataFrame([dict(lattice=k_, covering_radius_sim=DMIN[k_].max(), covering_density=n2*np.pi*DMIN[k_].max()**2) for k_ in LAT] + [dict(lattice="hexagonal (ideal)", covering_radius_sim=np.nan, covering_density=2*np.pi/(3*np.sqrt(3))), dict(lattice="square (ideal)", covering_radius_sim=np.nan, covering_density=np.pi/2)])
print("Table B1 — miss probability for a disc of radius r (n = 56)"); print(TB.iloc[::2].round(4).to_string(index=False))
print("\nTable B2 — covering radius (largest distance from any point to the nearest probe) and covering density nπρ²"); print(cov.round(4).to_string(index=False))
r95 = {k_: (rgrid[np.argmax(TB[k_].values <= .05)] if (TB[k_].values <= .05).any() else np.nan) for k_ in ["iid"] + list(LAT)}; print("\nSmallest r on the grid with miss ≤ 0.05 (nan: not reached for r ≤ 0.11):", {k_: round(v_, 4) for k_, v_ in r95.items()})
'''),
M(r"""
### 4.3 Part C — prior knowledge versus robustness (H2)
Deterministic (numerical integration on 20,000 points). Circle, n = 8, w = 0.05 (nw = 0.4). The planner's prior for the start u is von Mises with mode 0.3 and concentration κ = 8 (on the circle scaled to 2π). The true prior is either the same (correct) or centred at 0.55 (misspecified). Designs: shifted grid; block (8 contiguous arcs covering the 0.4-wide interval of highest planner-prior mass); and mixtures with probability λ of using the block.
"""),
C(r'''
ug = (np.arange(20000) + .5)/20000; n3, w3 = 8, .05
def vm_pdf(mu_): p_ = vonmises.pdf(2*np.pi*ug, 8, loc=2*np.pi*mu_); return p_/p_.mean()
plan = vm_pdf(.3); best_s = max(np.linspace(0, 1, 2001), key=lambda s_: plan[((ug - s_) % 1) < n3*w3].mean()*n3*w3)
block_cover = ((ug - best_s) % 1) < n3*w3
rowsC = []
for lam in [0, .25, .5, .75, 1]:
    pdet = lam*block_cover + (1 - lam)*n3*w3
    for nm_, true_ in [("correct prior", plan), ("misspecified prior (mode 0.55)", vm_pdf(.55))]:
        rowsC.append(dict(lam_block=lam, prior=nm_, bayes_miss=1 - (true_*pdet).mean(), worst_case_miss=1 - pdet.min()))
TC = pd.DataFrame(rowsC); print(f"Block covers starts in [{best_s:.3f}, {(best_s + n3*w3) % 1:.3f}) (planner prior mass {plan[block_cover].mean()*n3*w3:.3f})")
print("Table C — Bayes and worst-case miss risk (n = 8, w = 0.05)"); print(TC.pivot_table(index="lam_block", columns="prior", values=["bayes_miss", "worst_case_miss"]).round(3).to_string())
'''),
M(r"""
### 4.4 Part D — robustness across target geometries (H3)
Seed 3841; circle, n = 10, total target measure 0.1. Targets: contiguous width 0.1 at a random start (worst case for the stratified design is the even split, also evaluated exactly); k equal fragments (k = 2, 5, 10) **aligned** with the grid period (worst case for the grid); and k fragments at **random** positions. Designs: shifted grid, IID uniform, stratified (one uniform probe per cell of width 0.1). 100,000 draws per cell; exact values from §2.1 and §2.4 where available.
"""),
C(r'''
rng = np.random.default_rng(3841); NM = 100000; n4 = 10; m4 = .1
def designs(NM_):
    return {"grid": (rng.random((NM_, 1)) + np.arange(n4)/n4) % 1, "iid": rng.random((NM_, n4)), "stratified": (np.arange(n4) + rng.random((NM_, n4)))/n4}
def hit(X_, starts, lens):
    h_ = np.zeros(len(X_), bool)
    for s_, l_ in zip(starts.T, lens): h_ |= (((X_ - s_[:, None]) % 1) < l_).any(1)
    return h_
rowsD = []
for tgt in ["contiguous (random start)", "contiguous (worst for stratified: split at a cell boundary)"] + [f"{k_} fragments aligned with grid period" for k_ in (2, 5, 10)] + [f"{k_} fragments at random positions" for k_ in (2, 5, 10)]:
    D_ = designs(NM)
    if tgt.startswith("contiguous (random"): st_ = rng.random((NM, 1)); ln = [m4]
    elif tgt.startswith("contiguous (worst"): st_ = np.full((NM, 1), .45); ln = [m4]
    else:
        k_ = int(tgt.split()[0]); ln = [m4/k_]*k_
        st_ = (rng.random((NM, 1)) + np.arange(k_)*(n4//k_)/n4) % 1 if "aligned" in tgt else rng.random((NM, k_))
    rowsD.append(dict(target=tgt, **{f"{d_}_miss": (~hit(X_, st_, ln)).mean() for d_, X_ in D_.items()}))
TD = pd.DataFrame(rowsD); print("Table D — miss probability (n = 10, total target measure 0.1)"); print(TD.round(4).to_string(index=False))
print("\nExact references: grid contiguous 0; IID any target 0.9^10 =", round(.9**10, 4), "; stratified contiguous worst (1 − nw/2)² =", (1 - n4*m4/2)**2, "; grid aligned k fragments 1 − n·m/k")
print("Worst case over all targets:", TD[[c_ for c_ in TD.columns if c_.endswith("_miss")]].max().round(4).to_dict())
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts B and D:"),
C(r'''
print(cov.round(4).to_string(index=False)); print(); print(TD.round(3).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8)); nn = np.arange(1, 101)
for w_, col in zip([.01, .03, .05, .1], ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]): ax[0].plot(nn, np.maximum(1 - nn*w_, 0), color=col, label=f"grid w = {w_}"); ax[0].plot(nn, (1 - w_)**nn, "--", color=col)
ax[0].set(xlabel="budget n", ylabel="worst-case miss risk", ylim=(-.02, 1.02), title="Grid (solid) vs IID (dashed)"); ax[0].legend(fontsize=7)
for p_, col in zip([.2, .5, .8, 1.], ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]):
    k_ = np.floor(nn*.05).astype(int); t_ = nn*.05 - k_; ax[1].plot(nn, (1 - p_)**k_*(1 - t_*p_), color=col, label=f"grid p = {p_}"); ax[1].plot(nn, (1 - .05*p_)**nn, "--", color=col)
ax[1].set(xlabel="budget n", ylabel="miss probability", ylim=(-.02, 1.02), title="Imperfect detection, w = 0.05"); ax[1].legend(fontsize=7)
ax[2].bar(["contiguous\ngrid", "fragmented\ngrid", "IID\n(either)"], [0, .9, .9**10], color=["#55A868", "#C44E52", "#4C72B0"]); ax[2].set(ylabel="exact miss risk", ylim=(0, 1), title="n = 10, measure 0.1")
fig.suptitle("Fig. 1 — MCI-038 as originally executed"); savefig("MCI-038_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Coverage in two dimensions (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for col_, lb_, cc in [("area_bound", "area bound max(1 − nπr², 0)", "k"), ("square 7×8", "square-type lattice", "#4C72B0"), ("staggered 7×8", "staggered (hex-type) lattice", "#DD8452"), ("iid", "IID", "#55A868")]:
    ax[0].plot(TB.r, TB[col_], "-" if col_ != "area_bound" else ":", color=cc, label=lb_)
ax[0].axvline(1/np.sqrt(np.pi*n2), color="grey", lw=.6); ax[0].set(xlabel="disc radius r", ylabel="miss probability (n = 56)", ylim=(-.02, 1.02), title="2-D torus"); ax[0].legend(fontsize=8)
cv_ = cov.dropna(subset=["covering_density"]); ax[1].barh(cv_.lattice, cv_.covering_density, color=["#4C72B0", "#DD8452", "#FFB570", "#9BB7DD"]); ax[1].axvline(1, color="k", ls=":", label="1-D (tight)")
ax[1].set(xlabel="probes needed for certain detection ÷ area bound", title="Covering density"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — In 2-D, certain detection costs more than the measure bound"); savefig("MCI-038_fig2_2d")
'''),
interp("F2", I),
M("### Figure 3 — Prior knowledge versus robustness (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(ug, plan, color="#4C72B0", label="planner's prior (mode 0.3)"); ax[0].plot(ug, vm_pdf(.55), color="#C44E52", ls="--", label="true prior if misspecified (mode 0.55)")
ax[0].fill_between(ug, 0, plan.max()*block_cover, color="#55A868", alpha=.2, label="starts covered by the block design"); ax[0].set(xlabel="target start u", ylabel="density", title="Priors and the block design"); ax[0].legend(fontsize=8)
for nm_, mk in [("correct prior", "o-"), ("misspecified prior (mode 0.55)", "s--")]:
    g_ = TC[TC.prior == nm_]; ax[1].plot(g_.worst_case_miss, g_.bayes_miss, mk, label=nm_)
    for _, r_ in g_.iterrows(): ax[1].annotate(f"λ={r_.lam_block:g}", (r_.worst_case_miss, r_.bayes_miss), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax[1].set(xlabel="worst-case miss risk", ylabel="Bayes miss risk", title="Trade-off as the block weight λ grows"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 3 — Using a prior buys average performance with worst-case risk"); savefig("MCI-038_fig3_prior")
'''),
interp("F3", I),
M("### Figure 4 — Robustness across target geometries (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(13, 4.2)); xx_ = np.arange(len(TD)); DC = {"grid_miss": "#55A868", "iid_miss": "#4C72B0", "stratified_miss": "#DD8452"}
for k_, (c_, col) in enumerate(DC.items()): ax.bar(xx_ + (k_ - 1)*.27, TD[c_], .27, color=col, label=c_.replace("_miss", ""))
SHORT = ["contiguous\nrandom", "contiguous\nworst-strat.", "2 frag.\naligned", "5 frag.\naligned", "10 frag.\naligned", "2 frag.\nrandom", "5 frag.\nrandom", "10 frag.\nrandom"]; ax.set_xticks(xx_, SHORT, fontsize=8); ax.set(ylabel="miss probability", ylim=(0, 1), title="n = 10 probes, target measure 0.1"); ax.legend(fontsize=8)
fig.suptitle("Fig. 4 — Stratified sampling: never worse than IID, far better than the grid on aligned fragments"); savefig("MCI-038_fig4_geometry")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid (fragmented and point targets; adversary who sees the design). Added: a 2-D target the measure bound says is certainly found, but which a lattice misses; a Bayes-optimal design whose worst case is certain failure; a grid that is minimax for one geometry and worst for another."),
C(r'''
print(TB[(TB.r > .074) & (TB.r < .081)].round(4).to_string(index=False)); print(); print(TC[TC.lam_block.isin([0, 1])].round(3).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Correct and complete minimax proof on the circle, including adaptive policies with binary feedback and imperfect detection (Jensen argument).
- Exact formulas confirmed by paired Monte Carlo (max discrepancy 0.004); shared-failure formula stated separately.
- Clear counterexamples (fragmented and point targets) and explicit scope.

**Findings**
1. *The tightness at nw = 1 is special to one dimension:* in 2-D the covering density exceeds 1.
2. *The minimax design ignores prior information by construction;* using it trades worst-case for average risk, and a wrong prior can make things worse.
3. *Geometry uncertainty favours stratified sampling* over both the grid and IID.
4. *Text-only audit statement* about MCI-037. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; grid and IID reused in B–D) |
| No oracle in selection | Designs are fixed before targets; the planner's prior may be wrong (C) |
| Standard baseline | IID, stratified sampling, classical covering densities |
| Misses and false discoveries | Miss probabilities throughout; perfect detectors without false positives, as in the original |
| Uncertainty, seeds, saved figures | 100,000–400,000 draws per cell; seeds 38, 3821, 3841; Part C deterministic |

**Limitations.**
- The staggered 7×8 lattice only approximates a hexagonal lattice (spacing ratio 0.875 vs 0.866), so its covering density differs slightly from the ideal 1.209.
- Disc targets only; elongated or oriented targets in 2-D would change the comparison.
- Part C uses one prior family and one block design; optimal Bayes–minimax compromises (e.g. by linear programming over randomised designs) are not computed.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Kershner, R. (1939). The number of circles covering a set. *American Journal of Mathematics, 61*(3), 665–671. https://doi.org/10.2307/2371320

**MCI records.** Audit: `quarantine/MCI-038/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-021 (systematic vs random; shared failure; lattice blind orientations), MCI-031 (domain-limited detection), MCI-037 (risk certificates).
"""),
]
