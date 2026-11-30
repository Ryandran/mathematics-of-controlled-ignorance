from common import *

def cells(I):
    return [
identity("MCI-021", "Systematic vs. Random Discovery", "MCI-021_Systematic_vs_Random_Discovery.ipynb",
         "Can spatial coverage bound the probability of missing a hidden target with finitely many observations, and when does systematic coverage beat random sampling?",
         {"pillar": "I/II — Quantifying and reducing ignorance by coverage",
          "provenance": "Stage 21 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-021 studies a hidden interval of width $w$ on the unit circle, searched with $n$ point queries. Its main results are classical coverage theory, proved and checked correctly:
- **Perfect detection.** The minimax detection probability is $\min(nw, 1)$. It is attained by an equally spaced grid with a uniformly random shift. Independent random points give only $1 - (1 - w)^n$.
- **Independent imperfect hits.** With per-hit detection probability $p$, the shifted grid is also minimax among non-adaptive designs, by a convexity argument.
- **Shared failure.** If the sensor fails for the whole search, detection is capped at $p$.
- **Certificate.** With minimum width $w_0$, $n \ge \lceil(1 - \delta)/w_0\rceil$ bounds the miss probability by δ. This is conditional on a target existing; it is not a posterior probability of absence.

The original is careful and its claims hold. Its limits are deliberate: one dimension, a known interval shape, and only the two extremes of failure correlation. The common argument *for* random sampling is robustness to what the designer does not know. This notebook tests that argument where it can matter.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | In one dimension, robustness gives random sampling no advantage. The shifted grid is minimax *simultaneously* for every width $w$ and every independent hit probability $p$, and no adaptive policy does better. | Proof + check |
| **H2** | With partially shared failure (the sensor works for the whole search with probability $s$), more queries cannot push success above $s$. Splitting the same budget across independent sensors raises it, and the best number of sensors is interior. | Test |
| **H3** | In two dimensions, with unknown target shape and orientation, regular lattices lose their advantage. For elongated targets aligned with lattice rows, the worst case falls below random sampling. A randomised low-discrepancy design (scrambled Sobol) keeps a worst case above random. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Universality of the shifted grid in 1-D (H1)
Let the $n$ grid points be shifted by $U \sim \mathrm{Unif}[0, 1)$. For a fixed target of width $w$, the number of points inside it is $K \in \{k, k + 1\}$, where $k = \lfloor nw\rfloor$, with $P(K = k + 1) = t = nw - k$. This does not depend on the design being tuned to $w$. Hence:
- for perfect detection, success is $\min(nw, 1)$ for **every** $w$ at once;
- for independent hits, the miss probability is $(1 - p)^k(1 - tp)$ for every $w$ and $p$ at once.

For any design, $E[K] = nw$ under a uniformly placed target. Since $q^K$ is convex in $K$, the two-point distribution on $\{k, k + 1\}$ minimises $E[q^K]$. So the grid is minimax for every $(w, p)$; random points have $K \sim \mathrm{Bin}(n, w)$, the same mean, and a larger miss probability.

**Adaptive policies.** With no false positives, the only observable event before detection is "no detection". The original's all-miss-path argument therefore applies unchanged with imperfect hits: fix the policy's internal randomness; the queries asked up to the first detection form a fixed sequence, and the success probability equals that of the non-adaptive design using the same sequence. *This closes the case the original left open; it is a direct consequence of its own argument, not a new theorem.*

### 2.2 Partially shared failure (H2)
Suppose a sensor works for the whole search with probability $s$, and when it works each hit detects independently with probability $p$. With $n'$ grid queries,
$$g(n') = s\bigl[1 - (1 - p)^k(1 - tp)\bigr] \le s.$$
Split a budget $n$ across $m$ sensors with independent states and independent grid shifts. Given the target, the sensors act independently, so success is $1 - \bigl(1 - g(n/m)\bigr)^m$. This trades coverage per sensor against diversity; the optimum is generally interior.

### 2.3 Two dimensions, unknown shape (H3)
On the unit torus, consider a rectangle of area $A$ with aspect ratio $r$ and orientation θ. Any design of $n$ randomly shifted points has success at most $\min(nA, 1)$. Uniform random points give exactly $1 - (1 - A)^n$ whatever the shape. A lattice attains the bound only for shapes that tile against it; an elongated rectangle parallel to the lattice rows can slip between them. Randomised quasi-Monte Carlo designs (Owen, 1995) spread points evenly without strong directional structure, which suggests a robust worst case. This is tested here, not proved.

*Status: §2.1 established coverage theory, with a short extension of the original's argument; §2.2–2.3 standard models evaluated here.*
"""),
M("## 3. Conceptual illustration\nLeft: grid with random shift versus random points on the circle (n = 16). Right: on the torus, a thin rectangle can slip between square-lattice rows but not past a scrambled Sobol design."),
C(SETUP),
C(r'''
from scipy.stats import qmc
import scipy; print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); th = np.linspace(0, 2*np.pi, 400)
for axx, pts, ttl in [(ax[0], (np.arange(16)/16 + .03) % 1, "shifted grid, n = 16"), (ax[1], np.sort(np.random.default_rng(3).random(16)), "random points, n = 16")]:
    axx.plot(np.cos(th), np.sin(th), color="lightgrey"); axx.scatter(np.cos(2*np.pi*pts), np.sin(2*np.pi*pts), color="#4C72B0", zorder=3)
    arc = np.linspace(2*np.pi*.40, 2*np.pi*.45, 50); axx.plot(1.08*np.cos(arc), 1.08*np.sin(arc), color="#C44E52", lw=5, label="target, w = 0.05")
    axx.set_aspect("equal"); axx.axis("off"); axx.set_title(ttl); axx.legend(loc="upper center", bbox_to_anchor=(.5, -.02), fontsize=8)
g = (np.arange(10) + .5)/10; X, Y = np.meshgrid(g, g); ax[2].scatter(X, Y, s=12, color="#4C72B0", label="square lattice")
S = qmc.Sobol(2, scramble=True, seed=1).random(128)[:100]; ax[2].scatter(S[:, 0], S[:, 1], s=12, marker="x", color="#55A868", label="scrambled Sobol")
ax[2].add_patch(plt.Rectangle((.1, .515), .354, .0141, color="#C44E52", alpha=.8, label="thin target (r = 25)"))
ax[2].set_xlim(0, 1); ax[2].set_ylim(0, 1); ax[2].set_aspect("equal"); ax[2].legend(fontsize=7, loc="upper right"); ax[2].set_title("2-D torus, n = 100")
savefig("MCI-021_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-021 experiment (H0)
Code copied from the original (seed 21; 40,000 target starts reused across designs and configurations), including the imperfect-hit table and the counterexample printout.
"""),
C(r'''
rng = np.random.default_rng(21)
R = 40000
u = rng.random(R)
ns = [4, 8, 16, 32, 64]; ws = [.01, .03, .05, .10, .20]
rows = []
for n in ns:
    x = rng.random((R, n))
    dr = (x - u[:, None]) % 1
    ds = (np.arange(n)[None, :]/n - u[:, None]) % 1
    for w in ws:
        random = (dr < w).any(axis=1).mean()
        grid = (ds < w).any(axis=1).mean()
        tr = 1 - (1 - w)**n; ts = min(n*w, 1)
        rows.append((n, w, random, grid, tr, ts))
rows = np.array(rows)
print('n w random_MC grid_MC random_exact grid_exact')
for row in rows: print('%2d %.2f %.5f %.5f %.5f %.5f' % tuple(row))
print('Max absolute deviation:', np.max(np.abs(rows[:, 2:4] - rows[:, 4:6])))
assert np.max(np.abs(rows[:, 2:4] - rows[:, 4:6])) < .015
noisy = []
for n in [16, 32, 64]:
    w = .05
    dr = (rng.random((R, n)) - u[:, None]) % 1
    ds = (np.arange(n)[None, :]/n - u[:, None]) % 1
    marks = rng.random((R, n))
    for p in [.2, .5, .8, 1.]:
        a = ((dr < w) & (marks < p)).any(axis=1).mean()
        b = ((ds < w) & (marks < p)).any(axis=1).mean()
        k = int(np.floor(n*w)); t = n*w - k
        ar = 1 - (1 - w*p)**n; bs = 1 - (1 - p)**k*(1 - t*p)
        noisy.append((n, p, a, b, ar, bs))
noisy = np.array(noisy)
print('n p random_MC grid_MC random_exact grid_exact')
for row in noisy: print('%2d %.1f %.5f %.5f %.5f %.5f' % tuple(row))
assert np.max(np.abs(noisy[:, 2:4] - noisy[:, 4:6])) < .015
assert np.all(noisy[:, 5] >= noisy[:, 4] - 1e-12)
p = .5
print('At n=64, w=.05, p=.5: independent grid', 1 - (1 - p)**3*(1 - .2*p), 'shared grid', p)
for w in [.01, .03, .05, .1]:
    print(f'w={w:.2f}, 95% success: grid={int(np.ceil(.95/w))}, random={int(np.ceil(np.log(.05)/np.log1p(-w)))}')
'''),
M(r"""
### 4.2 Part B — one grid for all widths and detection probabilities (H1)
Exact formulas (§2.1), n = 32, a dense range of widths $w \in [0.001, 0.6]$ and $p \in \{0.2, 0.5, 0.8, 1\}$. Monte Carlo check with seed 2121: 200,000 fixed-start trials per configuration. The grid is built **without** knowledge of $w$; only the random shift is applied.
"""),
C(r'''
def grid_succ(n, w, p): k = np.floor(n*w); t = n*w - k; return 1 - (1 - p)**k*(1 - t*p)
def rand_succ(n, w, p): return 1 - (1 - w*p)**n
n = 32; W = np.linspace(.001, .6, 600)
ratio = {p: grid_succ(n, W, p)/rand_succ(n, W, p) for p in [.2, .5, .8, 1.]}
print("Minimum of grid/random success over w ∈ [0.001, 0.6], n = 32:", {p: round(r.min(), 6) for p, r in ratio.items()})
print("Maximum of grid/random success:", {p: round(r.max(), 4) for p, r in ratio.items()}, "| at w =", {p: round(W[r.argmax()], 3) for p, r in ratio.items()})
rng = np.random.default_rng(2121); RB = 200000; rowsB = []
for w in [.005, .02, .03125, .05, .1, .3]:
    for p in [.5, 1.]:
        u0 = rng.random(RB); ds = (np.arange(n)[None, :]/n - u0[:, None]) % 1; dr = (rng.random((RB, n)) - u0[:, None]) % 1; mk = rng.random((RB, n))
        rowsB.append(dict(w=w, p=p, grid_MC=((ds < w) & (mk < p)).any(1).mean(), grid_exact=grid_succ(n, w, p), random_MC=((dr < w) & (mk < p)).any(1).mean(), random_exact=rand_succ(n, w, p)))
TB = pd.DataFrame(rowsB); print("\nTable B — one shifted grid (n = 32) against random points, all widths"); print(TB.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("Max |MC − exact|:", np.abs(np.r_[TB.grid_MC - TB.grid_exact, TB.random_MC - TB.random_exact]).max().round(4), "(SE ≤ 0.0011)")
'''),
M(r"""
### 4.3 Part C — partially shared failure and sensor diversity (H2)
Exact formula (§2.2) with $w = 0.05$, $p = 0.5$, $s \in \{0.5, 0.7, 0.9\}$, total budget 64 (and the original's $s = 1$ case for reference). Monte Carlo check with seed 2122: 200,000 trials per configuration, simulating sensor states, independent shifts and hit marks.
"""),
C(r'''
def shared_succ(N, m, w, p, s):
    k = np.floor((N//m)*w); t = (N//m)*w - k; g = s*(1 - (1 - p)**k*(1 - t*p)); return 1 - (1 - g)**m
rng = np.random.default_rng(2122); RC = 200000; w, p, Ntot = .05, .5, 64; rowsC = []
for s in [.5, .7, .9, 1.]:
    for m in [1, 2, 4, 8, 16]:
        nm = Ntot//m; u0 = rng.random(RC); det = np.zeros(RC, bool)
        for _ in range(m):
            ok = rng.random(RC) < s; sh = rng.random(RC); ds = ((np.arange(nm)[None, :] + 0)/nm + sh[:, None] - u0[:, None]) % 1
            det |= ok & ((ds < w) & (rng.random((RC, nm)) < p)).any(1)
        rowsC.append(dict(s=s, sensors=m, queries_each=nm, exact=shared_succ(Ntot, m, w, p, s), MC=det.mean()))
TC = pd.DataFrame(rowsC); print("Table C — detection with budget 64 split over m independent sensors (w = 0.05, p = 0.5)")
print(TC.pivot(index="sensors", columns="s", values="exact").round(4).to_string())
print("Best m per s:", {s: int(g.loc[g.exact.idxmax(), "sensors"]) for s, g in TC.groupby("s")})
print("Single sensor, n → ∞, cap = s; single sensor at n = 64:", {s: round(shared_succ(64, 1, w, p, s), 4) for s in [.5, .7, .9, 1.]})
print("Max |MC − exact|:", np.abs(TC.MC - TC.exact).max().round(4), "(SE ≤ 0.0011)")
'''),
M(r"""
### 4.4 Part D — two dimensions, unknown shape and orientation (H3)
Torus $[0, 1)^2$, budget $n = 100$, rectangle area $A = 0.005$ (so the bound is $nA = 0.5$), aspect ratios $r \in \{1, 4, 16, 25\}$, and 24 orientations θ in $[0°, 90°)$; by symmetry this range covers all orientations of a rectangle on a square lattice. Designs, each with a uniformly random shift (Cranley–Patterson rotation):
- **square lattice** 10 × 10;
- **rank-1 lattice** $(i/n,\ \{ig/n\})$, with generator $g$ chosen to maximise the minimum toroidal distance;
- **scrambled Sobol** (first 100 points of a 128-point Owen-scrambled sequence, seed 1);
- **random** points, using the exact formula $1 - (1 - A)^n$.

Success is estimated with 40,000 random shifts per (design, shape, orientation); seed 2123.
"""),
C(r'''
rng = np.random.default_rng(2123); n2, A, S = 100, .005, 40000
def tor_min_dist(P):
    d = np.abs(P[:, None, :] - P[None]); d = np.minimum(d, 1 - d); D = np.sqrt((d**2).sum(-1)); np.fill_diagonal(D, 9); return D.min()
rank1 = lambda g: np.c_[np.arange(n2)/n2, (np.arange(n2)*g % n2)/n2]
gbest = max(range(1, n2), key=lambda g: tor_min_dist(rank1(g)))
gg = (np.arange(10) + .5)/10; Xg, Yg = np.meshgrid(gg, gg)
DES = {"square lattice": np.c_[Xg.ravel(), Yg.ravel()], "rank-1 lattice": rank1(gbest), "scrambled Sobol": qmc.Sobol(2, scramble=True, seed=1).random(128)[:n2]}
print("rank-1 generator g =", gbest, "| min toroidal distance:", {k: round(tor_min_dist(P), 4) for k, P in DES.items()})
def succ2(P, a, b, th):
    sh = rng.random((S, 2)); c, s_ = np.cos(th), np.sin(th); hit = np.zeros(S, bool)
    for k in range(0, n2, 20):
        d = (P[k:k + 20][None] + sh[:, None] + .5) % 1 - .5
        uu = c*d[..., 0] + s_*d[..., 1]; vv = -s_*d[..., 0] + c*d[..., 1]; hit |= ((np.abs(uu) <= a/2) & (np.abs(vv) <= b/2)).any(1)
    return hit.mean()
ANG = np.arange(24)*np.pi/48; rowsD = []
for r in [1, 4, 16, 25]:
    a, b = np.sqrt(A*r), np.sqrt(A/r)
    for th in ANG:
        for name, P in DES.items(): rowsD.append(dict(aspect=r, angle_deg=np.degrees(th), design=name, success=succ2(P, a, b, th)))
TD = pd.DataFrame(rowsD); rand_exact = 1 - (1 - A)**n2
summ = TD.groupby(["aspect", "design"]).success.agg(["min", "mean", "max"]).unstack("design")
print(f"Random points (exact, any shape/orientation): {rand_exact:.4f}; bound nA = {n2*A:.3f}")
print("\nTable D — worst / average / best success over 24 orientations"); print(summ.round(3).to_string())
print("\nWorst case below random?:", {(r, d): bool(v < rand_exact) for (r, d), v in TD.groupby(["aspect", "design"]).success.min().items()})
print("Max SE per estimate:", round(np.sqrt(.25/S), 4))
'''),
M(r"""
**Selection-bias check.** The minimum of 24 noisy estimates is biased downwards (the winner's-curse effect of MCI-014). For each design and aspect, the worst orientation is therefore re-estimated with 400,000 *fresh* shifts (seed 2124).
"""),
C(r'''
rng = np.random.default_rng(2124); S = 400000; rowsV = []
for (r, d_), g in TD.groupby(["aspect", "design"]):
    th = np.radians(g.loc[g.success.idxmin(), "angle_deg"]); a, b = np.sqrt(A*r), np.sqrt(A/r); v = succ2(DES[d_], a, b, th)
    rowsV.append(dict(aspect=r, design=d_, worst_angle=round(np.degrees(th), 2), selected_min=g.success.min(), fresh=v, fresh_minus_random=v - rand_exact, z_vs_random=(v - rand_exact)/np.sqrt(v*(1 - v)/S)))
TV = pd.DataFrame(rowsV); S = 40000
print("Table D2 — worst orientation re-estimated on fresh shifts (SE ≈ 0.0008)"); print(TV.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary: worst case over orientations (Part D)."),
C(r'''
print(TD.groupby(["aspect", "design"]).success.min().unstack().assign(random=rand_exact).round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); nn = np.arange(1, 101); w = .03
ax[0].plot(nn, 1 - (1 - w)**nn, label='random exact'); ax[0].plot(nn, np.minimum(nn*w, 1), label='grid exact')
r = rows[rows[:, 1] == w]; ax[0].scatter(r[:, 0], r[:, 2], label='random MC'); ax[0].scatter(r[:, 0], r[:, 3], marker="x", label='grid MC')
ax[0].set(xlabel='point queries', ylabel='detection probability', title='Perfect detection, w = 0.03', ylim=(0, 1.05)); ax[0].legend(fontsize=8)
for p_ in [.2, .5, .8, 1.]:
    k = np.floor(nn*.05); t = nn*.05 - k; l, = ax[1].plot(nn, 1 - (1 - p_)**k*(1 - t*p_), label=f'grid p={p_}'); ax[1].plot(nn, 1 - (1 - .05*p_)**nn, ls='--', color=l.get_color())
ax[1].set(xlabel='point queries', ylabel='detection probability', title='Imperfect hits, w = 0.05 (dashed: random)', ylim=(0, 1.05)); ax[1].legend(fontsize=8)
n3 = np.arange(1, 201); k = np.floor(n3*.05); t = n3*.05 - k
ax[2].plot(n3, np.minimum(n3*.05, 1), label='perfect hits'); ax[2].plot(n3, 1 - .5**k*(1 - t*.5), label='independent failures'); ax[2].plot(n3, .5*np.minimum(n3*.05, 1), label='shared failure')
ax[2].set(xlabel='point queries', ylabel='detection probability', title='Shared failure caps discovery (p = 0.5)', ylim=(0, 1.05)); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-021 as originally executed"); savefig("MCI-021_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — One grid serves every width (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for p_ in [.2, .5, .8, 1.]: ax[0].plot(W, ratio[p_], label=f"p = {p_}")
ax[0].axhline(1, color="grey", ls=":"); ax[0].set_xscale("log"); ax[0].set_xlabel("true width w (unknown to the design)"); ax[0].set_ylabel("grid success ÷ random success"); ax[0].set_title("n = 32: never below 1"); ax[0].legend(fontsize=8)
ax[1].plot(W, grid_succ(32, W, 1.), color="#4C72B0", label="shifted grid, p = 1"); ax[1].plot(W, rand_succ(32, W, 1.), color="#DD8452", label="random, p = 1")
ax[1].plot(W, grid_succ(32, W, .5), color="#4C72B0", ls="--", label="shifted grid, p = 0.5"); ax[1].plot(W, rand_succ(32, W, .5), color="#DD8452", ls="--", label="random, p = 0.5")
ax[1].scatter(TB.w, TB.grid_MC, color="#4C72B0", s=15, zorder=3); ax[1].scatter(TB.w, TB.random_MC, color="#DD8452", s=15, zorder=3)
ax[1].set_xscale("log"); ax[1].set_xlabel("true width w"); ax[1].set_ylabel("detection probability"); ax[1].legend(fontsize=8); ax[1].set_title("Exact curves and MC points (200,000 trials)")
fig.suptitle("Fig. 2 — The shifted grid is minimax for all widths simultaneously"); savefig("MCI-021_fig2_universal")
'''),
interp("F2", I),
M("### Figure 3 — Shared failure and sensor diversity (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); CS = {.5: "#C44E52", .7: "#DD8452", .9: "#55A868", 1.: "#4C72B0"}
for s_, g in TC.groupby("s"): ax[0].plot(g.sensors, g.exact, "o-", color=CS[s_], label=f"s = {s_}"); ax[0].scatter(g.sensors, g.MC, marker="x", color="k", s=20)
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("number of independent sensors m (budget 64 in total)"); ax[0].set_ylabel("detection probability"); ax[0].legend(fontsize=8); ax[0].set_title("Splitting the budget (× = Monte Carlo)")
NN = np.arange(1, 401)
for s_ in [.5, .7, .9]: ax[1].plot(NN, [shared_succ(N_, 1, .05, .5, s_) for N_ in NN], color=CS[s_], label=f"one sensor, s = {s_}"); ax[1].axhline(s_, color=CS[s_], ls=":")
ax[1].set_xlabel("queries with one sensor"); ax[1].set_ylabel("detection probability"); ax[1].legend(fontsize=8); ax[1].set_title("More queries cannot pass the cap s")
fig.suptitle("Fig. 3 — Partially shared failure, w = 0.05, p = 0.5"); savefig("MCI-021_fig3_diversity")
'''),
interp("F3", I),
M("### Figure 4 — Two dimensions, unknown shape and orientation (H3)"),
C(r'''
CD = {"square lattice": "#4C72B0", "rank-1 lattice": "#8172B3", "scrambled Sobol": "#55A868"}
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
for a_, r_ in zip(ax, [1, 4, 16, 25]):
    g = TD[TD.aspect == r_]
    for d_, c_ in CD.items(): gg_ = g[g.design == d_]; a_.plot(gg_.angle_deg, gg_.success, color=c_, marker=".", label=d_)
    a_.axhline(rand_exact, color="#DD8452", ls="--", label="random (exact)"); a_.axhline(.5, color="grey", ls=":", label="bound nA")
    a_.set_title(f"aspect ratio {r_}"); a_.set_xlabel("orientation (degrees)")
ax[0].set_ylabel("detection probability"); ax[0].set_ylim(0, .55); ax[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Fig. 4 — n = 100, area 0.005, 40,000 shifts per point"); savefig("MCI-021_fig4_shapes")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: shared failure caps success at $p$; vanishing width defeats every finite design; the circle analysis does not transfer to a line unchanged. Added: (i) diversity over independent sensors beats extra queries when failure is shared; (ii) in 2-D, a lattice is worse than random for aligned thin targets."),
C(r'''
print(TD[(TD.aspect == 25) & (TD.angle_deg.isin([0, 45]))].pivot(index="angle_deg", columns="design", values="success").assign(random=rand_exact).round(3).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Correct minimax proof with matching upper and lower bounds; exact formulas checked by assertion.
- The convexity argument for imperfect hits; the distinction between a design certificate and a posterior probability of absence.
- Explicit scope (known width, circle, no false positives).

**Findings**
1. *The adaptive case is closed by the original's own argument.* The all-miss-path argument also covers imperfect independent hits.
2. *Width knowledge is unnecessary.* The shifted grid is optimal for every $w$ and $p$ simultaneously, so "unknown width" is no reason to prefer random sampling in 1-D.
3. *Only the two extremes of correlation.* Partial sharing shows the remedy: independent sensors, with an interior optimum.
4. *Dimension and shape.* In 2-D, lattice optimality depends on shape and orientation. This is where the robustness argument for randomisation has force, and a randomised low-discrepancy design gives most of the benefit.
5. *Shared random numbers* across configurations (disclosed in the original).
6. *Text-only audit statement* about MCI-020. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Designs do not use the target's width, shape or orientation |
| Standard baseline | Random points; lattices; scrambled Sobol (randomised QMC) |
| Misses and false discoveries | Misses reported; no false-positive model, as in the original |
| Uncertainty, seeds, saved figures | Exact where possible; MC SE ≤ 0.0025; seeds 21, 2121–2123 |

**Limitations.**
- No false positives; a single target; equal query costs.
- Rectangles only in 2-D; one area and budget.
- The rank-1 generator was chosen by a minimum-distance criterion. Other criteria, or other QMC constructions, may change the 2-D ranking.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Cranley, R., & Patterson, T. N. L. (1976). Randomization of number theoretic methods for multiple integration. *SIAM Journal on Numerical Analysis, 13*(6), 904–914. https://doi.org/10.1137/0713071
- Owen, A. B. (1995). Randomly permuted (t, m, s)-nets and (t, s)-sequences. In H. Niederreiter & P. J.-S. Shiue (Eds.), *Monte Carlo and quasi-Monte Carlo methods in scientific computing* (Lecture Notes in Statistics, Vol. 106; pages cited inconsistently in secondary sources as 299–315 or 299–317). Springer.
- Sobol', I. M. (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Computational Mathematics and Mathematical Physics, 7*(4), 86–112. https://doi.org/10.1016/0041-5553(67)90144-9

**MCI records.** Audit: `quarantine/MCI-021/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-016 and MCI-017 (collective sensing), MCI-019 (coverage before focus).
"""),
]
