from common import *

def cells(I):
    return [
identity("MCI-020", "Boundary of Knowability", "MCI-020_Boundary_of_Knowability.ipynb",
         "When does an observation protocol fail to distinguish two possible worlds, and how many observations does distinguishing them cost?",
         {"pillar": "I — Quantifying ignorance (limits of distinguishability)",
          "provenance": "Stage 20 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-020 asks when two possible worlds $P$ and $Q$ cannot be told apart. For equal priors, the best achievable (Bayes) error is
$$R^* = \tfrac12\bigl(1 - \mathrm{TV}(P, Q)\bigr).$$
The original bounds this error from below with Pinsker's inequality and the KL chain rule, including for adaptive experiments. It verifies the bound in a Gaussian example: $P = N(0, 1)$ against $Q = N(a, 1)$, with $n$ observations.

The original's statements are correct, and its integrity notes are careful: it calls the bound "necessary, not sufficient", the result "protocol-relative", and the adaptive bound "derived, not experimentally verified". Three questions remain open:
1. Is Pinsker the right tool for a "boundary"?
2. Does per-observation KL say which protocol is better?
3. Does the adaptive bound say anything useful about how to *choose* experiments?

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | The Pinsker-based necessary budget stays below $4/a^2$ however small the target error δ, so it cannot express the cost of high confidence. The Bretagnolle–Huber bound (necessary) and the Bhattacharyya bound (sufficient) bracket the exact budget, and both grow like $\log(1/\delta)$. | Test |
| **H2** | Per-observation KL in one direction does not rank protocols by Bayes error: an instrument with larger $D(P\|Q)$ can give a larger error at every $n$. Chernoff information predicts the ranking. | Counterexample |
| **H3** | For an adaptive policy, the transcript chain-rule bound holds (checked on a real policy). But choosing each experiment to maximise KL under the currently favoured world can do worse than either fixed instrument: more transcript KL does not mean less error. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Lower bounds on the Bayes error (necessary conditions; established)
- **Pinsker:** $\mathrm{TV} \le \sqrt{D/2}$, so $R^* \ge \tfrac12\max\bigl(0,\, 1 - \sqrt{D/2}\bigr)$. This bound is **zero for $D \ge 2$**.
- **Bretagnolle–Huber (BH):** $\mathrm{TV} \le \sqrt{1 - e^{-D}}$, so
$$R^* \ge \tfrac12\Bigl(1 - \sqrt{1 - e^{-D}}\Bigr) \ge \tfrac14 e^{-D},$$
  which is never zero (Bretagnolle & Huber, 1979; Tsybakov, 2009).

Because TV is symmetric, $D$ may be taken as $\min\{D(P\|Q),\, D(Q\|P)\}$, a free improvement over the original's one direction.

### 2.2 Upper bound (sufficient condition; established)
Since $\min(p, q) \le \sqrt{pq}$, we have $R^* \le \tfrac12 \mathrm{BC}(P, Q)$, where BC is the Bhattacharyya coefficient. More generally $R^* \le \tfrac12 \exp(-C_s)$ with $C_s = -\log \int p^s q^{1-s}$. For $n$ i.i.d. observations both quantities multiply, so
$$R^* \le \tfrac12 e^{-nC}, \qquad C = \max_s C_s \text{ (Chernoff information).}$$
Chernoff (1952) showed that $C$ is the exact exponential rate: $R^*_n = e^{-nC + o(n)}$ (Kailath, 1967, for the Bhattacharyya case $s = \tfrac12$).

### 2.3 Budgets for target error δ (Gaussian, $D = na^2/2$, $C = a^2/8$)

| Bound | Budget | Type |
|---|---|---|
| Pinsker | $n \ge 4(1 - 2\delta)^2/a^2$ | necessary; at most $4/a^2$ for every δ |
| BH | $n \ge -2\log\bigl(4\delta(1 - \delta)\bigr)/a^2$ | necessary; grows like $2\log(1/\delta)/a^2$ |
| Bhattacharyya | $n \ge 8\log\bigl(1/(2\delta)\bigr)/a^2$ | sufficient |
| Exact | $n = \lceil 4[\Phi^{-1}(1 - \delta)]^2/a^2 \rceil$ | $\approx 8\log(1/\delta)/a^2$ for small δ |

### 2.4 Why KL is the wrong ranking criterion
KL is asymmetric and governs one type of error when the other is held fixed (Stein's lemma). The equal-prior Bayes error is governed by $C$, which is at most $\min\{D(P\|Q), D(Q\|P)\}$. Two instruments can therefore be ranked one way by $D(P\|Q)$ and the other way by $C$.

### 2.5 Adaptive experiments
For a policy $\pi$ choosing actions from the history, the chain rule gives
$$D(P^\pi\|Q^\pi) = \mathbb E_P\Bigl[\sum_t D(P_{a_t}\|Q_{a_t})\Bigr] \le n\kappa_{PQ},$$
and likewise in the other direction. The bound limits every policy, but maximising the transcript KL is not the same as minimising the error. A natural greedy rule chooses the action with the largest KL from the currently favoured world (in the spirit of Chernoff, 1959, which is asymptotically optimal for *sequential* testing with optional stopping). That rule gathers evidence that is most informative *if the favoured world is true*.

*Status: §2.1–2.5 established results; the specific instrument pair and the greedy-policy test are constructed here.*
"""),
M("## 3. Conceptual illustration\nThe Bayes error is half the overlap of the two transcript distributions (shaded). More observations shrink the overlap; a protocol that records only $A = [1, 0]$ leaves it at 100%."),
C(SETUP),
C(r'''
from scipy.stats import norm, binom
from scipy.optimize import minimize_scalar
import scipy; print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6)); x = np.linspace(-4, 6, 800)
for a_, n_, axx in [(1, 1, ax[0]), (1, 9, ax[1])]:
    s = a_*np.sqrt(n_); p, q = norm.pdf(x), norm.pdf(x, s)
    axx.plot(x, p, label="world P"); axx.plot(x, q, label="world Q"); axx.fill_between(x, np.minimum(p, q), alpha=.35, color="grey", label="overlap = 2·Bayes error")
    axx.set_title(f"a = {a_}, n = {n_}: Bayes error {norm.cdf(-s/2):.3f}"); axx.set_xlabel("sufficient statistic √n·mean"); axx.legend(fontsize=8)
ax[2].quiver([0, 0], [0, 0], [1, 0], [0, 1], angles="xy", scale_units="xy", scale=1, color=["#4C72B0", "#C44E52"])
ax[2].text(.55, .07, "recorded A = [1, 0]"); ax[2].text(.04, 1.03, "hidden h = (0, 1)"); ax[2].set_xlim(-.2, 1.4); ax[2].set_ylim(-.2, 1.25); ax[2].set_aspect("equal"); ax[2].set_title("Protocol-relative blindness: overlap 100%")
savefig("MCI-020_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-020 experiment (H0)
Code copied from the original (seed 20; 50,000 labelled trials, shared across configurations), including the budget table and the counterexample checks.
"""),
C(r'''
rng = np.random.default_rng(20)
N = 50000
truth = rng.integers(0, 2, N); z = rng.normal(size=N)
rows = []
for a in [0, .1, .25, .5, 1]:
    for n in [1, 4, 16, 64, 256]:
        score = truth*a*np.sqrt(n) + z
        pred = score > a*np.sqrt(n)/2 if a else np.zeros(N, dtype=bool)
        err = np.mean(pred != truth); exact = norm.cdf(-a*np.sqrt(n)/2); kl = n*a*a/2
        lower = .5*max(0, 1 - np.sqrt(kl/2)); se = np.sqrt(exact*(1 - exact)/N)
        rows.append((a, n, kl, err, exact, lower, se))
df = pd.DataFrame(rows, columns=['a', 'n', 'KL', 'MC', 'exact', 'Pinsker', 'MC_SE'])
assert np.all(df.exact + 1e-14 >= df.Pinsker)
assert np.all(abs(df.MC - df.exact) <= 5*df.MC_SE + 1/N)
print(df.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
print('max absolute MC deviation:', abs(df.MC - df.exact).max())
delta = .05
cost = pd.DataFrame([(a, int(np.ceil(4*(1 - 2*delta)**2/a**2)), int(np.ceil(4*norm.ppf(1 - delta)**2/a**2))) for a in [.1, .25, .5, 1]], columns=['a', 'Pinsker necessary n', 'Exact necessary and sufficient n'])
print(cost.to_string(index=False))
A = np.array([[1., 0.]]); h = np.array([0., 1.]); Anew = np.eye(2)
assert np.array_equal(A@h, A@np.zeros(2))
print('Original observable separation:', np.linalg.norm(A@h))
print('Expanded observable separation:', np.linalg.norm(Anew@h))
print('Unequal-prior optimal error with identical distributions:', min(.99, .01))
print('Exact Gaussian error at KL=2:', norm.cdf(-1))
'''),
M(r"""
### 4.2 Part B — necessary and sufficient budgets across target errors (H1)
Exact computation, no randomness. Gaussian shift $a = 0.5$ (so $D = n/8$, $C = n/32$). Target errors δ from 0.2 to $10^{-6}$.
"""),
C(r'''
def pinsker(D): return .5*np.maximum(0, 1 - np.sqrt(D/2))
def bh(D): return .5*(1 - np.sqrt(1 - np.exp(-D)))
a = .5; rows = []
for d_ in [.2, .1, .05, .01, 1e-3, 1e-4, 1e-6]:
    rows.append(dict(delta=d_, Pinsker_necessary=int(np.ceil(4*(1 - 2*d_)**2/a**2)), BH_necessary=int(np.ceil(-2*np.log(4*d_*(1 - d_))/a**2)),
                     exact=int(np.ceil(4*norm.ppf(1 - d_)**2/a**2)), Bhattacharyya_sufficient=int(np.ceil(8*np.log(1/(2*d_))/a**2))))
RB = pd.DataFrame(rows)
RB["exact/BH"] = (RB.exact/RB.BH_necessary).round(2); RB["Bhatt./exact"] = (RB.Bhattacharyya_sufficient/RB.exact).round(2)
print("Table B — Budgets for Bayes error ≤ δ, Gaussian shift a = 0.5"); print(RB.to_string(index=False))
# sanity: the bounds bracket the exact error on a grid of n
ns = np.arange(1, 2001); ex = norm.cdf(-a*np.sqrt(ns)/2); D = ns*a*a/2
assert np.all(ex >= bh(D) - 1e-15) and np.all(ex >= pinsker(D) - 1e-15) and np.all(ex <= .5*np.exp(-ns*a*a/8) + 1e-15)
print("Check on n = 1..2000: Pinsker ≤ exact, BH ≤ exact ≤ ½·exp(−n·a²/8) — all True")
'''),
M(r"""
### 4.3 Part C — KL does not rank instruments (H2)
Two instruments, both able to separate the worlds:
- **G:** Gaussian, $N(0, 1)$ under P versus $N(2, 1)$ under Q;
- **B:** Bernoulli, $p = 0.5$ under P versus $q = 0.999$ under Q.

The exact Bayes error with $n$ i.i.d. uses of each instrument is computed analytically (G) and by binomial summation (B). Chernoff information is found by one-dimensional minimisation.
"""),
C(r'''
aG, p0, q0 = 2., .5, .999
def kl_b(p, q): return p*np.log(p/q) + (1 - p)*np.log((1 - p)/(1 - q))
def chern_b(p, q):
    r = minimize_scalar(lambda s: np.log(p**s*q**(1 - s) + (1 - p)**s*(1 - q)**(1 - s)), bounds=(0, 1), method="bounded"); return -r.fun
def err_b(n): k = np.arange(n + 1); return .5*np.minimum(binom.pmf(k, n, p0), binom.pmf(k, n, q0)).sum()
INST = pd.DataFrame([dict(instrument="G: N(0,1) vs N(2,1)", D_PQ=aG**2/2, D_QP=aG**2/2, Chernoff=aG**2/8),
                     dict(instrument="B: Bern(0.5) vs Bern(0.999)", D_PQ=kl_b(p0, q0), D_QP=kl_b(q0, p0), Chernoff=chern_b(p0, q0))]).set_index("instrument")
print("Table C1 — Per-observation information (nats)"); print(INST.round(4).to_string())
nsC = np.arange(1, 21); eG = norm.cdf(-aG*np.sqrt(nsC)/2); eB = np.array([err_b(n) for n in nsC])
RC = pd.DataFrame(dict(n=nsC, error_G=eG, error_B=eB, B_worse=eB > eG))
print("\nTable C2 — Exact Bayes error, equal priors"); print(RC[RC.n.isin([1, 2, 3, 4, 6, 8, 12, 16, 20])].to_string(index=False, float_format=lambda v: f"{v:.2e}"))
print("B worse than G at every n = 1..20:", bool(RC.B_worse.all()))
'''),
M(r"""
### 4.4 Part D — adaptive instrument choice (H3)
Seed 2021; 400,000 trials per horizon; equal priors; MAP decision on the full log-likelihood ratio after $n$ steps. Each step uses one instrument (G or B), chosen by one of four policies:
- **always G**;
- **always B**;
- **greedy-KL:** use the instrument with the larger KL from the currently favoured world to the other one (B if P is favoured or tied, since $D(P\|Q)$ is 2.76 for B against 2 for G; otherwise G);
- **contrarian:** the opposite choice.

Reported: Bayes error with its standard error, and the Monte Carlo estimate of the transcript KLs $D(P^\pi\|Q^\pi)$ and $D(Q^\pi\|P^\pi)$, from the chain rule. These are compared with the chain-rule bound $n\kappa$ and with the BH lower bound evaluated at both the policy's own transcript KL and $n\kappa$.
"""),
C(r'''
rng = np.random.default_rng(2021); ND = 400000
KLG, KLB = (aG**2/2, aG**2/2), (kl_b(p0, q0), kl_b(q0, p0)); kap_PQ, kap_QP = max(KLG[0], KLB[0]), max(KLG[1], KLB[1])
def run_policy(policy, n):
    t = rng.integers(0, 2, ND).astype(bool); L = np.zeros(ND); kpq = np.zeros(ND); kqp = np.zeros(ND)
    for _ in range(n):
        useG = {"always G": np.ones(ND, bool), "always B": np.zeros(ND, bool), "greedy-KL": L > 0, "contrarian": L <= 0}[policy]
        x = rng.normal(size=ND) + aG*t; lg = aG*x - aG**2/2
        y = rng.random(ND) < np.where(t, q0, p0); lb = np.where(y, np.log(q0/p0), np.log((1 - q0)/(1 - p0)))
        L += np.where(useG, lg, lb); kpq += np.where(useG, KLG[0], KLB[0]); kqp += np.where(useG, KLG[1], KLB[1])
    err = np.mean((L > 0) != t)
    return err, np.sqrt(err*(1 - err)/ND), kpq[~t].mean(), kqp[t].mean()
POLD = ["always G", "always B", "greedy-KL", "contrarian"]; rows = []
for n in [1, 2, 3, 4, 6, 8, 12]:
    for pol in POLD:
        e, se, dpq, dqp = run_policy(pol, n)
        rows.append(dict(n=n, policy=pol, error=e, SE=se, D_PQ=dpq, D_QP=dqp, BH_own=bh(min(dpq, dqp)), BH_chain=bh(n*min(kap_PQ, kap_QP))))
RD = pd.DataFrame(rows)
print("Table D1 — Bayes error (MAP) by policy"); print(RD.pivot(index="n", columns="policy", values="error")[POLD].to_string(float_format=lambda v: f"{v:.4f}"))
print("\nTable D2 — Transcript KL estimates (nats): D(P^π||Q^π) / D(Q^π||P^π)")
print(RD.assign(KL=RD.D_PQ.round(2).astype(str) + " / " + RD.D_QP.round(2).astype(str)).pivot(index="n", columns="policy", values="KL")[POLD].to_string())
print(f"\nκ_PQ = {kap_PQ:.4f}, κ_QP = {kap_QP:.4f}")
print("Chain rule D(P^π||Q^π) ≤ nκ_PQ and D(Q^π||P^π) ≤ nκ_QP for all rows:", bool(((RD.D_PQ <= RD.n*kap_PQ + 1e-9) & (RD.D_QP <= RD.n*kap_QP + 1e-9)).all()))
print("Error ≥ BH(own transcript KL) − 3 SE for all rows:", bool((RD.error >= RD.BH_own - 3*RD.SE).all()))
print("Error ≥ BH(n·min κ) − 3 SE for all rows:", bool((RD.error >= RD.BH_chain - 3*RD.SE).all()))
print("Max SE:", RD.SE.max().round(5))
exactG = norm.cdf(-aG*np.sqrt(RD[RD.policy == "always G"].n.values)/2); exactB = np.array([err_b(n) for n in RD[RD.policy == "always B"].n])
print("Max |MC − exact|/SE for fixed policies:", np.round(max(np.max(np.abs(RD[RD.policy == 'always G'].error.values - exactG)/RD[RD.policy == 'always G'].SE.values),
                                                       np.max(np.abs(RD[RD.policy == 'always B'].error.values - exactB)/RD[RD.policy == 'always B'].SE.values)), 2))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary at n = 4 (Part D):"),
C(r'''
print(RD[RD.n == 4].set_index("policy").loc[POLD, ["error", "SE", "D_PQ", "D_QP"]].round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a in [.1, .25, .5, 1]:
    t = df[df.a == a]; l, = ax[0].plot(t.n, t.exact, label=f'a={a}'); ax[0].scatter(t.n, t.MC, s=18, color=l.get_color())
ax[0].set(xscale='log', xlabel='observations n', ylabel='Bayes error', title='Exact curves (lines) and MC points'); ax[0].legend(fontsize=8)
k = np.linspace(0, 8, 400); ax[1].plot(k, norm.cdf(-np.sqrt(k/2)), label='exact Gaussian'); ax[1].plot(k, pinsker(k), label='Pinsker lower bound')
ax[1].set(xlabel='transcript KL (nats)', ylabel='error', title='Original: the necessary bound can be loose'); ax[1].legend(fontsize=8)
ax[2].loglog(cost.a, cost.iloc[:, 1], 'o-', label='Pinsker necessary'); ax[2].loglog(cost.a, cost.iloc[:, 2], 's-', label='exact'); ax[2].set(xlabel='signal separation a', ylabel='observations', title='Budget for 5% error'); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-020 as originally executed"); savefig("MCI-020_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Bounds and budgets (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); K = np.linspace(.01, 12, 600)
ax[0].semilogy(K, norm.cdf(-np.sqrt(K/2)), color="k", lw=2, label="exact Gaussian error")
ax[0].semilogy(K, np.where(pinsker(K) > 0, pinsker(K), np.nan), label="Pinsker (necessary)"); ax[0].semilogy(K, bh(K), label="Bretagnolle–Huber (necessary)")
ax[0].semilogy(K, .5*np.exp(-K/4), ls="--", label="Bhattacharyya (sufficient)"); ax[0].axvline(2, color="grey", ls=":"); ax[0].text(2.1, 3e-4, "Pinsker = 0 for KL ≥ 2", fontsize=8)
ax[0].set_xlabel("transcript KL D = n·a²/2 (nats)"); ax[0].set_ylabel("Bayes error (log)"); ax[0].legend(fontsize=8); ax[0].set_title("Lower and upper bounds, Gaussian shift")
for c_, lab in [("Pinsker_necessary", "Pinsker (necessary)"), ("BH_necessary", "BH (necessary)"), ("exact", "exact"), ("Bhattacharyya_sufficient", "Bhattacharyya (sufficient)")]:
    ax[1].loglog(RB.delta, RB[c_], "o-", label=lab, color="k" if c_ == "exact" else None, lw=2 if c_ == "exact" else 1.2)
ax[1].invert_xaxis(); ax[1].set_xlabel("target error δ"); ax[1].set_ylabel("observations n (a = 0.5)"); ax[1].legend(fontsize=8); ax[1].set_title("Budget to reach error ≤ δ")
fig.suptitle("Fig. 2 — Pinsker saturates; BH and Bhattacharyya bracket the exact budget"); savefig("MCI-020_fig2_bounds")
'''),
interp("F2", I),
M("### Figure 3 — KL versus Chernoff ranking of instruments (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].semilogy(nsC, eG, "o-", color="#4C72B0", label=f"G: D(P‖Q) = {INST.D_PQ.iloc[0]:.2f}, C = {INST.Chernoff.iloc[0]:.3f}")
ax[0].semilogy(nsC, eB, "s-", color="#DD8452", label=f"B: D(P‖Q) = {INST.D_PQ.iloc[1]:.2f}, C = {INST.Chernoff.iloc[1]:.3f}")
ax[0].set_xlabel("observations n"); ax[0].set_ylabel("exact Bayes error (log)"); ax[0].legend(fontsize=8); ax[0].set_title("Larger D(P‖Q) but larger error at every n")
w = .25; xs = np.arange(3); lab = ["D(P‖Q)", "D(Q‖P)", "Chernoff C"]
ax[1].bar(xs - w/2, INST.iloc[0][["D_PQ", "D_QP", "Chernoff"]], w, color="#4C72B0", label="G"); ax[1].bar(xs + w/2, INST.iloc[1][["D_PQ", "D_QP", "Chernoff"]], w, color="#DD8452", label="B")
ax[1].set_xticks(xs, lab); ax[1].set_ylabel("nats per observation"); ax[1].legend(); ax[1].set_title("Three ways to measure one instrument")
fig.suptitle("Fig. 3 — Per-observation KL is not a ranking criterion for Bayes error"); savefig("MCI-020_fig3_instruments")
'''),
interp("F3", I),
M("### Figure 4 — Adaptive instrument choice (H3)"),
C(r'''
COLD = {"always G": "#4C72B0", "always B": "#DD8452", "greedy-KL": "#C44E52", "contrarian": "#55A868"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
gG = RD[RD.policy == "always G"].set_index("n")
for p in POLD:
    g = RD[RD.policy == p].set_index("n"); r = g.error/gG.error; rse = r*np.sqrt((g.SE/g.error)**2 + (gG.SE/gG.error)**2*(p != "always G"))
    ax[0].errorbar(g.index, r, yerr=2*rse, marker="o", color=COLD[p], label=p, capsize=2); ax[1].plot(g.index, g.D_PQ, marker="o", color=COLD[p], label=p)
g = RD[RD.policy == "always G"]
ax[0].set_xlabel("horizon n"); ax[0].set_ylabel("Bayes error ÷ error of always G (±2 SE)"); ax[0].legend(fontsize=8); ax[0].set_title("Error relative to always G (all rows also satisfy the BH bound)")
ax[1].plot(g.n, g.n*kap_PQ, "k:", label="chain-rule bound n·κ_PQ"); ax[1].set_xlabel("horizon n"); ax[1].set_ylabel("D(P^π ‖ Q^π) (nats)"); ax[1].legend(fontsize=8); ax[1].set_title("Transcript KL under P")
fig.suptitle("Fig. 4 — 400,000 trials per point; most transcript KL ≠ least error"); savefig("MCI-020_fig4_adaptive")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's three counterexamples remain valid: protocol blindness with $A = [1, 0]$; the role of equal priors; and Pinsker vanishing at KL ≥ 2 while the exact error stays positive. Added here: (i) BH and Bhattacharyya close the gap left by the third one; (ii) instrument B has more KL yet always more error; (iii) the greedy-KL adaptive policy loses to both fixed instruments."),
C(r'''
print(RD[RD.n.isin([4, 8, 12])].pivot(index="n", columns="policy", values="error")[POLD].round(4).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1; original 3.13.5, 2.3.5, 1.17.0) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Exact Bayes-error identity checked against Monte Carlo, with assertions.
- Clear separation of necessary and sufficient conditions; explicit assumptions (equal priors, fixed horizon, common policy randomisation).
- Honest scope: the adaptive bound is labelled "derived, not experimentally verified", and the shared random numbers are disclosed.

**Findings**
1. *Pinsker is the weakest available necessary bound.* It is vacuous for D ≥ 2, so its budget never exceeds $4/a^2$. BH gives a necessary budget growing with $\log(1/\delta)$.
2. *No sufficient bound was given.* The Bhattacharyya/Chernoff bound supplies one; together with BH it brackets the exact budget within a factor of about 4.
3. *One-directional KL.* Using $\min\{D(P\|Q), D(Q\|P)\}$ is valid and tighter; but neither direction ranks protocols, whereas Chernoff information does.
4. *Adaptive bound untested.* It is now checked on four real policies; it holds, and it also shows that KL-greedy experiment choice can be counterproductive at a fixed horizon.
5. *Minor.* Configurations with equal $a\sqrt n$ share identical MC values because the random numbers are shared. This is disclosed in the original but makes 25 rows look like more evidence than they are.
6. *Text-only audit statement* about MCI-019. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Policies use only their own past observations |
| Standard baseline | Fixed-instrument designs; established bounds (BH, Bhattacharyya, Chernoff) |
| Misses and false discoveries | Equal-prior Bayes error counts both error types |
| Uncertainty, seeds, saved figures | Exact where possible; MC with SE ≤ 0.0008; seeds 20, 2021 |

**Limitations.**
- Two simple hypotheses only; composite or unknown worlds (MCI-015, MCI-017) are not covered.
- Equal priors; fixed horizon.
- One instrument pair; one greedy rule. It is not shown that the greedy rule is bad in general, nor what the optimal adaptive policy is.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Bretagnolle, J., & Huber, C. (1979). Estimation des densités : risque minimax. *Zeitschrift für Wahrscheinlichkeitstheorie und verwandte Gebiete, 47*, 119–137. https://doi.org/10.1007/BF00535278
- Chernoff, H. (1952). A measure of asymptotic efficiency for tests of a hypothesis based on the sum of observations. *The Annals of Mathematical Statistics, 23*(4), 493–507. https://doi.org/10.1214/aoms/1177729330
- Chernoff, H. (1959). Sequential design of experiments. *The Annals of Mathematical Statistics, 30*(3), 755–770. https://doi.org/10.1214/aoms/1177706205
- Kailath, T. (1967). The divergence and Bhattacharyya distance measures in signal selection. *IEEE Transactions on Communication Technology, 15*(1), 52–60. https://doi.org/10.1109/TCOM.1967.1089532
- Tsybakov, A. B. (2009). *Introduction to nonparametric estimation*. Springer.

**MCI records.** Audit: `quarantine/MCI-020/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-007 (distinguishability), MCI-011 (information bounds), MCI-018 (blind spots).
"""),
]
