from common import *

def cells(I):
    return [
identity("MCI-026", "Universal Structural Basis", "MCI-026_Universal_Structural_Basis.ipynb",
         "Can a reusable library of mathematical structures reduce the description cost of a collection of laws, and what does a richer library hide?",
         {"pillar": "III — Expanding knowledge (reusable structural libraries)",
          "provenance": "Stage 26 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-026 asks whether a library of 8 atoms ($1, x, x^2, x^3, \sin\pi x, \cos\pi x, e^x, \tanh x$) shortens the description of a corpus of laws. It defines four explicit fixed-length codes:
- **dense:** every coefficient coded;
- **sparse:** a support mask per law;
- **shared atoms:** a corpus-level mask of active atoms;
- **shared templates:** a table of distinct supports, plus an index per law.

It derives exact savings formulas and confirms them on synthetic corpora. A second experiment fits the 8 atoms to an out-of-library quartic and gets a test RMSE of $1.2 \times 10^{-4}$. The original notes, correctly, that this is not proof of membership, and proves non-membership analytically.

The original's own proposed next step is to *learn* a library on training laws and test it on held-out laws, charging the library cost. It also notes that the near-perfect quartic fit is not evidence; what that fit means for discovery is left open.

**Literature check.** Two-part codes with a charged "model" cost are minimum description length (MDL; Rissanen, 1978; Grünwald, 2007). Learning a shared basis is dictionary learning; finding structure in a function library is sparse identification (SINDy, MCI-010). None of the original's coding results is new, as it states itself.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Held-out compression.* A template library selected on training laws by minimising their two-part code length always looks at least as good in-sample. It compresses even a corpus with *no* repeated structure, which is in-sample optimism. On held-out laws it saves bits only when template frequencies are genuinely skewed *and* stable; under a distribution shift it costs bits relative to the sparse code. | Test |
| **H2** | *A richer library hides ignorance.* With the 8-atom library, the missing $x^4$ structure is undetectable by a lack-of-fit test once the noise SD is about $10^{-3}$ or more, and the fitted coefficients are meaningless (norm ≈ 43 against 1.1 for the true law). A plain cubic library, which is less expressive, detects the gap at every noise level tested. The 8-atom fit predicts well near the data and fails in extrapolation. | Test |
| **H3** | *Coefficient precision.* Structural sharing saves at most 8 bits per law (the support mask). Once coefficients are coded to the precision real data require (for example ½·log₂ n bits per parameter for n observations, in MDL), the share of the description that a library can save shrinks well below the original's 30–40%. | Analysis |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original codes (established)
For $N$ laws over $d = 8$ atoms with $s$ nonzero coefficients and 4 bits per coefficient:
- sparse: $8N + 4s$;
- shared atoms: $8 + kN + 4s$;
- templates: $8 + 8K + \lceil\log_2 K\rceil N + 4s$.

Savings relative to sparse are $N(8 - k) - 8$ and $N(8 - \lceil\log_2 K\rceil) - 8 - 8K$.

### 2.2 Learned library with escape (H1)
A library of $K$ templates is chosen on training laws. Each held-out law is coded with a 1-bit flag, followed by either a $\lceil\log_2 K\rceil$-bit index (if its support is in the library) or an 8-bit mask (escape). With the library charged once:
$$L_{\mathrm{lib}} = 8 + 8K + \sum_{\text{test laws}}\bigl(1 + \text{index or mask bits}\bigr) + 4s.$$
$K$ (and which templates) is chosen by minimising the *training* code length, a two-part MDL choice. Because the choice uses the training laws, its in-sample length is optimistically biased (the same selection effect as MCI-014). Only held-out length measures generalisation.

### 2.3 Expressiveness and detectability (H2)
With noise SD σ and a library $X$ of $p$ atoms, the lack-of-fit test rejects when $\mathrm{RSS}/\sigma^2 > \chi^2_{n-p,\,0.95}$. A missing structure $g$ produces noncentrality $\|(I - H)g\|^2/\sigma^2$, where $H$ is the hat matrix. A richer library makes $\|(I - H)g\|$ smaller, so the same gap becomes harder to detect. The library's fit to $g$ also forces large compensating coefficients when the atoms are nearly collinear (condition number 3.6 × 10⁴). This is a statement about the *library*, not about noise.

### 2.4 Share of savings (H3)
A 2-term law costs $8 + 2b$ bits in the sparse code with $b$ bits per coefficient. Sharing replaces the 8-bit mask by at least 0 bits, so the maximal fractional saving is
$$\frac{8}{8 + 2b}.$$
In MDL, a real coefficient estimated from $n$ observations needs about ½·log₂ n bits of precision (Rissanen, 1978), plus bits for its magnitude.

*Status: §2.1–2.4 established; the specific comparisons are evaluated here.*
"""),
M("## 3. Conceptual illustration\nLeft: two-part code length = library cost + data cost. Right: a richer library leaves a smaller residual for a missing structure, so less of it is visible above noise."),
C(SETUP),
C(r'''
import platform
from itertools import combinations
from scipy.stats import chi2
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8)); Ks = np.arange(0, 29)
ax[0].bar(Ks, 8 + 8*Ks, color="#999999", label="library cost 8 + 8K"); ax[0].bar(Ks, 64*8*np.exp(-Ks/5) + 64*np.log2(Ks + 1), bottom=8 + 8*Ks, color="#4C72B0", alpha=.7, label="data cost (illustrative)")
ax[0].set_xlabel("templates in library K"); ax[0].set_ylabel("bits"); ax[0].legend(fontsize=8); ax[0].set_title("Two-part code: model + data")
xx = np.linspace(-1, 1, 200); ax[1].plot(xx, xx**4 + .5*xx, color="k", label="true law x⁴ + 0.5x")
for D_, col, lab in [(lambda x: np.column_stack([np.ones_like(x), x, x*x, x**3]), "#DD8452", "cubic library fit"), (lambda x: np.column_stack([np.ones_like(x), x, x*x, x**3, np.sin(np.pi*x), np.cos(np.pi*x), np.exp(x), np.tanh(x)]), "#4C72B0", "8-atom library fit")]:
    b_ = np.linalg.lstsq(D_(np.linspace(-1, 1, 41)), np.linspace(-1, 1, 41)**4 + .5*np.linspace(-1, 1, 41), rcond=None)[0]; ax[1].plot(xx, D_(xx)@b_, "--", color=col, label=lab)
ax[1].legend(fontsize=8); ax[1].set_xlabel("x"); ax[1].set_title("Missing x⁴: visible to one library, hidden by the other")
savefig("MCI-026_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-026 experiment (H0)
Code copied from the original (seed 26), with plot commands moved to Figure 1.
"""),
C(r'''
print('Python', platform.python_version(), 'NumPy', np.__version__)
rng = np.random.default_rng(26)
registry = ['1', 'x', 'x²', 'x³', 'sin(πx)', 'cos(πx)', 'exp(x)', 'tanh(x)']
def costs(support):
    N, d = support.shape; s = int(support.sum()); k = int(support.any(axis=0).sum()); K = len(np.unique(support, axis=0)); idx = int(np.ceil(np.log2(K)))
    return np.array([5*d*N, d*N + 4*s, d + k*N + 4*s, 8 + d*K + idx*N + 4*s]), k, K
pairs = np.array(list(combinations(range(8), 2)))
def corpus(kind, N):
    if kind == 'shared atoms': pool = np.array([[0, 1], [0, 2], [1, 2]])
    elif kind == 'repeated templates': pool = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    else: pool = pairs
    S = np.zeros((N, 8), bool); S[np.arange(N)[:, None], pool[rng.integers(len(pool), size=N)]] = True
    return S
labels = ['Dense', 'Sparse', 'Shared atoms', 'Shared templates']
for name, pool in [('shared atoms', np.array([[0, 1], [0, 2], [1, 2]])), ('repeated templates', np.array([[0, 1], [2, 3], [4, 5], [6, 7]])), ('diverse', pairs)]:
    S = np.zeros((56, 8), bool); S[np.arange(56)[:, None], pool[np.arange(56) % len(pool)]] = True
    L, k, K = costs(S); print(name, 'k=', k, 'K=', K, 'bits=', L.tolist())
    assert L[1] - L[2] == 56*(8 - k) - 8
sizes = [1, 4, 8, 16, 32, 56, 128]; kinds = ['shared atoms', 'repeated templates', 'diverse']; R = 1000
results = {}
for kind in kinds:
    for N in sizes:
        results[kind, N] = np.stack([costs(corpus(kind, N))[0] for _ in range(R)])
        z = results[kind, N]; assert np.all(z >= 0)
for kind in kinds:
    z = results[kind, 56]; print(kind, 'mean bits', np.round(z.mean(0), 3), 'shared/template win vs sparse', np.round((z[:, 2:] < z[:, 1, None]).mean(0), 4))
print('Independent generated corpora:', len(kinds)*len(sizes)*R)
def design(x): return np.column_stack([np.ones_like(x), x, x*x, x**3, np.sin(np.pi*x), np.cos(np.pi*x), np.exp(x), np.tanh(x)])
x = np.linspace(-1, 1, 41); z = np.linspace(-1, 1, 1001) + 0.00013; X = design(x); Z = design(z)
print('Condition number:', np.linalg.cond(X))
fits = {}
for name, f in zip(['In-registry', 'Quartic outside registry'], [lambda x: 2*x - x*x, lambda x: x**4]):
    beta = np.linalg.lstsq(X, f(x), rcond=None)[0]; fit = Z@beta; err = np.sqrt(np.mean((fit - f(z))**2)); fits[name] = (f, fit)
    print(name, 'test RMSE', err, 'max abs error', np.max(np.abs(fit - f(z))))
t = np.array([-1., 0., 1.]); f = lambda x: x*x; g = lambda x: x*x + x*(x - 1)*(x + 1)
assert np.array_equal(f(t), g(t)); print('Identical training samples; gap at x=.5:', g(.5) - f(.5))
'''),
M(r"""
### 4.2 Part B — learned template library on held-out laws (H1)
Seed 2621; 300 replicates per cell.
- **Laws:** 2-term laws whose support is one of the 28 atom pairs, drawn with Zipf frequencies $\propto r^{-a}$ for $a \in \{0, 1, 2\}$ ($a = 0$ is the original's "diverse" corpus).
- **Library:** chosen on 64 training laws (top-$K$ templates by count, $K$ chosen by minimal training code length).
- **Evaluation:** on $N_{\mathrm{test}} \in \{8, 32, 128\}$ held-out laws from the same distribution or after a *shift* (template frequencies randomly permuted).

All codes charge the library and 4 bits per coefficient. Bits per law are reported, so lower is better; the sparse code is always 16.
"""),
C(r'''
def zipf(a): w = 1/np.arange(1, 29)**a; return w/w.sum()
def learned_library(tr):
    cnt = np.bincount(tr, minlength=28); order = np.argsort(-cnt, kind="stable"); best = None
    for K_ in range(0, 29):
        lib = set(order[:K_].tolist()); idx_ = int(np.ceil(np.log2(K_))) if K_ > 1 else 0
        L_ = 8 + 8*K_ + sum((1 + idx_) if t_ in lib else 9 for t_ in tr) + 8*len(tr)
        if best is None or L_ < best[0]: best = (L_, K_, lib, idx_)
    return best
def lib_bits(te, lib, K_, idx_): return 8 + 8*K_ + sum((1 + idx_) if t_ in lib else 9 for t_ in te) + 8*len(te)
rng = np.random.default_rng(2621); rowsB = []
for a_ in [0, 1, 2]:
    for shift in [False, True]:
        for Nte in [8, 32, 128]:
            for _ in range(300):
                p_ = zipf(a_); tr = rng.choice(28, 64, p=p_); q_ = p_[rng.permutation(28)] if shift else p_; te = rng.choice(28, Nte, p=q_)
                Ltr, K_, lib, idx_ = learned_library(tr); Lte = lib_bits(te, lib, K_, idx_)
                rowsB.append(dict(zipf_a=a_, shift=shift, N_test=Nte, K=K_, in_sample=Ltr/64, held_out=Lte/Nte, sparse=16., held_out_wins=Lte/Nte < 16, in_sample_wins=Ltr/64 < 16))
TB = pd.DataFrame(rowsB)
summB = TB.groupby(["zipf_a", "shift", "N_test"]).agg(K=("K", "mean"), in_sample=("in_sample", "mean"), held_out=("held_out", "mean"), win_in_sample=("in_sample_wins", "mean"), win_held_out=("held_out_wins", "mean"))
print("Table B — bits per law (sparse code = 16.00)"); print(summB.round(3).to_string())
print("Max SE of held-out mean bits/law:", round(TB.groupby(["zipf_a", "shift", "N_test"]).held_out.std(ddof=1).max()/np.sqrt(300), 3))
'''),
M(r"""
### 4.3 Part C — does the library reveal a missing structure? (H2)
Seed 2622. True law $x^4 + 0.5x$ at the original's 41 equally spaced points on $[-1, 1]$, with Gaussian noise of known SD $\sigma \in \{10^{-5}, 10^{-4}, 3\times10^{-4}, 10^{-3}, 10^{-2}, 5\times10^{-2}\}$; 4,000 trials each. Three libraries:
- **8-atom** (original);
- **cubic** ($1, x, x^2, x^3$);
- **cubic + x⁴** (contains the truth; a control).

Reported:
- lack-of-fit rejection rate (χ², 5%);
- coefficient norm (truth: ‖(0, 0.5, 0, 0, 1)‖ = 1.12);
- prediction error inside the range;
- extrapolation error at x = 1.5, 2 and 3.
"""),
C(r'''
def d8(x_): return design(x_)
def d4(x_): return np.column_stack([np.ones_like(x_), x_, x_*x_, x_**3])
def d5(x_): return np.column_stack([np.ones_like(x_), x_, x_*x_, x_**3, x_**4])
LIBS = {"8-atom (original)": d8, "cubic": d4, "cubic + x⁴ (control)": d5}; ftrue = lambda x_: x_**4 + .5*x_
rng = np.random.default_rng(2622); rowsC = []; xe = np.array([1.5, 2., 3.]); zin = np.linspace(-1, 1, 1001)
for s_ in [1e-5, 1e-4, 3e-4, 1e-3, 1e-2, 5e-2]:
    Y = ftrue(x) + rng.normal(0, s_, (4000, 41))
    for nm, D_ in LIBS.items():
        X_ = D_(x); Pm = np.linalg.pinv(X_); B_ = Y@Pm.T; rss = ((Y - B_@X_.T)**2).sum(1); p_ = X_.shape[1]
        ext = np.abs(B_@D_(xe).T - ftrue(xe)).mean(0)
        rowsC.append(dict(sigma=s_, library=nm, reject_lack_of_fit=(rss/s_**2 > chi2.ppf(.95, 41 - p_)).mean(), coef_norm=np.linalg.norm(B_, axis=1).mean(),
                          rmse_in_range=np.sqrt(((B_@D_(zin).T - ftrue(zin))**2).mean(1)).mean(), err_x1_5=ext[0], err_x2=ext[1], err_x3=ext[2]))
TC = pd.DataFrame(rowsC)
print("Table C1 — lack-of-fit rejection rate (5% test)"); print(TC.pivot(index="sigma", columns="library", values="reject_lack_of_fit").round(3).to_string())
print("\nTable C2 — at σ = 0.001: coefficients, in-range and extrapolation error"); print(TC[TC.sigma == 1e-3].set_index("library")[["coef_norm", "rmse_in_range", "err_x1_5", "err_x2", "err_x3"]].round(4).to_string())
b8 = np.linalg.lstsq(d8(x), ftrue(x), rcond=None)[0]; print("\nNoise-free 8-atom coefficients:", dict(zip(registry, np.round(b8, 2))))
'''),
M(r"""
### 4.4 Part D — share of the description a library can save (H3)
Exact arithmetic for 2-term laws:
- maximal saving fraction $8/(8 + 2b)$ for $b$ coefficient bits;
- MDL precision ½·log₂ n bits per coefficient for $n$ observations, plus 4 bits for sign and magnitude range (illustrative).
"""),
C(r'''
rowsD = []
for b_ in [4, 8, 12, 16, 24, 32]: rowsD.append(dict(coef_bits=b_, sparse_bits_per_law=8 + 2*b_, max_saving_bits=8, max_saving_share=8/(8 + 2*b_)))
TDa = pd.DataFrame(rowsD); print("Table D1 — maximal share of a 2-term law's code that structural sharing can remove"); print(TDa.round(3).to_string(index=False))
rowsD2 = []
for n_ in [41, 100, 1000, 10**4, 10**6]:
    b_ = 4 + .5*np.log2(n_); rowsD2.append(dict(observations=n_, coef_bits_MDL=b_, max_saving_share=8/(8 + 2*b_)))
print("\nTable D2 — with MDL coefficient precision ½·log₂ n + 4 bits (illustrative)"); print(pd.DataFrame(rowsD2).round(3).to_string(index=False))
print("\nOriginal setting (4-bit coefficients), best case (shared templates, K = 1, N large): saving share →", round(8/16, 3), "; at N = 56, 'shared atoms' corpus:", round(1 - 592/896, 3))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Part B (held-out bits per law; sparse = 16):"),
C(r'''
print(summB["held_out"].unstack("N_test").round(2).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
for a, kind in zip(ax[:3], kinds):
    for j, label in enumerate(labels): a.plot(sizes, [results[kind, N][:, j].mean()/N for N in sizes], marker='o', label=label)
    a.set(title=kind, xlabel='Number of laws', yscale='log'); a.grid(alpha=.2)
ax[0].set_ylabel('Mean bits per law (log)'); ax[2].legend(fontsize=7)
f4, fit4 = fits['Quartic outside registry']; ax[3].plot(z, f4(z), label='x⁴'); ax[3].plot(z, fit4, '--', label='8-atom fit'); ax[3].set_title('Quartic: RMSE 1.2e-4'); ax[3].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-026 as originally executed"); savefig("MCI-026_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Held-out compression (H1)"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(16, 3.9), sharey=True)
for a, a_ in zip(ax, [0, 1, 2]):
    g = summB.loc[a_]
    a.plot([8, 32, 128], g.loc[False, "in_sample"], "k:", marker="o", label="in-sample (training laws)")
    a.plot([8, 32, 128], g.loc[False, "held_out"], color="#4C72B0", marker="o", label="held-out, same distribution")
    a.plot([8, 32, 128], g.loc[True, "held_out"], color="#C44E52", marker="s", label="held-out, shifted distribution")
    a.axhline(16, color="grey", ls="--", label="sparse code"); a.set_xscale("log"); a.set_xlabel("held-out laws"); a.set_title(f"Zipf exponent {a_}" + (" (no structure)" if a_ == 0 else ""))
ax[0].set_ylabel("bits per law"); ax[0].legend(fontsize=7)
fig.suptitle("Fig. 2 — A library learned on 64 laws, charged once, 300 replicates"); savefig("MCI-026_fig2_heldout")
'''),
interp("F2", I),
M("### Figure 3 — Expressiveness hides the missing structure (H2)"),
C(r'''
CL = {"8-atom (original)": "#4C72B0", "cubic": "#DD8452", "cubic + x⁴ (control)": "#55A868"}
fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
for nm, col in CL.items():
    g = TC[TC.library == nm]; ax[0].semilogx(g.sigma, g.reject_lack_of_fit, "o-", color=col, label=nm); ax[1].loglog(g.sigma, g.coef_norm, "o-", color=col, label=nm)
ax[0].axhline(.05, color="grey", ls=":"); ax[0].set_xlabel("noise SD"); ax[0].set_ylabel("lack-of-fit rejection rate"); ax[0].legend(fontsize=7); ax[0].set_title("Is the gap detected?")
ax[1].axhline(np.sqrt(.25 + 1), color="k", ls=":", label="true coefficient norm"); ax[1].set_xlabel("noise SD"); ax[1].set_ylabel("mean coefficient norm"); ax[1].legend(fontsize=7); ax[1].set_title("Are the coefficients meaningful?")
xx = np.linspace(-1, 3, 300); ax[2].plot(xx, ftrue(xx), color="k", label="truth")
for nm, col in CL.items(): b_ = np.linalg.lstsq(LIBS[nm](x), ftrue(x), rcond=None)[0]; ax[2].plot(xx, LIBS[nm](xx)@b_, "--", color=col, label=nm)
ax[2].axvspan(-1, 1, color="grey", alpha=.1); ax[2].set_ylim(-5, 160); ax[2].set_xlabel("x (shaded: data range)"); ax[2].legend(fontsize=7); ax[2].set_title("Noise-free fits and extrapolation")
fig.suptitle("Fig. 3 — True law x⁴ + 0.5x, 41 points, 4,000 trials per noise level"); savefig("MCI-026_fig3_hidden_gap")
'''),
interp("F3", I),
M("### Figure 4 — Share of description saved (H3)"),
C(r'''
fig, ax = plt.subplots(figsize=(8, 3.8))
bb = np.linspace(2, 32, 200); ax.plot(bb, 8/(8 + 2*bb), color="#4C72B0", label="max saving share, 2-term law")
ax.scatter([4], [.5], color="#C44E52", zorder=3, label="original setting (4-bit coefficients)")
for n_ in [41, 1000, 10**6]: b_ = 4 + .5*np.log2(n_); ax.scatter([b_], [8/(8 + 2*b_)], color="#55A868", zorder=3); ax.annotate(f"MDL, n = {n_:,}", (b_, 8/(8 + 2*b_)), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("bits per coefficient"); ax.set_ylabel("share of code length removable by sharing"); ax.legend(fontsize=8); ax.set_title("Fig. 4 — Structure bits versus coefficient bits")
savefig("MCI-026_fig4_share")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid: diverse corpora defeat template sharing; a quartic lies outside the registry; finite samples cannot certify completeness. Added: a library chosen in-sample compresses a structureless corpus; a richer library makes a real gap invisible."),
C(r'''
print(summB.loc[0].round(3).to_string()); print(); print(TC[TC.sigma.isin([1e-4, 1e-3, 1e-2])].pivot(index="sigma", columns="library", values="reject_lack_of_fit").round(3).to_string())
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3; original 3.13.5, 2.3.5) matched every printed value except the version line and floating-point round-off in the least-squares outputs: condition number and quartic RMSE agree to about 12 significant digits, and the in-registry RMSE is machine-precision noise (5.4 × 10⁻¹⁶ stored vs. 9.4 × 10⁻¹⁶ re-run). All coding results are integers and match exactly. Part A reproduces it here.

**Strengths of the original.**
- Explicit, decodable codes with every overhead charged and no free format flag.
- Exact savings formulas asserted in code.
- Correct analytic non-membership proof for x⁴; the finite-sample ambiguity construction.
- Honest terminology ("research question, not established result").

**Findings**
1. *Codes are evaluated on the corpus they describe* (the template table is built from the same laws). Learned on one set and applied to another, a library helps only with skewed, stable frequencies.
2. *The near-perfect quartic fit is reported as a caveat, but its consequence for discovery is not drawn.* A richer library hides the missing structure and produces meaningless coefficients.
3. *4-bit integer coefficients* make structure bits look large (≤ 50% of the code). With realistic precision the share falls to about 20–30%.
4. *Not new:* MDL two-part codes, dictionary learning, SINDy-style libraries.
5. *Text-only audit statement* about MCI-025. In the vault copy it is replaced by the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; same template code in Part B, plus escape) |
| No oracle in selection | Library chosen on training laws only; evaluated on held-out laws |
| Standard baseline | Sparse code; cubic library and a control library containing the truth |
| Misses and false discoveries | Missed gap (lack-of-fit power) and false rejection (control library, ≈5%) |
| Uncertainty, seeds, saved figures | SE reported; seeds 26, 2621, 2622 |

**Limitations.**
- Synthetic supports and fixed-length codes; no entropy coding.
- One missing structure (x⁴); noise variance known; equally spaced design.
- No differential operators or real datasets.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *Proceedings of the National Academy of Sciences, 113*(15), 3932–3937. https://doi.org/10.1073/pnas.1517384113
- Grünwald, P. D. (2007). *The minimum description length principle*. MIT Press.
- Rissanen, J. (1978). Modeling by shortest data description. *Automatica, 14*(5), 465–471. https://doi.org/10.1016/0005-1098(78)90005-5

**MCI records.** Audit: `quarantine/MCI-026/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-009 (representation dimension), MCI-010 (SINDy), MCI-014 (selection optimism), MCI-022 (representation duality), MCI-025 (structural transfer).
"""),
]
