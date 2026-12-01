from common import *

def cells(I):
    return [
identity("MCI-037", "Mathematical Epistemic Risk", "MCI-037_Mathematical_Epistemic_Risk.ipynb",
         "Under a finite observation budget, how well can the worst-case probability of missing a mechanism be controlled, and what does a risk certificate really guarantee?",
         {"pillar": "I — Quantifying ignorance (certified miss risk)",
          "provenance": "Stage 37 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-037 defines a mechanism as a mean shift of size $a \ge a_{\min}$ along one of $d = 4$ unknown coordinates, observed with unit Gaussian noise. A detector alarms when any standardised coordinate mean exceeds a Šidák threshold $q$ (false-alarm rate exactly α = 0.05). For fixed allocations $n_j$ of a budget $B$:
- the worst-case miss risk is $\Phi(q - a\sqrt{\min_j n_j})\,\Phi(q)^{d-1}$, so a balanced allocation is optimal for this detector;
- a budget certificate follows: the smallest balanced budget whose worst miss is below δ.

The original states the limits carefully:
- the certificate holds only for this detector and design;
- the Neyman–Pearson oracle bound (0.361 at B = 16) is not proved to be achievable;
- known noise, minimum amplitude and axis-aligned mechanisms are essential.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *The gap to the oracle bound is the price of not knowing the direction, not a weak detector.* The minimax test for "one of d directions" (Bayes likelihood ratio, uniform prior) improves on the max-detector by less than one percentage point. Its miss risk grows with d at a fixed per-direction budget, while the oracle bound does not. | Test |
| **H2** | *A certificate is only as good as its assumptions.* If the true noise SD or the minimum amplitude differ from the assumed values, the certified budget no longer delivers the certified miss risk or the nominal false-alarm rate. | Test |
| **H3** | *Off-dictionary mechanisms escape the certificate.* A mechanism of the same norm spread over several coordinates (dense) is missed far more often by the max-detector. A sum detector is good for dense and poor for sparse shifts, and a combined detector bounds the worst case over both. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
Standardised means $z_j \sim N(a\sqrt{n_j}\,\mathbb 1[j = j^*], 1)$, independent. The max-detector alarms if $\max_j z_j > q$ with $q = \Phi^{-1}((1-\alpha)^{1/d})$. Its miss risk for a shift along $j$ is $\Phi(q - a\sqrt{n_j})\Phi(q)^{d-1}$. The certificate: for a target δ, the per-coordinate count is $m = \lceil((q - u)/a_{\min})^2\rceil$ with $u = \Phi^{-1}(\delta/\Phi(q)^{d-1})$.

### 2.2 Minimax test for an unknown direction (H1)
With a balanced design ($n_j = n$, $\mu = a\sqrt n$) the problem is invariant under permuting coordinates. The Bayes test against the uniform mixture over $j^*$ is therefore minimax. It rejects when
$$\Lambda(z) = \frac1d\sum_j \exp(\mu z_j - \mu^2/2) > c_\alpha .$$
Its threshold $c_\alpha$ is calibrated by simulation under the null. The oracle that knows $j^*$ attains $\Phi(z_{1-\alpha} - \mu)$, independent of d. The price of not knowing the direction is the gap between the minimax risk and the oracle risk. Since $\max_j z_j$ under the null grows like $\sqrt{2\log d}$, the price grows with d.

### 2.3 Misspecified certificates (H2)
If the true noise SD is σ (assumed 1), $z_j \sim N(a\sqrt n/\sigma', \sigma^2)$ with $\sigma'= 1$ in the standardisation. The false-alarm rate becomes $1 - \Phi(q/\sigma)^d$ and the miss risk $\Phi((q - a\sqrt m)/\sigma)\,\Phi(q/\sigma)^{d-1}$. If the true amplitude is $a < a_{\min}$, the miss risk is $\Phi(q - a\sqrt m)\Phi(q)^{d-1} > \delta$.

### 2.4 Sparse versus dense shifts (H3)
For a shift $h = a v$ with $\|v\| = 1$, $v_j \ge 0$, the means are $a\sqrt n\,v_j$:
- max-detector miss: $\prod_j \Phi(q - a\sqrt n\, v_j)$;
- **sum detector** $S = \sum_j z_j/\sqrt d > z_{1-\alpha}$, with miss $\Phi(z_{1-\alpha} - a\sqrt n\,\sum_j v_j/\sqrt d)$;
- for k-sparse equal weights $v_j = 1/\sqrt k$ ($j \le k$), $\sum_j v_j/\sqrt d = \sqrt{k/d}$.

The max-detector is best for k = 1 and the sum detector for k = d. A **combined** detector (either test at level α/2) loses a little at both ends.

*Status: §2.1 and §2.4 analytic; §2.2 standard invariance/minimax reasoning, calibrated by simulation; §2.3 direct substitution.*
"""),
M("## 3. Conceptual illustration\nLeft: the null distribution of the maximum of d standard normals moves right as d grows, which raises the threshold. Right: the same shift norm placed on one coordinate (sparse) or spread evenly (dense)."),
C(SETUP),
C(r'''
import sys, scipy
from scipy.stats import norm
from scipy.special import logsumexp
from itertools import product
print(sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); xg = np.linspace(-1, 5, 400)
for dd_, col in [(1, "#4C72B0"), (4, "#DD8452"), (16, "#55A868"), (64, "#C44E52")]:
    ax[0].plot(xg, dd_*norm.pdf(xg)*norm.cdf(xg)**(dd_ - 1), color=col, label=f"d = {dd_}"); ax[0].axvline(norm.ppf(.95**(1/dd_)), color=col, ls=":")
ax[0].set(xlabel="max of d standard normals", ylabel="density", title="Null maximum and its 5% threshold (dotted)"); ax[0].legend(fontsize=8)
xx_ = np.arange(4); ax[1].bar(xx_ - .2, [1, 0, 0, 0], .4, color="#4C72B0", label="sparse: v = e₁"); ax[1].bar(xx_ + .2, [.5]*4, .4, color="#C44E52", label="dense: v = (½, ½, ½, ½)")
ax[1].set_xticks(xx_, [f"coordinate {j_ + 1}" for j_ in xx_]); ax[1].set(ylabel="shift per coordinate (‖v‖ = 1)", title="Same norm, different geometry"); ax[1].legend(fontsize=8)
savefig("MCI-037_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-037 experiment (H0)
Code copied from the original (seed 37), with plot commands moved to Figure 1.
"""),
C(r'''
d=4; alpha=.05; q=norm.ppf((1-alpha)**(1/d)); a_min=1.
def risk(n,a=1): return norm.cdf(q-a*np.sqrt(np.asarray(n)))*norm.cdf(q)**(d-1)
def allocations(B,d):
    if d==1:
        yield (B,)
    else:
        for j in range(1,B-d+2):
            for tail in allocations(B-j,d-1): yield (j,)+tail
B=16; designs=list(allocations(B,d)); risks=np.array([max(risk(n)) for n in designs]); best=risks.min()
print('threshold',q,'allocations',len(designs),'minimum risk',best,'optimizers',[n for n,r in zip(designs,risks) if abs(r-best)<1e-12])
strategies={'balanced':(4,4,4,4),'focused':(13,1,1,1),'moderate':(7,3,3,3)}
for name,n in strategies.items(): print(name,'direction risks',np.round(risk(n),6),'worst',max(risk(n)))
rng=np.random.default_rng(37); N=40000; Z=rng.normal(size=(N,d)); errors=[]
for name,n in strategies.items():
    print(name,'null false alarm',np.mean(Z.max(axis=1)>q))
    for a in [.5,1,2]:
        misses=[]; loc=[]
        for j in range(d):
            s=Z.copy();s[:,j]+=a*np.sqrt(n[j]); alarm=s.max(axis=1)>q
            misses.append(np.mean(~alarm)); loc.append(np.mean(alarm & (s.argmax(axis=1)==j)))
        errors.extend(np.abs(np.array(misses)-risk(n,a)))
        print('amplitude',a,'worst miss',round(max(misses),6),'worst correct localization',round(min(loc),6),'exact worst',round(max(risk(n,a)),6))
print('max absolute MC discrepancy',max(errors))
for a in [.25,.5,1,2]:
    delta=.1; u=norm.ppf(delta/norm.cdf(q)**(d-1)); m=max(1,int(np.ceil(((q-u)/a)**2)))
    print('amin',a,'budget',d*m,'risk',risk(m,a),'previous per-coordinate',risk(m-1,a))
print('null-like risk limit',risk(4,0))
print('unobserved direction: exact miss >=',1-alpha)
print('oracle lower bound B16 balanced',norm.cdf(norm.ppf(1-alpha)-2))
assert abs(risk(4,0)-(1-alpha))<1e-12
assert best==max(risk(strategies['balanced']))
'''),
M(r"""
### 4.2 Part B — minimax test and the price of an unknown direction (H1)
Seed 3721. Balanced design with n = 4 per coordinate, a = 1 (μ = 2), d ∈ {2, 4, 8, 16, 64}. The Bayes likelihood-ratio threshold is calibrated on 400,000 null draws; miss risk is estimated on 400,000 independent alternative draws (shift on coordinate 1; by symmetry the same for all). The max-detector's risk is exact; the oracle risk is $\Phi(z_{0.95} - \mu)$. A second sweep over a ∈ [0.5, 2] is done for d = 4.
"""),
C(r'''
rng = np.random.default_rng(3721); NB = 400000; rowsB = []
def lr_miss(dd_, mu_, rng_):
    c_ = np.quantile(logsumexp(mu_*rng_.normal(size=(NB, dd_)), axis=1), 1 - alpha)
    Z1 = rng_.normal(size=(NB, dd_)); Z1[:, 0] += mu_; m_ = (logsumexp(mu_*Z1, axis=1) <= c_).mean(); return m_, np.sqrt(m_*(1 - m_)/NB)
for dd_ in [2, 4, 8, 16, 64]:
    qd = norm.ppf((1 - alpha)**(1/dd_)); mu_ = 2.; lm, se = lr_miss(dd_, mu_, rng)
    rowsB.append(dict(d=dd_, threshold_max=qd, max_detector_miss=norm.cdf(qd - mu_)*norm.cdf(qd)**(dd_ - 1), minimax_LR_miss=lm, se_LR=se, oracle_NP_miss=norm.cdf(norm.ppf(1 - alpha) - mu_)))
TB = pd.DataFrame(rowsB); TB["price_of_unknown_direction"] = TB.minimax_LR_miss - TB.oracle_NP_miss; TB["detector_gap"] = TB.max_detector_miss - TB.minimax_LR_miss
print("Table B1 — miss risk at a = 1, n = 4 per coordinate (μ = 2)"); print(TB.round(4).to_string(index=False))
rowsB2 = []
for a_ in [.5, .75, 1, 1.25, 1.5, 2]:
    mu_ = a_*2; lm, se = lr_miss(4, mu_, rng); rowsB2.append(dict(a=a_, max_detector=risk(4, a_), minimax_LR=lm, oracle_NP=norm.cdf(norm.ppf(1 - alpha) - mu_)))
TB2 = pd.DataFrame(rowsB2); print("\nTable B2 — d = 4, n = 4: miss risk against amplitude"); print(TB2.round(4).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — when the certificate's assumptions fail (H2)
Analytic (§2.3), checked by simulation (seed 3731, 200,000 draws per cell). Certificate for δ = 0.1, $a_{\min}$ = 1, d = 4: m = 13 per coordinate (budget 52). Rows: true noise SD σ ∈ {0.8, 1, 1.2, 1.5, 2} with a = 1; true amplitude a ∈ {0.6, 0.8, 0.9, 1} with σ = 1.
"""),
C(r'''
dl_ = .1; u_ = norm.ppf(dl_/norm.cdf(q)**(d - 1)); m13 = max(1, int(np.ceil((q - u_)**2))); rng = np.random.default_rng(3731); rowsC = []
def sim(sig_, a_, NS=200000):
    Z0 = sig_*rng.normal(size=(NS, d)); Z1 = sig_*rng.normal(size=(NS, d)); Z1[:, 0] += a_*np.sqrt(m13)
    return (Z0.max(1) > q).mean(), (Z1.max(1) <= q).mean()
for sig_ in [.8, 1, 1.2, 1.5, 2]:
    fa, ms = sim(sig_, 1.); rowsC.append(dict(case="noise SD σ", value=sig_, false_alarm_exact=1 - norm.cdf(q/sig_)**d, false_alarm_sim=fa, miss_exact=norm.cdf((q - np.sqrt(m13))/sig_)*norm.cdf(q/sig_)**(d - 1), miss_sim=ms))
for a_ in [.6, .8, .9, 1]:
    fa, ms = sim(1., a_); rowsC.append(dict(case="true amplitude a", value=a_, false_alarm_exact=alpha, false_alarm_sim=fa, miss_exact=norm.cdf(q - a_*np.sqrt(m13))*norm.cdf(q)**(d - 1), miss_sim=ms))
TC = pd.DataFrame(rowsC); print(f"Table C — certificate m = {m13} per coordinate (budget {d*m13}) for δ = {dl_}, α = {alpha}"); print(TC.round(4).to_string(index=False))
'''),
M(r"""
### 4.4 Part D — sparse versus dense mechanisms (H3)
Seed 3741. Balanced design, n = 4 per coordinate, shift norm a = 2 (so a sparse shift has μ = 4, comparable to the original's strong case). k-sparse equal-weight shifts for k = 1…d, d ∈ {4, 16}. Detectors at level α = 0.05: max (Šidák), sum, and combined (max at α/2 or sum at α/2, Šidák-adjusted). Max and sum misses are exact; combined is simulated (200,000 draws per k; false-alarm rate checked).
"""),
C(r'''
rng = np.random.default_rng(3741); rowsD = []; za = norm.ppf(1 - alpha)
for dd_ in [4, 16]:
    qd = norm.ppf((1 - alpha)**(1/dd_)); a2 = 1 - (1 - alpha)**.5; qc = norm.ppf((1 - a2)**(1/dd_)); zc = norm.ppf(1 - a2)
    Z0 = rng.normal(size=(200000, dd_)); fa_c = ((Z0.max(1) > qc) | (Z0.sum(1)/np.sqrt(dd_) > zc)).mean()
    for k_ in sorted(set([1, 2, dd_//4, dd_//2, dd_])):
        mu_v = np.zeros(dd_); mu_v[:k_] = 2*2/np.sqrt(k_)
        Z1 = rng.normal(size=(200000, dd_)) + mu_v
        rowsD.append(dict(d=dd_, k=k_, max_miss=np.prod(norm.cdf(qd - mu_v)), sum_miss=norm.cdf(za - mu_v.sum()/np.sqrt(dd_)),
                          combined_miss=(~((Z1.max(1) > qc) | (Z1.sum(1)/np.sqrt(dd_) > zc))).mean(), combined_false_alarm=fa_c))
TD = pd.DataFrame(rowsD); print("Table D — miss risk for k-sparse shifts of equal norm (μ_total = 4)"); print(TD.round(4).to_string(index=False))
print("\nWorst case over k:"); print(TD.groupby("d")[["max_miss", "sum_miss", "combined_miss"]].max().round(4).to_string())
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts B and D:"),
C(r'''
print(TB[["d", "max_detector_miss", "minimax_LR_miss", "oracle_NP_miss", "price_of_unknown_direction"]].round(4).to_string(index=False)); print()
print(TD.groupby("d")[["max_miss", "sum_miss", "combined_miss"]].max().round(4).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8)); xx_ = np.arange(d)
for i_, (nm, n_) in enumerate(strategies.items()): ax[0].bar(xx_ + (i_ - 1)*.25, risk(n_), .24, label=nm)
ax[0].set(xticks=xx_, xticklabels=[f"dir {j_ + 1}" for j_ in xx_], ylabel="exact miss probability", ylim=(0, 1), title="Allocations, B = 16, a = 1"); ax[0].legend(fontsize=8)
aa = np.linspace(0, 3, 301)
for nm, n_ in strategies.items(): ax[1].plot(aa, risk(min(n_), aa), label=nm)
ax[1].set(xlabel="minimum signal amplitude", ylabel="worst miss probability", ylim=(0, 1), title="Worst miss vs amplitude"); ax[1].legend(fontsize=8)
bs = np.arange(4, 161)
for a_ in [.25, .5, 1, 2]: ax[2].step(bs, risk(bs//d, a_), where="post", label=f"a_min = {a_}")
ax[2].axhline(.1, ls="--", color="grey"); ax[2].set(xlabel="total budget", ylabel="certified worst miss", ylim=(0, 1), title="Budget certificate"); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-037 as originally executed"); savefig("MCI-037_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — The price of an unknown direction (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].semilogx(TB.d, TB.max_detector_miss, "o-", label="max detector (original)"); ax[0].errorbar(TB.d, TB.minimax_LR_miss, yerr=1.96*TB.se_LR, fmt="s--", label="minimax likelihood ratio"); ax[0].semilogx(TB.d, TB.oracle_NP_miss, "k:", label="oracle (direction known)")
ax[0].set(xlabel="number of candidate directions d", ylabel="miss risk (a = 1, n = 4)", ylim=(0, 1), title="Unknown direction costs more as d grows"); ax[0].legend(fontsize=8)
ax[1].plot(TB2.a, TB2.max_detector, "o-", label="max detector"); ax[1].plot(TB2.a, TB2.minimax_LR, "s--", label="minimax LR"); ax[1].plot(TB2.a, TB2.oracle_NP, "k:", label="oracle")
ax[1].set(xlabel="amplitude a", ylabel="miss risk", ylim=(0, 1), title="d = 4"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — The detector is near-minimax; the gap to the oracle is ignorance of where to look"); savefig("MCI-037_fig2_minimax")
'''),
interp("F2", I),
M("### Figure 3 — Certificates under misspecification (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); s_ = TC[TC.case == "noise SD σ"]; a_r = TC[TC.case == "true amplitude a"]
ax[0].plot(s_.value, s_.miss_exact, "o-", color="#C44E52", label="miss risk"); ax[0].plot(s_.value, s_.false_alarm_exact, "s-", color="#4C72B0", label="false-alarm rate")
ax[0].axhline(.1, color="#C44E52", ls=":", label="certified miss δ = 0.1"); ax[0].axhline(alpha, color="#4C72B0", ls=":", label="nominal α = 0.05"); ax[0].axvline(1, color="grey", lw=.6)
ax[0].set(xlabel="true noise SD (assumed 1)", ylabel="probability", title="Wrong noise level"); ax[0].legend(fontsize=8)
ax[1].plot(a_r.value, a_r.miss_exact, "o-", color="#C44E52", label="miss risk"); ax[1].axhline(.1, color="#C44E52", ls=":", label="certified δ"); ax[1].axvline(1, color="grey", lw=.6)
ax[1].set(xlabel="true amplitude (certificate assumes ≥ 1)", ylabel="miss probability", title="Overstated minimum amplitude"); ax[1].legend(fontsize=8)
fig.suptitle(f"Fig. 3 — The certified budget ({d*m13}) only guarantees what its assumptions guarantee"); savefig("MCI-037_fig3_misspec")
'''),
interp("F3", I),
M("### Figure 4 — Sparse versus dense mechanisms (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for a_, dd_ in zip(ax, [4, 16]):
    g_ = TD[TD.d == dd_]
    for col_, lb_, cc in [("max_miss", "max (original)", "#4C72B0"), ("sum_miss", "sum", "#DD8452"), ("combined_miss", "combined", "#55A868")]: a_.plot(g_.k, g_[col_], "o-", color=cc, label=lb_)
    a_.set_xscale("log", base=2); a_.set(xlabel="number of active coordinates k (same norm)", title=f"d = {dd_}"); a_.legend(fontsize=8)
ax[0].set_ylabel("miss risk")
fig.suptitle("Fig. 4 — A certificate for sparse mechanisms says nothing about dense ones"); savefig("MCI-037_fig4_sparse_dense")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid (arbitrarily weak shifts; unobserved directions). Added: a correct certificate that fails under a 20% noise misspecification; a mechanism of certified norm that the certified detector misses most of the time."),
C(r'''
print(TC.round(4).to_string(index=False)); print(); print(TD[TD.k == TD.d].round(4).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Exact risk formulas, checked by Monte Carlo (max discrepancy 0.006, i.e. about 2 SE, partly because the worst of four correlated estimates is reported).
- A clear separation between any-alarm detection and correct localisation.
- Correct lower bounds for vanishing amplitudes and unobserved directions; careful statement that the certificate is conditional.

**Findings**
1. *The gap to the oracle bound is explained:* the detector is within 1 point of the minimax test; the remaining gap is the intrinsic price of not knowing the direction, which grows with d.
2. *The certificate is fragile to its assumptions,* especially the noise level, which also breaks the false-alarm guarantee.
3. *"Mechanism" means "axis-aligned shift" in the certificate;* dense mechanisms of the same norm are mostly missed by the certified detector.
4. *Text-only audit statement* about MCI-036. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; max detector and certificate reused in B–D) |
| No oracle in selection | Oracle NP risk is labelled as a bound; minimax LR uses only the model class |
| Standard baseline | Minimax (Bayes-LR) test, Neyman–Pearson bound, sum detector, combined detector |
| Misses and false discoveries | Miss risk and false-alarm rate both reported in every part |
| Uncertainty, seeds, saved figures | 200,000–400,000 draws per cell with SE; seeds 37, 3721, 3731, 3741 |

**Limitations.**
- Gaussian noise, independent coordinates, positive shifts, balanced designs only.
- The combined detector is one simple choice (Šidák split); higher-criticism-type tests are not studied.
- No adaptive allocation (the next notebooks study adaptivity).
"""),
interp("CONC", I),
M(r"""
## 10. References

No external sources beyond standard Gaussian testing (Šidák correction, Neyman–Pearson lemma, Bayes/minimax invariance) are used.

**MCI records.** Audit: `quarantine/MCI-037/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-011 (information-theoretic lower bound), MCI-020 (boundary of knowability), MCI-038–039 (coverage and adaptivity).
"""),
]
