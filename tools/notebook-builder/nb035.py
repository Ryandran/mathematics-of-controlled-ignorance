from common import *

def cells(I):
    return [
identity("MCI-035", "Mathematical vs Mechanistic Equivalence", "MCI-035_Mathematical_vs_Mechanistic_Equivalence.ipynb",
         "Can identical passive dynamics identify physical mechanisms, and which interventions, designs and safeguards make mechanisms distinguishable?",
         {"pillar": "II — Reducing ignorance (interventions that separate equivalent models)",
          "provenance": "Stage 35 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-035 takes three mechanisms with identical passive dynamics: an ideal mass–spring, an LC circuit and a small-angle pendulum, all with $z(t) = \cos 2t$. From passive data alone no classifier can exceed 1/3 accuracy. With two **mechanism-selective** interventions (scale the spring stiffness: action K; scale the capacitance: action C) and a budget of two measurements:
- one of each (K+C) identifies all three classes;
- repeating one action identifies at most two.

The original also shows that the pendulum's equivalence holds only at small amplitude, and states clearly that:
- the interventions presuppose knowledge of the physical channels;
- the third class is identified only by exclusion;
- a mechanism outside the library could be misclassified;
- no optimised adaptive policy is tested.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Adaptivity.* A Bayes-adaptive choice of the second action does not improve on the static K+C plan at budget 2. With a larger budget (4), greedy adaptive allocation gives a small gain over alternating K and C. | Test |
| **H2** | *Amplitude as a passive intervention.* Without mechanism-selective access, the initial amplitude separates the pendulum from linear oscillators. If the frequency is unknown, a single large-amplitude record is far less informative than two records at different amplitudes, because a frequency shift can be absorbed by refitting ω. | Test |
| **H3** | *Identification by exclusion is unsafe.* A mechanism outside the library, with a signature between two library classes, is assigned to a library class by the closed-world classifier with high posterior confidence. A χ² novelty test detects it only when its signature is separated from all classes by several noise SDs. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
$\omega_M^2 = k/m$, $\omega_E^2 = 1/(LC)$, $\omega_P^2 = g/\ell$. If every permitted action gives identical observation distributions for two mechanisms, then every adaptive policy produces identical transcripts (by induction), so they cannot be distinguished. With features $y = \ln(\omega/\omega_0) + \sigma\varepsilon$, the action signatures are $M = (\tfrac12\ln s, 0)$, $E = (0, -\tfrac12\ln s)$ and $P = (0, 0)$ for (K, C).

### 2.2 Adaptive allocation (H1)
After observations $y_{1:t}$, the posterior $\pi_t(c)$ is available in closed form. A one-step-lookahead (greedy) policy chooses the action maximising the expected maximum posterior after the next observation:
$$a_{t+1} = \arg\max_{a \in \{K, C\}} \int \max_c \pi_t(c)\,\phi_\sigma(y - \mu_c(a))\,dy .$$
For budget 2 this greedy policy is the Bayes-optimal second choice.

### 2.3 Amplitude dependence (H2)
The pendulum $\ddot\theta = -\omega^2\sin\theta$ has amplitude-dependent frequency $\omega(A) \approx \omega(1 - A^2/16)$ and waveform harmonics of order $A^2$. A harmonic oscillator has neither. With known ω, the distance between the two predicted records grows quickly with A. With **unknown** ω, refitting ω absorbs the frequency shift, and only the waveform distortion remains. Two records at different amplitudes share one ω, so the frequency shift cannot be absorbed. For Gaussian noise the distinguishability is measured by
$$d = \min_{\omega'}\|x_{\mathrm{pend}} - x_{\mathrm{harm}}(\omega')\|_2/\sigma ,$$
and the error of the corresponding test is approximately $\Phi(-d/2)$.

### 2.4 Novelty (H3)
For a closed library, the posterior always sums to one over the known classes. A χ² test of $\min_c\|y - \mu_c\|^2/\sigma^2$ against its null distribution (2 degrees of freedom, level 1%) flags observations far from every class.

*Status: §2.1 is established; §2.2–2.4 are standard Bayesian decision theory and pendulum perturbation theory; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: the three action signatures in feature space for s = 2, with a novel mechanism X between M and P. Right: pendulum period against amplitude (exact elliptic-integral formula) compared with the linear oscillator."),
C(SETUP),
C(r'''
import sys, scipy
from scipy.stats import norm, chi2
from scipy.integrate import solve_ivp
from scipy.special import ellipk
from scipy.optimize import minimize_scalar
print(sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); a0 = np.log(2)/2
for (nm, mu_), col in zip({"M (mass–spring)": (a0, 0), "E (LC)": (0, -a0), "P (pendulum)": (0, 0)}.items(), ["#4C72B0", "#DD8452", "#55A868"]):
    ax[0].add_patch(plt.Circle(mu_, .2, color=col, alpha=.25)); ax[0].plot(*mu_, "o", color=col, label=nm)
ax[0].plot(a0/2, 0, "X", color="#C44E52", ms=10, label="novel mechanism X"); ax[0].set_aspect("equal"); ax[0].set(xlim=(-.4, .65), ylim=(-.65, .35), xlabel="feature under action K", ylabel="feature under action C", title="Signatures (circles: ±σ = 0.2)"); ax[0].legend(fontsize=8)
Ag = np.linspace(.01, 2.5, 200); ax[1].plot(Ag, 2*ellipk(np.sin(Ag/2)**2)/np.pi, color="#55A868", label="pendulum: T(A)/T₀ = 2K(sin²(A/2))/π"); ax[1].axhline(1, color="#4C72B0", ls="--", label="linear oscillator"); ax[1].plot(Ag, 1 + Ag**2/16, ":", color="grey", label="1 + A²/16")
ax[1].set(xlabel="initial amplitude A (rad)", ylabel="period / small-amplitude period", title="Amplitude is an intervention the pendulum responds to"); ax[1].legend(fontsize=8)
savefig("MCI-035_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-035 experiment (H0)
Code copied from the original (seed 35), with plot commands moved to Figure 1.
"""),
C(r'''
rng=np.random.default_rng(35)
w=2.; m=1.; k=4.; L=1.; C=.25; g=9.81; ell=g/4
omegas=np.sqrt([k/m,1/(L*C),g/ell]); t=np.linspace(0,8,401)
curves=np.cos(omegas[:,None]*t); print('frequencies',omegas,'max passive difference',np.max(np.abs(curves-curves[0])))
N=60000; labels=rng.integers(0,3,N); noise=rng.normal(size=(N,2)); s=2.; a=np.log(s)/2
means=np.array([[a,0],[0,-a],[0,0.]])
plans={'Passive twice':np.zeros((3,2)), 'K twice':means[:,[0,0]], 'C twice':means[:,[1,1]], 'K+C':means}
levels=[0,.02,.1,.2,.5]; results=[]
for sig in levels:
    row=[]
    for name,mu in plans.items():
        obs=mu[labels]+sig*noise
        pred=np.argmin(np.sum((obs[:,None,:]-mu[None,:,:])**2,axis=2),axis=1)
        row.append(np.mean(pred==labels))
    results.append(row)
results=np.array(results); print('noise, passive, K twice, C twice, K+C')
for sig,row in zip(levels,results): print(f'{sig:.2f}', np.round(100*row,4))
print('single-channel theoretical', [2/3 if sig==0 else 2*norm.cdf(a*np.sqrt(2)/(2*sig))/3 for sig in levels])
tau=np.linspace(0,4*np.pi,1001); amps=np.array([.01,.1,.3,.6,1.,1.5]); rms=[]; traces=[]
for amp in amps:
    sol=solve_ivp(lambda t,y:[y[1],-np.sin(amp*y[0])/amp],(0,tau[-1]),[1,0],t_eval=tau,rtol=1e-11,atol=1e-13)
    assert sol.success
    traces.append(sol.y[0]); rms.append(np.sqrt(np.mean((sol.y[0]-np.cos(tau))**2)))
print('amplitude rad, normalized trajectory RMSE')
for amp,e in zip(amps,rms): print(amp, f'{e:.9f}')
'''),
M(r"""
### 4.2 Part B — does adaptivity help? (H1)
Seed 3521. Same model (s = 2), σ ∈ {0.1, 0.2, 0.3, 0.5}. **Budget 2:** static K+C vs Bayes-adaptive (first K, then the action that maximises expected posterior accuracy given $y_1$), 100,000 trials each. **Budget 4:** static K,C,K,C vs greedy one-step lookahead, 4000 trials each (the greedy policy is computed per trial). Posterior and expectations by quadrature on a 401-point grid.
"""),
C(r'''
MU = {"K": np.array([a, 0, 0]), "C": np.array([0, -a, 0])}; YG = np.linspace(-4, 4, 401)
def exp_acc(post, act, sg):
    return np.trapezoid((norm.pdf((YG[:, None] - MU[act][None, :])/sg)/sg*post[None, :]).max(1), YG)
def run_static(sg, n_, N_, rng_):
    lab = rng_.integers(0, 3, N_); Lk = np.zeros((N_, 3))
    for i_ in range(n_):
        act = "K" if i_ % 2 == 0 else "C"; y_ = MU[act][lab] + sg*rng_.normal(size=N_); Lk += norm.logpdf((y_[:, None] - MU[act])/sg)
    return (Lk.argmax(1) == lab).mean()
def run_adaptive(sg, n_, N_, rng_, first="K"):
    lab = rng_.integers(0, 3, N_); post = np.full((N_, 3), 1/3); nK = np.zeros(N_)
    for step in range(n_):
        if step == 0: acts = np.zeros(N_, int) if first == "K" else np.ones(N_, int)
        else: acts = np.array([0 if exp_acc(p_, "K", sg) >= exp_acc(p_, "C", sg) else 1 for p_ in post])
        mu_ = np.where(acts[:, None] == 0, MU["K"], MU["C"]); nK += acts == 0
        y_ = mu_[np.arange(N_), lab] + sg*rng_.normal(size=N_); post = post*norm.pdf((y_[:, None] - mu_)/sg); post /= post.sum(1, keepdims=True)
    return (post.argmax(1) == lab).mean(), nK.mean()
rng = np.random.default_rng(3521); rowsB = []
for sg in [.1, .2, .3, .5]:
    st2 = run_static(sg, 2, 100000, rng)
    lab = rng.integers(0, 3, 100000); y1 = MU["K"][lab] + sg*rng.normal(size=100000); p1 = norm.pdf((y1[:, None] - MU["K"])/sg); p1 /= p1.sum(1, keepdims=True)
    grid = np.linspace(y1.min(), y1.max(), 300); ch = np.array([0 if exp_acc((lambda p_: p_/p_.sum())(norm.pdf((g_ - MU["K"])/sg)), "K", sg) >= exp_acc((lambda p_: p_/p_.sum())(norm.pdf((g_ - MU["K"])/sg)), "C", sg) else 1 for g_ in grid])
    c2 = ch[np.clip(np.searchsorted(grid, y1), 0, len(grid) - 1)]; mu2 = np.where(c2[:, None] == 0, MU["K"], MU["C"]); y2 = mu2[np.arange(100000), lab] + sg*rng.normal(size=100000)
    ad2 = ((p1*norm.pdf((y2[:, None] - mu2)/sg)).argmax(1) == lab).mean()
    st4 = run_static(sg, 4, 100000, rng); ad4, nk4 = run_adaptive(sg, 4, 4000, rng)
    rowsB.append(dict(sigma=sg, static_KC_budget2=st2, adaptive_budget2=ad2, share_second_K=(c2 == 0).mean(), static_KCKC_budget4=st4, greedy_budget4=ad4, greedy_mean_K_actions=nk4, se_greedy4=np.sqrt(ad4*(1 - ad4)/4000)))
TB = pd.DataFrame(rowsB); print("Table B — accuracy of static and adaptive action plans"); print(TB.round(4).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — amplitude as a passive intervention (H2)
Deterministic. ω = 2, record of 4 periods sampled at 200 points, noise σ = 0.01 rad (in θ). For amplitudes A ∈ {0.05, …, 1.2}: the distinguishability $d$ (§2.3) between pendulum and harmonic records when (i) ω is known; (ii) ω is unknown and refitted (single record); (iii) ω is unknown but shared by two records, one at A₀ = 0.05 and one at A (400 points in total, to compare with (iii′) a single record of 400 points at A). Approximate test error Φ(−d/2).
"""),
C(r'''
def pend(A_, tt, om=2.):
    return solve_ivp(lambda t_, y_: [y_[1], -om**2*np.sin(y_[0])], (0, tt[-1]), [A_, 0], t_eval=tt, rtol=1e-11, atol=1e-13).y[0]
om0, sg_th = 2., .01; T4 = np.linspace(0, 4*2*np.pi/om0, 200); T4b = np.linspace(0, 4*2*np.pi/om0, 400); A0s = .05
rowsC = []; x0 = pend(A0s, T4)
for A_ in [.05, .1, .2, .3, .5, .7, .9, 1.2]:
    xp = pend(A_, T4); xpb = pend(A_, T4b)
    d_known = np.linalg.norm(xp - A_*np.cos(om0*T4))/sg_th
    d_single = np.sqrt(minimize_scalar(lambda o_: np.sum((xp - A_*np.cos(o_*T4))**2), bounds=(1.5, 2.1), method="bounded").fun)/sg_th
    d_single400 = np.sqrt(minimize_scalar(lambda o_: np.sum((xpb - A_*np.cos(o_*T4b))**2), bounds=(1.5, 2.1), method="bounded").fun)/sg_th
    d_two = np.sqrt(minimize_scalar(lambda o_: np.sum((xp - A_*np.cos(o_*T4))**2) + np.sum((x0 - A0s*np.cos(o_*T4))**2), bounds=(1.5, 2.1), method="bounded").fun)/sg_th
    rowsC.append(dict(A=A_, d_known_omega=d_known, d_unknown_single_200=d_single, d_unknown_single_400=d_single400, d_unknown_two_amplitudes_400=d_two))
TCa = pd.DataFrame(rowsC)
for col_ in [c_ for c_ in TCa.columns if c_.startswith("d_")]: TCa["err_" + col_[2:]] = norm.cdf(-TCa[col_]/2)
print("Table C — distinguishability d and approximate test error Φ(−d/2), pendulum vs harmonic"); print(TCa.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
'''),
M(r"""
### 4.4 Part D — identification by exclusion (H3)
Seed 3541. A fourth, unlisted mechanism X has signature $(\tfrac12 a, 0)$: half the M response to K and no response to C. 20,000 observations of X and 20,000 of each library class under the K+C plan, σ ∈ {0.02, 0.05, 0.1, 0.2}. Reported: how the closed-world classifier labels X and with what posterior confidence; the detection rate of a χ²(2) novelty test at level 1%; and its false-rejection rate on library classes.
"""),
C(r'''
rng = np.random.default_rng(3541); X_sig = np.array([a/2, 0.]); thr = chi2.ppf(.99, 2); rowsD = []
for sg in [.02, .05, .1, .2]:
    yX = X_sig + sg*rng.normal(size=(20000, 2)); labL = rng.integers(0, 3, 60000); yL = means[labL] + sg*rng.normal(size=(60000, 2))
    dX = ((yX[:, None, :] - means)**2).sum(-1)/sg**2; dL = ((yL[:, None, :] - means)**2).sum(-1)/sg**2
    pX = np.exp(-.5*(dX - dX.min(1, keepdims=True))); pX /= pX.sum(1, keepdims=True); predX = dX.argmin(1)
    rowsD.append(dict(sigma=sg, X_labelled_M=(predX == 0).mean(), X_labelled_E=(predX == 1).mean(), X_labelled_P=(predX == 2).mean(), X_median_max_posterior=np.median(pX.max(1)),
                      X_share_posterior_above_0_9=(pX.max(1) > .9).mean(), novelty_detected=(dX.min(1) > thr).mean(), library_false_rejection=(dL.min(1) > thr).mean(), library_accuracy=(dL.argmin(1) == labL).mean()))
TD = pd.DataFrame(rowsD); print("Table D — a mechanism outside the library (separation from M and P = a/2 = 0.173)"); print(TD.round(4).to_string(index=False))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts B and D:"),
C(r'''
print(TB[["sigma", "static_KC_budget2", "adaptive_budget2", "static_KCKC_budget4", "greedy_budget4"]].round(3).to_string(index=False)); print()
print(TD[["sigma", "X_median_max_posterior", "novelty_detected", "library_false_rejection"]].round(3).to_string(index=False))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for i_, lb_ in enumerate(["mass–spring", "LC", "pendulum (linearised)"]): ax[0].plot(t, curves[i_], ls=["-", "--", ":"][i_], label=lb_)
ax[0].set(xlabel="physical time", ylabel="normalised output", title="Identical passive responses"); ax[0].legend(fontsize=8)
for j_, nm in enumerate(plans): ax[1].plot(levels, 100*results[:, j_], "o-", label=nm)
ax[1].set(xlabel="log-frequency noise SD", ylabel="accuracy (%)", ylim=(25, 103), title="Two measurements per plan"); ax[1].legend(fontsize=8)
ax[2].loglog(amps, rms, "o-"); ax[2].set(xlabel="initial angle (rad)", ylabel="normalised trajectory RMSE", title="Pendulum departs from harmonic")
fig.suptitle("Fig. 1 — MCI-035 as originally executed"); savefig("MCI-035_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Adaptive versus static allocation (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(TB.sigma, TB.static_KC_budget2, "o-", label="static K+C"); ax[0].plot(TB.sigma, TB.adaptive_budget2, "s--", label="Bayes-adaptive second action"); ax[0].set(xlabel="noise σ", ylabel="accuracy", ylim=(.3, 1.02), title="Budget 2"); ax[0].legend(fontsize=8)
ax[1].plot(TB.sigma, TB.static_KCKC_budget4, "o-", label="static K, C, K, C"); ax[1].errorbar(TB.sigma, TB.greedy_budget4, yerr=1.96*TB.se_greedy4, fmt="s--", capsize=3, label="greedy adaptive (95% CI)"); ax[1].set(xlabel="noise σ", ylabel="accuracy", ylim=(.3, 1.02), title="Budget 4"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 2 — When does adaptivity pay?"); savefig("MCI-035_fig2_adaptive")
'''),
interp("F2", I),
M("### Figure 3 — Amplitude as a passive intervention (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); CS = [("d_known_omega", "ω known", "#4C72B0"), ("d_unknown_single_400", "ω unknown, one record (400 pts)", "#C44E52"), ("d_unknown_two_amplitudes_400", "ω unknown, two amplitudes (2×200 pts)", "#55A868")]
for col_, lb_, cc in CS: ax[0].loglog(TCa.A, TCa[col_], "o-", color=cc, label=lb_); ax[1].semilogx(TCa.A, TCa["err_" + col_[2:]], "o-", color=cc, label=lb_)
ax[0].set(xlabel="amplitude A (rad)", ylabel="distinguishability d", title="Pendulum vs harmonic, σ = 0.01 rad"); ax[0].legend(fontsize=8)
ax[1].set(xlabel="amplitude A (rad)", ylabel="approximate test error Φ(−d/2)", ylim=(-.02, .52), title="Error of the corresponding test"); ax[1].legend(fontsize=8, loc="lower left")
fig.suptitle("Fig. 3 — The design of a passive experiment decides what it can reveal"); savefig("MCI-035_fig3_amplitude")
'''),
interp("F3", I),
M("### Figure 4 — A mechanism outside the library (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(TD.sigma.astype(str), TD.X_labelled_M, color="#4C72B0", label="labelled M"); ax[0].bar(TD.sigma.astype(str), TD.X_labelled_P, bottom=TD.X_labelled_M, color="#55A868", label="labelled P")
ax[0].plot(TD.sigma.astype(str), TD.X_share_posterior_above_0_9, "ko-", label="share with max posterior > 0.9"); ax[0].set(xlabel="noise σ", ylabel="share of X observations", ylim=(0, 1.05), title="Closed-world labels of X"); ax[0].legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.14))
ax[1].plot(TD.sigma, TD.novelty_detected, "o-", color="#C44E52", label="X detected as novel"); ax[1].plot(TD.sigma, TD.library_false_rejection, "s--", color="grey", label="library classes falsely flagged"); ax[1].axvline(a/2/3, color="k", ls=":", label="separation = 3σ")
ax[1].set_xscale("log"); ax[1].set(xlabel="noise σ", ylabel="rate", ylim=(0, 1.05), title="χ² novelty test at level 1%"); ax[1].legend(fontsize=8)
fig.suptitle("Fig. 4 — Identification by exclusion assumes the library is complete"); savefig("MCI-035_fig4_novelty")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexamples remain valid (structural non-identifiability under identical action signatures; finite-amplitude pendulum). Added: an adaptive policy with no advantage; a passive record whose informativeness depends on the experimental design; an unlisted mechanism confidently given a library label."),
C(r'''
print(TB[["sigma", "static_KC_budget2", "adaptive_budget2"]].round(4).to_string(index=False)); print()
print(TCa[["A", "d_known_omega", "d_unknown_single_400", "d_unknown_two_amplitudes_400"]].round(2).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- A clean likelihood-identifiability argument for passive equivalence, extended to adaptive policies by induction.
- Equal measurement budgets across plans; shared labels and noise; closed-form single-channel accuracy checked.
- Candid scope: idealised mechanism-selective access, closed world, identification by exclusion, no adaptive policy tested.

**Findings**
1. *The untested adaptive policy:* at budget 2 it gives nothing over K+C; at budget 4 a greedy policy gains a few points.
2. *Passive data are not useless:* amplitude is an intervention the pendulum responds to, but the record design matters decisively when the frequency is unknown.
3. *Exclusion-based identification is fragile:* an unlisted mechanism is labelled confidently; a χ² check catches it only at low noise.
4. *Text-only audit statement* about MCI-034. The vault copy now contains the computed D-012 check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; K+C plan and nearest-mean rule reused in B and D) |
| No oracle in selection | Adaptive policies use only past observations; novelty test uses σ (known in the original model) |
| Standard baseline | Static plan; Bayes-adaptive and greedy policies; χ² novelty test |
| Misses and false discoveries | Misclassification of X, novelty detection and false rejection reported |
| Uncertainty, seeds, saved figures | 4000–100,000 trials per cell with SE for the greedy policy; seeds 35, 3521, 3541; Part C deterministic |

**Limitations.**
- Idealised linear mechanisms, Gaussian feature noise with known σ, exact baselines.
- Part C uses a distance-based approximation Φ(−d/2) of the test error rather than a simulated test with nuisance ω.
- One novel signature; real novel mechanisms may coincide exactly with a library signature (then nothing detects them, as the original notes).
"""),
interp("CONC", I),
M(r"""
## 10. References

No external sources beyond standard Bayesian decision theory, the χ² distribution and the exact pendulum period (complete elliptic integral of the first kind) are used.

**MCI records.** Audit: `quarantine/MCI-035/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-020 (KL-greedy design), MCI-023 (stopping), MCI-033 (family-relative keys), MCI-039 (limits of adaptivity).
"""),
]
