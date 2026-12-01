from common import *

def cells(I):
    return [
identity("MCI-036", "Reusable Knowledge Library", "MCI-036_Reusable_Knowledge_Library.ipynb",
         "When does reusing stored mechanistic knowledge reduce prediction risk, and how should a library decide whether to reuse, adjust or relearn?",
         {"pillar": "III — Expanding knowledge (reuse of structure and parameters)",
          "provenance": "Stage 36 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-036 stores one canonical structure (the harmonic oscillator) with three mechanism records (spring, LC, pendulum), each with its intervention exponents β = (response to K, response to C), units, validity and provenance. It compares four ways of predicting the response of a target system to a new intervention (s = 3), all with the same 16 observations (8 pilot and 8 validation, at s = 2):
- **structure-only:** the mean β of the library;
- **context:** β of the record named by the metadata;
- **gated context:** the context record unless a χ² test on the validation data rejects it (then least squares on all data);
- **scratch:** least squares only.

A fourth, *novel* world, β = (½, −½), carries stale metadata that points to "spring".

Results: context is exact for known worlds and badly wrong for the novel one. The gate catches the novel world at low noise but only 31% of the time at σ = 0.3, where its error (0.115) is four times scratch (0.029).

The design assumes an **oracle**: the correct record is handed to the method for known worlds. It does not test retrieving the record from data. It also does not explore deviations other than the one novel world, or how often metadata is stale.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | *Retrieval without the oracle.* Identifying the record from the pilot data (nearest signature, with a χ² novelty check) and transferring its β keeps most of the benefit of oracle context for known worlds and falls back to scratch for the novel one, but misidentifies at high noise. | Test |
| **H2** | *The gate is a pre-test estimator.* Over a continuum of deviations between metadata and truth, the gated rule has a hump of excess risk where deviations are too small to detect but large enough to matter. A precision-weighted (empirical-Bayes) blend of record and data has a lower maximum risk. (This is the same phenomenon as MCI-025, H1–H2.) | Test |
| **H3** | *The value of a library depends on how often its metadata is wrong.* Context-only reuse beats scratch only below a break-even stale-metadata rate; gated and blended reuse remain at or below scratch over a much wider range. | Test |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Original (established)
Observations $r = \beta_a\log s + \varepsilon$, $\varepsilon \sim N(0, \sigma^2)$, for actions $a \in \{K, C\}$. With 8 observations per channel at $s = 2$, the scratch estimate has variance $v = \sigma^2/(8\log^2 2)$ per component. Test loss: $\tfrac12\sum_a(\hat\beta_a - \beta_a)^2\log^2 3$. Under a correct record, the validation statistic $\sum(r - \log 2\,\beta_c)^2/\sigma^2$ is $\chi^2_8$.

### 2.2 Retrieval (H1)
Choose the record $\hat c = \arg\min_c \sum_{\text{pilot}}(r - \log 2\,\beta_c)^2$. If its statistic exceeds $\chi^2_{8,0.95}$, declare the world novel and use scratch; otherwise transfer $\beta_{\hat c}$. No metadata is used.

### 2.3 Pre-test hump and blending (H2)
Let the record be off by $\delta$ (truth = record + δ). The gate's risk is
$$R(\delta) = \Pr(\text{accept})\,\delta^2\log^2 3/2 + \Pr(\text{reject})\,(\text{scratch risk}) ,$$
which is near zero for δ = 0, reaches a maximum when δ is comparable to the detection threshold, and returns to the scratch risk for large δ. The empirical-Bayes blend $\hat\beta = c + w(\hat\beta_{\text{scratch}} - c)$ with $w = \hat\tau^2/(\hat\tau^2 + v)$, $\hat\tau^2 = \max(0, \|\hat\beta_{\text{scratch}} - c\|^2/2 - v)$, moves continuously between record and data.

### 2.4 Stale metadata (H3)
If a fraction p of targets carry wrong metadata (risk $R_{\text{wrong}}$) and the rest correct metadata (risk $R_{\text{right}}$), the expected risk is $(1-p)R_{\text{right}} + pR_{\text{wrong}}$. Context-only beats scratch iff $p < R_{\text{scratch}}/R_{\text{wrong}}$ (since $R_{\text{right}} = 0$ for context).

*Status: §2.1 established; §2.2–2.4 standard decision theory; the computations quantify them here.*
"""),
M("## 3. Conceptual illustration\nLeft: the library as stored — one structure, three mechanism records, plus the novel world's true signature. Right: the generic shape of a pre-test estimator's risk against the size of the deviation it tests for."),
C(SETUP),
C(r'''
import sys, json, scipy
from scipy.stats import chi2, norm
print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__, "Matplotlib", matplotlib.__version__)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
for (nm, b_), col in zip({"spring": (.5, 0), "LC": (0, -.5), "pendulum": (0, 0)}.items(), ["#4C72B0", "#DD8452", "#55A868"]): ax[0].plot(*b_, "o", ms=10, color=col, label=f"record: {nm}")
ax[0].plot(.5, -.5, "X", ms=12, color="#C44E52", label="novel world (metadata says 'spring')"); ax[0].annotate("", xy=(.5, -.45), xytext=(.5, -.05), arrowprops=dict(arrowstyle="->", color="#C44E52", ls="--"))
ax[0].set(xlim=(-.25, .8), ylim=(-.7, .25), xlabel="β under action K", ylabel="β under action C", title="Library records and a stale record"); ax[0].legend(fontsize=8)
dd = np.linspace(0, 6, 300); pacc = norm.cdf(2 - dd) - norm.cdf(-2 - dd); ax[1].plot(dd, pacc*dd**2 + (1 - pacc)*1, color="#C44E52", label="gated (accept if |z| < 2)"); ax[1].axhline(1, color="#4C72B0", ls="--", label="scratch"); ax[1].plot(dd, dd**2, ":", color="grey", label="record only")
ax[1].set(xlabel="deviation of truth from record (in SE units)", ylabel="risk (in scratch units)", ylim=(0, 4), title="Pre-test estimator: the hump"); ax[1].legend(fontsize=8)
savefig("MCI-036_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-036 experiment (H0)
Code copied from the original (seed 36), with plot commands moved to Figure 1. The original's printed audit line for MCI-035 is a hard-coded constant, not a computed check; it is kept here only for verbatim reproduction (see §8).
"""),
C(r'''
print('Audit MCI-035: jumlah sel kode, teks per sel identik, SHA tidak berubah:',(3, True, True))
library={'structure':{'id':'harmonic-01','equation':'z_ddot + z = 0','time':'tau = omega*t','domain':'ideal linear autonomous oscillator'},'mechanisms':[]}
for name,beta,units in [('spring',[.5,0],'m, kg, N/m'),('LC',[0,-.5],'Coulomb, H, F'),('pendulum',[0,0],'rad, m, m/s^2')]:
    library['mechanisms'].append(dict(id=name,structure_id='harmonic-01',beta=beta,units=units,omega=2.,validity='ideal linear; selective interventions K/C',evidence='analytic synthetic model',provenance='MCI-035 / MCI-036'))
print(json.dumps(library,indent=2))
assert len({r['structure_id'] for r in library['mechanisms']})==1
assert len({r['id'] for r in library['mechanisms']})==3
rng=np.random.default_rng(36)
beta=np.array([r['beta'] for r in library['mechanisms']]); truth=np.vstack([beta,[.5,-.5]])
context=np.vstack([beta,beta[0]])
N=3000; sigmas=[.02,.1,.3]; log2=np.log(2); log3=np.log(3)
rows=[]; names=['spring','LC','pendulum','novel']; methods=['structure-only','context','gated','scratch']
for sigma in sigmas:
    for i,b in enumerate(truth):
        pilot=log2*b+sigma*rng.normal(size=(N,4,2))
        val=log2*b+sigma*rng.normal(size=(N,4,2))
        scratch=(pilot.sum(1)+val.sum(1))/(8*log2)
        stat=((val-log2*context[i])**2).sum((1,2))/sigma**2
        reject=stat>chi2.ppf(.95,8)
        gate=np.where(reject[:,None],scratch,context[i])
        preds=[np.broadcast_to(beta.mean(0),(N,2)),np.broadcast_to(context[i],(N,2)),gate,scratch]
        mse=np.array([np.mean(((p-b)*log3)**2) for p in preds]); rows.append((sigma,i,reject.mean(),mse))
        print(f'{sigma:.2f} {names[i]:9s} reject={reject.mean():.4f} MSE='+np.array2string(mse,precision=7))
        assert np.isfinite(mse).all()
print('Trials',len(rows)*N,'method evaluations',len(rows)*N*4)
delta=.5*np.log(3)
print('Unobserved D separation',delta,'minimax absolute error',delta/2)
'''),
M(r"""
### 4.2 Part B — retrieval without the oracle (H1)
Seed 3621; same worlds, σ ∈ {0.02, 0.1, 0.3}, 3000 trials per world. Methods with the same 16 observations: oracle context and gated context (original; the novel world has stale "spring" metadata), **retrieval** (§2.2, pilot only, no metadata), **retrieval + gate** (the retrieved record is then also checked on the validation data), and scratch. Reported: test MSE and the share of trials in which retrieval selects each record or declares novelty.
"""),
C(r'''
def scratch_est(p_, v_): return (p_.sum(1) + v_.sum(1))/(8*log2)
def loss(bh, b_): return np.mean(((bh - b_)*log3)**2, axis=-1)
rng = np.random.default_rng(3621); rowsB = []; RET = []
crit = chi2.ppf(.95, 8)
for sg in sigmas:
    for i_, b_ in enumerate(truth):
        P_ = log2*b_ + sg*rng.normal(size=(N, 4, 2)); V_ = log2*b_ + sg*rng.normal(size=(N, 4, 2)); S_ = scratch_est(P_, V_)
        g_stat = ((V_ - log2*context[i_])**2).sum((1, 2))/sg**2; G_ = np.where((g_stat > crit)[:, None], S_, context[i_])
        st_ = np.stack([((P_ - log2*bc)**2).sum((1, 2))/sg**2 for bc in beta], 1); ch = st_.argmin(1); nov = st_.min(1) > crit
        R_ = np.where(nov[:, None], S_, beta[ch])
        v_stat = ((V_ - log2*beta[ch][:, None, :])**2).sum((1, 2))/sg**2; RG = np.where((nov | (v_stat > crit))[:, None], S_, beta[ch])
        rowsB.append(dict(sigma=sg, world=names[i_], oracle_context=loss(np.broadcast_to(context[i_], (N, 2)), b_).mean(), gated_context=loss(G_, b_).mean(),
                          retrieval=loss(R_, b_).mean(), retrieval_gate=loss(RG, b_).mean(), scratch=loss(S_, b_).mean()))
        RET.append(dict(sigma=sg, world=names[i_], **{f"→ {names[c_]}": ((ch == c_) & ~nov).mean() for c_ in range(3)}, **{"→ novel (scratch)": nov.mean()}))
TB = pd.DataFrame(rowsB); TR = pd.DataFrame(RET)
print("Table B1 — test MSE by method"); print(TB.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
print("\nTable B2 — what retrieval selects"); print(TR.round(3).to_string(index=False))
'''),
M(r"""
### 4.3 Part C — the pre-test hump and a blended estimator (H2)
Seed 3631. The record is "spring" (0.5, 0); the truth is (0.5, −δ) for δ ∈ [0, 0.6] (δ = 0.5 is the original's novel world). σ ∈ {0.1, 0.3}, 4000 trials per δ. Methods: record only, gated (original rule), empirical-Bayes blend (§2.3), scratch.
"""),
C(r'''
rng = np.random.default_rng(3631); rowsC = []; c0 = beta[0]
for sg in [.1, .3]:
    v0 = sg**2/(8*log2**2)
    for dlt in np.linspace(0, .6, 25):
        b_ = np.array([.5, -dlt]); P_ = log2*b_ + sg*rng.normal(size=(4000, 4, 2)); V_ = log2*b_ + sg*rng.normal(size=(4000, 4, 2)); S_ = scratch_est(P_, V_)
        G_ = np.where((((V_ - log2*c0)**2).sum((1, 2))/sg**2 > crit)[:, None], S_, c0)
        tau2 = np.maximum(0, ((S_ - c0)**2).sum(1)/2 - v0); w_ = tau2/(tau2 + v0); B_ = c0 + w_[:, None]*(S_ - c0)
        rowsC.append(dict(sigma=sg, delta=dlt, record_only=loss(np.broadcast_to(c0, (4000, 2)), b_).mean(), gated=loss(G_, b_).mean(), blend=loss(B_, b_).mean(), scratch=loss(S_, b_).mean()))
TC = pd.DataFrame(rowsC)
summC = TC.groupby("sigma")[["record_only", "gated", "blend", "scratch"]].max().rename(columns=lambda c_: "max " + c_)
summC["gated risk at δ=0"] = TC[TC.delta == 0].set_index("sigma").gated; summC["blend risk at δ=0"] = TC[TC.delta == 0].set_index("sigma").blend
summC["δ of gated maximum"] = TC.loc[TC.groupby("sigma").gated.idxmax()].set_index("sigma").delta
print("Table C — maximum risk over δ ∈ [0, 0.6] and risk at δ = 0"); print(summC.to_string(float_format=lambda v: f"{v:.3g}"))
'''),
M(r"""
### 4.4 Part D — how often may metadata be wrong? (H3)
Analytic mixture of measured risks (§2.4). "Right metadata" uses the mean risk over the three known worlds from Part B; "wrong metadata" uses the novel world. Stale-metadata rate p ∈ [0, 1]; σ ∈ {0.1, 0.3}. The blended estimator's risks are taken from Part C (δ = 0 for right, δ = 0.5 for wrong metadata).
"""),
C(r'''
pg = np.linspace(0, 1, 101); rowsD = []; CURVES = {}
for sg in [.1, .3]:
    kn = TB[(TB.sigma == sg) & (TB.world != "novel")].mean(numeric_only=True); nv = TB[(TB.sigma == sg) & (TB.world == "novel")].iloc[0]
    tc = TC[TC.sigma == sg]; bl0 = tc[tc.delta == 0].blend.iloc[0]; bl5 = tc.iloc[(tc.delta - .5).abs().argmin()].blend
    cur = {"context only": (1 - pg)*kn.oracle_context + pg*nv.oracle_context, "gated": (1 - pg)*kn.gated_context + pg*nv.gated_context,
           "blend": (1 - pg)*bl0 + pg*bl5, "scratch": np.full_like(pg, (kn.scratch + nv.scratch)/2)}
    CURVES[sg] = cur
    for nm, cv in cur.items():
        if nm == "scratch": continue
        cross = pg[np.argmax(cv > cur["scratch"])] if (cv > cur["scratch"]).any() else np.nan
        rowsD.append(dict(sigma=sg, method=nm, risk_at_p0=cv[0], risk_at_p1=cv[-1], scratch=cur["scratch"][0], break_even_p=cross))
TD = pd.DataFrame(rowsD); print("Table D — expected risk against the stale-metadata rate p (break-even: first p where the method is worse than scratch)"); print(TD.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
'''),
M("## 5. Results tables\nTables A–D are printed above. Summary of Parts B and C:"),
C(r'''
print(TB[TB.sigma == .3].to_string(index=False, float_format=lambda v: f"{v:.2e}")); print(); print(summC.iloc[:, :4].to_string(float_format=lambda v: f"{v:.3g}"))
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for i_, lb_ in enumerate(methods):
    ax[0].plot(sigmas, [np.mean([r_[3][i_] for r_ in rows if r_[0] == s_ and r_[1] < 3]) for s_ in sigmas], "o-", label=lb_); ax[1].plot(sigmas, [r_[3][i_] for r_ in rows if r_[1] == 3], "o-", label=lb_)
for a_, tt in zip(ax[:2], ["Known mechanisms (mean)", "Novel mechanism, stale metadata"]): a_.set(title=tt, xlabel="noise σ", ylabel="test MSE"); a_.legend(fontsize=8)
for i_, nm in enumerate(names): ax[2].plot(sigmas, [r_[2] for r_ in rows if r_[1] == i_], "o-", label=nm)
ax[2].axhline(.05, ls="--", color="grey", label="nominal α"); ax[2].set(xlabel="noise σ", ylabel="rejection probability", ylim=(0, 1.05), title="Gate rejection"); ax[2].legend(fontsize=8)
fig.suptitle("Fig. 1 — MCI-036 as originally executed"); savefig("MCI-036_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Retrieval without the oracle (H1)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); MC = {"oracle_context": "#999999", "gated_context": "#DD8452", "retrieval": "#4C72B0", "retrieval_gate": "#8172B3", "scratch": "#55A868"}
kn = TB[TB.world != "novel"].groupby("sigma")[list(MC)].mean(); nv = TB[TB.world == "novel"].set_index("sigma")[list(MC)]
for nm, col in MC.items(): ax[0].semilogy(kn.index, np.maximum(kn[nm], 1e-7), "o-", color=col, label=nm.replace("_", " ")); ax[1].semilogy(nv.index, nv[nm], "o-", color=col, label=nm.replace("_", " "))
ax[0].set(xlabel="noise σ", ylabel="test MSE (log; 0 shown as 1e-7)", title="Known worlds (mean of three)"); ax[0].legend(fontsize=7); ax[1].set(xlabel="noise σ", ylabel="test MSE (log)", title="Novel world"); ax[1].legend(fontsize=7)
fig.suptitle("Fig. 2 — Finding the right record from data"); savefig("MCI-036_fig2_retrieval")
'''),
interp("F2", I),
M("### Figure 3 — Pre-test hump and blending (H2)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharex=True); CC = {"record_only": ("#999999", ":"), "gated": ("#DD8452", "-"), "blend": ("#4C72B0", "-"), "scratch": ("#55A868", "--")}
for a_, sg in zip(ax, [.1, .3]):
    g_ = TC[TC.sigma == sg]
    for nm, (col, ls) in CC.items(): a_.plot(g_.delta, g_[nm], ls, color=col, label=nm.replace("_", " "))
    a_.axvline(.5, color="k", lw=.6, ls=":"); a_.set(xlabel="deviation δ of truth from record", ylabel="test MSE", ylim=(0, 2.5*g_.scratch.mean()), title=f"σ = {sg}"); a_.legend(fontsize=8)
fig.suptitle("Fig. 3 — Accept/reject reuse has a risk hump; blending smooths it (dotted line: original novel world)"); savefig("MCI-036_fig3_hump")
'''),
interp("F3", I),
M("### Figure 4 — Value of a library against stale metadata (H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharex=True); DC = {"context only": "#999999", "gated": "#DD8452", "blend": "#4C72B0", "scratch": "#55A868"}
for a_, sg in zip(ax, [.1, .3]):
    for nm, col in DC.items(): a_.plot(pg, CURVES[sg][nm], color=col, ls="--" if nm == "scratch" else "-", label=nm)
    a_.set(xlabel="stale-metadata rate p", ylabel="expected test MSE", title=f"σ = {sg}"); a_.set_yscale("log"); a_.legend(fontsize=8)
fig.suptitle("Fig. 4 — How much wrong metadata a library can tolerate"); savefig("MCI-036_fig4_stale")
'''),
interp("F4", I),
M("## 7. Counterexamples\nThe original's counterexample (two mechanisms identical on all available actions, differing on an unavailable one) remains valid. Added: retrieval errors at high noise; the gate's risk hump; a break-even stale-metadata rate."),
C(r'''
print(TR[TR.sigma == .3].round(3).to_string(index=False)); print(); print(TD.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here.

**Strengths of the original.**
- Separation of structure (shared canonical form) from mechanism records (parameters, units, validity, provenance).
- Equal observation budgets; an exact χ² gate whose false-rejection rate is checked (≈ 5% for known worlds); a scratch baseline.
- A clear counterexample for unavailable actions and a candid statement of the oracle-context assumption.

**Findings**
1. *The audit line for MCI-035 is a hard-coded constant* (`print(..., (3, True, True))`), not a computed result. In the vault copy it is replaced by the executed D-012 check.
2. *Oracle context:* the benefit of the library for known worlds is computed with the correct record supplied. Retrieval from data recovers most of it at low noise, not at high noise.
3. *The gate is a pre-test estimator* with a risk hump (as in MCI-025); blending lowers the maximum risk.
4. *The library's net value depends on the stale-metadata rate,* which the original does not vary.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim; gate and scratch reused in B–D) |
| No oracle in selection | Retrieval (B) uses no metadata; oracle context is kept only as the original's reference |
| Standard baseline | Scratch least squares; empirical-Bayes blend; χ² novelty test |
| Misses and false discoveries | Retrieval confusion and novelty rates reported |
| Uncertainty, seeds, saved figures | 3000–4000 trials per cell; seeds 36, 3621, 3631; Part D is an analytic mixture of measured risks |

**Limitations.**
- Idealised log-linear responses, known σ, three records; the novel world and the deviation direction are chosen by the researcher.
- Part D assumes the same risks for every stale case (deviation 0.5); real libraries have a distribution of deviations.
- No retrieval by semantic metadata, no cost model for observations.
"""),
interp("CONC", I),
M(r"""
## 10. References

No external sources beyond standard decision theory (χ² tests, pre-test and empirical-Bayes estimators) are used. The pre-test phenomenon is treated with references in MCI-025.

**MCI records.** Audit: `quarantine/MCI-036/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-025 (structural transfer, pre-test hump, soft transfer), MCI-033 (library keys), MCI-035 (novelty and exclusion).
"""),
]
