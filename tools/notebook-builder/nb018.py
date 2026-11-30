from common import *

def cells(I):
    return [
identity("MCI-018", "Unknown Blind Spots", "MCI-018_Unknown_Blind_Spots.ipynb",
         "Can a system notice mechanisms its own detector is blind to, and what does it cost?",
         {"pillar": "I/III — Monitoring for the unexpected without losing sensitivity to the expected",
          "provenance": "Stage 18 of the initial 50-stage exploration; AI-assisted reconstruction (not historical code). This notebook reproduces it, audits it, and re-tests it under the MCI experiment standard D-011."}),
M(r"""
## 1. Background and hypotheses

MCI-017 showed that a set of observers is structurally blind to its common null space. MCI-018 separates two kinds of blindness:
- **Observation blindness.** The data never record the mechanism ($Ah = 0$). Nothing can be done without new measurements.
- **Detector blindness.** The data contain the mechanism, but the detector looks only at a projection $Pr$ of the residual $r = h + \varepsilon$ and discards the rest.

For detector blindness, the original compares four tests on a residual in $d = 32$ dimensions with a known subspace of $k = 8$:
- `Known`: only $\|Pr\|^2$;
- `Complement`: only $\|(I-P)r\|^2$;
- `Full`: $\|r\|^2$;
- `Union`: both projections, Šidák-corrected.

The comparison is at signal norm 6 and four angles to the known subspace. The derivations are correct, simulation matches theory to within 0.004, and the original concludes with a design principle: keep raw residuals and add a calibrated complementary detector. Its audit note cites the SHA-256 of MCI-017. That hash matches the archived original, so the cited file is the unmodified one.

| | Hypothesis | Type |
|---|---|---|
| **H0** | The original results reproduce. | Reproduction |
| **H1** | No detector is uniformly best. The full test maximises the *worst-case* power over directions. The union test trades some worst-case power for higher power near the known subspace. The dimension ratio $d/k$ sets the size of that trade. | Analytic test |
| **H2** | When noise variances are unknown, a modest independent calibration set (null residuals) restores exact calibration through F-type statistics, with a power cost that shrinks as the calibration set grows. | Baseline test |
| **H3** | Calibration protects only if the calibration noise is representative. A drift of the variance between calibration and use brings back false alarms. | Limit |
"""),
M(r"""
## 2. Mathematical formulation and derivation

### 2.1 Detector statistics (established)
With $r = h + \varepsilon$, $\varepsilon \sim N(0, \sigma^2 I_d)$, a rank-$k$ orthogonal projector $P$ and $Q = I - P$, the components $\|Pr\|^2/\sigma^2 \sim \chi^2_k(\lambda_P)$ and $\|Qr\|^2/\sigma^2 \sim \chi^2_{d-k}(\lambda_Q)$ are independent, with $\lambda_P = \|Ph\|^2/\sigma^2$ and $\lambda_Q = \|Qh\|^2/\sigma^2$. For a mechanism of norm $a$ at angle θ to the known subspace, $\lambda_P = a^2\cos^2\theta$ and $\lambda_Q = a^2\sin^2\theta$ (σ = 1).

### 2.2 Worst case and average over directions
The full test's power depends only on $\lambda_P + \lambda_Q = a^2$. It is the same at every angle, so its worst case equals its average. The union test with Šidák level $\alpha' = 1 - \sqrt{1-\alpha}$ is better near θ = 0, where it concentrates on $k$ dimensions, and worse at intermediate angles, where both components are weak.

Which test is preferable therefore depends on how likely each direction is. Under an isotropic prior, the fraction of energy in the known subspace is $\mathrm{Beta}(k/2, (d-k)/2)$ distributed, with mean $k/d$. Most random directions then lie mostly in the complement.

### 2.3 Unknown variances and calibration
If the variances $\sigma_P^2$ and $\sigma_Q^2$ of the two components are unknown, the test statistics cannot be standardised from the test data under the alternative. With $n_c$ independent null residuals, the estimates $\hat\sigma_P^2 = \sum\|Pr_j\|^2/(n_c k)$ and $\hat\sigma_Q^2 = \sum\|Qr_j\|^2/(n_c (d-k))$ give exact F statistics:
$$F_P = \frac{\|Pr\|^2/k}{\hat\sigma_P^2} \sim F_{k,\,n_c k}, \qquad F_Q = \frac{\|Qr\|^2/(d-k)}{\hat\sigma_Q^2} \sim F_{d-k,\,n_c(d-k)} .$$
These are independent of each other, so the Šidák union is exact again. If the test noise differs from the calibration noise by a factor $\kappa$, $F_Q$ is inflated by κ, and the false-alarm rate is no longer controlled.

*Status: §2.1 established and in the original; §2.2 elementary consequence; §2.3 standard F-test construction.*
"""),
M("## 3. Conceptual illustration\nLeft: the distinction between detector blindness and observation blindness. Right: distribution of the energy fraction in the known subspace for a random direction (d = 32, k = 8)."),
C(SETUP),
C(r'''
from scipy.stats import chi2, ncx2, ncf, f as fdist, beta
import scipy; print("SciPy", scipy.__version__)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); ax[0].axis("off")
for (x, y, t, c) in [(.15, .7, "raw residual\nr = h + ε", "#FFFFFF"), (.55, .85, "known detector\n‖Pr‖²", "#DDE8F5"), (.55, .5, "complement detector\n‖(I−P)r‖²", "#E3F1E3"),
                     (.15, .2, "recorded data\nAr only", "#F6E0E0"), (.6, .15, "h ∈ ker A:\nno detector can see it", "#F6E0E0")]:
    ax[0].text(x, y, t, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round", facecolor=c), transform=ax[0].transAxes)
for (x0, y0, x1, y1) in [(.25, .72, .45, .84), (.25, .68, .43, .53), (.25, .2, .47, .17)]:
    ax[0].annotate("", (x1, y1), (x0, y0), xycoords="axes fraction", arrowprops=dict(arrowstyle="->"))
ax[0].set_title("Detector blindness (top) vs observation blindness (bottom)")
xx = np.linspace(0, 1, 400); ax[1].plot(xx, beta.pdf(xx, 4, 12)); ax[1].axvline(8/32, ls="--", color="grey"); ax[1].set_xlabel("cos²θ = fraction of energy in the known subspace")
ax[1].set_ylabel("density, random direction"); ax[1].set_title("Beta(k/2, (d−k)/2), mean k/d = 0.25"); savefig("MCI-018_fig0_concept")
'''),
M(r"""
## 4. Experimental code

### 4.1 Part A — reproduction of the original MCI-018 experiment (H0)
Code copied from the original (seed 18): four detectors, 30,000 shared noise vectors, amplitudes 0–8 and angles 0–90°, exact power, then the observation-blindness and covariance-misspecification counterexamples.
"""),
C(r'''
rng = np.random.default_rng(18)
d, k, N, alpha, sigma = 32, 8, 30000, .05, 1.
noise = rng.normal(size=(N, d)); local = 1 - np.sqrt(1 - alpha)
crit = [chi2.ppf(1 - alpha, k), chi2.ppf(1 - alpha, d - k), chi2.ppf(1 - alpha, d), chi2.ppf(1 - local, k), chi2.ppf(1 - local, d - k)]
print('local size for union:', local); rows = []
for amp in [0, 2, 4, 6, 8]:
    for angle in [0, 30, 60, 90]:
        th = np.deg2rad(angle); h = np.zeros(d); h[0] = amp*np.cos(th); h[k] = amp*np.sin(th)
        r = noise + h; u = (r[:, :k]**2).sum(1); v = (r[:, k:]**2).sum(1)
        tests = [u > crit[0], v > crit[1], u + v > crit[2], (u > crit[3]) | (v > crit[4])]
        lp, lq = (h[:k]**2).sum(), (h[k:]**2).sum()
        exact = [ncx2.sf(crit[0], k, lp), ncx2.sf(crit[1], d - k, lq), ncx2.sf(crit[2], d, lp + lq), 1 - ncx2.cdf(crit[3], k, lp)*ncx2.cdf(crit[4], d - k, lq)]
        for name, z, t in zip(['Known', 'Complement', 'Full', 'Union'], tests, exact):
            est = z.mean(); rows.append((amp, angle, name, est, t, np.sqrt(est*(1 - est)/N)))
resA = pd.DataFrame(rows, columns=['amplitude', 'angle', 'detector', 'MC', 'exact', 'MC_SE'])
print(resA.query('amplitude==6').pivot(index='angle', columns='detector', values='MC').round(5).to_string())
print('null rates:', resA.query('amplitude==0 and angle==0').set_index('detector').MC.round(5).to_dict()); print('max absolute MC vs theory:', round(abs(resA.MC - resA.exact).max(), 6))
A = np.eye(d)[:k]; h = np.zeros(d); h[k] = 8; print('Maximum difference in recorded data:', np.max(abs(noise@A.T - (noise + h)@A.T)))
r_bad = noise.copy(); r_bad[:, k:] *= np.sqrt(2); u = (r_bad[:, :k]**2).sum(1); v = (r_bad[:, k:]**2).sum(1)
print('Union false alarm with misspecified covariance:', round(((u > crit[3]) | (v > crit[4])).mean(), 5))
print('Union false alarm after known variance correction:', round(((u > crit[3]) | (v/2 > crit[4])).mean(), 5))
'''),
M(r"""
### 4.2 Part B — worst case versus average over directions (H1)
Exact power on a fine angle grid (0–90°, 91 points) for amplitudes 2–10, for $(d, k) = (32, 8)$ and $(128, 8)$. Summaries per detector:
- the **worst-case** (minimum over angles) power;
- the **average under an isotropic prior**, using the Beta$(k/2, (d-k)/2)$ distribution of $\cos^2\theta$ (exact numerical integration);
- the **average under a prior concentrated near the known subspace**: $\cos^2\theta \sim$ Beta(8, 2), mean 0.8.
"""),
C(r'''
from scipy.integrate import quad
def powers(d_, k_, a, c2):
    loc = 1 - np.sqrt(1 - alpha); lp, lq = a*a*c2, a*a*(1 - c2)
    return {"Known": ncx2.sf(chi2.ppf(1 - alpha, k_), k_, lp), "Complement": ncx2.sf(chi2.ppf(1 - alpha, d_ - k_), d_ - k_, lq), "Full": ncx2.sf(chi2.ppf(1 - alpha, d_), d_, a*a),
            "Union": 1 - ncx2.cdf(chi2.ppf(1 - loc, k_), k_, lp)*ncx2.cdf(chi2.ppf(1 - loc, d_ - k_), d_ - k_, lq)}
DET = ["Known", "Complement", "Full", "Union"]; rows = []
for (d_, k_) in [(32, 8), (128, 8)]:
    for a in [2, 4, 6, 8, 10]:
        grid = np.cos(np.radians(np.linspace(0, 90, 91)))**2; P = {m: np.array([powers(d_, k_, a, c)[m] for c in grid]) for m in DET}
        for m in DET:
            iso = quad(lambda c: powers(d_, k_, a, c)[m]*beta.pdf(c, k_/2, (d_ - k_)/2), 0, 1, limit=200)[0]
            near = quad(lambda c: powers(d_, k_, a, c)[m]*beta.pdf(c, 8, 2), 0, 1, limit=200)[0]
            rows.append(dict(d=d_, k=k_, amplitude=a, detector=m, worst_case=P[m].min(), isotropic_avg=iso, near_known_avg=near))
RB = pd.DataFrame(rows)
for col in ["worst_case", "isotropic_avg", "near_known_avg"]:
    print(f"\nTable B — {col}"); print(RB.pivot_table(index=["d", "amplitude"], columns="detector", values=col)[DET].round(3).to_string())
'''),
M(r"""
### 4.3 Part C — unknown variances, calibrated by null data (H2, H3)
Seed 1818; 30,000 trials; $d = 32$, $k = 8$. The true noise SD is 1 in the known subspace and √2 in the complement (the original's misspecification), unknown to the tests. Each trial draws $n_c$ independent null residuals for calibration, then one test residual.
- **H2:** false alarm and power of the calibrated F-union test, for $n_c \in \{1, 2, 5, 20, 100\}$. It is compared with the original's oracle variance correction. Signal norm 6 at 0° and 90°, scaled to the true noise.
- **H3:** the calibration variance is $\sigma_Q^2 = 2$, but the test variance is $2\kappa$ with κ ∈ {1, 1.1, 1.25, 1.5}.
"""),
C(r'''
rng = np.random.default_rng(1818); N2 = 30000; sdP, sdQ = 1., np.sqrt(2.); loc = 1 - np.sqrt(1 - alpha); rows = []
def draw(n_rows, kappa=1.):
    return np.concatenate([sdP*rng.normal(size=(n_rows, k)), sdQ*np.sqrt(kappa)*rng.normal(size=(n_rows, d - k))], 1)
def f_union(test, s2P, s2Q, nc):
    FP = ((test[:, :k]**2).sum(1)/k)/s2P; FQ = ((test[:, k:]**2).sum(1)/(d - k))/s2Q
    return (FP > fdist.ppf(1 - loc, k, nc*k)) | (FQ > fdist.ppf(1 - loc, d - k, nc*(d - k)))
for nc in [1, 2, 5, 20, 100]:
    s2P = np.zeros(N2); s2Q = np.zeros(N2)
    for _ in range(nc):
        cal = draw(N2); s2P += (cal[:, :k]**2).sum(1); s2Q += (cal[:, k:]**2).sum(1)
    s2P /= nc*k; s2Q /= nc*(d - k)
    for label, hvec in [("null", np.zeros(d)), ("a = 6 at 0°", np.r_[6, np.zeros(d - 1)]), ("a = 6 at 90°", np.r_[np.zeros(k), 6*sdQ, np.zeros(d - k - 1)])]:
        test = draw(N2) + hvec
        oracle = (((test[:, :k]/sdP)**2).sum(1) > chi2.ppf(1 - loc, k)) | (((test[:, k:]/sdQ)**2).sum(1) > chi2.ppf(1 - loc, d - k))
        rows.append(dict(n_cal=nc, scenario=label, calibrated_F_union=f_union(test, s2P, s2Q, nc).mean(), oracle_known_variances=oracle.mean()))
RC = pd.DataFrame(rows); print("Table C1 — Calibrated F-union vs oracle variance correction (rejection rates)")
print(RC.pivot(index="n_cal", columns="scenario", values="calibrated_F_union").round(4).to_string()); print("\nOracle (known variances):"); print(RC.groupby("scenario").oracle_known_variances.mean().round(4).to_string())
rows = []
for kappa in [1., 1.1, 1.25, 1.5]:
    for nc in [5, 100]:
        s2P = np.zeros(N2); s2Q = np.zeros(N2)
        for _ in range(nc):
            cal = draw(N2); s2P += (cal[:, :k]**2).sum(1); s2Q += (cal[:, k:]**2).sum(1)
        s2P /= nc*k; s2Q /= nc*(d - k); test = draw(N2, kappa)
        rows.append(dict(kappa=kappa, n_cal=nc, false_alarm=f_union(test, s2P, s2Q, nc).mean()))
RC2 = pd.DataFrame(rows); print("\nTable C2 — False alarm when the test-time complement variance drifts by factor κ"); print(RC2.pivot(index="kappa", columns="n_cal", values="false_alarm").round(4).to_string())
'''),
M("## 5. Results tables\nTables A, B and C are printed above. Summary for d = 32, amplitude 6:"),
C(r'''
print(RB[(RB.d == 32) & (RB.amplitude == 6)].set_index("detector")[["worst_case", "isotropic_avg", "near_known_avg"]].loc[DET].round(3).to_string())
'''),
M("## 6. Figures and interpretation\n### Figure 1 — Original experiment reproduced"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); COLD = {"Known": "#4C72B0", "Complement": "#55A868", "Full": "#999999", "Union": "#C44E52"}
for m in DET:
    z = resA.query("amplitude==6 and detector==@m"); ax[0].plot(z.angle, 100*z.exact, color=COLD[m], label=m); ax[0].scatter(z.angle, 100*z.MC, color=COLD[m], s=20)
    z = resA.query("angle==90 and detector==@m"); ax[1].plot(z.amplitude, 100*z.exact, color=COLD[m], label=m); ax[1].scatter(z.amplitude, 100*z.MC, color=COLD[m], s=20)
ax[0].set_xlabel("angle to known subspace (°)"); ax[0].set_ylabel("detection (%)"); ax[0].set_title("Signal norm 6"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("signal norm"); ax[1].set_title("Orthogonal signal (90°)"); [a_.axhline(5, ls=":", color="grey") for a_ in ax]
fig.suptitle("Fig. 1 — MCI-018 as originally executed (lines exact, dots simulation)"); savefig("MCI-018_fig1_original")
'''),
interp("F1", I),
M("### Figure 2 — Worst case and averages over directions (H1)"),
C(r'''
fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
for i, d_ in enumerate([32, 128]):
    for j, col in enumerate(["worst_case", "isotropic_avg", "near_known_avg"]):
        g = RB[RB.d == d_]
        for m in DET: gg = g[g.detector == m]; ax[i, j].plot(gg.amplitude, gg[col], marker="o", color=COLD[m], label=m)
        ax[i, j].set_title(f"d = {d_}, k = 8: {col.replace('_', ' ')}", fontsize=10); ax[i, j].set_xlabel("signal norm")
ax[0, 0].set_ylabel("power"); ax[1, 0].set_ylabel("power"); ax[0, 0].legend(fontsize=8)
fig.suptitle("Fig. 2 — Exact power summaries over directions"); savefig("MCI-018_fig2_tradeoff")
'''),
interp("F2", I),
M("### Figure 3 — Calibration with null data, and its limit (H2, H3)"),
C(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for sc, c_ in [("null", "#999999"), ("a = 6 at 0°", "#4C72B0"), ("a = 6 at 90°", "#55A868")]:
    g = RC[RC.scenario == sc]; ax[0].plot(g.n_cal, g.calibrated_F_union, marker="o", color=c_, label=f"calibrated F-union, {sc}")
    ax[0].axhline(RC[RC.scenario == sc].oracle_known_variances.mean(), color=c_, ls=":", lw=1)
ax[0].set_xscale("log"); ax[0].set_xlabel("number of null calibration residuals n_c"); ax[0].set_ylabel("rejection rate"); ax[0].legend(fontsize=8); ax[0].set_title("Dotted: oracle with known variances")
for nc, mk in [(5, "o"), (100, "s")]:
    g = RC2[RC2.n_cal == nc]; ax[1].plot(g.kappa, g.false_alarm, marker=mk, label=f"n_c = {nc}")
ax[1].axhline(.05, ls=":", color="grey"); ax[1].set_xlabel("variance drift factor κ (test / calibration)"); ax[1].set_ylabel("false-alarm rate"); ax[1].legend(fontsize=8); ax[1].set_title("Calibration must be representative")
fig.suptitle("Fig. 3 — Unknown variances, d = 32, k = 8, 30,000 trials"); savefig("MCI-018_fig3_calibration")
'''),
interp("F3", I),
M("## 7. Counterexamples\nThe original's, reproduced: (i) with recorded data $Ar$ only, a mechanism in ker A of norm 8 leaves the data *exactly* unchanged; (ii) a variance misspecification in the complement raises the union's false alarms to 72%. Added: even correct calibration fails under drift (Table C2)."),
C(r'''
print(RC2.round(4).to_string(index=False))
'''),
interp("CE", I),
M(r"""
## 8. Scientific audit and limitations

**Reproduction.** An independent re-run of the original file (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2; original 3.13.5, 2.3.5, 1.17.0, 3.10.8) matched every printed value exactly except the version line. Part A reproduces it here. The SHA-256 the original cites for MCI-017 (`8ddc1b34…`) equals the hash of the archived original in `quarantine/MCI-017/`.

**Strengths of the original.**
- A clear distinction between observation, detector and practical blindness.
- Exact theory checked against simulation; a correct Šidák union.
- Counterexamples include covariance misspecification.
- Honest audit and scope; the previous file is identified by hash.

**Findings**
1. *Comparison at single angles only.* Whether the union beats the full test depends on the distribution of directions. Under an isotropic prior, most random directions lie mostly outside a small known subspace (Part B).
2. *Variance correction by oracle.* The fix for misspecification used the true variance. A data-based calibration (null runs) is the practical remedy, and it has its own limit (Part C).
3. *Text-only reproduction statement.* It is backed by a verifiable hash, but no executable check. Per D-012 the vault copy now contains the computed check.

| D-011 item | Status |
|---|---|
| Method tested is the method proposed | Yes (Part A verbatim) |
| No oracle in selection | Part C replaces the oracle variance with calibration data |
| Standard baseline | Worst-case and prior-averaged power; F-type calibrated tests |
| Truth outside the model | Observation blindness (original); variance drift (H3) |
| Misses and false discoveries | Power and false-alarm rates throughout |
| Uncertainty, seeds, saved figures | Yes; exact power for Parts A–B |

**Limitations.**
- Isotropic Gaussian noise within each subspace; a single mechanism direction.
- Two priors over directions; calibration residuals assumed exactly null.
- Šidák union only; other combinations (e.g. weighted level allocation, Fisher's method) were not tested.
"""),
interp("CONC", I),
M(r"""
## 10. References

- Šidák, Z. (1967). Rectangular confidence regions for the means of multivariate normal distributions. *Journal of the American Statistical Association, 62*(318), 626–633. https://doi.org/10.1080/01621459.1967.10482935

**MCI records.** Audit: `quarantine/MCI-018/AUDIT.md` · Decisions D-011, D-012 · Related: MCI-016 (calibration by controls), MCI-017 (blind spots).
"""),
]
