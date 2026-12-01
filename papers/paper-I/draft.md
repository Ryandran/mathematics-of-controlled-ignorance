# Mathematical Foundations of Controlled Ignorance: Bounding Undetected Mechanisms under Limited Observations

**Ryandra Narlan** — independent researcher

> **Status: working draft v0.1 (1 December 2026). Not peer-reviewed.**
> - *Novelty.* No original contribution is claimed. A PRISMA 2020 prior-art review (SLR-P1, `literature/slr/paper-I/`, provisional pending second-reviewer verification) found exact or partial prior art for every component; the required attributions are listed in §6 of the SLR report and will be incorporated in v0.2 (decision D-002).
> - *Evidence.* Every result is labelled with its research status and linked to a registered claim (`claims/claim_registry.csv`) and to an executable notebook.
> - *Data.* All computational evidence is synthetic.
> - *AI assistance.* Prepared with AI assistance (Claude); derivations and code have been executed and audited internally but not independently replicated.

---

## Abstract

Scientific models are judged by what they explain. Their limits are usually stated informally, as "the residual is small" or "no anomaly was found". This paper asks a narrower question: when can the possibility that a mechanism has gone undetected be bounded, and how should such a bound be stated so that it remains honest when its assumptions fail?

We assemble a framework of *conditional ignorance certificates* from established mathematics.
- **Exact limits within a declared class.**
  - The supremum of a hidden residual consistent with the data is given exactly by McShane–Whitney envelopes, and is controlled by the covering radius of the observation sites.
  - The worst-case probability of missing a mechanism of measure w with n point observations is exactly 1 − nw, attained by a randomly shifted grid.
- **No limit without a declared class.** Without a declared regularity class, no finite set of point observations bounds anything. This failure is informational and cannot be repaired by safety factors: an inflated plug-in certificate fails exactly when no observation touches the mechanism.
- **Logical form of statistical certificates.** Certifying a worst-case miss probability over a scenario class is an intersection–union test that needs no multiplicity correction, and optional stopping and dependence between observations break naive certificates.
- **Behaviour under misspecification.** A certificate with an understated noise level inflates false alarms quickly, while a wrong regularity constant destroys coverage probability but leaves the magnitude of the error bounded by (L′ − L)ρ.

All results are either established results re-derived in this setting or computational findings on synthetic problems (156 registered claims, 53 recorded negative results across a 50-stage programme). The contribution offered for evaluation is integrative: a statement format for "what we do not know" that names its class, its logical form and its sensitivity to its own assumptions.

**Keywords:** epistemic uncertainty; optimal recovery; Lipschitz extension; covering; minimax detection; intersection–union test; certificates; misspecification

---

## 1. Introduction

### 1.1 The problem
A residual analysis that finds "nothing" says something only relative to:
- what could have been found;
- where and how densely the system was observed;
- what kind of mechanism is admitted as possible.

Statements of absence are therefore conditional by nature. The question is whether the conditions can be made explicit and quantitative. MCI asks it in a deliberately restricted form:

> Given a declared class of possible hidden mechanisms, an observation model and a policy, what can be guaranteed about the mechanisms that the observations may have missed, and how does that guarantee behave when the declarations are wrong?

### 1.2 What this paper does and does not do
**What it does.**
- It collects, re-derives and tests results that bound undetected mechanisms in three settings:
  - deterministic amplitude (§4);
  - detection probability (§5);
  - statistical certification (§6).
- It quantifies the behaviour of these bounds under violated assumptions (§7).

**What it does not do.**
- It does not propose a new theorem.
- It does not claim that "controlled ignorance" is a new discipline.
- It does not validate any certificate on real data.

The literature on optimal recovery, information-based complexity, minimax testing and distribution-free risk control covers the mathematical substance. Our aim is to show how these pieces combine into one statement format, and where that format fails.

### 1.3 Evidence base
The results come from a 50-stage exploratory programme (MCI-001 to MCI-050). Each stage:
- has been re-executed (40 exactly, 8 within floating-point tolerance, 2 with documented environment effects);
- has been audited against a fixed checklist (no oracle information in selection, standard baselines, misses and false discoveries reported, equal budgets, seeds, uncertainty);
- has been extended with three new hypotheses, tested in a public research notebook.

Claims are cited as CLAIM-nnn and rejected hypotheses as NR-nnn.

---

## 2. Related work

**Optimal recovery and information-based complexity.**
- *Recovery from point values:* the recovery of a function from finitely many values under smoothness constraints is the subject of optimal recovery (Micchelli, Rivlin & Winograd, 1976).
- *Extension:* the extremal functions consistent with Lipschitz data are the McShane–Whitney extensions (McShane, 1934).
- *Adaption:* information-based complexity shows that, for linear problems on convex symmetric classes, adaption improves worst-case error by at most a factor of two (Novak & Woźniakowski, 2008).
- *Dimension:* integration of smooth multivariate functions suffers the curse of dimensionality (Hinrichs, Novak, Ullrich & Woźniakowski, 2014).

Our amplitude results (§4) are instances of this theory.

**Nonparametric confidence.** Without restrictions on the function class, uniform nonparametric confidence statements are impossible or non-adaptive (Low, 1997). Our impossibility results (§4.4) are elementary versions of this phenomenon for point observations.

**Covering and detection.**
- *Covering:* the minimum density of circles covering the plane gives the limits of two-dimensional coverage (Kershner, 1939).
- *Maximal spacings:* the maximal spacing of n uniform points is of order (log n)/n (Devroye, 1981), which explains the cost of random designs.

**Binomial and sequential inference.**
- *Exact bounds:* exact binomial confidence bounds (Clopper & Pearson, 1934) underlie statistical certificates.
- *Intersection–union tests:* they allow a null hypothesis formed as a union to be rejected without multiplicity adjustment (Berger, 1982).
- *Confidence sequences:* anytime-valid confidence sequences address optional stopping (Howard, Ramdas, McAuliffe & Sekhon, 2021).

**Risk-controlling prediction.** Distribution-free risk-controlling prediction sets (Bates et al., 2021) and Learn-then-Test (Angelopoulos et al., 2021) certify expected loss with high probability. They are the closest modern analogue of the statistical certificates in §6. Whether worst-case miss certificates over a mechanism class add anything beyond these frameworks is, at present, an open question for the systematic review, not a claim.

**Model discrepancy.** Calibration of computer models with an explicit discrepancy term (Kennedy & O'Hagan, 2001) treats the unknown mechanism probabilistically. Our treatment is worst-case within a declared class.

---

## 3. Framework

### 3.1 Objects
A *certificate setting* consists of:
- a domain $X$ with metric $d$;
- a declared class $\mathcal H$ of possible residual mechanisms $h: X \to \mathbb R$;
- an observation model (sites $S \subset X$, noise law) and a policy $\pi$, possibly randomised or adaptive;
- a claim type:
  - an *amplitude bound* $\|h\|_\infty \le U(D)$;
  - a *detection guarantee* $\sup_{h \in \mathcal H_\tau} P_h(\text{miss}) \le \delta$;
  - a *statistical certificate* "the worst-case miss over a scenario family is ≤ δ", with confidence 1 − γ.

### 3.2 The statement format
We propose that every statement about undetected mechanisms be reported as a tuple

$$(\mathcal H,\ \text{observation model},\ \pi,\ \text{claim},\ \text{logical form},\ \text{sensitivity}),$$

where:
- the **logical form** says whether a statistical claim concerns a maximum, a simultaneous list or a single scenario;
- the **sensitivity** states how the claim changes if each declared constant (regularity, noise level, dependence) is wrong by a factor κ.

**Status:** Proposed framework (integrative). Its value over existing reporting practice (reliability demonstration, probability-of-detection studies, risk-controlling prediction) has not been established.

---

## 4. Deterministic bounds on hidden amplitude

### 4.1 Sharp Lipschitz bound
**Proposition 1** (established; McShane, 1934; MCI-042).
- *Setting:* let $h$ be L-Lipschitz on $(X, d)$, $|h(s)| \le \epsilon$ for $s \in S$, and $\rho = \sup_x d(x, S)$.
- *Bound:* then $\|h\|_\infty \le \epsilon + L\rho$.
- *Sharpness:* the bound is attained by $h^*(x) = \epsilon + L\,d(x,S)$.

**Status:** Analytically Verified (CLAIM-003).

On [0, 1], midpoint sites give $\rho = 1/(2n)$, which is optimal. Certifying a target δ therefore needs $n \ge L/(2(\delta - \epsilon))$.

*Audit note:* the original computation reported n = 101 for target 0.03 because of floating-point rounding; the exact minimum is 100.

### 4.2 Using the observed values
**Proposition 2** (established; McShane, 1934; optimal recovery).
- *Setting:* suppose $|h(s_i) - y_i| \le \epsilon$.
- *Exact supremum:* the supremum of $\|h\|_\infty$ over all consistent L-Lipschitz h is
$$\max\Big(\sup_x \min_i(y_i + \epsilon + L|x - s_i|),\ \sup_x\big(-\max_i(y_i - \epsilon - L|x - s_i|)\big)\Big),$$
which is never larger than $\max_i|y_i| + \epsilon + L\rho$.

**Status:** Analytically Verified, with computational confirmation (CLAIM-130).
- *Validity:* in 4000 synthetic cases the exact bound was never violated.
- *Size of the gain:* it reduced the median excess over the true amplitude by only 10–12%. The covering term Lρ near the maximum dominates, so *where* to observe matters more than *how* the values are used (NR-045).

### 4.3 Dimension and partial structure
- **Covering scales with dimension.** On $[0,1]^d$ the volume argument gives $n\,v_d\,\rho^d \ge 1$, so certificates scale as $n^{-1/d}$. Certifying an excess of 0.10 at L = 2 needs at least 128 points in d = 2 and about $6\cdot10^9$ in d = 8 (MCI-043; established).
- **Exact fill distance in 2-D.** It is computable from Voronoi vertices and boundary bisector points. A probe-lattice bracket $[r_P, r_P + \eta]$ contained it in 600 of 600 designs and overstated it by at most 5.4% (CLAIM-133; Computationally Tested).
- **Partial structure.** If each partial derivative is bounded, $|\partial_j h| \le L_j$, a product grid certifies exactly $\epsilon + \sum_j L_j/(2m_j)$.
  - This class makes "mostly low-dimensional" knowledge *valid*.
  - A reduced design that ignores weakly active coordinates pays $L_j/2$ per coordinate instead of being silently wrong.
  - Optimised level allocations beat both the reduced and the isotropic design when the inactive bounds are not negligible (e.g. 0.63 vs 1.05 vs 0.77 at n = 4096) (CLAIM-134; Analytically Verified).

### 4.4 No class, no bound
**Proposition 3** (established; MCI-044).
- *Setting:* for distinct sites $x_1, \dots, x_n$, let $p(x) = \prod_i (x - x_i)$.
- *Construction:* $h_A = A\,p/\|p\|_\infty$ is analytic, vanishes at every site and has norm A.
- *Consequence:* no finite amplitude bound holds over analytic functions from finitely many exact point values. This includes adaptive deterministic queries, which follow the same all-zero path.

**Status:** Analytically Verified (CLAIM-004).

**Proposition 4** (elementary; MCI-044).
- *Setting:* for a bump of half-width a, consider the plug-in certificate $\max|y| + c\,\hat L\rho$ with empirical Lipschitz constant $\hat L$.
- *Lower bound:* for every inflation factor c, it undercovers with probability at least the probability that no site lies in the bump's support.
- *Simulation:* undercoverage converged exactly to that probability; for example 0.853 for a = 0.01 and n = 8 at $c = 10^6$, with no failure after a site touched the support.

**Status:** Analytically Verified and Computationally Tested (CLAIM-136).

**Interpretation.** Data-only certification fails for an *informational* reason: when the data contain no trace of the mechanism, every function of the data fails together. Calibration constants cannot fix this.

With noisy data the plug-in is also unstable. For a smooth function it rarely undercovers, but its certificate grows from 0.97 at n = 16 to 29 at n = 512 because noisy secants overshoot the true L (CLAIM-138; NR-047). Regularity can be refuted by data but never confirmed (CLAIM-005).

---

## 5. Detection limits

**Proposition 5** (established; MCI-021, MCI-038, MCI-044).
- *Setting:* on the circle of circumference 1, a fixed unknown arc of length $w \le 1/n$ and n perfect point observations.
- *Lower bound:* every policy, randomised or adaptive with hit/miss feedback, misses with probability at least 1 − nw in the worst case.
- *Attainment:* a randomly shifted n-point grid attains 1 − nw. Independent uniform sites miss with the larger probability $(1-w)^n$.

**Status:** Analytically Verified (CLAIM-067) and Computationally Tested (CLAIM-137). For example, n = 16 and w = 0.05 give 0.20 for the grid against 0.44 for IID (Monte Carlo within 2 SE).

**Limits of the result.**
- *Two dimensions:* the tightness fails, with covering densities 1.21–1.58 (MCI-038; NR-041).
- *Resonance:* a fixed or LP-optimised design can be defeated by resonant targets outside its scenario class.
- *Universal safety:* stratified sampling never exceeds the IID bound for any measurable target (CLAIM-124).
- *Information:* gains beyond 1 − nw require extra information, such as directional feedback or reliable clues, not cleverer placement (CLAIM-123).

---

## 6. Statistical certificates and their logical form

When detection is validated by simulation or experiment rather than proved, the certificate is statistical.

**Proposition 6** (established; Berger, 1982; MCI-041).
- *Setting:* let $r_j$ be the miss probability in scenario j = 1…K, estimated from independent Bernoulli trials.
- *Test:* the decision "certify $\max_j r_j \le \delta$" made when every one-sided Clopper–Pearson bound at level γ is ≤ δ has false-certification probability ≤ γ. No adjustment for K is needed.
- *Distinction:* a list of K individual bounds, read simultaneously, does need adjustment (γ/K).

**Status:** Analytically Verified, with Computationally Tested consequences (CLAIM-127).
- *Example:* in MCI-041's example (true worst miss 0.435, target δ = 0.48, N = 2000 per scenario), the intersection–union test certifies with probability 0.94 and the Bonferroni version with 0.51.
- *Least favourable null:* the false-certification rate is 0.047.
- *Fresh run:* a run with the rule declared in advance certified the policy.
- *Reinterpretation:* the original's "NOT CERTIFIED" was a consequence of the decision rule, not of the policy (NR-044).

**Optional stopping.** Re-validating in batches until the certificate passes raises false certification at the null boundary from 0.044 (one look) to 0.088 (8 looks) and 0.102 (16 looks). Splitting γ over the looks restores control at a power cost (CLAIM-128). Confidence sequences (Howard et al., 2021) are the principled alternative.

**Dependence.**
- *The failure:* two-observation certificates built from single-observation calibration under independence undercover sharply under shared failure. Coverage is 0.81 at mixing weight λ = 0.1 and 0.06 at λ = 0.5.
- *Valid alternatives:* the Fréchet bound and direct validation of the joint event remain valid for every λ (CLAIM-129).

---

## 7. Sensitivity to declared assumptions

A coupled design (MCI-049) observes n sites m times with Gaussian noise. It reports an alarm when $\max_i|\bar Y_i| > q_\alpha\,\sigma/\sqrt m$ and an amplitude certificate $U = T + q_\gamma\,\sigma/\sqrt m + L/(2n)$.

**Noise level.**
- *Understated σ:* if the true noise is κ times the declared σ, false alarms rise to 21% at κ = 1.25 and 79% at κ = 2 (CLAIM-152).
- *Estimated σ:* plugging in the replicate estimate inflates false alarms to 15.5% at m = 2 (CLAIM-151).
- *Studentised quantiles:* studentised maximum-modulus quantiles restore 5% at every m and every κ, at a design-cost increase of 1.5–33% (CLAIM-156).

**Regularity.**
- *Coverage probability:* if the true Lipschitz constant is L′ > L, coverage collapses: 77% undercoverage at L′ = 2L and 96% at 3L.
- *Magnitude:* the shortfall is always ≤ (L′ − L)ρ (CLAIM-153).

We therefore recommend that every certificate report a sensitivity line of the form "if L is wrong by a factor κ, the bound is off by at most (κ − 1)Lρ".

**Certificate misspecification.** A detection certificate computed for a fixed detector fails under 20% misspecification of the mechanism class (MCI-037; NR-040).

---

## 8. Discussion

**What can be claimed.**
- Within a declared class, the possibility that a mechanism went undetected is bounded *exactly*, deterministically (envelopes, covering) or probabilistically (1 − nw, Clopper–Pearson with intersection–union logic).
- Outside it, nothing is bounded.
- In between, the dependence on the declared constants can be stated.

This three-part structure is the content of "controlled ignorance" as supported by the evidence.

**Relation to existing practice.**
- Engineering reliability demonstration and probability-of-detection studies use binomial bounds and zero-failure budgets.
- Risk-controlling prediction certifies expected loss.
- Optimal recovery gives the deterministic part.

The candidate value of the present format is the *joint* reporting of class, logical form and sensitivity. Whether this improves on existing practice must be shown on real applications. It is not shown here.

**Negative results.** Seventeen recorded negative results belong to this paper's topics. They include:
- the failure of plug-in regularity (NR-047);
- the modest value of the exact envelope (NR-045);
- the non-minimaxity of shifted grids in 2-D (NR-041);
- the rule artefact in the original certificate (NR-044).

They are part of the result: each marks a place where an intuitive general statement had to be replaced by a conditional one.

## 9. Limitations
- *Data:* all computational evidence is synthetic, so no certificate has been applied to real measurements.
- *Replication:* all results have been re-executed internally; none has been independently replicated.
- *Literature:* the review behind the related-work section is targeted, not systematic (MCI-048 covers 5 of about 90 works cited in the programme). Novelty is therefore not claimed.
- *Scope:* one-dimensional and two-dimensional examples dominate; high-dimensional certificates are treated only through the volume bound and coordinate-wise classes.
- *Assumptions:* the statistical results assume independent Bernoulli or Gaussian observations unless stated.

## 10. Conclusion
Ignorance about undetected mechanisms can be controlled only relative to a declared class.
- **Within the class:** established mathematics gives exact bounds.
- **Without it:** finite data give none.
- **Under a wrong class:** the error of a certificate can be bounded in magnitude even when its probability statement fails.

Stating all three, together with the logical form of any statistical claim, is the framework proposed here for evaluation.

---

## Data and code availability
All notebooks, raw outputs, audits, the claim registry and the negative-result records are at https://github.com/Ryandran/mathematics-of-controlled-ignorance (MIT for code, CC BY 4.0 for text). The relevant notebooks are MCI-021, 037, 038, 041, 042, 043, 044 and 049.

## AI-assistance statement
Analyses, code and text were prepared with the assistance of an AI system (Claude, Anthropic). All code was executed and audited, and all references were checked against bibliographic records. Responsibility for the content rests with the author.

## References
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2021). *Learn then test: Calibrating predictive algorithms to achieve risk control* (arXiv:2110.01052). https://doi.org/10.48550/arXiv.2110.01052
- Bates, S., Angelopoulos, A., Lei, L., Malik, J., & Jordan, M. I. (2021). *Distribution-free, risk-controlling prediction sets* (arXiv:2101.02703).
- Berger, R. L. (1982). Multiparameter hypothesis testing and acceptance sampling. *Technometrics, 24*(4), 295–300. https://doi.org/10.2307/1267823
- Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika, 26*(4), 404–413. https://doi.org/10.1093/biomet/26.4.404
- Devroye, L. (1981). Laws of the iterated logarithm for order statistics of uniform spacings. *The Annals of Probability, 9*(5), 860–867. https://doi.org/10.1214/aop/1176994313
- Hinrichs, A., Novak, E., Ullrich, M., & Woźniakowski, H. (2014). The curse of dimensionality for numerical integration of smooth functions. *Mathematics of Computation, 83*, 2853–2863. https://doi.org/10.1090/S0025-5718-2014-02855-X
- Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *The Annals of Statistics, 49*(2), 1055–1080. https://doi.org/10.1214/20-AOS1991
- Kennedy, M. C., & O'Hagan, A. (2001). Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B, 63*(3), 425–464. https://doi.org/10.1111/1467-9868.00294
- Kershner, R. (1939). The number of circles covering a set. *American Journal of Mathematics, 61*(3), 665–671. https://doi.org/10.2307/2371320
- Low, M. G. (1997). On nonparametric confidence intervals. *The Annals of Statistics, 25*(6), 2547–2554. https://doi.org/10.1214/aos/1030741084
- McShane, E. J. (1934). Extension of range of functions. *Bulletin of the American Mathematical Society, 40*(12), 837–842. https://doi.org/10.1090/S0002-9904-1934-05978-0
- Micchelli, C. A., Rivlin, T. J., & Winograd, S. (1976). The optimal recovery of smooth functions. *Numerische Mathematik, 26*, 191–200. https://doi.org/10.1007/BF01395972
- Novak, E., & Woźniakowski, H. (2008). *Tractability of multivariate problems, Volume I: Linear information.* European Mathematical Society. https://doi.org/10.4171/026
