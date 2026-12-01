# Risk-Aware Adaptive Scientific Discovery: Optimal Experimental Strategies for Reducing Epistemic Ignorance

**Ryandra Narlan** — independent researcher

> **Status: working draft v0.1 (1 December 2026). Not peer-reviewed.**
> - *Novelty.* No original contribution is claimed; originality claims are frozen until a systematic literature review is complete (decision D-002).
> - *Evidence.* Results carry research-status labels and link to registered claims and executable notebooks.
> - *Data.* All computational evidence is synthetic.
> - *AI assistance.* Prepared with AI assistance (Claude); internally re-executed and audited, not independently replicated.

---

## Abstract

Paper I shows that the possibility of an undetected mechanism can be bounded only within a declared class, and that within the class the bound is controlled by the geometry of the observations. This paper asks how observations should be chosen to make such bounds small under limited budgets and unequal costs, and when choosing adaptively helps.

**Design as covering.** For amplitude certificates, design reduces to metric covering (k-center).
- Farthest-first insertion guarantees a factor 2.
- One-swap local search raises the share of exactly optimal designs from 44% to 82%.
- Under unequal costs, intuitive greedy repairs remain unbounded, whereas the Hochbaum–Shmoys algorithm stays within its proven factor 3.

**Randomisation and robustness.**
- Stratified randomisation never exceeds the IID bound for any target geometry.
- IID designs lose a factor log n in fill distance, while jittered designs lose at most 2.
- Optimising a design over a finite scenario list creates blind spots outside it. At budget 16 the price of out-of-class safety is half a percentage point.

**Adaptivity.**
- It cannot improve worst-case guarantees by more than a factor 2 on convex symmetric classes, and a maximum-targeted rule is up to 2× worse on the worst-case path.
- It halves the certificate excess on typical functions once enough queries are available.
- It keeps regret below 3.8 over 300 searches when clue reliability must be learned.
- It becomes exponentially valuable with directional feedback.

**Sequential campaigns.** They must use nested designs. Optimal designs for consecutive budgets are rarely nested, and a nested campaign pays 19–36% on average.

**Objectives.** A multi-loss scalar objective makes a joint decision only when its tasks share resources. Its weights are meaningless without fixed normalisations.

The contribution offered for evaluation is a set of guarantee-annotated design rules for reducing epistemic ignorance, with their measured costs and failure modes.

**Keywords:** experimental design; k-center; covering; stratified sampling; adaptivity; regret; sequential design; budgeted optimisation

---

## 1. Introduction
Reducing ignorance means making the class of mechanisms consistent with the observations smaller, or making a certificate about it tighter. Both depend on *where* and *how often* the system is observed. Classical optimal design (Chaloner & Verdinelli, 1995) addresses parameter estimation and model discrimination (Atkinson & Fedorov, 1975). Here the target is different: a worst-case guarantee about mechanisms that the current model does not contain. The relevant geometry is covering rather than information matrices.

**Questions.**
1. What design minimises a worst-case amplitude certificate, and how close do practical algorithms come (§3)?
2. How should randomisation be used without losing coverage (§4)?
3. When does adaptivity help (§5)?
4. What does a sequential campaign cost, compared with a design for a known budget (§6)?
5. How should multiple objectives be combined (§7)?

---

## 2. Setting and evidence base
- *Setting:* a declared regularity class as in Paper I. For amplitude certificates, $U = \epsilon + L\,\rho(S)$ with covering radius ρ. For detection, the miss probability of a mechanism of measure w.
- *Costs:* the number of observations, or site-specific costs where stated.
- *Evidence:* all experiments are synthetic, with fixed seeds, and are reported in public notebooks (MCI-012, 019, 021, 023, 024, 038–040, 042, 043, 045, 047, 049, 050). Claims are cited as CLAIM-nnn and rejected hypotheses as NR-nnn.

---

## 3. Design for certificates is covering

**Equal costs.** Minimising $\max_x d(x,S)$ over |S| = k is the metric k-center problem.

**Proposition 1** (established; Gonzalez, 1985). Farthest-first insertion is within a factor 2 of optimal, and the factor is tight.

**Status:** Established Knowledge, re-verified in MCI-045.

**Empirical quality.** Over 300 random 12-site instances with k = 3:
- the first-start greedy averages 1.31× the exact optimum;
- the best of 12 starts averages 1.07× and is optimal in 46% of instances;
- random designs average 1.66× and reach 3.1× (MCI-045).

**Local search.** One-swap local search from the best greedy design needs 0.6 swaps on average. It raises the share of optimal designs from 44% to 82% and the mean ratio from 1.065 to 1.018. The worst case (1.41) does not improve (CLAIM-140).

**Unequal costs.** With site costs and a budget, the problem becomes the weighted (knapsack) center problem.
- *Cost trap:* a cost-naive farthest-first rule is unbounded on a simple trap family, with radius m against optimum 1 (MCI-045).
- *Gain-per-cost greedy:* it is the best rule on average over 300 random instances (1.23× vs 1.40× for cost-naive), yet it is *also* unbounded on the trap, reaching radius 21 at m = 32.
- *Hochbaum–Shmoys:* the algorithm stays within its proven factor 3, at 2–3 on the trap and at most 2.24 on random instances (CLAIM-139; NR-048).

**Rule.** For budgeted design, use an algorithm with a proven guarantee, or solve exactly when the instance is small, then polish by local search. Intuitive repairs are not guarantees.

**Dimension and partial structure.** With coordinate-wise derivative bounds $L_j$, the certificate of a product grid is $\epsilon + \sum_j L_j/(2m_j)$. Exact enumeration of the levels allocates resolution in proportion to regularity and beats isotropic and reduced designs when weak coordinates matter (CLAIM-134).

---

## 4. Randomisation without losing coverage

**Fixed designs resonate.** A deterministic design, or a design optimised over a finite list of scenarios, can be defeated by geometries outside that list.
- *Example:* an LP-optimised mixture of grids over target periodicities k = 1…16 has worst-case miss 0.435 in-class, slightly below IID's 0.440. It rises to 0.51 on held-out periodicities and 0.72 at the resonant period lcm(1,…,16) (MCI-040).
- *Larger budgets:* at budget 32 the in-class gain grows to 9.2 points, and the resonance exposure to 40 points (CLAIM-126; NR-043).

**Stratification is universally safe.**
- *Proposition 2* (elementary; MCI-038, MCI-040). One uniform point in each of B cells misses a target of measure w with probability $\prod_i(1 - B m_i) \le (1 - w)^B$, the IID value, for *every* measurable target.
- *Status:* Analytically Verified (CLAIM-124).
- *Empirically:* stratified sampling equals the IID bound in the worst case and is better on contiguous targets. Restricting to universally safe designs costs 0.49 points in-class at B = 16 (CLAIM-125).

**IID loses a log factor; jitter does not.**
- *IID:* the fill distance of n uniform sites is about (log n)/n, against 1/(2n) for midpoints (Devroye, 1981). Its median ratio to optimal is 3.6, 6.0 and 8.7 for n = 16, 256 and 4096.
- *Jitter:* a jittered design never exceeds 2 (CLAIM-132).

**"Space-filling" labels must be checked.** At n = 64 in the unit square:
- scrambled Sobol nets match jitter (1.60× and 1.64× the grid's fill distance);
- Halton (1.78×) and Latin hypercube (2.25×) cover poorly;
- IID reaches 2.46× (CLAIM-135; NR-046).

**Rule.** Randomise *within strata*, using jitter or nets at their natural sizes, so as to keep coverage and protect against resonance.

---

## 5. When does adaptivity help?

**Worst case: little or not at all.**
- *Theory:* for recovery problems that are linear on convex symmetric classes, adaption improves the worst-case error by at most a factor of two (Novak & Woźniakowski, 2008). For detection with hit/miss feedback, the all-negative path of any policy is fixed, so the bound 1 − nw of Paper I holds for adaptive policies too.
- *Observation:* a Piyavskii–Shubert-type rule that queries where the current amplitude bound is attained (Shubert, 1972) is up to 2× *worse* than midpoints on the zero-data path. It produces nested farthest-point designs (CLAIM-131; NR-045).

**Typical case: substantial, after a crossover.**
- *Shubert-type rule on random residuals:* worse than midpoints with 4–8 queries, better from about 16, and at 32 it halves the excess for 99% of functions (CLAIM-131).
- *Two-stage search:* gradual narrowing with a fresh confirmatory test dominates single-stage adaptive focus and balanced designs for moderate dimension and signal (CLAIM-062).
- *Single-stage focus:* not generally superior (CLAIM-061; NR-022).

**Repeated searches and side information.**
- *Single searches:* when a clue of unknown reliability guides a single search, fixed search is minimax, but its worst regret is 0.625. A hedge bounds regret at 0.169 (CLAIM-121).
- *Repeated searches:* across 300 searches sharing the clue source, Thompson sampling (Thompson, 1933) keeps cumulative regret ≤ 3.8, against 162 and 57 for the two fixed policies (CLAIM-122).
- *Directional feedback:* with feedback, even only 65% reliable, probabilistic bisection (Waeber, Frazier & Henderson, 2013) needs a median of 20 queries instead of up to 100 (CLAIM-123; NR-042).

**Information-based design.**
- *Halving:* adaptive posterior halving identifies one of 256 laws with 1.07× the Fano bound, against 4.4× for repeated reads (CLAIM-038).
- *Uncertainty sampling:* it matches expected-information-gain design at about 100× lower cost (CLAIM-044).
- *Re-ranking:* re-ranking experiments by marginal gain per cost beats static rankings. A best-single safeguard is needed because decision gain is not submodular (CLAIM-041/042).

**Testing adaptive advantages.** Small advantages must be tested on paired trials with calibrated decision rules. In MCI-046 an apparent 2-point advantage became +0.7 pp (p = 0.11) and, after calibration, −0.6 pp (p = 0.12) (CLAIM-144).

**Rule.** Adaptivity buys tightness on typical problems, over repeated searches and with richer feedback. It does not buy worst-case guarantees, which must come from the design-time covering.

---

## 6. Sequential campaigns pay for nesting
- **Nestedness.** A sequential experimenter commits to $S_1 \subset S_2 \subset \dots$. In 200 random 20-site instances, an optimal k-design is contained in an optimal (k+1)-design in only 13–58% of cases per step, and in no instance for all k ≤ 6.
- **The premium.** The nested farthest-first sequence averages 1.19–1.36× the per-budget optimum (maximum 1.86) (CLAIM-141).
- **Stopping.** For one-time discoveries, every adaptive policy is a cutoff policy, and stopping at discovery dominates any static exploration share (CLAIM-073). With cumulative-effort discoveries, utility is non-concave and first-order rules fail (CLAIM-075; NR-026).

**Rule.** Decide whether a campaign optimises the design for a planned budget or performance at every stopping time, and report the other.

---

## 7. Objectives that decide something
- **Separability.** A five-loss scalar objective over (model degree, search budget) — fit, complexity, miss risk, cost and extrapolation — is *exactly separable*. For 20,000 of 20,000 weight vectors, the joint optimum equals the two separate optima (CLAIM-145; NR-050).
- **Normalisations.** Rescaling one loss by a factor 10 changes the decision for 19–79% of weight vectors, while the Pareto set never changes (CLAIM-147).
- **Extrapolation.** The extrapolation term is not estimable from in-range data. AIC, BIC and cross-validation have 2.5–2.8× the oracle's median extrapolation error, and a fixed conservative rule beats them (CLAIM-146).
- **Coupling.** A genuinely coupled formulation shares observations between detection, amplitude certification and cost (MCI-049).
  - *Known σ:* with L = 2, σ = 0.1 and α = γ = 0.05, the cheapest design for a no-alarm bound below τ = 0.30 is 8 sites × 10 replicates (80 observations).
  - *Unknown σ:* studentised quantiles are required, and they raise the minimum cost by 1.5% (τ = 0.15) to 33% (τ = 0.5) (CLAIM-151, CLAIM-156).

**Rule.** State objectives as constraints (risk ≤ δ, cost ≤ B) with a declared primary loss, report Pareto sets, and fix normalisations in advance.

---

## 8. Discussion
The results organise into a short list of design principles, each with its guarantee and its measured cost.

| Principle | Guarantee | Measured cost or failure |
|---|---|---|
| Cover, then polish | Factor 2 (equal costs), 3 (budgets) | Local search adds 44% → 82% optimal; intuitive cost rules unbounded |
| Randomise within strata | Never worse than IID for any target | ≤ 2× optimal fill distance; IID loses log n |
| Do not optimise over a finite scenario list alone | — | Resonance exposure up to 40 pp |
| Use adaptivity for typical cases and repeated searches | No worst-case gain beyond factor 2 | Crossover at ~16 queries; up to 2× worse on worst-case path |
| Plan for nesting | Farthest-first 2-competitive at every k | 19–36% average premium |
| Couple objectives; fix units | — | Separable objectives decide nothing; units change 19–79% of decisions |

None of these principles is new in isolation. They are classical results from covering, approximation algorithms, survey sampling and sequential analysis. The candidate contribution is their assembly into an ignorance-reduction workflow with quantified trade-offs. Whether this assembly adds value over Bayesian experimental design or active learning on real problems has not been tested.

**Negative results.** Twelve recorded negative results belong to this paper's topics. Examples:
- a systematic grid is not generally better than random sampling (NR-024);
- static exploration shares are wrong (NR-026);
- individual leverage rankings do not build good portfolios (NR-027);
- LP-robust mixtures are not small-gain in general (NR-043);
- low discrepancy does not imply poor covering for Sobol nets (NR-046);
- gain-per-cost greedy is unbounded (NR-048).

## 9. Limitations
- *Data and replication:* synthetic problems only; no real costs, constraints or measurement data; no independent replication.
- *Instance size:* small instances were used so that exact optima are available; scaling to large candidate sets is not tested.
- *Baselines:* Bayesian design is compared only indirectly (information gain and uncertainty sampling in MCI-013); comparison with modern Bayesian optimisation and active learning is missing.
- *Literature:* the review is targeted, not systematic.

## 10. Conclusion
Reducing epistemic ignorance under a budget is, at its core, a covering problem with known guarantees. Randomisation should be stratified. Adaptivity should be used where it measurably helps: typical cases, repeated searches and richer feedback. Sequential campaigns should report what nesting costs them, and objectives should couple the tasks they claim to balance. Each rule above comes with its guarantee and with the circumstances in which it fails.

---

## Data and code availability
https://github.com/Ryandran/mathematics-of-controlled-ignorance — notebooks MCI-012, 019, 021, 023, 024, 038, 039, 040, 042, 043, 045, 046, 047, 049, 050; claim registry; negative results.

## AI-assistance statement
Prepared with the assistance of an AI system (Claude, Anthropic). Code was executed and audited, and references were checked against bibliographic records. Responsibility rests with the author.

## References
- Atkinson, A. C., & Fedorov, V. V. (1975). The design of experiments for discriminating between two rival models. *Biometrika, 62*(1), 57–70. https://doi.org/10.1093/biomet/62.1.57
- Chaloner, K., & Verdinelli, I. (1995). Bayesian experimental design: A review. *Statistical Science, 10*(3), 273–304. https://doi.org/10.1214/ss/1177009939
- Devroye, L. (1981). Laws of the iterated logarithm for order statistics of uniform spacings. *The Annals of Probability, 9*(5), 860–867. https://doi.org/10.1214/aop/1176994313
- Gonzalez, T. F. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science, 38*, 293–306. https://doi.org/10.1016/0304-3975(85)90224-5
- Hochbaum, D. S., & Shmoys, D. B. (1986). A unified approach to approximation algorithms for bottleneck problems. *Journal of the ACM, 33*(3), 533–550. https://doi.org/10.1145/5925.5933
- Novak, E., & Woźniakowski, H. (2008). *Tractability of multivariate problems, Volume I: Linear information.* European Mathematical Society. https://doi.org/10.4171/026
- Shubert, B. O. (1972). A sequential method seeking the global maximum of a function. *SIAM Journal on Numerical Analysis, 9*(3), 379–388. https://doi.org/10.1137/0709036
- Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in view of the evidence of two samples. *Biometrika, 25*(3/4), 285–294. https://doi.org/10.1093/biomet/25.3-4.285
- Waeber, R., Frazier, P. I., & Henderson, S. G. (2013). Bisection search with noisy responses. *SIAM Journal on Control and Optimization, 51*(3). https://doi.org/10.1137/120861898
