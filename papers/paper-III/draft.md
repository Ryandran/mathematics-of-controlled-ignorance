# Autonomous Scientific Discovery through Adaptive Epistemic Expansion and Risk-Aware Hypothesis Generation

**Ryandra Narlan** — independent researcher

> **Status: working draft v0.1 (1 December 2026). Not peer-reviewed. Position paper with negative results.**
> - *Novelty.* No original contribution is claimed (decision D-002).
> - *Scope of the claim.* No system described here generates hypotheses beyond a preprogrammed library, and none has been tested on real data. The paper therefore makes **no claim of autonomous discovery**. It reports what a sequence of synthetic experiments shows about the conditions such a claim would have to meet.
> - *AI assistance.* Prepared with AI assistance (Claude); internally re-executed and audited, not independently replicated.

---

## Abstract

Autonomous discovery systems expand their hypothesis spaces when the data contradict them, select informative experiments, and accept candidates that survive validation. Papers I and II give the conditions under which ignorance about undetected mechanisms can be bounded and reduced. This paper examines the third step: *expanding* a hypothesis class and *accepting* new hypotheses.

The evidence comes from 20 stages of a 50-stage synthetic programme: scores, codes, grammars, transfer, libraries, equivalence keys and a prototype engine. It is largely negative and points to specific requirements.

**Selection and expansion.**
- Training-only discovery scores and hand-built description lengths do not beat standard criteria (BIC).
- Adaptive grammar expansion is the heredity principle, and it fails silently when its prior about where structure lies is wrong.
- Invariance identifies only what the environments perturb.

**Libraries and transfer.**
- Validation-gated transfer has a pre-test risk hump of up to 3× the risk of not transferring, which soft transfer avoids.
- Richer libraries hide missing structure.
- Standard prediction intervals miss structural ignorance.

**Acceptance.**
- A prototype engine accepts near-library mechanisms as library members in 73–91% of runs.
- Its validation threshold must be calibrated for fitted parameters, and an exact correction restores nominal error.
- Apparent advantages of adaptive design vanish under paired, calibrated tests.

**Requirements.** An autonomous system that claims discovery must:
1. separate *rejecting* a model from *identifying* a replacement;
2. report with every acceptance the smallest mismatch its validation could have detected;
3. calibrate every decision threshold for what it has fitted;
4. derive regularity and extrapolation assumptions from outside the data it certifies;
5. log its expansion prior as an assumption.

**Keywords:** automated discovery; symbolic regression; model selection; hypothesis-space expansion; transfer learning; validation; detection limit; abstention

---

## 1. Introduction
Systems that distil equations from data (Schmidt & Lipson, 2009; Brunton, Proctor & Kutz, 2016) and robot scientists that close the hypothesis–experiment loop (King et al., 2009) show that parts of discovery can be automated. Invariance-based methods add causal content where environments allow it (Peters, Bühlmann & Meinshausen, 2016). Query-by-committee and related active-learning rules choose informative experiments (Seung, Opper & Sompolinsky, 1992).

These systems succeed when the true mechanism lies inside, or close to, their hypothesis space. What happens when it does not?

This paper asks what an autonomous system must do *at the boundary* of its hypothesis space:
- recognise that its current class is inadequate;
- expand the class;
- decide whether a candidate in the expanded class is acceptable;

all while keeping the guarantees of Papers I and II. We do not build such a system. We report the conditions that a sequence of synthetic experiments shows it would need to satisfy.

---

## 2. Evidence base
The evidence comes from stages MCI-001 to 006, 013, 025 to 036 and 046 of the programme. Each was re-executed, audited and extended with three new hypotheses in public notebooks. In total there are 58 registered claims (4 analytically verified, 45 computationally tested, 4 rejected) and 22 negative results. All problems are synthetic, with known ground truth.

---

## 3. Recognising and expanding

**Scores and codes.**
- *Product score:* a product score of compression, prediction, unification and testability, computed without oracle information, underfits at moderate noise and does not improve with data (CLAIM-009; NR-001, NR-005).
- *Two-part code:* a hand-built two-part description length recovers the true family less often than BIC (Schwarz, 1978) (CLAIM-010; NR-006).
- *Gain rule:* the expected-gain rule for orthonormal dictionaries equals Mallows' Cp (Mallows, 1973) (CLAIM-011).

The lesson is that discovery scores should be compared with standard model-selection criteria before being proposed.

**Residual-driven search.**
- *Greedy selection:* in a collinear dictionary, greedy residual-driven selection does not recover structure that best-subset BIC finds (CLAIM-015/016; NR-007).
- *Size growth:* growth of the selected model size with n can *signal* an out-of-dictionary mechanism (CLAIM-017, exploratory).
- *Information gain:* posterior halving nearly reaches the information bound within the class, but out-of-class laws are caught only by fresh data (CLAIM-038, CLAIM-040).

**Grammar expansion.**
- *Equivalence:* adaptive grammar expansion based on promising parents is the weak-heredity principle (CLAIM-018).
- *Performance:* under a neutral distribution of truths it loses to a fixed list (CLAIM-019; NR-008), and it fails silently when the parent is not the dominant effect (CLAIM-021).
- *Interactions:* a heredity grammar cannot express interaction meta-laws without parent main effects, and recovers them in 0% of cases (CLAIM-090).

The general statement is: *every expansion rule embodies a prior over where missing structure lies* (CLAIM-022, exploratory). That prior should be stated and paired with a failure check.

**Invariance.**
- *When it works:* invariant causal prediction keeps false claims at the nominal level when its assumptions hold.
- *When it abstains:* it abstains in 95–100% of cases when environments do not perturb the relevant variables.
- *When it misleads:* it confidently names a descendant proxy when the mechanism itself changes across environments (CLAIM-023/024; NR-009).

Identifiability by invariance is a property of the experiments, and must be planned at the design stage (CLAIM-025).

---

## 4. Reusing structure: transfer, libraries and equivalence

**Transfer.**
- *Gated transfer:* a validation gate on transferred structure is a pre-test estimator. For moderate mismatch its risk reaches 3.0× that of never transferring (CLAIM-079; NR-028).
- *Soft transfer:* shrinkage towards the template has the smallest worst-case risk and keeps two thirds of the transfer gain (CLAIM-080).
- *Assumed noise:* a gate that assumes a noise level is badly miscalibrated when that level is wrong (64% false rejection), whereas an F-gate with estimated noise holds 5% (CLAIM-081).

**Libraries.**
- *Compression:* a template library selected by code length compresses its own training corpus even without structure, but *expands* held-out laws (CLAIM-082; NR-029).
- *Hidden gaps:* a richer, near-collinear library hides a missing term from lack-of-fit tests, which a lean library detects (CLAIM-083).
- *Withheld members:* prediction of withheld family members depends on the assumed meta-law class. Nominal 95% intervals cover only 22–53% under mild misspecification, and lack-of-fit guards fail silently (CLAIM-085–087; NR-030).
- *Selection:* BIC forward selection makes about one false inclusion per replicate (CLAIM-088; NR-031), and naive post-selection intervals fail (CLAIM-089).

**Equivalence and canonical keys (MCI-029 to MCI-036).**
- *Latent structure:* scree-ratio rank rules and PCA projections do not reliably reveal latent structure (NR-032).
- *Exact invariants:* exact similarity invariants are fragile, with error scaling with condition number times noise (NR-033).
- *Local fingerprints:* they do not identify nonlinear laws (NR-034).
- *Refined invariants:* they do not by themselves give a reliable equivalence test (NR-035).
- *Canonical keys:* they do not compress a library by ~99% without loss or merging (NR-036).
- *Time-scale-invariant keys:* they fail under noise (NR-037).
- *Mechanisms:* mechanism-selective interventions do not by themselves identify the mechanism (NR-038).
- *Context-indexed libraries:* they do not reliably reduce transfer risk (NR-039).

**Common pattern.** Structure reuse is valuable when the reused structure is correct. It is dangerous when an accept/reject gate, an exact key or a library hides the uncertainty about that correctness. Soft, uncertainty-carrying reuse is consistently safer.

---

## 5. Accepting a hypothesis

**Confidence within a grammar is not correctness.** In a 72-law grammar loop, posterior confidence above 0.95 coexists with a wrong exact law whenever the true law lies just outside the grammar. Fresh-data χ² checks detect near-grammar laws only above a power-determined limit (CLAIM-045). Each accepted law should therefore come with the smallest departure the data could still hide (CLAIM-046, exploratory).

**A prototype engine (MCI-046).** The engine:
- tests a baseline library;
- expands it when lack of fit is detected;
- places diagnostic observations;
- validates the selected candidate on fresh data.

**Results.**
- *In-library truths:* it recovers them and never accepts a far out-of-library truth (sin 3πx).
- *Near-library truths:* when the truth is a library member plus a small unmodelled term (sin πx + c·x²), it selects the library member in every run. Validation accepts it in 87–91% of runs at c = 0.05 and 73–78% at c = 0.10 (CLAIM-142; NR-049). Quadrupling the validation data helps only at c = 0.10.
- *Threshold calibration:* the validation threshold ignores the uncertainty of the fitted amplitude and over-rejects correct models (5.8–8.8% for a nominal 5%). Using the exact residual covariance $\sigma^2(I + f_v f_v^\top/\|f_t\|^2)$ restores 4.2–6.1% (CLAIM-143).
- *Adaptive design:* the apparent 2-point advantage of the engine's adaptive design is not significant under a paired test, and reverses sign after calibration (CLAIM-144).

**Objectives.** A scalar objective balancing fit, complexity, risk, cost and extrapolation (MCI-047) is exactly separable (CLAIM-145; NR-050). Its extrapolation term is an oracle quantity that in-range selectors do not estimate (CLAIM-146).

---

## 6. Requirements for a claim of autonomous discovery
The evidence supports five requirements. They are stated as *requirements* (Proposed Hypothesis), not results.

1. **Separate rejection from identification.** Rejecting a model shows ignorance; it does not supply a replacement. A system must report "class inadequate, replacement unknown" as an outcome (MCI-046 original; CLAIM-040).
2. **Report the detection limit with every acceptance.** "Validated" means "not contradicted at this resolution". The minimum detectable mismatch, in the units of the mechanism, must accompany each accepted hypothesis (CLAIM-045/046, CLAIM-142). This is the near-library analogue of Paper I's amplitude certificate.
3. **Calibrate every threshold for what was fitted and selected.** Lack-of-fit and validation tests must use exact or simulated null distributions that account for fitted parameters, selection and adaptive design (CLAIM-081, CLAIM-089, CLAIM-143).
4. **Take regularity and extrapolation assumptions from outside the certified data.** Plug-in regularity is unstable (Paper I, §4.4), and in-range selectors do not estimate extrapolation risk (CLAIM-146). Physics, separate calibration or declared stress scenarios must supply them.
5. **Log the expansion prior.** Every rule for expanding the hypothesis class (heredity, library growth, grammar depth) is a prior about where missing structure lies. It must be logged, together with a check that would reveal its failure (CLAIM-022).

These requirements are consistent with, and narrower than, the publication gate stated in MCI-050: genuine symbolic generation beyond the initial library, held-out mechanism families, calibrated rejection, and comparison with symbolic regression and active learning.

---

## 7. Discussion
The record for this pillar is mostly negative: 22 recorded negative results and only 4 analytically verified claims. We read this not as a failure of the programme but as its most useful output for automated discovery. Each negative result identifies a place where an intuitive design choice silently converts *ignorance about the hypothesis space* into *false confidence about a hypothesis*:
- an accept/reject gate;
- an exact key;
- a richer library;
- a heredity grammar;
- an uncalibrated threshold.

The common remedy is the same as in Papers I and II: make the class explicit, carry its uncertainty forward, and state what the data could not have revealed.

**Relation to existing systems.** Symbolic regression and sparse identification deliver candidate laws. Robot scientists close the experimental loop. Invariance methods add causal restrictions. None of the findings above contradicts these systems. They concern the *reporting and acceptance layer* that sits on top of any of them. Whether such a layer improves the reliability of real discovery systems is untested.

## 8. Limitations
- *No generation:* no hypothesis generation beyond preprogrammed libraries.
- *Data:* no real data, and synthetic truths with known form.
- *Comparisons:* no comparison with current symbolic-regression or active-learning systems on shared benchmarks.
- *Replication:* no independent replication.
- *Literature:* the review is targeted; novelty is not claimed.
- *Status of the requirements:* the requirements of §6 are hypotheses to be tested, not established results.

## 9. Conclusion
The synthetic evidence does not support a claim of autonomous scientific discovery. It does support a set of requirements that any such claim must meet: separate rejection from identification, report detection limits, calibrate for fitting and selection, import regularity from outside the data, and log the expansion prior. Testing these requirements with a real generator on held-out mechanism families is the next step.

---

## Data and code availability
https://github.com/Ryandran/mathematics-of-controlled-ignorance — notebooks MCI-001 to 006, 013, 025 to 036 and 046; claim registry; and the negative results cited in §3–5.

## AI-assistance statement
Prepared with the assistance of an AI system (Claude, Anthropic). Code was executed and audited, and references were checked against bibliographic records. Responsibility rests with the author.

## References
- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *Proceedings of the National Academy of Sciences, 113*(15), 3932–3937. https://doi.org/10.1073/pnas.1517384113
- King, R. D., Rowland, J., Oliver, S. G., Young, M., Aubrey, W., Byrne, E., Liakata, M., Markham, M., Pir, P., Soldatova, L. N., Sparkes, A., Whelan, K. E., & Clare, A. (2009). The automation of science. *Science, 324*(5923), 85–89. https://doi.org/10.1126/science.1165620
- Mallows, C. L. (1973). Some comments on Cp. *Technometrics, 15*(4), 661–675. https://doi.org/10.1080/00401706.1973.10489103
- Peters, J., Bühlmann, P., & Meinshausen, N. (2016). Causal inference by using invariant prediction: Identification and confidence intervals. *Journal of the Royal Statistical Society: Series B, 78*(5), 947–1012. https://doi.org/10.1111/rssb.12167
- Schmidt, M., & Lipson, H. (2009). Distilling free-form natural laws from experimental data. *Science, 324*(5923), 81–85. https://doi.org/10.1126/science.1165893
- Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2), 461–464. https://doi.org/10.1214/aos/1176344136
- Seung, H. S., Opper, M., & Sompolinsky, H. (1992). Query by committee. In *Proceedings of the Fifth Annual Workshop on Computational Learning Theory* (pp. 287–294). https://doi.org/10.1145/130385.130417
