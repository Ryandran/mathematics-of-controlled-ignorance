# MCI — Research Foundation v1.1

**Programme:** Mathematics of Controlled Ignorance (MCI)
**Document type:** Foundational research charter (pre-peer-review, independent research)
**Date:** 30 November 2026
**Status:** Working document. Every claim carries a status label (§0). Nothing here is a peer-reviewed result.
**Supersedes:** v1.0 (roadmap aligned with Master Context, D-010). **Depends on:** `00_MCI_Master_Context` v1.0.

---

## 0. Status labels used in this document

| Label | Meaning |
|---|---|
| **[EK]** Established Knowledge | Published, verified result in the literature |
| **[AV]** Analytically Verified | Elementary derivation checked here; not necessarily new |
| **[PH]** Proposed Hypothesis | Testable claim proposed by MCI |
| **[MC]** Mathematical Conjecture | Precise mathematical claim, unproven |
| **[OP]** Open Problem | Question whose answer is not known to us |
| **[EI]** Exploratory Idea | Not yet precise enough to test |
| **[NV]** Novelty Unassessed | Originality cannot be claimed until a systematic review is done |

**No item in this document is classified as a Potential Original Contribution yet.** That label requires a completed systematic literature review (planned in §7, Phase II).

---

## 1. Philosophical motivation and the fundamental question

### 1.1 The question
> *Can the process of discovery itself be discovered?*

This question has a long history. Philosophy of science long separated the *context of discovery* (how hypotheses arise) from the *context of justification* (how they are tested). Popper treated the first as outside logical analysis. The cognitive-science tradition disagreed: Langley, Simon, Bradshaw and Zytkow (1987) argued that however sudden discovery appears, the process can be described and modelled, and built the BACON programs to rediscover quantitative laws. **[EK]**

MCI therefore does **not** open a new question. It reopens an old one, with tools that did not exist in 1987: modern statistical learning theory, Bayesian experimental design, scientific machine learning and LLM-based agents.

### 1.2 Decomposing the question into tractable sub-questions

The master question is not testable as stated. MCI decomposes it into three sub-questions, which map onto the three pillars:

| Pillar | Sub-question | Mathematical form |
|---|---|---|
| I — Quantify | What can be **certified** about what we have not observed? | Honest bounds on unobserved quantities under explicit assumptions |
| II — Reduce | Which observation **most efficiently shrinks** that certified ignorance under cost and risk constraints? | Sequential/adaptive design; optimal recovery; Bayesian experimental design |
| III — Expand | When must the **hypothesis space itself** change, and how can that be triggered and searched? | Model criticism, misspecification, M-open inference, equation discovery |

### 1.3 The central tension (stated early to keep the programme honest)

There is a structural obstacle that runs through all three pillars:

> **Any non-trivial statement about the unobserved is conditional on an assumption that the data alone cannot confirm.**

This is not an MCI hypothesis; it is a recurring theme in established results:

- The missing mass is not distribution-free learnable in relative error; predicting rare events needs structural assumptions (Mossel & Ohannessian, 2019). **[EK]**
- In nonparametric regression, adaptive confidence bands do not exist without restrictive assumptions; the width of uniform bands is set by the roughness one is willing to assume (Genovese & Wasserman, 2008; building on Low, 1997). **[EK]**
- Species-richness methods give **lower** bounds (Chao, 1984), not point estimates, because arbitrarily many extremely rare species are always possible. **[EK]**

**Decision D-001:** MCI adopts this tension as its organising principle rather than an inconvenience. "Controlled ignorance" is reinterpreted as *ignorance whose bounds are explicitly conditioned on stated, partially testable assumptions*. The programme will not pursue assumption-free certificates, because they are provably impossible in the cases above.

---

## 2. Research scope and scientific boundaries

### 2.1 In scope
1. Mathematical characterisation of **epistemic** (reducible) uncertainty about mechanisms not captured by a reference model.
2. Discrete analogues: unseen types, missing mass, discovery probability.
3. Continuous analogues: residual / discrepancy functions $h$ in $y = f(x) + h(x) + \varepsilon$.
4. Sequential observation design that reduces certified ignorance.
5. Formal triggers for hypothesis-space expansion (model refutation → expansion).
6. Reproducible synthetic and benchmark experiments in Python.

### 2.2 Out of scope (explicitly)
1. Claims about "laws of discovery" that apply to all science.
2. Metaphysical ignorance (what is in principle unknowable) beyond what can be formalised.
3. Sociological ignorance studies (agnotology), except as conceptual background.
4. Building a general autonomous AI scientist. This field is crowded and well funded; see §4.6.
5. Any use of historical (50-stage) results as evidence until reproduced (D-004).

### 2.3 Boundary conditions every MCI result must state
- The **observation model** (sampling scheme, noise model, design).
- The **structural class** assumed for unknown mechanisms.
- What is **identifiable** versus merely bounded.
- Whether the guarantee is **worst-case**, **frequentist** (coverage) or **Bayesian** (posterior).

---

## 3. Established disciplines related to MCI

| Discipline | What it already provides | Relevance |
|---|---|---|
| Species sampling / missing-mass theory | Good–Turing, Good–Toulmin, Chao lower bounds, minimax extrapolation | Discrete core of Pillar I |
| Optimal recovery & information-based complexity (IBC) | Worst-case error of recovering a function from finitely many samples over a model class | Continuous core of Pillar I and II |
| Nonparametric inference (honest/adaptive confidence sets) | Impossibility of adaptation without assumptions | The "assumption tax" on certificates |
| Bayesian calibration & model discrepancy (UQ) | $y = \eta(x,\theta) + \delta(x) + \varepsilon$; non-identifiability | Direct precursor of MCI's $f + h + \varepsilon$ |
| Bayesian experimental design (BED) / active learning | Information-based design utilities | Pillar II |
| Safe Bayesian optimisation | Exploration under safety constraints | "Risk-aware" in Paper II |
| Uncertainty in ML (aleatoric/epistemic) | Vocabulary and methods for reducible vs irreducible uncertainty | Terminology |
| Model misspecification, M-open Bayesian theory | Inference when the true model is outside the model list | Type II ignorance (Pillar III) |
| Equation discovery / symbolic regression / SciML | SINDy, AI Feynman, universal differential equations | Pillar III search mechanisms |
| Computational scientific discovery & AI scientists | BACON, Robot Scientist Adam, AI Scientist | Pillar III context |
| Philosophy of science; ignorance studies | Popper, Kuhn, Lakatos, Peirce; Smithson's taxonomy; Firestein | Conceptual framing |

---

## 4. Existing research that overlaps with MCI (critical overlap map)

This section is the most important for honesty. For each MCI component, the closest existing work is listed, followed by what (if anything) might remain open.

### 4.1 "Bounding undetected mechanisms" — discrete case
- **Good (1953)** introduced the estimator for the probability of unseen species. The Good–Turing missing-mass estimate is the fraction of the sample made up of objects seen exactly once, and its bias is negligible (McAllester & Schapire, 2000). **[EK]**
- McAllester & Schapire (2000) gave PAC-style high-probability confidence intervals for these estimators. **[EK]**
- **Good & Toulmin (1956)** predict the number of new species when the sample is enlarged. Orlitsky, Suresh & Wu (2016) showed this can be done provably up to a sample-size ratio of order $\log n$, and that this range is the best possible. **[EK]**
- **Chao (1984)** lower bound uses only singletons and doubletons. **[EK]**
- **Mossel & Ohannessian (2019):** impossibility of distribution-free learning of the missing mass in relative error. **[EK]**
- **Ayed et al. (2019)** extended Good–Turing to feature-allocation models, with minimax-rate optimality and a proposed stopping rule for the discovery process. **[EK]**
- **Böhme (2018), STADS:** software testing treated as species discovery, with Good–Turing used to estimate the discovery probability. **[EK]**

**Implication:** "How much undiscovered mass remains, and when should we stop searching?" is **already a mature mathematical field**. MCI cannot claim this.

### 4.2 "Bounding undetected mechanisms" — continuous case
- The preliminary MCI result $\sup|h| \le \varepsilon + L\rho_n$ (Master Context §9) is an instance of **Lipschitz extension / optimal recovery**. Worst-case recovery of Lipschitz/Hölder functions from data is the framework of optimal recovery and information-based complexity (e.g., Foucart, 2025; Krieg, 2026). **[EK]**
- **Kennedy & O'Hagan (2001)** model observations as computer model + discrepancy function + noise, exactly the structure of MCI's $f + h + \varepsilon$. **[EK]**
- **Brynjarsdóttir & O'Hagan (2014):** the discrepancy is confounded with calibration parameters and is resolved only with meaningful priors. **[EK]**

**Implication:** MCI's core decomposition already exists in the UQ literature, together with its known non-identifiability. Paper I must position itself relative to Kennedy–O'Hagan, not as a new formalism.

### 4.3 Epistemic vs aleatoric uncertainty
- Hüllermeier & Waegeman (2021) define epistemic uncertainty as the reducible part of total uncertainty and aleatoric as the irreducible part. **[EK]**
- MCI's "Type I / Type II ignorance" overlaps with the **M-closed / M-complete / M-open** distinction of Bernardo & Smith (1994). **[EK]**
- Smithson (1989) proposed a taxonomy in which ignorance is not just absence of knowledge but comes in different kinds, including meta-ignorance. **[EK]**

### 4.4 Unknown unknowns in ML
- Lakkaraju et al. (2017) define unknown unknowns as high-confidence errors and use bandit-style explore–exploit search to find them. **[EK]**

### 4.5 Reducing ignorance (Paper II territory)
- Bayesian experimental design: a unified decision-theoretic view (Chaloner & Verdinelli, 1995); modern computational advances (Rainforth et al., 2024). **[EK]**
- Safe exploration: SafeOpt guarantees convergence to the optimum reachable under safety constraints, under a GP regularity assumption (Sui et al., 2015). **[EK]**

### 4.6 Expanding knowledge (Paper III territory)
- Equation discovery: SINDy assumes sparse governing equations (Brunton et al., 2016); AI Feynman rediscovered all 100 test equations from the Feynman Lectures (Udrescu & Tegmark, 2020); universal differential equations discover missing terms in mechanistic models (Rackauckas et al., 2020). **[EK]**
- Robot Scientist Adam autonomously generated and tested functional-genomics hypotheses (King et al., 2009). **[EK]**
- The AI Scientist pipeline automates ideation through manuscript writing and review; a peer-reviewed version is now in *Nature* (Lu et al., 2024; 2026). **[EK]**
- **NOVA (Avestimehr, Duffy & Médard, 2026, arXiv preprint):** models AI knowledge discovery as adaptive sampling over a knowledge space; argues Good–Turing measures only local batch diversity, not undiscovered valid mass; identifies a "contamination trap" under imperfect verification. **[EK, preprint — not peer-reviewed]**

**Implication:** NOVA overlaps heavily with an MCI-style "missing mass of discovery" for AI systems, and appeared only months ago. Paper III in its original framing ("Universal Discovery Engine", now renamed RTHE) is in direct competition with well-resourced groups.

---

## 5. Critical examination of potential originality

### 5.1 Claims MCI must NOT make
| Candidate claim | Why not |
|---|---|
| "Ignorance can be quantified" | Established (Good–Turing, optimal recovery, epistemic UQ) |
| "$\sup|h|\le\varepsilon+L\rho_n$ is a new theorem" | Standard Lipschitz extension / optimal recovery |
| "$y=f+h+\varepsilon$ is a new framework" | Kennedy & O'Hagan (2001) |
| "Type I/II ignorance is a new taxonomy" | Overlaps M-closed/M-open; Smithson's taxonomy |
| "Universal Discovery Engine" | Overclaims; field crowded; "universal" contradicts the impossibility results in §1.3 |

### 5.2 Where a contribution might still exist **[NV]**
These are *candidate gaps*, not claimed gaps. Each requires the Phase II SLR.

1. **Unification gap.** The discrete theory (missing mass) and the continuous theory (optimal recovery / discrepancy) appear to live in separate literatures. A single framework of *assumption → certificate → refutation test* across both may be absent. **[OP][NV]**
2. **One-sided testability of ignorance assumptions.** Data can refute an assumption such as "Lipschitz constant ≤ $L$" but never confirm it (§8.3). Making this asymmetry an explicit, operational part of every certificate may be under-explored. **[PH][NV]**
3. **Operational definition of Type II ignorance.** Define Type II ignorance as *the event that the refutation test of the current structural assumption fires*. This would turn a philosophical distinction into a measurable trigger for hypothesis-space expansion, linking Pillar I to Pillar III. **[PH][NV]**
4. **Mechanism-level (not label-level) missing mass.** Classical species sampling assumes each observation reveals its type. In science, mechanisms are latent and inferred through models with error. Missing-mass theory under noisy or model-dependent type assignment may be thin. **[OP][NV]**

### 5.3 Honest prior on success
- Probability that candidate 1–3 turn out to be a re-packaging of known results: **substantial**. The honest-inference literature (Low; Cai & Low; Genovese & Wasserman; Giné & Nickl) already treats "what can be certified without knowing smoothness."
- Even in that case, a **rigorous, reproducible synthesis** across these literatures, written for scientific-discovery practitioners, is a legitimate *expository* contribution. It must be labelled as such, not as a new theory.

**Decision D-002:** Originality claims are frozen until the Phase II SLR is complete. Until then, the programme speaks only of "candidate gaps."

---

## 6. Critical review of the current MCI framing (assumptions challenged)

| Assumption in current MCI materials | Challenge | Recommendation |
|---|---|---|
| Ignorance can be "controlled" | Only conditionally on untestable structural assumptions (§1.3) | Define "controlled" = "bounded conditional on stated, refutable assumptions" |
| A hidden mechanism $h$ is a well-defined object | Not identifiable: $f$ and $h$ trade off; with calibration parameters, $h$ is confounded (Brynjarsdóttir & O'Hagan, 2014) | Paper I first treats $f$ as fixed (no free parameters); identifiability handled separately |
| Neptune / Mendeleev show "discovery from gaps" works | Survivorship bias: Vulcan (the predicted planet to explain Mercury's perihelion) was a gap-based prediction that failed; the explanation required a new theory, not a hidden object | Use paired success/failure case studies; Vulcan is a natural Type II example |
| Three papers can be built in sequence | Paper III depends on concepts not yet defined; risk of premature system-building | Paper III gated on Paper I results (§7) |
| Historical 50-stage results support principles | No source code/logs for all; exact reproduction not established | Quarantine (D-004) |
| A "universal" engine is the goal | Contradicts no-free-lunch results | Rename to a scoped, falsifiable target |

---

## 7. Research roadmap connecting the three papers

### 7.1 Dependency logic
```
Paper I (certify)  ──defines──►  certificate C_n(A) + refutation test T_n(A)
       │                                   │
       ▼                                   ▼
Paper II (reduce)  ── chooses observations that shrink C_n(A),
                      subject to cost/risk, and that maximise power of T_n(A)
       │
       ▼
Paper III (expand) ── when T_n(A) fires (Type II ignorance), search an
                      expanded hypothesis class A' and re-certify
```
Each paper consumes a precisely defined object produced by the previous one. This avoids duplication (Project Instruction §5).

### 7.2 Phases (aligned with Master Context §12; see D-010)

The six phases of the Master Context are canonical. Each phase has an explicit gate.

| Master phase | Scope | Main outputs | Gate to next phase |
|---|---|---|---|
| **I. Philosophical Foundation** | Philosophy, fundamental questions, integrity rules | Master Context; this document; decision log; KM structure; manifesto (blog #1) | Researcher approval of charter and decisions |
| **II. Literature & Mathematical Foundation** | SLR of §4 literatures; formal statement of P0 (§8); definitions and propositions | SLR protocol and report; DEF/PROP/CONJ notes; blog #3–#4 | SLR confirms or rejects candidate gaps 1–4 |
| **III. Computational Foundation** | Reproducible experiments; audit of quarantined historical experiments; benchmark comparisons | EXP-001 onward; reproduction reports; **Paper I** | At least one result Analytically Verified **and** not found in the SLR (otherwise fallback rule) |
| **IV. Discovery Algorithm** | Observation/design rules that shrink certificates under cost and risk | **Paper II** | Paper I framework stable |
| **V. Autonomous Discovery** | Refutation-Triggered Hypothesis Expansion (RTHE) protocol | **Paper III** | Papers I–II provide working $C_n$ and $T_n$ |
| **VI. Potential Original Contribution** | Assessment of whether any result is genuinely original and useful | Novelty assessment; independent replication | Independent verification by parties other than the researcher and AI systems |

**Fallback rule (negative-result pathway):** If Phase II shows candidate gaps 1–4 are fully covered, Paper I becomes a **tutorial–synthesis paper** ("What can and cannot be certified about undiscovered mechanisms: a unified review"), and the programme re-scopes. This outcome is acceptable and will be published as such.

### 7.3 Renamings (D-005, accepted)
- *Universal Discovery Engine* → **Refutation-Triggered Hypothesis Expansion (RTHE) protocol** (working name).
- *Epistemic Risk Certificate* → keep, but always written as **assumption-conditional epistemic risk certificate**.

---

## 8. The first fundamental mathematical problem (P0)

### 8.1 Why this problem first
Every later component needs a precise answer to: *given finitely many observations and a reference model, what exactly can be said about mechanisms the model does not contain, under which assumptions, and how would we know the assumptions are wrong?* Without this, Pillar II has no objective to minimise and Pillar III has no trigger.

### 8.2 Setting (continuous version)
- Domain $\mathcal X$: compact metric space with metric $d$.
- Reference model $f:\mathcal X\to\mathbb R$: **known and fixed** (no calibration parameters, to avoid Kennedy–O'Hagan confounding at this stage).
- Observations: $y_i = f(x_i) + h(x_i) + \varepsilon_i$, $i=1,\dots,n$.
- Residuals: $r_i = y_i - f(x_i) = h(x_i) + \varepsilon_i$.
- Noise: (a) bounded, $|\varepsilon_i|\le\sigma$ (worst-case setting); later (b) sub-Gaussian (stochastic setting).
- Covering radius: $\rho_n = \sup_{x\in\mathcal X}\min_i d(x,x_i)$.
- Structural assumption $A$: $h\in\mathcal H_A$.

**Goal.** Construct a certificate $C_n(A)$ with $\sup_{x}|h(x)|\le C_n(A)$ for all $h\in\mathcal H_A$ consistent with the data (worst case), or with probability $\ge 1-\alpha$ (stochastic case); and a refutation test $T_n(A)$ that rejects $A$ when the data are incompatible with it.

### 8.3 Three elementary results (to anchor the problem)

**Proposition 1 (no structure, no certificate).** If $\mathcal H_A$ contains all continuous functions and $\mathcal X$ has no isolated points, then for every finite design the only valid certificate is $C_n=+\infty$.
*Proof sketch.* Pick $x^\*\notin\{x_i\}$ and a continuous bump $b$ supported in a ball around $x^\*$ that excludes all $x_i$. Then $h+\lambda b$ produces identical data for every $\lambda$, and $\sup|h+\lambda b|\to\infty$. ∎
**Status: [AV]**; consistent with optimal recovery theory **[EK]**. Not new.

**Proposition 2 (Lipschitz class, bounded noise).** If $\mathcal H_A=\{h:\mathrm{Lip}(h)\le L\}$, then
$$\sup_{x\in\mathcal X}|h(x)| \;\le\; \max_i\big(|r_i|+\sigma\big) + L\rho_n,$$
and the bound cannot be improved uniformly over data sets: if all residuals are equal, $r_i=m\ge0$, then $h(x)=(m+\sigma)+L\min_i d(x,x_i)$ is $L$-Lipschitz, consistent with every observation, and attains $m+\sigma+L\rho_n$. (Attainment requires $\rho_n$ to be achieved, which holds on compact $\mathcal X$.) For general residual patterns the bound can be loose; the tight data-dependent value is the McShane–Whitney envelope.
**Status: [AV]**; this is the Master Context result, now with $\varepsilon$ made explicit. It is a direct consequence of McShane–Whitney Lipschitz extension **[EK]**. Not new.

**Observation 3 (one-sided testability of $L$).** For any data set, define
$$\hat L_n = \max_{i\neq j}\frac{\big(|r_i-r_j|-2\sigma\big)_+}{d(x_i,x_j)}.$$
Every assumption $L<\hat L_n$ is **refuted** by the data. But no finite data set can confirm $\mathrm{Lip}(h)\le L$ for any finite $L$: by the bump construction of Proposition 1 (with a bump of slope $>L$ placed between samples), there is always a data-consistent $h$ violating it.
**Status: [AV]**, elementary. **The framing** — certificates as *refutable-but-unconfirmable* objects, in the Popperian sense — is **[PH][NV]**.

### 8.4 The research problem P0
> **P0.** For a family of structural classes $\{\mathcal H_A\}$ — Lipschitz/Hölder balls, RKHS balls, sparse dictionaries, and (discrete case) regularly varying type distributions — characterise the triple
> $$\big(\text{certifiable quantity},\ \text{minimal sufficient assumption } A,\ \text{refutation test } T_n(A)\big),$$
> including the rates at which $C_n(A)\to$ its limit and the power of $T_n(A)$ against violations of $A$; and determine whether the discrete (missing-mass) and continuous (residual-mechanism) cases admit a common formulation.

**Status: [OP]**. Sub-question P0.4 (common formulation) is the candidate unification gap of §5.2.

**Conjecture C1 [MC][NV].** For each class above, the refutation test $T_n(A)$ is consistent (power $\to1$ against fixed violations as $n\to\infty$) whereas no test can achieve uniformly positive power for *confirming* $A$. Stated informally; the formal version is a Phase II deliverable. Likely partially or fully known in the honest-inference literature; must be checked first.

### 8.5 First experiment (designed, **not executed**)

| Field | Content |
|---|---|
| Experiment ID | EXP-001 |
| Objective | Empirically check coverage of Proposition 2's certificate and power of the refutation statistic $\hat L_n$ |
| Hypothesis | (H1) Coverage = 100% when true $\mathrm{Lip}(h)\le L$; (H2) refutation rate → 1 as $n$ grows when true $\mathrm{Lip}(h)>L$ |
| Data | Synthetic, $\mathcal X=[0,1]^d$, $d\in\{1,2,5\}$; $h$ from controlled Lipschitz families; uniform & Sobol designs |
| Baselines | GP posterior band (with fitted kernel); conformal residual band |
| Seeds | Fixed list, recorded in config |
| Expected key result | Show curse of dimensionality: $\rho_n\sim n^{-1/d}$ makes certificates uninformative for $d\ge5$ |
| Status | **Designed only. No results exist.** |

Purpose: not to discover anything new, but to calibrate the codebase and to produce the programme's first fully reproducible artefact.

---

## 9. Research documentation and knowledge-management structure

### 9.1 Repository / vault layout
```
MCI/
├── 00_Charter/          Master context, this foundation doc, roadmap
├── 01_Decisions/        Decision records D-NNN (one file each, append-only)
├── 02_Literature/
│   ├── sources/         One note per verified source (DOI, claim, status)
│   ├── SLR/             Protocol, search strings, screening log, PRISMA counts
│   └── overlap_map.md   §4 of this doc, kept current
├── 03_Mathematics/
│   ├── definitions/     DEF-NNN
│   ├── propositions/    PROP-NNN (statement, assumptions, proof, status, counterexamples)
│   └── conjectures/     CONJ-NNN
├── 04_Experiments/
│   └── EXP-NNN/         config.yaml, src/, raw_results/, env.lock, README (repro steps)
├── 05_Negative_Results/ Rejected hypotheses with reason and evidence
├── 06_Papers/           Paper-I/II/III drafts
├── 07_Publications/     Website-ready versions with status banners
└── 99_Quarantine/       Historical 50-stage material, untrusted until reproduced
```

### 9.2 Claim registry (single source of truth)
Every major claim gets a row: `CLAIM-ID | statement | status label | evidence links | assumptions | counterexamples tried | date | changed-by`. A claim's status may only move upward with linked evidence; downgrades are always allowed and logged.

### 9.3 Decision record template
```
D-NNN — <title>
Date:
Context:
Options considered:
Decision:
Rationale:
Consequences / what would reverse it:
```

### 9.4 Reproducibility rules
- One experiment = one folder = one config file + seed list + locked environment.
- Raw outputs are never edited; analysis reads from raw.
- "Exact reproduction" vs "independent replication" recorded separately.
- AI-generated code or derivations are marked as such until independently checked.

---

## 10. Decision log (this session)

| ID | Decision | Reason |
|---|---|---|
| D-001 | Reframe "controlled ignorance" as assumption-conditional bounds | Impossibility results (§1.3) |
| D-002 | Freeze originality claims until Phase II SLR | Integrity rule 7 |
| D-003 | Adopt Kennedy–O'Hagan as the reference formalism for $f+h+\varepsilon$ | Direct precursor; avoids re-inventing |
| D-004 | Quarantine all historical 50-stage results | No complete code/logs; reproduction not established |
| D-005 | Rename "Universal Discovery Engine" → RTHE protocol (working) — **accepted** | Overclaim; contradicts no-free-lunch results |
| D-006 | P0 (assumption–certificate–refutation) is the first problem | Supplies the objective of Paper II and the trigger of Paper III |
| D-007 | Paper III gated on Paper I results | Crowded field (AI Scientist, NOVA); avoid premature system-building |
| D-008 | Paper I starts with known, fixed $f$ (no calibration parameters) | Separates identifiability from certification |
| D-009 | Canonical motto order: Ignorance → Research → Discovery → Knowledge | Follows the sequence of an inquiry (see decisions/D-009.md) |
| D-010 | Master Context six-phase roadmap is canonical; this document maps onto it | One roadmap, no drift (see decisions/D-010.md) |

---

## 11. Immediate next steps

1. **Researcher review** of §5–§8 and decisions D-001 to D-008.
2. **SLR protocol** (Phase II) covering: missing mass & unseen species; optimal recovery/IBC for Lipschitz/Hölder/RKHS; honest adaptive confidence sets; Bayesian calibration & discrepancy; Lipschitz-constant estimation; refutation-triggered model expansion.
3. **Formal write-up of P0** as DEF/PROP/CONJ notes.
4. **Implement EXP-001** with full logging.

---

## References (checked against online sources on 30 Nov 2026, except items flagged)

- Avestimehr, S., Duffy, K., & Médard, M. (2026). *NOVA: Fundamental limits of knowledge discovery through AI* (arXiv:2605.15219) [Preprint].
- Ayed, F., Battiston, M., Camerlenghi, F., & Favaro, S. (2019). *A Good–Turing estimator for feature allocation models* (arXiv:1902.10490) [Preprint].
- Bernardo, J. M., & Smith, A. F. M. (1994). *Bayesian theory*. Wiley.
- Böhme, M. (2018). STADS: Software testing as species discovery. *ACM Transactions on Software Engineering and Methodology*. (arXiv:1803.02130)
- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS, 113*(15), 3932–3937. https://doi.org/10.1073/pnas.1517384113
- Brynjarsdóttir, J., & O'Hagan, A. (2014). Learning about physical parameters: The importance of model discrepancy. *Inverse Problems, 30*(11), 114007. https://doi.org/10.1088/0266-5611/30/11/114007
- Cai, T. T., & Low, M. G. (2004). An adaptation theory for nonparametric confidence intervals. *Annals of Statistics, 32*(5), 1805–1840. https://doi.org/10.1214/009053604000000049
- Chaloner, K., & Verdinelli, I. (1995). Bayesian experimental design: A review. *Statistical Science, 10*(3), 273–304. https://doi.org/10.1214/ss/1177009939
- Chao, A. (1984). Nonparametric estimation of the number of classes in a population. *Scandinavian Journal of Statistics, 11*, 265–270.
- Firestein, S. (2012). *Ignorance: How it drives science*. Oxford University Press.
- Foucart, S. (2025). *Learning the maximum of a Hölder function from inexact data* (arXiv:2509.25209) [Preprint].
- Genovese, C., & Wasserman, L. (2008). Adaptive confidence bands. *Annals of Statistics, 36*(2), 875–905. https://doi.org/10.1214/07-AOS500
- Good, I. J. (1953). The population frequencies of species and the estimation of population parameters. *Biometrika, 40*(3/4), 237–264.
- Good, I. J., & Toulmin, G. H. (1956). The number of new species, and the increase in population coverage, when a sample is increased. *Biometrika, 43*(1–2), 45–63. https://doi.org/10.1093/biomet/43.1-2.45
- Hüllermeier, E., & Waegeman, W. (2021). Aleatoric and epistemic uncertainty in machine learning: An introduction to concepts and methods. *Machine Learning, 110*, 457–506. https://doi.org/10.1007/s10994-021-05946-3
- Kennedy, M. C., & O'Hagan, A. (2001). Bayesian calibration of computer models. *JRSS Series B, 63*(3), 425–464. https://doi.org/10.1111/1467-9868.00294
- King, R. D., et al. (2009). The automation of science. *Science, 324*(5923), 85–89. https://doi.org/10.1126/science.1165620
- Krieg, D. (2026). Approximation of functions: Optimal sampling and complexity. *Acta Numerica*, 273–457. https://doi.org/10.1017/S0962492925100287
- Lakkaraju, H., Kamar, E., Caruana, R., & Horvitz, E. (2017). Identifying unknown unknowns in the open world. *Proceedings of AAAI-31*, 2124–2132. https://doi.org/10.1609/aaai.v31i1.10821
- Langley, P., Simon, H. A., Bradshaw, G. L., & Zytkow, J. M. (1987). *Scientific discovery: Computational explorations of the creative processes*. MIT Press.
- Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J., & Ha, D. (2024). *The AI Scientist: Towards fully automated open-ended scientific discovery* (arXiv:2408.06292) [Preprint]. Peer-reviewed version: *Towards end-to-end automation of AI research*, *Nature* (2026), https://doi.org/10.1038/s41586-026-10265-5
- McAllester, D., & Schapire, R. E. (2000). On the convergence rate of Good–Turing estimators. *Proceedings of COLT 2000*.
- Mossel, E., & Ohannessian, M. I. (2019). On the impossibility of learning the missing mass. *Entropy, 21*(1), 28. https://doi.org/10.3390/e21010028
- Orlitsky, A., Suresh, A. T., & Wu, Y. (2016). Optimal prediction of the number of unseen species. *PNAS, 113*(47), 13283–13288. [volume/pages to re-verify]
- Rackauckas, C., et al. (2020). *Universal differential equations for scientific machine learning* (arXiv:2001.04385) [Preprint].
- Rainforth, T., Foster, A., Ivanova, D. R., & Bickford Smith, F. (2024). Modern Bayesian experimental design. *Statistical Science*. (arXiv:2302.14545)
- Smithson, M. (1989). *Ignorance and uncertainty: Emerging paradigms*. Springer. https://doi.org/10.1007/978-1-4612-3628-3
- Sui, Y., Gotovos, A., Burdick, J., & Krause, A. (2015). Safe exploration for optimization with Gaussian processes. *Proceedings of ICML, PMLR 37*, 997–1005.
- Udrescu, S.-M., & Tegmark, M. (2020). AI Feynman: A physics-inspired method for symbolic regression. *Science Advances, 6*(16), eaay2631. https://doi.org/10.1126/sciadv.aay2631

**Cited from general knowledge, bibliographic details still to verify:** Low (1997, *Annals of Statistics*) on non-adaptivity of confidence intervals; McShane (1934) and Whitney (1934) on Lipschitz extension; Popper (*Logik der Forschung*, 1934/1959); Reichenbach (1938) on discovery vs justification; the history of the Vulcan hypothesis.
