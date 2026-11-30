# Can Ignorance Be Measured Mathematically?

*Mathematics of Controlled Ignorance (MCI) — Blog Series, No. 4*
*Ryandra Narlan · Draft v0.1 · 30 November 2026*

> **Research status:** Exploratory essay · not peer-reviewed.
> **What is new here:** Nothing is claimed as an original result. Sections 1–5 summarize established knowledge, with sources. Section 6 states an MCI working hypothesis, clearly labelled.
> **AI disclosure:** Drafted with AI assistance (Claude). References were checked against online sources; the worked examples are simple arithmetic checked by hand.

---

During the Second World War, codebreakers at Bletchley Park working on the Enigma ciphers faced a peculiar statistical problem: from what they had already seen, how likely was it that the next observation would be something they had *never* seen before?

Alan Turing and his assistant I. J. Good developed a surprisingly simple answer. Good published it in 1953, and it is still used today in linguistics, ecology, genomics and software testing (Good, 1953).

That answer suggests the title question has a real answer. **Yes, some aspects of ignorance can be measured.** But the answer comes with a price, and the price is the most interesting part of the story.

---

## 1. Three kinds of not-knowing

It helps to separate three situations.

| Situation | Example | Can it be measured? |
|---|---|---|
| **Randomness** we understand | The outcome of a fair coin toss | Yes. Probability theory was built for this. |
| **Known gaps** | We know a parameter exists but not its value | Yes. Confidence intervals and posterior distributions measure it. |
| **Unseen things** | Species, mechanisms or failure modes we have never observed | This is the hard case, and the subject of this essay. |

Machine learning calls the first kind *aleatoric* uncertainty (irreducible randomness). It calls lack of knowledge *epistemic* uncertainty, which can in principle be reduced with more information (Hüllermeier & Waegeman, 2021). Social scientists have long argued that ignorance itself comes in different kinds, including not knowing what we do not know (Smithson, 1989).

The third row is where science lives. Discoveries are, almost by definition, things that were unseen. Can mathematics say anything about them *before* they are seen?

---

## 2. Measuring the probability of the unseen

Suppose you have made $n$ observations of things that fall into types: species of insects, words in a text, paths through a program. Some types appeared many times, some only once, and some not at all.

The **missing mass** is the total probability of all the types you have *not* seen yet. It is exactly the probability that your next observation will be something new.

The Good–Turing estimate of the missing mass is

$$\hat M = \frac{f_1}{n},$$

where $f_1$ is the number of types you have seen **exactly once** (McAllester & Schapire, 2000).

**Worked example.** You record 1,000 insects. Thirty species appear exactly once. The estimated probability that the next insect belongs to a species you have never recorded is $30/1000 = 0.03$, or 3%.

The intuition is elegant. Types seen only once are the "almost unseen" ones. How often you meet them tells you how often you would meet the truly unseen.

This is not a rough heuristic. Its bias is known to be small, and it has high-probability error guarantees of the kind used in learning theory (McAllester & Schapire, 2000). Good and Toulmin (1956) extended the idea to predict how many *new* types a larger sample would reveal. Much later, Orlitsky, Suresh and Wu (2016) showed that such predictions can be made reliably for samples up to roughly $\log n$ times larger than the one in hand, and that this limit cannot be beaten.

So the first part of the answer is clear: **the probability of meeting something new can be measured from data.**

---

## 3. Counting the unseen is harder

A natural next question is: *how many* unseen types are there?

This turns out to be much harder. A collection might contain a huge number of extremely rare species, each so rare that no realistic sample would detect it. Data alone cannot rule this out.

This is why the most widely used method in ecology gives a **lower bound**, not an estimate. Chao's (1984) estimator uses only the species seen once ($f_1$) and twice ($f_2$):

$$\hat S = S_{\text{obs}} + \frac{f_1^2}{2 f_2}.$$

**Worked example.** You observed 50 species. Twelve were seen once and six were seen twice. Then $\hat S = 50 + 144/12 = 62$. The honest reading is: *there are probably at least about 62 species*. Not: *there are 62*.

The second part of the answer: **the probability of the unseen is measurable; the number of unseen things can only be bounded from below.**

---

## 4. From species to mechanisms

Science is rarely about counting species. It is about mechanisms. A typical situation looks like this:

$$y(x) = f(x) + h(x) + \varepsilon(x).$$

Here $f$ is our current model, $h$ is whatever the model is missing, and $\varepsilon$ is measurement noise. Engineers and statisticians have used this form for decades. In the Bayesian calibration of computer models, $h$ is called the *model discrepancy* (Kennedy & O'Hagan, 2001).

Can we measure how large the missing mechanism $h$ could be in places we have not observed?

Only if we assume something about it. Suppose $h$ cannot change faster than a known rate $L$. Mathematically, it is *Lipschitz* with constant $L$. Suppose also that every point of interest lies within a distance $\rho$ of some observation. Then $h$ can be no larger than its largest observed size plus $L\rho$. This is a classical result of approximation theory, not a new one.

Without such an assumption, nothing can be said. A missing mechanism could hide in a narrow region between observations, invisible to every measurement and arbitrarily large. No amount of data at other points can exclude it.

---

## 5. The price: every measurement of ignorance rests on an assumption

The pattern in Sections 3 and 4 is not a coincidence. It is a theorem in several forms.

- **Rare events.** Mossel and Ohannessian (2019) proved that the missing mass cannot be learned in *relative* error without structural assumptions about the distribution. Their summary: predicting rare events without restrictive modelling requires assumptions such as heavy tails.
- **Unknown smoothness.** In nonparametric statistics, confidence bands cannot adapt to a function's unknown smoothness without restrictive assumptions. The width of an honest band is set by the roughness we are *willing to assume* (Genovese & Wasserman, 2008).

So the full answer to the title question is:

> **Ignorance can be measured, but only relative to assumptions that the data alone cannot confirm.**

This does not make the measurements useless. It makes them *conditional*. A well-stated measurement of ignorance always comes with its assumptions attached, just as a bridge's load rating comes with the conditions under which it holds.

---

## 6. An MCI working hypothesis

> **Status: Proposed Hypothesis. Originality not yet assessed.**

There is an asymmetry in the assumptions behind these measurements. Take the speed limit $L$ in Section 4. Data can **refute** it. If two nearby observations differ too much, the assumed $L$ is impossible. But data can never **confirm** it, because a faster change could always be hiding between the observations.

This is Karl Popper's asymmetry between falsification and verification, appearing inside the mathematics of uncertainty.

MCI's working hypothesis is that this asymmetry can be made operational:

1. Every measurement of ignorance is reported together with the assumption it rests on.
2. Every such assumption is paired with a **test that can refute it**.
3. When the test fires, the ignorance is no longer of the kind the current model can handle. The model itself must be revised.

If this works, it would turn the philosophical distinction between *ignorance within a model* and *ignorance beyond a model* into something measurable. It would also give a principled signal for when science should stop refining a theory and start questioning it.

Whether this is genuinely new, or already known in some corner of statistics, is exactly what MCI's systematic literature review must determine before any claim is made.

---

## 7. Conclusion

Can ignorance be measured mathematically?

- **Yes:** the probability of encountering something new can be estimated from data, with guarantees.
- **Partly:** the number of unseen things can only be bounded from below.
- **Conditionally:** bounds on missing mechanisms exist only under assumptions about how those mechanisms can behave.
- **Never for free:** every measurement of ignorance rests on assumptions that data can refute but not confirm.

Perhaps that is the right shape for an answer about ignorance. We can control it only to the extent that we are honest about what we have assumed.

---

## Limitations of this essay

- It is a non-technical summary. The cited results hold under precise conditions (for example, independent sampling) that are simplified here.
- Section 6 is a hypothesis, not a result.
- The literature cited is a small, verified selection, not a systematic review.

## References

- Chao, A. (1984). Nonparametric estimation of the number of classes in a population. *Scandinavian Journal of Statistics, 11*, 265–270.
- Genovese, C., & Wasserman, L. (2008). Adaptive confidence bands. *The Annals of Statistics, 36*(2), 875–905. https://doi.org/10.1214/07-AOS500
- Good, I. J. (1953). The population frequencies of species and the estimation of population parameters. *Biometrika, 40*(3/4), 237–264.
- Good, I. J., & Toulmin, G. H. (1956). The number of new species, and the increase in population coverage, when a sample is increased. *Biometrika, 43*(1–2), 45–63. https://doi.org/10.1093/biomet/43.1-2.45
- Hüllermeier, E., & Waegeman, W. (2021). Aleatoric and epistemic uncertainty in machine learning: An introduction to concepts and methods. *Machine Learning, 110*, 457–506. https://doi.org/10.1007/s10994-021-05946-3
- Kennedy, M. C., & O'Hagan, A. (2001). Bayesian calibration of computer models. *Journal of the Royal Statistical Society: Series B, 63*(3), 425–464. https://doi.org/10.1111/1467-9868.00294
- McAllester, D., & Schapire, R. E. (2000). On the convergence rate of Good–Turing estimators. In *Proceedings of the 13th Annual Conference on Computational Learning Theory (COLT 2000)*.
- Mossel, E., & Ohannessian, M. I. (2019). On the impossibility of learning the missing mass. *Entropy, 21*(1), 28. https://doi.org/10.3390/e21010028
- Orlitsky, A., Suresh, A. T., & Wu, Y. (2016). Optimal prediction of the number of unseen species. *Proceedings of the National Academy of Sciences, 113*(47), 13283–13288. *(volume and pages to be re-verified before final publication)*
- Smithson, M. (1989). *Ignorance and uncertainty: Emerging paradigms*. Springer. https://doi.org/10.1007/978-1-4612-3628-3

---

*Part of the Mathematics of Controlled Ignorance research programme · ryandranarlan.com/mci · github.com/Ryandran/mathematics-of-controlled-ignorance*
