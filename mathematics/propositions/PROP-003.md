# PROP-003 — One-sided testability of the Lipschitz assumption

**Status:** Analytically Verified (elementary) · novelty of the *framing* unassessed
**Claim ID:** CLAIM-005

**Statement.** With $|\varepsilon_i| \le \sigma$, define
$$\hat L_n = \max_{i \ne j} \frac{\big(|r_i - r_j| - 2\sigma\big)_+}{d(x_i, x_j)} .$$
(a) Every assumption $\mathrm{Lip}(h) \le L$ with $L < \hat L_n$ is refuted by the data.
(b) For every finite $L$ and every finite data set, there is a data-consistent $h$ with $\mathrm{Lip}(h) > L$.

**Proof.** (a) $|h(x_i) - h(x_j)| \ge |r_i - r_j| - 2\sigma$. (b) Add to any consistent $h$ a bump of slope greater than $L$ supported away from all design points (PROP-001 construction). ∎

**Interpretation (Proposed Hypothesis, CLAIM-005/006).** Ignorance certificates are refutable but not confirmable, in the Popperian sense.
