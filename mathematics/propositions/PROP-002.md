# PROP-002 — Lipschitz certificate under bounded noise

**Status:** Analytically Verified · not new (McShane–Whitney Lipschitz extension; optimal recovery)
**Claim ID:** CLAIM-003

**Assumptions.** Compact metric space $(\mathcal X, d)$; $\mathrm{Lip}(h) \le L$ with $L$ known; $|\varepsilon_i| \le \sigma$; covering radius $\rho_n = \sup_x \min_i d(x, x_i)$.

**Statement.**
$$\sup_{x}|h(x)| \le \max_i\big(|r_i| + \sigma\big) + L\rho_n .$$

**Proof.** For any $x$, choose $i$ with $d(x,x_i) \le \rho_n$. Then $|h(x)| \le |h(x_i)| + L\,d(x,x_i) \le |r_i| + \sigma + L\rho_n$. ∎

**Sharpness (uniform over data sets).** If all $r_i = m \ge 0$, then $h(x) = (m+\sigma) + L\min_i d(x,x_i)$ is $L$-Lipschitz, consistent with all data, and attains the bound at a point realising $\rho_n$. For general residual patterns the bound can be loose; the tight value is given by the McShane–Whitney envelopes.

**Limitation.** $L$ cannot be certified from data (PROP-003). $\rho_n$ scales like $n^{-1/d}$, so the certificate degrades quickly with dimension.
