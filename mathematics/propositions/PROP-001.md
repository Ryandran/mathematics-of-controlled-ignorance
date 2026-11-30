# PROP-001 — No structure, no certificate

**Status:** Analytically Verified · not new (consistent with optimal recovery theory)
**Claim ID:** CLAIM-004

**Setting.** Compact metric space $\mathcal X$ with no isolated points. Observations $r_i = h(x_i) + \varepsilon_i$, $i = 1,\dots,n$.

**Statement.** If the admissible class contains all continuous functions, then for every finite design the only valid upper bound on $\sup_x |h(x)|$ is $+\infty$.

**Proof sketch.** Choose $x^\ast \notin \{x_i\}$ and a continuous bump $b$ supported in a ball around $x^\ast$ that excludes every $x_i$. For every $\lambda$, $h + \lambda b$ produces identical data, and $\sup|h+\lambda b| \to \infty$ as $\lambda \to \infty$. ∎

**Counterexamples tried.** None applicable; the statement is a direct construction.
