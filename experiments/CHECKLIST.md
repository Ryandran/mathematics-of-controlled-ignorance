# Experiment checklist (D-011)

An experiment's results may be cited only when every item is satisfied or explicitly marked N/A with a reason.

## Design
- [ ] The method tested is the method proposed (no silent substitution by a simpler proxy).
- [ ] **No oracle in selection:** nothing used to choose a model is unavailable in real discovery (clean truth, out-of-domain truth, true noise level). Oracle quantities may be *reported* as evaluation only, labelled "oracle".
- [ ] **Standard baselines:** at least one established, training-data-only method (BIC, AIC, cross-validation, thresholding, or the field's standard).
- [ ] Baselines are not straw men only (random selection may be included, but never as the sole comparison).
- [ ] True parameters are not placed on special values that the method exploits (e.g. quantization grids); sensitivity to this is tested.
- [ ] The true model's presence or absence in the search space is stated, and at least one case without it is included.

## Metrics
- [ ] Both missed discoveries and false discoveries are reported (recall and false positives / precision).
- [ ] Prediction error is reported on clean in-domain targets (evaluation only).
- [ ] Cost is real (achievable implementation), not an artefact of a naive implementation.
- [ ] Uncertainty is reported (e.g. standard error over trials).

## Reproducibility
- [ ] Fixed seeds; library versions printed and saved.
- [ ] Any statement that a previous notebook reproduces is backed by the computed check cell (`tools/verify-previous/`, D-012), never by prose alone.
- [ ] Ties are broken by an explicit, documented rule.
- [ ] Raw per-trial results saved to `raw_results/`; figures saved to files.
- [ ] A REPORT states the hypothesis, the result, its classification and limitations.
