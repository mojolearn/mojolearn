# Provenance of the causal family's fit options

What lane w1047 took from reference libraries, for behaviour only (names, parameters, which rows a weight reaches). No
source text of another library was copied, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`;
`AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| `DRLearner.fit(sample_weight=, groups=)`: the weights go to both nuisance fits and to the final least squares; the groups choose the cross-fitting folds | `causal_member.mojo` | EconML 0.17.1 (MIT), the documentation and behaviour of `econml.dr.DRLearner.fit` |
| `inference='bootstrap'`, `n_bootstrap_samples`, `bootstrap_type` | `bootstrap.mojo` | EconML's public documentation of `econml.inference.BootstrapInference` (no source read); the quantile is NumPy's documented linear one, the resampling the library's own |
| `compute_propensity_score(calibrate_p=True)`: an isotonic regression of the treatment on the scores | `fn_entry.mojo` | CausalML 0.18.0 (Apache-2.0), the documentation and behaviour of `causalml.propensity.compute_propensity_score`; the isotonic fit is the library's own |
