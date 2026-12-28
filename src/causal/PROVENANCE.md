# Provenance of the causal family's fit options

What lane w1047 took from reference libraries, for behaviour only (names, parameters, which rows a weight reaches). No
source text of another library was copied, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`;
`AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| `DRLearner.fit(sample_weight=, groups=)`: the weights go to both nuisance fits and to the final least squares; the groups choose the cross-fitting folds | `causal_member.mojo` | EconML 0.17.1 (MIT), the documentation and behaviour of `econml.dr.DRLearner.fit` |
| `inference='bootstrap'`, `n_bootstrap_samples`, `bootstrap_type` | `bootstrap.mojo` | EconML's public documentation of `econml.inference.BootstrapInference` (no source read); the quantile is NumPy's documented linear one, the resampling the library's own |
| `compute_propensity_score(calibrate_p=True)`: an isotonic regression of the treatment on the scores | `fn_entry.mojo` | CausalML 0.18.0 (Apache-2.0), the documentation and behaviour of `causalml.propensity.compute_propensity_score`; the isotonic fit is the library's own |
| `DRLearner(model_final=, featurizer=, mc_iters=, mc_agg=, categories=)` and the learners' `categories`: names, defaults and meaning (a final model on X or the featurizer's answer of X; iterations of the cross-fitting made one per row by a mean or a median; the first category the control) | `final_model.mojo`, `dr.mojo`, `causal_member.mojo` | EconML's main branch (MIT), the behaviour of `econml/dr/_drlearner.py` and `econml/_ortho_learner.py` as notes of it state: the arms' finished outcomes are aggregated each by itself, 0 iterations are one, the featurizer is passed over without X |
| DRLearner of more than two treatments: a propensity an arm, each clipped at both ends and none scaled again; one final model a treatment over the control | `dr.mojo`, `bodies.mojo`, `causal_member.mojo` | The same notes; the estimator is Robins, Rotnitzky and Zhao 1994 arm by arm. One outcome model an arm, the ATT and the covariance of two treatments' estimates are the library's own |
| More than two treatments of the S-, T- and X-learner: a 0/1 column for every treatment, the control's too; a model an arm; the two-arm learner of each treatment and the control | `meta.mojo` | Kunzel, Sekhon, Bickel and Yu 2019, PNAS 116(10); EconML's main branch (MIT), the behaviour of `econml/metalearners/_metalearners.py` as those notes state it |
| An unknown category's refusal, "Found unknown categories [...] in column 0 during fit" | `causal_member.mojo` `_coded` | scikit-learn (BSD-3-Clause), the words of `OneHotEncoder.fit` |
