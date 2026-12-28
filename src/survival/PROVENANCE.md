# Provenance of the scorecard inference and the time-varying table

What lane w1047 took from reference libraries, for behaviour only. No source text of another library was copied, and no
Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| The multinomial logit's parameters against the first class, its observed information and `conf_int`'s layout | `scorecard_fn_entry.mojo`, `x_prep/scorecard_mlogit.mojo` | statsmodels 0.15.0 (BSD-3-Clause), the documentation and behaviour of `MNLogit`; the information matrix is the textbook one (A. Agresti, *Categorical Data Analysis*) |
| A class-weighted fit's information: each row's term times its weight | `scorecard_fn_entry.mojo` | statsmodels 0.15.0, `GLM(var_weights=)`; scikit-learn 1.9.1 (BSD-3-Clause), `class_weight` |
| `add_covariate_to_timeline(overwrite=False)`: a change adds to the value the base row holds | `cox_tv_long.mojo`, `cox_tv_entry.mojo` | lifelines 0.30.3 (MIT), the documentation and behaviour of `lifelines.utils.add_covariate_to_timeline` |
