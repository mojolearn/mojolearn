# Provenance of the mixed-models family's reference alignment

What the names, parameters, defaults, result forms and refusal words of GEE and MixedLM follow, and where the parts
written for them come from. No source code was copied or ported and no Modular source was read
(`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| GEE's and MixedLM's parameters, order, defaults, results and refusals; the iteration after which the working correlation is updated (`params_niter`, `first_dep_update`) and the convergence rule that waits for one update; `conf_int(alpha, cov_type)`; `score_test`'s dict | `mixedmodels_member.mojo`, `gee.mojo`, `../core/schema/mixedmodels.json` | statsmodels 0.15.0 (BSD-3-Clause), read for behaviour: `genmod/generalized_estimating_equations.py`, `genmod/cov_struct.py`, `regression/mixed_linear_model.py` |
| Estimating equations, the sandwich covariance | `gee_words.mojo`, `gee_general_words.mojo` | K.-Y. Liang and S. L. Zeger, "Longitudinal data analysis using generalized linear models", *Biometrika* 73 (1986), 13-22 |
| The start of a binomial or Poisson fit: one weighted least-squares step of the working response from means that come from the responses | `gee_words.mojo` `gee_start_row_w` | P. McCullagh and J. A. Nelder, *Generalized Linear Models*, 2nd edition, Chapman and Hall, 1989, section 2.5; the offsets 1/2 and 1/10 are the usual ones and change no estimate |
