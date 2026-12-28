# Provenance of the mixed-models family's reference alignment

What the names, parameters, defaults, result forms and refusal words of GEE and MixedLM follow, and where the parts
written for them come from. No source code was copied or ported and no Modular source was read
(`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| GEE's and MixedLM's parameters, order, defaults, results and refusals; the iteration after which the working correlation is updated (`params_niter`, `first_dep_update`) and the convergence rule that waits for one update; `conf_int(alpha, cov_type)`; `score_test`'s dict | `mixedmodels_member.mojo`, `gee.mojo`, `../core/schema/mixedmodels.json` | statsmodels 0.15.0 (BSD-3-Clause), read for behaviour: `genmod/generalized_estimating_equations.py`, `genmod/cov_struct.py`, `regression/mixed_linear_model.py` |
| Estimating equations, the sandwich covariance | `gee_words.mojo`, `gee_general_words.mojo` | K.-Y. Liang and S. L. Zeger, "Longitudinal data analysis using generalized linear models", *Biometrika* 73 (1986), 13-22 |
| The start of a binomial or Poisson fit: one weighted least-squares step of the working response from means that come from the responses | `gee_words.mojo` `gee_start_row_w` | P. McCullagh and J. A. Nelder, *Generalized Linear Models*, 2nd edition, Chapman and Hall, 1989, section 2.5; the offsets 1/2 and 1/10 are the usual ones and change no estimate |
| GEE's bias-reduced covariance (`cov_type='bias_reduced'`) | `gee_general_words.mojo` `gee_bias_add_w`, `gee_nested_words.mojo` | L. A. Mancl and T. A. DeRouen, "A covariance estimator for GEE with improved small-sample properties", *Biometrics* 57 (2001), 126-134; the group's inverse is taken on the coefficients by the identity stated beside the body |
| MixedLM's gradient methods and their line search | `descent.mojo` | J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd edition, Springer, 2006, algorithms 3.5, 3.6, 6.1, 7.4 and 7.5, equation 5.45; the order of the methods and the stops are statsmodels' and those it passes on (behaviour only) |
| The gradient of the profiled likelihood | `lmm_general_words.mojo` `lmg_grad_leaf_w` | derived beside the body from the matrix identities d log det V = tr(V^-1 dV) and d V^-1 = -V^-1 dV V^-1 |
| Nested's projection of a correlation that is not positive definite | `gee_project_words.mojo`, `gee_nested.mojo` `_project` | N. J. Higham, *IMA Journal of Numerical Analysis* 22 (2002), 329-343; the eigenvalues by cyclic Jacobi with parallel rounds, R. P. Brent and F. T. Luk, *SIAM Journal on Scientific and Statistical Computing* 6 (1985), 69-84; thresholds, tries and words are statsmodels' (behaviour only) |
