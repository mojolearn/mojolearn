# The mixed-models family (`mojolearn.mixedmodels`)

Lane nf-mixed, 2026-12-01 (plan group 3 of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`: generalized
estimating equations, linear and generalized linear mixed models for repeated measures). Release family
`mixedmodels`, one host binding `_mojolearn_x_mixedmodels_host`, three verify lanes (`fn-mixed-gee`,
`fn-mixed-lmm`, `fn-mixed-glmm`, one-sided).

## Methods

| Public name | What it fits | Reference whose names it takes |
|---|---|---|
| `GEE(endog, exog, groups, time, family, cov_struct, offset, exposure, ...)`, `.fit(maxiter, ctol, start_params, cov_type, ddof_scale, scaling_factor, ...)` -> `GEEResults` | Gaussian, binomial, Poisson (canonical links); independence, exchangeable, AR(1) working correlation; robust and naive covariance | statsmodels `GEE` |
| `MixedLM(endog, exog, groups, exog_re, ...)`, `.fit(reml, method, maxiter, xatol, fatol, ...)` -> `MixedLMResults` | random intercepts and slopes; ML and REML by the profiled likelihood; fixed-effect standard errors; BLUPs | statsmodels `MixedLM` |
| `MixedGLM(endog, exog, groups, exog_re, family, ...)`, `.fit(method, maxiter, xatol, fatol)` -> `MixedGLMResults` | binomial (0 / 1) and Poisson random-effects models by the Laplace approximation | R lme4 `glmer(nAGQ = 1)` (statsmodels has no Laplace GLMM) |
| `Gaussian`, `Binomial`, `Poisson` (and `families`), `Independence`, `Exchangeable`, `Autoregressive` (and `cov_struct`) | the family and working-correlation words (statsmodels' objects are accepted too, by class name) | statsmodels `families`, `cov_struct` |

`GEE` also takes case `weights` (one value for all rows of a group with `Exchangeable()`), a linear `constraint=(L, R)` with its `score_test()`, `cov_struct=Nested()` with the
nested labels in `dep_data`, and `fit(scale=...)` (None, 'X2' or a number): `src/mixedmodels/gee_general_words.mojo`
states the equations. `Nested()` factors a matrix of each group's rows by its rows: `src/mixedmodels/gee_nested_words.mojo`
makes the groups' factors side by side, a row or an element a thread. `MixedLM` takes variance components in `exog_vc`, `start_params`, `free` and the penalties
`fe_pen` and `cov_pen` (weights of statsmodels' L2 and PSD penalties; a Penalty object is Python code and is not run):
`src/mixedmodels/lmm_general_words.mojo`. A fit that gives none of them runs the plain bodies.

Every result has `params`, `bse`, `tvalues`, `pvalues`, `cov_params()`, `conf_int(alpha)` and
`predict(exog, exposure=, offset=)` (fixed effects); GEE's `conf_int(alpha, cov_type)` takes either covariance. Formula-free: design matrices and a group label array.

## Where it runs and why

On the CPU and on a GPU, one body a unit for both, so both give the same bits. The methods are sequential at the top: an
iteration schedule or an optimizer whose every step reads the last. Inside each step the groups run side by side, over
the cores or as threads of a kernel, and a group of more than 256 rows is summed by several, a block of rows each
(`src/mixedmodels/blocks.mojo` states when). The linear mixed model's step costs O(groups q^3), independent of the rows
(per-group sufficient statistics are computed once per fit).

Float64 throughout, products through `identical_mul64`, exp and log through the portable `identical_exp64` /
`identical_log64` (not the platform's libm), divisions and square roots IEEE. No random numbers are drawn.

## Pinned decisions (rows for the paper's hazards table)

| Where | Decision | Pinned rule |
|---|---|---|
| all | row order inside a group | (group code, time, input row) with `time`, else (group code, input row): a stable placement over the label codes |
| all | sums across groups | leaves of 32 consecutive groups, each folded in group order, then a fixed pairwise tree over the leaves (independent of the core count) |
| all | sums inside a group | blocks of 256 consecutive rows of the group, each folded from 0 in row order, then the blocks added in order (a group of at most 256 rows is one ascending fold); `src/mixedmodels/blocks_words.mojo` |
| all | sums over coefficients | ascending index order |
| GEE (Nested) | a correlation without a Cholesky factor | its off-diagonal halved and tried again, 20 tries in all, then the identity; the fit warns |
| all | binomial and Poisson linear predictor | clamped to [-30, 30] before the inverse logit, to at most 700 before exp |
| all | a NaN on an output | the one quiet NaN word |
| GEE | stopping | after each step, stop when the estimating function's norm (taken before the step) is `< ctol`; or after `maxiter` |
| GEE | dependence parameter range | exchangeable clamped to [-1/(m_max - 1) + 1e-6, 0.999], AR(1) to [-0.999, 0.999]; a non-positive denominator gives 0 |
| GEE | pivot of the step solve | Cholesky; a pivot that is not `> 0` refuses "singular" |
| Nelder-Mead (MixedLM, MixedGLM) | vertex order | stable sort by value, ties keep the earlier vertex |
| Nelder-Mead | accept tests | SciPy's, word for word (`<` for expand / reflect, `<=` for the outside contraction, `<` inside) |
| Nelder-Mead | stop | max coordinate spread `<= xatol` AND max value spread `<= fatol`, or `maxiter` iterations |
| Nelder-Mead | NaN objective | read as +infinity |
| MixedLM | non-positive-definite X'V^-1X or RSS `<= 0` | objective +infinity |
| MixedGLM | inner mode search | starts at u = 0 every evaluation; Newton step halved until h does not increase (`<=` accepts a tie), at most 30 halvings; stop when the largest move `< 1e-10` or after 50 steps |
| MixedGLM | a non-finite group term | objective +infinity |

## Growth of a one-bit difference

Stays small for GEE and the linear mixed model at a converged fit. The optimizers' stop tests (GEE's score norm,
Nelder-Mead's spreads) and the GLMM's inner acceptance tests are decisions made on float words: across machines
that differ in a last bit they could stop one iteration apart, which is why every one of them is pinned above.

## What the comparison against the reference should be (to measure later; not run here)

- GEE: statsmodels `GEE(endog, exog, groups, time=time, family=..., cov_struct=...).fit(maxiter=60, ctol=1e-6,
  cov_type="robust")` with `Autoregressive(grid=False)` for AR(1). Expect coefficients equal to about 1e-6
  relative (same fixed point; statsmodels starts from a GLM fit). The exchangeable dependence parameter uses the
  same moment formula; statsmodels' non-grid AR(1) estimator differs in detail, so compare AR(1) coefficients
  against R `geepack::geeglm(corstr = "ar1")` too.
- MixedLM: statsmodels `MixedLM(endog, exog, groups, exog_re=...).fit(reml=True / False, method="nm")`, and R
  `lme4::lmer(..., REML = TRUE / FALSE)`. Compare llf, fe_params, bse_fe, cov_re, scale and the BLUPs; tolerance
  is the optimizer's (about 1e-5 relative on the variance parameters).
- MixedGLM: R `lme4::glmer(..., family = binomial / poisson, nAGQ = 1)` (its Laplace), comparing the fixed
  effects, the random-effects variance, logLik and `vcov(fit, use.hessian = FALSE)`; statsmodels'
  `BinomialBayesMixedGLM` is variational Bayes and is not a comparison of the same method.
- Settings to pin on both arms: the design matrices (no formula expansion), the starting point where the reference
  takes one, the convergence tolerances, REML or ML, the covariance type.

## Tests

`src/mixedmodels/checks/mixedmodels_cases.mojo` (the wrapper `mixedmodels_check.mojo` goes to
`src/checks/native_tests/`): the working-correlation bodies against dense inverses, an exact line under every
working correlation, Gaussian independence against least squares and the sandwich by hand, the logistic and Poisson
score at the fit, the exchangeable moment, the layout order; the profiled ML and REML objectives and GLS
coefficients against dense V_i, the balanced one-way ANOVA estimators and BLUP shrinkage; the Laplace term against a
scalar Newton oracle, against quadrature, and a GLMM fit that descends from its start. Python boundary tests:
`python/mojolearn/tests/test_mixedmodels_gee.py`, `test_mixedmodels_mixed.py`.
