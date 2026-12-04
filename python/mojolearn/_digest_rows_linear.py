# SPDX-License-Identifier: Apache-2.0
"""The linear family's rows of the class-name tables: the digest fields
(`_digest_fields`, which holds the mechanism and says what each table means)
and the validation sets (`_sk_validate`). Entered once, at the import of the
first of `_linear_common` and `linear_model`, before either defines a class;
moved verbatim from those two files (lane py-algo-a3, 2026-11-28)."""
from . import _digest_fields, _sk_validate

EXTRA_BY_NAME = {
    # linear models: `coef_` and `intercept_` decide every answer. The centering of the fit (`_x_mean`,
    # `_y_mean`) is not listed: predict never reads it, a saved file does not hold it, and a loaded copy
    # (which has the same answers) must have the same digest.
    # the stacked weights predict reads (providers/python/member_qn_regressor_boundary_door.mojo `_qn_pack_views`)
    "QNRegressor": ("_w",),
    # the link the GLM predict applies (bindings/x_linear_regressors_pack.mojo)
    "_GLMBase": ("_link",),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME)
# the X finiteness scan here (`_sk_validate`): before fit, predict and transform (`scans_x_here`), or on
# every call after the fit (`scans_x_after_fit`)
_sk_validate.rows(scans_x_here="LogisticRegression Ridge".split(), scans_x_after_fit="""
ARDRegression BayesianRidge ElasticNetCV GammaRegressor HuberRegressor Lars LassoCV
LassoLars LinearRegression LogisticRegressionCV PassiveAggressiveClassifier
PassiveAggressiveRegressor Perceptron PoissonRegressor QuantileRegressor RidgeCV
RidgeClassifier SGDClassifier SGDOneClassSVM SGDRegressor TweedieRegressor
""".split())
