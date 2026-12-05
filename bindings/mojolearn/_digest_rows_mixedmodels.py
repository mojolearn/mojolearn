# SPDX-License-Identifier: Apache-2.0
"""The mixed-models family's rows of the digest field tables (`_digest_fields`, which holds the mechanism and says
what each table means). Entered once, at the import of `mixedmodels.py`, before its classes are defined (lane
cov-nf-b, coverage round, 2026-12-01).

The fitted state of a GEE, MixedLM or MixedGLM fit lives on its Results object (statsmodels' layout), whose names
carry no trailing underscore; the Results classes are `CheckMixin`s, so `results.digest_` hashes the public "_"
fields the fit writes (`groups_`, `family_code_`, `theta_`) and the answer fields listed here. Not listed: the model
back-reference `model` (its inputs are the caller's arrays; `fittedvalues` already holds what `predict()` answers
from them). The optimizer's records (convergence, iteration and evaluation counts, the score norm, the
log-likelihood and the criteria built from it, the deviance) are `training_digest_`'s. A name a fit does not write
is passed over. A row keyed by a class serves its subclasses unless they have their own (the walk reads rows
through the class's ancestry).
"""
from . import _digest_fields

_COEFS = ("params", "bse", "tvalues", "pvalues", "cov_params_default")
_RE = ("fe_params", "bse_fe", "cov_re", "random_effects", "fittedvalues", "resid", "scale", "k_fe", "k_re", "nobs",
       "n_groups")

EXTRA_BY_NAME = {
    "GEEResults": _COEFS + ("cov_robust", "cov_naive", "cov_type", "scale", "dep_params", "fittedvalues", "resid",
                            "nobs", "n_groups"),
    "MixedLMResults": _COEFS + _RE + ("method", "reml"),
    "MixedGLMResults": _COEFS + _RE + ("approximation",),
}

TRAINING_EXTRA_BY_NAME = {
    "GEEResults": ("converged", "n_iter", "score_norm"),
    "MixedLMResults": ("llf", "aic", "bic", "converged", "n_iter", "n_eval"),
    "MixedGLMResults": ("llf", "aic", "bic", "deviance", "converged", "n_iter", "n_eval"),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, TRAINING_EXTRA_BY_NAME=TRAINING_EXTRA_BY_NAME)
