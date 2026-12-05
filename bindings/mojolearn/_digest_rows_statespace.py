# SPDX-License-Identifier: Apache-2.0
"""The state-space family's rows of the digest field tables (`_digest_fields`, which holds the mechanism and says
what each table means). Entered once, at the import of bindings/mojolearn/statespace.py, before its classes (lane
cov-nf-a, 2026-12-01).
"""
from . import _digest_fields

#: `UnobservedComponents.fit`'s results carry statsmodels' attribute names, none ending in "_", so the shared rule
#: reads them from this row (bindings/statespace_door.mojo `_uc_finish` sets them, and the fitted flag): the fitted
#: variances and their names, the exact diffuse log-likelihood and its criteria, the observation counts, and the
#: smoothed states and their covariances. Not listed: `model` (the unfitted model the results came from) and
#: `mle_retvals` (the optimizer's record: `training_digest_` below).
EXTRA_BY_NAME = {
    "UnobservedComponentsResults": ("params", "param_names", "llf", "aic", "bic", "nobs", "nobs_effective",
                                    "smoothed_state", "smoothed_state_cov"),
}

#: the optimizer's record: `iterations` and `converged` of the Nelder-Mead search.
TRAINING_EXTRA_BY_NAME = {
    "UnobservedComponentsResults": ("mle_retvals",),
}

_NO_STATE = ("a Kalman filter holds no fitted state (pykalman's `em` is not built): its answers are decided by its "
             "constructor arrays and the observations, so compare the results of filter, smooth or loglikelihood "
             "(for example with numpy.array_equal) between two devices")

#: the three filters are models, not fitted estimators: `digest_` refuses with the reason in words.
REFUSED_BY_NAME = {
    "KalmanFilter": _NO_STATE,
    "ExtendedKalmanFilter": _NO_STATE,
    "UnscentedKalmanFilter": _NO_STATE,
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, TRAINING_EXTRA_BY_NAME=TRAINING_EXTRA_BY_NAME,
                    REFUSED_BY_NAME=REFUSED_BY_NAME)
