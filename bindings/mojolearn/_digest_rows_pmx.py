# SPDX-License-Identifier: Apache-2.0
"""The pharmacometrics model's rows of the digest tables (`_digest_fields`, which holds the mechanism and says what
each table means). Entered once, at the import of `_pmx_estimator` (lane cov-audit-all, 2026-12-01)."""
from . import _digest_fields

#: The constructor settings `predict` and `simulate` read beside the fitted arrays (bindings/nlme_native_door.mojo
#: stores them as instance fields): the structural model, its parameterization and dose parameters, the
#: random-effect and residual error models and the covariate effects decide the answers, and no fitted array
#: carries them. Not listed: the initial values, bounds, fixed flags, the method and its iteration settings, the seed
#: and the device, whose effect on the answers is in the fitted arrays.
PARAMS_BY_NAME = {
    "NonlinearMixedEffects": ("model", "parameterization", "dose_parameters", "eta_model", "error", "covariates"),
}

_digest_fields.rows(PARAMS_BY_NAME=PARAMS_BY_NAME)
