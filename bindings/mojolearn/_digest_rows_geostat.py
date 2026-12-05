# SPDX-License-Identifier: Apache-2.0
"""The geostat family's rows of the digest field tables (`_digest_fields`, which holds the mechanism and says what
each table means). Entered once, at the import of `mojolearn.geostat` (lane cov-nf-d, 2026-12-01).

`VariogramModel`: its public fitted fields (`psill_`, `range_`, `nugget_`, `sill_`, `variogram_model_parameters_`)
are hashed by rule 3; `variogram` and `covariance` also read the constructor's `model` and `nu`
(bindings/geostat_door.mojo `_model_params`), listed here. `n_iter_` and `converged_` are the fit's record
(`_digest_fields.TRAINING`): `training_digest_` only.

The kriging classes (`_Kriging` and its four subclasses) hold no public name ending in "_" (PyKrige's attributes are
`lags`, `semivariance`, `variogram_model_parameters`); the constructor marks them fitted (`_mojolearn_fitted`,
bindings/geostat_door.mojo `geo_krige_init`). `execute` (`geo_krige_exec`) reads exactly the fields below: the
centred and anisotropy-transformed data (`_geo_pos`), the values less the known mean (`_geo_z`), the drift rows
(`_geo_fm`), the words (kind, model, nu, drift sizes, mean, anisotropy), the variogram parameters, the centre the
targets are rotated about under anisotropy (`XCENTER`, `YCENTER`) and the constructor's `exact_values`. Not
listed: `_geo_factor` (the factorization cache the first `execute` fills: a read-only call must not move the
digest), `lags` and `semivariance` (the experimental variogram the fit read; its result is
`variogram_model_parameters`) and `device`.
"""
from . import _digest_fields

EXTRA_BY_NAME = {
    "_Kriging": ("_geo_pos", "_geo_z", "_geo_fm", "_geo_words", "variogram_model_parameters", "XCENTER",
                 "YCENTER"),
}

PARAMS_BY_NAME = {
    "VariogramModel": ("model", "nu"),
    "_Kriging": ("exact_values",),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, PARAMS_BY_NAME=PARAMS_BY_NAME)
