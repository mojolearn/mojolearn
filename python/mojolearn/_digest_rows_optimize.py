# SPDX-License-Identifier: Apache-2.0
"""The optimize family's rows of the digest field tables (`_digest_fields`, which holds the mechanism and says what
each table means). Entered once, at the import of `mojolearn.optimize` (lane cov-nf-b, 2026-12-01).

`solve_qp` returns a `QPResult` (osqp's results object): its answers are public fields without the fitted "_"
suffix (osqp's names), so they are named here and hashed by rule 3 of `_digest_fields` (the compiled walk,
bindings/fitted_digest_door.mojo rule 2). `digest_` covers the solution `x`, the multipliers `y` and, through the
nested `QPInfo`'s own digest, the status code and the objective; `training_digest_` covers how the solve ran: the
iteration count, the last residuals and the final rho. The status text is not listed: `status_val` carries it.

`linprog` and `minimize` return an `OptimizeResult`, scipy's dict whose keys are also attributes. Its values live
in the dict's items, not in instance fields, so the compiled walk does not read it and it has no `digest_`; every
value it holds is a `mojolearn.Array`, a number, a string or a nested `OptimizeResult` of Arrays.
"""
from . import _digest_fields

EXTRA_BY_NAME = {
    "QPResult": ("x", "y", "info"),
    "QPInfo": ("status_val", "obj_val"),
}

TRAINING_EXTRA_BY_NAME = {
    "QPResult": ("info",),
    "QPInfo": ("iter", "pri_res", "dua_res", "rho_estimate"),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, TRAINING_EXTRA_BY_NAME=TRAINING_EXTRA_BY_NAME)
