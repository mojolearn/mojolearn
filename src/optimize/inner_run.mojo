# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE FUNCTION OF THE OPTIMIZE TABLE, RUN FOR ANOTHER (out of optimize/inner_call.mojo `_run` unchanged, lane w860, 2026-12-25):
minimize, minimize_scalar or least_squares over the request words an InnerCall made, on the caller's thread, its RESULT handle
into the caller's word. Reached through optimize/seam_inner.mojo, so a split library compiles these three in the optimize unit
only. Once per public call of an older name or of a global search that polishes. No state."""
from core.fn_f5_shared import f5_floats, f5_ints
from optimize.lsq_fn_entry import OPTIMIZE_FN_LEAST_SQUARES, lsq_fn_run
from optimize.optimize_fn_entry import optimize_fn_run
from optimize.scalar_fn_entry import OPTIMIZE_FN_MINIMIZE_SCALAR, scalar_fn_run


def optimize_inner_run(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """Operation `operation` of the optimize function entry over the request at the addresses given."""
    if operation == OPTIMIZE_FN_LEAST_SQUARES:
        lsq_fn_run(operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
    elif operation == OPTIMIZE_FN_MINIMIZE_SCALAR:
        scalar_fn_run(operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
    else:
        optimize_fn_run(operation, aa, pp, ff, result)
