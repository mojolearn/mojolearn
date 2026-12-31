# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""logistic_conf_int OF COEFFICIENTS LENT ON THE DEVICE (survival/scorecard_fn_entry.mojo `_logistic_conf_int`): the interval of
each parameter by the host's body (x_prep/scorecard.mojo `sc_logit_bounds`), one thread a parameter, already in the answer's
order, which stays there. One launch and one wait a call; no state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from core.device_lent import device_answer_end, device_view, lent_words
from core.fn_entry_kit import FN_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.scorecard import ScF, sc_logit_bounds


def conf_int_kernel(params: ScF, bse: ScF, dst: ScF, qz: Float32, each: Int32, rows_of: Int32):
    """One parameter a thread: regressor i of row j, given at i * rows_of + j, answered as pair j * each + i."""
    var a = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while a < Int(each) * Int(rows_of):
        var i = a // Int(rows_of)
        var j = a - i * Int(rows_of)
        var ends = sc_logit_bounds(params[unsafe_offset=a], bse[unsafe_offset=a], qz)
        var at = 2 * (j * Int(each) + i)
        dst[unsafe_offset=at] = ends[0]
        dst[unsafe_offset=at + 1] = ends[1]
        a += Int(grid_dim.x) * Int(block_dim.x)  # (past the largest grid a thread takes the one a whole launch further on)


def conf_int_lent(params: Int, params_lent: Bool, bse: Int, bse_lent: Bool, qz: Float32, each: Int, rows_of: Int,
                  dst: Int) raises:
    """The 2 * each * rows_of float32 ends into device `dst`, `qz` the level's normal quantile."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var k = each * rows_of
        var b = lent_words[DType.float32](ctx, params, k, params_lent)
        var s = lent_words[DType.float32](ctx, bse, k, bse_lent)
        var ends = device_view[DType.float32](ctx, dst, 2 * k)
        ctx.enqueue_function[conf_int_kernel](
            b.unsafe_ptr(), s.unsafe_ptr(), ends.unsafe_ptr(), qz, Int32(each), Int32(rows_of), grid_dim=_grid(k),
            block_dim=_TPB)
        device_answer_end(ctx, dst, 2 * k, FN_F32)  # (waits)
        _ = b^
        _ = s^
        _ = ends^
