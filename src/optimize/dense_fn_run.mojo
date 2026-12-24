# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's OdeSolution.__call__ (lane w813, 2026-12-24): operation 49 of the table "mojolearn.optimize.search.v1".
The interpolants solve_ivp(dense_output=True) kept of its steps (optimize/dense_steps.mojo) at any times, one device thread or
host unit a time: no function, no integration.

REQUEST: arrays 0 the times asked for (float64, a number or 1-D), 1 ts (float64), 2 the interpolants (float32, a row a step).
Once per call; no state."""
from core.fn_f5_shared import f5_count, f5_lent, f5_mint
from core.result_array import ResultArray
from optimize.dense_steps import DQ_COUNT, DQ_LEN, DQ_N, DQ_STEPS, DQ_WIDTH, DS_HEAD, DS_MOST
from optimize.fn_shared import opt_put
from optimize.search_cells import SU_DENSE
from optimize.search_request import SearchCall
from optimize.search_run import SearchRun


def dense_run[DEVICE: Bool](call: SearchCall) raises:
    """(n,) at one time, (n, m) at m, in any order; past the two ends the first and the last step's polynomials go on."""
    var where = String("mojolearn.integrate.OdeSolution")
    var shape = call.shape(0)
    var ts_shape = call.shape(1)
    var kept = call.shape(2)
    if not call.given(0) or len(shape) > 1:
        raise Error("ValueError: `t` must be a float or a 1-D array.")
    if not call.given(1) or not call.given(2) or len(ts_shape) != 1 or len(kept) != 2 or ts_shape[0] != kept[0] + 1:
        raise Error("ValueError: Numbers of time stamps and interpolants don't match.")
    var steps = kept[0]
    var width = kept[1]
    var ts = f5_lent[DType.float64](call.a[1], steps + 1)
    var up = True
    var down = True
    for k in range(1, steps + 1):  # admission: the times' order
        up = up and ts[k] > ts[k - 1]
        down = down and ts[k] < ts[k - 1]
    if steps < 1 or not (up or down or (steps == 1 and ts[0] == ts[1])):
        raise Error("ValueError: `ts` must be strictly increasing or decreasing.")
    var a = f5_lent[DType.float32](call.a[2], steps * width)
    var rows = Int(a[DS_MOST]) if width > DS_HEAD and a[DS_MOST] >= Float32(1) and a[DS_MOST] <= Float32(12) else 0
    var n = (width - DS_HEAD) // (1 + rows)
    if rows < 1 or n < 1 or n * (1 + rows) != width - DS_HEAD:
        raise Error("ValueError: " + where + ": the interpolants are not those of solve_ivp(dense_output=True)")
    var m = f5_count(shape)
    var asked = f5_lent[DType.float64](call.a[0], m)
    for k in range(m):  # admission: the times, as the solver kept them: since t0, along the integration
        if asked[k] != asked[k]:
            raise Error("ValueError: " + where + ": a time is not a number")
        a.append(Float32(asked[k] - ts[0] if ts[steps] >= ts[0] else ts[0] - asked[k]))
    var out_shape: List[Int] = [n]
    if len(shape) == 1:
        out_shape.append(m)
    var fields = List[ResultArray]()
    if m == 0:
        fields.append(opt_put("y", List[Float32](), 0, out_shape))
        f5_mint(fields^, call.result)
        return
    var q = List[Int32](length=DQ_LEN, fill=Int32(0))
    q[DQ_N] = Int32(n)
    q[DQ_STEPS] = Int32(steps)
    q[DQ_WIDTH] = Int32(width)
    q[DQ_COUNT] = Int32(m)
    var run = SearchRun[DEVICE](a^, q^, n * m, 1, m, 4 * n * rows + 64)
    run.run[SU_DENSE](m)
    fields.append(opt_put("y", run.words(0, n * m), 0, out_shape))
    f5_mint(fields^, call.result)
