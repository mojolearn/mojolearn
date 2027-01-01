# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's OdeSolution.__call__ (lane w813, 2026-12-24): operation 49 of the table "mojolearn.optimize.search.v1".
The interpolants solve_ivp(dense_output=True) kept of its steps (optimize/dense_steps.mojo) at any times, one device thread or
host unit a time: no function, no integration.

REQUEST: arrays 0 the times asked for (float64, a number or 1-D), 1 ts (float64), 2 the interpolants (float32, a row a step).
Arrays 0 and 2 are read where they lie when a session lends them (lane w922a), and y stays there; ts is a host answer of
solve_ivp, whose order is checked here.
Once per call; no state."""
from core.device_lent import LENT_NAN, lent_marks, words_home
from core.fn_f5_shared import f5_count, f5_lent, f5_mint
from core.result_array import ResultArray
from optimize.dense_steps import DQ_COUNT, DQ_LEN, DQ_N, DQ_STEPS, DQ_WIDTH, DS_HEAD, DS_MOST, DS_OLD, DS_ROWS, DS_T
from optimize.device import _opt_ctx
from optimize.fn_shared import opt_put
from optimize.ivp_lent import ivp_times_launch
from optimize.row_answers import RowAnswers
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
    var ts = f5_lent[DType.float64](call.a[unsafe_offset=1], steps + 1)
    var up = True
    var down = True
    for k in range(1, steps + 1):  # admission: the times' order
        # lane S5: a time may stand twice where a reset changed the state there: the row between the two has no step
        # (optimize/hybrid_body.mojo; of interpolants that lie on the device, which solve_ivp made, the row is not read again)
        if ts[k] == ts[k - 1] and steps > 1 and width > DS_HEAD and (call.lent(2) or _rests(call, (k - 1) * width)):
            continue
        up = up and ts[k] > ts[k - 1]
        down = down and ts[k] < ts[k - 1]
    if steps < 1 or not (up or down or (steps == 1 and ts[0] == ts[1])):
        raise Error("ValueError: `ts` must be strictly increasing or decreasing.")
    # the run's block: the interpolants, then the times; words that lie on the device are placed there by `_place_there`
    var rows_there = call.lent(2)
    var times_there = call.lent(0)
    var a = List[Float32]()
    var most = Float32(0)
    if width > DS_HEAD:
        if rows_there:
            most = words_home(call.a[unsafe_offset=2], DS_HEAD)[DS_MOST]  # (the first row's head alone: the order it decides by)
        else:
            a = f5_lent[DType.float32](call.a[unsafe_offset=2], steps * width)
            most = a[DS_MOST]
    var rows = Int(most) if most >= Float32(1) and most <= Float32(12) else 0
    var n = (width - DS_HEAD) // (1 + rows)
    if rows < 1 or n < 1 or n * (1 + rows) != width - DS_HEAD:
        raise Error("ValueError: " + where + ": the interpolants are not those of solve_ivp(dense_output=True)")
    var m = f5_count(shape)
    var forward = ts[steps] >= ts[0]
    var times = List[Float32]()  # behind interpolants on the device: the host's times, which go up behind them
    if times_there:
        comptime if DEVICE:
            if (lent_marks[DType.uint64](_opt_ctx(), call.a[unsafe_offset=0], m) & LENT_NAN) != 0:
                raise Error("ValueError: " + where + ": a time is not a number")
    else:
        var asked = f5_lent[DType.float64](call.a[unsafe_offset=0], m)
        if rows_there:
            _since(asked, ts[0], forward, where, times)
        else:
            _since(asked, ts[0], forward, where, a)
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
    var room = steps * width + m - len(a)  # (0 for a call that was lent nothing)
    var run = SearchRun[DEVICE](a^, q^, n * m, 1, m, 4 * n * rows + 64, room)
    if room > 0:
        _place_there(run, call, steps * width, m, ts[0], not forward, times)
    run.run[SU_DENSE](m)
    var there = RowAnswers(room > 0)
    if there.there:
        there.hold(run)
        there.row(fields, "y", 0, n * m, n * m, 1, out_shape)
        there.give(fields)
    else:
        fields.append(opt_put("y", run.words(0, n * m), 0, out_shape))
    f5_mint(fields^, call.result)


def _rests(call: SearchCall, at: Int) raises -> Bool:
    """Whether the interpolant whose row begins at word `at` of the host's is of no step (optimize/dense_steps.mojo `ds_keep`)."""
    var head = f5_lent[DType.float32](call.a[unsafe_offset=2] + 4 * at, DS_HEAD)
    return head[DS_OLD] == head[DS_T] and head[DS_ROWS] == Float32(0)


def _since(asked: List[Float64], start: Float64, forward: Bool, where: String, mut block: List[Float32]) raises:
    """The times as the solver kept them, since t0 along the integration, behind the block's words."""
    for k in range(len(asked)):  # admission: the times
        if asked[k] != asked[k]:
            raise Error("ValueError: " + where + ": a time is not a number")
        block.append(Float32(asked[k] - start if forward else start - asked[k]))


def _place_there[DEVICE: Bool](mut run: SearchRun[DEVICE], call: SearchCall, at: Int, m: Int, start: Float64, down: Bool,
                               times: List[Float32]) raises:
    """The block's words that the host did not make, before the launch that reads them: the lent interpolants, and from
    word `at` on the times: lent ones by one launch, the host's by an upload."""
    comptime if DEVICE:
        if call.lent(2):
            run.a.lend(0, call.a[unsafe_offset=2], at)
        if call.lent(0):
            var part = run.a.held[0].create_sub_buffer[DType.float32](at, m)
            ivp_times_launch(run.ctx[0], call.a[unsafe_offset=0], part, start, down, m)
            _ = part^  # a view of the run's words
        else:
            run.a.put(at, times)
    else:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
