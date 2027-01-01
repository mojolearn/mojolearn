# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's OdeSolution.__call__ (lane w813, 2026-12-24): operation 49 of the table "mojolearn.optimize.search.v1".
The interpolants solve_ivp(dense_output=True) kept of its steps (optimize/dense_steps.mojo) at any times, one device thread or
host unit a time: no function, no integration.

REQUEST: arrays 0 the times asked for (float64, a number or 1-D), 1 ts (float64), 2 the interpolants (float32 or float64, a row a
step); int 84 dtype (0 None, 1 'float32', 2 'float64'). Arrays 0 and 2 are read where they lie when a session lends them (lane
w922a), and y stays there; ts is a host answer of solve_ivp, whose order is checked here.

THE WORD W (lane S10b) is dtype's: float32, or a float64 as its 64 bits, and y is of it. It is asked for and not read off the
interpolants: a language whose numbers are all float64 hands a float32 solution's rows back as such. One launch, or the host's
tasks, of `dense_unit` over that word; it writes the answer's own words where the answer stays on the device.
Once per call; no state."""
from std.math import ceildiv
from max.gpu.host import DeviceBuffer
from core.device_lent import LENT_NAN, LentAnswers, device_view, lent_marks, publish_words, words_home
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_fill, f5_lent, f5_mint
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_dtypes import MEMBER_F64
from core.result_array import ResultArray
from core.width_words import uge, ule
from optimize.dense_steps import DQ_COUNT, DQ_LEN, DQ_N, DQ_STEPS, DQ_WIDTH, DS_HEAD, DS_MOST, DS_OLD, DS_ROWS, DS_T, dense_unit
from optimize.device import OPT_TPB, _down_words, _gid, _grid, _opt_ctx
from optimize.ivp_lent import StepperGiven, ivp_times_launch
from optimize.lent_parts import S_DTYPE
from optimize.linalg_body import PI
from optimize.search_request import S_OWN, SearchCall
from optimize.search_run import SearchWords
from optimize.stepper_call import STEPPER_FLOAT64, stepper_bytes, stepper_dtype
from pkpd.width_steps import WPtr, ocount, oint, oword


def dense_kernel[W: DType](a: WPtr[W], q: PI, s: WPtr[W], count: Int64):
    """Time t on thread t."""
    var t = _gid()
    if t < Int(count):
        dense_unit[W](t, a, q, s)


def dense_run[DEVICE: Bool](call: SearchCall) raises:
    """(n,) at one time, (n, m) at m, in any order; past the two ends the first and the last step's polynomials go on."""
    if call.q[unsafe_offset=S_OWN] == STEPPER_FLOAT64:  # which word, one test a call
        _dense_in[DEVICE, DType.uint64](call)
    else:
        _dense_in[DEVICE, DType.float32](call)


def _dense_in[DEVICE: Bool, W: DType](call: SearchCall) raises:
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
    var given = StepperGiven[W](call.a[unsafe_offset=2], steps * width, call.q[unsafe_offset=S_DTYPE + 2])  # (itself in the word it has)
    var a = List[Scalar[W]]()
    var most = Scalar[W](0)
    if width > DS_HEAD:
        if rows_there:
            most = words_home[W](given.address, DS_HEAD)[DS_MOST]  # (the first row's head alone: the order it decides by)
        else:
            a = f5_lent[W](given.address, steps * width)
            most = a[DS_MOST]
    var rows = ocount[W](most) if uge(most, oint[W](1)) and ule(most, oint[W](12)) else 0
    var n = (width - DS_HEAD) // (1 + rows)
    if rows < 1 or n < 1 or n * (1 + rows) != width - DS_HEAD:
        raise Error("ValueError: " + where + ": the interpolants are not those of solve_ivp(dense_output=True)")
    var m = f5_count(shape)
    var forward = ts[steps] >= ts[0]
    var times = List[Scalar[W]]()  # behind interpolants on the device: the host's times, which go up behind them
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
        fields.append(f5_field("y", stepper_dtype[W](), out_shape, False))
        f5_mint(fields^, call.result)
        return
    var q = List[Int32](length=DQ_LEN, fill=Int32(0))
    q[DQ_N] = Int32(n)
    q[DQ_STEPS] = Int32(steps)
    q[DQ_WIDTH] = Int32(width)
    q[DQ_COUNT] = Int32(m)
    var room = steps * width + m - len(a)  # (0 for a call that was lent nothing)
    var block = SearchWords[W, DEVICE](a^, room)
    var ints = SearchWords[DType.int32, DEVICE](q^)
    if room > 0:
        _place_there(block, call, given.address, steps * width, m, ts[0], not forward, times)
    comptime if DEVICE:
        var ctx = _opt_ctx()
        var made = LentAnswers(room > 0)
        var address = 0
        var dst: DeviceBuffer[W]
        if room > 0:  # the answer's own words, where it stays
            address = made.make(String("y"), stepper_dtype[W](), out_shape, stepper_bytes[W]() * n * m, 0)
            dst = device_view[W](ctx, address, n * m)
        else:
            dst = ctx.enqueue_create_buffer[W](n * m)
        ctx.enqueue_function[dense_kernel[W]](block.at(), ints.at(), dst.unsafe_ptr(), Int64(m),
                                              grid_dim=(_grid(m), 1, 1), block_dim=(OPT_TPB, 1, 1))
        if room > 0:
            publish_words(ctx, address, n * m, stepper_dtype[W]())
            ctx.synchronize()
            made.give_into(fields)
        else:
            var y = f5_field("y", stepper_dtype[W](), out_shape, False)
            _down_words[W](ctx, dst, n * m, f5_addr(y))  # waits for the launch
            fields.append(y^)
        _ = dst^  # named past the wait
    else:
        var made = SearchWords[W, DEVICE](n * m, False)
        var src = block.at()
        var words = ints.at()
        var dst = made.at()
        var tasks = max(host_predict_task_count_work(m, m * (4 * n * rows + 64)), 1)
        var chunk = ceildiv(m, tasks)

        def task(u: Int) {imm src, imm words, imm dst, imm m, imm chunk}:
            for t in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one host task's times)
                dense_unit[W](t, src, words, dst)

        host_parallelize(task, tasks)
        var y = f5_field("y", stepper_dtype[W](), out_shape, False)
        f5_fill(y, made.host)
        fields.append(y^)
    _ = block^  # read by the launch, or through the addresses above
    _ = ints^
    _ = given^
    _ = len(times)
    f5_mint(fields^, call.result)


def _rests(call: SearchCall, at: Int) raises -> Bool:
    """Whether the interpolant whose row begins at word `at` of the host's is of no step (optimize/dense_steps.mojo `ds_keep`), read in the
    dtype the array came in."""
    if call.q[unsafe_offset=S_DTYPE + 2] == MEMBER_F64:
        var wide = f5_lent[DType.float64](call.a[unsafe_offset=2] + 8 * at, DS_HEAD)
        return wide[DS_OLD] == wide[DS_T] and wide[DS_ROWS] == Float64(0)
    var head = f5_lent[DType.float32](call.a[unsafe_offset=2] + 4 * at, DS_HEAD)
    return head[DS_OLD] == head[DS_T] and head[DS_ROWS] == Float32(0)


def _since[W: DType, //](asked: List[Float64], start: Float64, forward: Bool, where: String, mut block: List[Scalar[W]]) raises:
    """The times as the solver kept them, since t0 along the integration, behind the block's words."""
    for k in range(len(asked)):  # admission: the times
        if asked[k] != asked[k]:
            raise Error("ValueError: " + where + ": a time is not a number")
        block.append(oword[W](asked[k] - start if forward else start - asked[k]))


def _place_there[W: DType, DEVICE: Bool, //](mut block: SearchWords[W, DEVICE], call: SearchCall, rows: Int, at: Int, m: Int,
                                             start: Float64, down: Bool, times: List[Scalar[W]]) raises:
    """The block's words that the host did not make, before the launch that reads them: the lent interpolants (at `rows`), and
    from word `at` on the times: lent ones by one launch, the host's by an upload."""
    comptime if DEVICE:
        if call.lent(2):
            block.lend(0, rows, at)
        if call.lent(0):
            var part = block.held[0].create_sub_buffer[W](at, m)
            ivp_times_launch[W](_opt_ctx(), call.a[unsafe_offset=0], part, start, down, m)
            _ = part^  # a view of the block's words
        else:
            block.put(at, times)
    else:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
