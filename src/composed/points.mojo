# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LAUNCHES THAT EVALUATE A CALLER'S SAVED PROGRAM AT MANY POINTS AND DO NOTHING ELSE (lane w1474, 2027-01-02; core/points_ask.mojo), in float64
(usermodel/eval.mojo), a thread or a place of a host task a unit: compiled here once for the families that had each a kernel of their own for it
(sensitivity, moo, assimilation, and the values that scipy.stats asks of a function).

WHICH EVALUATIONS ARE NOT HERE, and can not be: a launch of the device calls no function of another library, so a family whose thread evaluates the
program INSIDE a loop of its own (a step of an integrator, a search, a chain) compiles usermodel/eval.mojo into that kernel
(docs/families/usermodel.md "Who compiles the evaluator").

The units' bodies are sensitivity/evaluate.mojo's, with an ensemble's places beside them. One compile-time form a kernel. No state. UNSAFE MEMORY
OPERATIONS: the launch's addresses made pointers, once a launch."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.launch_words import launch_tid
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.points_ask import POINTS_COLUMNS, POINTS_EVALUATE, POINTS_FORWARD_ONCE, POINTS_ROWS, POINTS_VALUES, PointsAsk
from core.session_context import sequence_ctx
from core.words_up import TailsP
from max.gpu.host import DeviceContext
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_load_inputs, um_load_three, um_read_inputs, um_ref, um_swept_back
from usermodel.words import UH_D, UH_OUT, UH_OUTN, UH_SLOTS

comptime _W = DType.uint64
comptime _TPB = 64


@always_inline
def _values(u: Int, spread: Bool, group: Int, gap: Int, step: Int, own: Int, beside: Int, plan: TailsP, x: TailsP, args: TailsP, y: TailsP, ws: TailsP):
    """POINTS_VALUES: unit u is a point. `spread` is known at compile time: the points lie by groups, with `args` beside them."""
    if spread:
        var b = u // group
        um_load_three[_W](plan, ws, x.unsafe_offset(b * gap + (u - b * group) * step), own, args, beside, args)
    else:
        um_load_inputs[_W](plan, ws, x.unsafe_offset(u * step))
    um_forward[_W](plan, ws)
    var values = um_ref[_W](plan, ws, um_header[_W](plan, UH_OUT))
    var m = um_header[_W](plan, UH_OUTN)
    for e in range(m):  # the program's values
        y[unsafe_offset=u * m + e] = values[unsafe_offset=e]


@always_inline
def _row(u: Int, plan: TailsP, x: TailsP, y: TailsP, slopes: TailsP, ws: TailsP):
    """POINTS_ROWS: unit u is a point and a value, one reverse sweep (core/points_ask.mojo POINTS_FORWARD_ONCE: a point, every value's sweep over its
    one evaluation)."""
    var d = um_header[_W](plan, UH_D)
    var m = um_header[_W](plan, UH_OUTN)
    var point = u if POINTS_FORWARD_ONCE else u // m
    um_load_inputs[_W](plan, ws, x.unsafe_offset(point * d))
    um_forward[_W](plan, ws)
    var values = um_ref[_W](plan, ws, um_header[_W](plan, UH_OUT))
    comptime if POINTS_FORWARD_ONCE:
        for k in range(m):  # the program's values
            y[unsafe_offset=point * m + k] = values[unsafe_offset=k]
        for k in range(m):  # a reverse sweep a value, over the one evaluation
            um_read_inputs[_W](plan, um_swept_back[_W](plan, ws, k), slopes.unsafe_offset((point * m + k) * d))
        return
    var e = u - point * m
    y[unsafe_offset=u] = values[unsafe_offset=e]
    var bars = um_swept_back[_W](plan, ws, e)
    um_read_inputs[_W](plan, bars, slopes.unsafe_offset(u * d))


@always_inline
def _column(u: Int, plan: TailsP, x: TailsP, y: TailsP, slopes: TailsP, ws: TailsP):
    """POINTS_COLUMNS: unit u is a point and a number it takes, one forward sweep along it; the first number's unit writes the values too. `ws`: the
    scratch twice, then a number a value."""
    var d = um_header[_W](plan, UH_D)
    var m = um_header[_W](plan, UH_OUTN)
    var slots = um_header[_W](plan, UH_SLOTS)
    var point = u // d
    var k = u - point * d
    um_load_inputs[_W](plan, ws, x.unsafe_offset(point * d))
    um_forward[_W](plan, ws)
    if k == 0:
        var values = um_ref[_W](plan, ws, um_header[_W](plan, UH_OUT))
        for e in range(m):  # the program's values
            y[unsafe_offset=point * m + e] = values[unsafe_offset=e]
    var along = ws.unsafe_offset(2 * slots)
    um_jacobian_column[_W](plan, ws, ws.unsafe_offset(slots), k, along)
    for e in range(m):  # the program's values
        slopes[unsafe_offset=(point * m + e) * d + k] = along[unsafe_offset=e]


def points_kernel[FORM: Int, SPREAD: Bool](plan: TailsP, x: TailsP, args: TailsP, y: TailsP, slopes: TailsP, ws: TailsP, words: Int64,
                                           first: Int64, count: Int64, group: Int64, gap: Int64, step: Int64, own: Int64, beside: Int64):
    """Unit first + t on thread t, its own words slice t of `ws`."""
    var t = launch_tid()
    if t >= Int(count):
        return
    var u = Int(first) + t
    var mine = ws.unsafe_offset(t * Int(words))
    comptime if FORM == POINTS_VALUES:
        _values(u, SPREAD, Int(group), Int(gap), Int(step), Int(own), Int(beside), plan, x, args, y, mine)
    elif FORM == POINTS_ROWS:
        _row(u, plan, x, y, slopes, mine)
    else:
        _column(u, plan, x, y, slopes, mine)


@always_inline
def _at(address: Int) -> TailsP:
    """The words at an address of the column (0: a place nothing reads)."""
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address if address != 0 else 8).unsafe_origin_cast[MutAnyOrigin]()


def _launched[FORM: Int, SPREAD: Bool](ask: PointsAsk) raises:
    """The units on the session's queue; not waited for."""
    var units = ask.units()
    var words = ask.unit_words()
    var most = max(ask.room // max(words, 1), 1)
    var ctx = sequence_ctx() if ask.context == 0 else MutPointer[DeviceContext, MutUntrackedOrigin](unsafe_from_address=ask.context)[].copy()
    var plan = _at(ask.plan)
    var x = _at(ask.x)
    var args = _at(ask.args if ask.args != 0 else ask.x)
    var y = _at(ask.y)
    var slopes = _at(ask.slopes if ask.slopes != 0 else ask.y)
    var ws = _at(ask.words)
    var first = 0
    while first < units:  # driver-loop: over the ranges of a launch (one unless it is huge)
        var part = min(most, units - first)
        ctx.enqueue_function[points_kernel[FORM, SPREAD]](
            plan, x, args, y, slopes, ws, Int64(words), Int64(first), Int64(part), Int64(ask.group), Int64(ask.gap), Int64(ask.step),
            Int64(ask.own), Int64(ask.beside), grid_dim=ceildiv(part, _TPB), block_dim=_TPB)
        first += part


def _hosted[FORM: Int, SPREAD: Bool](ask: PointsAsk) raises:
    """The units over the host's cores."""
    var units = ask.units()
    var words = ask.unit_words()
    var tasks = ask.tasks if ask.tasks > 0 else max(host_predict_task_count_work(units, units * ask.work), 1)
    var chunk = ceildiv(units, tasks)

    def task(t: Int) {imm ask, imm units, imm words, imm chunk}:
        var made = List[UInt64](unsafe_uninit_length=words if ask.words == 0 else 0)
        var mine = made.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
        if ask.words != 0:
            mine = _at(ask.words).unsafe_offset(t * words)
        var plan = _at(ask.plan)
        var x = _at(ask.x)
        var args = _at(ask.args)
        var y = _at(ask.y)
        var slopes = _at(ask.slopes)
        for u in range(t * chunk, min(units, (t + 1) * chunk)):  # native data loop (one host task's units)
            comptime if FORM == POINTS_VALUES:
                _values(u, SPREAD, ask.group, ask.gap, ask.step, ask.own, ask.beside, plan, x, args, y, mine)
            elif FORM == POINTS_ROWS:
                _row(u, plan, x, y, slopes, mine)
            else:
                _column(u, plan, x, y, slopes, mine)
        _ = len(made)  # read and written through its pointer above

    host_parallelize(task, tasks)


def _run[DEVICE: Bool, FORM: Int, SPREAD: Bool](ask: PointsAsk) raises:
    comptime if DEVICE:
        _launched[FORM, SPREAD](ask)
    else:
        _hosted[FORM, SPREAD](ask)


def points_evaluate[DEVICE: Bool](ask: PointsAsk) raises:
    """One launch (core/points_ask.mojo). On the device it is on the session's queue when this returns."""
    if ask.points < 1:
        return
    if ask.form == POINTS_ROWS:
        _run[DEVICE, POINTS_ROWS, False](ask)
    elif ask.form == POINTS_COLUMNS:
        _run[DEVICE, POINTS_COLUMNS, False](ask)
    elif ask.group > 0:
        _run[DEVICE, POINTS_VALUES, True](ask)
    else:
        _run[DEVICE, POINTS_VALUES, False](ask)


def points_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                                  sink: NativeDescriptorError) abi("C") -> Int:
    """`points_evaluate` as the C function that composed/seam_points.mojo hands out."""
    try:
        if operation != POINTS_EVALUATE or na != 1 or not aa or not result:
            raise Error("RuntimeError: mojolearn core: a launch of a saved program was asked in another layout (an internal error; please report it)")
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[]
        points_evaluate[DEVICE](MutPointer[PointsAsk, MutUntrackedOrigin](unsafe_from_address=at)[])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
