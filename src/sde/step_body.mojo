# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE STEP of dy = f(t, y) dt + g(t, y) dW by any method, and the same step backward: the one body of every column.

`sd_step` reads the path over the step (sde/brownian.mojo), evaluates the method's stages (sde/tableaus.mojo) and writes the
step's end. `sd_pull` takes the gradient of a number in the step's end back to its start and to args: it makes the step again,
from the state it began at and from the path, which is asked again and never stored, then runs the stages last to first, each by the
reverse sweep of its program (usermodel/eval.mojo `um_backward`). Exact for the step taken, but for rounding.

MILSTEIN'S TERM is sum over channels j, k of (Dg_k along g_j) I_jk, I_jk the integral of W_j dW_k over the step. For diagonal
noise it is one forward sweep of g along the vector g_i I_ii; else one a channel j. Where the channels commute
I_jk = dW_j dW_k / 2, less h / 2 for j = k in Ito's calculus; where they do not (SP_LEVY pieces) it is the sum over the pieces of the same
path of (S_j + dW_j / 2) dW_k, S the increment before the piece. Backward, with phi = <C, Dg(y)[u]>: the gradient in the direction u is
the reverse sweep of C, and that in (y, args) is the derivative of this sweep along u (`um_backward_tangent`).

ARITHMETIC: the evaluator's own seams (usermodel/arith.mojo), each product rounded, sums in the written order, over the word W: float32, or
a binary64 in 64 bits (lane S10b), `sd_pull` too (lane w1464). The steps of programs that call the library are float32's. One thread; the
caller's words only."""
from core.width_words import ueq
from pkpd.width_steps import WPtr, oint, onum
from optimize.asked_step_cells import (  # lane w1253
    STEP_ASK_FUN, STEP_ASK_PULLS, STEP_ASK_SLOPES, STEP_ASK_SPREAD, step_ask, step_asked, step_point,
)
from optimize.stepper_field import stepper_load
from sde.brownian import BmPath, bm_interval
from sde.tableaus import STAGE_HEAD, stage_words
from sde.words import (
    IPtr, PC_T0, PC_TICK, SD_PARTS, SP_AREAS, SP_ARGS, SP_ASK_POINT, SP_ASK_ROOM, SP_ASK_WIDE, SP_DIAGONAL, SP_F, SP_F_SLOTS, SP_G, SP_G_SLOTS, SP_ITO, SP_LEVY,
    SP_MILSTEIN, SdPlace, sp,
)
from usermodel.arith import UF32P, uadd, udiv, umul, usqrt, usub
from usermodel.eval import um_backward, um_backward_tangent, um_forward, um_header, um_ref, um_tangent
from usermodel.words import UH_OUT


@always_inline
def _zero[W: DType = DType.float32](ws: WPtr[W], at: Int, count: Int):
    for e in range(count):
        ws[unsafe_offset=at + e] = Scalar[W](0)


@always_inline
def sd_length[W: DType = DType.float32](prm: WPtr[W], ticks: Int) -> Scalar[W]:
    return umul(prm[unsafe_offset=PC_TICK], oint[W](ticks))


# ---------------------------------------------------------------- the path over the step
def _noise[W: DType](spec: IPtr, prm: WPtr[W], ws: WPtr[W], iw: IPtr, P: SdPlace, b: BmPath, first: Int, ticks: Int, h: Scalar[W]):
    """The step's parts of the path (SD_PARTS rows) and Milstein's integrals."""
    var m = P.m
    bm_interval[W](b, prm, ws, iw, first, first + ticks, P.parts, P.area)
    var areas = sp(spec, SP_AREAS)
    if areas != 0:
        for j in range(m):
            ws[unsafe_offset=P.parts + m + j] = udiv(ws[unsafe_offset=P.area + j], h)
    if areas > 1:
        var root = usqrt(h)
        for j in range(m):
            var w = ws[unsafe_offset=P.parts + j]
            var square = umul(w, w)
            ws[unsafe_offset=P.parts + 2 * m + j] = root
            ws[unsafe_offset=P.parts + 3 * m + j] = udiv(umul(onum[W, 0.5](), usub(square, h)), root)
            ws[unsafe_offset=P.parts + 4 * m + j] = udiv(umul(w, usub(square, umul(onum[W, 3.0](), h))), umul(onum[W, 6.0](), h))
    if sp(spec, SP_MILSTEIN) == 0:
        return
    var taken = umul(onum[W, 0.5](), h) if sp(spec, SP_ITO) != 0 else Scalar[W](0)
    if sp(spec, SP_DIAGONAL) != 0:
        for j in range(m):
            var w = ws[unsafe_offset=P.parts + j]
            ws[unsafe_offset=P.inner + j] = usub(umul(onum[W, 0.5](), umul(w, w)), taken)
        return
    var pieces = max(min(sp(spec, SP_LEVY), ticks), 1)  # (1: the whole step, whose channels are taken to commute)
    var piece = P.spare
    var before = P.spare + 2 * m
    _zero[W](ws, P.inner, m * m)
    _zero[W](ws, before, m)
    for q in range(pieces):  # small-loop(the pieces of a step)
        var start = (q * ticks) // pieces
        var end = ((q + 1) * ticks) // pieces
        var from_at = P.parts
        if pieces > 1:
            bm_interval[W](b, prm, ws, iw, first + start, first + end, piece, piece + m)
            from_at = piece
        for j in range(m):
            var lead = uadd(ws[unsafe_offset=before + j], umul(onum[W, 0.5](),ws[unsafe_offset=from_at + j]))
            for k in range(m):
                var at = P.inner + j * m + k
                ws[unsafe_offset=at] = uadd(ws[unsafe_offset=at], umul(lead, ws[unsafe_offset=from_at + k]))
        for j in range(m):
            ws[unsafe_offset=before + j] = uadd(ws[unsafe_offset=before + j], ws[unsafe_offset=from_at + j])
    for j in range(m):
        var at = P.inner + j * m + j
        ws[unsafe_offset=at] = usub(ws[unsafe_offset=at], taken)


# ---------------------------------------------------------------- a stage's share of a state, and its transpose
@always_inline
def _weights[W: DType = DType.float32](prm: WPtr[W], ws: WPtr[W], P: SdPlace, at: Int) -> Bool:
    """v of a diffusion stage, a word a channel, from its five coefficients at prm[at ..]; False where they are all 0."""
    var some = False
    for part in range(SD_PARTS):
        var c = prm[unsafe_offset=at + part]
        if ueq(c, Scalar[W](0)):
            continue
        if some:
            for j in range(P.m):
                ws[unsafe_offset=P.weight + j] = uadd(ws[unsafe_offset=P.weight + j], umul(c, ws[unsafe_offset=P.parts + part * P.m + j]))
            continue
        for j in range(P.m):
            ws[unsafe_offset=P.weight + j] = umul(c, ws[unsafe_offset=P.parts + part * P.m + j])
        some = True
    return some


@always_inline
def _drifts[W: DType = DType.float32](prm: WPtr[W], P: SdPlace, r: Int) -> Bool:
    """Whether stage r is an evaluation of f."""
    return ueq(prm[unsafe_offset=P.tab + r * stage_words(P.stages)], Scalar[W](0))


@always_inline
def _share[W: DType](spec: IPtr, prm: WPtr[W], ws: WPtr[W], P: SdPlace, r: Int, at: Int, h: Scalar[W], dst: Int):
    """Stage r's part of a state added to ws[dst ..]."""
    var ends = P.ends + r * P.wide
    if _drifts[W](prm, P, r):
        var a = prm[unsafe_offset=at]
        if ueq(a, Scalar[W](0)):
            return
        var ah = umul(a, h)
        for i in range(P.d):
            ws[unsafe_offset=dst + i] = uadd(ws[unsafe_offset=dst + i], umul(ah, ws[unsafe_offset=ends + i]))
        return
    if not _weights[W](prm, ws, P, at):
        return
    if sp(spec, SP_DIAGONAL) != 0:
        for i in range(P.d):
            ws[unsafe_offset=dst + i] = uadd(ws[unsafe_offset=dst + i], umul(ws[unsafe_offset=ends + i], ws[unsafe_offset=P.weight + i]))
        return
    for i in range(P.d):
        var sum = Scalar[W](0)
        for j in range(P.m):
            sum = uadd(sum, umul(ws[unsafe_offset=ends + i * P.m + j], ws[unsafe_offset=P.weight + j]))
        ws[unsafe_offset=dst + i] = uadd(ws[unsafe_offset=dst + i], sum)


@always_inline
def _share_back[W: DType](spec: IPtr, prm: WPtr[W], ws: WPtr[W], P: SdPlace, r: Int, at: Int, h: Scalar[W], src: Int):
    """`_share` transposed: the gradient ws[src ..] of a state, d words, into the gradient of stage r's values."""
    var bars = P.bars + r * P.wide
    if _drifts[W](prm, P, r):
        var a = prm[unsafe_offset=at]
        if ueq(a, Scalar[W](0)):
            return
        var ah = umul(a, h)
        for i in range(P.d):
            ws[unsafe_offset=bars + i] = uadd(ws[unsafe_offset=bars + i], umul(ah, ws[unsafe_offset=src + i]))
        return
    if not _weights[W](prm, ws, P, at):
        return
    if sp(spec, SP_DIAGONAL) != 0:
        for i in range(P.d):
            ws[unsafe_offset=bars + i] = uadd(ws[unsafe_offset=bars + i], umul(ws[unsafe_offset=src + i], ws[unsafe_offset=P.weight + i]))
        return
    for i in range(P.d):
        for j in range(P.m):
            var cell = bars + i * P.m + j
            ws[unsafe_offset=cell] = uadd(ws[unsafe_offset=cell], umul(ws[unsafe_offset=src + i], ws[unsafe_offset=P.weight + j]))


# ---------------------------------------------------------------- the programs
@always_inline
def _load_stage[W: DType = DType.float32](prm: WPtr[W], ws: WPtr[W], P: SdPlace, s: Int, first: Int, h: Scalar[W], scr: WPtr[W]):
    """Stage s's time and state (P.x) into the first words of `scr`."""
    var row = P.tab + s * stage_words(P.stages)
    var since = uadd(sd_length[W](prm, first), umul(prm[unsafe_offset=row + 1], h))
    stepper_load[W](scr, P.d, uadd(prm[unsafe_offset=PC_T0], since), ws.unsafe_offset(P.x + s * P.d))


@always_inline
def _evaluate[W: DType = DType.float32](spec: IPtr, prm: WPtr[W], ws: WPtr[W], P: SdPlace, s: Int, first: Int, h: Scalar[W]):
    """Stage s's program at its time and its state (P.x), its values left in its scratch."""
    var drift = _drifts[W](prm, P, s)
    var plan = prm.unsafe_offset(sp(spec, SP_F) if drift else sp(spec, SP_G))
    var scr = ws.unsafe_offset(P.scr_f if drift else P.scr_g)
    _load_stage[W](prm, ws, P, s, first, h, scr)
    um_forward[W](plan, scr)


@always_inline
def _asked_stage(spec: IPtr, prm: UF32P, ws: UF32P, P: SdPlace, s: Int, first: Int, h: Float32):
    """Lane w1253: stage s's values into its row of P.ends from the path's tape (optimize/asked_step_cells.mojo), of a call
    whose programs call the library; zeros where it has none. The path's one asking scratch stands at P.scr_f."""
    var drift = _drifts(prm, P, s)
    var scr = ws.unsafe_offset(P.scr_f)
    _asked_point(spec, prm, ws, P, s, first, h, step_point(scr))
    var values = step_ask(prm, scr, sp(spec, SP_ASK_POINT), sp(spec, SP_ASK_ROOM), STEP_ASK_FUN if drift else STEP_ASK_SPREAD)
    for e in range(P.d if drift else P.wide):
        ws[unsafe_offset=P.ends + s * P.wide + e] = values[unsafe_offset=e]


@always_inline
def _asked_point(spec: IPtr, prm: UF32P, ws: UF32P, P: SdPlace, s: Int, first: Int, h: Float32, point: UF32P):
    """Stage s's time and state into the words of an ask's point; of a gradient's call (lane w1265), whose replays take every
    number of a program from the point, args behind them and a cotangent of zeros: one compare of whole numbers for sdeint's."""
    _load_stage(prm, ws, P, s, first, h, point)
    var words = sp(spec, SP_ASK_POINT)
    if words == 1 + P.d:
        return
    var args = prm.unsafe_offset(sp(spec, SP_ARGS))
    for e in range(P.k):
        point[unsafe_offset=1 + P.d + e] = args[unsafe_offset=e]
    for e in range(1 + P.d + P.k, words):
        point[unsafe_offset=e] = Float32(0)


@always_inline
def _asked_pull(spec: IPtr, prm: UF32P, ws: UF32P, P: SdPlace, s: Int, first: Int, h: Float32, drift: Bool, cotangent: Int, count: Int,
                moved: Float32) -> UF32P:
    """Lane w1265: ONE PULL of f (`drift`) or g at stage s's time and state, that state `moved` along P.along (0: where it is), by the
    `count` words of ws[cotangent ..]: the gradient in the time, the d components and the k args, from the path's tape; zeros where
    it has none."""
    var scr = ws.unsafe_offset(P.scr_f)
    var point = step_point(scr)
    _asked_point(spec, prm, ws, P, s, first, h, point)
    if moved != Float32(0):
        for i in range(P.d):
            point[unsafe_offset=1 + i] = uadd(point[unsafe_offset=1 + i], umul(moved, ws[unsafe_offset=P.along + i]))
    var behind = 1 + P.d + P.k
    for e in range(count):
        point[unsafe_offset=behind + e] = ws[unsafe_offset=cotangent + e]
    return step_ask(prm, scr, sp(spec, SP_ASK_POINT), sp(spec, SP_ASK_ROOM), STEP_ASK_PULLS + (STEP_ASK_FUN if drift else STEP_ASK_SPREAD))


@always_inline
def _direction[W: DType = DType.float32](ws: WPtr[W], P: SdPlace, diagonal: Bool, j: Int):
    """The state's direction of Milstein's sweep j into P.along: g_i I_ii, or g's column j. (g at the step's start is stage 1.)"""
    var ends = P.ends + P.wide
    if diagonal:
        for i in range(P.d):
            ws[unsafe_offset=P.along + i] = umul(ws[unsafe_offset=ends + i], ws[unsafe_offset=P.inner + i])
        return
    for i in range(P.d):
        ws[unsafe_offset=P.along + i] = ws[unsafe_offset=ends + i * P.m + j]


@always_inline
def _seed_inputs[W: DType = DType.float32](ws: WPtr[W], P: SdPlace, tan: Int):
    """The tangents of a program's inputs along P.along: 0 for the time and args."""
    ws[unsafe_offset=tan] = Scalar[W](0)
    for i in range(P.d):
        ws[unsafe_offset=tan + 1 + i] = ws[unsafe_offset=P.along + i]
    _zero[W](ws, tan + 1 + P.d, P.k)


def _bend[W: DType](spec: IPtr, prm: WPtr[W], ws: WPtr[W], P: SdPlace, dst: Int):
    """Milstein's term added to ws[dst ..]; g's scratch holds its values at the step's start."""
    var diagonal = sp(spec, SP_DIAGONAL) != 0
    var plan = prm.unsafe_offset(sp(spec, SP_G))
    var tan = P.scr_g + sp(spec, SP_G_SLOTS)
    var o = um_header[W](plan, UH_OUT)
    if o < 0:  # (g is a constant of its program)
        return
    for j in range(1 if diagonal else P.m):
        _direction[W](ws, P, diagonal, j)
        _seed_inputs[W](ws, P, tan)
        um_tangent[W](plan, ws.unsafe_offset(P.scr_g), ws.unsafe_offset(tan))
        if diagonal:
            for i in range(P.d):
                ws[unsafe_offset=dst + i] = uadd(ws[unsafe_offset=dst + i], ws[unsafe_offset=tan + o + i])
            continue
        for i in range(P.d):
            var sum = Scalar[W](0)
            for k in range(P.m):
                sum = uadd(sum, umul(ws[unsafe_offset=tan + o + i * P.m + k], ws[unsafe_offset=P.inner + j * P.m + k]))
            ws[unsafe_offset=dst + i] = uadd(ws[unsafe_offset=dst + i], sum)


@always_inline
def _asked_bend(spec: IPtr, prm: UF32P, ws: UF32P, P: SdPlace, first: Int, h: Float32, dst: Int):
    """`_bend` of a g that calls the library (audit w1253a): g's derivative at the step's start (stage 1's time and state) from the
    path's tape, a row a value of g, its pull: the slope in t, then the d in y. A session has no push, so the products with
    the directions are the rows' own; zeros where the tape has none."""
    var diagonal = sp(spec, SP_DIAGONAL) != 0
    var scr = ws.unsafe_offset(P.scr_f)
    _asked_point(spec, prm, ws, P, 1, first, h, step_point(scr))
    var rows = step_ask(prm, scr, sp(spec, SP_ASK_POINT), sp(spec, SP_ASK_ROOM), STEP_ASK_SLOPES + STEP_ASK_SPREAD)
    var across = sp(spec, SP_ASK_WIDE)  # (a row holds args' slopes too in a gradient's call)
    for j in range(1 if diagonal else P.m):
        _direction(ws, P, diagonal, j)
        for i in range(P.d):
            var sum = Float32(0)
            for k in range(1 if diagonal else P.m):
                var row = (i if diagonal else i * P.m + k) * across + 1
                var slope = Float32(0)
                for e in range(P.d):
                    slope = uadd(slope, umul(rows[unsafe_offset=row + e], ws[unsafe_offset=P.along + e]))
                sum = slope if diagonal else uadd(sum, umul(slope, ws[unsafe_offset=P.inner + j * P.m + k]))
            ws[unsafe_offset=dst + i] = uadd(ws[unsafe_offset=dst + i], sum)


def _bend_back[W: DType](spec: IPtr, prm: WPtr[W], ws: WPtr[W], P: SdPlace):
    """The gradient P.lam of the step's end through Milstein's term: into stage 1's bars (through the direction), P.next and
    P.theta; g's scratch as in `_bend`."""
    var diagonal = sp(spec, SP_DIAGONAL) != 0
    var plan = prm.unsafe_offset(sp(spec, SP_G))
    var slots = sp(spec, SP_G_SLOTS)
    var adj = P.scr_g + slots
    var tan = adj + slots
    var turn = tan + slots
    var o = um_header[W](plan, UH_OUT)
    if o < 0:
        return
    var scr = ws.unsafe_offset(P.scr_g)
    var bars = P.bars + P.wide
    for j in range(1 if diagonal else P.m):
        _zero[W](ws, adj, slots)
        if diagonal:
            for i in range(P.d):
                ws[unsafe_offset=adj + o + i] = ws[unsafe_offset=P.lam + i]
        else:
            for i in range(P.d):
                var given = ws[unsafe_offset=P.lam + i]
                for k in range(P.m):
                    ws[unsafe_offset=adj + o + i * P.m + k] = umul(given, ws[unsafe_offset=P.inner + j * P.m + k])
        um_backward[W](plan, scr)
        if diagonal:
            for i in range(P.d):
                ws[unsafe_offset=bars + i] = uadd(ws[unsafe_offset=bars + i], umul(ws[unsafe_offset=adj + 1 + i], ws[unsafe_offset=P.inner + i]))
        else:
            for i in range(P.d):
                ws[unsafe_offset=bars + i * P.m + j] = uadd(ws[unsafe_offset=bars + i * P.m + j], ws[unsafe_offset=adj + 1 + i])
        _direction[W](ws, P, diagonal, j)
        _seed_inputs[W](ws, P, tan)
        um_tangent[W](plan, scr, ws.unsafe_offset(tan))
        _zero[W](ws, turn, slots)
        um_backward_tangent[W](plan, scr, ws.unsafe_offset(tan), ws.unsafe_offset(turn))
        _gather[W](ws, P, turn)


@always_inline
def _gather[W: DType](ws: WPtr[W], P: SdPlace, adj: Int):
    """A program's gradient in its state and its args, at ws[adj ..], added to P.next and P.theta."""
    for i in range(P.d):
        ws[unsafe_offset=P.next + i] = uadd(ws[unsafe_offset=P.next + i], ws[unsafe_offset=adj + 1 + i])
    for e in range(P.k):
        ws[unsafe_offset=P.theta + e] = uadd(ws[unsafe_offset=P.theta + e], ws[unsafe_offset=adj + 1 + P.d + e])


@always_inline
def _at_start[W: DType](prm: WPtr[W], P: SdPlace, s: Int) -> Bool:
    """Whether stage s is evaluated at the step's own start: its time adds nothing and it reads no stage before it."""
    var row = P.tab + s * stage_words(P.stages)
    for e in range(1, STAGE_HEAD + s * SD_PARTS):  # small-loop(its time, then its coefficients)
        if not ueq(prm[unsafe_offset=row + e], Scalar[W](0)):
            return False
    return True


# ---------------------------------------------------------------- the step
def sd_step[ASKS: Bool = False, W: DType = DType.float32](spec: IPtr, prm: WPtr[W], ws: WPtr[W], iw: IPtr, P: SdPlace, b: BmPath, y_at: Int, first: Int,
                                                          ticks: Int, dst: Int, held: Bool = False):
    """The step of `ticks` ticks from tick `first` and the state ws[y_at ..] into ws[dst ..]. The stages' states and values
    and the path's parts stay in the workspace. ASKS (lane w1253): f and g call the library (`_asked_stage`). `held`: the
    call before this one began at the same tick and state (a doubled step, then its first half): the programs at the step's
    start have their values in P.ends, and g's scratch its own, whatever the step's length, and are not run again."""
    var h = sd_length[W](prm, ticks)
    var row = stage_words(P.stages)
    _noise[W](spec, prm, ws, iw, P, b, first, ticks, h)
    for s in range(P.stages + 1):  # small-loop(the stages, then the step's end)
        var ends_here = s == P.stages
        var at = dst if ends_here else P.x + s * P.d
        var coefficients = P.tab + s * row + (0 if ends_here else STAGE_HEAD)
        for i in range(P.d):
            ws[unsafe_offset=at + i] = ws[unsafe_offset=y_at + i]
        for r in range(s):  # small-loop(the earlier stages)
            _share[W](spec, prm, ws, P, r, coefficients + r * SD_PARTS, h, at)
        if ends_here:
            break
        if held and _at_start[W](prm, P, s):
            continue
        comptime if ASKS:
            comptime assert W == DType.float32, "a program that calls the library is replayed in float32"
            _asked_stage(spec, rebind[UF32P](prm), rebind[UF32P](ws), P, s, first, rebind[Float32](h))
            continue
        _evaluate[W](spec, prm, ws, P, s, first, h)
        var drift = _drifts[W](prm, P, s)
        var plan = prm.unsafe_offset(sp(spec, SP_F) if drift else sp(spec, SP_G))
        var values = um_ref[W](plan, ws.unsafe_offset(P.scr_f if drift else P.scr_g), um_header[W](plan, UH_OUT))
        for e in range(P.d if drift else P.wide):
            ws[unsafe_offset=P.ends + s * P.wide + e] = values[unsafe_offset=e]
    if sp(spec, SP_MILSTEIN) != 0:
        comptime if ASKS:
            _asked_bend(spec, rebind[UF32P](prm), rebind[UF32P](ws), P, first, rebind[Float32](h), dst)
        else:
            _bend[W](spec, prm, ws, P, dst)


@always_inline
def _gather_asked(ws: UF32P, P: SdPlace, slopes: UF32P):
    """`_gather` of a pull's answer (`_asked_pull`)."""
    for i in range(P.d):
        ws[unsafe_offset=P.next + i] = uadd(ws[unsafe_offset=P.next + i], slopes[unsafe_offset=1 + i])
    for e in range(P.k):
        ws[unsafe_offset=P.theta + e] = uadd(ws[unsafe_offset=P.theta + e], slopes[unsafe_offset=1 + P.d + e])


def _asked_bend_back(spec: IPtr, prm: UF32P, ws: UF32P, P: SdPlace, first: Int, h: Float32):
    """Lane w1265: `_bend_back` of a g that calls the library. The reverse sweep of C is one pull at the step's start. Its derivative along
    the direction u, exact there by `um_backward_tangent`, is a second derivative of the function, for which a replay gives the
    difference of two pulls, (pull(y + e u) - pull(y - e u)) / 2 e, e = eps^(1/3) max(1, |y|) / |u| in the largest component: about four
    digits of that one term, which is of the size of a step (optimize/difference_body.mojo has the same rule for a Hessian's
    product). The cotangent C stands in the words behind the asking scratch, which the ordinary backward pass has for f's adjoints."""
    var diagonal = sp(spec, SP_DIAGONAL) != 0
    var bars = P.bars + P.wide
    var cot = P.scr_f + sp(spec, SP_F_SLOTS) + P.k  # (behind the kept args' part: `_asked_sweep`)
    var count = P.d if diagonal else P.wide
    var largest = Float32(1)
    for i in range(P.d):
        var v = ws[unsafe_offset=P.x + P.d + i]
        var size = -v if v < Float32(0) else v
        if size > largest:
            largest = size
    for j in range(1 if diagonal else P.m):
        for i in range(P.d):
            var given = ws[unsafe_offset=P.lam + i]
            if diagonal:
                ws[unsafe_offset=cot + i] = given
                continue
            for k in range(P.m):
                ws[unsafe_offset=cot + i * P.m + k] = umul(given, ws[unsafe_offset=P.inner + j * P.m + k])
        var here = _asked_pull(spec, prm, ws, P, 1, first, h, False, cot, count, Float32(0))
        for i in range(P.d):
            var slope = here[unsafe_offset=1 + i]
            if diagonal:
                ws[unsafe_offset=bars + i] = uadd(ws[unsafe_offset=bars + i], umul(slope, ws[unsafe_offset=P.inner + i]))
            else:
                ws[unsafe_offset=bars + i * P.m + j] = uadd(ws[unsafe_offset=bars + i * P.m + j], slope)
        _direction(ws, P, diagonal, j)
        var reach = Float32(0)
        for i in range(P.d):
            var u = ws[unsafe_offset=P.along + i]
            var size = -u if u < Float32(0) else u
            if size > reach:
                reach = size
        if not (reach > Float32(0)):  # (no direction: its derivative is 0)
            continue
        var e = udiv(umul(Float32(4.92156660115185e-03), largest), reach)
        var twice = uadd(e, e)
        for side in range(2):  # small-loop(the two sides)
            var slopes = _asked_pull(spec, prm, ws, P, 1, first, h, False, cot, count, e if side == 0 else -e)
            for i in range(P.d + P.k):
                var part = udiv(slopes[unsafe_offset=1 + i], twice)
                var dst = P.next + i if i < P.d else P.theta + i - P.d
                ws[unsafe_offset=dst] = uadd(ws[unsafe_offset=dst], part if side == 0 else -part)


def _asked_sweep(spec: IPtr, prm: UF32P, ws: UF32P, P: SdPlace, first: Int, ticks: Int):
    """Lane w1265: what `sd_pull` does behind the step made again, of programs that call the library: the stages last to first, each
    ONE pull of its program with the gradient in its values (`_asked_pull`), from the path's tape. A stage whose values no
    gradient reaches is not asked. Where the tape does not answer every ask, P.lam and P.theta are left as the step found them."""
    var h = sd_length(prm, ticks)
    var row = stage_words(P.stages)
    var before = P.scr_f + sp(spec, SP_F_SLOTS)  # args' part as the step found it
    for e in range(P.k):
        ws[unsafe_offset=before + e] = ws[unsafe_offset=P.theta + e]
    _zero(ws, P.bars, P.stages * P.wide)
    for i in range(P.d):
        ws[unsafe_offset=P.next + i] = ws[unsafe_offset=P.lam + i]
    for r in range(P.stages):  # small-loop(the stages)
        _share_back(spec, prm, ws, P, r, P.tab + P.stages * row + r * SD_PARTS, h, P.lam)
    if sp(spec, SP_MILSTEIN) != 0:
        _asked_bend_back(spec, prm, ws, P, first, h)
    for back in range(P.stages):  # small-loop(the stages, the last first)
        var s = P.stages - 1 - back
        var drift = _drifts(prm, P, s)
        var bars = P.bars + s * P.wide
        var count = P.d if drift else P.wide
        var reached = False
        for e in range(count):
            reached = reached or ws[unsafe_offset=bars + e] != Float32(0)  # (true of a NaN)
        if not reached:
            continue
        var slopes = _asked_pull(spec, prm, ws, P, s, first, h, drift, bars, count, Float32(0))
        _gather_asked(ws, P, slopes)
        for i in range(P.d):
            ws[unsafe_offset=P.along + i] = slopes[unsafe_offset=1 + i]
        for r in range(s):  # small-loop(the earlier stages)
            _share_back(spec, prm, ws, P, r, P.tab + s * row + STAGE_HEAD + r * SD_PARTS, h, P.along)
    if step_asked(ws.unsafe_offset(P.scr_f)):
        for e in range(P.k):
            ws[unsafe_offset=P.theta + e] = ws[unsafe_offset=before + e]
        return
    for i in range(P.d):
        ws[unsafe_offset=P.lam + i] = ws[unsafe_offset=P.next + i]


def sd_pull[ASKS: Bool, W: DType](spec: IPtr, prm: WPtr[W], ws: WPtr[W], iw: IPtr, P: SdPlace, b: BmPath, y_at: Int, first: Int, ticks: Int,
                                  dst: Int, makes_only: Bool):
    """`sd_step` backward: P.lam, the gradient in the step's end, becomes the gradient in its start; P.theta gains args' part.
    The step is made again into ws[dst ..] first (P.whole, for a step taken backward). `makes_only` (lane w1224): that
    is all: the step's end is a state of the backward pass's window (sde/solve_body.mojo THE KEPT STATES), and P.lam and
    P.theta are left as they are. ONE body for both, so that the backward pass's kernel holds the step once (a second
    site of `sd_step` there would be a second copy of it in a Metal kernel: AGENTS.md part 6 on a kernel's inlined size)."""
    sd_step[ASKS, W](spec, prm, ws, iw, P, b, y_at, first, ticks, dst)
    if makes_only:
        return
    comptime if ASKS:  # (lane w1265: f and g call the library)
        comptime assert W == DType.float32, "a program that calls the library is replayed in float32"
        _asked_sweep(spec, rebind[UF32P](prm), rebind[UF32P](ws), P, first, ticks)
        return
    var h = sd_length[W](prm, ticks)
    var row = stage_words(P.stages)
    _zero[W](ws, P.bars, P.stages * P.wide)
    for i in range(P.d):
        ws[unsafe_offset=P.next + i] = ws[unsafe_offset=P.lam + i]
    for r in range(P.stages):  # small-loop(the stages)
        _share_back[W](spec, prm, ws, P, r, P.tab + P.stages * row + r * SD_PARTS, h, P.lam)
    if sp(spec, SP_MILSTEIN) != 0:  # (its table evaluates g once, at the step's start: g's scratch still holds that)
        _bend_back[W](spec, prm, ws, P)
    # `sd_step` left each program's scratch at its last stage, and the sweeps write behind the values only: that stage of each
    # is not evaluated again
    var held_f = True
    var held_g = True
    for back in range(P.stages):  # small-loop(the stages, the last first)
        var s = P.stages - 1 - back
        var drift = _drifts[W](prm, P, s)
        var plan = prm.unsafe_offset(sp(spec, SP_F) if drift else sp(spec, SP_G))
        var scr = P.scr_f if drift else P.scr_g
        var slots = sp(spec, SP_F_SLOTS) if drift else sp(spec, SP_G_SLOTS)
        var o = um_header[W](plan, UH_OUT)
        if o < 0:  # (the program's answer is one of its constants)
            continue
        if not (held_f if drift else held_g):
            _evaluate[W](spec, prm, ws, P, s, first, h)
        if drift:
            held_f = False
        else:
            held_g = False
        var adj = scr + slots
        _zero[W](ws, adj, slots)
        for e in range(P.d if drift else P.wide):
            ws[unsafe_offset=adj + o + e] = ws[unsafe_offset=P.bars + s * P.wide + e]
        um_backward[W](plan, ws.unsafe_offset(scr))
        _gather[W](ws, P, adj)
        for r in range(s):  # small-loop(the earlier stages)
            _share_back[W](spec, prm, ws, P, r, P.tab + s * row + STAGE_HEAD + r * SD_PARTS, h, adj + 1)
    for i in range(P.d):
        ws[unsafe_offset=P.lam + i] = ws[unsafe_offset=P.next + i]
