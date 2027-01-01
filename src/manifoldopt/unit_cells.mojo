# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE UNIT OF A CALL, the bodies both columns run (manifoldopt/host_run.mojo, device_run.mojo). A unit is a problem of the batch, or a problem and
one number of its arguments (a gradient's pull: MH_EACH units a problem, each the tangent sweep along that number).

A UNIT'S WORDS: the program's scratch (MH_SCRATCH words), the registers (MH_WIDE), and of a pull the registers' tangents (MH_WIDE).

THE COST is a saved program evaluated in binary64 (usermodel/eval.mojo over 64-bit words): its value, its gradient by one reverse sweep, its Hessian's
products by one sweep forward over reverse, exact but for rounding. The scratch: the inputs, the values and adjoints of the last gradient,
and those of an evaluation beside it (its value alone, or the tangents of a product).

A COST THAT CALLS FUNCTIONS OF THE LIBRARY has no instructions: `mo_advance` with EV_ASK leaves its evaluation in the unit's words and returns,
the replay answers it (optimize/points_asked_run.mojo), and `mo_take` puts the answer where the machine reads it. Its Hessian's
products are differences of two gradients.

One thread; the caller's words only; no launch, no allocation, no state."""
from core.d64_words import D64, D64_NAN, D64_ONE, D64_ZERO, dadd, dmul, dsqrt
from manifoldopt.solve_cells import ACT_END, ACT_EVAL, mo_draws, mo_next
from manifoldopt.tape_cells import mo_run
from manifoldopt.words import (
    END_BROKEN, EVAL_BESIDE, EVAL_GRADIENT, EVAL_PRODUCT, EVAL_STANDS, EVAL_VALUE, JOB_GRADIENT_PULL, JOB_HESSIAN_PULL, JOB_SOLVE, MH_ARGS, MH_ARGS_AT, MH_EACH,
    MH_EG, MH_EH, MH_FIRST, MH_GIVEN, MH_IN, MH_INPUTS, MH_JOB, MH_METHOD, MH_OUT, MH_PLAN, MH_POINT, MH_SC, MH_SEG, MH_SLOTS,
    MH_STARTS, MH_TANGENT, MH_VE, MH_WIDE, MH_XN, MO_INPUTS, NU_RADIUS, PI, PW, SC_AT, SC_COSTN, SC_END, SC_EVALS, SC_GG, SC_ITER,
    SC_LEN, SC_P1, SC_PHASE, SC_RADIUS, SC_STEP, SC_WANT, SG_MAIN, SM_REGION, mo,
)
from optimize.points_asked_cells import EV_ASK, EV_TAKE, pa_begin, pa_forward, pa_gradient
from usermodel.eval import um_forward, um_header, um_hessian_product, um_load_inputs, um_read_inputs, um_ref, um_swept_back
from usermodel.words import UH_OUT


@always_inline
def mo_segment[DUAL: Bool](spec: PI, num: PW, w: PW, which: Int):
    mo_run[DUAL](spec, num, w, mo(spec, MH_SEG + 2 * which), mo(spec, MH_SEG + 2 * which + 1))


@always_inline
def _load(spec: PI, w: PW, src: PW, which: Int, problem: Int):
    """Array `which` of the call at this problem, into its register."""
    var at = mo(spec, MH_IN + 3 * which + 2)
    if at < 0:
        return
    var step = mo(spec, MH_IN + 3 * which + 1)
    for i in range(mo(spec, MH_IN + 3 * which)):  # small-loop(a point's numbers)
        w[unsafe_offset=at + i] = src[unsafe_offset=problem * step + i]


@always_inline
def mo_loaded(spec: PI, w: PW, in0: PW, in1: PW, in2: PW, in3: PW, in4: PW, problem: Int):
    _load(spec, w, in0, 0, problem)
    _load(spec, w, in1, 1, problem)
    _load(spec, w, in2, 2, problem)
    _load(spec, w, in3, 3, problem)
    _load(spec, w, in4, 4, problem)


@always_inline
def _written(spec: PI, w: PW, dst: PW, which: Int, problem: Int, broken: Bool):
    """Answer `which` of the call at this problem, from its register."""
    var at = mo(spec, MH_OUT + 2 * which)
    var count = mo(spec, MH_OUT + 2 * which + 1)
    for i in range(count):  # small-loop(a point's numbers)
        dst[unsafe_offset=problem * count + i] = D64_NAN if broken else w[unsafe_offset=at + i]


@always_inline
def _answers(spec: PI, w: PW, out0: PW, out1: PW, out2: PW, out3: PW, problem: Int, broken: Bool):
    _written(spec, w, out0, 0, problem, broken)
    _written(spec, w, out1, 1, problem, broken)
    _written(spec, w, out2, 2, problem, broken)
    _written(spec, w, out3, 3, problem, broken)


@always_inline
def _pulled(spec: PI, w: PW, given: PW, problem: Int) -> D64:
    """The tangents of the answer times the gradient given in it (the call's last array)."""
    var at = mo(spec, MH_WIDE) + mo(spec, MH_OUT)
    var step = mo(spec, MH_IN + 3 * (MO_INPUTS - 1) + 1)
    var total = D64_ZERO
    for i in range(mo(spec, MH_IN + 3 * (MO_INPUTS - 1))):  # small-loop(an answer's numbers)
        total = dadd(total, dmul(w[unsafe_offset=at + i], given[unsafe_offset=problem * step + i]))
    return total


@always_inline
def _still(spec: PI, w: PW):
    """Every tangent 0."""
    var wide = mo(spec, MH_WIDE)
    for i in range(wide):  # small-loop(a unit's registers)
        w[unsafe_offset=wide + i] = D64_ZERO


# ---------------------------------------------------------------- an operation of the manifold


@always_inline
def mo_tape_unit[PULL: Bool](u: Int, spec: PI, num: PW, in0: PW, in1: PW, in2: PW, in3: PW, in4: PW, out0: PW, out1: PW, out2: PW, out3: PW, w: PW):
    """JOB_TAPE and JOB_RANDOM: the operation at problem u; or (PULL) JOB_TAPE_PULL: unit u = problem (MH_EACH) + k, number k of the operation's
    arguments counted one array after another. A pull's answers are the arguments' arrays."""
    var each = mo(spec, MH_EACH)
    var problem = u // each
    mo_loaded(spec, w, in0, in1, in2, in3, in4, problem)
    comptime if PULL:
        _still(spec, w)
        var k = u - problem * each
        var which = 0
        while which < MO_INPUTS - 2 and k >= mo(spec, MH_IN + 3 * which):  # small-loop(the arguments)
            k -= mo(spec, MH_IN + 3 * which)
            which += 1
        w[unsafe_offset=mo(spec, MH_WIDE) + mo(spec, MH_IN + 3 * which + 2) + k] = D64_ONE
        mo_segment[True](spec, num, w, SG_MAIN)
        var made = _pulled(spec, w, in4, problem)
        var at = problem * mo(spec, MH_IN + 3 * which) + k
        if which == 0:
            out0[unsafe_offset=at] = made
        elif which == 1:
            out1[unsafe_offset=at] = made
        elif which == 2:
            out2[unsafe_offset=at] = made
        else:
            out3[unsafe_offset=at] = made
    else:
        if mo(spec, MH_STARTS) != 0:  # (JOB_RANDOM: the draws of stream u)
            mo_draws(spec, num, w, UInt64(u))
        mo_segment[False](spec, num, w, SG_MAIN)
        _answers(spec, w, out0, out1, out2, out3, problem, False)


# ---------------------------------------------------------------- the cost


@always_inline
def _point(spec: PI, w: PW, dst: PW, beside: Bool):
    """The program's inputs: the point asked and args' numbers, or (`beside`) all of VE."""
    var point = mo(spec, MH_POINT)
    var at = mo(spec, MH_VE) if beside else mo(spec, MH_XN)
    for i in range(point):  # small-loop(a point's numbers)
        dst[unsafe_offset=i] = w[unsafe_offset=at + i]
    var args = at + point if beside else mo(spec, MH_ARGS_AT)
    for i in range(mo(spec, MH_ARGS)):  # small-loop(args' numbers)
        dst[unsafe_offset=point + i] = w[unsafe_offset=args + i]


@always_inline
def _evaluate(spec: PI, num: PW, w: PW, scr: PW):
    """The evaluation the machine asked (SC_WANT), by the program's own plan."""
    var sc = w.unsafe_offset(mo(spec, MH_SC))
    var want = Int(sc[unsafe_offset=SC_WANT])
    var plan = num.unsafe_offset(mo(spec, MH_PLAN))
    var slots = mo(spec, MH_SLOTS)
    var last = mo(spec, MH_INPUTS)   # where the values and adjoints at the last gradient's point stand
    if want == EVAL_PRODUCT:
        um_hessian_product[DType.uint64](plan, scr.unsafe_offset(last), scr.unsafe_offset(last + 2 * slots), w.unsafe_offset(mo(spec, MH_VE)),
                                         w.unsafe_offset(mo(spec, MH_EH)))
        return
    var here = want == EVAL_GRADIENT or want == EVAL_STANDS
    var own = scr.unsafe_offset(last if here else last + 2 * slots)  # (an offset is chosen, never a pointer: Metal)
    if want == EVAL_STANDS:  # (the values the cost alone was made of, in the place of a gradient's)
        for i in range(slots):  # small-loop(the program's values)
            own[unsafe_offset=i] = scr[unsafe_offset=last + 2 * slots + i]
    else:
        _point(spec, w, scr, want == EVAL_BESIDE)
        um_load_inputs[DType.uint64](plan, own, scr)
        um_forward[DType.uint64](plan, own)
        if want != EVAL_BESIDE:
            sc[unsafe_offset=SC_COSTN] = um_ref[DType.uint64](plan, own, um_header[DType.uint64](plan, UH_OUT))[unsafe_offset=0]
    if want == EVAL_VALUE:
        return
    um_read_inputs[DType.uint64](plan, um_swept_back[DType.uint64](plan, own, 0), w.unsafe_offset(mo(spec, MH_EG) if here else mo(spec, MH_EH)))


@always_inline
def mo_take(spec: PI, num: PW, w: PW, scr: PW):
    """The replay's answer to the evaluation asked, where the machine reads it. A unit that has ended asked none."""
    var sc = w.unsafe_offset(mo(spec, MH_SC))
    if sc[unsafe_offset=SC_END] != UInt64(0):
        return
    var want = Int(sc[unsafe_offset=SC_WANT])
    var plan = num.unsafe_offset(mo(spec, MH_PLAN))
    var inputs = mo(spec, MH_INPUTS)
    pa_forward[EV_TAKE, DType.uint64](plan, scr, 0)
    if want != EVAL_BESIDE:
        sc[unsafe_offset=SC_COSTN] = scr[unsafe_offset=inputs]
    if want == EVAL_VALUE:
        return
    _slopes_taken(spec, plan, w, scr, mo(spec, MH_EG) if want == EVAL_GRADIENT else mo(spec, MH_EH))


@always_inline
def _slopes_taken(spec: PI, plan: PW, w: PW, scr: PW, at: Int):
    """The gradient of the replay's last answer to this unit, into the registers at `at`."""
    var slopes = pa_gradient[DType.uint64](plan, scr, 0)
    for i in range(mo(spec, MH_INPUTS)):  # small-loop(the program's inputs)
        w[unsafe_offset=at + i] = slopes[unsafe_offset=i]


# ---------------------------------------------------------------- the machine


@always_inline
def mo_begin(u: Int, spec: PI, num: PW, in0: PW, in1: PW, in2: PW, in3: PW, in4: PW, w: PW):
    """Unit u of a job that evaluates a cost, before its first step."""
    var each = mo(spec, MH_EACH)
    var problem = u // each
    var k = u - problem * each
    mo_loaded(spec, w, in0, in1, in2, in3, in4, problem)
    var sc = w.unsafe_offset(mo(spec, MH_SC))
    for i in range(SC_LEN):  # small-loop(the scalars)
        sc[unsafe_offset=i] = UInt64(0)
    sc[unsafe_offset=SC_PHASE] = UInt64(mo(spec, MH_FIRST))
    sc[unsafe_offset=SC_RADIUS] = num[unsafe_offset=NU_RADIUS]
    var job = mo(spec, MH_JOB)
    if job == JOB_GRADIENT_PULL:
        sc[unsafe_offset=SC_AT] = UInt64(k)
    elif job == JOB_HESSIAN_PULL:  # the tangent number k alone
        var at = mo(spec, MH_GIVEN)
        for i in range(mo(spec, MH_TANGENT)):  # small-loop(a tangent)
            w[unsafe_offset=at + i] = D64_ONE if i == k else D64_ZERO


@always_inline
def mo_advance[EV: Int](u: Int, spec: PI, num: PW, w: PW, scr: PW) -> Bool:
    """The unit's machine run to its end (EV_PLAN), or to its next evaluation (EV_ASK): whether one is asked."""
    var plan = num.unsafe_offset(mo(spec, MH_PLAN))
    var sc = w.unsafe_offset(mo(spec, MH_SC))
    comptime if EV == EV_ASK:
        pa_begin[DType.uint64](plan, scr, 1)
    if sc[unsafe_offset=SC_END] != UInt64(0):
        return False
    var given = mo(spec, MH_STARTS) != 0
    var problem = u // mo(spec, MH_EACH)
    var asks = False
    var goes = True
    while goes:  # small-loop(the steps of one problem: each reads what the one before it left)
        var act = mo_next(spec, num, w, problem, given)
        if act >= 0:
            mo_segment[False](spec, num, w, act)
        elif act == ACT_EVAL:
            comptime if EV == EV_ASK:
                var want = Int(sc[unsafe_offset=SC_WANT])
                if want == EVAL_STANDS:  # (a replay answers a cost with its gradient, which this unit's words still hold: no round for it)
                    _slopes_taken(spec, plan, w, scr, mo(spec, MH_EG))
                else:
                    _point(spec, w, scr, want == EVAL_BESIDE)
                    pa_forward[EV_ASK, DType.uint64](plan, scr, 0)
                    asks = True
                    goes = False
            else:
                _evaluate(spec, num, w, scr)
        elif act == ACT_END:
            goes = False
    return asks


@always_inline
def mo_publish[PULL: Bool](u: Int, spec: PI, num: PW, in4: PW, out0: PW, out1: PW, out2: PW, out3: PW, ended: PI, iterations: PI,
                           evaluations: PI, w: PW):
    """The unit's answers, once its machine has ended."""
    var each = mo(spec, MH_EACH)
    var problem = u // each
    var job = mo(spec, MH_JOB)
    var sc = w.unsafe_offset(mo(spec, MH_SC))
    var how = Int(sc[unsafe_offset=SC_END]) - 1
    comptime if PULL:
        var k = u - problem * each
        if job == JOB_HESSIAN_PULL:  # the product along number k is linear in it: it is its own tangent
            var at = mo(spec, MH_OUT)
            var step = mo(spec, MH_IN + 3 * (MO_INPUTS - 1) + 1)
            var total = D64_ZERO
            for i in range(each):  # small-loop(a tangent)
                total = dadd(total, dmul(w[unsafe_offset=at + i], in4[unsafe_offset=problem * step + i]))
            out0[unsafe_offset=u] = total
            return
        # the gradient's: along number k the point moves (or args do), and the Euclidean gradient by what the machine left in EH
        _still(spec, w)
        var wide = mo(spec, MH_WIDE)
        var point = mo(spec, MH_POINT)
        if k < point:
            w[unsafe_offset=wide + mo(spec, MH_XN) + k] = D64_ONE
        for i in range(point):  # small-loop(a point's numbers)
            w[unsafe_offset=wide + mo(spec, MH_EG) + i] = w[unsafe_offset=mo(spec, MH_EH) + i]
        mo_segment[True](spec, num, w, SG_MAIN)
        var made = _pulled(spec, w, in4, problem)
        if k < point:
            out0[unsafe_offset=problem * point + k] = made
        else:
            out1[unsafe_offset=problem * mo(spec, MH_ARGS) + k - point] = made
    else:
        if job == JOB_SOLVE:
            sc[unsafe_offset=SC_P1] = dsqrt(sc[unsafe_offset=SC_GG]) if mo(spec, MH_METHOD) <= SM_REGION else D64_NAN
            if mo(spec, MH_METHOD) >= SM_REGION:  # (no line search, so no step of one)
                sc[unsafe_offset=SC_STEP] = D64_NAN
            ended[unsafe_offset=problem] = Int32(how)
            iterations[unsafe_offset=problem] = Int32(Int(sc[unsafe_offset=SC_ITER]))
            evaluations[unsafe_offset=problem] = Int32(Int(sc[unsafe_offset=SC_EVALS]))
        _answers(spec, w, out0, out1, out2, out3, problem, how == END_BROKEN and job != JOB_SOLVE)
