# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The overfitting detector on the device (lane t1-tree-builder-ops,
2026-11-08; plan EXECUTOR_T1_TREE_OPS (git history), tree op TREE_OP_OD_STEP).

`OverfittingDetector.add_error` + `is_need_stop`
(gbdt/overfitting_detector/overfitting_detector.mojo) as the boosting loop's
criterion. The state is binary64 bit patterns (the Apple GPU has no float64;
core/soft_f64 is correctly rounded, so the words are the host detector's).
The host twin is `OverfittingDetector` itself: the same operations in the same
order (its `exp` is `sf64_exp`).

WILCOXON (lane w1089c) has a step kernel of its own, `od_wilcoxon_step_kernel`,
chosen once per fit: a fit under IncToDec or Iter launches the kernel it
launched. scikit-learn's two rules stay the host detector's.
"""
from max.gpu import block_idx, thread_idx
from std.memory import bitcast, stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from core.soft_f64 import (
    SF64_ONE, SF64_SIGN, SF64_ZERO, sf64_div, sf64_exp, sf64_from_i64, sf64_is_nan, sf64_lt, sf64_mul, sf64_neg,
    sf64_sqrt, sf64_sub,
)
from core.step_gate import STEP_DONE, STEP_ITER, STEP_STOP_ITER, StepI32
from gbdt.overfitting_detector.overfitting_detector import (
    OD_EPS,
    OD_ITERATION_FORGET,
    OD_LAMBDA_FORGET,
    OD_LAMBDA_SCALE,
    OD_ROOT,
    OD_WILCOXON,
    OD_WILCOXON_TIE,
    OverfittingDetector,
)

comptime OD_W_THRESHOLD = 0
comptime OD_W_LOCAL_MAX = 1
comptime OD_W_EXPECTED_INC = 2
comptime OD_W_LAST_ERROR = 3
comptime OD_W_P_VALUE = 4
comptime OD_W_BEST_ERROR = 5
comptime OD_W_IS_EMPTY = 6
comptime OD_W_FROM_LOCAL_MAX = 7
comptime OD_W_WAIT = 8
comptime OD_W_BEST_ITERATION = 9
comptime OD_W_SEEN = 10
comptime OD_W_MAX_IS_OPTIMAL = 11
comptime OD_W_N_ERRORS = 12
comptime OD_W_HEAD = 13
comptime OD_W_LAMBDA_FORGET = 14
comptime OD_W_EPS = 15
comptime OD_W_LAMBDA_SCALE = 16
comptime OD_W_NEED_STOP = 17
#: 1 when the detector reads the root of the round's loss (`OD_ROOT`)
comptime OD_W_ROOT = 18
#: Wilcoxon's `wilcoxon_critical`, and which half of its step buffer holds the steps
comptime OD_W_CRITICAL = 19
comptime OD_W_HALF = 20
comptime OD_DEVICE_WORDS = 21
#: Threads of `od_step_kernel`'s one block.
comptime OD_TPB = 256

comptime _U64 = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def _od_lt(a: UInt64, b: UInt64) -> Bool:
    """IEEE `a < b` (False when either is NaN)."""
    return not sf64_is_nan(a) and not sf64_is_nan(b) and sf64_lt(a, b)


@always_inline
def _od_gt(a: UInt64, b: UInt64) -> Bool:
    return _od_lt(b, a)


struct OdDeviceState(Movable):
    """The detector's state on the device: `OD_DEVICE_WORDS` state words,
    the `Errors` ring (newest first, at most OD_ITERATION_FORGET) and the
    forgetting multipliers `0.99^i` by repeated multiplication (the host
    loop's `cur_mult`). `step_room` above 0: a Wilcoxon fit of that many
    rounds, whose `ring` is two halves of `step_room` words each, the steps
    since the best iteration ascending by magnitude in one of them (a round
    that adds a step writes the other)."""

    var words: DeviceBuffer[DType.uint64]
    var ring: DeviceBuffer[DType.uint64]
    var mult: DeviceBuffer[DType.uint64]
    var step_room: Int

    def __init__(out self, ctx: DeviceContext, step_room: Int = 0) raises:
        self.step_room = step_room
        self.words = ctx.enqueue_create_buffer[DType.uint64](OD_DEVICE_WORDS)
        self.ring = ctx.enqueue_create_buffer[DType.uint64](2 * step_room if step_room > 0 else OD_ITERATION_FORGET)
        self.mult = ctx.enqueue_create_buffer[DType.uint64](OD_ITERATION_FORGET)


def od_init_kernel(
    st: _U64, mult: _U64, threshold: UInt64, wait_in: Int32, max_is_optimal_in: Int32,
    lambda_forget: UInt64, eps: UInt64, lambda_scale: UInt64, root: Int32, critical: UInt64,
):
    """One thread: `make_overfitting_detector`'s initial state, and the
    multiplier table. The table is a product recurrence (serial by nature,
    OD_ITERATION_FORGET steps, once per fit)."""
    if Int(block_idx.x) != 0 or Int(thread_idx.x) != 0:
        return
    st.unsafe_store(OD_W_THRESHOLD, threshold)
    st.unsafe_store(OD_W_LOCAL_MAX, SF64_ZERO)
    st.unsafe_store(OD_W_EXPECTED_INC, SF64_ZERO)
    st.unsafe_store(OD_W_LAST_ERROR, SF64_ZERO)
    st.unsafe_store(OD_W_P_VALUE, SF64_ONE)
    st.unsafe_store(OD_W_BEST_ERROR, SF64_ZERO)
    st.unsafe_store(OD_W_IS_EMPTY, UInt64(1))
    st.unsafe_store(OD_W_FROM_LOCAL_MAX, UInt64(0))
    st.unsafe_store(OD_W_WAIT, UInt64(Int(wait_in)))
    st.unsafe_store(OD_W_BEST_ITERATION, UInt64(0))
    st.unsafe_store(OD_W_SEEN, UInt64(0))
    st.unsafe_store(OD_W_MAX_IS_OPTIMAL, UInt64(Int(max_is_optimal_in)))
    st.unsafe_store(OD_W_N_ERRORS, UInt64(0))
    st.unsafe_store(OD_W_HEAD, UInt64(OD_ITERATION_FORGET - 1))
    st.unsafe_store(OD_W_LAMBDA_FORGET, lambda_forget)
    st.unsafe_store(OD_W_EPS, eps)
    st.unsafe_store(OD_W_LAMBDA_SCALE, lambda_scale)
    st.unsafe_store(OD_W_NEED_STOP, UInt64(0))
    st.unsafe_store(OD_W_ROOT, UInt64(Int(root)))
    st.unsafe_store(OD_W_CRITICAL, critical)
    st.unsafe_store(OD_W_HALF, UInt64(0))
    var m = SF64_ONE
    for i in range(OD_ITERATION_FORGET):
        mult.unsafe_store(i, m)
        m = sf64_mul(m, lambda_forget)


@always_inline
def _od_seen(st: _U64, raw: UInt64):
    """The best-iteration bookkeeping of one round's loss (one thread)."""
    var seen = Int(st.unsafe_load(OD_W_SEEN))
    if seen == 0 or _od_lt(raw, st.unsafe_load(OD_W_BEST_ERROR)):
        st.unsafe_store(OD_W_BEST_ERROR, raw)
        st.unsafe_store(OD_W_BEST_ITERATION, UInt64(seen))
    st.unsafe_store(OD_W_SEEN, UInt64(seen + 1))


@always_inline
def _od_err(st: _U64, raw: UInt64) -> UInt64:
    """The round's loss as the detector compares it: its root where the metric is one, negated where the smaller
    loss is the better."""
    var err = raw
    if st.unsafe_load(OD_W_ROOT) != UInt64(0):
        err = sf64_sqrt(raw)
    if st.unsafe_load(OD_W_MAX_IS_OPTIMAL) == UInt64(0):
        err = sf64_neg(err)
    return err


@always_inline
def _od_step_at(old: _U64, at: Int, place: Int, step: UInt64) -> UInt64:
    """Word `at` of the held steps with `step` put in at `place` (past the end: the steps as they are)."""
    if at < place:
        return old.unsafe_load(at)
    if at == place:
        return step
    return old.unsafe_load(at - 1)


@always_inline
def _od_ties(a: UInt64, b: UInt64) -> Bool:
    """`NDetail::RelativeEqual` of two steps, |a| <= |b|: the host's compare in `wilcoxon_steps_stop`."""
    return _od_lt(
        sf64_sub(b, a) & ~SF64_SIGN,
        sf64_mul(bitcast[DType.uint64](OD_WILCOXON_TIE), b & ~SF64_SIGN),
    )


def od_wilcoxon_step_kernel(
    words: StepI32, st: _U64, steps: _U64, room: Int32, loss: _U64, it: Int32,
):
    """One block of OD_TPB threads, while the loop runs: `_add_wilcoxon(loss[0])` then `is_need_stop`, which sets the
    loop's done word at round `it`.

    The steps ascend by magnitude, so a new one's place is where the first larger one stands: each thread looks at a
    strided slice, and the one thread that sees the boundary names it. Then each thread writes its slice of the new
    list into the other half and adds up its share of the statistic from the old list and the new step (it reads no
    word another thread writes in this launch): twice the rank j + 1 of a positive step (steps that tie have one sign, so their
    mean rank times their number is the sum of their places), and t^3 - t of each run of t ties. A run is found as the
    host finds it, from its first step on: a step that does not tie with the one before it starts a run (the larger
    the gap, the less a tie), and the thread that holds it follows the runs until the next such step. The sums are
    whole numbers: the host's, whatever the thread count."""
    var tid = Int(thread_idx.x)
    if words.unsafe_load(STEP_DONE) != Int32(0):
        return
    var sv = stack_allocation[OD_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    var si = stack_allocation[OD_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    # the new step, its place, the steps held before, whether one is added, whether the statistic is read, active
    var sc = stack_allocation[8, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    if tid == 0:
        var raw = loss.unsafe_load(0)
        _od_seen(st, raw)
        sc[unsafe_offset=0] = SF64_ZERO
        sc[unsafe_offset=2] = UInt64(0)
        sc[unsafe_offset=3] = UInt64(0)
        sc[unsafe_offset=4] = UInt64(0)
        sc[unsafe_offset=5] = UInt64(0)
        if _od_lt(SF64_ZERO, st.unsafe_load(OD_W_THRESHOLD)):
            sc[unsafe_offset=5] = UInt64(1)
            var err = _od_err(st, raw)
            var waited = UInt64(0)
            if st.unsafe_load(OD_W_IS_EMPTY) != UInt64(0) or _od_gt(err, st.unsafe_load(OD_W_LOCAL_MAX)):
                st.unsafe_store(OD_W_IS_EMPTY, UInt64(0))
                st.unsafe_store(OD_W_LOCAL_MAX, err)
            else:
                waited = st.unsafe_load(OD_W_FROM_LOCAL_MAX) + UInt64(1)
                sc[unsafe_offset=2] = st.unsafe_load(OD_W_N_ERRORS)
                var step = sf64_sub(st.unsafe_load(OD_W_LAST_ERROR), err)
                if not sf64_is_nan(step) and (step & ~SF64_SIGN) != UInt64(0):
                    sc[unsafe_offset=0] = step
                    sc[unsafe_offset=3] = UInt64(1)
            st.unsafe_store(OD_W_FROM_LOCAL_MAX, waited)
            st.unsafe_store(OD_W_LAST_ERROR, err)
            if waited >= st.unsafe_load(OD_W_WAIT):
                sc[unsafe_offset=4] = UInt64(1)
        sc[unsafe_offset=1] = sc[unsafe_offset=2]
    barrier()
    var step = sc[unsafe_offset=0]
    var size = step & ~SF64_SIGN
    var n = Int(sc[unsafe_offset=2])
    var adds = sc[unsafe_offset=3] != UInt64(0)
    var reads = sc[unsafe_offset=4] != UInt64(0)
    var half = Int(st.unsafe_load(OD_W_HALF))
    var old = steps.unsafe_offset(half * Int(room))
    var new = steps.unsafe_offset((1 - half) * Int(room))
    if adds:
        var k = tid
        while k < n:
            if sf64_lt(size, old.unsafe_load(k) & ~SF64_SIGN) and (
                k == 0 or not sf64_lt(size, old.unsafe_load(k - 1) & ~SF64_SIGN)
            ):
                sc[unsafe_offset=1] = UInt64(k)
            k += OD_TPB
    barrier()
    var place = Int(sc[unsafe_offset=1])
    var m = n + 1 if adds else n
    var ranks = UInt64(0)
    var ties = UInt64(0)
    if adds or reads:
        var j = tid
        while j < m:
            var v = _od_step_at(old, j, place, step)
            if adds:
                new.unsafe_store(j, v)
            if reads:
                if (v & SF64_SIGN) == UInt64(0):
                    ranks += UInt64(2 * (j + 1))
                if j == 0 or not _od_ties(_od_step_at(old, j - 1, place, step), v):
                    var first = v
                    var before = v
                    var t = 1
                    var k = j + 1
                    while k < m:
                        var w = _od_step_at(old, k, place, step)
                        if not _od_ties(before, w):
                            break
                        if _od_ties(first, w):
                            t += 1
                        else:
                            ties += UInt64(t * (t - 1) * (t + 1))
                            first = w
                            t = 1
                        before = w
                        k += 1
                    ties += UInt64(t * (t - 1) * (t + 1))
            j += OD_TPB
    sv[unsafe_offset=tid] = ranks
    si[unsafe_offset=tid] = ties
    barrier()
    var span = OD_TPB // 2
    while span > 0:
        if tid < span:
            sv[unsafe_offset=tid] = sv[unsafe_offset=tid] + sv[unsafe_offset=tid + span]
            si[unsafe_offset=tid] = si[unsafe_offset=tid] + si[unsafe_offset=tid + span]
        barrier()
        span //= 2
    if tid != 0:
        return
    words.unsafe_store(STEP_ITER, it)
    if sc[unsafe_offset=5] == UInt64(0):
        return
    st.unsafe_store(OD_W_N_ERRORS, UInt64(m))
    if adds:
        st.unsafe_store(OD_W_HALF, UInt64(1 - half))
    var threshold = st.unsafe_load(OD_W_THRESHOLD)
    var stops: Bool
    if not reads:
        stops = _od_lt(SF64_ONE, threshold)
    elif m == 0:
        stops = _od_lt(bitcast[DType.uint64](Float64(0.5)), threshold)
    else:
        var d = sf64_from_i64(2 * Int(sv[unsafe_offset=0]) - m * (m + 1))
        var spread = sf64_from_i64(m * (m + 1) * (2 * m + 1) * 2 - Int(si[unsafe_offset=0]))
        stops = not sf64_lt(
            sf64_mul(bitcast[DType.uint64](Float64(3.0)), sf64_mul(d, d)),
            sf64_mul(st.unsafe_load(OD_W_CRITICAL), spread),
        )
    if stops:
        st.unsafe_store(OD_W_NEED_STOP, UInt64(1))
        words.unsafe_store(STEP_STOP_ITER, it)
        words.unsafe_store(STEP_DONE, Int32(1))


def od_step_kernel(
    words: StepI32, st: _U64, ring: _U64, mult: _U64, loss: _U64, it: Int32,
):
    """One block of OD_TPB threads, while the loop runs: `add_error(loss[0])`
    then `is_need_stop`, which sets the loop's done word at round `it`.

    The decaying maximum `ExpectedInc = max(0.99 E, max_i mult[i] (err -
    Errors[i]))` is the only loop over the history: each thread scans a
    strided slice in ascending order keeping the first strictly greater
    candidate (NaN never wins), and the block folds the pairs keeping the
    larger, the lower index on a tie. Max is exact, so the result is the
    host loop's word (its first occurrence of the maximum), whatever the
    thread count."""
    var tid = Int(thread_idx.x)
    if words.unsafe_load(STEP_DONE) != Int32(0):
        return
    var sv = stack_allocation[OD_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    var si = stack_allocation[OD_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var sc = stack_allocation[8, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    if tid == 0:
        var raw = loss.unsafe_load(0)
        # their best-iteration bookkeeping, which is ours
        _od_seen(st, raw)
        sc[unsafe_offset=4] = UInt64(0)
        # `if self.threshold <= 0.0: return`
        if _od_lt(SF64_ZERO, st.unsafe_load(OD_W_THRESHOLD)):
            var err = _od_err(st, raw)
            var empty = st.unsafe_load(OD_W_IS_EMPTY) != UInt64(0)
            if empty or _od_gt(err, st.unsafe_load(OD_W_LOCAL_MAX)):
                if empty:
                    st.unsafe_store(OD_W_IS_EMPTY, UInt64(0))
                    st.unsafe_store(OD_W_EXPECTED_INC, SF64_ZERO)
                st.unsafe_store(OD_W_LOCAL_MAX, err)
                st.unsafe_store(OD_W_FROM_LOCAL_MAX, UInt64(0))
            else:
                st.unsafe_store(OD_W_FROM_LOCAL_MAX, st.unsafe_load(OD_W_FROM_LOCAL_MAX) + UInt64(1))
            # `Errors.push_front(err)`, capped at ITERATION_FORGET
            var head = (Int(st.unsafe_load(OD_W_HEAD)) + 1) % OD_ITERATION_FORGET
            ring.unsafe_store(head, err)
            st.unsafe_store(OD_W_HEAD, UInt64(head))
            var n = Int(st.unsafe_load(OD_W_N_ERRORS)) + 1
            if n > OD_ITERATION_FORGET:
                n = OD_ITERATION_FORGET
            st.unsafe_store(OD_W_N_ERRORS, UInt64(n))
            sc[unsafe_offset=0] = err
            sc[unsafe_offset=1] = sf64_mul(st.unsafe_load(OD_W_EXPECTED_INC), st.unsafe_load(OD_W_LAMBDA_FORGET))
            sc[unsafe_offset=2] = UInt64(n)
            sc[unsafe_offset=3] = UInt64(head)
            sc[unsafe_offset=4] = UInt64(1)
    barrier()
    var active = sc[unsafe_offset=4] != UInt64(0)
    var best_v = SF64_ZERO
    var best_i = Int32(-1)
    if active:
        var err = sc[unsafe_offset=0]
        var n = Int(sc[unsafe_offset=2])
        var head = Int(sc[unsafe_offset=3])
        var i = tid
        while i < n:
            var e_i = ring.unsafe_load((head - i + OD_ITERATION_FORGET) % OD_ITERATION_FORGET)
            var cand = sf64_mul(mult.unsafe_load(i), sf64_sub(err, e_i))
            if not sf64_is_nan(cand) and (best_i < Int32(0) or _od_gt(cand, best_v)):
                best_v = cand
                best_i = Int32(i)
            i += OD_TPB
    sv[unsafe_offset=tid] = best_v
    si[unsafe_offset=tid] = best_i
    barrier()
    var step = OD_TPB // 2
    while step > 0:
        if tid < step:
            var ia = si[unsafe_offset=tid]
            var ib = si[unsafe_offset=tid + step]
            if ib >= Int32(0):
                var take_b = False
                if ia < Int32(0):
                    take_b = True
                elif _od_gt(sv[unsafe_offset=tid + step], sv[unsafe_offset=tid]):
                    take_b = True
                elif not _od_gt(sv[unsafe_offset=tid], sv[unsafe_offset=tid + step]) and ib < ia:
                    take_b = True
                if take_b:
                    sv[unsafe_offset=tid] = sv[unsafe_offset=tid + step]
                    si[unsafe_offset=tid] = ib
        barrier()
        step //= 2
    if tid != 0:
        return
    words.unsafe_store(STEP_ITER, it)
    if not active:
        return
    var e = sc[unsafe_offset=1]
    if not sf64_is_nan(e) and si[unsafe_offset=0] >= Int32(0) and _od_gt(sv[unsafe_offset=0], e):
        e = sv[unsafe_offset=0]
    st.unsafe_store(OD_W_EXPECTED_INC, e)
    var err0 = sc[unsafe_offset=0]
    st.unsafe_store(OD_W_LAST_ERROR, err0)
    # `UpdatePValue`
    var p_value = SF64_ONE
    if st.unsafe_load(OD_W_FROM_LOCAL_MAX) >= st.unsafe_load(OD_W_WAIT):
        var eps = st.unsafe_load(OD_W_EPS)
        var denom = sf64_sub(st.unsafe_load(OD_W_LOCAL_MAX), err0)
        if _od_lt(denom, eps):
            denom = eps
        var p = sf64_div(e, denom)
        if _od_lt(p, eps):
            p = eps
        p_value = sf64_exp(sf64_div(sf64_neg(st.unsafe_load(OD_W_LAMBDA_SCALE)), p))
    st.unsafe_store(OD_W_P_VALUE, p_value)
    # `IsNeedStop`: not empty and p < threshold (strict)
    if st.unsafe_load(OD_W_IS_EMPTY) == UInt64(0) and _od_lt(p_value, st.unsafe_load(OD_W_THRESHOLD)):
        st.unsafe_store(OD_W_NEED_STOP, UInt64(1))
        words.unsafe_store(STEP_STOP_ITER, it)
        words.unsafe_store(STEP_DONE, Int32(1))


def od_op_init(ctx: DeviceContext, mut state: OdDeviceState, detector: OverfittingDetector) raises:
    """Load a fresh detector (`make_overfitting_detector`'s result: its
    threshold, wait and sign convention) into the device state. Enqueue
    only."""
    if not detector.is_empty or detector.seen != 0:
        raise Error("od_op_init: the detector has already seen errors; pass a fresh one")
    if detector.iterations_wait < 0:
        raise Error("od_op_init: iterations_wait must be >= 0")
    if (detector.rule == OD_WILCOXON) != (state.step_room > 0):
        raise Error("od_op_init: a Wilcoxon detector's state holds its steps (OdDeviceState's step_room)")
    ctx.enqueue_function[od_init_kernel](  # small-launch(one thread): the detector's state and multiplier table, once per fit
        state.words.unsafe_ptr(), state.mult.unsafe_ptr(),
        bitcast[DType.uint64](detector.threshold),
        Int32(detector.iterations_wait),
        Int32(1) if detector.max_is_optimal else Int32(0),
        bitcast[DType.uint64](OD_LAMBDA_FORGET),
        bitcast[DType.uint64](OD_EPS),
        bitcast[DType.uint64](OD_LAMBDA_SCALE),
        Int32(1) if detector.transform == OD_ROOT else Int32(0),
        bitcast[DType.uint64](detector.tol),
        grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )


def od_op_step(
    ctx: DeviceContext,
    mut words: DeviceBuffer[DType.int32],
    mut state: OdDeviceState,
    mut losses: DeviceBuffer[DType.uint64],
    it: Int,
) raises:
    """Tree op TREE_OP_OD_STEP, the boosting loop's criterion: the detector
    reads round `it`'s held-out loss (`losses[it - 1]`, written by
    `tree_op_heldout_loss`) and, when it would stop the host loop, sets
    the loop's done word with `it` as the stopping round (the round's tree
    is kept, as the host loop's `break` keeps it). `words` is the loop's
    register block (`LoopRegisters.words`). Enqueue last in the round."""
    if it < 1 or it > len(losses):
        raise Error("od_op_step: round " + String(it) + " outside the loss history")
    if state.step_room > 0:
        ctx.enqueue_function[od_wilcoxon_step_kernel](
            words.unsafe_ptr(), state.words.unsafe_ptr(), state.ring.unsafe_ptr(), Int32(state.step_room),
            losses.unsafe_ptr().unsafe_offset(it - 1), Int32(it),
            grid_dim=(1, 1, 1), block_dim=(OD_TPB, 1, 1),
        )
        return
    ctx.enqueue_function[od_step_kernel](
        words.unsafe_ptr(), state.words.unsafe_ptr(), state.ring.unsafe_ptr(),
        state.mult.unsafe_ptr(), losses.unsafe_ptr().unsafe_offset(it - 1), Int32(it),
        grid_dim=(1, 1, 1), block_dim=(OD_TPB, 1, 1),
    )
