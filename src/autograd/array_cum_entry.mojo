# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE PLAIN-ARRAY `cumsum` AND `cumprod` (lane w530-t20, 2026-12-22): numpy's
`cumsum(a, axis=None, dtype=None, out=None)` and `cumprod(...)`, the table "mojolearn.array.cumulative.v1", one
Python-free `NativeDescriptorCall` per column (`array_cum_fn_v1[DEVICE]`: DEVICE False the host column, True this
library's GPU; autograd/function_rows_array_cum.mojo names the column's instance). core/schema/functions/array_stats.json
describes the two public functions.

WHY A PUBLIC FUNCTION (AGENTS.md "What we compute and is useful, we expose"; "No duplicates": "Two forms, one body").
A running sum depends on the order of its additions; numpy adds left to right, the GPU array libraries scan in
parallel in an order of their own, so the words differ by vendor. The library's Session already has `cumsum` and
`cumprod` on tensors (a session's tensor with a gradient: another input form); these take plain arrays, and both call
the same bodies, so the words are the Session's on every column:
  cumsum   THE SCAN ORDER of autograd/import_ops.mojo (`op_imp_scan_totals`, `op_imp_scan_final`, the bodies the
           Session's cumsum launches through autograd/import_api.mojo `imp_cumsum`): leaves of 64 positions summed
           left to right, the leaves' running totals by the same rule one level up, each word one leaf sum plus at
           most one add. NOT numpy's sequential order: within a leaf (the first 64 positions of a line, and every
           array of at most 64 along the axis) it IS the sequential sum, word for word; past 64 the leaf totals are
           added first. This order is fixed on every column (no launch geometry or core count enters it), so the CPU
           and every GPU vendor give the same words; the docstring says so.
  cumprod  the Session's log-step scan (autograd/tensor_ops.mojo `tns_cumulative`, the order its docstring states):
           step s = 1, 2, 4, ... while s < L multiplies each position by the one s before it (1.0 before the start),
           each product sequence/ops.mojo `mul` (identical_mul, flushed): the body the Session's step runs through
           autograd/ops.mojo `_bin_value`. Here one launch (one host split) per step, two buffers in turn; the
           Session records each step as a pad and a multiply of its tensors, the same words.
Both compute in float32 with subnormals flushed; numpy's exact integer and float64 running sums are not built, so
those inputs are refused (audit w530-t20a), and the docstrings say where the order differs from numpy's.

THE OPERATIONS: 0 cumsum, 1 cumprod.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (CUM_FN_ADDRESSES): 0 a (float32 words, C order: a float16 array widened once; an integer or float64
    array is refused by the call in the schema's words, numpy's exact running sums of those not being built)
  ints (CUM_FN_INTS): 0 a's rank, 1 .. 8 its extents, 9 axis given (the schema's none_flag_word: 0 for None), 10 axis,
    11 dtype (0 None, 1 float32: read by nothing more, the answer is float32 either way)
  floats (CUM_FN_FLOATS): none read
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult), one float32 field "result": a's shape along
an axis, the flattened (n,) for axis None (a scalar gives (1,)).

CARE: once per call: the plan (a few words), one upload of a and one download of the answer on a GPU, the launches
(cumsum: one per scan level, at most 2 log64(L) + 1; cumprod: ceil(log2 L)), each item one thread or one host item,
split over the host's cores on the CPU column (core/host_parallel.mojo). No state: the device context is the
process's one context of this module's slot (core/neural_context.mojo `process_ctx`).
"""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnResult, fn_array, FN_F32, FnIntPtr
from core.fn_words import fn_given, fn_word_int
from core.f32_pointer import FP
from sequence.ops import Args, ld, st, mul
from autograd.import_ops import op_imp_scan_totals, op_imp_scan_final, IMP_SCAN_LEAF

comptime CUM_FN_ABI = "mojolearn.array.cumulative.v1"
comptime CUM_FN_OPERATION_COUNT = 2
comptime CUM_FN_OPERATIONS = "0 cumsum -;1 cumprod -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime CUM_FN_ADDRESSES = 1
comptime CUM_FN_INTS = 12
comptime CUM_FN_FLOATS = 1

comptime CUM_OP_SUM = 0
comptime CUM_OP_PROD = 1

comptime _A_X = 0
comptime _Q_X_RANK = 0
comptime _Q_AXIS_GIVEN = 9
comptime _Q_AXIS = 10

#: the stages of a launch (one item each)
comptime _ST_TOTALS = 0
comptime _ST_FINAL = 1
comptime _ST_PROD = 2

#: Threads per block of every launch here (one thread per item, no shared memory: a hardware choice).
comptime CUM_TPB = 256

#: This module's ONE process-lifetime DeviceContext (core/neural_context.mojo): a context per call exhausts Metal
#: command queues.
comptime CUM_CTX_SLOT = ("MojolearnArrayCumContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                         else "MojolearnArrayCumContextFastV1")


@always_inline
def _fp(address: Int) -> FP:
    return FP(unsafe_from_address=address)


@always_inline
def _scan_args(src: FP, dst: FP, qv: FP, line: Int, inner: Int, excl: Int, has_q: Int) -> Args:
    """The argument slots THE SCAN ORDER's bodies read (autograd/import_ops.mojo): p0 the source, p1 the output (the
    leaf totals for op_imp_scan_totals), p2 the leaf totals' inclusive scan; i1 L, i2 I, i3 reverse (0: numpy has no
    reverse scan), i4 exclusive (0), i5 1 when p2 is bound. Unused pointer slots hold the source (never read)."""
    return Args(src, dst, qv, src, src, src, src, src, src, src, src, src,
                0, line, inner, 0, excl, has_q, 0, 0, 0, 0, 0, 0,
                Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0))


@always_inline
def cumprod_step_word(t: Int, src: FP, dst: FP, line: Int, inner: Int, step: Int):
    """Word t (outer o, position r, inner i of the (O, L, I) view) of one step of the Session's log-step product:
    src[t] times the word `step` positions before it along the axis, or times 1.0 before the start (the Session's pad
    word), through sequence/ops.mojo `mul` on flushed operands."""
    var r = (t // inner) % line
    var earlier = Float32(1.0)
    if r >= step:
        earlier = ld(src, t - step * inner)
    st(dst, t, mul(ld(src, t), earlier))


@always_inline
def _item[STAGE: Int](t: Int, a: Args, step: Int):
    comptime if STAGE == _ST_TOTALS:
        op_imp_scan_totals(t, a)
    elif STAGE == _ST_FINAL:
        op_imp_scan_final(t, a)
    else:
        cumprod_step_word(t, a.p0, a.p1, a.i1, a.i2, step)


def _scan_words(outer: Int, line: Int, inner: Int) -> Int:
    """Float words of scratch a scan of length `line` needs: per level above one leaf, the leaf totals and their scan
    (autograd/import_api.mojo `_scan_scratch`'s count, the same layout)."""
    var words = 0
    var length = line
    while length > IMP_SCAN_LEAF:  # driver-loop: over scan levels (one per factor of 64 in L)
        var nb = (length + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
        words += 2 * outer * nb * inner
        length = nb
    return words


# ---------------------------------------------------------------- the host column


def _host_stage[STAGE: Int](count: Int, a: Args, step: Int):
    """Stage STAGE's items across the host's cores: the split decides which thread computes an item, never what."""
    if count <= 0:
        return

    def task(t: Int) {imm a, imm step}:
        _item[STAGE](t, a, step)

    host_parallelize(task, count, count * 64)


def _scan_host(src: FP, dst: FP, scratch: FP, outer: Int, line: Int, inner: Int):
    """dst = the scan of src in THE SCAN ORDER (autograd/import_api.mojo `_scan_into`'s levels, on host items)."""
    if line <= IMP_SCAN_LEAF:
        _host_stage[_ST_FINAL](outer * line * inner, _scan_args(src, dst, src, line, inner, 0, 0), 0)
        return
    var nb = (line + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
    var level = outer * nb * inner
    var totals = scratch
    var scanned = scratch + level
    var deeper = scratch + 2 * level
    _host_stage[_ST_TOTALS](level, _scan_args(src, totals, src, line, inner, 0, 0), 0)
    # the totals are already in scan order: their scan runs forward, inclusive one level down (a recursion over scan
    # levels, one per factor of 64 in L)
    _scan_host(totals, scanned, deeper, outer, nb, inner)
    _host_stage[_ST_FINAL](outer * line * inner, _scan_args(src, dst, scanned, line, inner, 0, 1), 0)


def _run_host(op: Int, x: Int, y: Int, outer: Int, line: Int, inner: Int):
    var n = outer * line * inner
    if op == CUM_OP_SUM:
        var scratch = List[Float32](length=max(_scan_words(outer, line, inner), 1), fill=Float32(0))
        _scan_host(_fp(x), _fp(y), _fp(Int(scratch.unsafe_ptr())), outer, line, inner)
        _ = len(scratch)  # read by the stages above
        return
    # cumprod: the log-step product, two buffers in turn, the last step into the answer
    var steps = 0
    var s = 1
    while s < line:  # driver-loop: over log2(L) scan steps
        steps += 1
        s *= 2
    if steps == 0:
        unsafe_memcpy(dest=_fp(y), src=_fp(x), count=n)  # one position along the axis: the Session's x itself
        return
    var tmp = List[Float32](length=max(n, 1), fill=Float32(0))
    var t_at = Int(tmp.unsafe_ptr())
    var src = x
    var step = 1
    for k in range(steps):  # driver-loop: over log2(L) scan steps
        var into = y if (steps - 1 - k) % 2 == 0 else t_at
        _host_stage[_ST_PROD](n, _scan_args(_fp(src), _fp(into), _fp(src), line, inner, 0, 0), step)
        src = into
        step *= 2
    _ = len(tmp)  # read by the steps above


# ---------------------------------------------------------------- the device column


def cum_kernel[STAGE: Int](src: FP, dst: FP, qv: FP, line: Int64, inner: Int64, has_q: Int64, step: Int64,
                           count: Int64):
    """One thread per item of stage STAGE (`_item`, the host's function); the argument slots built here from the
    launch's words (never a copy of another struct)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    _item[STAGE](t, _scan_args(src, dst, qv, Int(line), Int(inner), 0, Int(has_q)), Int(step))


def _launch[STAGE: Int](ctx: DeviceContext, count: Int, src: FP, dst: FP, qv: FP, line: Int, inner: Int, has_q: Int,
                        step: Int) raises:
    if count <= 0:
        return
    ctx.enqueue_function[cum_kernel[STAGE]](
        src, dst, qv, Int64(line), Int64(inner), Int64(has_q), Int64(step), Int64(count),
        grid_dim=ceildiv(count, CUM_TPB), block_dim=CUM_TPB,
    )


def _scan_device(ctx: DeviceContext, src: FP, dst: FP, scratch: FP, outer: Int, line: Int, inner: Int) raises:
    """`_scan_host`'s levels as launches (the same items, one thread each), queued in order on `ctx`."""
    if line <= IMP_SCAN_LEAF:
        _launch[_ST_FINAL](ctx, outer * line * inner, src, dst, src, line, inner, 0, 0)
        return
    var nb = (line + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
    var level = outer * nb * inner
    var totals = scratch
    var scanned = scratch + level
    var deeper = scratch + 2 * level
    _launch[_ST_TOTALS](ctx, level, src, totals, src, line, inner, 0, 0)
    _scan_device(ctx, totals, scanned, deeper, outer, nb, inner)
    _launch[_ST_FINAL](ctx, outer * line * inner, src, dst, scanned, line, inner, 1, 0)


def _run_device(op: Int, x: Int, y: Int, outer: Int, line: Int, inner: Int) raises:
    """The call on this library's GPU: one upload of a, the launches, one download of the answer, one synchronize."""
    var n = outer * line * inner
    var ctx = process_ctx[CUM_CTX_SLOT]()
    var da = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    ctx.enqueue_copy(dst_buf=da, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=x))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var words = _scan_words(outer, line, inner) if op == CUM_OP_SUM else n
    var dt = ctx.enqueue_create_buffer[DType.float32](max(words, 1))
    # every pointer an untracked word (sequence/ops.mojo's form): the scratch levels are views of one buffer
    var pa = _fp(Int(da.unsafe_ptr()))
    var py = _fp(Int(dy.unsafe_ptr()))
    var pt = _fp(Int(dt.unsafe_ptr()))
    var copy_input = False
    if op == CUM_OP_SUM:
        _scan_device(ctx, pa, py, pt, outer, line, inner)
    else:
        var steps = 0
        var s = 1
        while s < line:  # driver-loop: over log2(L) scan steps
            steps += 1
            s *= 2
        if steps == 0:
            copy_input = True  # one position along the axis: the Session's x itself
        var src = pa
        var step = 1
        for k in range(steps):  # driver-loop: over log2(L) scan steps
            var into = py if (steps - 1 - k) % 2 == 0 else pt
            _launch[_ST_PROD](ctx, n, src, into, src, line, inner, 0, step)
            src = into
            step *= 2
    if copy_input:
        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=y), src_buf=da)
    else:
        ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=y), src_buf=dy)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = da^
    _ = dy^
    _ = dt^


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var name = String("cumsum") if op == CUM_OP_SUM else String("cumprod")
    var xa = fn_array(a, q, _A_X, _Q_X_RANK, -1)
    var dims = xa.dims.copy()
    var rank = len(dims)
    var n = xa.count()
    var outer = 1
    var line = n
    var inner = 1
    var shape = List[Int]()
    if fn_given(q, _Q_AXIS_GIVEN):
        var axis = fn_word_int(q, _Q_AXIS)
        var ax = axis + rank if axis < 0 else axis
        if ax < 0 or ax >= rank:
            raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension " + String(rank))
        outer = 1
        inner = 1
        for k in range(rank):  # small-loop(the array's axes: at most 8)
            if k < ax:
                outer *= dims[k]
            elif k > ax:
                inner *= dims[k]
        line = dims[ax]
        shape = dims.copy()
    else:
        # numpy's axis None: the flattened array (a scalar is one element)
        shape.append(n)
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [FN_F32]
    var fields = FnResult(names^, dtypes^)
    var y = fields.alloc(0, shape)
    if n > 0:
        if a[_A_X] == 0:
            raise Error("RuntimeError: mojolearn." + name + ": the array is not lent")
        comptime if DEVICE:
            _run_device(op, a[_A_X], y, outer, line, inner)
        else:
            _run_host(op, a[_A_X], y, outer, line, inner)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def array_cum_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                  context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.array.cumulative.v1" on the column DEVICE names (module note)."""
    try:
        if (na != CUM_FN_ADDRESSES or np != CUM_FN_INTS or nf != CUM_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn array cumulative entry: the request layout differs")
        if operation < 0 or operation >= CUM_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn array cumulative entry: unknown operation " + String(operation)
                + " (of cumsum cumprod)")
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp), result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
