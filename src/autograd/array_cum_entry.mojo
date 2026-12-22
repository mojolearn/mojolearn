# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE PLAIN-ARRAY `cumsum` AND `cumprod` (lane w530-t20, 2026-12-22; numpy's dtypes: lane w653,
task T4 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): numpy's `cumsum(a, axis=None, dtype=None, out=None)` and
`cumprod(...)`, the table "mojolearn.array.cumulative.v1", one Python-free `NativeDescriptorCall` per column
(`array_cum_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU; autograd/function_rows_array_cum.mojo
names the column's instance). core/schema/functions/array_stats.json describes the two public functions.

WHY A PUBLIC FUNCTION (AGENTS.md "What we compute and is useful, we expose"; "No duplicates": "Two forms, one body").
A running sum depends on the order of its additions; numpy adds left to right, the GPU array libraries scan in
parallel in an order of their own, so the words differ by vendor. The library's Session already has `cumsum` and
`cumprod` on tensors (a session's tensor with a gradient: another input form); these take plain arrays, and both call
the same bodies, so the words are the Session's on every column:
  cumsum   THE SCAN ORDER of autograd/import_ops.mojo (`imp_scan_totals_w`, `imp_scan_final_w`, the bodies the
           Session's cumsum launches through autograd/import_api.mojo `imp_cumsum` as their float32 instance): leaves
           of 64 positions summed left to right, the leaves' running totals by the same rule one level up, each word
           one leaf sum plus at most one add. NOT numpy's sequential order: within a leaf (the first 64 positions of a
           line, and every array of at most 64 along the axis) it IS the sequential sum, word for word; past 64 the
           leaf totals are added first. This order is fixed on every column (no launch geometry or core count enters
           it), so the CPU and every GPU vendor give the same words; the docstring says so.
  cumprod  the Session's log-step scan (autograd/tensor_ops.mojo `tns_cumulative`, the order its docstring states):
           step s = 1, 2, 4, ... while s < L multiplies each position by the one s before it (1 before the start),
           `cumprod_step_word` below. Here one launch (one host split) per step, two buffers in turn; the Session
           records each step as a pad and a multiply of its tensors, the same float32 words.

THE DTYPES (lane w653: numpy's result dtype, `numpy/_core/fromnumeric.py` cumsum / cumprod over `add.accumulate` /
`multiply.accumulate`, whose reduce-like resolution takes an integer or bool input narrower than the platform integer
to it). One body per dtype FAMILY, the word kind a compile-time parameter of THE SCAN WORDS (autograd/import_ops.mojo
SCAN_KIND_*), never a copy of the scan:
  input (dtype=None)                       accumulates as      result
  float32, float16 (widened exactly)       float32 (flushed)   float32 (numpy keeps float16: stated in the docstring)
  float64                                  float64             float64
  bool, int8, int16, int32, int64          int64 (wraps)       int64
  uint8, uint16, uint32, uint64            uint64 (wraps)      uint64
`dtype=` names the accumulator and the result: float32, float64 or any of the eight integer types; the input is
converted to it once (numpy's cast of the input: float64 to float32 rounded to nearest, an integer to a float rounded
to nearest, an integer to another integer modulo its width). A narrower integer dtype is summed in the 64-bit words and
its low bytes kept: a sum or product modulo 2**k is the 64-bit one modulo 2**k, so the values are numpy's own. A
floating input with an integer dtype is refused in words (numpy truncates it, and leaves NaN and infinity to the
platform). Integer sums and products are exact modulo 2**64, so they equal numpy's in any order and agree on every
column trivially.

THE OPERATIONS: 0 cumsum, 1 cumprod.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (CUM_FN_ADDRESSES): 0 a (as given, in its own dtype: the schema lists the dtypes taken)
  ints (CUM_FN_INTS): 0 a's rank, 1 .. 8 its extents, 9 axis given (the schema's none_flag_word: 0 for None), 10 axis,
    11 dtype (0 None, else the MEMBER dtype code + 1: 1 float32, 2 float64, 3 int32, 4 int64, 5 uint8, 10 uint32,
    11 int8, 18 int16, 19 uint16, 20 uint64), 12 a's MEMBER dtype code (the schema's dtype_pack)
  floats (CUM_FN_FLOATS): none read
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult), one field "result" of the result dtype above:
a's shape along an axis, the flattened (n,) for axis None (a scalar gives (1,)).

CARE: once per call: the plan (a few words and compares), the conversion of an input not already in the accumulator's
words (one pass over the host's cores, `_admit`; a float32 input to a float32 sum, a float64 one to a float64 sum and an
int64 / uint64 one to an integer sum are read in place, as the float32 path always was), one upload of a and one
download of the answer on a GPU, the launches (cumsum: one per scan level, at most 2 log64(L) + 1; cumprod:
ceil(log2 L)), each item one thread or one host item, split over the host's cores on the CPU column
(core/host_parallel.mojo), and for a narrower integer result one pass keeping the low bytes (`_narrow`). The float32
path does exactly the work it did. No state: the device context is the process's one context of this module's slot
(core/neural_context.mojo `process_ctx`).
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
from core.fn_entry_kit import FnResult, fn_array, fn_item_bytes, FnIntPtr
from core.fn_words import fn_given, fn_word_int
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_F16, MEMBER_BOOL,
    MEMBER_I16, MEMBER_U16, MEMBER_U64,
)
from core.cast_in import (
    CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT, CAST_KIND_BOOL, cast_f32_bits, cast_w64_bits,
)
from core.soft_f64 import SF64_ONE, SF64_ZERO, sf64_from_i64, sf64_from_u64
from autograd.import_ops import (
    imp_scan_totals_w, imp_scan_final_w, scan_ld, scan_st, scan_mul, scan_one, IMP_SCAN_LEAF, SCAN_KIND_F32,
    SCAN_KIND_F64, SCAN_KIND_INT,
)

comptime CUM_FN_ABI = "mojolearn.array.cumulative.v1"
comptime CUM_FN_OPERATION_COUNT = 2
comptime CUM_FN_OPERATIONS = "0 cumsum -;1 cumprod -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime CUM_FN_ADDRESSES = 1
comptime CUM_FN_INTS = 13  # lane w653: int 12, a's dtype code (dtype_pack)
comptime CUM_FN_FLOATS = 1

comptime CUM_OP_SUM = 0
comptime CUM_OP_PROD = 1

comptime _A_X = 0
comptime _Q_X_RANK = 0
comptime _Q_AXIS_GIVEN = 9
comptime _Q_AXIS = 10
comptime _Q_DTYPE = 11
comptime _Q_X_DTYPE = 12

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
def _wp[D: DType](address: Int) -> MutPointer[Scalar[D], MutUntrackedOrigin]:
    return MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=address)


@always_inline
def cumprod_step_word[D: DType, K: Int](t: Int, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                        dst: MutPointer[Scalar[D], MutUntrackedOrigin], line: Int, inner: Int,
                                        step: Int):
    """Word t (outer o, position r, inner i of the (O, L, I) view) of one step of the Session's log-step product:
    src[t] times the word `step` positions before it along the axis, or times 1 before the start (the Session's pad
    word), in the kind's arithmetic (THE SCAN WORDS: float32 through sequence/ops.mojo `mul` on flushed operands,
    float64 through `dmul`, integers modulo 2**64)."""
    var r = (t // inner) % line
    var earlier = scan_one[D, K]()
    if r >= step:
        earlier = scan_ld[D, K](src, t - step * inner)
    scan_st[D, K](dst, t, scan_mul[D, K](scan_ld[D, K](src, t), earlier))


@always_inline
def _item[D: DType, K: Int, STAGE: Int](t: Int, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                        dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                                        qv: MutPointer[Scalar[D], MutUntrackedOrigin], line: Int, inner: Int,
                                        has_q: Int, step: Int):
    """One item of stage STAGE: THE SCAN ORDER's bodies (numpy has no reverse and no exclusive scan: both 0) or one
    word of a product step."""
    comptime if STAGE == _ST_TOTALS:
        imp_scan_totals_w[D, K](t, src, dst, line, inner, 0)
    elif STAGE == _ST_FINAL:
        imp_scan_final_w[D, K](t, src, dst, qv, line, inner, 0, 0, has_q)
    else:
        cumprod_step_word[D, K](t, src, dst, line, inner, step)


def _scan_words(outer: Int, line: Int, inner: Int) -> Int:
    """Words of scratch a scan of length `line` needs: per level above one leaf, the leaf totals and their scan
    (autograd/import_api.mojo `_scan_scratch`'s count, the same layout)."""
    var words = 0
    var length = line
    while length > IMP_SCAN_LEAF:  # driver-loop: over scan levels (one per factor of 64 in L)
        var nb = (length + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
        words += 2 * outer * nb * inner
        length = nb
    return words


def _prod_steps(line: Int) -> Int:
    """ceil(log2 line): the steps of the log-step product (0 for one position)."""
    var steps = 0
    var s = 1
    while s < line:  # driver-loop: over log2(L) scan steps
        steps += 1
        s *= 2
    return steps


# ---------------------------------------------------------------- the host column


def _host_stage[D: DType, K: Int, STAGE: Int](count: Int, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                              dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                                              qv: MutPointer[Scalar[D], MutUntrackedOrigin], line: Int, inner: Int,
                                              has_q: Int, step: Int):
    """Stage STAGE's items across the host's cores: the split decides which thread computes an item, never what."""
    if count <= 0:
        return

    def task(t: Int) {imm src, imm dst, imm qv, imm line, imm inner, imm has_q, imm step}:
        _item[D, K, STAGE](t, src, dst, qv, line, inner, has_q, step)

    host_parallelize(task, count, count * 64)


def _scan_host[D: DType, K: Int](src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                 dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                                 scratch: MutPointer[Scalar[D], MutUntrackedOrigin], outer: Int, line: Int, inner: Int):
    """dst = the scan of src in THE SCAN ORDER (autograd/import_api.mojo `_scan_into`'s levels, on host items)."""
    if line <= IMP_SCAN_LEAF:
        _host_stage[D, K, _ST_FINAL](outer * line * inner, src, dst, src, line, inner, 0, 0)
        return
    var nb = (line + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
    var level = outer * nb * inner
    var totals = scratch
    var scanned = scratch + level
    var deeper = scratch + 2 * level
    _host_stage[D, K, _ST_TOTALS](level, src, totals, src, line, inner, 0, 0)
    # the totals are already in scan order: their scan runs forward, inclusive one level down (a recursion over scan
    # levels, one per factor of 64 in L)
    _scan_host[D, K](totals, scanned, deeper, outer, nb, inner)
    _host_stage[D, K, _ST_FINAL](outer * line * inner, src, dst, scanned, line, inner, 1, 0)


def _run_host[D: DType, K: Int](op: Int, x: Int, y: Int, outer: Int, line: Int, inner: Int):
    var n = outer * line * inner
    if op == CUM_OP_SUM:
        var scratch = List[Scalar[D]](length=max(_scan_words(outer, line, inner), 1), fill=Scalar[D](0))
        _scan_host[D, K](_wp[D](x), _wp[D](y), _wp[D](Int(scratch.unsafe_ptr())), outer, line, inner)
        _ = len(scratch)  # read by the stages above
        return
    # cumprod: the log-step product, two buffers in turn, the last step into the answer
    var steps = _prod_steps(line)
    if steps == 0:
        unsafe_memcpy(dest=_wp[D](y), src=_wp[D](x), count=n)  # one position along the axis: the Session's x itself
        return
    var tmp = List[Scalar[D]](length=max(n, 1), fill=Scalar[D](0))
    var t_at = Int(tmp.unsafe_ptr())
    var src = x
    var step = 1
    for k in range(steps):  # driver-loop: over log2(L) scan steps
        var into = y if (steps - 1 - k) % 2 == 0 else t_at
        _host_stage[D, K, _ST_PROD](n, _wp[D](src), _wp[D](into), _wp[D](src), line, inner, 0, step)
        src = into
        step *= 2
    _ = len(tmp)  # read by the steps above


# ---------------------------------------------------------------- the device column


def cum_kernel[D: DType, K: Int, STAGE: Int](src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                             dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                                             qv: MutPointer[Scalar[D], MutUntrackedOrigin], line: Int64, inner: Int64,
                                             has_q: Int64, step: Int64, count: Int64):
    """One thread per item of stage STAGE (`_item`, the host's function), every buffer a pointer argument."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    _item[D, K, STAGE](t, src, dst, qv, Int(line), Int(inner), Int(has_q), Int(step))


def _launch[D: DType, K: Int, STAGE: Int](ctx: DeviceContext, count: Int, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                          dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                                          qv: MutPointer[Scalar[D], MutUntrackedOrigin], line: Int, inner: Int,
                                          has_q: Int, step: Int) raises:
    if count <= 0:
        return
    ctx.enqueue_function[cum_kernel[D, K, STAGE]](
        src, dst, qv, Int64(line), Int64(inner), Int64(has_q), Int64(step), Int64(count),
        grid_dim=ceildiv(count, CUM_TPB), block_dim=CUM_TPB,
    )


def _scan_device[D: DType, K: Int](ctx: DeviceContext, src: MutPointer[Scalar[D], MutUntrackedOrigin],
                                   dst: MutPointer[Scalar[D], MutUntrackedOrigin],
                                   scratch: MutPointer[Scalar[D], MutUntrackedOrigin], outer: Int, line: Int,
                                   inner: Int) raises:
    """`_scan_host`'s levels as launches (the same items, one thread each), queued in order on `ctx`."""
    if line <= IMP_SCAN_LEAF:
        _launch[D, K, _ST_FINAL](ctx, outer * line * inner, src, dst, src, line, inner, 0, 0)
        return
    var nb = (line + IMP_SCAN_LEAF - 1) // IMP_SCAN_LEAF
    var level = outer * nb * inner
    var totals = scratch
    var scanned = scratch + level
    var deeper = scratch + 2 * level
    _launch[D, K, _ST_TOTALS](ctx, level, src, totals, src, line, inner, 0, 0)
    _scan_device[D, K](ctx, totals, scanned, deeper, outer, nb, inner)
    _launch[D, K, _ST_FINAL](ctx, outer * line * inner, src, dst, scanned, line, inner, 1, 0)


def _run_device[D: DType, K: Int](op: Int, x: Int, y: Int, outer: Int, line: Int, inner: Int) raises:
    """The call on this library's GPU: one upload of a, the launches, one download of the answer, one synchronize."""
    var n = outer * line * inner
    var ctx = process_ctx[CUM_CTX_SLOT]()
    var da = ctx.enqueue_create_buffer[D](max(n, 1))
    ctx.enqueue_copy(dst_buf=da, src_ptr=MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=x))
    var dy = ctx.enqueue_create_buffer[D](max(n, 1))
    var words = _scan_words(outer, line, inner) if op == CUM_OP_SUM else n
    var dt = ctx.enqueue_create_buffer[D](max(words, 1))
    # every pointer an untracked word (sequence/ops.mojo's form): the scratch levels are views of one buffer
    var pa = _wp[D](Int(da.unsafe_ptr()))
    var py = _wp[D](Int(dy.unsafe_ptr()))
    var pt = _wp[D](Int(dt.unsafe_ptr()))
    var copy_input = False
    if op == CUM_OP_SUM:
        _scan_device[D, K](ctx, pa, py, pt, outer, line, inner)
    else:
        var steps = _prod_steps(line)
        if steps == 0:
            copy_input = True  # one position along the axis: the Session's x itself
        var src = pa
        var step = 1
        for k in range(steps):  # driver-loop: over log2(L) scan steps
            var into = py if (steps - 1 - k) % 2 == 0 else pt
            _launch[D, K, _ST_PROD](ctx, n, src, into, src, line, inner, 0, step)
            src = into
            step *= 2
    if copy_input:
        ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=y), src_buf=da)
    else:
        ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=y), src_buf=dy)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = da^
    _ = dy^
    _ = dt^


# ---------------------------------------------------------------- the dtypes (lane w653)


def _dtype_name(code: Int) -> String:
    """numpy's name of a MEMBER dtype code (the refusals' words). Once per refusal."""
    if code == MEMBER_F32:
        return "float32"
    if code == MEMBER_F64:
        return "float64"
    if code == MEMBER_F16:
        return "float16"
    if code == MEMBER_BOOL:
        return "bool"
    if code == MEMBER_I8:
        return "int8"
    if code == MEMBER_I16:
        return "int16"
    if code == MEMBER_I32:
        return "int32"
    if code == MEMBER_I64:
        return "int64"
    if code == MEMBER_U8:
        return "uint8"
    if code == MEMBER_U16:
        return "uint16"
    if code == MEMBER_U32:
        return "uint32"
    if code == MEMBER_U64:
        return "uint64"
    return "code " + String(code)


def _cast_kind(code: Int) -> Int:
    """core/cast_in.mojo's kind of a served input dtype; -1 for one not served (a complex or text array: the schema
    lists the dtypes taken, so the core refuses those before the call)."""
    if code == MEMBER_F32 or code == MEMBER_F64 or code == MEMBER_F16:
        return CAST_KIND_FLOAT
    if code == MEMBER_BOOL:
        return CAST_KIND_BOOL
    if code == MEMBER_I8 or code == MEMBER_I16 or code == MEMBER_I32 or code == MEMBER_I64:
        return CAST_KIND_SIGNED
    if code == MEMBER_U8 or code == MEMBER_U16 or code == MEMBER_U32 or code == MEMBER_U64:
        return CAST_KIND_UNSIGNED
    return -1


def _out_dtype(name: String, in_code: Int, dtype_word: Int) raises -> Int:
    """The result dtype (THE DTYPES, module note): numpy's for dtype=None, else the dtype asked for; a floating input
    with an integer dtype is refused. Once per call."""
    var kind = _cast_kind(in_code)
    if kind < 0:
        raise Error("TypeError: mojolearn." + name + ": an array of dtype " + _dtype_name(in_code)
            + " is not served; pass a real or bool array")
    if dtype_word == 0:
        if in_code == MEMBER_F32 or in_code == MEMBER_F16:
            return MEMBER_F32
        if in_code == MEMBER_F64:
            return MEMBER_F64
        if kind == CAST_KIND_UNSIGNED:
            return MEMBER_U64
        return MEMBER_I64  # bool and the signed integers: numpy's platform integer
    var out = dtype_word - 1
    var out_kind = _cast_kind(out)
    if out_kind < 0 or out == MEMBER_F16 or out == MEMBER_BOOL:
        raise Error("TypeError: mojolearn." + name + ": dtype code " + String(dtype_word) + " is not served")
    if kind == CAST_KIND_FLOAT and out_kind != CAST_KIND_FLOAT:
        raise Error("TypeError: mojolearn." + name + ": a " + _dtype_name(in_code) + " array is not converted to the "
            + "integer dtype " + _dtype_name(out) + " here (numpy truncates each value and leaves NaN and infinity to "
            + "the platform); convert it first, for example a.astype('" + _dtype_name(out) + "')")
    return out


def _scan_kind(out_code: Int) -> Int:
    if out_code == MEMBER_F32:
        return SCAN_KIND_F32
    if out_code == MEMBER_F64:
        return SCAN_KIND_F64
    return SCAN_KIND_INT


@always_inline
def _f64_word(raw: UInt64, kind: Int, size: Int) -> UInt64:
    """The float64 bits of one input item (numpy's cast to float64): a float widened exactly, an integer rounded to
    nearest (core/soft_f64.mojo's SoftFloat conversions, the words a hardware conversion gives), a bool 0 or 1."""
    if kind == CAST_KIND_FLOAT:
        return cast_w64_bits(raw, kind, size)
    if kind == CAST_KIND_BOOL:
        return SF64_ONE if raw != 0 else SF64_ZERO
    if kind == CAST_KIND_SIGNED:
        return sf64_from_i64(Int(cast_w64_bits(raw, kind, size).cast[DType.int64]()))
    return sf64_from_u64(raw)


def _admit[K: Int, SIZE: Int](src: Int, dst: Int, count: Int, kind: Int):
    """The `count` items of SIZE bytes at `src` as the accumulator's words at `dst` (numpy's cast of the input to the
    accumulator's dtype, THE DTYPES), the items split over the host's cores: float32 words (core/cast_in.mojo
    `cast_f32_bits`: float16 exact, float64 and integers rounded to nearest), float64 words (`_f64_word`), or 64-bit
    integer words (`cast_w64_bits`: signed sign-extended, unsigned zero-extended, bool 0 / 1)."""
    if count <= 0:
        return

    def task(t: Int) {imm src, imm dst, imm kind}:
        var raw = UInt64(0)
        comptime if SIZE == 1:
            raw = UInt64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(t))
        elif SIZE == 2:
            raw = UInt64(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(t))
        elif SIZE == 4:
            raw = UInt64(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(t))
        else:
            raw = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(t)
        comptime if K == SCAN_KIND_F32:
            MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_store(
                t, cast_f32_bits(raw, kind, SIZE))
        elif K == SCAN_KIND_F64:
            MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_store(t, _f64_word(raw, kind, SIZE))
        else:
            MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_store(
                t, cast_w64_bits(raw, kind, SIZE))

    host_parallelize(task, count, count * SIZE)


def _admit_any[K: Int](src: Int, in_code: Int, dst: Int, count: Int):
    """`_admit` at the input's item size (one compare chain per call)."""
    var size = fn_item_bytes(in_code)
    var kind = _cast_kind(in_code)
    if size == 1:
        _admit[K, 1](src, dst, count, kind)
    elif size == 2:
        _admit[K, 2](src, dst, count, kind)
    elif size == 4:
        _admit[K, 4](src, dst, count, kind)
    else:
        _admit[K, 8](src, dst, count, kind)


def _narrow[SIZE: Int](src: Int, dst: Int, count: Int):
    """The low SIZE bytes of each of `count` 64-bit integer words at `src` into `count` items at `dst` (a narrower
    integer result: the sum modulo 2**(8 SIZE)), the items split over the host's cores."""
    if count <= 0:
        return

    def task(t: Int) {imm src, imm dst}:
        var w = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(t)
        comptime if SIZE == 1:
            MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_store(t, UInt8(w & 0xFF))
        elif SIZE == 2:
            MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_store(t, UInt16(w & 0xFFFF))
        else:
            MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst).unsafe_store(t, UInt32(w & 0xFFFFFFFF))

    host_parallelize(task, count, count * SIZE)


def _in_place(scan_kind: Int, in_code: Int) -> Bool:
    """True when the input's own words are the accumulator's (no conversion pass): float32 for a float32 sum, float64
    for a float64 one, int64 / uint64 for an integer one (their bits are the 64-bit words)."""
    if scan_kind == SCAN_KIND_F32:
        return in_code == MEMBER_F32
    if scan_kind == SCAN_KIND_F64:
        return in_code == MEMBER_F64
    return in_code == MEMBER_I64 or in_code == MEMBER_U64


def _run_kind[D: DType, K: Int, DEVICE: Bool](op: Int, x: Int, in_code: Int, y: Int, out_code: Int, n: Int, outer: Int,
                                              line: Int, inner: Int) raises:
    """One call in word kind K: the input converted once when its words are not the accumulator's, the scan or
    product on the column, and a narrower integer result's low bytes kept."""
    var src = x
    var held = List[Scalar[D]]()
    if not _in_place(K, in_code):
        held = List[Scalar[D]](unsafe_uninit_length=n)
        _admit_any[K](x, in_code, Int(held.unsafe_ptr()), n)
        src = Int(held.unsafe_ptr())
    var out_size = fn_item_bytes(out_code)
    var dst = y
    var wide = List[Scalar[D]]()
    if K == SCAN_KIND_INT and out_size < 8:
        wide = List[Scalar[D]](unsafe_uninit_length=n)
        dst = Int(wide.unsafe_ptr())
    comptime if DEVICE:
        _run_device[D, K](op, src, dst, outer, line, inner)
    else:
        _run_host[D, K](op, src, dst, outer, line, inner)
    if dst != y:
        if out_size == 1:
            _narrow[1](dst, y, n)
        elif out_size == 2:
            _narrow[2](dst, y, n)
        else:
            _narrow[4](dst, y, n)
    _ = len(held)  # read by the column above
    _ = len(wide)  # read by the narrowing above


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr, result: Int) raises:
    var name = String("cumsum") if op == CUM_OP_SUM else String("cumprod")
    var xa = fn_array(a, q, _A_X, _Q_X_RANK, _Q_X_DTYPE)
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
    var in_code = xa.dtype
    var out_code = _out_dtype(name, in_code, fn_word_int(q, _Q_DTYPE))
    var kind = _scan_kind(out_code)
    var names: List[String] = [String("result")]
    var dtypes: List[Int] = [out_code]
    var fields = FnResult(names^, dtypes^)
    var y = fields.alloc(0, shape)
    if n > 0:
        if a[_A_X] == 0:
            raise Error("RuntimeError: mojolearn." + name + ": the array is not lent")
        if kind == SCAN_KIND_F32:
            _run_kind[DType.float32, SCAN_KIND_F32, DEVICE](op, a[_A_X], in_code, y, out_code, n, outer, line, inner)
        elif kind == SCAN_KIND_F64:
            _run_kind[DType.uint64, SCAN_KIND_F64, DEVICE](op, a[_A_X], in_code, y, out_code, n, outer, line, inner)
        else:
            _run_kind[DType.uint64, SCAN_KIND_INT, DEVICE](op, a[_A_X], in_code, y, out_code, n, outer, line, inner)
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
