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
floating input with an integer dtype is truncated toward zero, as numpy's cast does (lane w653a; `_f64_trunc_int`:
in the result type's range numpy's value; outside it, NaN and infinity included, numpy's answer is the platform's and
this one is stated there). Integer sums and products are exact modulo 2**64, so they equal numpy's in any order and
agree on every column trivially.

THE OPERATIONS: 0 cumsum, 1 cumprod.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (CUM_FN_ADDRESSES): 0 a (as given, in its own dtype: the schema lists the dtypes taken), 1 out (0: None)
  ints (CUM_FN_INTS): 0 a's rank, 1 .. 8 its extents, 9 axis given (the schema's none_flag_word: 0 for None), 10 axis,
    11 dtype (0 None, else the MEMBER dtype code + 1: 1 float32, 2 float64, 3 int32, 4 int64, 5 uint8, 10 uint32,
    11 int8, 18 int16, 19 uint16, 20 uint64), 12 a's MEMBER dtype code (the schema's dtype_pack), 13 out's rank, 14 .. 21 its
    extents, 22 its MEMBER dtype code
  floats (CUM_FN_FLOATS): none read
THE RESULT: a RESULT this entry mints (core/fn_entry_kit.mojo FnResult), one field "result" of the result dtype above:
a's shape along an axis, the flattened (n,) for axis None (a scalar gives (1,)). With out the answer is written there and no
RESULT is minted: out has that shape, and with dtype None its dtype names the accumulator, as numpy's accumulate takes it.

CARE: once per call: the plan (a few words and compares), the conversion of an input not already in the accumulator's
words (`_acc_word`: on the host column one pass over the host's cores, `_admit`; on a GPU the caller's items uploaded
as they are and converted by one launch, `_admit_device`, never widened on the host; a float32 input to a float32 sum,
a float64 one to a float64 sum and an int64 / uint64 one to an integer sum are read in place, as the float32 path
always was), one upload of a and one download of the answer on a GPU, the launches (cumsum: one per scan level, at
most 2 log64(L) + 1; cumprod: ceil(log2 L)), each item one thread or one host item, split over the host's cores on the
CPU column (core/host_parallel.mojo), and for a narrower integer result one pass keeping the low bytes (`_low`: a host
pass, `_narrow`, or one launch before the download on a GPU, `_narrow_device`, which then downloads the narrow
items). The float32 path does exactly the work it did. No state: the device context is the process's one context of
this module's slot (core/neural_context.mojo `process_ctx`).
"""
from std.math import ceildiv
from std.memory import unsafe_memcpy, bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import LentAnswers, answer_land, answer_words, lent_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.neural_context import process_ctx
from core.session_queue import ARRAY_CUM_CTX_SLOT
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnResult, fn_array, fn_item_bytes, fn_cast_kind, FnIntPtr
from core.fn_words import fn_given, fn_word_int
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_F16, MEMBER_BOOL,
    MEMBER_I16, MEMBER_U16, MEMBER_U64, member_dtype_name,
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
comptime CUM_FN_ADDRESSES = 2  # 1: out
comptime CUM_FN_INTS = 23  # 12 a's dtype code (dtype_pack); 13 out's rank, 14 .. 21 its extents, 22 its dtype code
comptime CUM_FN_FLOATS = 1

comptime CUM_OP_SUM = 0
comptime CUM_OP_PROD = 1

comptime _A_X = 0
comptime _A_OUT = 1
comptime _Q_X_RANK = 0
comptime _Q_AXIS_GIVEN = 9
comptime _Q_AXIS = 10
comptime _Q_DTYPE = 11
comptime _Q_X_DTYPE = 12
comptime _Q_OUT_RANK = 13
comptime _Q_OUT_DTYPE = 22

#: the stages of a launch (one item each)
comptime _ST_TOTALS = 0
comptime _ST_FINAL = 1
comptime _ST_PROD = 2

#: Threads per block of every launch here (one thread per item, no shared memory: a hardware choice).
comptime CUM_TPB = 256

#: This module's ONE process-lifetime DeviceContext (core/neural_context.mojo): a context per call exhausts Metal
#: command queues.
comptime CUM_CTX_SLOT = ARRAY_CUM_CTX_SLOT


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
    var scanned = scratch.unsafe_offset(level)
    var deeper = scratch.unsafe_offset(2 * level)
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
    var scanned = scratch.unsafe_offset(level)
    var deeper = scratch.unsafe_offset(2 * level)
    _launch[D, K, _ST_TOTALS](ctx, level, src, totals, src, line, inner, 0, 0)
    _scan_device[D, K](ctx, totals, scanned, deeper, outer, nb, inner)
    _launch[D, K, _ST_FINAL](ctx, outer * line * inner, src, dst, scanned, line, inner, 1, 0)


def cum_admit_kernel[D: DType, K: Int, W: DType, SIZE: Int, KIND: Int](
        src: MutPointer[Scalar[W], MutUntrackedOrigin], dst: MutPointer[Scalar[D], MutUntrackedOrigin], count: Int64):
    """One thread per item: the caller's item (SIZE bytes, read as the unsigned word W) as the accumulator's word
    (`_acc_word`, the host's `_admit` statements; the input kind KIND fixed at compile time, so no kernel chooses a
    conversion by a run-time code: AGENTS.md part 6)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    dst.unsafe_store(t, _acc_word[D, K](src.unsafe_load(t).cast[DType.uint64](), KIND, SIZE))


def cum_narrow_kernel[W: DType](src: MutPointer[UInt64, MutUntrackedOrigin],
                                dst: MutPointer[Scalar[W], MutUntrackedOrigin], count: Int64):
    """One thread per item: a 64-bit integer word's low bytes as a W item (`_low`, the host's `_narrow`)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(count):
        return
    dst.unsafe_store(t, _low[W](src.unsafe_load(t)))


def _admit_device[D: DType, K: Int, W: DType, SIZE: Int, KIND: Int](
        ctx: DeviceContext, x: Int, dst: MutPointer[Scalar[D], MutUntrackedOrigin], n: Int, lent: Bool) raises:
    """The caller's n items uploaded as they are (SIZE bytes each: an int8 array moves one byte an item, never a
    widened 8-byte copy; `lent`: read where they lie on the device) and converted on the device into the accumulator's
    words at `dst`: one upload, one launch.
    Waits for both, so the uploaded items are freed past the launch that reads them. Only for an input whose words
    are not the accumulator's (`_in_place`)."""
    var raw = lent_words[W](ctx, x, n, lent)
    var pr = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))
    ctx.enqueue_function[cum_admit_kernel[D, K, W, SIZE, KIND]](
        pr, dst, Int64(n), grid_dim=ceildiv(n, CUM_TPB), block_dim=CUM_TPB,
    )
    ctx.synchronize()
    _ = raw^  # read by the launch above: named past the wait


def _admit_device_any[D: DType, K: Int](ctx: DeviceContext, x: Int, in_code: Int,
                                        dst: MutPointer[Scalar[D], MutUntrackedOrigin], n: Int, lent: Bool) raises:
    """`_admit_device` at the input's item size and kind (one compare chain per call; the dtypes the schema lists)."""
    if in_code == MEMBER_F32:
        _admit_device[D, K, DType.uint32, 4, CAST_KIND_FLOAT](ctx, x, dst, n, lent)
    elif in_code == MEMBER_F64:
        _admit_device[D, K, DType.uint64, 8, CAST_KIND_FLOAT](ctx, x, dst, n, lent)
    elif in_code == MEMBER_F16:
        _admit_device[D, K, DType.uint16, 2, CAST_KIND_FLOAT](ctx, x, dst, n, lent)
    elif in_code == MEMBER_BOOL:
        _admit_device[D, K, DType.uint8, 1, CAST_KIND_BOOL](ctx, x, dst, n, lent)
    elif in_code == MEMBER_I8:
        _admit_device[D, K, DType.uint8, 1, CAST_KIND_SIGNED](ctx, x, dst, n, lent)
    elif in_code == MEMBER_I16:
        _admit_device[D, K, DType.uint16, 2, CAST_KIND_SIGNED](ctx, x, dst, n, lent)
    elif in_code == MEMBER_I32:
        _admit_device[D, K, DType.uint32, 4, CAST_KIND_SIGNED](ctx, x, dst, n, lent)
    elif in_code == MEMBER_I64:
        _admit_device[D, K, DType.uint64, 8, CAST_KIND_SIGNED](ctx, x, dst, n, lent)
    elif in_code == MEMBER_U8:
        _admit_device[D, K, DType.uint8, 1, CAST_KIND_UNSIGNED](ctx, x, dst, n, lent)
    elif in_code == MEMBER_U16:
        _admit_device[D, K, DType.uint16, 2, CAST_KIND_UNSIGNED](ctx, x, dst, n, lent)
    elif in_code == MEMBER_U32:
        _admit_device[D, K, DType.uint32, 4, CAST_KIND_UNSIGNED](ctx, x, dst, n, lent)
    else:
        _admit_device[D, K, DType.uint64, 8, CAST_KIND_UNSIGNED](ctx, x, dst, n, lent)


def _narrow_device[W: DType](ctx: DeviceContext, src: MutPointer[UInt64, MutUntrackedOrigin], y: Int, n: Int,
                             stays: Bool, out_code: Int) raises:
    """A narrower integer result on the device: one launch keeping each word's low bytes into a W buffer, one download
    of that buffer into the result (n items of W: the download moves the result's own bytes), one wait; `stays`: `y` is
    the result's device memory, which the launch writes."""
    var dn = answer_words[W](ctx, y, n, stays)
    var pn = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=Int(dn.unsafe_ptr()))
    ctx.enqueue_function[cum_narrow_kernel[W]](src, pn, Int64(n), grid_dim=ceildiv(n, CUM_TPB), block_dim=CUM_TPB)
    answer_land(ctx, dn, y, n, stays, out_code)
    ctx.synchronize()
    _ = dn^  # read by the launch and the download above: named past the wait


def _run_device[D: DType, K: Int](op: Int, x: Int, in_code: Int, y: Int, out_code: Int, outer: Int, line: Int,
                                  inner: Int, lent: Bool, stays: Bool) raises:
    """The call on this library's GPU: one upload of a (its own items: converted to the accumulator's words on the
    device when they are not those words already), the launches, one download of the answer (a narrower integer
    result's low bytes kept on the device first), one synchronize. Nothing runs on the host between the upload and
    the download. `lent` (lane w891): a is read where it lies on the device, and with `stays` `y` is the
    result's device memory."""
    var n = outer * line * inner
    var ctx = process_ctx[CUM_CTX_SLOT]()
    var in_place = _in_place(K, in_code)
    var da = lent_words[D](ctx, x if in_place else 0, n, lent and in_place)
    var pa = _wp[D](Int(da.unsafe_ptr()))
    if not in_place:
        _admit_device_any[D, K](ctx, x, in_code, pa, n, lent)
    var out_size = fn_item_bytes(out_code)
    var narrow = K == SCAN_KIND_INT and out_size < 8
    var dy = answer_words[D](ctx, y, n, stays and not narrow)
    var words = _scan_words(outer, line, inner) if op == CUM_OP_SUM else n
    var dt = ctx.enqueue_create_buffer[D](max(words, 1))
    # every pointer an untracked word (sequence/ops.mojo's form): the scratch levels are views of one buffer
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
    if narrow:
        # a narrower integer dtype= (lane w653a): the low bytes kept on the device, the W buffer downloaded
        var answer = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(pa) if copy_input else Int(py))
        if out_size == 1:
            _narrow_device[DType.uint8](ctx, answer, y, n, stays, out_code)
        elif out_size == 2:
            _narrow_device[DType.uint16](ctx, answer, y, n, stays, out_code)
        else:
            _narrow_device[DType.uint32](ctx, answer, y, n, stays, out_code)
    elif copy_input:
        if stays:
            ctx.enqueue_copy(dst_buf=dy, src_buf=da)
        answer_land(ctx, da, y, n, stays, out_code)
    else:
        answer_land(ctx, dy, y, n, stays, out_code)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = da^
    _ = dy^
    _ = dt^


# ---------------------------------------------------------------- the dtypes (lane w653)


def _cast_kind(code: Int) -> Int:
    """core/cast_in.mojo's kind of a served input dtype (core/fn_entry_kit.mojo `fn_cast_kind`, the one table); -1 for
    one not served (a complex or text array: the schema lists the dtypes taken, so the core refuses those before the
    call)."""
    if (code == MEMBER_F32 or code == MEMBER_F64 or code == MEMBER_F16 or code == MEMBER_BOOL or code == MEMBER_I8
            or code == MEMBER_I16 or code == MEMBER_I32 or code == MEMBER_I64 or code == MEMBER_U8
            or code == MEMBER_U16 or code == MEMBER_U32 or code == MEMBER_U64):
        return fn_cast_kind(code)
    return -1


def _out_dtype(name: String, in_code: Int, dtype_word: Int) raises -> Int:
    """The result dtype (THE DTYPES, module note): numpy's for dtype=None, else the dtype asked for (a floating input
    with an integer dtype is truncated, `_f64_trunc_int`). Once per call."""
    var kind = _cast_kind(in_code)
    if kind < 0:
        raise Error("TypeError: mojolearn." + name + ": an array of dtype " + member_dtype_name(in_code)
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
    if _cast_kind(out) < 0 or out == MEMBER_F16 or out == MEMBER_BOOL:
        raise Error("TypeError: mojolearn." + name + ": dtype code " + String(dtype_word) + " is not served")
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


@always_inline
def _f64_trunc_int(w: UInt64) -> UInt64:
    """The 64-bit integer word of the float64 `w` truncated toward zero (numpy's cast of a float to an integer dtype,
    C's conversion: 2.7 -> 2, -3.9 -> -3, -0.5 -> 0), by shifts only, the same on every column. In range of the result
    type this is numpy's value. Out of range numpy's answer is the platform's (it warns "invalid value encountered in
    cast"): here a value in [2**63, 2**64) is its exact unsigned word, and NaN, an infinity and anything else outside
    [-2**63, 2**64) is -2**63 (0x8000000000000000, x86-64's answer for int64), a narrower result its low bytes."""
    var p = Int((w >> 52) & UInt64(0x7FF)) - 1023
    if p >= 64:
        return UInt64(0x8000000000000000)  # NaN, an infinity (p 1024), or |x| >= 2**64
    if p < 0:
        return UInt64(0)  # |x| < 1 (zero and the subnormals included)
    var m = (w & UInt64(0xFFFFFFFFFFFFF)) | (UInt64(1) << 52)
    var mag = m
    if p >= 52:
        mag = m << UInt64(p - 52)
    else:
        mag = m >> UInt64(52 - p)
    if (w >> 63) != 0:
        if p == 63:
            return UInt64(0x8000000000000000)  # -2**63 itself, or below the int64 range
        return ~mag + UInt64(1)
    return mag


@always_inline
def _acc_word[D: DType, K: Int](raw: UInt64, kind: Int, size: Int) -> Scalar[D]:
    """One input item (`raw`, its `size` bytes zero-extended; `kind` core/cast_in.mojo's) as the accumulator's word
    (numpy's cast of the input to the accumulator's dtype, THE DTYPES): float32 (core/cast_in.mojo `cast_f32_bits`:
    float16 exact, float64 and integers rounded to nearest), float64 (`_f64_word`), or a 64-bit integer
    (`cast_w64_bits`: signed sign-extended, unsigned zero-extended, bool 0 / 1; a float truncated, `_f64_trunc_int`).
    THE ONE BODY of the conversion: the host's `_admit` items and the device's `cum_admit_kernel` threads call it
    (where the kernel's kind and size are compile-time constants, its branches fold away)."""
    comptime if K == SCAN_KIND_F32:
        return rebind[Scalar[D]](bitcast[DType.float32](cast_f32_bits(raw, kind, size)))
    elif K == SCAN_KIND_F64:
        return rebind[Scalar[D]](_f64_word(raw, kind, size))
    else:
        var w = cast_w64_bits(raw, kind, size)
        if kind == CAST_KIND_FLOAT:
            w = _f64_trunc_int(w)  # float16 / float32 widened exactly first, so one truncation serves all three
        return rebind[Scalar[D]](w)


@always_inline
def _low[W: DType](w: UInt64) -> Scalar[W]:
    """A 64-bit integer word's low bytes as a W item (an integer cast narrows by truncation). A narrower integer
    dtype= is accumulated in the 64-bit words and narrowed once here: two's-complement addition and multiplication
    commute with truncation (the sum or product modulo 2**64, taken modulo 2**k, is the sum or product of the values
    modulo 2**k), so this equals numpy's accumulation in the narrow type itself, step by step, wrap included (int8
    [100, 100, -128] with dtype='int8': 100, -56, 72 both ways). THE ONE BODY of `_narrow` and `cum_narrow_kernel`."""
    return w.cast[W]()


def _admit[D: DType, K: Int, W: DType, SIZE: Int](src: Int, dst: Int, count: Int, kind: Int):
    """The `count` items of SIZE bytes at `src` (read as the unsigned word W) as the accumulator's words at `dst`
    (`_acc_word`), the items split over the host's cores. The host column only (a GPU call converts on the device,
    `_admit_device`)."""
    if count <= 0:
        return

    def task(t: Int) {imm src, imm dst, imm kind}:
        var raw = MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(t).cast[DType.uint64]()
        _wp[D](dst).unsafe_store(t, _acc_word[D, K](raw, kind, SIZE))

    host_parallelize(task, count, count * SIZE)


def _admit_any[D: DType, K: Int](src: Int, in_code: Int, dst: Int, count: Int):
    """`_admit` at the input's item size (one compare chain per call)."""
    var size = fn_item_bytes(in_code)
    var kind = _cast_kind(in_code)
    if size == 1:
        _admit[D, K, DType.uint8, 1](src, dst, count, kind)
    elif size == 2:
        _admit[D, K, DType.uint16, 2](src, dst, count, kind)
    elif size == 4:
        _admit[D, K, DType.uint32, 4](src, dst, count, kind)
    else:
        _admit[D, K, DType.uint64, 8](src, dst, count, kind)


def _narrow[W: DType](src: Int, dst: Int, count: Int):
    """The low bytes (`_low`) of each of `count` 64-bit integer words at `src` into `count` W items at `dst`, the items
    split over the host's cores. The host column only (a GPU call narrows on the device, `_narrow_device`)."""
    if count <= 0:
        return

    def task(t: Int) {imm src, imm dst}:
        var w = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src).unsafe_load(t)
        MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=dst).unsafe_store(t, _low[W](w))

    host_parallelize(task, count, count * 8)


def _in_place(scan_kind: Int, in_code: Int) -> Bool:
    """True when the input's own words are the accumulator's (no conversion pass): float32 for a float32 sum, float64
    for a float64 one, int64 / uint64 for an integer one (their bits are the 64-bit words)."""
    if scan_kind == SCAN_KIND_F32:
        return in_code == MEMBER_F32
    if scan_kind == SCAN_KIND_F64:
        return in_code == MEMBER_F64
    return in_code == MEMBER_I64 or in_code == MEMBER_U64


def _run_kind[D: DType, K: Int, DEVICE: Bool](op: Int, x: Int, in_code: Int, y: Int, out_code: Int, n: Int, outer: Int,
                                              line: Int, inner: Int, lent: Bool, stays: Bool) raises:
    """One call in word kind K: the input converted once when its words are not the accumulator's, the scan or
    product on the column, and a narrower integer result's low bytes kept. On a GPU (DEVICE) both the conversion and
    the narrowing run on the device inside `_run_device` (AGENTS.md "The GPU path": no host pass over the elements
    between the upload and the download); on the host column they are one pass each over the host's cores."""
    comptime if DEVICE:
        _run_device[D, K](op, x, in_code, y, out_code, outer, line, inner, lent, stays)
    else:
        _run_host_kind[D, K](op, x, in_code, y, out_code, n, outer, line, inner)


def _run_host_kind[D: DType, K: Int](op: Int, x: Int, in_code: Int, y: Int, out_code: Int, n: Int, outer: Int,
                                     line: Int, inner: Int):
    """`_run_kind` on the host column: `_admit` (only for an input not in the accumulator's words), the scan or
    product, `_narrow` (only for a narrower integer result)."""
    var src = x
    var held = List[Scalar[D]]()
    if not _in_place(K, in_code):
        held = List[Scalar[D]](unsafe_uninit_length=n)
        _admit_any[D, K](x, in_code, Int(held.unsafe_ptr()), n)
        src = Int(held.unsafe_ptr())
    var out_size = fn_item_bytes(out_code)
    var dst = y
    var wide = List[Scalar[D]]()
    if K == SCAN_KIND_INT and out_size < 8:
        wide = List[Scalar[D]](unsafe_uninit_length=n)
        dst = Int(wide.unsafe_ptr())
    _run_host[D, K](op, src, dst, outer, line, inner)
    if dst != y:
        if out_size == 1:
            _narrow[DType.uint8](dst, y, n)
        elif out_size == 2:
            _narrow[DType.uint16](dst, y, n)
        else:
            _narrow[DType.uint32](dst, y, n)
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
    var lent = on_device(xa.dtype)  # (lane w891: core/device_lent.mojo)
    var in_code = xa.dtype & ~DEVICE_ARRAY_BIT
    var asked = fn_word_int(q, _Q_DTYPE)
    var y = a[unsafe_offset=_A_OUT]
    var given = y != 0
    if given:
        var into = fn_array(a, q, _A_OUT, _Q_OUT_RANK, _Q_OUT_DTYPE)
        var same = len(into.dims) == len(shape)
        for k in range(min(len(into.dims), len(shape))):  # small-loop(the axes)
            same = same and into.dims[k] == shape[k]
        if not same:
            raise Error("ValueError: mojolearn." + name + ": out must have the shape of the result")
        if asked == 0:
            asked = into.dtype + 1
        elif asked != into.dtype + 1:
            raise Error("TypeError: mojolearn." + name + ": out holds " + member_dtype_name(into.dtype)
                + ", dtype asks for " + member_dtype_name(asked - 1) + ": give out the dtype asked for")
    var out_code = _out_dtype(name, in_code, asked)
    var kind = _scan_kind(out_code)
    var names = List[String]()
    var dtypes = List[Int]()
    if not given:
        names.append(String("result"))
        dtypes.append(out_code)
    var fields = FnResult(names^, dtypes^)
    var stays = lent and not given
    var kept = LentAnswers(stays)
    if not given:
        y = kept.alloc(fields, 0, shape)
    var x = a[unsafe_offset=_A_X]
    var own = List[UInt64]()
    if given and not DEVICE:
        # out over a: the scan reads a while it writes, so it reads a copy (a GPU call reads its upload)
        var bytes = n * fn_item_bytes(in_code)
        if x < y + n * fn_item_bytes(out_code) and y < x + bytes:
            own = List[UInt64](length=bytes // 8 + 1, fill=UInt64(0))
            unsafe_memcpy(dest=_wp[DType.uint8](Int(own.unsafe_ptr())), src=_wp[DType.uint8](x), count=bytes)
            x = Int(own.unsafe_ptr())
    if n > 0:
        if a[unsafe_offset=_A_X] == 0:
            raise Error("RuntimeError: mojolearn." + name + ": the array is not lent")
        if kind == SCAN_KIND_F32:
            _run_kind[DType.float32, SCAN_KIND_F32, DEVICE](op, x, in_code, y, out_code, n, outer, line, inner, lent, stays)
        elif kind == SCAN_KIND_F64:
            _run_kind[DType.uint64, SCAN_KIND_F64, DEVICE](op, x, in_code, y, out_code, n, outer, line, inner, lent, stays)
        else:
            _run_kind[DType.uint64, SCAN_KIND_INT, DEVICE](op, x, in_code, y, out_code, n, outer, line, inner, lent, stays)
    _ = len(own)  # read by the call above
    kept.give(fields)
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
