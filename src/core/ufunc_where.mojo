# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NUMPY'S `where` OF A UFUNC (lane w844, 2026-12-24), one body for mojolearn.special's three tables on both columns
(core/special_fn_entry.mojo, core/special_elem_entry.mojo, core/special_tails_entry.mojo): the function's elements are computed
as without it, then landed where the mask is true. Where it is false an element of a given `out` is left as it was, and one
of a new result is 0 (NumPy leaves it unset: its value there is whatever the memory held).

NumPy broadcasts the mask with the operands: the landing's shape is the broadcast of the result's shape and the mask's, and an
element of either is found as a tail table's operand is (the same index, one element, or an axis by axis decomposition).

THE PLAN (`where_plan`; WHERE_PLAN_WORDS int64 words): 0 the element count, 1 the rank, 2 .. 9 the extents, 10 the 32-bit words
of an element, 11 whether the caller's array is kept where the mask is false, 12 / 21 the mode and the eight strides of the
result, 13 .., 22 .. likewise of the mask, 30 the result's element count, 31 the mask's.

CARE: a call without `where` pays one compare. With it: one pass over the elements on the call's column. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from core.device_lent import device_view
from core.device_write import land_words, on_device
from core.fn_entry_kit import fn_lent
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.session_queue import SPECIAL_TABLES_CTX_SLOT
from core.lent_operand import operand_up
from core.neural_context import process_ctx
from core.member_dtypes import MEMBER_BOOL, MEMBER_F64
from core.words_up import _bytes_up

comptime WHERE_PLAN_WORDS = 32
comptime _W_COUNT = 0
comptime _W_RANK = 1
comptime _W_EXTENTS = 2
comptime _W_ITEM = 10
comptime _W_KEEP = 11
#: an operand's block: its mode, then its strides
comptime _W_SOURCE = 12
comptime _W_MASK = 21
comptime _W_SOURCE_COUNT = 30
comptime _W_MASK_COUNT = 31
comptime _SAME = 0
comptime _ONE = 1
comptime _GENERAL = 2

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535

comptime WherePlanP = MutPointer[Int64, MutAnyOrigin]
comptime WhereWordP = MutPointer[UInt32, MutAnyOrigin]
comptime WhereByteP = MutPointer[UInt8, MutAnyOrigin]


@always_inline
def _where_offset(t: Int, plan: WherePlanP, base: Int) -> Int:
    """The element of the operand whose block starts at `base`, read for element t."""
    var mode = Int(plan[unsafe_offset=base])
    if mode == _SAME:
        return t
    if mode == _ONE:
        return 0
    var rest = t
    var at = 0
    var axis = Int(plan[unsafe_offset=_W_RANK]) - 1
    while axis >= 0:  # small-loop(the result's axes: at most 8)
        var extent = Int(plan[unsafe_offset=_W_EXTENTS + axis])
        at += (rest % extent) * Int(plan[unsafe_offset=base + 1 + axis])
        rest = rest // extent
        axis -= 1
    return at


@always_inline
def where_element(t: Int, plan: WherePlanP, src: WhereWordP, mask: WhereByteP, dst: WhereWordP):
    """Element t landed (module note): the host's loop and the kernel both call this."""
    var item = Int(plan[unsafe_offset=_W_ITEM])
    if mask[unsafe_offset=_where_offset(t, plan, _W_MASK)] != 0:
        var at = _where_offset(t, plan, _W_SOURCE)
        for w in range(item):  # small-loop(an element's words: at most 4)
            dst[unsafe_offset=t * item + w] = src[unsafe_offset=at * item + w]
    elif plan[unsafe_offset=_W_KEEP] == 0:
        for w in range(item):  # small-loop(an element's words: at most 4)
            dst[unsafe_offset=t * item + w] = 0


def k_ufunc_where(plan: WherePlanP, src: WhereWordP, mask: WhereByteP, dst: WhereWordP, n: Int64):
    """One element a thread, grid-stride."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while t < Int(n):
        where_element(t, plan, src, mask, dst)
        t += stride


def _put_block(mut plan: List[Int64], base: Int, count_at: Int, dims: List[Int], shape: List[Int]):
    var count = 1
    for d in range(len(dims)):  # small-loop(the operand's axes: at most 8)
        count *= dims[d]
    plan[count_at] = Int64(count)
    var lead = len(shape) - len(dims)
    var same = lead == 0
    if same:
        for d in range(len(dims)):  # small-loop(the axes)
            same = same and dims[d] == shape[d]
    if same:
        plan[base] = Int64(_SAME)
        return
    if count == 1:
        plan[base] = Int64(_ONE)
        return
    plan[base] = Int64(_GENERAL)
    var stride = 1
    for back in range(len(dims)):  # small-loop(the axes, last first: row-major strides)
        var d = len(dims) - 1 - back
        plan[base + 1 + lead + d] = Int64(0 if dims[d] == 1 else stride)
        stride *= dims[d]


def where_plan(dims: List[Int], mask: List[Int], shape: List[Int], item_bytes: Int, keep: Bool) -> List[Int64]:
    """The plan of a result of `dims` and a mask of `mask` landed in `shape`, their broadcast (at most 8 axes); `keep`: into a
    caller's array."""
    var plan = List[Int64](length=WHERE_PLAN_WORDS, fill=Int64(0))
    var count = 1
    for d in range(len(shape)):  # small-loop(the axes)
        count *= shape[d]
        plan[_W_EXTENTS + d] = Int64(shape[d])
    plan[_W_COUNT] = Int64(count)
    plan[_W_RANK] = Int64(len(shape))
    plan[_W_ITEM] = Int64(item_bytes // 4)
    plan[_W_KEEP] = Int64(1 if keep else 0)
    _put_block(plan, _W_SOURCE, _W_SOURCE_COUNT, dims, shape)
    _put_block(plan, _W_MASK, _W_MASK_COUNT, mask, shape)
    return plan^


def where_bits(address: Int, dtype: Int, rank: Int, mut one: List[UInt8]) raises -> Int:
    """The address of the mask's bytes: the caller's boolean array, or `one`, its single byte written here, for a mask that is
    not given (address 0: true) and for Python's True or False, which reaches the entry as a float64 number."""
    if address != 0 and dtype == MEMBER_BOOL:
        return address
    one = List[UInt8](length=1, fill=UInt8(1))
    if address != 0:
        if rank != 0 or dtype != MEMBER_F64:
            raise Error("TypeError: Cannot cast array data to dtype('bool') according to the rule 'safe': where is a boolean "
                + "array, got dtype code " + String(dtype))
        if fn_lent[DType.float64](address, 1)[0] == 0.0:
            one[0] = UInt8(0)
    return Int(one.unsafe_ptr())


def where_run[DEVICE: Bool](plan_at: Int, src: Int, mask: Int, dst: Int, dst_word: Int, src_there: Bool) raises:
    """The elements of the plan at `plan_at` landed at `dst` (device memory when `dst_word` says so, on a GPU column only):
    host cores in chunks, or one launch, the operands uploaded once and the landing brought back once. `src_there`: the result
    at `src` lies on the device already, the answer of a call with a lent operand (core/lent_operand.mojo), and is read there."""
    var plan = fn_lent[DType.int64](plan_at, WHERE_PLAN_WORDS)
    var n = Int(plan[_W_COUNT])
    if n <= 0:
        return
    var item = 4 * Int(plan[_W_ITEM])
    var nbytes = n * item
    var src_bytes = Int(plan[_W_SOURCE_COUNT]) * item
    var mask_bytes = Int(plan[_W_MASK_COUNT])
    comptime if DEVICE:
        var lent = 1 if src_there else 0
        var ctx = process_ctx[SPECIAL_TABLES_CTX_SLOT]()  # (the session's queue: core/session_queue.mojo)
        var plan_up = _bytes_up(ctx, plan_at, WHERE_PLAN_WORDS * 8)
        var src_up = operand_up(ctx, src, src_bytes, lent, 0)
        var mask_up = _bytes_up(ctx, mask, mask_bytes)
        var landed = ctx.enqueue_create_buffer[DType.uint8](((nbytes + 7) // 8) * 8)
        var view = landed.create_sub_buffer[DType.uint8](0, nbytes)
        if plan[_W_KEEP] != 0:  # what the caller's array holds
            if on_device(dst_word):
                var theirs = device_view[DType.uint8](ctx, dst, nbytes)
                ctx.enqueue_copy(dst_buf=view, src_buf=theirs)
                _ = theirs^
            else:
                ctx.enqueue_copy(dst_buf=view, src_ptr=WhereByteP(unsafe_from_address=dst))
        ctx.enqueue_function[k_ufunc_where](
            plan_up.unsafe_ptr().unsafe_bitcast[Int64](), src_up.unsafe_ptr().unsafe_bitcast[UInt32](), mask_up.unsafe_ptr(),
            landed.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n),
            grid_dim=max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB)), block_dim=_TPB,
        )
        land_words[DType.uint8](ctx, view, dst, nbytes, dst_word)
        ctx.synchronize()
        # the buffers the launch and the copies read, named past the wait (AGENTS.md part 6)
        _ = view^
        _ = landed^
        _ = mask_up^
        _ = src_up^
        _ = plan_up^
    else:
        var words = WherePlanP(unsafe_from_address=plan_at)
        var source = WhereWordP(unsafe_from_address=src)
        var bits = WhereByteP(unsafe_from_address=mask)
        var into = WhereWordP(unsafe_from_address=dst)
        var units = max(host_predict_task_count_work(n, n), 1)
        var chunk = host_predict_chunk(n, units)

        def task(unit: Int) {imm words, imm source, imm bits, imm into, imm chunk, imm n}:
            for t in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's elements
                where_element(t, words, source, bits, into)

        host_parallelize(task, units)
