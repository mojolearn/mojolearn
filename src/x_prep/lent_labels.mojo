# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABELS OF A FUNCTION CALL LENT ON THE DEVICE, CODED THERE (lane w1282b): core/member_labels.mojo `member_labels_encode`
for float32 or int32 labels that lie in device memory. The coding is the library's one device encoder
(core/label_encode_device.mojo `device_unique_inverse_resident`), whose classes and codes are the host's bytes; what a class
may be is tested in the pass that widens the labels (x_prep/label_codes_device.mojo `label_words_kernel`). The labels never
come home: one status word and the k classes do, which the entry sizes its answer by.

Compiled by both columns' entries; the CPU column is lent nothing on a device. No state."""
from core.admitted_refusals import admitted_finite_wording
from core.device_lent import LentAnswers, device_answer_end, device_view, lent_words
from core.fn_entry_kit import FN_F64
from core.device_write import DEVICE_ARRAY_BIT
from core.device_zero import enqueue_fill
from core.label_encode import LABEL_KIND_F64, LABEL_KIND_I64
from core.label_encode_device import device_unique_inverse_resident
from core.label_storage_impl import LABELS_CONTINUOUS_WORDS
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MEMBER_LABELS_ANY_FINITE, MEMBER_LABELS_ANY_NUMBER, MemberLabels
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_prep.label_codes_device import (
    LABEL_WORDS_ANY_FINITE, LABEL_WORDS_CLASSES, LABEL_WORDS_INTEGERS, LABEL_WORDS_NUMBERS, label_words_kernel,
)
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from checks.numerics import ftz
from x_prep.common import canon, key

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def _thread() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _launch() -> Int:
    """The threads of the launch: past its largest grid (x_prep/pass_grid.mojo) a thread takes the unit a whole launch further on."""
    return Int(grid_dim.x) * Int(block_dim.x)


def label_column_kernel(src: _U32P, dst: _U32P, n: Int64, cols: Int32, k: Int32):
    """One row a thread: its label in column k of an n x cols matrix of 4-byte labels."""
    var i = _thread()
    while i < Int(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i * Int(cols) + Int(k)]
        i += _launch()


def lent_label_column(mut rooms: LentAnswers, address: Int, n: Int, cols: Int, k: Int) raises -> Int:
    """Column k of the n x cols labels lent at device `address`, contiguous, at a device address that `rooms` owns.
    Enqueued on the session's queue, which the encoder's launches after it use."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent labels on a device")
    else:
        var ctx = sequence_ctx()
        var at = rooms.room(n)
        var src = device_view[DType.uint32](ctx, address, n * cols)
        var dst = device_view[DType.uint32](ctx, at, n)
        ctx.enqueue_function[label_column_kernel](
            src.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), Int32(cols), Int32(k), grid_dim=_grid(n), block_dim=_TPB)
        _ = src^  # views: the session and `rooms` own the words
        _ = dst^
        return at


def codes_take_kernel(codes: _U32P, places: _I32P, dst: _U32P, count: Int64):
    """One position a thread: the code there."""
    var i = _thread()
    while i < Int(count):
        dst[unsafe_offset=i] = codes[unsafe_offset=Int(places[unsafe_offset=i])]
        i += _launch()


def lent_codes_at(mut rooms: LentAnswers, codes_at: Int, places: List[Int32], count: Int) raises -> Int:
    """The codes at the `count` host positions `places`, on the device, at an address that `rooms` owns. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent labels on a device")
    else:
        var at = rooms.room(count)
        if count < 1:
            return at
        var ctx = sequence_ctx()
        var from_ = lent_words[DType.int32](ctx, Int(places.unsafe_ptr()), count, False)
        # (as many codes as the largest place needs: the view's length is not read by the launch)
        var codes = device_view[DType.uint32](ctx, codes_at, 1)
        var dst = device_view[DType.uint32](ctx, at, count)
        ctx.enqueue_function[codes_take_kernel](
            codes.unsafe_ptr(), from_.unsafe_ptr(), dst.unsafe_ptr(), Int64(count), grid_dim=_grid(count), block_dim=_TPB)
        ctx.synchronize()
        _ = from_^
        _ = codes^
        _ = dst^
        return at


def lent_code_counts(codes_at: Int, n: Int, k: Int) raises -> List[Int]:
    """How many of the n int32 codes at device `codes_at` each of the k classes has, by the neighbors' one count (integer sums,
    order-free); the k counts home. Waits."""
    from neighbors.radius_vote_device import rn_code_counts_kernel
    var counts = List[Int](length=max(k, 1), fill=0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent labels on a device")
    else:
        var ctx = sequence_ctx()
        var codes = device_view[DType.int32](ctx, codes_at, n)
        var tally = ctx.enqueue_create_buffer[DType.int32](max(k, 1))
        enqueue_fill(ctx, tally, Int32(0))
        # (that kernel counts one row a thread: a thread for every row)
        ctx.enqueue_function[rn_code_counts_kernel](
            codes.unsafe_ptr(), Int32(n), Int32(k), tally.unsafe_ptr(), grid_dim=max(1, (n + _TPB - 1) // _TPB), block_dim=_TPB)
        var home = List[Int32](length=max(k, 1), fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=tally)
        ctx.synchronize()
        _ = codes^
        _ = tally^
        for c in range(k):  # small-loop(the classes)
            counts[c] = Int(home[c])
    return counts^


def table_rows_kernel(table: _U64P, codes: _I32P, dst: _U64P, count: Int64):
    """One element a thread: the float64 of its class."""
    var i = _thread()
    while i < Int(count):
        dst[unsafe_offset=i] = table[unsafe_offset=Int(codes[unsafe_offset=i])]
        i += _launch()


def lent_table_rows(table: List[Float64], codes_at: Int, there: Bool, count: Int, dst: Int) raises:
    """Into the `count` >= 1 float64 at device `dst`, an answer's own words, the class table's number of each code (`codes_at`:
    int32, on the device where `there`). The table is the call's plan, a number a class. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var numbers = lent_words[DType.uint64](ctx, Int(table.unsafe_ptr()), len(table), False)
        var codes = lent_words[DType.int32](ctx, codes_at, count, there)
        var to = device_view[DType.uint64](ctx, dst, count)
        ctx.enqueue_function[table_rows_kernel](
            numbers.unsafe_ptr(), codes.unsafe_ptr(), to.unsafe_ptr(), Int64(count), grid_dim=_grid(count), block_dim=_TPB)
        device_answer_end(ctx, dst, count, FN_F64)  # (waits)
        _ = len(table)  # read by the copy above
        _ = numbers^
        _ = codes^
        _ = to^


def class_order_kernel(given: _F32P, table: _F32P, order: _F32P, k: Int32):
    """One class a thread: its canonical word and its place in the caller's list, at its rank among the k classes by the
    encoders' total order, an equal class keeping the caller's order (x_prep/prep_fn_entry.mojo `_label_binarize`)."""
    var c = _thread()
    if c >= Int(k):
        return
    var word = canon(ftz(given[unsafe_offset=c]))
    var own = key(word)
    var rank = 0
    for j in range(Int(k)):  # the classes before this one
        var other = key(canon(ftz(given[unsafe_offset=j])))
        if other < own or (other == own and j < c):
            rank += 1
    table[unsafe_offset=rank] = word
    order[unsafe_offset=rank] = Float32(c)


def lent_class_order(mut rooms: LentAnswers, address: Int, k: Int, mut table_at: Int, mut order_at: Int) raises:
    """The k >= 1 float32 classes at device `address` in the encoders' order, and each one's place in the caller's list, as
    float32 words that `rooms` owns. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        table_at = rooms.room(k)
        order_at = rooms.room(k)
        var given = device_view[DType.float32](ctx, address, k)
        var table = device_view[DType.float32](ctx, table_at, k)
        var order = device_view[DType.float32](ctx, order_at, k)
        ctx.enqueue_function[class_order_kernel](
            given.unsafe_ptr(), table.unsafe_ptr(), order.unsafe_ptr(), Int32(k), grid_dim=_grid(k), block_dim=_TPB)
        ctx.synchronize()
        _ = given^  # views, read and written by the launch above
        _ = table^
        _ = order^


def lent_label_codes(mut rooms: LentAnswers, address: Int, word: Int, n: Int, est: String, mut codes_at: Int,
                     numbers: Int = 0) raises -> MemberLabels:
    """The classes of the n labels at device `address` (`word` their dtype word, its device bit set), and into `codes_at` the
    device address of an int32 code a label, which `rooms` owns. The refusals are `member_labels_encode`'s (`numbers`: its
    MEMBER_LABELS_* rule of what a class may be)."""
    codes_at = rooms.room(n)
    return lent_label_codes_at(address, word, n, est, codes_at, numbers)


def lent_label_codes_at(address: Int, word: Int, n: Int, est: String, codes_at: Int, numbers: Int = 0) raises -> MemberLabels:
    """`lent_label_codes` into the n int32 words at device `codes_at`, which the caller owns (the scorecard table's operation
    SC_OP_LABELS_LENT)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent labels on a device")
    else:
        if n < 1:
            raise Error("RuntimeError: mojolearn core: the label encoder returned 0 classes")
        var dtype = word & ~DEVICE_ARRAY_BIT
        if dtype != MEMBER_F32 and dtype != MEMBER_I32:
            raise Error("RuntimeError: mojolearn core: labels lent on the device are float32 or int32")
        var kind = LABEL_WORDS_CLASSES
        if dtype == MEMBER_I32:
            kind = LABEL_WORDS_INTEGERS
        elif numbers == MEMBER_LABELS_ANY_NUMBER:
            kind = LABEL_WORDS_NUMBERS
        elif numbers == MEMBER_LABELS_ANY_FINITE:
            kind = LABEL_WORDS_ANY_FINITE
        var integer = kind == LABEL_WORDS_INTEGERS
        var ctx = sequence_ctx()
        var labels = device_view[DType.uint32](ctx, address, n)
        var wide = ctx.enqueue_create_buffer[DType.uint64](n)
        var status = ctx.enqueue_create_buffer[DType.int32](1)
        enqueue_fill(ctx, status, Int32(0))
        ctx.enqueue_function[label_words_kernel](
            labels.unsafe_ptr(), Int32(kind), Int64(n), wide.unsafe_ptr(), status.unsafe_ptr(), grid_dim=_grid(n),
            block_dim=_TPB)
        var bad = List[Int32](length=1, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
        var codes =device_view[DType.int32](ctx, codes_at, n)
        var classes = ctx.enqueue_create_buffer[DType.uint64](n)
        # (its one wait brings the status word above too)
        var count = device_unique_inverse_resident(ctx, wide, n, LABEL_KIND_I64 if integer else LABEL_KIND_F64, codes, classes)
        if bad[0] != 0:
            if kind == LABEL_WORDS_NUMBERS:
                raise Error("mojolearn: y contains a NaN label; NaN is not a class")
            if kind == LABEL_WORDS_CLASSES:
                # which of its two refusals: only a refused call asks
                enqueue_fill(ctx, status, Int32(0))
                ctx.enqueue_function[label_words_kernel](
                    labels.unsafe_ptr(), Int32(LABEL_WORDS_ANY_FINITE), Int64(n), wide.unsafe_ptr(), status.unsafe_ptr(),
                    grid_dim=_grid(n), block_dim=_TPB)
                ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
                ctx.synchronize()
                if bad[0] == 0:
                    raise Error(LABELS_CONTINUOUS_WORDS)
            raise Error("ValueError: " + admitted_finite_wording(est, "y"))
        if count < 1:
            raise Error("RuntimeError: mojolearn core: the label encoder returned " + String(count) + " classes")
        var home = List[UInt64](length=count, fill=UInt64(0))
        var first = classes.create_sub_buffer[DType.uint64](0, count)
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=first)
        ctx.synchronize()
        _ = first^  # every buffer stays referenced past the wait that ends its reader
        _ = classes^
        _ = codes^
        _ = status^
        _ = wide^
        _ = labels^
        return MemberLabels(MEMBER_I64 if integer else MEMBER_F64, home^)
