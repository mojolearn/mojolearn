# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SUPERVISED FIT DID TO y AND ITS WEIGHTS ON THE HOST, DONE WHERE THEIR WORDS LIE (lane w1090c; core/member_abi.mojo
MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT; beside x_prep/label_codes_device.mojo, which codes the labels). Six operations
of the hand-off store, each the host statement it stands for, a thread a row:

  weight_marks_device        core/admitted_weights.mojo `admitted_weight_status`'s three flags of a fit's sample weights
  class_counts_device        core/member_class_weight.mojo `member_cw_counts`: the rows of each class (integers, exact in
                             any order), a code outside the classes refused; asked so, the rows of the code -1 too
  steps_filled_device        core/member_sequence_steps.mojo `sequence_step_labels`: a label a step, the padded steps' words
                             never coded (lane w1150); of the lengths alone (lane w1183): sequence/lengths.mojo
                             `check_recurrent_lengths`, and the marks of the valid steps, sequence_step_weights' 1 and 0
  codes_mapped_device        a small table over class codes, integers read and written as integers (lane w1090i): the
                             codes of a fold's or a fit's own classes, -1 for a row of none. Its host forms are the passes
                             it stands for: ensemble/meta_unlabelled.mojo `meta_output_codes`, ensemble/meta_admit_vote.mojo
                             `meta_classes_as`, ensemble/ensemble_member.mojo `_labels_among`, model_selection/
                             msel_search_run.mojo `_fold_recoded` and `_own_codes`
  class_weight_rows_device   `member_cw_rows`' rows step: the class word gathered, ONE float32 product with the row's weight
  block_device               the one block an entry reads as [targets | weights | ...] (the members' host join copies:
                             x_linear/sgd_member.mojo, glm/linear_fit_run.mojo), laid out from slots and host words

Bits: the products and the casts are the host's statements on the same words in the same order (a product a row, a cast a
row; nothing is summed in floating point), so every column and the host column give the same words. The rows of y and of the
weights never come home: three flag words, k counts or nothing do. A launch or a few and one wait a call. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_zero import enqueue_fill
from core.fold_x_word import fold_x_slot  # lane w1183: lengths in a slot
from core.transport_abi import BLOCK_PART_HOST, BLOCK_PART_INTS, BLOCK_PART_SLOT, BLOCK_PART_ZEROS
from core.transport_abi import STEPS_OF_CHECK, STEPS_OF_MARKS
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

#: the most int32 words of the class counts' stripes (a thread's own k counts each): 16 MiB of device memory
comptime _COUNT_WORDS = 4194304
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]


def weight_marks_kernel(src: _U32P, n: Int64, marks: _I32P):
    """One thread a stripe of the rows: marks[0] for a NaN or an infinity, [1] for a word below zero, [2] for one above, [3]
    for a zero (every writer stores 1). The host's tests in the host's order: not finite, else below zero, else above."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nonfinite = False
    var negative = False
    var positive = False
    var zero = False
    while i < Int(n):
        var word = src[unsafe_offset=i]
        if (word & UInt32(0x7F800000)) == UInt32(0x7F800000):
            nonfinite = True
        elif (word & UInt32(0x7FFFFFFF)) == UInt32(0):  # (by its bits: a device that flushes subnormals compares one as 0)
            zero = True
        elif (word & UInt32(0x80000000)) != UInt32(0):
            negative = True
        else:
            positive = True
        i += Int(grid_dim.x) * Int(block_dim.x)
    if nonfinite:
        marks[unsafe_offset=0] = Int32(1)
    if negative:
        marks[unsafe_offset=1] = Int32(1)
    if positive:
        marks[unsafe_offset=2] = Int32(1)
    if zero:
        marks[unsafe_offset=3] = Int32(1)


def class_counts_parts_kernel[STEPPED: Bool](
    codes: _I32P, n: Int64, k: Int64, first: Int32, parts: _I32P, status: _I32P, lengths: _F32P, steps: Int64,
):
    """One thread a stripe of the rows: its own k counts, parts[t k + c] of the code `first` + c; a code outside `first` ..
    `first` + k - 1 sets the status word (every writer stores 1). `STEPPED`: the rows are sequences of `steps` steps, one
    after another, and a step from the sequence's length on is no row (`lengths`, whole numbers, one a sequence)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var i = t
    while i < Int(n):
        comptime if STEPPED:
            var sequence = i // Int(steps)
            if i - sequence * Int(steps) >= Int(lengths[unsafe_offset=sequence]):
                i += Int(grid_dim.x) * Int(block_dim.x)
                continue
        var c = Int(codes[unsafe_offset=i]) - Int(first)
        if c < 0 or c >= Int(k):
            status[unsafe_offset=0] = Int32(1)
        else:
            parts[unsafe_offset=t * Int(k) + c] = parts[unsafe_offset=t * Int(k) + c] + Int32(1)
        i += Int(grid_dim.x) * Int(block_dim.x)


def steps_filled_kernel(src: _U32P, n: Int64, steps: Int64, lengths: _F32P, dst: _U32P):
    """One thread a step of sequences of `steps` steps, one after another: the step's word, or, from the sequence's length on
    (`lengths`, whole numbers of 1 or more, one a sequence), its first step's."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var sequence = i // Int(steps)
        var step = i - sequence * Int(steps)
        dst[unsafe_offset=i] = src[unsafe_offset=i - step if step >= Int(lengths[unsafe_offset=sequence]) else i]
        i += Int(grid_dim.x) * Int(block_dim.x)


def steps_valid_kernel(n: Int64, steps: Int64, lengths: _F32P, dst: _F32P):
    """One thread a step of sequences of `steps` steps, one after another: 1 before the sequence's length, 0 from it on."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var sequence = i // Int(steps)
        var valid = i - sequence * Int(steps) < Int(lengths[unsafe_offset=sequence])
        dst[unsafe_offset=i] = Float32(1.0) if valid else Float32(0.0)
        i += Int(grid_dim.x) * Int(block_dim.x)


def lengths_bad_kernel(lengths: _U32P, n: Int64, steps: Int32, status: _I32P):
    """One thread a sequence: a length that is no whole number from 1 to `steps` sets the status word (every writer stores 1),
    as sequence/lengths.mojo `recurrent_length_valid` says. A NaN and an infinity are told by their bits; a number of 2^31 or
    more is above every `steps`, and is never made an integer."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var v = lengths.unsafe_bitcast[Float32]()[unsafe_offset=i]
        var good = ((lengths[unsafe_offset=i] & UInt32(0x7F800000)) != UInt32(0x7F800000) and v >= Float32(1.0)
                    and v < Float32(2147483648.0))
        if good:
            var whole = Int32(v)
            good = whole <= steps and Float32(whole) == v
        if not good:
            status[unsafe_offset=0] = Int32(1)
        i += Int(grid_dim.x) * Int(block_dim.x)


def class_counts_sum_kernel(parts: _I32P, stripes: Int64, k: Int64, counts: _I32P):
    """One thread a class: the sum of its stripes' counts (integers: exact in any order)."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while c < Int(k):
        var total = Int32(0)
        var t = 0
        while t < Int(stripes):
            total += parts[unsafe_offset=t * Int(k) + c]
            t += 1
        counts[unsafe_offset=c] = total
        c += Int(grid_dim.x) * Int(block_dim.x)


def codes_mapped_kernel(codes: _I32P, table: _I32P, k: Int64, n: Int64, dst: _I32P, status: _I32P):
    """One thread a row: the table's word of the row's code, table[code + 1] (its first word is the code -1's); a code
    outside -1 .. k-1 sets the status word (every writer stores 1) and reads no word of the table."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var at = Int(codes[unsafe_offset=i]) + 1
        if at < 0 or at > Int(k):
            status[unsafe_offset=0] = Int32(1)
            dst[unsafe_offset=i] = Int32(-1)
        else:
            dst[unsafe_offset=i] = table[unsafe_offset=at]
        i += Int(grid_dim.x) * Int(block_dim.x)


def class_weight_rows_kernel(codes: _I32P, table: _F32P, weights: _F32P, weighted: Int32, n: Int64, dst: _F32P):
    """One thread a row: the row's weight (1 without sample weights) times its class's word, one float32 product."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var s = Float32(1.0)
        if weighted != 0:
            s = weights[unsafe_offset=i]
        dst[unsafe_offset=i] = s * table[unsafe_offset=Int(codes[unsafe_offset=i])]
        i += Int(grid_dim.x) * Int(block_dim.x)


def block_ints_kernel(src: _I32P, n: Int64, dst: _F32P, first: Int64):
    """One thread a word: an int32 as float32, rounded once, at its place in the block."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        dst[unsafe_offset=Int(first) + i] = Float32(src[unsafe_offset=i])
        i += Int(grid_dim.x) * Int(block_dim.x)


def block_zeros_kernel(dst: _U32P, first: Int64, n: Int64):
    """One thread a word: zero bits at its place in the block."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        dst[unsafe_offset=Int(first) + i] = UInt32(0)
        i += Int(grid_dim.x) * Int(block_dim.x)


def weight_marks_device(src: Int, n: Int) raises -> Int:
    """What slot `src`'s n float32 words hold as sample weights: 1 a NaN or an infinity, 2 a word below zero, 4 a word
    above zero, 8 a zero (lane w1144: gbdt/gbdt_member.mojo counts such a row in no node). No word: 0."""
    if n < 1:
        return 0
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var held = store[]._held(src, n)
    var marks = ctx.enqueue_create_buffer[DType.int32](4)
    enqueue_fill(ctx, marks, Int32(0))
    ctx.enqueue_function[weight_marks_kernel](
        held.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n), marks.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
    var home = List[Int32](length=4, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=marks)
    ctx.synchronize()
    _ = marks^
    _ = held^  # the slot's buffer stays referenced past the scan
    return ((1 if home[0] != 0 else 0) | (2 if home[1] != 0 else 0) | (4 if home[2] != 0 else 0)
            | (8 if home[3] != 0 else 0))


def _lengths_there(ctx: DeviceContext, at: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """The `count` float32 lengths at `at` as a launch of this store's context reads them (lane w1183): the words of the slot
    THE FOLD X WORD `at` names, below 0, where they lie, else the host words there, sent up."""
    if at < 0:
        return X_PREP_STORE.get_or_create_ptr()[]._held(fold_x_slot(at), count)
    var sent = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_copy(dst_buf=sent, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at))
    return sent^


def _lengths_bad(n: Int, steps: Int, lengths_at: Int) raises -> Int:
    """XP_DEV_STEPS_FILLED of STEPS_OF_CHECK: 1 when one of the n / steps lengths at `lengths_at` is no whole number from 1 to
    `steps`, else 0. One status word comes home."""
    var ctx = x_prep_ctx()
    var count = n // steps
    var lengths = _lengths_there(ctx, lengths_at, count)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    ctx.enqueue_function[lengths_bad_kernel](
        lengths.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(count), Int32(steps), status.unsafe_ptr(),
        grid_dim=_grid(count), block_dim=_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    _ = lengths^
    _ = status^
    return 1 if home[0] != 0 else 0


def _steps_valid(n: Int, steps: Int, lengths_at: Int) raises -> Int:
    """XP_DEV_STEPS_FILLED of STEPS_OF_MARKS: a fresh slot of n float32 words, 1 at a sequence's valid steps and 0 from its
    length on. The caller frees it."""
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var lengths = _lengths_there(ctx, lengths_at, n // steps)
    var slot = store[].create(ctx, n)
    try:
        var into = store[]._held(slot, n)
        ctx.enqueue_function[steps_valid_kernel](
            Int64(n), Int64(steps), lengths.unsafe_ptr(), into.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
        ctx.synchronize()  # (as `steps_filled_device`)
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = lengths^
    return slot


def steps_filled_device(src: Int, n: Int, steps: Int, lengths_at: Int) raises -> Int:
    """A fresh slot of slot `src`'s n four-byte labels of n / steps sequences, each padded step (from the sequence's length
    on: float32 whole numbers of 1 or more at the host address `lengths_at`, or, below 0, in the slot that word names)
    holding its first step's label, which is a valid one: so the slot's distinct labels are the valid steps', whatever the
    padding held. The caller frees it. `src` below 0 names no slot but what is asked of the lengths alone (lane w1183):
    STEPS_OF_MARKS, STEPS_OF_CHECK (core/transport_abi.mojo)."""
    if n < 1 or steps < 1 or n % steps != 0 or n > 2147483646 or lengths_at == 0:
        raise Error("x_prep: the labels of sequences need a length a sequence")
    if src == STEPS_OF_CHECK:
        return _lengths_bad(n, steps, lengths_at)
    if src == STEPS_OF_MARKS:
        return _steps_valid(n, steps, lengths_at)
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var held = store[]._held(src, n)
    var lengths = _lengths_there(ctx, lengths_at, n // steps)
    var slot = store[].create(ctx, n)
    try:
        var into = store[]._held(slot, n)
        ctx.enqueue_function[steps_filled_kernel](
            held.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n), Int64(steps), lengths.unsafe_ptr(),
            into.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=_grid(n), block_dim=_TPB)
        ctx.synchronize()  # the host lengths are read by now; the reader copies the slot on its own context
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = held^
    _ = lengths^
    return slot


def class_counts_device(codes: Int, n: Int, k: Int, first: Int, counts_at: Int, lengths_at: Int = 0,
                        steps: Int = 0) raises -> Int:
    """The rows of each of the k codes `first` .. `first` + k - 1 among slot `codes`' n int32 class codes, k int32 words at
    the host address `counts_at` (`first` 0: the classes; -1: a row of no class counted too, in the first word). A code
    outside them: -1, and the words are not written. `steps` > 0: the codes are n / steps sequences' steps, of which each
    sequence's first ones alone count, as many as its length, a float32 whole number at the host address `lengths_at`, or,
    below 0, in the slot that word names."""
    if n < 1 or k < 1 or n > 2147483646 or counts_at == 0 or (first != 0 and first != -1):
        raise Error("x_prep: the class counts of a y need 1 to 2^31 - 2 codes and a class")
    if steps < 0 or (steps > 0 and (n % steps != 0 or lengths_at == 0)):
        raise Error("x_prep: the class counts of sequences need a length a sequence")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var labels = store[]._held(codes, n)
    # as many stripes as the counts' words allow: each thread counts into k words of its own, so no two write one word
    var blocks = max(1, min(_grid(n), _COUNT_WORDS // (_TPB * k)))
    var stripes = blocks * _TPB
    var parts = ctx.enqueue_create_buffer[DType.int32](stripes * k)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    var counts = ctx.enqueue_create_buffer[DType.int32](k)
    enqueue_fill(ctx, parts, Int32(0))
    enqueue_fill(ctx, status, Int32(0))
    var lengths: DeviceBuffer[DType.float32]
    if steps > 0:
        lengths = _lengths_there(ctx, lengths_at, n // steps)
        ctx.enqueue_function[class_counts_parts_kernel[True]](
            labels.unsafe_ptr().unsafe_bitcast[Int32](), Int64(n), Int64(k), Int32(first), parts.unsafe_ptr(),
            status.unsafe_ptr(), lengths.unsafe_ptr(), Int64(steps), grid_dim=blocks, block_dim=_TPB)
    else:
        lengths = ctx.enqueue_create_buffer[DType.float32](1)  # (unread)
        ctx.enqueue_function[class_counts_parts_kernel[False]](
            labels.unsafe_ptr().unsafe_bitcast[Int32](), Int64(n), Int64(k), Int32(first), parts.unsafe_ptr(),
            status.unsafe_ptr(), lengths.unsafe_ptr(), Int64(0), grid_dim=blocks, block_dim=_TPB)
    ctx.enqueue_function[class_counts_sum_kernel](
        parts.unsafe_ptr(), Int64(stripes), Int64(k), counts.unsafe_ptr(), grid_dim=_grid(k), block_dim=_TPB)
    var bad = List[Int32](length=1, fill=Int32(0))
    var home = List[Int32](length=k, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=counts)
    ctx.synchronize()
    _ = parts^  # every buffer stays referenced past the launch that reads it
    _ = status^
    _ = counts^
    _ = labels^
    _ = lengths^
    if bad[0] != 0:
        return -1
    var said = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts_at)
    for c in range(k):  # small-loop(the classes: one word each, once a call)
        said[unsafe_offset=c] = home[c]
    return 0


def codes_mapped_device(codes: Int, n: Int, k: Int, table_at: Int) raises -> Int:
    """The slot of the n int32 words table[code + 1] of slot `codes`' int32 class codes: `table_at` the host address of
    k + 1 int32 words, the code -1's, then those of 0 .. k-1. A code outside -1 .. k-1: -1, and no slot. The caller frees
    it. One launch and one wait, which brings one status word home."""
    if n < 1 or k < 0 or n > 2147483646 or table_at == 0:
        raise Error("x_prep: class codes read through a table need 1 to 2^31 - 2 codes and a word a class")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var labels = store[]._held(codes, n)
    var table = ctx.enqueue_create_buffer[DType.int32](k + 1)
    ctx.enqueue_copy(dst_buf=table, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=table_at))
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    var bad = List[Int32](length=1, fill=Int32(0))
    var slot = store[].create(ctx, n)
    try:
        var into = store[]._held(slot, n)
        ctx.enqueue_function[codes_mapped_kernel](
            labels.unsafe_ptr().unsafe_bitcast[Int32](), table.unsafe_ptr(), Int64(k), Int64(n),
            into.unsafe_ptr().unsafe_bitcast[Int32](), status.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
        ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
        ctx.synchronize()  # the reader copies the slot on its own context; the host table is read by now
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = labels^  # every buffer stays referenced past the launch that reads it
    _ = table^
    _ = status^
    if bad[0] != 0:
        store[].free(ctx, slot)
        return -1
    return slot


def class_weight_rows_device(codes: Int, n: Int, k: Int, table_at: Int, weights: Int) raises -> Int:
    """The slot of the n row weights of slot `codes`' int32 class codes: the k float32 class words at the host address
    `table_at`, each row's times its sample weight in slot `weights` (negative: none, every row 1). The codes are 0 .. k-1
    (the caller's: a fit's own codes, or counted before). The caller frees it."""
    if n < 1 or k < 1 or table_at == 0:
        raise Error("x_prep: the row weights of a y need a row and a class word a class")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var labels = store[]._held(codes, n)
    var weighted = weights >= 0
    # (one buffer is never passed twice to one launch: without sample weights the kernel is given one word of its own)
    var rows = ctx.enqueue_create_buffer[DType.float32](1)
    if weighted:
        rows = store[]._held(weights, n)
    var table = ctx.enqueue_create_buffer[DType.float32](k)
    ctx.enqueue_copy(dst_buf=table, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=table_at))
    var slot = store[].create(ctx, n)
    try:
        var into = store[]._held(slot, n)
        ctx.enqueue_function[class_weight_rows_kernel](
            labels.unsafe_ptr().unsafe_bitcast[Int32](), table.unsafe_ptr(), rows.unsafe_ptr(),
            Int32(1) if weighted else Int32(0), Int64(n), into.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
        ctx.synchronize()  # the reader copies the slot on its own context; the host table is read by now
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = table^
    _ = rows^
    _ = labels^
    return slot


def block_device(p: List[Int]) raises -> Int:
    """The slot of p[0] words laid out from p[1] parts, each three integers behind them (kind, source, words; module note
    and core/transport_abi.mojo XP_DEV_BLOCK). The parts fill the block exactly. The caller frees it."""
    var total = p[0]
    var parts = p[1]
    if total < 1 or parts < 1 or len(p) != 2 + 3 * parts:
        raise Error("x_prep: a block needs a word, a part and three integers a part")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var slot = store[].create(ctx, total)
    try:
        var into = store[]._held(slot, total)
        var sources = List[DeviceBuffer[DType.float32]]()  # the parts' slots, referenced until the wait below
        var at = 0
        for j in range(parts):  # small-loop(the block's parts: a handful, one copy or launch each)
            var kind = p[2 + 3 * j]
            var source = p[3 + 3 * j]
            var words = p[4 + 3 * j]
            if words < 0 or at + words > total:
                raise Error("x_prep: a block's parts hold more words than the block")
            if words == 0:
                continue
            if kind == BLOCK_PART_SLOT:
                var held = store[]._held(source, words)
                ctx.enqueue_copy(dst_buf=into.create_sub_buffer[DType.float32](at, words),
                                 src_buf=held.create_sub_buffer[DType.float32](0, words))
                sources.append(held^)
            elif kind == BLOCK_PART_HOST:
                if source == 0:
                    raise Error("x_prep: a block's host part is given as NULL")
                ctx.enqueue_copy(dst_buf=into.create_sub_buffer[DType.float32](at, words),
                                 src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=source))
            elif kind == BLOCK_PART_INTS:
                var held = store[]._held(source, words)
                ctx.enqueue_function[block_ints_kernel](
                    held.unsafe_ptr().unsafe_bitcast[Int32](), Int64(words), into.unsafe_ptr(), Int64(at),
                    grid_dim=_grid(words), block_dim=_TPB)
                sources.append(held^)
            elif kind == BLOCK_PART_ZEROS:
                ctx.enqueue_function[block_zeros_kernel](
                    into.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(at), Int64(words), grid_dim=_grid(words),
                    block_dim=_TPB)
            else:
                raise Error("x_prep: a block's part is of no kind " + String(kind))
            at += words
        if at != total:
            raise Error("x_prep: a block's parts hold " + String(at) + " words of its " + String(total))
        ctx.synchronize()  # the host parts are read by now; the reader copies the slot on its own context
        _ = len(sources)
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    return slot
