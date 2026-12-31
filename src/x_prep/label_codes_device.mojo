# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SUPERVISED FIT'S y IN A HAND-OFF SLOT, MADE READY ON THE DEVICE (lane w1090; core/member_device_io.mojo): a classifier's
labels as class codes, and int32 words as float32. The coding is the library's one device encoder
(core/label_encode_device.mojo `device_unique_inverse_resident`), whose classes and codes are the bytes of the host's
(core/label_encode.mojo); what a class may be is core/member_labels.mojo's rule (MEMBER_LABELS_CLASSES: finite and
integral), tested in the pass that widens the labels. The rows of y never come home: one status word, the class count and
the classes do. A few launches (a thread a row) and two waits a fit. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.memory import bitcast

from core.device_zero import enqueue_fill
from core.label_encode import LABEL_KIND_F64, LABEL_KIND_I64
from core.label_encode_device import device_unique_inverse_resident
from core.soft_f64 import sf64_from_f32, sf64_from_int
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _no_class(word: UInt32) -> Bool:
    """Whether the float32 of bits `word` is a NaN, an infinity or a fraction. From 2^23 on every finite one is whole."""
    var size = word & UInt32(0x7FFFFFFF)
    if size >= UInt32(0x7F800000):
        return True
    if size >= UInt32(0x4B000000):
        return False
    var value = bitcast[DType.float32](size)
    return value.cast[DType.int32]().cast[DType.float32]() != value


#: `label_codes_device`'s kinds (core/transport_abi.mojo XP_DEV_LABEL_CODES's third integer): a classifier's float32
#: labels (a NaN, an infinity or a fraction is no class), int32 labels, and (lane w1090h) float32 NUMBERS: a regressor's
#: targets coded as a stratifying splitter codes them, np.unique of the values, where a fraction and an infinity are
#: values and a NaN alone is refused (model_selection/msel_split_spec_run.mojo `msel_target_codes_run`, its host form)
comptime LABEL_WORDS_CLASSES = 0
comptime LABEL_WORDS_INTEGERS = 1
comptime LABEL_WORDS_NUMBERS = 2
#: float32 labels of which a fraction is one too, and a NaN or an infinity none (lane w1179; core/member_labels.mojo
#: MEMBER_LABELS_ANY_FINITE: UMAP's categorical target)
comptime LABEL_WORDS_ANY_FINITE = 3


def label_words_kernel(src: _U32P, integer: Int32, n: Int64, dst: _U64P, status: _I32P):
    """One thread a row: the label's 64-bit word (an int32 sign-extended, a float32 widened exactly); a float32 that is no
    class sets the status word (every writer stores 1). `integer`: LABEL_WORDS_*; of NUMBERS a NaN alone sets it."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var word = src[unsafe_offset=i]
        if integer == LABEL_WORDS_INTEGERS:
            dst[unsafe_offset=i] = bitcast[DType.uint64](Int64(bitcast[DType.int32](word)))
        else:
            if integer == LABEL_WORDS_NUMBERS:
                if (word & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
                    status[unsafe_offset=0] = Int32(1)
            elif integer == LABEL_WORDS_ANY_FINITE:
                if (word & UInt32(0x7FFFFFFF)) >= UInt32(0x7F800000):
                    status[unsafe_offset=0] = Int32(1)
            elif _no_class(word):
                status[unsafe_offset=0] = Int32(1)
            dst[unsafe_offset=i] = sf64_from_f32(bitcast[DType.float32](word))
        i += Int(grid_dim.x) * Int(block_dim.x)


def ints_f32_kernel(src: _I32P, n: Int64, dst: _F32P):
    """One thread a row: an int32 as float32, rounded once."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        dst[unsafe_offset=i] = Float32(src[unsafe_offset=i])
        i += Int(grid_dim.x) * Int(block_dim.x)


def label_codes_device(src: Int, n: Int, kind: Int, said_at: Int) raises -> Int:
    """The slot of the class codes of slot `src`'s n labels (`kind`: LABEL_WORDS_*, float32 labels, int32 ones, or float32
    numbers), an int32 a row; the number of classes and the slot of their 64-bit words (int64 values, or float64 bits)
    into the two int64 words at the host address `said_at`. A label that is no class: -1, and no slot. The caller frees
    both."""
    if n < 1 or n > 2147483646 or said_at == 0:
        raise Error("x_prep: the class codes of a y need 1 to 2^31 - 2 labels")
    if kind < LABEL_WORDS_CLASSES or kind > LABEL_WORDS_ANY_FINITE:
        raise Error("x_prep: the class codes of a y: kind " + String(kind) + " is not one of its four")
    var integer = kind == LABEL_WORDS_INTEGERS
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var labels = store[]._held(src, n)
    var words = ctx.enqueue_create_buffer[DType.uint64](n)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    var whole = Int32(kind)
    ctx.enqueue_function[label_words_kernel](
        labels.unsafe_ptr().unsafe_bitcast[UInt32](), whole, Int64(n), words.unsafe_ptr(), status.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=_TPB)
    var bad = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
    var codes = ctx.enqueue_create_buffer[DType.int32](n)
    var classes = ctx.enqueue_create_buffer[DType.uint64](n)
    # (its one wait brings the status word above too)
    var count = device_unique_inverse_resident(ctx, words, n, LABEL_KIND_I64 if integer else LABEL_KIND_F64, codes, classes)
    _ = status^
    _ = labels^
    _ = words^
    if bad[0] != 0 or count < 1:
        return -1
    var slot = store[].create(ctx, n)
    var said = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=said_at)
    try:
        var held = store[].create(ctx, 2 * count)
        try:
            var into = store[]._held(slot, n)
            ctx.enqueue_copy(dst_buf=into.create_sub_buffer[DType.int32](0, n), src_buf=codes)
            var kept = store[]._held(held, 2 * count)
            ctx.enqueue_copy(dst_buf=kept.create_sub_buffer[DType.uint64](0, count),
                             src_buf=classes.create_sub_buffer[DType.uint64](0, count))
            ctx.synchronize()
            _ = into^
            _ = kept^
        except error:
            store[].free(ctx, held)
            raise error^
        said[unsafe_offset=0] = Int64(count)
        said[unsafe_offset=1] = Int64(held)
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = codes^  # every buffer stays referenced past the copy that reads it
    _ = classes^
    return slot


def ints_wide_kernel(src: _I32P, n: Int64, dst: _U32P):
    """One thread a row: an int32 as float64, exactly, the low of its two words first (core/fold_x_word.mojo
    `fold_x_wide_word`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var word = sf64_from_int(Int(src[unsafe_offset=i]))
        dst[unsafe_offset=2 * i] = UInt32(word & UInt64(0xFFFFFFFF))
        dst[unsafe_offset=2 * i + 1] = UInt32(word >> UInt64(32))
        i += Int(grid_dim.x) * Int(block_dim.x)


def ints_f32_device(src: Int, n: Int, wide: Bool = False) raises -> Int:
    """The slot of slot `src`'s n int32 words as float32, or (`wide`) as float64, for an estimator that computes in it: from
    2^24 on a float32 does not hold every whole number. The caller frees it."""
    if n < 1:
        raise Error("x_prep: a column of numbers needs a row")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var held = store[]._held(src, n)
    var words = 2 * n if wide else n
    var slot = store[].create(ctx, words)
    try:
        var into = store[]._held(slot, words)
        if wide:
            ctx.enqueue_function[ints_wide_kernel](
                held.unsafe_ptr().unsafe_bitcast[Int32](), Int64(n), into.unsafe_ptr().unsafe_bitcast[UInt32](),
                grid_dim=_grid(n), block_dim=_TPB)
        else:
            ctx.enqueue_function[ints_f32_kernel](
                held.unsafe_ptr().unsafe_bitcast[Int32](), Int64(n), into.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
        ctx.synchronize()  # the reader copies the slot on its own context
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = held^
    return slot
