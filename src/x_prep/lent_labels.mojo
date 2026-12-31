# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LABELS OF A FUNCTION CALL LENT ON THE DEVICE, CODED THERE (lane w1282b): core/member_labels.mojo `member_labels_encode`
for float32 or int32 labels that lie in device memory. The coding is the library's one device encoder
(core/label_encode_device.mojo `device_unique_inverse_resident`), whose classes and codes are the host's bytes; what a class
may be is tested in the pass that widens the labels (x_prep/label_codes_device.mojo `label_words_kernel`). The labels never
come home: one status word and the k classes do, which the entry sizes its answer by.

Compiled by both columns' entries; the CPU column is lent nothing on a device. No state."""
from core.admitted_refusals import admitted_finite_wording
from core.device_lent import LentAnswers, device_view
from core.device_write import DEVICE_ARRAY_BIT
from core.device_zero import enqueue_fill
from core.label_encode import LABEL_KIND_F64, LABEL_KIND_I64
from core.label_encode_device import device_unique_inverse_resident
from core.label_storage_impl import LABELS_CONTINUOUS_WORDS
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MEMBER_LABELS_ANY_FINITE, MEMBER_LABELS_ANY_NUMBER, MemberLabels
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_prep.label_codes_device import (
    LABEL_WORDS_ANY_FINITE, LABEL_WORDS_CLASSES, LABEL_WORDS_INTEGERS, LABEL_WORDS_NUMBERS, label_words_kernel,
)
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid


def lent_label_codes(mut rooms: LentAnswers, address: Int, word: Int, n: Int, est: String, mut codes_at: Int,
                     numbers: Int = 0) raises -> MemberLabels:
    """The classes of the n labels at device `address` (`word` their dtype word, its device bit set), and into `codes_at` the
    device address of an int32 code a label, which `rooms` owns. The refusals are `member_labels_encode`'s (`numbers`: its
    MEMBER_LABELS_* rule of what a class may be)."""
    codes_at = 0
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
        codes_at = rooms.room(n)
        var codes = device_view[DType.int32](ctx, codes_at, n)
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
