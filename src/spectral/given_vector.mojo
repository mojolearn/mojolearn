# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A VECTOR OF A sparse.linalg CALL WHERE ITS CALLER HAS IT (lane w924, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d) T2): the right side and the start of a Krylov solve, on the host or lent on the device (core/device_lent.mojo; the
solves' context is the session's queue, core/structured_context.mojo). The admission's three questions are asked where the
words lie: whether they are finite, how large the largest is, and the words times a power of two.

ONE ARITHMETIC. The product by 2^k is x_decomp/eigh_tridiag_cells.mojo `tf_ldexp` on every column. The largest magnitude is
asked for its binary exponent alone (spectral/sparse_operand.mojo `sparse_mild_exponent`), so the device answers with a word
of that exponent: one flag an exponent, which every thread that finds it writes alike, in place of a fold.

CARE: once per vector of a call. A host vector pays one Bool test at each question, and its passes are the ones it had. No
state: a second binary compiling this file holds nothing."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import lent_words
from core.host_finite_scan import host_all_finite_f32
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from spectral.sparse_operand import sparse_largest_word, sparse_scaled_words
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_ldexp

comptime _TPB = 256
#: words a thread of `magnitude_kernel` reads
comptime _RUN = 64
#: one flag a value of the exponent field; the last holds the infinities and the NaNs
comptime _FLAGS = 256
#: `largest` of words that are not finite
comptime _NOT_FINITE = Float32(-1.0)


def magnitude_kernel(words: F32Ptr, flags: I32Ptr, count: Int64):
    """One thread a run of `_RUN` words: 1 in the flag of the exponent of its largest magnitude, none for a run of
    zeros."""
    var n = Int(count)
    var lo = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * _RUN
    var top = UInt32(0)
    for i in range(lo, min(lo + _RUN, n)):
        top = max(top, bitcast[DType.uint32](words.unsafe_load(i)) & UInt32(0x7FFFFFFF))
    if top != UInt32(0):
        flags.unsafe_store(Int(top >> 23), Int32(1))


def power_kernel(src: F32Ptr, dst: F32Ptr, k: Int32, count: Int64):
    """dst[i] = src[i] 2^k, one thread a word."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        dst.unsafe_store(i, tf_ldexp(src.unsafe_load(i), Int(k)))


def power_launch(ctx: DeviceContext, src: Int, dst: Int, count: Int, k: Int) raises:
    """`power_kernel` over the `count` >= 1 float32 words at device `src` to device `dst`, enqueued."""
    ctx.enqueue_function[power_kernel](F32Ptr(unsafe_from_address=src), F32Ptr(unsafe_from_address=dst), Int32(k),
                                       Int64(count), grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)


def _magnitude(ctx: DeviceContext, address: Int, count: Int) raises -> Float32:
    """A word with the binary exponent of the largest magnitude of the `count` >= 1 words at device `address` (0 when all
    are 0), or `_NOT_FINITE`. Waits."""
    var flags = ctx.enqueue_create_buffer[DType.int32](_FLAGS)
    ctx.enqueue_memset(flags, Int32(0))
    ctx.enqueue_function[magnitude_kernel](F32Ptr(unsafe_from_address=address), flags.unsafe_ptr(), Int64(count),
                                           grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
    var home = List[Int32](length=_FLAGS, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
    ctx.synchronize()
    _ = flags^  # written by the launch and read by the copy: named after the wait
    if home[_FLAGS - 1] != 0:
        return _NOT_FINITE
    for back in range(1, _FLAGS):  # small-loop(the exponents, the largest first)
        var field = _FLAGS - 1 - back
        if home[field] != 0:
            return bitcast[DType.float32](max(UInt32(field) << 23, UInt32(1)))
    return Float32(0.0)


struct GivenVector[DEVICE: Bool](Movable):
    """`count` >= 1 float32 words of the call at `address` (0: not given), on the device when `there`."""
    var address: Int
    var count: Int
    var there: Bool
    #: the words times a power of two, once asked for: of a host vector
    var scaled: List[Float32]
    #: the words the run reads on the device that are not the caller's
    var held: List[DeviceBuffer[DType.float32]]
    #: `_magnitude`'s answer, once asked of a vector on the device
    var _top: Optional[Float32]

    def __init__(out self, address: Int, count: Int, there: Bool):
        self.address = address
        self.count = count
        self.there = there and address != 0
        self.scaled = List[Float32]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self._top = Optional[Float32]()

    def _largest_there(mut self) raises -> Float32:
        """`_magnitude`, one launch for the two questions."""
        comptime if Self.DEVICE:
            if not self._top:
                self._top = _magnitude(process_ctx[STRUCTURED_CTX_SLOT](), self.address, self.count)
            return self._top.value()
        else:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")

    def finite(mut self) raises -> Bool:
        if self.there:
            return self._largest_there() != _NOT_FINITE
        return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.address), self.count)

    def largest(mut self) raises -> Float32:
        """A word with the binary exponent of the largest magnitude of the finite words."""
        if self.there:
            return self._largest_there()
        return sparse_largest_word(self.address, self.count)

    def scale(mut self, k: Int) raises:
        """The words times 2^k from here on; the caller's own stay as they are."""
        if self.there:
            comptime if Self.DEVICE:
                var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
                self.held.append(ctx.enqueue_create_buffer[DType.float32](self.count))
                var to = Int(self.held[len(self.held) - 1].unsafe_ptr())
                power_launch(ctx, self.address, to, self.count, k)
                self.address = to
            return
        self.scaled = sparse_scaled_words(self.address, self.count, k)
        self.address = Int(self.scaled.unsafe_ptr())

    def bring(mut self) raises:
        """The words on the device, for a run that reads this vector beside one lent there: one upload of a host one."""
        if self.there or self.address == 0:
            return
        comptime if Self.DEVICE:
            var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
            self.held.append(lent_words[DType.float32](ctx, self.address, self.count, False))
            ctx.synchronize()  # the host words may go
            self.address = Int(self.held[len(self.held) - 1].unsafe_ptr())
            self.there = True

    def keep(self):
        """Named after the run's last wait."""
        pass
