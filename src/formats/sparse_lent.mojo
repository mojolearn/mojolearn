# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE MATRIX WHOSE ARRAYS A SESSION HAS ON THE DEVICE (audit w1238a, 2026-12-31), for the constructors and the matrix types:
which of its arrays lie there (`LentParts`), the numbers of a dense argument or of an answer, here or there (`Numbers`), the copy
between device words (`words_copy`) and the check of places that no host list holds (`lent_lines_fault`, `lent_outside`). The
arrays become a call's own words, and an answer's words the session's, in formats/sparse_make_run.mojo `SparseMaker`.

WHAT COMES HOME: the counts a plan sizes its next step by, the verdict of the check (eight int32 words) and, where the check
refuses, the one number its words name. No array does.

LIFETIMES. A lent address is the caller's, whose owner keeps the words until the call returns. What a call makes there belongs to
a `DeviceAnswer` (core/device_result.mojo) in `owned`, until the RESULT takes it or the value that holds it goes.

CARE: once per array of a call. A host array pays one test of an address. A CPU library, lent nothing, compiles no launch of this.
No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import lent_words, words_home
from core.device_result import DeviceAnswer
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.step_words import StepInt32s

comptime LP_INDICES = 0
comptime LP_INDPTR = 1
comptime LP_ROW = 2
comptime LP_COL = 3

comptime _TPB = 256
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


struct LentParts(ImplicitlyCopyable, Movable):
    """The arrays of a matrix that lie on the device: the address of each, 0 for one the host holds as a list, and how many
    elements the four arrays of places have there (the numbers' count is their shape's)."""
    var data: Int
    var given: Int  # the numbers' dtype there
    var indices: Int
    var indptr: Int
    var row: Int
    var col: Int
    var n_indices: Int
    var n_indptr: Int
    var n_row: Int
    var n_col: Int
    var ascends: Bool  # whether every line of a csr or csc matrix has its indices strictly ascending (`lent_lines_fault`)

    def __init__(out self):
        self.data = 0
        self.given = 0
        self.indices = 0
        self.indptr = 0
        self.row = 0
        self.col = 0
        self.n_indices = 0
        self.n_indptr = 0
        self.n_row = 0
        self.n_col = 0
        self.ascends = False

    def places(self) -> Bool:
        """Whether an array of places lies there."""
        return (self.indices | self.indptr | self.row | self.col) != 0

    def put(mut self, part: Int, address: Int, count: Int):
        """An array of places (LP_*) that lies at device `address`."""
        if part == LP_INDICES:
            self.indices = address
            self.n_indices = count
        elif part == LP_INDPTR:
            self.indptr = address
            self.n_indptr = count
        elif part == LP_ROW:
            self.row = address
            self.n_row = count
        else:
            self.col = address
            self.n_col = count


struct Numbers(Movable):
    """Numbers of one dtype: 64-bit words of the host (formats/sparse_values.mojo), or `count` of them at a device address in the
    dtype `given`, which the call reads as `dtype`."""
    var words: List[UInt64]
    var there: Int  # 0: `words`
    var given: Int
    var dtype: Int
    var count: Int
    var owned: List[DeviceAnswer]  # the words' owner, where a plan of this call made them

    def __init__(out self, var words: List[UInt64], dtype: Int):
        self.count = len(words)
        self.words = words^
        self.there = 0
        self.given = dtype
        self.dtype = dtype
        self.owned = List[DeviceAnswer]()

    def __init__(out self, there: Int, given: Int, dtype: Int, count: Int):
        self.words = List[UInt64]()
        self.there = there
        self.given = given
        self.dtype = dtype
        self.count = count
        self.owned = List[DeviceAnswer]()


def words_copy_kernel[D: DType](d: MutPointer[Scalar[D], MutAnyOrigin], s: MutPointer[Scalar[D], MutAnyOrigin], count: Int64):
    """d[t] = s[t]."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        d.unsafe_store(t, s.unsafe_load(t))


def words_copy[D: DType](ctx: DeviceContext, dst: Int, src: Int, count: Int) raises:
    """`count` words from device `src` to device `dst`, enqueued. Two addresses and no view, so nothing has to outlive the call but
    the words' owners."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if count > 0:
            ctx.enqueue_function[words_copy_kernel[D]](
                MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=dst),
                MutPointer[Scalar[D], MutAnyOrigin](unsafe_from_address=src), Int64(count),
                grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)


# ---------------------------------------------------------------- the check of the places


def _outside_kernel(p: _I32P, flags: _I32P, at: Int64, bound: Int64, count: Int64):
    """Flag `at` becomes the count less the first place whose number is not one of 0 .. bound - 1."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        var v = Int(p.unsafe_load(t))
        if v < 0 or v >= Int(bound):
            StepInt32s(flags).raise_to(Int(at), Int32(Int(count) - t))


def _lines_kernel(p: _I32P, k: _I32P, flags: _I32P, lines: Int64, count: Int64):
    """Line t of the offsets p over the places k: flag 1 the lines less the first line that ends before it begins, flag 2 whether
    one's places do not ascend, flags 3 and 4 the first and the last offset. An offset outside the places is read by nothing."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(lines):
        return
    var f = StepInt32s(flags)
    var lo = Int(p.unsafe_load(t))
    var hi = Int(p.unsafe_load(t + 1))
    if t == 0:
        f.store(3, Int32(lo))
    if t == Int(lines) - 1:
        f.store(4, Int32(hi))
    if hi < lo:
        f.raise_to(1, Int32(Int(lines) - t))
        return
    for e in range(max(lo, 0) + 1, min(hi, Int(count))):  # the line's places
        if k.unsafe_load(e) <= k.unsafe_load(e - 1):
            f.raise_to(2, Int32(1))
            return


def _flags(ctx: DeviceContext) raises -> DeviceBuffer[DType.int32]:
    var flags = ctx.enqueue_create_buffer[DType.int32](8)
    ctx.enqueue_memset(flags, Int32(0))
    return flags^


def lent_lines_fault(mut parts: LentParts, indptr: List[Int32], indices: List[Int32], lines: Int, across: Int,
                     mut at: Int) raises -> Int:
    """What is wrong with the offsets and the places of `lines` lines, one array or both on the device (`parts`), the other the
    host's: 0 nothing; 1 the offsets do not begin at 0 and end at the places' count; 2 they fall at line `at`; 3 the number
    `at` among the places is outside 0 .. across - 1. `parts.ascends` is answered. One upload of a host array, one wait."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var count = parts.n_indices if parts.indices != 0 else len(indices)
        if lines == 0:
            if parts.indptr != 0:
                return 0 if count == 0 and words_home[DType.int32](parts.indptr, 1)[0] == 0 else 1
            return 0 if count == 0 and indptr[0] == 0 else 1
        var ctx = sequence_ctx()
        var p = lent_words[DType.int32](ctx, parts.indptr if parts.indptr != 0 else Int(indptr.unsafe_ptr()), lines + 1,
                                        parts.indptr != 0)
        var k = lent_words[DType.int32](ctx, parts.indices if parts.indices != 0 else Int(indices.unsafe_ptr()), count,
                                        parts.indices != 0)
        var flags = _flags(ctx)
        ctx.enqueue_function[_lines_kernel](p.unsafe_ptr(), k.unsafe_ptr(), flags.unsafe_ptr(), Int64(lines), Int64(count),
                                            grid_dim=(lines + _TPB - 1) // _TPB, block_dim=_TPB)
        if count > 0:
            ctx.enqueue_function[_outside_kernel](k.unsafe_ptr(), flags.unsafe_ptr(), Int64(0), Int64(across), Int64(count),
                                                  grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        var home = List[Int32](length=8, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
        ctx.synchronize()
        _ = p^  # read by the launches the wait ended
        _ = k^
        _ = flags^
        _ = len(indptr)
        _ = len(indices)
        parts.ascends = home[2] == 0
        if home[3] != 0 or Int(home[4]) != count:
            return 1
        if home[1] != 0:
            at = lines - Int(home[1]) + 1
            return 2
        if home[0] != 0:
            at = count - Int(home[0])
            at = Int(words_home[DType.int32](parts.indices + 4 * at, 1)[0]) if parts.indices != 0 else Int(indices[at])
            return 3
        return 0


def lent_outside(address: Int, count: Int, bound: Int, mut number: Int) raises -> Bool:
    """Whether one of the `count` int32 numbers at device `address` is not one of 0 .. bound - 1; `number`: the first. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        if count < 1:
            return False
        var ctx = sequence_ctx()
        var flags = _flags(ctx)
        ctx.enqueue_function[_outside_kernel](_I32P(unsafe_from_address=address), flags.unsafe_ptr(), Int64(0), Int64(bound),
                                              Int64(count), grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
        var home = List[Int32](length=8, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
        ctx.synchronize()
        _ = flags^  # written by the launch the wait ended
        if home[0] == 0:
            return False
        number = Int(words_home[DType.int32](address + 4 * (count - Int(home[0])), 1)[0])
        return True
