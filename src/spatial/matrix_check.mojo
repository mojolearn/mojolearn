# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHETHER A SQUARE MATRIX IS ONE OF DISTANCES (lane w809, 2026-12-23): the two tests of scipy.spatial.distance's
`is_valid_dm` that read the numbers, for spatial/points_fn_entry.mojo. Each row is held against its own column, so the
rows are independent: one body, run over the host's cores on the CPU column and by a thread a row on a GPU column. The
numbers are float64 words (core/d64_words.mojo). Every row writes the same 1, so the order of the rows does not matter.
No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.d64_words import D64_ZERO, deq, dle, dsub, dw
from core.device_lent import lent_words
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_queue import DISTANCE_CTX_SLOT  # (one device context a family and mode)
from core.transfer import transfer_download_list

comptime _TPB = 256
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]

comptime MARK_UNEVEN = 0  # an entry and its mirror image differ
comptime MARK_DIAGONAL = 1  # an entry of the diagonal is not 0


@always_inline
def check_row[ov: Origin, om: MutOrigin, //, EXACT: Bool](
    i: Int, n: Int, tol: UInt64, v: Pointer[UInt64, ov], marks: MutPointer[Int32, om]
):
    """Row i. `EXACT` (SciPy's tol of 0): entries equal, so two infinite ones are; else each no more than `tol` above its
    mirror image, which fails for a NaN and for two infinite ones, as SciPy's subtraction does."""
    var uneven = False
    for j in range(n):  # the row against its column
        comptime if EXACT:
            if not deq(v.unsafe_load(i * n + j), v.unsafe_load(j * n + i)):
                uneven = True
        else:
            if not dle(dsub(v.unsafe_load(i * n + j), v.unsafe_load(j * n + i)), tol):
                uneven = True
    if uneven:
        marks.unsafe_store(MARK_UNEVEN, Int32(1))
    var own = v.unsafe_load(i * n + i)
    var near = False
    comptime if EXACT:
        near = deq(own, D64_ZERO)
    else:
        near = dle(own, tol)
    if not near:
        marks.unsafe_store(MARK_DIAGONAL, Int32(1))


def check_kernel[EXACT: Bool](n: Int32, tol: UInt64, v: _U64P, marks: _I32P):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        check_row[EXACT](i, Int(n), tol, v, marks)


def _checked[EXACT: Bool](address: Int, lent: Bool, n: Int, tol: UInt64) raises -> List[Int32]:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var marks = List[Int32](length=2, fill=Int32(0))
        var pm = marks.unsafe_ptr()
        var pv = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)

        def one(i: Int) {imm pv, imm n, imm tol, imm pm}:
            check_row[EXACT](i, n, tol, pv, pm)

        host_items(one, n, n * n)
        return marks^
    else:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var v = lent_words[DType.uint64](ctx, address, n * n, lent)
        var marks = ctx.enqueue_create_buffer[DType.int32](2)
        ctx.enqueue_memset(marks, Int32(0))
        ctx.enqueue_function[check_kernel[EXACT]](Int32(n), tol, v.unsafe_ptr(), marks.unsafe_ptr(),
                                                  grid_dim=(n + _TPB - 1) // _TPB, block_dim=_TPB)
        var got = transfer_download_list[DType.int32](ctx, marks, 2)
        _ = v^
        return got^


def matrix_marks(address: Int, lent: Bool, n: Int, tol: Float64) raises -> List[Int32]:
    """The MARK_* words of the n x n matrix of float64 words at `address`, the caller's for the call (`lent`: device
    memory). Read where it is: no copy of it is made on the host."""
    if n == 0:
        return List[Int32](length=2, fill=Int32(0))
    if tol == 0.0:
        return _checked[True](address, lent, n, D64_ZERO)
    return _checked[False](address, lent, n, dw(tol))
