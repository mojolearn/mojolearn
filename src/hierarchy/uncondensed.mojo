# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHETHER A SQUARE MATRIX OF OBSERVATIONS IS A DISTANCE MATRIX GIVEN BY MISTAKE (SciPy's ClusterWarning of
`cluster.hierarchy.linkage` and `optimal_leaf_ordering`): its diagonal is 0, no entry is below 0, and it is its own transpose, each to the tolerance of
numpy.allclose (1e-8 and 1e-5 of the size).

ONE BODY. `row_differs` judges one row from the matrix; the CPU column spreads the rows over its cores, a GPU column gives
each a thread. The one product is an explicit multiply-add, so every column judges alike.

CARE: only a call whose observations are as many as their features asks, once: one launch over the words linkage reads and one
word home. No state."""
from checks.numerics import identical_mul_add
from core.host_column import host_items
from core.launch_words import launch_tid as _gid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.transfer import transfer_download_list
from x_cluster.device_ops import x_cluster_fn_ctx
from x_cluster.lent_slots import LENT_IN_CPU, GivenWords
from x_cluster.ops import ClusterOps

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _TPB = 256
#: numpy.allclose's atol and rtol
comptime _NEAR = Float32(1e-8)
comptime _NEAR_OF = Float32(1e-5)
#: SciPy's words
comptime UNCONDENSED_TEXT = "The symmetric non-negative hollow observation matrix looks suspiciously like an uncondensed distance matrix"


@always_inline
def row_differs(i: Int, n: Int, y: _F32P) -> Bool:
    """Whether row i of the n x n matrix is no row of a distance matrix."""
    if not (abs(y.unsafe_load(i * n + i)) <= _NEAR):
        return True
    for j in range(n):  # small-loop(the row's entries)
        var a = y.unsafe_load(i * n + j)
        var b = y.unsafe_load(j * n + i)
        if not (a >= Float32(0.0)) or not (abs(a - b) <= identical_mul_add(_NEAR_OF, abs(b), _NEAR)):
            return True
    return False


def uncondensed_kernel(count: Int32, y: _F32P, mark: _I32P):
    var i = _gid()
    if i < Int(count) and row_differs(i, Int(count), y):
        mark.unsafe_store(0, Int32(1))


def looks_uncondensed[O: ClusterOps](mut ops: O, mut y: GivenWords, n: Int) raises -> Bool:
    """The question of the module note, of the n x n words `y`."""
    if n < 1:
        return False
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if y.there:
            raise Error(LENT_IN_CPU)
        var words = _F32P(unsafe_from_address=y.address)
        var found = List[Int32](length=1, fill=Int32(0))
        var pf = found.unsafe_ptr()

        def one(i: Int) {imm words, imm pf, imm n}:
            if row_differs(i, n, words):
                pf.unsafe_store(0, Int32(1))

        host_items(one, n, 4 * n * n)
        return found[0] == 0
    else:
        var slot = y.slot(ops)
        var at = ops.at(slot)
        var ctx = x_cluster_fn_ctx()
        var mark = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(mark, Int32(0))
        ctx.enqueue_function[uncondensed_kernel](Int32(n), _F32P(unsafe_from_address=at), mark.unsafe_ptr(),
                                                 grid_dim=max(1, (n + _TPB - 1) // _TPB), block_dim=_TPB)
        var got = transfer_download_list[DType.int32](ctx, mark, 1)
        return got[0] == 0
