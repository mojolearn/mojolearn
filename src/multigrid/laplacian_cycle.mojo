# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MULTIGRID CYCLE OF A GRAPH'S LAPLACIAN (lane w1204a, 2026-12-31): what eigen_solver='amg' of SpectralEmbedding and
SpectralClustering preconditions LOBPCG with, as scikit-learn does with a smoothed aggregation hierarchy of L + 1e-5 I: the shift
makes a matrix that takes a vector to 0 a definite one, and L itself stays the operator whose vectors are asked for.

The hierarchy is smoothed_aggregation_solver's own (multigrid/setup.mojo) with its defaults, random_state 0 and, as the
near-nullspace B, the vector L does take to 0: D^(1/2) 1 of a normalized Laplacian, ones of a plain one.

Once a fit; the numbers are one step on this library's column. No state."""
from max.gpu.host import DeviceContext
from core.d64_words import D64_ONE, dadd, dneg, dw
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.neural_context import process_ctx
from core.step_run import StepBody, StepInts, StepRun
from core.structured_context import STRUCTURED_CTX_SLOT
from core.fn_entry_kit import fn_lent
from multigrid.setup import MG_AGGREGATION, mg_defaults, mg_lent, multigrid_setup
from multigrid.setup_cells import _bits, _number
from pkpd.seam_pkpd import seam_pkpd_entry
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

comptime _SHIFT = 1e-5  # scikit-learn's


struct _LaplacianBody(StepBody):
    """Item t, of n (`q.a0`; `q.a1` entries, `q.a2` 1 where B is given), over the words offsets, columns, values, B and the float64
    words shift, B: row t of the shift less the matrix given, and B's number t."""

    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        var idx = q.a0 + 1
        var val = idx + q.a1
        for e in range(Int(i[unsafe_offset=t]), Int(i[unsafe_offset=t + 1])):  # the row's entries
            var x = dneg(_number(i, val + e))
            if Int(i[unsafe_offset=idx + e]) == t:
                x = dadd(x, u[unsafe_offset=0])
            i[unsafe_offset=val + e] = _bits(x)
        u[unsafe_offset=1 + t] = _number(i, val + q.a1 + t) if q.a2 != 0 else D64_ONE


def laplacian_cycle(n: Int, entries: Int, offsets: Int, columns: Int, values: Int, near: Int) raises -> List[UInt32]:
    """`_cycle` on this library's column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _cycle[False](n, entries, offsets, columns, values, near)
    else:
        return _cycle[True](n, entries, offsets, columns, values, near)


def _cycle[DEVICE: Bool](n: Int, entries: Int, offsets: Int, columns: Int, values: Int, near: Int) raises -> List[UInt32]:
    """The V cycle, as the words of a linear operator, of 1e-5 I - A, A the NEGATED Laplacian of a graph of n nodes at three host
    addresses (a CSR of int32, int32 and float32 whose rows ascend and hold their diagonal). `near`: the n float32 words of the
    vector A takes to 0, or 0: ones."""
    var a = mg_lent(n, n, entries, offsets, columns, values)
    var ints = List[Int32](capacity=2 * n + 1 + 2 * entries)
    ints.extend(Span(a.ptr))
    ints.extend(Span(a.idx))
    ints.extend(Span(a.val))
    if near != 0:
        ints.extend(fn_lent[DType.int32](near, n))
    var words: List[UInt64] = [dw(_SHIFT)]
    var ctx = List[DeviceContext]()
    comptime if DEVICE:
        ctx.append(process_ctx[STRUCTURED_CTX_SLOT]())
    var run = StepRun[_LaplacianBody, DEVICE](ctx^, ints^, 2 * n + 1 + 2 * entries, words^, n + 1)
    run.run[0](n, 4 * entries + 2 * n, StepInts(n, entries, 1 if near != 0 else 0))
    a.val = run.ints(n + 1 + entries, entries)
    var ask = mg_defaults(MG_AGGREGATION, String("smoothed_aggregation_solver"))
    ask.b = run.words(1, n)
    # the column's tables, each where a request names it by its address (multigrid/function_rows_multigrid.mojo has the same three)
    var lin: List[NativeDescriptorCall] = [seam_linalg_native()]
    var xd: List[NativeDescriptorCall] = [seam_xd_table()]
    var pkpd: List[NativeDescriptorCall] = [seam_pkpd_entry()]
    ask.lin = Int(lin.unsafe_ptr())
    ask.xd = Int(xd.unsafe_ptr())
    ask.pkpd = Int(pkpd.unsafe_ptr())
    var made = multigrid_setup[DEVICE](a^, ask)
    _ = len(lin)  # read through their addresses above
    _ = len(xd)
    _ = len(pkpd)
    return made.words()
