# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS OF A MULTIGRID SOLVE (lane w1204, 2026-12-31): the steps beside the cycle of x += B (b - A x), one body of both
columns over core/step_run.mojo. The solution and every sum are float64 words, the residual a cycle takes and the correction it
gives float32: iterative refinement, so the answer keeps float32's digits whatever A's condition does to a float32 residual.

b is read as 2^-h b, h half its squared length's exponent, so that neither a small nor a large b leaves float32's range as the
residual falls; the solution is scaled back as it is rounded. No launch, no allocation, no state."""
from std.memory import bitcast
from core.d64_words import D64, D64_ZERO, dadd, dfma, dfrom_f32, dmul, dneg, dto_f32
from core.step_run import StepBody, StepInts
from multigrid.setup_cells import MG_FOLD, mg_fold_room

comptime SV_START = 0     # x = 2^-h times the start that stands in `step` (a3 1), or 0
comptime SV_RESIDUAL = 1  # rest = 2^-h b - A x
comptime SV_SQUARES = 2   # the squared length of the float32 words from a2 on, in runs: to float64 word a3
comptime SV_FOLD = 3      # sums of the a4 float64 words from a2 on, in runs, to a3
comptime SV_ADD = 4       # x = x + step
comptime SV_ROUND = 5     # step = 2^h x, the answer


struct SolveAt(ImplicitlyCopyable, Movable):
    """Of n unknowns and e entries: int32 words (the first four given), then float64 ones."""
    var ptr: Int
    var idx: Int
    var val: Int
    var b: Int
    var rest: Int
    var step: Int
    var ints: Int
    var x: Int
    var sums: Int
    var words: Int

    @always_inline
    def __init__(out self, n: Int, e: Int):
        self.ptr = 0
        self.idx = n + 1
        self.val = self.idx + e
        self.b = self.val + e
        self.rest = self.b + n
        self.step = self.rest + n
        self.ints = self.step + n
        self.x = 0
        self.sums = n
        self.words = self.sums + mg_fold_room(n)


@always_inline
def _power(h: Int) -> D64:
    """2^h, |h| below 1000."""
    return UInt64(1023 + h) << 52


@always_inline
def _wide[o: MutOrigin, //](i: MutPointer[Int32, o], at: Int) -> D64:
    return dfrom_f32(bitcast[DType.float32](i[unsafe_offset=at]))


struct SolveBody(StepBody):
    """q.a0 is n, q.a1 e, q.a5 h."""

    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        var at = SolveAt(q.a0, q.a1)
        comptime if STEP == SV_START:
            u[unsafe_offset=at.x + t] = dmul(_wide(i, at.step + t), _power(-q.a5)) if q.a3 != 0 else D64_ZERO
        elif STEP == SV_RESIDUAL:
            var rest = dmul(_wide(i, at.b + t), _power(-q.a5))
            for e in range(Int(i[unsafe_offset=at.ptr + t]), Int(i[unsafe_offset=at.ptr + t + 1])):  # the row's entries
                rest = dfma(dneg(_wide(i, at.val + e)), u[unsafe_offset=at.x + Int(i[unsafe_offset=at.idx + e])], rest)
            i[unsafe_offset=at.rest + t] = bitcast[DType.int32](dto_f32(rest))
        elif STEP == SV_SQUARES:
            var total = D64_ZERO
            for k in range(t * MG_FOLD, min((t + 1) * MG_FOLD, q.a0)):
                var x = _wide(i, q.a2 + k)
                total = dfma(x, x, total)
            u[unsafe_offset=q.a3 + t] = total
        elif STEP == SV_FOLD:
            var total = D64_ZERO
            for k in range(t * MG_FOLD, min((t + 1) * MG_FOLD, q.a4)):
                total = dadd(total, u[unsafe_offset=q.a2 + k])
            u[unsafe_offset=q.a3 + t] = total
        elif STEP == SV_ADD:
            u[unsafe_offset=at.x + t] = dadd(u[unsafe_offset=at.x + t], _wide(i, at.step + t))
        else:
            comptime assert STEP == SV_ROUND, "multigrid/solve_cells.mojo: a step"
            i[unsafe_offset=at.step + t] = bitcast[DType.int32](dto_f32(dmul(u[unsafe_offset=at.x + t], _power(q.a5))))
