# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS OF AN OPERATOR'S PRODUCT (lane w1188, 2026-12-30): one element of one step (operators/steps.mojo ST_*) of one
vector, the one body of the device kernels (operators/device.mojo) and of the host's loops (operators/host_run.mojo). A
matrix' row is spectral/spmv_order.mojo's, a program's element usermodel/eval.mojo's.

`s` and `d` are where this vector begins. A product and a sum are the pinned float32 ones, their operands and their answer
flushed: a caller's vector may hold a subnormal number, which Apple's GPU reads as 0 (checks/numerics.mojo `_nd_mul`, a
program's own operations); or, of a float64 operator, those of the word W of 64 bits (usermodel/arith.mojo; lane S10d). No launch, no
allocation, no state."""
from checks.numerics import _nd_add, _nd_mul, ftz
from operators.steps import OpPtr, ST_ADD, ST_CONSTANT, ST_COPY, ST_DIAGONAL, ST_MEET, ST_SCALE, ST_STAGE, ST_TERMS, ST_TURN
from operators.steps import ST_BANDED, ST_BANDED_TURNED, ST_BLOCKED, ST_GAIN, ST_RELAX, ST_RESIDUAL, ST_WEIGH
from spectral.spmv_order import spmv_term
from usermodel.arith import UF32P, uadd, umul
from usermodel.eval import _reduce_one, um_forward_element, um_sum_terms
from usermodel.stages import UM_RUN


@always_inline
def operator_move[W: DType, //, KIND: Int](d: OpPtr[W], s: OpPtr[W], v: OpPtr[W], alpha: Scalar[W], first: Int, many: Int, i: Int):
    """Element i of a step that moves words: `v` the leaf's values (ST_DIAGONAL, ST_CONSTANT). ST_TURN: i counts s, a
    `first` x `many` matrix by rows."""
    comptime if KIND == ST_COPY:
        d.unsafe_store(i, s.unsafe_load(i))
    elif KIND == ST_SCALE:
        d.unsafe_store(i, umul(alpha, s.unsafe_load(i)))
    elif KIND == ST_DIAGONAL:
        d.unsafe_store(i, umul(v.unsafe_load(i), s.unsafe_load(i)))
    elif KIND == ST_ADD:
        d.unsafe_store(i, uadd(d.unsafe_load(i), s.unsafe_load(i)))
    elif KIND == ST_TURN:
        var row = i // many
        d.unsafe_store((i - row * many) * first + row, s.unsafe_load(i))
    elif KIND == ST_WEIGH:
        d.unsafe_store(i, umul(alpha, umul(v.unsafe_load(i), s.unsafe_load(i))))
    else:
        comptime assert KIND == ST_CONSTANT, "operators/cells.mojo: a step that moves words"
        d.unsafe_store(i, v.unsafe_load(first + i))


@always_inline
def operator_join[KIND: Int](d: UF32P, s: UF32P, o: UF32P, w: UF32P, alpha: Float32, r: Int, product: Float32):
    """Row r of a join, `product` that row of A s. ST_RELAX: a sweep s + alpha w (o - A s), whose first of a visit from zero is
    ST_WEIGH, the same words. ST_RESIDUAL: o - A s. ST_GAIN: d + A s."""
    comptime if KIND == ST_GAIN:
        d.unsafe_store(r, _nd_add(d.unsafe_load(r), product))
    else:
        var rest = _nd_add(o.unsafe_load(r), -product)
        comptime if KIND == ST_RESIDUAL:
            d.unsafe_store(r, rest)
        else:
            comptime assert KIND == ST_RELAX, "operators/cells.mojo: a join"
            d.unsafe_store(r, _nd_add(s.unsafe_load(r), _nd_mul(alpha, _nd_mul(w.unsafe_load(r), rest))))


@always_inline
def _flushed[W: DType](x: Scalar[W]) -> Scalar[W]:
    """A float32 operand flushed; a float64 one as it is."""
    comptime if W == DType.float32:
        return rebind[Scalar[W]](ftz(rebind[Float32](x)))
    else:
        return x


@always_inline
def operator_formed[W: DType, //, KIND: Int](offsets: MutPointer[Int32, MutAnyOrigin], columns: MutPointer[Int32, MutAnyOrigin], values: OpPtr[W],
                                             s: OpPtr[W], lines: Int, first: Int, many: Int, r: Int) -> Scalar[W]:
    """Row r of the product of a matrix in a form of its own (operators/steps.mojo ST_BANDED ..): one chain of rounded
    multiply-adds from +0, over the `lines` diagonals as they are stored, or over the row of blocks as they are stored, each
    block's row from its first column. A row has as many terms as diagonals, or as cells of its blocks."""
    var acc = Scalar[W](0)
    comptime if KIND == ST_BLOCKED:
        var line = r // first
        var down = r - line * first
        for b in range(Int(offsets.unsafe_load(line)), Int(offsets.unsafe_load(line + 1))):
            var cells = (b * first + down) * many
            var x = Int(columns.unsafe_load(b)) * many
            for c in range(many):
                acc = spmv_term[W](_flushed[W](values.unsafe_load(cells + c)), _flushed[W](s.unsafe_load(x + c)), acc)
    else:
        for j in range(lines):
            var offset = Int(offsets.unsafe_load(j))
            comptime if KIND == ST_BANDED:
                var c = r + offset
                if c >= 0 and c < many:
                    acc = spmv_term[W](_flushed[W](values.unsafe_load(j * first + c)), _flushed[W](s.unsafe_load(c)), acc)
            else:
                comptime assert KIND == ST_BANDED_TURNED, "operators/cells.mojo: a matrix in a form of its own"
                var row = r - offset
                if row >= 0 and row < many and r < first:
                    acc = spmv_term[W](_flushed[W](values.unsafe_load(j * first + r)), _flushed[W](s.unsafe_load(row)), acc)
    return acc


@always_inline
def operator_program_cell[KIND: Int, W: DType = DType.float32](d: MutPointer[Scalar[W], MutAnyOrigin], s: MutPointer[Scalar[W], MutAnyOrigin],
                                                               plan: MutPointer[Scalar[W], MutAnyOrigin], first: Int, many: Int, terms: Int, i: Int):
    """Unit i of a program's step, over the evaluation's word W (usermodel/arith.mojo). ST_STAGE: element i of each of the `many` instructions from `first` on, of the evaluation
    whose words begin at s. ST_TERMS: run i mod `many` of the `terms` terms of element i / `many` of instruction `first`.
    ST_MEET: the same runs over the `terms` sums an element has at s."""
    comptime if KIND == ST_STAGE:
        for k in range(first, first + many):  # the stage's instructions: each reads this thread's own elements of the ones before
            um_forward_element[W](plan, s, k, i)
    else:
        var e = i // many
        var at = (i - e * many) * UM_RUN
        comptime if KIND == ST_TERMS:
            d.unsafe_store(i, um_sum_terms[W](plan, s, first, e, at, min(UM_RUN, terms - at)))
        else:
            comptime assert KIND == ST_MEET, "operators/cells.mojo: a program's step"
            d.unsafe_store(i, _reduce_one[W](s, e * terms + at, 1, min(UM_RUN, terms - at)))
