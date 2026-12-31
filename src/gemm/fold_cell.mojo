# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE CELL OF A MATRIX PRODUCT WHOSE OPERANDS ARE WIDENED AS THEY ARE LOADED (audit w970a, 2026-12-27): the accumulation
that linalg.matmul_bf16 and the reduced operand formats share, written once.

  `fold_cell`  float32 sums: the float32 profile's cell (mojolearn.identical.gemm.fp32.v1; gemm/checks/gemm_identical.mojo
               `_flat_cell_body`, statement for statement): the k steps cut into the leaves of `contract_partition(k)`; in
               a leaf p ascending from +0.0, one `rtf_mul_add` a step on two flushed operands; the leaf partials folded by
               the fixed balanced tree; the cell flushed. How an operand is read is a type, `FoldLoad`.
               `fold_cell_scaled` is the same body for an operand whose scale word changes along the sum (the block-scaled
               formats: one every 32 steps); where the words lie is a type, `FoldScale`.
  `int_sum`    exact integer sums: p ascending (an exact sum has no order), one Int32 product a step. What a step reads is
               a type, `IntStep`.

WHO CALLS THEM. `fold_cell`: the bfloat16 product's kernel (gemm/bf16_kernel.mojo: linalg.matmul_bf16's fused plan and the
multi-layer perceptron's operand_format='bfloat16') and the cell of every other reduced floating format
(gemm/operand_cells.mojo `operand_fold_cell`; `operand_block_cell` through `fold_cell_scaled`). `int_sum`: the flat plans of linalg.matmul_int8 and linalg.matmul_int15
(gemm/checks/gemm_lowbit.mojo, gemm/checks/gemm_int15.mojo) and the cell of the integer operand formats
(gemm/operand_cells.mojo `operand_int_cell`).

A LEAF, so that the sharing ties nothing together: it knows float32 and bfloat16 words and no other format, so the units of
the float32 product, which hold linalg.matmul_bf16, compile no decode, scale or rounding of the reduced formats, and an edit
of one of those rebuilds none of them. No GPU module, no state."""
from std.memory import bitcast

from checks.numerics import bf16_bits_to_f32, ftz
from checks.rtf_seam import rtf_mul_add
from gemm.checks.gemm_fold import GEMM_FOLD_SLOTS, _fold_drain, _fold_push, _leaf_at_block, _leaf_bounds


trait FoldLoad:
    """How `fold_cell` reads one operand: element `index` as a flushed float32 (seams 5a and 5b), widened exactly from
    whatever the operand stores. `scale` is the operand's scale word, for a form that has one."""

    @staticmethod
    def at[o: MutOrigin, T: DType, //](operand: MutPointer[Scalar[T], o], index: Int, scale: UInt32) -> Float32:
        ...


struct WordLoad(FoldLoad):
    """The two operands without a scale, told apart by their storage type: float32 numbers (T float32, or T uint32 for
    their words) and bfloat16 codes (T uint16), widened by the low-bit profile's one function (contract L-1)."""

    @staticmethod
    @always_inline
    def at[o: MutOrigin, T: DType, //](operand: MutPointer[Scalar[T], o], index: Int, scale: UInt32) -> Float32:
        comptime assert T == DType.uint16 or T == DType.uint32 or T == DType.float32, "a float32 or bfloat16 operand"
        comptime if T == DType.uint16:
            return ftz(bf16_bits_to_f32(rebind[UInt16](operand.unsafe_load(index))))
        elif T == DType.uint32:
            return ftz(bitcast[DType.float32](rebind[UInt32](operand.unsafe_load(index))))
        else:
            return ftz(rebind[Float32](operand.unsafe_load(index)))


trait FoldScale(ImplicitlyCopyable, Movable):
    """Where `fold_cell_scaled` finds an operand's scale word: `word(p)` is the word of step p, and it is the same for the RUN
    steps from each multiple of RUN on; RUN 0: one word for every step."""
    comptime RUN: Int

    def word(self, p: Int) -> UInt32:
        ...


struct OneScale(FoldScale):
    """One scale word for the whole operand, in a register."""
    comptime RUN = 0
    var value: UInt32

    @always_inline
    def __init__(out self, value: UInt32):
        self.value = value

    @always_inline
    def word(self, p: Int) -> UInt32:
        return self.value


trait IntStep:
    """What one step of `int_sum` adds: the exact Int32 product of the codes at index `i` of `a` and index `j` of `b` (the sum
    of the products, where an index holds several codes)."""

    @staticmethod
    def at[oa: MutOrigin, ob: MutOrigin, T: DType, //](
        a: MutPointer[Scalar[T], oa], i: Int, b: MutPointer[Scalar[T], ob], j: Int
    ) -> Int32:
        ...


struct CodeStep(IntStep):
    """One integer code a storage element, on both sides."""

    @staticmethod
    @always_inline
    def at[oa: MutOrigin, ob: MutOrigin, T: DType, //](
        a: MutPointer[Scalar[T], oa], i: Int, b: MutPointer[Scalar[T], ob], j: Int
    ) -> Int32:
        return a.unsafe_load(i).cast[DType.int32]() * b.unsafe_load(j).cast[DType.int32]()


@always_inline
def fold_cell[oa: MutOrigin, ob: MutOrigin, TA: DType, TB: DType, //, LA: FoldLoad, LB: FoldLoad](
    a: MutPointer[Scalar[TA], oa],
    b: MutPointer[Scalar[TB], ob],
    a_scale: UInt32,
    b_scale: UInt32,
    a_row: Int,
    a_sp: Int,
    b_col: Int,
    b_sp: Int,
    k: Int,
    leaf: Int,
    leaves: Int,
    block: Int,
) -> Float32:
    """C[i, j] = the fold over p of A[a_row + p * a_sp] * B[p * b_sp + b_col]; `leaf`, `leaves`: `contract_partition(k)`,
    from nowhere else. `block`: the launch block of the caller, 0 on a host; it decides nothing
    (gemm/checks/sabotage/gemm_leaf_rotate.patch is the build where it does)."""
    return fold_cell_scaled[LA, LB](
        a, b, OneScale(a_scale), OneScale(b_scale), a_row, a_sp, b_col, b_sp, k, leaf, leaves, block
    )


@always_inline
def _fold_steps[oa: MutOrigin, ob: MutOrigin, TA: DType, TB: DType, //, LA: FoldLoad, LB: FoldLoad](
    a: MutPointer[Scalar[TA], oa],
    b: MutPointer[Scalar[TB], ob],
    a_scale: UInt32,
    b_scale: UInt32,
    a_row: Int,
    a_sp: Int,
    b_col: Int,
    b_sp: Int,
    first: Int,
    last: Int,
    start: Float32,
) -> Float32:
    """The steps `first` .. `last` - 1 of a leaf, at one scale word a side, after the sum `start`."""
    var acc = start
    for p in range(first, last):
        acc = rtf_mul_add(LA.at(a, a_row + p * a_sp, a_scale), LB.at(b, p * b_sp + b_col, b_scale), acc)
    return acc


@always_inline
def fold_cell_scaled[
    oa: MutOrigin, ob: MutOrigin, TA: DType, TB: DType, S: FoldScale, //, LA: FoldLoad, LB: FoldLoad
](
    a: MutPointer[Scalar[TA], oa],
    b: MutPointer[Scalar[TB], ob],
    a_scale: S,
    b_scale: S,
    a_row: Int,
    a_sp: Int,
    b_col: Int,
    b_sp: Int,
    k: Int,
    leaf: Int,
    leaves: Int,
    block: Int,
) -> Float32:
    """`fold_cell` with the operands' scale words where they lie (`FoldScale`): THE one fold. A word that lasts S.RUN steps is
    read once a run; where the runs end moves no bit, for the sum goes on from step to step."""
    var stack = SIMD[DType.float32, GEMM_FOLD_SLOTS](0.0)
    var occ = 0
    for t in range(leaves):
        var bounds = _leaf_bounds(_leaf_at_block(t, leaves, block), leaf, k)
        var acc = Float32(0.0)
        comptime if S.RUN == 0:
            acc = _fold_steps[LA, LB](
                a, b, a_scale.word(0), b_scale.word(0), a_row, a_sp, b_col, b_sp, bounds[0], bounds[1], acc
            )
        else:
            var first = bounds[0]
            while first < bounds[1]:  # the runs of one scale word in this leaf
                var last = min(bounds[1], (first // S.RUN + 1) * S.RUN)
                acc = _fold_steps[LA, LB](
                    a, b, a_scale.word(first), b_scale.word(first), a_row, a_sp, b_col, b_sp, first, last, acc
                )
                first = last
        _ = _fold_push(stack, occ, ftz(acc))
    return ftz(_fold_drain(stack, occ))


@always_inline
def int_sum[oa: MutOrigin, ob: MutOrigin, T: DType, //, ACC: DType, STEP: IntStep = CodeStep](
    a: MutPointer[Scalar[T], oa], b: MutPointer[Scalar[T], ob], a_row: Int, a_sp: Int, b_col: Int, b_sp: Int, k: Int
) -> Scalar[ACC]:
    """The exact sum over p of A[a_row + p * a_sp] * B[p * b_sp + b_col] for integer codes: one Int32 product a step
    (codes of at most 15 bits and a sign: below 2^28), added in ACC. The caller holds k within the profile's bound:
    127 * 127 * 131072 = 2114060288 < 2^31 for int8 codes and ACC int32; int15 codes take ACC int64, which sees additions
    only (no 64-bit multiplication or division is asked of any backend). STEP: how the codes lie (`CodeStep`: one a
    storage element, the products of int8 and int15; the packed 4-bit ones are gemm/operand_cells.mojo's)."""
    var acc = Scalar[ACC](0)
    for p in range(k):
        acc += STEP.at(a, a_row + p * a_sp, b, p * b_sp + b_col).cast[ACC]()
    return acc
