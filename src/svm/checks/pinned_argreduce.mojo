# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The compare of the SVM's argmin / argmax, with an EXPLICIT tie-break.

NO REFERENCE FILE. `smoblocksolve.cuh` reduces `KVPair<math_t, int>` with
`cub::BlockReduce<Pair, WSIZE>::Reduce(pair, cuda::minimum{} / maximum{},
n_ws)`, and `KVPair::operator<` / `operator>` compare `val` ONLY
(`cpp/src_prims/selection/kselection.cuh:66-79`, both carrying the comment
"///@todo: should we also consider the key when values are the same?").
On equal `val` the surviving key is whichever pair CUB's warp-then-block
fold happens to keep, which is a function of the fold topology and therefore
of the lane width and the vendor (IDENTITY_PATHS rows 8 and 20).

DEVIATION 633 (svm/README.md, identity content section 3): the tie resolves
to the SMALLER KEY, and the key the block solve passes is the TRAINING INDEX
`ws_idx[tid]`, not `tid`, so the winner is a pure function of the working
SET, not of the order the kernel cache permuted it into. DEVIATION 635
(`smoblocksolve.mojo`): the `f_max` fold is the SAME argmax, so all three
reductions of the block solve tie on the training index.

A selection over a TOTAL order (value, then key) is exactly commutative and
associative away from NaN, so the folds that use it (`smoblocksolve.mojo`
`_tree_dual`, `_tree_max`; `grid_fold.mojo`) return the same element whatever
their shape, as long as the padding threads pass the identity (`+inf` for
argmin, `-inf` for argmax, with the largest key). NaN is never RECORDED: the
block solve masks with `+-INFINITY`, `svc_impl.mojo` refuses non-finite inputs
by name (DEVIATION 636), and a NaN that float overflow leaves in `alpha`/`f`
raises in `smosolver.mojo` before any record (DEVIATION 637); their
`CheckStoppingCondition` throws on a NaN `diff` at the same place.

SIGNED ZERO (IDENTITY_PATHS row 39). `f` can be `+0.0` (a sample exactly on
the margin) and `-0.0` (a negative subnormal flushed at a seam, row 10), and
both can sit in one working set. The compare here is `ov < mv or (ov == mv
and ok < mk)`: on a `(+0.0, -0.0)` pair `<` is FALSE and `==` is TRUE on
every vendor (IEEE 754 comparison predicates are not implementation-
defined, unlike `max`/`min`), so the KEY decides, and the value returned is
the winner's own bits, `-0.0` or `+0.0` as that sample holds it. No
hardware `max`/`min`, no `SIMD.reduce_*`, no `.clamp()`. Gated by
`svc_check.mojo::check_block_solve_signed_zero_tie` (both zeros planted in one
working set, both orders) and its sabotages. Mode-free: there is no FAST arm to
preserve, because the library call's tie order is not a spelling anyone wrote
down.

The spellings the row-39 gate must reject are fault arms (patches under svm/checks/sabotage/:
w1084e_arg_tie_high, w1084e_fmax_nokey, w1084e_fmax_hwmax_swap).
"""

# TOMBSTONE: MOJOLEARN_SVM_SCHED_RARY_TREE (slower than both binary trees) deleted 2026-12-30 by e997f59ff1; code recoverable at e997f59ff1^.
# Restore: git apply experiments/removed/MOJOLEARN_SVM_SCHED_RARY_TREE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SVM_SCHED_WARP_LANE0 (superseded on Apple by the fused folds of several rows a thread; slower than the trees on NVIDIA) deleted 2026-12-30 by 6f332faa9e; code recoverable at 6f332faa9e^. With it the one-block selections nothing calls since the grid solve: pinned_block_argmin / argmax, block_argext, pinned_block_argmin_argmax_tid, pinned_block_argext_tid.
# Restore: git apply experiments/removed/MOJOLEARN_SVM_SCHED_WARP_LANE0.patch; record in docs/TOMBSTONES.md.


@always_inline
def _arg_better[MAX: Bool](
    ov: Float32, ok: Int32, mv: Float32, mk: Int32
) -> Bool:
    """Does (ov, ok) beat (mv, mk)? Strict on value, smaller key on a tie."""
    var tie: Bool
    tie = ov == mv and ok < mk
    comptime if MAX:
        return ov > mv or tie
    else:
        return ov < mv or tie
