# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The IDENTICAL GEMM's fold and leaf helpers that read no launch construct
(moved out of gemm/checks/gemm_identical.mojo on 2026-12-03, which imports them
back, so every importer of that file still sees them there).

One body for the device kernels, the host column and the scan bodies that
inline into both: the fold stack's depth and width, `contract_partition`
(the only place `(L, P)` is produced), `_fold_push` / `_fold_drain` (the
register fold), `_leaf_bounds` and the leaf order. They used to be copied
for the host by the deleted tools/mamba_host_gen.py (mamba/host/gen/gemm_identical_parts.mojo).

No GPU import: this module compiles into CPU host bindings unchanged.
"""
from std.sys.compile import is_defined
from gemm.checks.gemm_oracle import contract_leaf_count, contract_leaf_size
from checks.numerics import ftz


#: `ceil(log2(MAX_LEAVES)) + 1` levels, plus headroom, is the depth of the
#: register fold stack. `D = 10` at the profile cap `P = 1024`, so 12 is two
#: spare; `check_fold_stack_depth_covers_the_profile` asserts it against
#: `CONTRACT_MAX_LEAVES` rather than against this comment.
comptime GEMM_FOLD_LEVELS = 12


#: The width of the SIMD register the fold stack lives in. Must be >=
#: `GEMM_FOLD_LEVELS` and a power of two.
comptime GEMM_FOLD_SLOTS = 16


#: The fold pairs by STRIDE (`red[t] += red[t + step]`) instead of by
#: adjacent logical leaves. `core/pinned_reduce.mojo::pinned_block_sum`'s
#: shape, and the one a Phase 2b kernel gets for free by letting a thread
#: index stand in for a logical leaf index. Contract 7.2 clause 1, fixture F8.
comptime SAB_FOLD_STRIDE = is_defined["MOJOLEARN_GEMM_SABOTAGE_FOLD_STRIDE"]()


#: THE LEAF START IS ROTATED BY THE BLOCK INDEX: position `t` of the fold
#: visits logical leaf `(t + block_idx.x) mod P` instead of leaf `t`, in every
#: plan. The leaf ARITHMETIC and the tree are both untouched -- only WHICH
#: leaf stands at which tree position depends on the physical block, so the
#: same `(i, j, k)` cell folds in a different order whenever the launch puts
#: it in a different block. That is exactly what a change of batch
#: composition does, and it is the defect `check_device_is_batch_invariant`'s
#: `n: 4 vs 4096` and shared-workspace arms exist to see. Contract 7.2.2 and
#: the charter's "never of batch composition". Added 2026-08-23 for the
#: batch-composition arms; a NO-OP in every build that does not name it.
comptime SAB_LEAF_ROTATE = is_defined["MOJOLEARN_GEMM_SABOTAGE_LEAF_ROTATE"]()


def contract_partition(k: Int) -> Tuple[Int, Int]:
    """**THE ONLY PLACE `(L, P)` IS PRODUCED IN THIS FILE.** Contract 6.

    It takes `k`. There is no overload that takes `m`, `n`, a plan, a block
    size, a `DeviceContext` or a device, and every launcher below calls this
    and passes the two results through as kernel arguments. That is what
    makes "launch geometry cannot reach the arithmetic" a property of the
    call graph instead of a claim in a comment: to move a leaf boundary you
    would have to add an argument to this function, and there is exactly one
    line to look at.

    Both values come from `gemm_oracle`'s own functions -- imported, not
    re-derived -- so the kernel and the oracle cannot hold two opinions
    about the partition. A second spelling of the leaf rule would be a
    second thing that can be wrong, and the shape table already shipped one
    such re-spelling and got it wrong (`bench/gemm_shapes.mojo`'s header).
    """
    return (contract_leaf_size(k), contract_leaf_count(k))


def _fold_push(
    mut stack: SIMD[DType.float32, GEMM_FOLD_SLOTS],
    mut occ: Int,
    value: Float32,
) -> Bool:
    """Push leaf partial `t` into the balanced tree. Returns False on overflow.

    **THIS IS THE CONTRACT'S TREE, NOT AN APPROXIMATION OF IT**, and the
    argument is short enough to check.

    `occ` is a bitmask: bit `d` set means slot `d` holds a completed node of
    level `d`, which by construction covers a FULL block of `2^d` consecutive
    leaves ending just before the leaf about to be pushed. Pushing merges
    upward while the level is occupied. So a merge at level `d` combines the
    node covering `[q*2^d, (q+1)*2^d)` with the node covering
    `[(q+1)*2^d, (q+2)*2^d)` -- adjacent, ascending, in logical leaf order,
    which is `node(d+1, q/2) = node(d, 2q') + node(d, 2q'+1)`.

    An UNPAIRED leaf never merges: it sits in its slot and is combined only
    at drain time. That is the contract's CARRY -- a bit-for-bit copy with no
    arithmetic -- realized as "no instruction at all", which is the strongest
    form of it. There is no padding anywhere in this function and no `+0.0`
    is ever added.

    THE TREE IS THEREFORE A PURE FUNCTION OF `t` AND `P`, and `P` is a pure
    function of `k` (contract section 6). Nothing here reads a block size, a
    thread index, a lane width or a vendor, and there is nothing in scope
    that could.

    Proven, not argued: `check_stack_fold_is_the_contract_tree` runs this
    spelling against `gemm_oracle.fold_balanced_tree` for every `P` in
    `1 .. 2049` on hashed partials and requires bit equality at every one.

    Contract sections 5 (rows 5e, 5f), 7.2 and 7.3.
    """
    var val = value
    var placed = False
    comptime for d in range(GEMM_FOLD_LEVELS):
        if not placed:
            if ((occ >> d) & 1) == 1:
                comptime if SAB_FOLD_STRIDE:
                    # SABOTAGE: pair the far end of the level instead of the
                    # adjacent node -- `pinned_block_sum`'s stride shape.
                    val = ftz(ftz(val) + ftz(stack[GEMM_FOLD_LEVELS - 1 - d]))
                else:
                    # THE ARITHMETIC NODE. Contract 5e (both children
                    # flushed as read) and 5f (the node's own result
                    # flushed). The occupied slot holds the EARLIER leaves,
                    # so it is the left operand.
                    val = ftz(ftz(stack[d]) + ftz(val))
                occ = occ - (1 << d)
            else:
                stack[d] = val
                occ = occ + (1 << d)
                placed = True
    return placed


def _fold_drain(
    stack: SIMD[DType.float32, GEMM_FOLD_SLOTS], occ: Int
) -> Float32:
    """Combine the leftover slots into the root, LOWEST LEVEL FIRST.

    At the end of the push sequence the occupied slots are the set bits of
    `P`, and slot `d` holds the pairwise sum of a full `2^d` block. The
    contract's root is `node(D, 0)`, which unrolls as
    `full_block(d_max) + (the same construction on the remainder)` -- so the
    remainder is accumulated first and each larger block joins on its left.
    That is this loop, ascending `d`.

    **`P == 1` performs NO addition** (contract 7.3): one slot is occupied,
    `have` is False on the only iteration that fires, and the value is
    returned unchanged. The `-0.0` of section 9.2(b) survives, and this is
    the case where the rule and the "optimization" coincide, so there is
    nothing to get wrong.

    `P == 0` (`k == 0`) returns `+0.0` and the caller STORES it -- contract
    section 8 requires the value to be written, not the store to be skipped.
    """
    var have = False
    var acc = Float32(0.0)
    comptime for d in range(GEMM_FOLD_LEVELS):
        if ((occ >> d) & 1) == 1:
            if have:
                acc = ftz(ftz(stack[d]) + ftz(acc))
            else:
                acc = stack[d]
                have = True
    return acc


# ===========================================================================
# PLAN NAMES (EXECUTION PLAN ONLY -- none of these can move a bit)
# ===========================================================================
# Every plan below computes `gemm_oracle`. They differ in which thread owns
# which cell, how many threads a block has, what the grid looks like, whether
# operands are staged through threadgroup memory, what order blocks take
# tiles in, and whether the fold runs in registers, in one threadgroup
# launch, or in `D` separate global launches.
# `check_device_is_launch_invariant` requires all eight to produce the same
# bits, and that check is the reason the profile exists.


def _leaf_bounds(t: Int, leaf: Int, k: Int) -> Tuple[Int, Int]:
    """Leaf `t` covers `[t*L, min((t+1)*L, k))`. Contract sections 6 and 8.

    Only the LAST leaf is ever short and by section 6.2 none is ever empty.
    NO PADDING: the ragged leaf is masked by `pe`, never extended with zeros
    (section 8 forbids a padded operand because `0.0 * 0.0` is not inert for
    the signed-zero and NaN cases of section 9).

    `leaf` and `k` are the only inputs. That is the clause.
    """
    var pb = t * leaf
    var pe = pb + leaf
    if pe > k:
        pe = k
    return (pb, pe)


def _leaf_at_block(t: Int, p_count: Int, block: Int) -> Int:
    """The logical leaf that stands at fold position `t`. **The identity**,
    and it exists only so that `SAB_LEAF_ROTATE` has one place to break it
    in every plan: under the sabotage it is `(t + block) mod P`, `block` the
    launch block a cell was scheduled in, so that block decides its
    summation order."""
    comptime if SAB_LEAF_ROTATE:
        if p_count > 0:
            return (t + block) % p_count
    return t


def _leaf_at(t: Int, p_count: Int) -> Int:
    """`_leaf_at_block` at block 0: the leaf order of a caller that has no launch
    block (a host loop, the Mamba-1 scan body). gemm_identical.mojo's own
    `_leaf_at` passes its launch block."""
    return _leaf_at_block(t, p_count, 0)
