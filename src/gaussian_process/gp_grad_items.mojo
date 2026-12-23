# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`gp_lml_gradient_fold`'s statements as items, ONE definition for the device
(`gaussian_process/estimator.mojo::gpr_lml_grad`) and the host column
(`gaussian_process/host/gp_theta.mojo`), cpu-gpu-cleanup c-gp-kernel
(2026-10-02): the GPU binding downloaded every dK_p and folded on the host.

For parameter p, the rows are cut into GP_GRAD_ROWS-row blocks; block b's
chain is the old chain's statements over its rows (i ascending, then j
ascending, `w = fma(alpha_i, alpha_j, -Kinv[i, j])`, `acc = fma(w,
dK_p[j, i], acc)`, seeded +0.0, every value through `ftz`); the block
partials are then added ascending (`ftz(acc + part)`) and scaled by 0.5
(`identical_mul`). The same words on every column."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_mul, identical_mul_add
from gaussian_process.gp_leaf_cells import (
    GP_K_EXPSINE, GP_K_PAIRWISE, GP_K_POW, GP_K_RATQUAD, gp_leaf_table_words,
)

comptime _P = MutPointer[Float32, MutAnyOrigin]

#: fam2-kernel-gp (2026-10-04), IDENTICAL, ON by default (FAST keeps 16-row blocks): one
#: thread per (parameter, ROW) instead of one per (parameter, 16 rows). A
#: thread's chain was 16 n fused multiply-adds and a parameter had only n / 16
#: threads (125 at n = 2000), every optimizer evaluation; now n threads of n
#: steps each, and the partials (n per parameter) are added ascending as
#: before. BITS MOVE (the block boundaries are the fold order). The device
#: kernels and the host column (`host/gp_theta.mojo`) both read
#: `GP_GRAD_ROWS` from this file, so NVIDIA, AMD, Apple and the host column
#: change together. Shorter chains: the rounding error bound only shrinks.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, no A/B recorded beside the defaults) deleted 2026-11-15 by lane/expdel2-19-kernel (non-owner; owner expdel2-37-series) in this file; code recoverable at d55d80a7d4.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-19-kernel.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_GP_GRAD_ROWFOLD_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at e53df78bab.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GP_GRAD_ROWFOLD_OFF.patch; record in docs/TOMBSTONES.md.
comptime GP_IDN_GRAD_ROWFOLD = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
# TOMBSTONE: MOJOLEARN_IDN_GP_GRAD_ROWS4 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 0deab16a32.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GP_GRAD_ROWS4.patch; record in docs/TOMBSTONES.md.
comptime _GP_GRAD_ROWS_ON = 1
comptime GP_GRAD_ROWS = _GP_GRAD_ROWS_ON if GP_IDN_GRAD_ROWFOLD else 16


@always_inline
def gp_grad_blocks(n: Int) -> Int:
    return (n + GP_GRAD_ROWS - 1) // GP_GRAD_ROWS if n > 0 else 0


def gp_grad_part_item(t: Int, dual: _P, kinv: _P, dk: _P, n: Int, nb: Int, part: _P):
    """Item t = p * nb + b: parameter p's chain over row block b."""
    var p = t // nb
    var b = t - p * nb
    var base = p * n * n
    var lo = b * GP_GRAD_ROWS
    var hi = min(lo + GP_GRAD_ROWS, n)
    var acc = Float32(0.0)
    for i in range(lo, hi):
        var ai = ftz(dual.unsafe_load(i))
        for j in range(n):
            var w = ftz(identical_mul_add(ai, ftz(dual.unsafe_load(j)), ftz(-kinv.unsafe_load(i * n + j))))
            acc = ftz(identical_mul_add(w, ftz(dk.unsafe_load(base + j * n + i)), acc))
    part.unsafe_store(t, acc)


def gp_grad_fin_item(p: Int, part: _P, nb: Int, half: Float32, dst: _P):
    """Parameter p's partials added ascending, times `half` (0.5)."""
    var acc = Float32(0.0)
    for b in range(nb):
        acc = ftz(acc + part.unsafe_load(p * nb + b))
    dst.unsafe_store(p, ftz(identical_mul(half, acc)))


# the kernel tree's node kinds (gaussian_process/host/gp_theta.mojo's _K_*)
comptime GP_KIND_RBF = 2
comptime GP_KIND_MATERN = 3
comptime GP_KIND_SUM = 4
comptime GP_KIND_PROD = 5


# A NODE'S FREE FLAG (lane w737): 0 fixed; 1 every hyperparameter free; of a node with several table entries, 2 the
# first alone and 3 the second alone (a RationalQuadratic with one of its two bounds "fixed", a PairwiseKernel, whose
# entries after gamma are settings).
comptime GP_FREE_ALL = 1
comptime GP_FREE_FIRST = 2
comptime GP_FREE_SECOND = 3


@always_inline
def gp_free_first(flag: Int) -> Int:
    """The first free table entry of a node."""
    return 1 if flag == GP_FREE_SECOND else 0


@always_inline
def gp_free_entries(kind: Int, ls_len: Int, flag: Int) -> Int:
    """How many theta entries a node contributes."""
    if flag == 0:
        return 0
    if flag == GP_FREE_ALL and gp_leaf_table_words(kind) != 0:
        return ls_len
    return 1


def gp_free_count(
    kinds: List[Int32], ls_len: List[Int32], free: List[Int32]
) raises -> Int:
    """The number of theta entries: 1 per free CONST or WHITE leaf, `ls_len`
    per free RBF or MATERN leaf, the free table entries of a table leaf.
    Refuses a flag list the two sides of the binding disagree about, by
    name."""
    if len(free) != len(kinds) or len(ls_len) != len(kinds):
        raise Error(
            "gpr_lml_grad: the free-flag list holds "
            + String(len(free))
            + " entries for a kernel of "
            + String(len(kinds))
            + " postfix nodes; one flag per node is required"
        )
    var n = 0
    for t in range(len(kinds)):
        var f = Int(free[t])
        var k = Int(kinds[t])
        var pair = k == GP_K_RATQUAD or k == GP_K_EXPSINE
        if f < 0 or f > GP_FREE_SECOND or (f > GP_FREE_ALL and not pair and not (
                k == GP_K_PAIRWISE and f == GP_FREE_FIRST)) or (f == GP_FREE_ALL and k == GP_K_PAIRWISE):
            raise Error(
                "gpr_lml_grad: node " + String(t) + " of kind " + String(k)
                + " has free flag " + String(f) + "; a flag is 0 (fixed) or 1"
                " (free), and 2 or 3 where one of several values is free"
            )
        if f == 0:
            continue
        if k == GP_KIND_SUM or k == GP_KIND_PROD or k == GP_K_POW:
            raise Error(
                "gpr_lml_grad: node " + String(t) + " is an operator"
                " marked free; only leaves carry hyperparameters"
            )
        n += gp_free_entries(k, Int(ls_len[t]), f)
    return n


