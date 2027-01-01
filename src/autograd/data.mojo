# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Epoch order and batch assembly for tape trainers, one seed for every vendor.

The epoch order is the trainers' existing device permutation (OP_MLP_PERM,
sequence/mlp.mojo): six Feistel rounds keyed by mlp_epoch_key(seed, epoch),
cycle-walked into [0, n). Every thread computes its position's row alone,
with integers only, so the order is a pure function of (seed, epoch, n) and
the launch is parallel over positions. This module launches that operation
with its own arguments rather than a copy of it, so an order built here is
the MLP's and the recurrent trainer's order bit for bit.

Batch assembly reuses OP_GATHER_ROWS (sequence/ops.mojo), one thread per
(row, column) of the batch. Row indices travel as float32 words, as they
always have in these trainers, so n is below 2^24.

Dropout lives on the tape (Tape.dropout); its stream is documented in
autograd/data_ops.mojo.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from sequence.act_values import ACT_IDENTITY
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_ACT, OP_GATHER_ROWS, OP_MLP_PERM, OP_SEQ_IOTA
from sequence.mlp import mlp_epoch_key, mlp_perm_args

# Row indices are float32 words: every integer below 2^24 is exact.
comptime DATA_MAX_ROWS = 1 << 24

# Lane ag-pass5-composed (2026-10-19, PASS5_IDEAS idea 6), default on: a
# trainer whose permuted training set fits GATHER_EPOCH_MAX_BYTES gathers
# it once per epoch (gather_epoch) and reads each batch as a contiguous
# slice of that copy, instead of one gather launch a batch. Bits: identical
# by construction (op_gather_rows copies the same words in both layouts;
# a batch slice holds the rows the batch gather would have written).
# Launches: one a batch fewer, plus one an epoch (none after the first
# epoch of an unshuffled fit).
# TOMBSTONE: MOJOLEARN_AUTOGRAD_GATHER_EPOCH_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at f96a014a39.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_GATHER_EPOCH_OFF.patch; record in docs/TOMBSTONES.md.
# AUTOGRAD_GATHER_EPOCH stays a constant for autograd/model.mojo and sequence/mlp_fit.mojo.
comptime AUTOGRAD_GATHER_EPOCH = True
# The copy doubles the resident training set (X and y are already on the
# executor). A memory rule, not a shape rule: 1 GiB of extra storage is a
# small part of every supported device's memory (Apple unified memory from
# 16 GB, NVIDIA and AMD data-center cards from 24 GB) and leaves the
# allocator's headroom for the model; above it the per-batch gather keeps
# the footprint flat.
comptime GATHER_EPOCH_MAX_BYTES = 1 << 30


def _check_rows(n: Int) raises:
    if n < 1 or n >= DATA_MAX_ROWS:
        raise Error("row count must be in [1, 2^24)")


def permutation[E: Exec](mut ex: E, seed: UInt64, epoch: Int, n: Int, dst_idx: FP) raises:
    """Write epoch `epoch`'s order of rows 0..n-1 into dst_idx (n float32 words).

    The order depends only on (seed, epoch, n): the same on every executor
    and every run, and a different order for each epoch.
    """
    _check_rows(n)
    if epoch < 0:
        raise Error("epoch must be >= 0")
    ex.launch[OP_MLP_PERM](mlp_perm_args(n, mlp_epoch_key(seed, epoch), dst_idx), n)


def epoch_order[E: Exec](
    mut ex: E, shuffle: Bool, seed: UInt64, epoch: Int, n: Int, dst_idx: FP,
) raises:
    """permutation() when shuffle is set, else rows in order (0, 1, ..., n-1)."""
    if shuffle:
        permutation(ex, seed, epoch, n, dst_idx)
        return
    _check_rows(n)
    var a = Args()
    a.p0 = dst_idx
    ex.launch[OP_SEQ_IOTA](a, n)


def gather_rows[E: Exec](
    mut ex: E, X: FP, idx: FP, start: Int, count: Int, D: Int, dst: FP,
) raises:
    """dst[r, c] = X[idx[start + r], c] for r < count, c < D (row-major, D columns).

    Assembles a batch from an epoch order: `idx` holds row numbers as
    float32 words (permutation, epoch_order), `X` the full row-major data.
    """
    if count < 1 or D < 1 or start < 0:
        raise Error("gather_rows needs count >= 1, D >= 1 and start >= 0")
    var a = Args()
    a.p0 = X
    a.p1 = idx
    a.p2 = dst
    a.i0 = count
    a.i1 = D
    a.i2 = start
    ex.launch[OP_GATHER_ROWS](a, count * D)


def flush_rows[E: Exec](mut ex: E, x: FP, count: Int) raises:
    """`x[0:count]`, a fit's own copy of its rows, with every subnormal word a zero of its sign: what a gather stores
    (op_gather_rows loads each word flushed), done once where the rows lie for a fit that reads them in place. One
    element-wise launch a fit, in place (op_act of the identity); none in `fast`, which flushes nothing. Never given
    storage the fit does not own."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        var a = Args()
        a.p0 = x
        a.p1 = x
        a.i0 = ACT_IDENTITY
        ex.launch[OP_ACT](a, count)


def gather_epoch_fits(n: Int, width: Int) -> Bool:
    """Whether a permuted copy of n rows of `width` float32 words (the
    features plus the targets) stays within GATHER_EPOCH_MAX_BYTES."""
    return n >= 1 and width >= 1 and n <= GATHER_EPOCH_MAX_BYTES // (4 * width)


def gather_epoch[E: Exec](
    mut ex: E, X: FP, Y: FP, idx: FP, n: Int, D: Int, O: Int, Xp: FP, Yp: FP,
) raises:
    """Xp[r, c] = X[idx[r], c] (D columns) and Yp[r, o] = Y[idx[r], o]
    (O columns) for every r < n, in one launch (OP_GATHER_ROWS's two-gather
    form). Batch b of the epoch is then rows [b B, b B + B) of Xp and Yp."""
    if n < 1 or D < 1 or O < 1:
        raise Error("gather_epoch needs n >= 1, D >= 1 and O >= 1")
    var a = Args()
    a.p0 = X
    a.p1 = idx
    a.p2 = Xp
    a.p3 = Y
    a.p4 = Yp
    a.i0 = n
    a.i1 = D
    a.i2 = 0
    a.i3 = O
    ex.launch[OP_GATHER_ROWS](a, n * (D + O))
