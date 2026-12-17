# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host's choice of the per-kind loss kernel: each elementwise loss kind is its own launch code
(autograd/loss_ops.mojo OP_LS_KIND_FWD / _DP / _DY + kind, autograd/fold_ops.mojo OP_AGS_LOSS_PART / _DP / _DY +
kind), because Apple's shader compiler does not finish a kernel that picks its loss formula by a run-time kind
(docs/MODULAR_ASKS.md). The kind is read once per launch here, on the host, never per element; every column
(host, NVIDIA, AMD, Apple) takes the same code and the same words.

Each function below instantiates its launch for every elementwise kind (a compile-time loop), so a build of any
caller compiles every kind's kernel, and the GPU check that launches every kind sees one that cannot be built.
An unknown kind raises (the callers refused it before, ls_check_param)."""
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.loss_ops import OP_LS_KIND_FWD, OP_LS_KIND_DP, OP_LS_KIND_DY, LS_KIND_SLOTS, LS_MSE, LS_BCE_LOGITS
from autograd.nn_losses import LS_SMOOTH_L1
from autograd.nn_losses2 import LS2_LAST
from autograd.fold_ops import OP_AGS_LOSS_PART, OP_AGS_LOSS_DP, OP_AGS_LOSS_DY


@always_inline
def ls_kind_has_kernel[K: Int]() -> Bool:
    """The elementwise kinds: 1..4 (mse, mae, huber, bce_with_logits) and 8..LS2_LAST (codes 5..7 are not
    elementwise: 5 and 6 deleted, 7 the row cross-entropy)."""
    return (K >= LS_MSE and K <= LS_BCE_LOGITS) or (K >= LS_SMOOTH_L1 and K <= LS2_LAST)


def _unknown(kind: Int) raises:
    raise Error("unknown elementwise loss kind " + String(kind))


def ls_launch_terms[E: Exec](mut ex: E, kind: Int, a: Args, n: Int) raises:
    """The terms launch of `kind` (OP_LS_KIND_FWD + kind): p0 prediction, p1 target, p2 terms, f0 delta."""
    comptime assert LS2_LAST < LS_KIND_SLOTS, "a loss kind past the per-kind code slots"
    comptime for K in range(1, LS_KIND_SLOTS):
        comptime if ls_kind_has_kernel[K]():
            if kind == K:
                ex.launch[OP_LS_KIND_FWD + K](a, n)
                return
    _unknown(kind)


def ls_launch_vjp[E: Exec](mut ex: E, kind: Int, operand: Int, a: Args, n: Int) raises:
    """The terms' VJP of `kind` for `operand` (0 the prediction: OP_LS_KIND_DP + kind; 1 the target:
    OP_LS_KIND_DY + kind): p0 prediction, p1 target, p2 upstream, p3 destination, f0 delta."""
    comptime for K in range(1, LS_KIND_SLOTS):
        comptime if ls_kind_has_kernel[K]():
            if kind == K:
                if operand == 0:
                    ex.launch[OP_LS_KIND_DP + K](a, n)
                else:
                    ex.launch[OP_LS_KIND_DY + K](a, n)
                return
    _unknown(kind)


def ls_launch_fold_part[E: Exec](mut ex: E, kind: Int, a: Args, n: Int) raises:
    """The loss fold's leaf launch of `kind` (OP_AGS_LOSS_PART + kind; autograd/fold.mojo loss_fold's slots)."""
    comptime for K in range(1, LS_KIND_SLOTS):
        comptime if ls_kind_has_kernel[K]():
            if kind == K:
                ex.launch[OP_AGS_LOSS_PART + K](a, n)
                return
    _unknown(kind)


def ls_launch_fold_vjp[E: Exec](mut ex: E, kind: Int, operand: Int, a: Args, n: Int) raises:
    """The reduced loss's one-launch VJP of `kind` for `operand` (OP_AGS_LOSS_DP / _DY + kind): p0 prediction,
    p1 target, p2 the upstream word, p3 destination, f0 delta, f1 the fold factor."""
    comptime for K in range(1, LS_KIND_SLOTS):
        comptime if ls_kind_has_kernel[K]():
            if kind == K:
                if operand == 0:
                    ex.launch[OP_AGS_LOSS_DP + K](a, n)
                else:
                    ex.launch[OP_AGS_LOSS_DY + K](a, n)
                return
    _unknown(kind)
