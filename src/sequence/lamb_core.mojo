# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LAMB's one step over packed tensors: its table, its bias corrections and
its launches (MOVED WORD FOR WORD, lane nn-optim 2026-11-23, from
sequence/ops_impl.mojo, so `Sequential.compile(optimizer="lamb")`
(autograd/nn_optim.mojo) runs the same body as the public LAMB optimizer
(sequence/ops_impl.mojo lamb_step_impl) and its resident route
(sequence/opt_resident.mojo) without importing the estimators' module).
The element kernels are sequence/adafactor.mojo's (OP_LAMB_*)."""
from std.memory import bitcast
from checks.numerics import ftz, identical_sqrt
from sequence.exec_trait import Exec
from sequence.opt_torch_body import torch_beta_power
from sequence.ops import (
    FP, Args, OP_FILL, OP_LAMB_APPLY_ALL, OP_LAMB_BLK, OP_LAMB_CLIP, OP_LAMB_SEGFOLD, OP_LAMB_TRUST, OP_LAMB_UPD,
)
from sequence.adafactor import AF_NORM_BLOCK

def lamb_table(offs: List[Int], mut tab: List[Float32]) raises -> Int:
    """LAMB's table (`sequence/adafactor.mojo`, THE TABLE): the nt + 1
    element offsets, then each tensor's first block index of AF_NORM_BLOCK
    values and the block count, as int32 bit patterns in float32 words
    (copied, never converted). Returns the block count."""
    var nt = len(offs) - 1
    tab.clear()
    for k in range(nt + 1):
        tab.append(bitcast[DType.float32](Int32(offs[k])))
    var nb = 0
    for k in range(nt):
        tab.append(bitcast[DType.float32](Int32(nb)))
        nb += (offs[k + 1] - offs[k] + AF_NORM_BLOCK - 1) // AF_NORM_BLOCK
    tab.append(bitcast[DType.float32](Int32(nb)))
    return nb



@always_inline
def lamb_bias(flags: Int, t: Int, b1: Float32, b2: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """(bc1, bc2, beta1^t, beta2^t): the scalars of step t (one-based), all 1.0 without bias_correction (flags bit 3).
    timm's Lamb (timm/optim/lamb.py) and Algorithm 1 of the LAMB paper (You et al., arXiv 1904.00962) divide the
    moments by 1 - beta^t, Adam's own correction, so the powers are the library's one rule (sequence/opt_torch_body.
    mojo torch_beta_power), as the GradScaler's LAMB thread takes them (autograd/amp_ops.mojo). They were a product
    carried from step to step. BITS CHANGE from step 4 on every column together."""
    if (flags & 8) == 0:
        return (Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0))
    var pw1 = torch_beta_power(b1, t)
    var pw2 = torch_beta_power(b2, t)
    return (Float32(1.0) - pw1, Float32(1.0) - pw2, pw1, pw2)



def lamb_clip[E: Exec](
    mut ex: E, G: FP, TAB: FP, partsA: FP, nrm: FP, scal: FP, nt: Int, nb: Int, max_norm: Float32,
) raises:
    """The global clip's coefficient into scal[0] (three launches, nothing
    read back): the per-tensor gradient norms in TAB's blocked order
    (op_lamb_blk, op_lamb_segfold) and ||g|| / max_norm (op_lamb_clip)."""
    var q = Args()
    q.p0 = G
    q.p2 = TAB
    q.p3 = partsA
    q.i0 = nt
    q.i2 = AF_NORM_BLOCK
    ex.launch[OP_LAMB_BLK](q, nb)
    var s = Args()
    s.p0 = partsA
    s.p1 = TAB
    s.p2 = nrm
    s.i0 = nt
    ex.launch[OP_LAMB_SEGFOLD](s, nt)
    var c = Args()
    c.p0 = nrm
    c.p1 = scal
    c.i0 = nt
    c.f0 = max_norm
    ex.launch[OP_LAMB_CLIP](c, 1)


def lamb_upd[E: Exec](
    mut ex: E, P: FP, G: FP, M: FP, V: FP, U: FP, scal: FP, n: Int, clip: Bool, flags: Int,
    b1: Float32, b2: Float32, eps: Float32, wd: Float32, bc1: Float32, bc2: Float32,
) raises:
    """The moments and the update direction of n values (op_lamb_upd, one
    launch); with `clip` the gradient is divided by scal[0] where it is
    above one."""
    var u = Args()
    u.p0 = P
    u.p1 = G
    u.p2 = M
    u.p3 = V
    u.p4 = U
    u.p5 = scal
    u.i0 = 1 if clip else 0
    u.f1 = b1
    u.f2 = b2
    u.f3 = eps
    u.f4 = wd
    u.f5 = bc1
    u.f6 = ftz(identical_sqrt(bc2))
    u.f7 = (Float32(1.0) - b1) if (flags & 4) != 0 else Float32(1.0)
    ex.launch[OP_LAMB_UPD](u, n)


def lamb_trust[E: Exec](
    mut ex: E, P: FP, U: FP, TAB: FP, partsA: FP, partsB: FP, ratio: FP, nt: Int, nb: Int, flags: Int,
) raises:
    """Every tensor's trust ratio ||p|| / ||u|| into ratio (two launches:
    op_lamb_blk over p and u, op_lamb_trust)."""
    var q = Args()
    q.p0 = P
    q.p1 = U
    q.p2 = TAB
    q.p3 = partsA
    q.p4 = partsB
    q.i0 = nt
    q.i1 = 1
    q.i2 = AF_NORM_BLOCK
    ex.launch[OP_LAMB_BLK](q, nb)
    var r = Args()
    r.p0 = partsA
    r.p1 = partsB
    r.p2 = TAB
    r.p3 = ratio
    r.i0 = flags & 1
    r.i1 = nt
    ex.launch[OP_LAMB_TRUST](r, nt)


def lamb_unit_ratio[E: Exec](mut ex: E, ratio: FP, nt: Int) raises:
    """Trust ratios of one (no weight decay and not always_adapt): one fill."""
    var f = Args()
    f.p0 = ratio
    f.f0 = Float32(1.0)
    ex.launch[OP_FILL](f, nt)


def lamb_apply[E: Exec](mut ex: E, P: FP, U: FP, ratio: FP, TAB: FP, nt: Int, n: Int, lr: Float32) raises:
    """p = p - lr (u ratio[k]) over the n values of TAB's nt tensors (op_lamb_apply_all, one launch)."""
    var ap = Args()
    ap.p0 = P
    ap.p1 = U
    ap.p2 = ratio
    ap.p3 = TAB
    ap.i0 = nt
    ap.f0 = lr
    ex.launch[OP_LAMB_APPLY_ALL](ap, n)


def lamb_core[E: Exec](
    mut ex: E, P: FP, G: FP, M: FP, V: FP, U: FP, TAB: FP,
    partsA: FP, partsB: FP, nrm: FP, ratio: FP, scal: FP,
    n: Int, nt: Int, nb: Int, flags: Int,
    lr: Float32, b1: Float32, b2: Float32, eps: Float32, wd: Float32, max_norm: Float32,
    bc1: Float32, bc2: Float32,
) raises:
    """ONE LAMB STEP over every tensor, launches only (lane gap-optimizers):
    nothing is read back. The global clip's per-tensor gradient norms and
    its coefficient on the device (op_lamb_blk, op_lamb_segfold,
    op_lamb_clip; the coefficient was folded on the host from downloaded
    norms), the moments and the update (op_lamb_upd, which applies the
    clip), the trust ratios (op_lamb_blk over p and u, op_lamb_trust) and
    the update of every tensor (op_lamb_apply_all, one launch). Buffers:
    P, G, M, V, U n floats; TAB `lamb_table`'s 2 nt + 2 words; partsA and
    partsB nb; nrm and ratio nt; scal 1. G is read, never written.
    (lane nn-blocks-pgseq, 2026-11-25: the same launches in the same order,
    each from its own piece above, which Sequential's parameter groups
    (autograd/nn_pgseq.mojo) call per run of a group's tensors.)"""
    if (flags & 16) != 0:
        lamb_clip(ex, G, TAB, partsA, nrm, scal, nt, nb, max_norm)
    lamb_core_scaled(ex, P, G, M, V, U, TAB, partsA, partsB, ratio, scal, n, nt, nb, flags, lr, b1, b2, eps, wd, bc1, bc2)


def lamb_scale_given[E: Exec](mut ex: E, scal: FP, scale: Float32) raises:
    """scal[0] = the clip's coefficient a caller took over several groups' gradients (one fill; `lamb_core_scaled`)."""
    var f = Args()
    f.p0 = scal
    f.f0 = scale
    ex.launch[OP_FILL](f, 1)


def lamb_core_scaled[E: Exec](
    mut ex: E, P: FP, G: FP, M: FP, V: FP, U: FP, TAB: FP, partsA: FP, partsB: FP, ratio: FP, scal: FP,
    n: Int, nt: Int, nb: Int, flags: Int,
    lr: Float32, b1: Float32, b2: Float32, eps: Float32, wd: Float32, bc1: Float32, bc2: Float32,
) raises:
    """`lamb_core` after its clip, which left ||g|| / max_grad_norm in scal[0] (read when flags bit 4 asks the clip).
    Lane w703a: a step over several parameter groups takes ONE coefficient over every group's gradients, as timm's Lamb
    (timm/optim/lamb.py `_get_clip_grad_norm`: the norm over every param_group) and Sequential's groups
    (autograd/nn_pgseq.mojo), then calls this per group."""
    var clip = (flags & 16) != 0
    lamb_upd(ex, P, G, M, V, U, scal, n, clip, flags, b1, b2, eps, wd, bc1, bc2)
    if wd != Float32(0.0) or (flags & 2) != 0:
        lamb_trust(ex, P, U, TAB, partsA, partsB, ratio, nt, nb, flags)
    else:
        lamb_unit_ratio(ex, ratio, nt)
    lamb_apply(ex, P, U, ratio, TAB, nt, n, lr)
