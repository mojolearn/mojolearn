# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`ignore_index` for the fused LM head's token cross-entropy (OPS_LM_HEAD_V2, autograd/lm_head_v2_op.mojo) (lane
p090n-bytelm2, 2026-12-01).

PyTorch's `CrossEntropyLoss(ignore_index=-100)`: a target equal to ignore_index trains nothing, and the mean is over
the kept targets. A Sequential compiled with `loss="token_cross_entropy"` takes compile's ignore_index. The masked
form is chosen by what the caller ASKED (lane p090n-sambafix): compile GIVEN an ignore_index for token_cross_entropy
sets the token mask word of its loss words (autograd/nn_losses3_ops.mojo NN_LOSS_MARK), read once a fit by
model_fit_setup into FitConfig.token_ignore; the ids are never scanned on the host. A model compiled without it
runs the head exactly as before, and nothing here is reached. The kept count is computed on the device inside the
masked form (`lmi_leaf_body`, the fold below).

THE MASKED FORM, run after the head's own forward (which is left unchanged): per row, an ignored row's loss becomes
+0.0 and its denominator +inf (`lmi_mask_body`), so the VJP's probability exp(shifted) / denominator is +0.0 and its
dlogit row is zero (an ignored code names no vocabulary entry, so there is no one-hot either). The loss is then the
head's own fixed fold of the row losses (leaves of LM_HEAD_V2_LOSS_LEAF rows ascending from +0.0, the balanced tree
over the leaves, training/chunked_lm_head_v2.mojo), carried beside the kept-row count, divided by the count instead
of the rows. The VJP divides each dlogit by the rows (training/chunked_lm_head_panel_math.mojo
lmhead_gp_dlogit_body), so the masked VJP passes the upstream factor `upstream * (rows / kept)` in place of the
upstream (`lmi_factor_body`). All rows ignored gives PyTorch's values: the loss NaN (its mean's 0 / 0, written as the
one quiet NaN word) and every gradient +0.0 (the factor is +0.0 when no row is kept).

One body per operation: the mask, leaf, level, finish and factor bodies below are the device kernels' and the host
column's. The kept count is a float sum of ones, exact below 2^24 rows (`lmi_check`).

Storage: one tape reservation a call of the masked form (`lmi_scratch_floats`): [kept, factor, leaf partials (two
words a leaf), level partials]. No module state.
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.math import inf
from sequence.ops import FP
from sequence.exec_device import DeviceExec
from checks.numerics import ftz, identical_div, identical_mul
from core.canonical_nan import canonicalize_nan
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from training.chunked_lm_head_v2 import LM_HEAD_V2_LOSS_LEAF, LM_HEAD_V2_TPB

comptime _F = MutPointer[Float32, MutAnyOrigin]
#: the kept count is a float sum of ones: exact up to 2^24
comptime LMI_MAX_ROWS = 16777216


@always_inline
def _fp(p: FP) -> _F:
    return _F(unsafe_from_address=Int(p))


def _leaves(rows: Int) -> Int:
    return (rows + LM_HEAD_V2_LOSS_LEAF - 1) // LM_HEAD_V2_LOSS_LEAF


def lmi_scratch_floats(rows: Int) -> Int:
    """The masked form's storage: [kept, factor], two words a leaf, two words a first-level node."""
    var leaves = _leaves(rows)
    return 2 + 2 * leaves + 2 * ((leaves + 1) // 2)


def lmi_check(rows: Int) raises:
    if rows > LMI_MAX_ROWS:
        raise Error("ValueError: token_cross_entropy with ignored targets takes at most " + String(LMI_MAX_ROWS)
                    + " tokens a batch; got " + String(rows))


# ---------------------------------------------------------------- bodies
@always_inline
def lmi_mask_body(row: Int, row_loss: _F, denom: _F, codes: _F, ignore: Float32):
    """An ignored row: loss +0.0, denominator +inf (its dlogits become +0.0 in the VJP)."""
    if codes.unsafe_load(row) == ignore:
        row_loss.unsafe_store(row, Float32(0.0))
        denom.unsafe_store(row, inf[DType.float32]())


@always_inline
def lmi_leaf_body(j: Int, part: _F, row_loss: _F, codes: _F, ignore: Float32, rows: Int):
    """Leaf j: its rows' losses ascending from +0.0 (the head's leaf fold) and its kept-row count."""
    var lo = j * LM_HEAD_V2_LOSS_LEAF
    var hi = min(lo + LM_HEAD_V2_LOSS_LEAF, rows)
    var acc = Float32(0.0)
    var kept = Float32(0.0)
    for row in range(lo, hi):  # small-loop(a leaf's rows, ascending): the fixed fold
        acc = ftz(acc + row_loss.unsafe_load(row))
        if codes.unsafe_load(row) != ignore:
            kept = kept + Float32(1.0)
    part.unsafe_store(2 * j, acc)
    part.unsafe_store(2 * j + 1, kept)


@always_inline
def lmi_level_body(q: Int, dst: _F, src: _F, width: Int):
    """Tree node q of a level of `width` (loss, count) pairs: the head's pair `ftz(ftz(l) + ftz(r))` on the losses,
    an exact sum on the counts; an odd tail carried bit for bit."""
    if 2 * q + 1 < width:
        dst.unsafe_store(2 * q, ftz(ftz(src.unsafe_load(4 * q)) + ftz(src.unsafe_load(4 * q + 2))))
        dst.unsafe_store(2 * q + 1, src.unsafe_load(4 * q + 1) + src.unsafe_load(4 * q + 3))
    else:
        dst.unsafe_store(2 * q, src.unsafe_load(4 * q))
        dst.unsafe_store(2 * q + 1, src.unsafe_load(4 * q + 1))


@always_inline
def lmi_finish_body(loss: _F, kept: _F, total: Float32, count: Float32):
    """loss = the kept rows' mean; kept[0] = their count (the VJP's factor reads it)."""
    kept.unsafe_store(0, count)
    # Every row ignored: count 0, total +0.0, so 0 / 0, whose word is the hardware's (x86-64 0xFFC00000, NVIDIA
    # 0x7FFFFFFF, arm64 and Metal 0x7FC00000). Published as the one quiet NaN word (2026-12-17); one compare.
    loss.unsafe_store(0, canonicalize_nan(ftz(identical_div(ftz(total), count))))


@always_inline
def lmi_factor_body(factor: _F, kept: _F, upstream: _F, rows: Int):
    """factor[0] = upstream * (rows / kept): the VJP divides each dlogit by the rows. Every row ignored (kept 0):
    factor +0.0, so every gradient is +0.0, PyTorch's values (its nll_loss backward leaves ignored rows at zero);
    rows / 0 = +inf times the zero dlogit rows made 0 * inf, a hardware NaN word in every gradient. One compare."""
    var count = kept.unsafe_load(0)
    if count == Float32(0.0):
        factor.unsafe_store(0, Float32(0.0))
        return
    factor.unsafe_store(0, ftz(identical_mul(upstream.unsafe_load(0),
                                             ftz(identical_div(Float32(rows), count)))))


# ---------------------------------------------------------------- device
def _grid(n: Int) -> Int:
    return (n + LM_HEAD_V2_TPB - 1) // LM_HEAD_V2_TPB


def _lmi_mask_kernel(row_loss: _F, denom: _F, codes: _F, ignore: Float32, rows_in: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(rows_in):
        return
    lmi_mask_body(i, row_loss, denom, codes, ignore)


def _lmi_leaf_kernel(loss: _F, kept: _F, part: _F, row_loss: _F, codes: _F, ignore: Float32, rows_in: Int32):
    """One thread per leaf; a single leaf writes the mean."""
    var rows = Int(rows_in)
    var leaves = _leaves(rows)
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= leaves:
        return
    lmi_leaf_body(j, part, row_loss, codes, ignore, rows)
    if leaves == 1:
        lmi_finish_body(loss, kept, part.unsafe_load(0), part.unsafe_load(1))


def _lmi_level_kernel(loss: _F, kept: _F, dst: _F, src: _F, width_in: Int32):
    """One tree level, one thread per output node; the level that leaves one node writes the mean."""
    var width = Int(width_in)
    var out_width = (width + 1) // 2
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= out_width:
        return
    lmi_level_body(q, dst, src, width)
    if out_width == 1:
        lmi_finish_body(loss, kept, dst.unsafe_load(0), dst.unsafe_load(1))


def _lmi_factor_kernel(factor: _F, kept: _F, upstream: _F, rows_in: Int32):
    """One scalar: the VJP's upstream factor."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= 1:
        return
    lmi_factor_body(factor, kept, upstream, Int(rows_in))


def lm_head_ignore_forward_device(
    ex: DeviceExec, codes: FP, denom: FP, row_loss: FP, loss: FP, scratch: FP, rows: Int, ignore: Float32,
) raises:
    """The masked form after the head's forward (module note), queued on the executor's context (no wait: every
    buffer is executor or tape storage). `scratch` holds lmi_scratch_floats(rows) words."""
    var ctx = ex.ctx.copy()
    var leaves = _leaves(rows)
    var kept = _fp(scratch)
    var a = _F(unsafe_from_address=Int(scratch) + 4 * 2)
    var b = _F(unsafe_from_address=Int(scratch) + 4 * (2 + 2 * leaves))
    ctx.enqueue_function[_lmi_mask_kernel](_fp(row_loss), _fp(denom), _fp(codes), ignore, Int32(rows),
                                           grid_dim=_grid(rows), block_dim=LM_HEAD_V2_TPB)
    ctx.enqueue_function[_lmi_leaf_kernel](_fp(loss), kept, a, _fp(row_loss), _fp(codes), ignore, Int32(rows),
                                           grid_dim=_grid(leaves), block_dim=LM_HEAD_V2_TPB)
    var width = leaves
    var from_a = True
    while width > 1:  # driver-loop: over the loss tree's levels
        var out_width = (width + 1) // 2
        if from_a:
            ctx.enqueue_function[_lmi_level_kernel](_fp(loss), kept, b, a, Int32(width),
                                                    grid_dim=_grid(out_width), block_dim=LM_HEAD_V2_TPB)
        else:
            ctx.enqueue_function[_lmi_level_kernel](_fp(loss), kept, a, b, Int32(width),
                                                    grid_dim=_grid(out_width), block_dim=LM_HEAD_V2_TPB)
        from_a = not from_a
        width = out_width


def lm_head_ignore_factor_device(ex: DeviceExec, factor: FP, kept: FP, upstream: FP, rows: Int) raises:
    """The VJP's upstream factor (module note), queued; the VJP then runs with `factor` as its upstream."""
    var ctx = ex.ctx.copy()
    ctx.enqueue_function[_lmi_factor_kernel](_fp(factor), _fp(kept), _fp(upstream), Int32(rows),
                                             grid_dim=1, block_dim=1)


# ---------------------------------------------------------------- host
def lm_head_ignore_forward_host(
    codes: FP, denom: FP, row_loss: FP, loss: FP, scratch: FP, rows: Int, ignore: Float32,
) raises:
    """The device form's words on the host: rows and leaves split across cores, the tree levels in order."""
    var c = _fp(codes)
    var d = _fp(denom)
    var rl = _fp(row_loss)
    var leaves = _leaves(rows)
    var kept = _fp(scratch)
    var a = _F(unsafe_from_address=Int(scratch) + 4 * 2)
    var b = _F(unsafe_from_address=Int(scratch) + 4 * (2 + 2 * leaves))
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(k: Int) {imm c, imm d, imm rl, imm ignore, imm chunk, imm rows}:
        var lo = k * chunk
        for row in range(lo, min(lo + chunk, rows)):
            lmi_mask_body(row, rl, d, c, ignore)

    host_parallelize(_rows, tasks)
    var leaf_tasks = host_predict_task_count_work(leaves, rows)
    var leaf_chunk = host_predict_chunk(leaves, leaf_tasks)

    def _leaf(k: Int) {imm a, imm rl, imm c, imm ignore, imm leaf_chunk, imm leaves, imm rows}:
        var lo = k * leaf_chunk
        for j in range(lo, min(lo + leaf_chunk, leaves)):
            lmi_leaf_body(j, a, rl, c, ignore, rows)

    host_parallelize(_leaf, leaf_tasks)
    if leaves == 1:
        lmi_finish_body(_fp(loss), kept, a.unsafe_load(0), a.unsafe_load(1))
        return
    var width = leaves
    var from_a = True
    while width > 1:  # small-loop(tree levels): the fixed fold
        var out_width = (width + 1) // 2
        for q in range(out_width):  # small-loop(a tree level's nodes): the fixed fold
            if from_a:
                lmi_level_body(q, b, a, width)
            else:
                lmi_level_body(q, a, b, width)
        from_a = not from_a
        width = out_width
    var root = a if from_a else b
    lmi_finish_body(_fp(loss), kept, root.unsafe_load(0), root.unsafe_load(1))


def lm_head_ignore_factor_host(factor: FP, kept: FP, upstream: FP, rows: Int):
    """The device factor's word on the host."""
    lmi_factor_body(_fp(factor), _fp(kept), _fp(upstream), rows)
