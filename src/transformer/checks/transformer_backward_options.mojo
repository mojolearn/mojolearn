# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host's walk of the block options' backward (transformer/block_options.mojo): the loops around
transformer/block_adjoint.mojo's bodies and sequence/layernorm.mojo's, which the device's kernels run too
(autograd/kernels/transformer_options.mojo). `transformer_block_backward_oracle` calls them under its OPTIONS parameter.
Rows, columns or words are split over the host's cores; none reads what another writes."""

from std.math import min

from checks.numerics import ftz, identical_div, identical_mul
from core.host_lanes import HostF32Ptr, host_f32_uninit, host_row_tasks
from core.host_parallel import host_parallelize
from gemm.contract import OP_NN
from gemm.host.neural_gemm import gemm_host_rows
from sequence.layernorm import ln_fold_rows, op_ln_bwd_w, op_ln_bwd_x
from sequence.ops import Args
from transformer.block_adjoint import gelu_adjoint, norm_rstd, offset_weight, rope_adjoint, softcap_adjoint
from transformer.checks.transformer_oracle import RopeTable


def bias_backward(ones: List[Float32], dc: List[Float32], m: Int, n: Int) -> List[Float32]:
    """A projection bias's gradient, the column sums of the output's: the product with a row of ones."""
    return gemm_host_rows(ones, dc, OP_NN, 1, n, m)


def offset_weights(w: List[Float32]) -> List[Float32]:
    """The weight 1 + w of `rmsnorm_offset`."""
    var y = host_f32_uninit(len(w))
    for j in range(len(w)):  # small-loop(one norm's weight, d_model words once a call)
        y[j] = offset_weight(w[j])
    return y^


def gelu_backward_into(dact: List[Float32], x: List[Float32], n: Int, tanh_form: Bool, mut dx: List[Float32]):
    """`dact` times GELU's slope at `x`."""
    dx = host_f32_uninit(n)
    var tasks = host_row_tasks(n, 40)
    var chunk = (n + tasks - 1) // tasks

    def _words(task: Int) {imm dact, imm x, mut dx, imm n, imm chunk, imm tanh_form}:
        var lo = task * chunk
        var hi = min(lo + chunk, n)
        if tanh_form:
            for i in range(lo, hi):
                dx[i] = gelu_adjoint[True](dact[i], x[i])
        else:
            for i in range(lo, hi):
                dx[i] = gelu_adjoint[False](dact[i], x[i])

    if tasks <= 1:
        _words(0)
    else:
        host_parallelize(_words, tasks)


def geglu_products_into(d_gated: List[Float32], up: List[Float32], act: List[Float32], n: Int,
                        mut dact: List[Float32], mut dup: List[Float32]):
    """act(gate) * up: each factor's gradient, the other factor times the product's."""
    dact = host_f32_uninit(n)
    dup = host_f32_uninit(n)
    var tasks = host_row_tasks(n, 6)
    var chunk = (n + tasks - 1) // tasks

    def _words(task: Int) {imm d_gated, imm up, imm act, mut dact, mut dup, imm n, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):
            var g = ftz(d_gated[i])
            dact[i] = ftz(identical_mul(g, ftz(up[i])))
            dup[i] = ftz(identical_mul(g, ftz(act[i])))

    if tasks <= 1:
        _words(0)
    else:
        host_parallelize(_words, tasks)


def softcap_backward_into(d_capped: List[Float32], scores: List[Float32], n: Int, cap: Float32,
                          mut d_scores: List[Float32]):
    """The scores' gradient taken back through the cap; `scores` the capped ones the forward kept."""
    d_scores = host_f32_uninit(n)
    var tasks = host_row_tasks(n, 12)
    var chunk = (n + tasks - 1) // tasks
    var c = ftz(cap)

    def _words(task: Int) {imm d_capped, imm scores, mut d_scores, imm n, imm chunk, imm c}:
        for i in range(task * chunk, min((task + 1) * chunk, n)):
            d_scores[i] = softcap_adjoint(d_capped[i], scores[i], c)

    if tasks <= 1:
        _words(0)
    else:
        host_parallelize(_words, tasks)


def rope_partial_backward_into(
    dout: List[Float32], n_head: Int, head_dim: Int, m: Int, l: Int, rope: RopeTable, mut dx: List[Float32],
):
    """The transposed rotation of a head's first `rope.rope_dim` columns, the others' gradient as it is; the first
    token at position 0 (the forward refused a longer call than the table)."""
    var width = n_head * head_dim
    var rd = rope.rope_dim
    var half = rd // 2
    dx = host_f32_uninit(m * width)
    var tasks = host_row_tasks(m, 8 * width)
    var chunk = (m + tasks - 1) // tasks

    def _tokens(task: Int) {imm dout, imm rope, mut dx, imm m, imm l, imm n_head, imm head_dim, imm width, imm rd, imm half, imm chunk}:
        for t in range(task * chunk, min((task + 1) * chunk, m)):
            var row = (t % l) * half
            for h in range(n_head):
                var base = t * width + h * head_dim
                for j in range(half):
                    var up = base + j + half
                    dx[base + j] = rope_adjoint(dout[base + j], ftz(dout[up]), rope.cos[row + j], rope.sin[row + j])
                    dx[up] = rope_adjoint(dout[up], -ftz(dout[base + j]), rope.cos[row + j], rope.sin[row + j])
                for j in range(rd, head_dim):
                    dx[base + j] = ftz(dout[base + j])

    if tasks <= 1:
        _tokens(0)
    else:
        host_parallelize(_tokens, tasks)


@always_inline
def _at(values: List[Float32]) -> HostF32Ptr:
    """A list's words as an operation's argument (`Args`): the one place this file takes an address. The caller holds
    the list past the loops that read it."""
    return HostF32Ptr(unsafe_from_address=Int(values.unsafe_ptr()))


def layer_norm_backward_into(
    dy: List[Float32], x: List[Float32], w: List[Float32], sumsq: List[Float32], m: Int, dm: Int, eps: Float32,
    mut dx: List[Float32], mut dw: List[Float32], mut db: List[Float32],
):
    """`norm = "layernorm"`: x's, the weight's and the bias's gradients. The forward's mean (its ascending sum) and
    root a row, then sequence/layernorm.mojo's bodies over the same rows and blocks as
    sequence/layernorm_core.mojo `layer_norm_bwd_core` launches on the device."""
    var mean = host_f32_uninit(m)
    var rstd = host_f32_uninit(m)
    dx = host_f32_uninit(m * dm)
    dw = host_f32_uninit(dm)
    db = host_f32_uninit(dm)
    var rows = Args()
    rows.p0 = _at(dy)
    rows.p1 = _at(x)
    rows.p2 = _at(w)
    rows.p3 = _at(dx)
    rows.p4 = _at(mean)
    rows.p5 = _at(rstd)
    rows.i0 = dm
    rows.i1 = 1
    var tasks = host_row_tasks(m, 16 * dm)
    var chunk = (m + tasks - 1) // tasks

    def _rows(task: Int) {imm rows, imm x, imm sumsq, imm m, imm dm, imm eps, imm chunk}:
        for t in range(task * chunk, min((task + 1) * chunk, m)):
            var acc = Float32(0.0)
            for j in range(dm):
                acc = ftz(ftz(acc) + ftz(x[t * dm + j]))
            rows.p4.unsafe_store(t, ftz(identical_div(acc, Float32(dm))))
            rows.p5.unsafe_store(t, norm_rstd(sumsq[t], dm, eps))
            op_ln_bwd_x(t, rows)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)

    var block = ln_fold_rows(m)
    var blocks = (m + block - 1) // block
    var parts_w = host_f32_uninit(blocks * dm)
    var parts_b = host_f32_uninit(blocks * dm)
    var cols = rows
    cols.p2 = _at(dw)
    cols.p3 = _at(db)
    cols.p6 = _at(parts_w)
    cols.p7 = _at(parts_b)
    cols.i1 = m
    if blocks > 1:
        cols.i2 = blocks
        cols.i3 = block
    var units = blocks * dm
    var ctasks = host_row_tasks(units, 6 * min(block, m))
    var cchunk = (units + ctasks - 1) // ctasks

    def _columns(task: Int) {imm cols, imm units, imm cchunk}:
        for u in range(task * cchunk, min((task + 1) * cchunk, units)):
            op_ln_bwd_w(u, cols)

    if ctasks <= 1:
        _columns(0)
    else:
        host_parallelize(_columns, ctasks)
    if blocks > 1:
        cols.i4 = 1
        for j in range(dm):  # small-loop(d_model columns of a few block sums each)
            op_ln_bwd_w(j, cols)
    _ = mean^
    _ = rstd^
    _ = parts_w^
    _ = parts_b^
