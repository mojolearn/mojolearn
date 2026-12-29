# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The kernels and the buffers of the decoder block's backward under its options (transformer/block_options.mojo): what
the Llama block's own backward (autograd/kernels/transformer.mojo) does not hold. Launched by
autograd/rules_transformer_options.mojo alone, so a block without these options launches and allocates none of them. The
arithmetic is transformer/block_adjoint.mojo's, the host's too; each kernel is one thread a word but
`bwd_layer_norm_stats_kernel`, one thread a row (its ascending sum is the forward's)."""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import ftz, identical_div, identical_mul
from sequence.layernorm import ln_fold_rows
from transformer.block_adjoint import gelu_adjoint, norm_rstd, offset_weight, rope_adjoint, softcap_adjoint
from transformer.block_options import BLOCK_OPTION_ADDRS, NORM_LAYERNORM, NORM_RMSNORM_OFFSET, BlockOptions
from transformer.impl.llama.modeling_llama import LlamaDims


def bwd_offset_weight_kernel(
    dst: MutPointer[Float32, MutAnyOrigin], weight: MutPointer[Float32, MutAnyOrigin], n_in: Int32,
):
    """The weight 1 + w that the forward of `rmsnorm_offset` multiplies by."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dst.unsafe_store(i, offset_weight(weight.unsafe_load(i)))


def bwd_layer_norm_stats_kernel(
    mean_out: MutPointer[Float32, MutAnyOrigin], rstd_out: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin], sumsq: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32, dm_in: Int32, eps_in: Float32,
):
    """A row's mean, the forward's ascending sum (`llama_norm_variant_kernel`), and its reciprocal root from the sum
    of squares the forward recorded."""
    var dm = Int(dm_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(m_in):
        return
    var acc = Float32(0.0)
    for j in range(dm):
        acc = ftz(ftz(acc) + ftz(x.unsafe_load(t * dm + j)))
    mean_out.unsafe_store(t, ftz(identical_div(acc, Float32(dm))))
    rstd_out.unsafe_store(t, norm_rstd(sumsq.unsafe_load(t), dm, eps_in))


def bwd_geglu_kernel[TANH: Bool](
    dact: MutPointer[Float32, MutAnyOrigin], dup: MutPointer[Float32, MutAnyOrigin],
    dgate: MutPointer[Float32, MutAnyOrigin], d_gated: MutPointer[Float32, MutAnyOrigin],
    up: MutPointer[Float32, MutAnyOrigin], act_out: MutPointer[Float32, MutAnyOrigin],
    gate: MutPointer[Float32, MutAnyOrigin], n_in: Int32,
):
    """act(gate) * up with GELU for SiLU: the two products of `bwd_mul2_silu_backward_kernel`, then GELU's slope."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var g = ftz(d_gated.unsafe_load(i))
    var da = ftz(identical_mul(g, ftz(up.unsafe_load(i))))
    dact.unsafe_store(i, da)
    dup.unsafe_store(i, ftz(identical_mul(g, ftz(act_out.unsafe_load(i)))))
    dgate.unsafe_store(i, gelu_adjoint[TANH](da, gate.unsafe_load(i)))


def bwd_gelu_kernel[TANH: Bool](
    dup: MutPointer[Float32, MutAnyOrigin], dact: MutPointer[Float32, MutAnyOrigin],
    up: MutPointer[Float32, MutAnyOrigin], n_in: Int32,
):
    """The ungated MLP's activation, act(up)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    dup.unsafe_store(i, gelu_adjoint[TANH](dact.unsafe_load(i), up.unsafe_load(i)))


def bwd_rope_partial_kernel(
    dst: MutPointer[Float32, MutAnyOrigin], dout: MutPointer[Float32, MutAnyOrigin],
    cos_tab: MutPointer[Float32, MutAnyOrigin], sin_tab: MutPointer[Float32, MutAnyOrigin],
    m_in: Int32, l_in: Int32, nh_in: Int32, hd_in: Int32, rd_in: Int32,
):
    """The transpose of `apply_rotary_pos_emb_kernel` whose first `rd` columns of a head alone turn; `dst` and `dout`
    [M, n_heads * head_dim], the tables [positions, rd / 2], the first token at position 0."""
    var l = Int(l_in)
    var hd = Int(hd_in)
    var rd = Int(rd_in)
    var half = rd // 2
    var width = Int(nh_in) * hd
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(m_in) * width:
        return
    var tok = i // width
    var d = (i - tok * width) % hd
    if d >= rd:
        dst.unsafe_store(i, ftz(dout.unsafe_load(i)))
        return
    var lower = d < half
    var row = (tok - (tok // l) * l) * half + (d if lower else d - half)
    var partner = ftz(dout.unsafe_load(i + half if lower else i - half))
    if not lower:
        partner = -partner
    dst.unsafe_store(i, rope_adjoint(dout.unsafe_load(i), partner, cos_tab.unsafe_load(row), sin_tab.unsafe_load(row)))


def bwd_softcap_kernel(
    d_scores: MutPointer[Float32, MutAnyOrigin], scores: MutPointer[Float32, MutAnyOrigin], n_in: Int32,
    cap_in: Float32,
):
    """The scores' gradient taken back through the cap, in place; `scores` the capped ones the forward kept."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    d_scores.unsafe_store(i, softcap_adjoint(d_scores.unsafe_load(i), scores.unsafe_load(i), ftz(cap_in)))


struct LlamaOptionStages(Movable):
    """What the options' backward writes besides the Llama block's stages: the optional tensors' gradients and the
    scratch of the options that need any (a buffer of one float for the others). Made at a block's first backward and
    kept with its `LlamaBackwardStages`; every word is written before it is read, so nothing is filled."""

    #: the optional tensors' gradients, in the addrs tail's order (transformer/block_options.mojo)
    var grads: List[DeviceBuffer[DType.float32]]
    #: 1 + w of each norm (`rmsnorm_offset`): the block's two [d_model], then q's and k's [head_dim]
    var offsets: List[DeviceBuffer[DType.float32]]
    #: a LayerNorm's partial column sums, weight and bias (sequence/layernorm_core.mojo)
    var parts_w: DeviceBuffer[DType.float32]
    var parts_b: DeviceBuffer[DType.float32]
    #: qk_norm: the gradients of q and k before their norms, and that norm's scratch
    var d_q_raw: DeviceBuffer[DType.float32]
    var d_k_raw: DeviceBuffer[DType.float32]
    var qk_dh: DeviceBuffer[DType.float32]
    var qk_dprod: DeviceBuffer[DType.float32]
    var qk_dot: DeviceBuffer[DType.float32]
    var qk_rstd: DeviceBuffer[DType.float32]
    var qk_dv: DeviceBuffer[DType.float32]
    var qk_ones: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, m: Int, dims: LlamaDims, opts: BlockOptions) raises:
        var dm = dims.d_model
        var hd = dims.head_dim
        var qw = dims.q_width()
        var kw = dims.kv_width()
        var it = dims.intermediate
        var layer = opts.norm_kind == NORM_LAYERNORM
        var sizes: List[Int] = [
            qw if opts.qkv_bias else 1, kw if opts.qkv_bias else 1, kw if opts.qkv_bias else 1,
            dm if opts.o_bias else 1,
            dm if layer else 1, dm if layer else 1,  # (a LayerNorm's column sums write a bias's, asked for or not)
            it if opts.mlp_bias else 1, dm if opts.mlp_bias else 1, it if opts.has_gate_bias() else 1,
            hd if opts.qk_norm else 1, hd if opts.qk_norm else 1,
        ]
        self.grads = List[DeviceBuffer[DType.float32]](capacity=BLOCK_OPTION_ADDRS)
        for i in range(BLOCK_OPTION_ADDRS):  # small-loop(the optional tensors)
            self.grads.append(ctx.enqueue_create_buffer[DType.float32](sizes[i]))
        var off = opts.norm_kind == NORM_RMSNORM_OFFSET
        self.offsets = List[DeviceBuffer[DType.float32]](capacity=4)
        for i in range(4):  # small-loop(the block's norms and q's and k's)
            var n = dm if i < 2 else (hd if opts.qk_norm else 1)
            self.offsets.append(ctx.enqueue_create_buffer[DType.float32](n if off else 1))
        # (the most blocks sequence/layernorm_core.mojo `layer_norm_bwd_core` cuts m rows into, in either mode)
        var rows = ln_fold_rows(m)
        var blocks = max((m + rows - 1) // rows, min(max(8192 // dm, 1), m // 1024))
        var parts = blocks * dm if layer else 1
        self.parts_w = ctx.enqueue_create_buffer[DType.float32](parts)
        self.parts_b = ctx.enqueue_create_buffer[DType.float32](parts)
        var q_cells = m * qw if opts.qk_norm else 1
        var q_rows = m * dims.n_heads if opts.qk_norm else 1
        self.d_q_raw = ctx.enqueue_create_buffer[DType.float32](q_cells)
        self.d_k_raw = ctx.enqueue_create_buffer[DType.float32](m * kw if opts.qk_norm else 1)
        self.qk_dh = ctx.enqueue_create_buffer[DType.float32](q_cells)
        self.qk_dprod = ctx.enqueue_create_buffer[DType.float32](q_cells)
        self.qk_dot = ctx.enqueue_create_buffer[DType.float32](q_rows)
        self.qk_rstd = ctx.enqueue_create_buffer[DType.float32](q_rows)
        self.qk_dv = ctx.enqueue_create_buffer[DType.float32](q_rows)
        self.qk_ones = ctx.enqueue_create_buffer[DType.float32](q_rows)
        self.qk_ones.enqueue_fill(Float32(1.0))
