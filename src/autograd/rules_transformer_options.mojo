# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The decoder block's backward under its options (transformer/block_options.mojo; lane w1088b): every norm and MLP, the
biases, qk_norm, a rope_dim below head_dim and attn_softcap.

One tape a call, as autograd/rules_transformer.mojo records the Llama block, with the options' nodes where the forward has
them (transformer/impl/llama/modeling_llama.mojo):

    x -> norm1 -> q, k, v (+ b) -> qk norm -> rope -> attention (softcap) -> o (+ b) -> + x
      -> norm2 -> [gate,] up (+ b) -> act -> down (+ b) -> + residual1

Every launch the Llama block has is that file's rule, called from here (`base`), with its fan-in order and its residual
joins; what an option adds is a rule below over autograd/kernels/transformer_options.mojo. `llama_block_backward` is the
entry: a block without these options goes straight to `llama_decoder_layer_backward_autograd`, which knows nothing of this
file, for the cost of `BlockOptions.trains`' compares."""

from max.gpu.host import DeviceBuffer, DeviceContext

from autograd.kernels.transformer import (
    BWD_TPB, IDN_BWD_ENTRY_ALIAS, LlamaBackwardStages, bwd_rms_norm_routed,
)
from autograd.kernels.transformer_options import (
    LlamaOptionStages, bwd_geglu_kernel, bwd_gelu_kernel, bwd_layer_norm_stats_kernel, bwd_offset_weight_kernel,
    bwd_rope_partial_kernel,
)
from autograd.refuse_scan import DeferredNonfiniteScan
from autograd.rules_transformer import (
    TF_ATTENTION, TF_DX_PLAIN, TF_DX_TMP0, TF_DX_TMP0_ADD2, TF_DX_TMP1, TF_DX_TMP2_ADD3, TF_LINEAR, TF_RESIDUAL,
    TF_RMS_NORM_INPUT, TF_RMS_NORM_POST, TF_ROPE, TF_SWIGLU, TransformerRules, _blocks, _dx_mode, _fp, _view,
    llama_decoder_layer_backward_autograd, transformer_rules,
)
from autograd.tape import BackwardRules, Tape, Tensor
from core.identity_trace import IdentityTrace
from core.step_phase import step_count_launch
from gemm.contract import OP_NN
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.layernorm_core import layer_norm_bwd_core
from sequence.ops import FP, Args
from transformer.block_options import NORM_RMSNORM, NORM_RMSNORM_OFFSET, BlockOptions
from transformer.impl.llama.modeling_llama import LlamaDeviceStages, LlamaDeviceWeights, llama_key_span

# The tags after the Llama block's (32 to 38).
#: [x, w] or [x, w, b], before the attention and before the MLP; as TF_RMS_NORM_*: p0 the sums of squares, p1 the dot
#: stage, p2 the residual branch's gradient
comptime TFO_NORM_INPUT = 39
comptime TFO_NORM_POST = 40
#: [X, W, b]: TF_LINEAR and its bias
comptime TFO_LINEAR_BIAS = 41
#: [proj]: i0 heads
comptime TFO_ROPE_PARTIAL = 42
#: TF_ATTENTION whose scores were capped
comptime TFO_ATTENTION_CAPPED = 43
#: [gate, up]: gelu(gate) * up; p0 gelu(gate)
comptime TFO_GEGLU = 44
#: [up]: gelu(up)
comptime TFO_GELU = 45
#: [proj, w]: p0 the sums of squares, i0 the heads' rows, i1 0 for q and 1 for k
comptime TFO_QK_NORM = 46


struct TransformerOptionRules(BackwardRules):
    """The options' rules, and the Llama block's own (`base`) for every other node. Holds the block's stages through
    `base`; they outlive the backward."""

    var base: TransformerRules
    var opts: BlockOptions

    def __init__(out self, var base: TransformerRules, var opts: BlockOptions):
        self.base = base^
        self.opts = opts^

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False  # every kernel writes each element of the destination it is given

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        if tag == TFO_NORM_INPUT or tag == TFO_NORM_POST:
            return edge == 0  # (x's whole gradient: the norm's and the residual branch's)
        if tag == TFO_LINEAR_BIAS:
            return edge == 0 and saved.i0 != TF_DX_PLAIN
        return self.base.writes_total(tag, saved, edge)

    def supports(self, tag: Int) -> Bool:
        return tag >= TF_RMS_NORM_INPUT and tag <= TFO_QK_NORM

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag <= TF_RESIDUAL:
            self.base.apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        elif tag == TFO_NORM_INPUT or tag == TFO_NORM_POST:
            self._norm(ex, tag == TFO_NORM_INPUT, saved, upstream, inputs, gradients, rows, cols)
        elif tag == TFO_LINEAR_BIAS:
            self.base._linear(saved, upstream, inputs, gradients, rows, cols)
            self._bias(upstream, gradients[2], rows[0], cols[2])
        elif tag == TFO_ROPE_PARTIAL:
            self._rope(saved, upstream, gradients, rows, cols)
        elif tag == TFO_ATTENTION_CAPPED:
            self.base._attention[True](upstream, gradients, rows, cols, self.opts.attn_softcap)
        elif tag == TFO_GEGLU:
            self._geglu(saved, upstream, inputs, gradients, rows, cols)
        elif tag == TFO_GELU:
            self._gelu(upstream, inputs, gradients, rows, cols)
        elif tag == TFO_QK_NORM:
            self._qk_norm(saved, upstream, inputs, gradients, cols)
        else:
            raise Error("unknown transformer option rule")

    def _bias(self, upstream: FP, db: FP, m: Int, n: Int) raises:
        # the column sums of the projection's gradient: ones [1, m] . dC [m, n]
        ref bst = self.base.bst[]
        var dst = _view(self.base.ctx, db, n)
        var dc = _view(self.base.ctx, upstream, m * n)
        bst.gemm_workspace.run(self.base.ctx, dst, bst.ones, dc, 1, n, m, OP_NN)

    def _offset(self, which: Int, weight: FP, n: Int) raises -> FP:
        """1 + w, the weight the forward of `rmsnorm_offset` multiplied by."""
        ref opt = self.base.bst[].opt.value()
        var w = _view(self.base.ctx, weight, n)
        step_count_launch()
        self.base.ctx.enqueue_function[bwd_offset_weight_kernel](
            opt.offsets[which].unsafe_ptr(), w.unsafe_ptr(), Int32(n),
            grid_dim=(_blocks(n), 1, 1), block_dim=(BWD_TPB, 1, 1),
        )
        return _fp(opt.offsets[which])

    def _norm[E: Exec](
        self, mut ex: E, first: Bool, saved: Args, upstream: FP, inputs: List[FP], gradients: List[FP],
        rows: List[Int], cols: List[Int],
    ) raises:
        var m = rows[0]
        var dm = cols[0]
        if self.opts.norm_kind == NORM_RMSNORM_OFFSET:
            var shifted: List[FP] = [inputs[0], self._offset(0 if first else 1, inputs[1], dm)]
            if first:
                self.base._rms_norm[1](saved, upstream, shifted, gradients, rows, cols)
            else:
                self.base._rms_norm[2](saved, upstream, shifted, gradients, rows, cols)
            return
        # LayerNorm: the forward's mean and root a row, then the LayerNorm layer's own backward
        ref bst = self.base.bst[]
        ref opt = bst.opt.value()
        var x = _view(self.base.ctx, inputs[0], m * dm)
        var sumsq = _view(self.base.ctx, saved.p0, m)
        step_count_launch()
        self.base.ctx.enqueue_function[bwd_layer_norm_stats_kernel](
            bst.dvcoef.unsafe_ptr(), bst.rstd.unsafe_ptr(), x.unsafe_ptr(), sumsq.unsafe_ptr(),
            Int32(m), Int32(dm), self.base.eps,
            grid_dim=(_blocks(m), 1, 1), block_dim=(BWD_TPB, 1, 1),
        )
        var own = _fp(bst.norm1_dx) if first else _fp(bst.norm2_dx)
        var db = gradients[2] if len(gradients) > 2 else _fp(opt.grads[4 if first else 5])
        layer_norm_bwd_core(
            ex, inputs[0], inputs[1], upstream, own, gradients[1], db, _fp(bst.dvcoef), _fp(bst.rstd), m, dm, True,
            _fp(opt.parts_w), _fp(opt.parts_b),
        )
        self.base._add2(gradients[0], own, saved.p2, m * dm)

    def _qk_norm(
        self, saved: Args, upstream: FP, inputs: List[FP], gradients: List[FP], cols: List[Int],
    ) raises:
        var heads = saved.i0
        var hd = cols[1]
        var n = heads * hd
        var weight = inputs[1]
        if self.opts.qk_norm_kind() == NORM_RMSNORM_OFFSET:
            weight = self._offset(2 + saved.i1, weight, hd)
        ref bst = self.base.bst[]
        ref opt = bst.opt.value()
        var dx = _view(self.base.ctx, gradients[0], n)
        var dw = _view(self.base.ctx, gradients[1], hd)
        var dy = _view(self.base.ctx, upstream, n)
        var x = _view(self.base.ctx, inputs[0], n)
        var w = _view(self.base.ctx, weight, hd)
        var sumsq = _view(self.base.ctx, saved.p0, heads)
        var own = gradients[0].unsafe_origin_cast[MutAnyOrigin]()
        bwd_rms_norm_routed[0](
            self.base.ctx, bst.gemm_workspace, opt.qk_dot, dx, dw, opt.qk_dh, opt.qk_dprod, opt.qk_rstd, opt.qk_dv,
            opt.qk_ones, dy, x, w, sumsq, own, own, False, heads, hd, self.base.eps,
        )

    def _rope(self, saved: Args, upstream: FP, gradients: List[FP], rows: List[Int], cols: List[Int]) raises:
        var n = rows[0] * cols[0]
        var dst = _view(self.base.ctx, gradients[0], n)
        var src = _view(self.base.ctx, upstream, n)
        var cs = _view(self.base.ctx, self.base.cos_tab, 1)
        var sn = _view(self.base.ctx, self.base.sin_tab, 1)
        step_count_launch()
        self.base.ctx.enqueue_function[bwd_rope_partial_kernel](
            dst.unsafe_ptr(), src.unsafe_ptr(), cs.unsafe_ptr(), sn.unsafe_ptr(), Int32(rows[0]), Int32(self.base.l),
            Int32(saved.i0), Int32(cols[0] // saved.i0), Int32(self.opts.rope_dim),
            grid_dim=(_blocks(n), 1, 1), block_dim=(BWD_TPB, 1, 1),
        )

    def _geglu(
        self, saved: Args, upstream: FP, inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        var n = rows[0] * cols[0]
        ref bst = self.base.bst[]
        var dg = _view(self.base.ctx, gradients[0], n)
        var dup = _view(self.base.ctx, gradients[1], n)
        var d_gated = _view(self.base.ctx, upstream, n)
        var gate = _view(self.base.ctx, inputs[0], n)
        var up = _view(self.base.ctx, inputs[1], n)
        var act = _view(self.base.ctx, saved.p0, n)
        step_count_launch()
        if self.opts.act_is_gelu_tanh():
            self.base.ctx.enqueue_function[bwd_geglu_kernel[True]](
                bst.d_silu_out.unsafe_ptr(), dup.unsafe_ptr(), dg.unsafe_ptr(), d_gated.unsafe_ptr(),
                up.unsafe_ptr(), act.unsafe_ptr(), gate.unsafe_ptr(), Int32(n),
                grid_dim=(_blocks(n), 1, 1), block_dim=(BWD_TPB, 1, 1),
            )
        else:
            self.base.ctx.enqueue_function[bwd_geglu_kernel[False]](
                bst.d_silu_out.unsafe_ptr(), dup.unsafe_ptr(), dg.unsafe_ptr(), d_gated.unsafe_ptr(),
                up.unsafe_ptr(), act.unsafe_ptr(), gate.unsafe_ptr(), Int32(n),
                grid_dim=(_blocks(n), 1, 1), block_dim=(BWD_TPB, 1, 1),
            )

    def _gelu(
        self, upstream: FP, inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        var n = rows[0] * cols[0]
        var dup = _view(self.base.ctx, gradients[0], n)
        var dact = _view(self.base.ctx, upstream, n)
        var up = _view(self.base.ctx, inputs[0], n)
        step_count_launch()
        if self.opts.act_is_gelu_tanh():
            self.base.ctx.enqueue_function[bwd_gelu_kernel[True]](
                dup.unsafe_ptr(), dact.unsafe_ptr(), up.unsafe_ptr(), Int32(n),
                grid_dim=(_blocks(n), 1, 1), block_dim=(BWD_TPB, 1, 1),
            )
        else:
            self.base.ctx.enqueue_function[bwd_gelu_kernel[False]](
                dup.unsafe_ptr(), dact.unsafe_ptr(), up.unsafe_ptr(), Int32(n),
                grid_dim=(_blocks(n), 1, 1), block_dim=(BWD_TPB, 1, 1),
            )


def _linear_node(
    mut tape: Tape, mut ex: DeviceExec, x: Tensor, w: Tensor, bias: Bool, mut b: DeviceBuffer[DType.float32],
    mut db: DeviceBuffer[DType.float32], value: FP, grad: FP, m: Int, n: Int, mode: Int,
) raises -> Tensor:
    """A projection of the block, with its bias's leaf (its gradient into `db`) when it has one."""
    if not bias:
        return tape.custom_into(ex, [x, w], value, grad, m, n, TF_LINEAR, _dx_mode(mode))
    var g_b = tape.variable_into(ex, _fp(b), _fp(db), 1, n)
    return tape.custom_into(ex, [x, w, g_b], value, grad, m, n, TFO_LINEAR_BIAS, _dx_mode(mode))


def _norm_node(
    mut tape: Tape, mut ex: DeviceExec, x: Tensor, w: Tensor, opts: BlockOptions, mut b: DeviceBuffer[DType.float32],
    mut db: DeviceBuffer[DType.float32], value: FP, grad: FP, m: Int, dm: Int, first: Bool, saved: Args,
) raises -> Tensor:
    """One of the block's norms: the Llama block's own node for a plain RMSNorm."""
    if opts.norm_kind == NORM_RMSNORM:
        return tape.custom_into(ex, [x, w], value, grad, m, dm,
                                TF_RMS_NORM_INPUT if first else TF_RMS_NORM_POST, saved)
    var tag = TFO_NORM_INPUT if first else TFO_NORM_POST
    if not opts.norm_bias:
        return tape.custom_into(ex, [x, w], value, grad, m, dm, tag, saved)
    var g_b = tape.variable_into(ex, _fp(b), _fp(db), 1, dm)
    return tape.custom_into(ex, [x, w, g_b], value, grad, m, dm, tag, saved)


def _qk_norm_node(
    mut tape: Tape, mut ex: DeviceExec, x: Tensor, mut w: DeviceBuffer[DType.float32],
    mut dw: DeviceBuffer[DType.float32], mut sumsq: DeviceBuffer[DType.float32], value: FP, grad: FP, m: Int,
    heads: Int, hd: Int, which: Int,
) raises -> Tensor:
    """qk_norm on q (`which` 0) or k (1)."""
    var g_w = tape.variable_into(ex, _fp(w), _fp(dw), 1, hd)
    var saved = Args()
    saved.p0 = _fp(sumsq)
    saved.i0 = m * heads
    saved.i1 = which
    return tape.custom_into(ex, [x, g_w], value, grad, m, heads * hd, TFO_QK_NORM, saved)


def _rope_node(
    mut tape: Tape, mut ex: DeviceExec, x: Tensor, value: FP, grad: FP, m: Int, heads: Int, hd: Int, partial: Bool,
) raises -> Tensor:
    var saved = Args()
    saved.i0 = heads
    saved.i1 = hd
    return tape.custom_into(ex, [x], value, grad, m, heads * hd, TFO_ROPE_PARTIAL if partial else TF_ROPE, saved)


def _record(
    mut tape: Tape, mut ex: DeviceExec, x: Tensor, mut bst: LlamaBackwardStages, mut fwd: LlamaDeviceStages,
    mut w: LlamaDeviceWeights, din: FP, b: Int, l: Int,
) raises -> Tensor:
    """`llama_decoder_layer_record` for a block with options: the saved forward recorded (nothing is launched), the
    gradients in `bst`'s fields and the optional tensors' in `bst.opt`'s."""
    ref opts = w.opts
    ref opt = bst.opt.value()
    var dm = fwd.dims.d_model
    var nh = fwd.dims.n_heads
    var nkv = fwd.dims.n_kv
    var hd = fwd.dims.head_dim
    var it = fwd.dims.intermediate
    var qw = nh * hd
    var kw = nkv * hd
    var m = b * l
    var gated = opts.gated()
    var partial = opts.rope_dim_of(hd) != hd

    var g_norm1 = tape.variable_into(ex, _fp(w.norm1_w), _fp(bst.dw_norm1), 1, dm)
    var g_q = tape.variable_into(ex, _fp(w.w_q), _fp(bst.dw_q), qw, dm)
    var g_k = tape.variable_into(ex, _fp(w.w_k), _fp(bst.dw_k), kw, dm)
    var g_v = tape.variable_into(ex, _fp(w.w_v), _fp(bst.dw_v), kw, dm)
    var g_o = tape.variable_into(ex, _fp(w.w_o), _fp(bst.dw_o), dm, qw)
    var g_norm2 = tape.variable_into(ex, _fp(w.norm2_w), _fp(bst.dw_norm2), 1, dm)
    var g_up = tape.variable_into(ex, _fp(w.w_up), _fp(bst.dw_up), it, dm)
    var g_down = tape.variable_into(ex, _fp(w.w_down), _fp(bst.dw_down), dm, it)

    var s1 = Args()
    s1.p0 = _fp(fwd.norm1_sumsq)
    s1.p1 = _fp(bst.norm1_dot)
    s1.p2 = _fp(bst.d_residual1)
    var norm1 = _norm_node(tape, ex, x, g_norm1, opts, w.norm1_b, opt.grads[4], _fp(fwd.norm1_out),
                           _fp(bst.d_norm1_out), m, dm, True, s1)
    # v, k, q: the backward runs them q, k, v, the fan-in's order
    var v = _linear_node(tape, ex, norm1, g_v, opts.qkv_bias, w.b_v, opt.grads[2], _fp(fwd.v_proj),
                         _fp(bst.d_v_proj_out), m, kw, TF_DX_TMP2_ADD3)
    var k: Tensor
    var q: Tensor
    if opts.qk_norm:
        ref raw = fwd.qk_raw.value()
        var k_raw = _linear_node(tape, ex, norm1, g_k, opts.qkv_bias, w.b_k, opt.grads[1], _fp(raw.k),
                                 _fp(opt.d_k_raw), m, kw, TF_DX_TMP1)
        var q_raw = _linear_node(tape, ex, norm1, g_q, opts.qkv_bias, w.b_q, opt.grads[0], _fp(raw.q),
                                 _fp(opt.d_q_raw), m, qw, TF_DX_TMP0)
        k = _qk_norm_node(tape, ex, k_raw, w.kn_w, opt.grads[10], raw.k_sumsq, _fp(fwd.k_proj),
                          _fp(bst.d_k_proj_out), m, nkv, hd, 1)
        q = _qk_norm_node(tape, ex, q_raw, w.qn_w, opt.grads[9], raw.q_sumsq, _fp(fwd.q_proj),
                          _fp(bst.d_q_proj_out), m, nh, hd, 0)
    else:
        k = _linear_node(tape, ex, norm1, g_k, opts.qkv_bias, w.b_k, opt.grads[1], _fp(fwd.k_proj),
                         _fp(bst.d_k_proj_out), m, kw, TF_DX_TMP1)
        q = _linear_node(tape, ex, norm1, g_q, opts.qkv_bias, w.b_q, opt.grads[0], _fp(fwd.q_proj),
                         _fp(bst.d_q_proj_out), m, qw, TF_DX_TMP0)
    var k_rope = _rope_node(tape, ex, k, _fp(fwd.k_rope), _fp(bst.d_k_rope), m, nkv, hd, partial)
    var q_rope = _rope_node(tape, ex, q, _fp(fwd.q_rope), _fp(bst.d_q_rope), m, nh, hd, partial)
    var attn = tape.custom_into(ex, [q_rope, k_rope, v], _fp(fwd.ctxv), _fp(bst.d_attn_ctx), m, qw,
                                TFO_ATTENTION_CAPPED if opts.has_softcap() else TF_ATTENTION, Args())
    var o = _linear_node(tape, ex, attn, g_o, opts.o_bias, w.b_o, opt.grads[3], _fp(fwd.o_proj),
                         _fp(bst.d_residual1), m, dm, TF_DX_PLAIN)
    var residual1 = tape.custom_into_shared(ex, [x, o], _fp(fwd.residual1), o, m, dm, TF_RESIDUAL, Args())

    var s2 = Args()
    s2.p0 = _fp(fwd.norm2_sumsq)
    s2.p1 = _fp(bst.norm2_dot)
    s2.p2 = din
    var norm2 = _norm_node(tape, ex, residual1, g_norm2, opts, w.norm2_b, opt.grads[5], _fp(fwd.norm2_out),
                           _fp(bst.d_norm2_out), m, dm, False, s2)
    var inner: Tensor
    if gated:
        var g_gate = tape.variable_into(ex, _fp(w.w_gate), _fp(bst.dw_gate), it, dm)
        # gate, up: the backward runs them up, gate, the fan-in's order
        var gate = _linear_node(tape, ex, norm2, g_gate, opts.mlp_bias, w.b_gate, opt.grads[8], _fp(fwd.gate_proj),
                                _fp(bst.d_gate_proj_out), m, it, TF_DX_TMP0_ADD2)
        var up = _linear_node(tape, ex, norm2, g_up, opts.mlp_bias, w.b_up, opt.grads[6], _fp(fwd.up_proj),
                              _fp(bst.d_up_proj_out), m, it, TF_DX_TMP1)
        var sg = Args()
        sg.p0 = _fp(fwd.silu_out)
        inner = tape.custom_into(ex, [gate, up], _fp(fwd.gated), _fp(bst.d_mlp_gated), m, it,
                                 TF_SWIGLU if opts.act_is_silu() else TFO_GEGLU, sg)
    else:
        var up = _linear_node(tape, ex, norm2, g_up, opts.mlp_bias, w.b_up, opt.grads[6], _fp(fwd.up_proj),
                              _fp(bst.d_up_proj_out), m, it, TF_DX_PLAIN)
        inner = tape.custom_into(ex, [up], _fp(fwd.silu_out), _fp(bst.d_mlp_gated), m, it, TFO_GELU, Args())
    var down = _linear_node(tape, ex, inner, g_down, opts.mlp_bias, w.b_down, opt.grads[7], _fp(fwd.down_proj),
                            din, m, dm, TF_DX_PLAIN)
    return tape.custom_into_shared(ex, [residual1, down], _fp(fwd.residual2), down, m, dm, TF_RESIDUAL, Args())


def llama_block_backward(
    ctx: DeviceContext,
    mut bst: LlamaBackwardStages,
    mut fwd: LlamaDeviceStages,
    mut w: LlamaDeviceWeights,
    mut cos_tab: DeviceBuffer[DType.float32],
    mut sin_tab: DeviceBuffer[DType.float32],
    mut x_dev: DeviceBuffer[DType.float32],
    mut d_out: DeviceBuffer[DType.float32],
    b: Int,
    l: Int,
) raises:
    """The gradient of one zero-state prefill of a block of any options: `llama_decoder_layer_backward_autograd`'s
    contract (the saved stages, the refusal of a non-finite `d_out` at the closing wait), and the optional tensors'
    gradients in `bst.opt`'s `grads` for a block that has any."""
    if w.opts.trains():
        var off = IdentityTrace.disabled()
        llama_decoder_layer_backward_autograd(
            ctx, bst, fwd, w, cos_tab, sin_tab, x_dev, d_out, b, l, 0, off, String("block"))
        return
    var m = b * l
    var dm = fwd.dims.d_model
    if b != bst.b or l != bst.l or len(d_out) != m * dm or len(x_dev) < m * dm:
        raise Error("transformer backward: the stage buffers do not match (B, L)")
    if llama_key_span(0, l, fwd.window) > bst.s_max:
        raise Error("transformer backward: L = " + String(l) + " exceeds the allocated s_max " + String(bst.s_max))
    if not bst.opt:
        bst.opt = Optional[LlamaOptionStages](LlamaOptionStages(ctx, m, fwd.dims, w.opts))
    var scan = DeferredNonfiniteScan(ctx, d_out, len(d_out))
    var ex = DeviceExec(ctx)
    var tape = Tape()
    var x = tape.variable_into(ex, _fp(x_dev), _fp(bst.d_x), m, dm)
    var din = _fp(d_out) if IDN_BWD_ENTRY_ALIAS else _fp(bst.in_d_residual2)
    var residual2 = _record(tape, ex, x, bst, fwd, w, din, b, l)
    var seed = tape.variable(ex, _fp(d_out), m, dm, False)
    var rules = TransformerOptionRules(
        transformer_rules(ctx, bst, fwd, cos_tab, sin_tab, w.eps, b, l, 0), w.opts.copy())
    tape.backward_with_rules(ex, residual2, seed, rules)
    tape.release(ex)
    scan.enqueue_readback(ctx)
    ex.sync()
    var bad = scan.result_after_sync()
    if bad >= 0:
        raise Error(String("transformer: NaN or infinity in d_residual2 at flat index ") + String(bad) + " REFUSED")
