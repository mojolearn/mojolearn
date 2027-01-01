# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neural building blocks of a Sequential description (lane neural-blocks, 2026-11-22).

Andrew, 2026-11-22: the Transformer, Mamba, Samba, CausalLM and byte-LM blocks are monolithic; break them
into pieces people compose (Sequential layers and its residual / parallel / gated containers), on autograd,
on every vendor and the CPU column. Each layer here is a thin declaration over an EXISTING tape op and its
EXISTING backward rule; no kernel is written or edited here:

  code  layer                    tape op (file)                                        rules
  32    silu                     imp_unary IMP_SILU (autograd/import_api.mojo)          ImportRules 192
  33    gelu (a0 1 = tanh form)  imp_unary IMP_GELU_ERF / IMP_GELU_TANH                ImportRules 192
  34    softplus                 imp_unary IMP_SOFTPLUS                                 ImportRules 192
  35    rms_norm (f eps)         graph_rms_norm (autograd/transformer_primitives.mojo)  RankNRules 208
  36    rotary (a0 head_dim,     graph_rotary, positions 0..T-1 of the (T, width)       RankNRules 209
        f theta)                 sample
  37    multiply (a0 source)     tape.multiply with an earlier output (the gate of a    tape (MULTIPLY)
                                 gated MLP / SwiGLU / Mamba's y * silu(z))
  38    narrow (axis, start,     rankn_narrow (autograd/rankn_layout.mojo): Mamba's     RankNRules 160..
        length)                  causal crop after a padded depthwise conv1d
  39    embedding (num, dim)     imp_gather_nd over the (num, dim) table by the         tape EMBEDDING
                                 sample's float ids (OP_IMP_FLAT_IDS, then
                                 tape.embedding)
  40    attention (heads,        Q/K/V/O tape.linear, view + permute (B, Hk, G, T, hd), tape / RankNRules /
        kv_heads, rotary 0/1,    graph_rotary, rankn_matmul, tape.scale, the causal     ImportRules
        window, causal 0/1;      (or sliding-window) mask by imp_binary / imp_where on
        f theta)                 device iota positions, tape.softmax, rankn_matmul
  41    recurrent (hidden, cell) rnn_scan_op (autograd/rules_recurrent.mojo), the       RecurrentRules
                                 recurrent estimators' own layer, on the time-major      16..18
                                 view (permute (T, B, F)); a2 reverse, a3 final state
                                 (lane nn-recurrent: autograd/nn_recurrent.mojo)
  42    selective_scan (state)   graph_selective_scan (autograd/ssm_primitives.mojo),   SsmRules 240
                                 the Mamba-1 core as a generic op (lane neural-blocks-2,
                                 2026-11-22): the (length, 2 dim + 2 state) input is
                                 [u | delta | B | C] (narrow views), parameters A_log
                                 (dim, state) and D (dim); its arithmetic is the Mamba-1
                                 block kernels' own thread bodies
  43    ssd_scan (heads)         graph_ssd_scan (autograd/ssm_m2_primitives.mojo),      SsmRules 241
                                 the Mamba-2 SSD core (lane neural-blocks-3): the
                                 (length, 65 heads + 256) input is [x | B | C | dt],
                                 parameters A_log and D (heads); the block's bodies
  44    trapezoid_scan (heads,   graph_trapezoid_scan (autograd/ssm_m3_primitives.mojo), SsmRules 242
        state)                   the Mamba-3 trapezoid core as a generic op (lane
                                 neural-blocks-3-m3, 2026-11-22): the (length, heads (P +
                                 2 state + 3)) input is [v | k | q | dt | A | trap],
                                 parameter D (heads); its arithmetic is the Mamba-3
                                 decode step's bodies (autograd/kernels/
                                 mamba3_trapezoid_body.mojo)
  45    lm_head (vocab)          graph_transformer_linear (the logits, h @ weight^T);   TransformerPrimitive
                                 under the token_cross_entropy loss the fit stops      Rules; StepOpRules
                                 before the layer and runs graph_lm_head_v2 (the fused  115 (lm_head_v2)
                                 head + loss, no logits); weight (vocab, features)
                                 (lane neural-blocks-3-lm, 2026-11-22)
  46    batch_norm (channels,    rankn_batch_norm (autograd/rankn_conv.mojo) over x_cnn's  Conv2dRules 179
        momentum bits, dims;     BatchNorm bodies (lane seq-blocks-3): weight, bias,
        f eps)                   running_mean, running_var; the running statistics are
                                 state the optimizer never updates (autograd/model.mojo
                                 model_fit_state restores them around each step)
  56-66 conv_transpose1d/2d,     autograd/nn_conv_blocks.mojo (lane nn-conv): the       NnConvRules
        adaptive pools, global   transposed convolutions are the tape convolution's    560..564 and
        max pool, pads,          adjoint launches; pools and pads x_cnn's bodies;      ImportRules /
        upsample, pixel shuffle  constant pad imp_pad; global max rankn_max            RankNRules
  47-53 identity, leaky_relu, elu,  autograd/nn_activations.mojo (lane nn-activations,    ImportRules 192 /
        prelu, mish, hardswish,     2026-11-23): imp_unary / imp_binary kinds over        193
        hardsigmoid                 checks/numerics.mojo's activation bodies
  77    log_softmax (a0 dim)     Tape.log_softmax along the axis (rn_softmax_along):    tape (LOG_SOFTMAX)
                                 autograd/nn_log_softmax.mojo (lane nn-losses-2)

`ModelRules` (below) is the backward of a version-2 description: ImportRules (the import family plus
RankNRules, which holds NeuralRules and TransformerPrimitiveRules) plus RecurrentRules. Every tag the
description could record before this lane is answered exactly as RankNRules answered it, so existing
models keep their bits; the only added cost is the tag-range branch per custom node in backward.

The monolithic blocks (TransformerBlock, Mamba*Block, SambaStack, CausalLM, the byte LM trainer) are NOT
routed through these layers: they keep their fused, hand-tuned kernels as the fast presets (AGENTS.md "No
refactor adds cost on a hot path", "A measured winner is never deleted on reasoning"). A composed model and
its monolith agree to the fold order of their kernels, not bit for bit
(checks/native_tests/neural_blocks.mojo states the measured differences).
"""
from std.collections import Array
from std.math import isfinite
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_SEQ_IOTA, OP_FILL, CELL_RNN_TANH, CELL_RNN_RELU, CELL_LSTM, CELL_GRU, gates_of
from checks.numerics import ftz, identical_div, identical_sqrt
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.rankn import ShapeN, RN_MAX_RANK
from autograd.rankn_api import rn_shape, rn_dims, rn_with_batch
from autograd.rankn_bmm import rankn_matmul
from autograd.rankn_layout import rankn_narrow
from autograd.rankn_layout import rankn_flip  # nn-3d-infer: LAYER_FLIP
from autograd.rankn_fold import rankn_binary
from autograd.ops import SUBTRACT
from autograd.transformer_primitives import graph_rms_norm, graph_rotary
# lm_head (lane neural-blocks-3-lm): the logits are the transformer projection op (the neural GEMM cell, the
# cell the fused head's panels run); the token loss is the fused op's one recording
from autograd.transformer_primitives import graph_transformer_linear
from autograd.lm_head_v2_graph import graph_lm_head_v2
from autograd.lm_head_v2_op import LM_HEAD_V2_TAG
from autograd.rules_step_ops import StepOpRules
from autograd.import_api import imp_unary, imp_binary, imp_where, imp_gather_nd
from autograd.import_rules import ImportRules
from autograd.import_ops import IMP_SILU, IMP_GELU_ERF, IMP_GELU_TANH, IMP_SOFTPLUS, IMP_GT, IMP_GE, IMP_OR
# lane w1218: what a block layer that is one elementwise map DECLARES for a chain of such layers (`block_chain_word`)
from autograd.import_ops import chain_step_word, CHAIN_IMPORT, CHAIN_AT_SAME
from autograd.rules_recurrent import RecurrentRules, RNN_LINEAR, RNN_LAYER, RNN_LAST_STEP, rnn_scan_op
from autograd.rankn_conv import rankn_batch_norm, rankn_batch_norm_core
from autograd.ssm_primitives import SsmRules, SSM_TAG_FIRST, SSM_TAG_LAST, graph_selective_scan
from autograd.ssm_ops import ssm_m1_states_supported
# Mamba-2 (lane neural-blocks-3)
from autograd.ssm_m2_primitives import graph_ssd_scan, SSD_HEADDIM, SSD_STATES
# Mamba-3 (lane neural-blocks-3-m3)
from autograd.ssm_m3_primitives import graph_trapezoid_scan
# nn-losses-2 begin: code 77, log_softmax (autograd/nn_log_softmax.mojo); the CTC loss's rule (autograd/nn_ctc.mojo)
from autograd.nn_log_softmax import is_nn_log_softmax, nn_log_softmax_shape, nn_log_softmax_forward, NN_LOG_SOFTMAX
from autograd.nn_ctc import NnCtcRules
# nn-losses-2 end
# nn-recurrent begin
from autograd.nn_recurrent import nn_rnn_final, nn_rnn_pad_mask, nn_rnn_reverse_lengths
from autograd.projected_lstm import projected_lstm
# nn-recurrent end

# nn-attention begin
from autograd.nn_attention import (
    nn_attention_is, nn_attention_shape, nn_attention_param_sizes, nn_attention_param_names,
    nn_attention_init_bounds, nn_attention_tensor_dims, nn_attention_state, nn_attention_reads,
    nn_attention_rule, NNAttentionRules, LAYER_NN_MHA,
)
# nn-attention end
# nn-conv begin
# lane nn-conv (2026-11-23): codes 56..66, the convolution and shape layers (autograd/nn_conv_blocks.mojo)
from autograd.nn_conv_blocks import (
    is_nn_conv, nnc_shape, nnc_param_sizes, nnc_param_names, nnc_init_bounds, nnc_forward, nnc_tensor_dims,
)
from autograd.nn_conv import NnConvRules
# nn-conv end
# nn-activations begin: codes 47..53, identity and the activations (autograd/nn_activations.mojo)
from autograd.nn_activations import (
    is_nn_activation, nn_act_shape, nn_act_param_sizes, nn_act_param_names, nn_act_init_bounds,
    nn_act_tensor_dims, nn_act_forward,
)
# nn-activations end
# nn-norms begin
from autograd.nn_norms import graph_group_norm, graph_instance_norm
# nn-norms end
# nn-conv3d begin
# the 3-D layers, codes 73 .. 76 (autograd/nn_conv3d_layers.mojo)
from autograd.nn_conv3d_layers import (
    is_conv3d_layer, conv3d_layer_shape, conv3d_layer_sizes, conv3d_layer_names, conv3d_layer_bounds,
    conv3d_layer_dims, conv3d_layer_forward,
)
# lane nn-layers-3d: the 3-D decoder layers, codes 79 and 80
from autograd.nn_conv3d_layers import LAYER_CONV3D, LAYER_ADAPTIVE_AVGPOOL3D
from autograd.nn_layers3d import (
    is_nn_layers3d, nn_layers3d_shape, nn_layers3d_sizes, nn_layers3d_names, nn_layers3d_bounds, nn_layers3d_dims,
    nn_layers3d_forward,
)
# fft-3: AFNO2D, code 82 (autograd/nn_afno.mojo)
from autograd.function_rules import fn_rule_fft_words
from autograd.nn_afno import (
    is_nn_afno, nn_afno_shape, nn_afno_sizes, nn_afno_names, nn_afno_bounds, nn_afno_dims, nn_afno_forward,
)
# nn-extra (lane post090-neural-1): codes 83..94, parameter-free activations (autograd/nn_extra.mojo)
from autograd.nn_extra import is_nn_extra, nn_extra_shape, nn_extra_forward
# p090n-blocks (2026-12-01): codes 95..98, the fused blocks as layers, and the tied lm_head (autograd/nn_block_kinds.mojo)
from autograd.nn_block_kinds import (
    is_nn_block_kind, nbk_shape, nbk_sizes, nbk_names, nbk_bounds, nbk_dims, nbk_forward, lm_head_tie,
    nbk_tied_weight,
)
from autograd.block_step_ops import step_tag_code
# p090n-kinds2 (2026-12-01): code 99, MoEBlock's block as a layer, its VJPs route_ops' MoeRules (autograd/nn_moe.mojo)
from autograd.nn_moe import (
    is_nn_moe, nn_moe_shape, nn_moe_sizes, nn_moe_names, nn_moe_bounds, nn_moe_dims, nn_moe_forward, moe_owns,
)
from autograd.route_ops import MoeRules
# nf-leftovers-2 (2026-12-02): codes 100..104, the graph convolutions and the 1-D spectral convolution of
# mojolearn.neuralops as layers (autograd/nn_graph_kinds.mojo), their VJPs NgkRules
from autograd.nn_graph_kinds import (
    is_nn_graph_kind, ngk_shape, ngk_sizes, ngk_names, ngk_bounds, ngk_dims, ngk_forward, ngk_owns, NgkRules,
)
from autograd.nn_block_kinds import nbk_graph_address
# code 105, sparsemax (autograd/nn_sparsemax.mojo): a kernel of its own over core/simplex_line.mojo, its VJP NnSparsemaxRules
from autograd.nn_sparsemax import is_nn_sparsemax, nn_sparsemax_shape, nn_sparsemax_forward, NnSparsemaxRules
# code 106, quadratic_program (autograd/nn_quadratic.mojo): mojolearn.cvxlayers' solve over the layer's weights, its VJP NnQuadraticRules
from autograd.nn_quadratic import (
    is_nn_quadratic, nn_quadratic_shape, nn_quadratic_sizes, nn_quadratic_names, nn_quadratic_bounds, nn_quadratic_dims, nn_quadratic_forward,
    NnQuadraticRules,
)
# code 107, equilibrium (autograd/nn_equilibrium.mojo): the root of a learned system, its VJP NnEquilibriumRules
from autograd.nn_equilibrium import (
    is_nn_equilibrium, nn_equilibrium_shape, nn_equilibrium_sizes, nn_equilibrium_names, nn_equilibrium_bounds, nn_equilibrium_dims,
    nn_equilibrium_forward, NnEquilibriumRules,
)
# nn-conv3d end

comptime LAYER_SILU = 32
comptime LAYER_GELU = 33
comptime LAYER_SOFTPLUS = 34
comptime LAYER_RMS_NORM = 35
comptime LAYER_ROTARY = 36
comptime LAYER_MULTIPLY = 37
comptime LAYER_NARROW = 38
comptime LAYER_EMBEDDING = 39
comptime LAYER_ATTENTION = 40
comptime LAYER_RECURRENT = 41
comptime LAYER_SELECTIVE_SCAN = 42
# lane neural-blocks-3 (2026-11-22): the Mamba-2 SSD core, the Mamba-3 trapezoid core, the LM head
comptime LAYER_SSD_SCAN = 43
comptime LAYER_TRAPEZOID_SCAN = 44
comptime LAYER_LM_HEAD = 45
#: batch_norm1d / batch_norm2d (lane seq-blocks-3; 42 before the merge with neural-blocks-3, never released): a0
#: channels, a1 the momentum's float32 bits, a2 1, 2 or 3 (the public name's dims; 3 batch_norm3d, lane
#: nn-3d-infer); f eps
comptime LAYER_BATCH_NORM = 46
# nn-norms begin
#: group_norm (lane nn-norms, autograd/nn_norms.mojo): a0 num_groups, a1 num_channels, a2 affine (0/1); f eps
comptime LAYER_GROUP_NORM = 54
#: instance_norm1d / 2d / 3d: a0 num_features, a1 the momentum's float32 bits, a2 1, 2 or 3 (the public
#: name's dims), a3 affine (0/1), a4 track_running_stats (0/1); f eps. Parameters: weight, bias (affine), then
#: running_mean, running_var (tracked; state the optimizer never updates, bn_state)
comptime LAYER_INSTANCE_NORM = 55
# nn-norms end
# nn-losses-2 begin: log_softmax (a0 PyTorch's dim), dispatched to autograd/nn_log_softmax.mojo
comptime LAYER_LOG_SOFTMAX = 77
# nn-losses-2 end
#: the block layer codes (lane nn-integrate, 2026-11-23): every code from BLOCK_FIRST to BLOCK_LAST is a block
#: layer, defined either here or by a lane's own module, which defines its LAYER_* codes and tables and is called
#: from each table below (tools/block_tables_check.py DELEGATES lists them):
#:   47..53 autograd/nn_activations.mojo     56..66 autograd/nn_conv_blocks.mojo
#:   67, 72 autograd/nn_attention.mojo          73..76 autograd/nn_conv3d_layers.mojo
#:   77 log_softmax, here (autograd/nn_log_softmax.mojo's body)
#:   79, 80 autograd/nn_layers3d.mojo (lane nn-layers-3d)
#:   81 flip, here (autograd/rankn_layout.mojo rankn_flip; lane nn-3d-infer)
#:   82 autograd/nn_afno.mojo (AFNO2D; lane fft-3)
#:   83..94 autograd/nn_extra.mojo (relu6 .. glu; lane post090-neural-1): no parameters, so only block_shape and
#:          block_forward call it
#:   95..98 autograd/nn_block_kinds.mojo (mamba1_block, mamba2_block, mamba3_block, transformer_block; lane
#:          p090n-blocks): the blocks' fused kernels through their recorded step-op runs
#:   99 autograd/nn_moe.mojo (moe; lane p090n-kinds2): MoEBlock's kernels and route_ops' MoE VJPs
#:   100..104 autograd/nn_graph_kinds.mojo (gcn_conv, sage_conv, gat_conv, gin_conv, spectral_conv1d; lane
#:          nf-leftovers-2): mojolearn.neuralops' programs through the executor, one body
#:   105 autograd/nn_sparsemax.mojo (sparsemax): no parameters, so only block_shape and block_forward call it
#:   106 autograd/nn_quadratic.mojo (quadratic_program)
#:   107 autograd/nn_equilibrium.mojo (equilibrium)
#:   108, 109 autograd/nn_graph_kinds.mojo (spectral_conv2d, spectral_conv3d)
#: BLOCK_UNUSED_FIRST..BLOCK_UNUSED_LAST were never assigned and are not layers.
comptime BLOCK_FIRST = 32
comptime LAYER_PROJECTED_LSTM = 78
# lane nn-layers-3d (2026-11-29): 79 conv_transpose3d, 80 upsample3d (autograd/nn_layers3d.mojo)
#: flip (lane nn-3d-infer, 2026-11-29): a0 the flipped dims word (bindings/sequential_description_pack.mojo
#: _flip_dims_mask; flip_sample_mask resolves it); no parameters; autograd/rankn_layout.mojo rankn_flip
comptime LAYER_FLIP = 81
# lane fft-3 (2026-11-29): 82 afno2d (autograd/nn_afno.mojo LAYER_AFNO2D)
# lane post090-neural-1 (2026-12-01): 83..94 (autograd/nn_extra.mojo LAYER_RELU6 .. LAYER_GLU)
# lane p090n-blocks (2026-12-01): 95..98 (autograd/nn_block_kinds.mojo LAYER_MAMBA1_BLOCK .. LAYER_TRANSFORMER_BLOCK)
# lane p090n-kinds2 (2026-12-01): 99 moe (autograd/nn_moe.mojo LAYER_MOE)
# lane nf-leftovers-2 (2026-12-02): 100..104 (autograd/nn_graph_kinds.mojo LAYER_GCN_CONV .. LAYER_SPECTRAL_CONV1D)
# 105 (autograd/nn_sparsemax.mojo LAYER_SPARSEMAX), 106 (autograd/nn_quadratic.mojo LAYER_QUADRATIC_PROGRAM),
# 107 (autograd/nn_equilibrium.mojo LAYER_EQUILIBRIUM),
# 108 and 109 (autograd/nn_graph_kinds.mojo LAYER_SPECTRAL_CONV2D, LAYER_SPECTRAL_CONV3D)
comptime BLOCK_LAST = 109
comptime BLOCK_UNUSED_FIRST = 68
comptime BLOCK_UNUSED_LAST = 71

#: block_init_bounds' marker for Mamba's S4D-real init of A_log: row d holds log(1), .., log(state)
comptime BLOCK_INIT_S4D = Float32(-1.0e9)
#: block_init_bounds' marker for a seeded N(0, 1) draw (lane w640, S5: PyTorch's nn.Embedding weight;
#: autograd/model_ops.mojo OP_AGM_INIT_NORMAL; sequence/seq_wide.mojo W_INIT_NORMAL32)
comptime BLOCK_INIT_NORMAL = Float32(-2.0e9)

#: recurrent cells (a1 of LAYER_RECURRENT): the public names rnn, lstm, gru
comptime BLOCK_CELL_RNN = 0
comptime BLOCK_CELL_LSTM = 1
comptime BLOCK_CELL_GRU = 2
#: lane w1369: rnn(nonlinearity='relu')
comptime BLOCK_CELL_RNN_RELU = 3

#: the score written at a masked attention position before the row softmax: exp(MASKED - max) is +0.0
#: for every finite row max, as a -inf fill would give, without an infinity in the saved scores
comptime ATTENTION_MASKED = Float32(-1.0e30)

comptime _ARGS = 6


def is_block(code: Int) -> Bool:
    # nn-losses-2 begin
    comptime assert LAYER_LOG_SOFTMAX == NN_LOG_SOFTMAX, "log_softmax's code differs between its two declarations"
    # nn-losses-2 end
    return code >= BLOCK_FIRST and code <= BLOCK_LAST and (code < BLOCK_UNUSED_FIRST or code > BLOCK_UNUSED_LAST)


def _x(xargs: List[Int], i: Int, k: Int) -> Int:
    return xargs[_ARGS * i + k]


def block_input_id_range(code: Int, xargs: List[Int], i: Int) -> Int:
    """The integer ids a layer reads as its input: n when its input values must be ids in [0, n) (an
    embedding's num_embeddings), 0 for a layer that reads ordinary values. A seeded probe of a model
    (the save's verify report, verify-model) feeds ids in that range to a model whose first layer reads
    ids (lane nn-fix-3, 2026-11-23: a probe of floats in [-1, 1) made the embedding's ids -1)."""
    if code == LAYER_EMBEDDING:
        return _x(xargs, i, 0)
    return 0


def _cell_of(which: Int) -> Int:
    """The sequence/ops.mojo cell code of a public cell (BLOCK_CELL_*); -1 when unknown."""
    if which == BLOCK_CELL_RNN:
        return CELL_RNN_TANH
    if which == BLOCK_CELL_LSTM:
        return CELL_LSTM
    if which == BLOCK_CELL_GRU:
        return CELL_GRU
    if which == BLOCK_CELL_RNN_RELU:
        return CELL_RNN_RELU
    return -1


def _cell(which: Int) raises -> Int:
    var c = _cell_of(which)
    if c < 0:
        raise Error("recurrent: the cell must be rnn, lstm or gru")
    return c


# nn-3d-infer begin
def flip_sample_mask(word: Int, ndim: Int, name: String) raises -> Int:
    """The bit mask of the sample axes a flip layer reverses (bit k = sample axis k) from its a0 word
    (bindings/sequential_description_pack.mojo _flip_dims_mask: bit d - 1 for a dim d >= 1, bit 8 + (-d - 1) for
    d <= -1, torch.flip's dims counted with the batch axis). Integer work on one word, no data."""
    var mask = word & 255
    if (mask >> ndim) != 0:
        raise Error(name + " (Flip): dims must name sample axes, 1 to " + String(ndim))
    for j in range(8):  # small-loop(8: the negative-dim bits of one word): shape metadata, no data
        if (word >> (8 + j)) & 1 == 1:
            var axis = ndim - 1 - j
            if axis < 0:
                raise Error(name + " (Flip): dims must name sample axes, -1 to " + String(-ndim))
            if (mask >> axis) & 1 == 1:
                raise Error(name + " (Flip): an axis is given twice")
            mask |= 1 << axis
    if mask == 0 or (word >> 16) != 0:
        raise Error(name + " (Flip): dims must name at least one sample axis")
    return mask
# nn-3d-infer end


def bn_momentum(xargs: List[Int], i: Int) -> Float32:
    """A batch-norm layer's momentum: its a1 holds the float32's bits."""
    return bitcast[DType.float32](Int32(_x(xargs, i, 1)))


def bn_state(code: Int, xargs: List[Int], i: Int) -> Tuple[Int, Int]:
    """(offset from the layer's parameter offset, words) of the layer's running statistics, state the
    optimizer does not update; (0, 0) for a layer without any."""
    if code == LAYER_BATCH_NORM:
        var c = _x(xargs, i, 0)
        return (0 if _x(xargs, i, 3) == 1 else 2 * c, 0 if _x(xargs, i, 4) == 1 else 2 * c)
    # nn-attention begin
    if nn_attention_is(code):
        return nn_attention_state(code, xargs, i)
    # nn-attention end
    # nn-norms begin
    if code == LAYER_INSTANCE_NORM:
        var ic = _x(xargs, i, 0)
        return (2 * ic if _x(xargs, i, 3) == 1 else 0, 2 * ic if _x(xargs, i, 4) == 1 else 0)
    # nn-norms end
    return (0, 0)


def _heads(xargs: List[Int], i: Int) -> Tuple[Int, Int]:
    var h = _x(xargs, i, 0)
    var hk = _x(xargs, i, 1)
    return (h, h if hk == 0 else hk)


# ---------------------------------------------------------------- description
def block_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i (a block code) on its per-sample input shape `cur`; its output shape."""
    var a0 = _x(xargs, i, 0)
    var a1 = _x(xargs, i, 1)
    if code == LAYER_SILU or code == LAYER_SOFTPLUS or code == LAYER_MULTIPLY:
        # (multiply's source shape is checked by the interpreter, autograd/model.mojo)
        return cur
    if code == LAYER_GELU:
        if a0 != 0 and a0 != 1:
            raise Error(name + " (GELU): approximate must be 0 (erf) or 1 (tanh)")
        return cur
    if code == LAYER_RMS_NORM:
        if not (f > Float32(0)) or not isfinite(f):
            raise Error(name + " (RMSNorm): epsilon must be positive")
        return cur
    if code == LAYER_ROTARY:
        if cur.ndim < 2:
            raise Error(name + " (Rotary): the input needs (length, features) axes")
        if a0 < 2 or a0 % 2 != 0 or cur.cols() % a0 != 0:
            raise Error(name + " (Rotary): head_dim must be even and divide the features")
        if not (f > Float32(0)) or not isfinite(f):
            raise Error(name + " (Rotary): theta must be positive")
        return cur
    if code == LAYER_NARROW:
        var a2 = _x(xargs, i, 2)
        if a0 < 0 or a0 >= cur.ndim:
            raise Error(name + " (Narrow): axis must be a sample axis")
        if a2 < 1 or a1 < 0 or a1 + a2 > cur.d[a0]:
            raise Error(name + " (Narrow): [start, start + length) must lie inside the axis")
        var nd = rn_dims(cur)
        nd[a0] = a2
        return rn_shape(nd, name + " (Narrow)")
    if code == LAYER_EMBEDDING:
        if a0 < 1 or a1 < 1:
            raise Error(name + " (Embedding): num_embeddings and embedding_dim must be positive")
        if cur.ndim > RN_MAX_RANK - 2:
            raise Error(name + " (Embedding): the ids have too many axes")
        var ed = rn_dims(cur)
        ed.append(a1)
        return rn_shape(ed, name + " (Embedding)")
    if code == LAYER_ATTENTION:
        if cur.ndim != 2:
            raise Error(name + " (Attention): the input must be (length, features)")
        var hh = _heads(xargs, i)
        var h = hh[0]
        var hk = hh[1]
        var d = cur.d[1]
        if h < 1 or hk < 1 or h % hk != 0 or d % h != 0:
            raise Error(name + " (Attention): heads must divide the features and kv_heads must divide heads")
        var hd = d // h
        var rot = _x(xargs, i, 2)
        var window = _x(xargs, i, 3)
        var causal = _x(xargs, i, 4)
        if (rot != 0 and rot != 1) or (causal != 0 and causal != 1) or window < 0:
            raise Error(name + " (Attention): rotary and causal must be 0 or 1, window >= 0")
        if window > 0 and causal == 0:
            raise Error(name + " (Attention): a sliding window needs causal attention")
        if rot == 1 and (hd % 2 != 0 or not (f > Float32(0)) or not isfinite(f)):
            raise Error(name + " (Attention): rotary needs an even head size and a positive theta")
        return cur
    if code == LAYER_RECURRENT:
        if cur.ndim != 2:
            raise Error(name + " (Recurrent): the input must be (length, features)")
        _ = _cell(a1)
        if a0 < 1:
            raise Error(name + " (Recurrent): hidden_size must be positive")
        # nn-recurrent begin: a2 reverse, a3 final state (autograd/nn_recurrent.mojo); a4 unused; a5 1: bias=False
        # (lane w1369)
        var rev = _x(xargs, i, 2)
        var fin = _x(xargs, i, 3)
        var bare = _x(xargs, i, 5)
        if (rev != 0 and rev != 1) or (fin != 0 and fin != 1) or _x(xargs, i, 4) != 0 or (bare != 0 and bare != 1):
            raise Error(name + " (Recurrent): reverse, final and the bias flag must be 0 or 1")
        # nn-recurrent end
        var rd = List[Int]()
        rd.append(1 if fin == 1 else cur.d[0])
        rd.append(a0)
        return rn_shape(rd, name + " (Recurrent)")
    if code == LAYER_BATCH_NORM:
        var dims = _x(xargs, i, 2)
        if dims == 1 and cur.ndim > 2:
            raise Error(name + " (BatchNorm1d): the input must be (channels,) or (channels, length)")
        if dims == 2 and cur.ndim != 3:
            raise Error(name + " (BatchNorm2d): the input must be (channels, height, width)")
        if dims != 1 and dims != 2:
            # nn-layers-3d: batch_norm3d (dims 3) on (channels, depth, height, width) samples, admitted on this
            # refusal path only (the forward is rank-generic: (B, C, rest))
            if dims != 3:
                raise Error(name + " (BatchNorm): dims must be 1, 2 or 3")
            if cur.ndim != 4:
                raise Error(name + " (BatchNorm3d): the input must be (channels, depth, height, width)")
        if a0 < 1 or cur.d[0] != a0:
            raise Error(name + " (BatchNorm): num_features must equal the input's channels ("
                        + String(cur.d[0]) + ")")
        var m = bn_momentum(xargs, i)
        if not (m >= Float32(0) and m <= Float32(1)):
            raise Error(name + " (BatchNorm): momentum must be in [0, 1]")
        if not (f > Float32(0)) or not isfinite(f):
            raise Error(name + " (BatchNorm): eps must be positive")
        for k in range(3, 5):  # small-loop(2: the affine=False and track_running_stats=False flags)
            if _x(xargs, i, k) != 0 and _x(xargs, i, k) != 1:
                raise Error(name + " (BatchNorm): the affine and track_running_stats flags must be 0 or 1")
        return cur
    if code == LAYER_SELECTIVE_SCAN:
        if cur.ndim != 2:
            raise Error(name + " (SelectiveScan): the input must be (length, features)")
        if not ssm_m1_states_supported(a0):
            raise Error(name + " (SelectiveScan): d_state must be 4, 8 or 16")
        var wide = cur.d[1] - 2 * a0
        if wide < 2 or wide % 2 != 0:
            raise Error(name + " (SelectiveScan): the features must be 2 * dim + 2 * d_state, [u | delta | B | C]")
        var sd = List[Int]()
        sd.append(cur.d[0])
        sd.append(wide // 2)
        return rn_shape(sd, name + " (SelectiveScan)")
    # Mamba-2 (lane neural-blocks-3): the SSD core over [x | B | C | dt] features
    if code == LAYER_SSD_SCAN:
        if cur.ndim != 2:
            raise Error(name + " (SsdScan): the input must be (length, features)")
        if a0 < 1:
            raise Error(name + " (SsdScan): heads must be at least 1")
        if cur.d[1] != a0 * (SSD_HEADDIM + 1) + 2 * SSD_STATES:
            raise Error(name + " (SsdScan): the features must be heads * 64 + 256 + heads, [x | B | C | dt]")
        var od = List[Int]()
        od.append(cur.d[0])
        od.append(a0 * SSD_HEADDIM)
        return rn_shape(od, name + " (SsdScan)")
    # Mamba-3 (lane neural-blocks-3-m3)
    if code == LAYER_TRAPEZOID_SCAN:
        if cur.ndim != 2:
            raise Error(name + " (TrapezoidScan): the input must be (length, features)")
        var th = a0
        var tn = _x(xargs, i, 1)
        if th < 1 or tn < 1:
            raise Error(name + " (TrapezoidScan): heads and d_state must be positive")
        var vw = cur.d[1] - th * (2 * tn + 3)
        if vw < th or vw % th != 0:
            raise Error(name + " (TrapezoidScan): the features must be heads * (headdim + 2 * d_state + 3), "
                        + "[v | k | q | dt | A | trap]")
        var td = List[Int]()
        td.append(cur.d[0])
        td.append(vw)
        return rn_shape(td, name + " (TrapezoidScan)")
    # lm_head (lane neural-blocks-3-lm)
    if code == LAYER_LM_HEAD:
        if cur.ndim != 1 and cur.ndim != 2:
            raise Error(name + " (LMHead): the input must be (features,) or (length, features)")
        if a0 < 2:
            raise Error(name + " (LMHead): vocab must be at least 2")
        var hd = rn_dims(cur)
        hd[cur.ndim - 1] = a0
        return rn_shape(hd, name + " (LMHead)")
    # end lm_head
    # nn-attention begin
    if nn_attention_is(code):
        return nn_attention_shape(code, xargs, i, f, cur, name)
    # nn-attention end
    # nn-conv begin
    if is_nn_conv(code):
        return nnc_shape(code, xargs, i, f, cur, name)
    # nn-conv end
    # nn-activations begin
    if is_nn_activation(code):
        return nn_act_shape(code, a0, a1, f, cur, name)
    # nn-activations end
    # nn-norms begin
    if code == LAYER_GROUP_NORM:
        var gg = a0
        var gc = a1
        if cur.ndim < 1 or gc < 1 or cur.d[0] != gc:
            raise Error(name + " (GroupNorm): num_channels must equal the input's channels (" + String(cur.d[0]) + ")")
        if gg < 1 or gc % gg != 0:
            raise Error(name + " (GroupNorm): num_groups must divide num_channels")
        if _x(xargs, i, 2) != 0 and _x(xargs, i, 2) != 1:
            raise Error(name + " (GroupNorm): affine must be 0 or 1")
        if not (f > Float32(0)) or not isfinite(f):
            raise Error(name + " (GroupNorm): eps must be positive")
        return cur
    if code == LAYER_INSTANCE_NORM:
        var idims = _x(xargs, i, 2)
        if idims == 1 and cur.ndim != 2:
            raise Error(name + " (InstanceNorm1d): the input must be (channels, length)")
        if idims == 2 and cur.ndim != 3:
            raise Error(name + " (InstanceNorm2d): the input must be (channels, height, width)")
        if idims != 1 and idims != 2:
            # nn-layers-3d: instance_norm3d (dims 3) on (channels, depth, height, width) samples, admitted on this
            # refusal path only (graph_instance_norm is rank-generic: C over count // C)
            if idims != 3:
                raise Error(name + " (InstanceNorm): dims must be 1, 2 or 3")
            if cur.ndim != 4:
                raise Error(name + " (InstanceNorm3d): the input must be (channels, depth, height, width)")
        if a0 < 1 or cur.d[0] != a0:
            raise Error(name + " (InstanceNorm): num_features must equal the input's channels ("
                        + String(cur.d[0]) + ")")
        if cur.count() // a0 < 2:
            raise Error(name + " (InstanceNorm): expected more than 1 spatial element")
        var im = bn_momentum(xargs, i)
        if not (im >= Float32(0) and im <= Float32(1)):
            raise Error(name + " (InstanceNorm): momentum must be in [0, 1]")
        for k in range(3, 5):  # small-loop(2: the affine and track_running_stats flags)
            if _x(xargs, i, k) != 0 and _x(xargs, i, k) != 1:
                raise Error(name + " (InstanceNorm): affine and track_running_stats must be 0 or 1")
        if not (f > Float32(0)) or not isfinite(f):
            raise Error(name + " (InstanceNorm): eps must be positive")
        return cur
    # nn-norms end
    # nn-losses-2 begin
    if code == LAYER_LOG_SOFTMAX:
        return nn_log_softmax_shape(code, a0, cur, name)
    # nn-losses-2 end
    # nn-conv3d begin
    if is_conv3d_layer(code):
        return conv3d_layer_shape(code, xargs, i, cur, name)
    # nn-conv3d end
    if code == LAYER_PROJECTED_LSTM:
        var projection = _x(xargs, i, 4)
        var rev = _x(xargs, i, 2)
        var fin = _x(xargs, i, 3)
        if cur.ndim != 2 or a1 != BLOCK_CELL_LSTM or projection < 1 or projection >= a0:
            raise Error(name + ": projected LSTM needs (length, features) and 0 < proj_size < hidden_size")
        var bare = _x(xargs, i, 5)
        if (rev != 0 and rev != 1) or (fin != 0 and fin != 1) or (bare != 0 and bare != 1):
            raise Error(name + ": invalid projected LSTM layer flags")
        return rn_shape([1 if fin else cur.d[0], projection], name)
    # nn-layers-3d: after every older code (only an unknown code reaches here)
    if is_nn_layers3d(code):
        return nn_layers3d_shape(code, xargs, i, f, cur, name)
    # nn-3d-infer: after every code of before (nn-layers-3d's included)
    if code == LAYER_FLIP:
        _ = flip_sample_mask(a0, cur.ndim, name)
        return cur
    # fft-3: after every code of before (flip's included)
    if is_nn_afno(code):
        return nn_afno_shape(code, xargs, i, f, cur, name)
    # nn-extra: after every code of before (afno2d's included)
    if is_nn_extra(code):
        return nn_extra_shape(code, a0, a1, f, cur, name)
    # p090n-blocks: after every code of before (nn-extra's included)
    if is_nn_block_kind(code):
        return nbk_shape(code, xargs, i, f, cur, name)
    # p090n-kinds2: after every code of before (the block kinds' included)
    if is_nn_moe(code):
        return nn_moe_shape(code, xargs, i, f, cur, name)
    # nf-leftovers-2: after every code of before (moe's included)
    if is_nn_graph_kind(code):
        return ngk_shape(code, xargs, i, f, cur, name)
    if is_nn_sparsemax(code):  # after every code of before
        return nn_sparsemax_shape(code, a0, a1, cur, name)
    if is_nn_quadratic(code):  # after every code of before
        return nn_quadratic_shape(code, xargs, i, f, cur, name)
    if is_nn_equilibrium(code):  # after every code of before
        return nn_equilibrium_shape(code, xargs, i, f, cur, name)
    raise Error(name + ": unknown layer code " + String(code))


def _scan_dim(xargs: List[Int], i: Int, cur: ShapeN) -> Int:
    return (cur.d[1] - 2 * _x(xargs, i, 0)) // 2


def _trap_v(xargs: List[Int], i: Int, cur: ShapeN) -> Int:
    """The trapezoid scan's v width, heads * headdim."""
    return cur.d[1] - _x(xargs, i, 0) * (2 * _x(xargs, i, 1) + 3)


def block_param_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """The element counts of layer i's parameter tensors, in the flat vector's order (empty: none)."""
    var out = List[Int]()
    if code == LAYER_RMS_NORM:
        out.append(cur.cols())
    elif code == LAYER_EMBEDDING:
        out.append(_x(xargs, i, 0) * _x(xargs, i, 1))
    elif code == LAYER_ATTENTION:
        var hh = _heads(xargs, i)
        var d = cur.d[1]
        var hd = d // hh[0]
        out.append(d * hh[0] * hd)   # q: (features, heads * head_dim)
        out.append(d * hh[1] * hd)   # k: (features, kv_heads * head_dim)
        out.append(d * hh[1] * hd)   # v
        out.append(hh[0] * hd * d)   # o: (heads * head_dim, features)
    elif code == LAYER_RECURRENT:
        var hsz = _x(xargs, i, 0)
        var gh = gates_of(_cell_of(_x(xargs, i, 1))) * hsz
        out.append(gh * cur.d[1])  # weight_ih (gates * hidden, features)
        out.append(gh * hsz)       # weight_hh (gates * hidden, hidden)
        if _x(xargs, i, 5) == 0:
            out.append(gh)         # bias_ih
            out.append(gh)         # bias_hh
    elif code == LAYER_PROJECTED_LSTM:
        var H = _x(xargs, i, 0)
        var P = _x(xargs, i, 4)
        out.append(4 * H * cur.d[1])
        out.append(4 * H * P)
        if _x(xargs, i, 5) == 0:
            out.append(4 * H)
            out.append(4 * H)
        out.append(P * H)
    elif code == LAYER_BATCH_NORM:
        var c = _x(xargs, i, 0)
        # weight and bias (affine), running_mean and running_var (tracked): two tensors a flag that is not set
        for _ in range(4 - 2 * _x(xargs, i, 3) - 2 * _x(xargs, i, 4)):  # small-loop(at most 4)
            out.append(c)
    elif code == LAYER_SELECTIVE_SCAN:
        var dim = _scan_dim(xargs, i, cur)
        out.append(dim * _x(xargs, i, 0))  # A_log (dim, state)
        out.append(dim)                    # D
    elif code == LAYER_SSD_SCAN:  # Mamba-2 (lane neural-blocks-3)
        out.append(_x(xargs, i, 0))  # A_log (heads)
        out.append(_x(xargs, i, 0))  # D (heads)
    elif code == LAYER_TRAPEZOID_SCAN:  # Mamba-3 (lane neural-blocks-3-m3)
        out.append(_x(xargs, i, 0))        # D (heads)
    # lm_head (lane neural-blocks-3-lm)
    elif code == LAYER_LM_HEAD:
        # p090n-blocks: a tied head reads its embedding's table and owns no tensor
        if lm_head_tie(xargs, i) < 0:
            out.append(_x(xargs, i, 0) * cur.cols())  # weight (vocab, features)
    # end lm_head
    # nn-attention begin
    if nn_attention_is(code):
        return nn_attention_param_sizes(code, xargs, i, cur)
    # nn-attention end
    # nn-conv begin
    elif is_nn_conv(code):
        return nnc_param_sizes(code, xargs, i, cur)
    # nn-conv end
    # nn-activations begin
    elif is_nn_activation(code):
        return nn_act_param_sizes(code, _x(xargs, i, 0))
    # nn-activations end
    # nn-norms begin
    elif code == LAYER_GROUP_NORM:
        if _x(xargs, i, 2) == 1:
            out.append(_x(xargs, i, 1))  # weight (channels)
            out.append(_x(xargs, i, 1))  # bias
    elif code == LAYER_INSTANCE_NORM:
        if _x(xargs, i, 3) == 1:
            out.append(_x(xargs, i, 0))  # weight (channels)
            out.append(_x(xargs, i, 0))  # bias
        if _x(xargs, i, 4) == 1:
            out.append(_x(xargs, i, 0))  # running_mean
            out.append(_x(xargs, i, 0))  # running_var
    # nn-norms end
    # nn-conv3d begin
    # nn-layers-3d: one range test as before; codes 79, 80 tested only past it (log_softmax and projected_lstm,
    # which fall through here, pay one Int compare more per table call; nothing else does)
    if code >= LAYER_CONV3D:
        if code <= LAYER_ADAPTIVE_AVGPOOL3D:
            return conv3d_layer_sizes(code, xargs, i, cur)
        if is_nn_layers3d(code):
            return nn_layers3d_sizes(code, xargs, i, cur)
        if is_nn_afno(code):
            return nn_afno_sizes(code, xargs, i, cur)
        # p090n-blocks: after afno2d
        if is_nn_block_kind(code):
            return nbk_sizes(code, xargs, i, cur)
        # p090n-kinds2: after the block kinds
        if is_nn_moe(code):
            return nn_moe_sizes(code, xargs, i, cur)
        # nf-leftovers-2: after moe
        if is_nn_graph_kind(code):
            return ngk_sizes(code, xargs, i, cur)
        if is_nn_quadratic(code):
            return nn_quadratic_sizes(code, xargs, i, cur)
        if is_nn_equilibrium(code):
            return nn_equilibrium_sizes(code, xargs, i, cur)
    # nn-conv3d end
    return out^


def block_param_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """The checkpoint names (after the layer tag) of the tensors block_param_sizes lists for layer i (its
    arguments decide which tensors an optional-parameter layer has: lane nn-norms)."""
    var out = List[String]()
    if code == LAYER_RMS_NORM:
        out.append(".weight")
    elif code == LAYER_EMBEDDING:
        out.append(".weight")
    elif code == LAYER_ATTENTION:
        # lane w677 (S6): Sequential.attention (grouped-query, rotary, causal) has no PyTorch module; its projections
        # take the names Hugging Face's attention of that form gives them (LlamaAttention's q_proj / k_proj / v_proj /
        # o_proj, bias-free nn.Linear: '.q_proj.weight' ...); were '.q_weight' .. '.o_weight'
        out.append(".q_proj.weight")
        out.append(".k_proj.weight")
        out.append(".v_proj.weight")
        out.append(".o_proj.weight")
    elif code == LAYER_RECURRENT:
        # (lane w677: PyTorch's '_l<k>' / '_l<k>_reverse' follows each name: the record's suffix, state_dict's keys)
        out.append(".weight_ih")
        out.append(".weight_hh")
        if _x(xargs, i, 5) == 0:
            out.append(".bias_ih")
            out.append(".bias_hh")
    elif code == LAYER_PROJECTED_LSTM:
        out.append(".weight_ih")
        out.append(".weight_hh")
        if _x(xargs, i, 5) == 0:
            out.append(".bias_ih")
            out.append(".bias_hh")
        out.append(".weight_hr")
    elif code == LAYER_BATCH_NORM:
        if _x(xargs, i, 3) == 0:
            out.append(".weight")
            out.append(".bias")
        if _x(xargs, i, 4) == 0:
            out.append(".running_mean")
            out.append(".running_var")
    elif code == LAYER_SELECTIVE_SCAN:
        out.append(".A_log")
        out.append(".D")
    elif code == LAYER_SSD_SCAN:  # Mamba-2 (lane neural-blocks-3)
        out.append(".A_log")
        out.append(".D")
    elif code == LAYER_TRAPEZOID_SCAN:  # Mamba-3 (lane neural-blocks-3-m3)
        out.append(".D")
    # lm_head (lane neural-blocks-3-lm)
    elif code == LAYER_LM_HEAD:
        if lm_head_tie(xargs, i) < 0:
            out.append(".weight")
    # end lm_head
    # nn-attention begin
    if nn_attention_is(code):
        return nn_attention_param_names(code, xargs, i)
    # nn-attention end
    # nn-conv begin
    elif is_nn_conv(code):
        return nnc_param_names(code, xargs, i)
    # nn-conv end
    # nn-activations begin
    elif is_nn_activation(code):
        return nn_act_param_names(code)
    # nn-activations end
    # nn-norms begin
    elif code == LAYER_GROUP_NORM:
        if _x(xargs, i, 2) == 1:
            out.append(".weight")
            out.append(".bias")
    elif code == LAYER_INSTANCE_NORM:
        if _x(xargs, i, 3) == 1:
            out.append(".weight")
            out.append(".bias")
        if _x(xargs, i, 4) == 1:
            out.append(".running_mean")
            out.append(".running_var")
    # nn-norms end
    # nn-conv3d begin
    # nn-layers-3d: one range test as before; codes 79, 80 tested only past it (log_softmax and projected_lstm,
    # which fall through here, pay one Int compare more per table call; nothing else does)
    if code >= LAYER_CONV3D:
        if code <= LAYER_ADAPTIVE_AVGPOOL3D:
            return conv3d_layer_names(code, xargs, i)
        if is_nn_layers3d(code):
            return nn_layers3d_names(code, xargs, i)
        if is_nn_afno(code):
            return nn_afno_names(code, xargs, i)
        if is_nn_block_kind(code):
            return nbk_names(code, xargs, i)
        if is_nn_moe(code):
            return nn_moe_names(code, xargs, i)
        if is_nn_graph_kind(code):
            return ngk_names(code, xargs, i)
        if is_nn_quadratic(code):
            return nn_quadratic_names(code, xargs, i)
        if is_nn_equilibrium(code):
            return nn_equilibrium_names(code, xargs, i)
    # nn-conv3d end
    return out^


def block_chain_word(code: Int, xargs: List[Int], i: Int) -> Int:
    """WHAT BLOCK LAYER i DECLARES WHEN IT IS ONE ELEMENTWISE MAP (lane w1218; autograd/model.mojo THE SEQUENTIAL'S
    CHAIN): the step word of its own launch in a chain of such layers (autograd/import_ops.mojo `chain_step_word`: the
    family and the kind the layer's launch carries, no operand beside the value before it, no float), or -1 for a layer
    that is none. A ROW IS WRITTEN WITH THE READING OF THE LAYER'S FORWARD (`block_forward`): it must be ONE launch of
    OP_IMP_UNARY_FWD with that kind and no float, and nothing else:
      silu      imp_unary(.., IMP_SILU)
      gelu      imp_unary(.., IMP_GELU_TANH) where its first argument word is 1, else IMP_GELU_ERF
      softplus  imp_unary(.., IMP_SOFTPLUS)
    Every other block kind answers -1 until its forward is read for it (the activations of autograd/nn_activations.mojo
    and nn_extra.mojo carry floats or other launches: not read here). Asked once a layer when a call's plan is made."""
    if code == LAYER_SILU:
        return chain_step_word(CHAIN_IMPORT, IMP_SILU, 0, CHAIN_AT_SAME, 0)
    if code == LAYER_GELU:
        return chain_step_word(CHAIN_IMPORT, IMP_GELU_TANH if _x(xargs, i, 0) == 1 else IMP_GELU_ERF, 0, CHAIN_AT_SAME, 0)
    if code == LAYER_SOFTPLUS:
        return chain_step_word(CHAIN_IMPORT, IMP_SOFTPLUS, 0, CHAIN_AT_SAME, 0)
    return -1


def block_reads(code: Int, xargs: List[Int], i: Int, j: Int) -> Bool:
    """True when block layer i reads earlier layer j's output (not through its input)."""
    # nn-attention begin
    if nn_attention_is(code):
        return nn_attention_reads(code, xargs, i, j)
    # nn-attention end
    return code == LAYER_MULTIPLY and _x(xargs, i, 0) == j


# ---------------------------------------------------------------- init
def _fill[E: Exec](mut ex: E, dst: FP, n: Int, value: Float32) raises:
    var a = Args()
    a.p0 = dst
    a.f0 = value
    ex.launch[OP_FILL](a, n)


def _fan_in_bound(fan_in: Int) -> Float32:
    """PyTorch's nn.Linear weight bound, 1 / sqrt(fan_in) (autograd/model.mojo `model_fan_in_bound`'s operations: the
    one rule, written here because model.mojo imports this module)."""
    return ftz(identical_div(Float32(1), ftz(identical_sqrt(Float32(fan_in)))))


def block_init_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """Per parameter tensor: the uniform bound of its seeded init, or a negative value -v for a constant
    fill of v - 1 (RMSNorm's weight: -2 fills 1.0)."""
    var out = List[Float32]()
    if code == LAYER_RMS_NORM:
        out.append(Float32(-2))
    elif code == LAYER_EMBEDDING:
        # lane w640 (S5): PyTorch's nn.Embedding.reset_parameters, normal_(weight) = N(0, 1)
        # (torch/nn/modules/sparse.py:167); was Glorot's sqrt(6 / (V + D))
        out.append(BLOCK_INIT_NORMAL)
    elif code == LAYER_ATTENTION:
        # lane w640 (S5): each projection as PyTorch's nn.Linear(fan_in, fan_out, bias=False) initialises its
        # weight, U(+-1 / sqrt(fan_in)) (kaiming_uniform_(a=sqrt(5)); the q, k, v projections read the model width
        # d, the output projection the H hd head outputs); was Glorot's sqrt(6 / (fan_in + fan_out)) per projection
        var hh = _heads(xargs, i)
        var d = cur.d[1]
        var hd = d // hh[0]
        out.append(_fan_in_bound(d))
        out.append(_fan_in_bound(d))
        out.append(_fan_in_bound(d))
        out.append(_fan_in_bound(hh[0] * hd))
    elif code == LAYER_RECURRENT:
        # PyTorch's recurrent init: every tensor uniform in [-1/sqrt(hidden), 1/sqrt(hidden)]
        var b = ftz(identical_div(Float32(1), identical_sqrt(Float32(_x(xargs, i, 0)))))
        for _ in range(4 - 2 * _x(xargs, i, 5)):  # small-loop(4: the layer's parameter tensors, 2 without biases)
            out.append(b)
    elif code == LAYER_PROJECTED_LSTM:
        var b = ftz(identical_div(Float32(1), identical_sqrt(Float32(_x(xargs, i, 0)))))
        for _ in range(5 - 2 * _x(xargs, i, 5)):  # driver-loop: over the five parameter tensors (3 without biases)
            out.append(b)
    elif code == LAYER_BATCH_NORM:
        # PyTorch's: weight 1, bias 0, running_mean 0, running_var 1 (constant fills)
        if _x(xargs, i, 3) == 0:
            out.append(Float32(-2))
            out.append(Float32(-1))
        if _x(xargs, i, 4) == 0:
            out.append(Float32(-1))
            out.append(Float32(-2))
    elif code == LAYER_SELECTIVE_SCAN:
        # Mamba's init: A_log[d, n] = log(n + 1) (S4D-real), D = 1
        out.append(BLOCK_INIT_S4D)
        out.append(Float32(-2))
    elif code == LAYER_SSD_SCAN:
        # Mamba-2 (lane neural-blocks-3): A_log[h] = log(h + 1), so A spans -1 .. -heads; D = 1
        out.append(BLOCK_INIT_S4D)
        out.append(Float32(-2))
    elif code == LAYER_TRAPEZOID_SCAN:  # Mamba-3 (lane neural-blocks-3-m3): D = 1
        out.append(Float32(-2))
    # lm_head (lane neural-blocks-3-lm): PyTorch's Linear init, uniform in [-1/sqrt(features), 1/sqrt(features)]
    elif code == LAYER_LM_HEAD:
        if lm_head_tie(xargs, i) < 0:
            out.append(ftz(identical_div(Float32(1), identical_sqrt(Float32(cur.cols())))))
    # end lm_head
    # nn-attention begin
    if nn_attention_is(code):
        return nn_attention_init_bounds(code, xargs, i, cur)
    # nn-attention end
    # nn-conv begin
    elif is_nn_conv(code):
        return nnc_init_bounds(code, xargs, i, cur)
    # nn-conv end
    # nn-activations begin
    elif is_nn_activation(code):
        return nn_act_init_bounds(code, _x(xargs, i, 1))
    # nn-activations end
    # nn-norms begin: PyTorch's weight 1, bias 0, running_mean 0, running_var 1 (constant fills)
    elif code == LAYER_GROUP_NORM:
        if _x(xargs, i, 2) == 1:
            out.append(Float32(-2))
            out.append(Float32(-1))
    elif code == LAYER_INSTANCE_NORM:
        if _x(xargs, i, 3) == 1:
            out.append(Float32(-2))
            out.append(Float32(-1))
        if _x(xargs, i, 4) == 1:
            out.append(Float32(-1))
            out.append(Float32(-2))
    # nn-norms end
    # nn-conv3d begin
    # nn-layers-3d: one range test as before; codes 79, 80 tested only past it (log_softmax and projected_lstm,
    # which fall through here, pay one Int compare more per table call; nothing else does)
    if code >= LAYER_CONV3D:
        if code <= LAYER_ADAPTIVE_AVGPOOL3D:
            return conv3d_layer_bounds(code, xargs, i, cur)
        if is_nn_layers3d(code):
            return nn_layers3d_bounds(code, xargs, i, cur)
        if is_nn_afno(code):
            return nn_afno_bounds(code, xargs, i, cur)
        if is_nn_block_kind(code):
            return nbk_bounds(code, xargs, i, cur)
        if is_nn_moe(code):
            return nn_moe_bounds(code, xargs, i, cur)
        if is_nn_graph_kind(code):
            return ngk_bounds(code, xargs, i, cur)
        if is_nn_quadratic(code):
            return nn_quadratic_bounds(code, xargs, i, cur)
        if is_nn_equilibrium(code):
            return nn_equilibrium_bounds(code, xargs, i, cur)
    # nn-conv3d end
    return out^


# ---------------------------------------------------------------- forward
def _p[E: Exec](mut tape: Tape, mut ex: E, P: FP, Gr: FP, off: Int, rows: Int, cols: Int, train: Bool) raises -> Tensor:
    if train:
        return tape.variable_into(ex, P.unsafe_offset(off), Gr.unsafe_offset(off), rows, cols)
    return tape.variable(ex, P.unsafe_offset(off), rows, cols, False)


def zero_bias[E: Exec](mut tape: Tape, mut ex: E, width: Int, train: Bool) raises -> Tensor:
    """The (1, width) zeros a recurrent layer or a layer norm with bias=False (lane w1369) reads where its bias would
    be: no parameter. `train`: the node takes a gradient nobody reads, which those layers' rules write on every call
    (autograd/rules_recurrent.mojo `_linear_bwd`, `_layer_bwd`; autograd/layers.mojo)."""
    var zeros = tape.reserve(ex, width)
    _fill(ex, zeros, width, Float32(0))
    return tape.variable(ex, zeros, 1, width, train)


def _sh(dims: List[Int]) raises -> ShapeN:
    return rn_shape(dims, "model")


def _attention_mask[E: Exec](mut tape: Tape, mut ex: E, T: Int, window: Int) raises -> Tensor:
    """The (T, T) condition, nonzero where query i may NOT read key j: j > i, and with a window also
    i - j >= window. Built on the executor from iota positions (no host loop over positions)."""
    var pos = tape.reserve(ex, T)
    var a = Args()
    a.p0 = pos
    ex.launch[OP_SEQ_IOTA](a, T)
    var col = tape.variable(ex, pos, T, 1, False)
    var row = tape.view_nd(ex, col, ShapeN.matrix(1, T))
    var cond = imp_binary(tape, ex, row, col, IMP_GT)
    if window > 0:
        var diff = rankn_binary(tape, ex, col, row, SUBTRACT)
        var wp = tape.reserve(ex, 1)
        _fill(ex, wp, 1, Float32(window))
        var w = tape.variable(ex, wp, 1, 1, False)
        cond = imp_binary(tape, ex, cond, imp_binary(tape, ex, diff, w, IMP_GE), IMP_OR)
    return cond


def block_attention[E: Exec](
    mut tape: Tape, mut ex: E, h: Tensor, wq: Tensor, wk: Tensor, wv: Tensor, wo: Tensor,
    B: Int, T: Int, D: Int, H: Int, Hk: Int, rotary: Bool, theta: Float32, window: Int, causal: Bool,
) raises -> Tensor:
    """Multi-head (grouped-query when Hk < H) self-attention of h (B, T, D) with weights (in, out):
    softmax(q k^T / sqrt(hd) + mask) v, then the output projection. Query head g of kv group k is head
    k * (H / Hk) + g (Llama's repeat_kv order)."""
    var hd = D // H
    var G = H // Hk
    var q = tape.linear(ex, h, wq, None, 0)
    var k = tape.linear(ex, h, wk, None, 0)
    var v = tape.linear(ex, h, wv, None, 0)
    var q3: List[Int] = [B, T, H * hd]
    var k3: List[Int] = [B, T, Hk * hd]
    q = tape.view_nd(ex, q, _sh(q3))
    k = tape.view_nd(ex, k, _sh(k3))
    v = tape.view_nd(ex, v, _sh(k3))
    if rotary:
        q = graph_rotary(tape, ex, q, hd, 0, theta)
        k = graph_rotary(tape, ex, k, hd, 0, theta)
    var q5: List[Int] = [B, T, Hk, G, hd]
    var k5: List[Int] = [B, T, Hk, 1, hd]
    var qp: List[Int] = [0, 2, 3, 1, 4]   # (B, Hk, G, T, hd)
    var kp: List[Int] = [0, 2, 3, 4, 1]   # (B, Hk, 1, hd, T)
    var qh = tape.permute(ex, tape.view_nd(ex, q, _sh(q5)), qp)
    var kt = tape.permute(ex, tape.view_nd(ex, k, _sh(k5)), kp)
    var vh = tape.permute(ex, tape.view_nd(ex, v, _sh(k5)), qp)
    var scores = rankn_matmul(tape, ex, qh, kt)
    scores = tape.scale(ex, scores, ftz(identical_div(Float32(1), identical_sqrt(Float32(hd)))))
    if causal:
        var cond = _attention_mask(tape, ex, T, window)
        var mp = tape.reserve(ex, 1)
        _fill(ex, mp, 1, ATTENTION_MASKED)
        var masked = tape.variable(ex, mp, 1, 1, False)
        scores = imp_where(tape, ex, cond, masked, scores)
    var probs = tape.softmax(ex, scores)
    var s5: List[Int] = [B, Hk, G, T, T]
    probs = tape.view_nd(ex, probs, _sh(s5))
    var ctx = rankn_matmul(tape, ex, probs, vh)
    var cp: List[Int] = [0, 3, 1, 2, 4]   # (B, T, Hk, G, hd)
    ctx = tape.permute(ex, ctx, cp)
    var c3: List[Int] = [B, T, H * hd]
    ctx = tape.view_nd(ex, ctx, _sh(c3))
    var y = tape.linear(ex, ctx, wo, None, 0)
    var y3: List[Int] = [B, T, D]
    return tape.view_nd(ex, y, _sh(y3))


def block_recurrent[E: Exec](
    mut tape: Tape, mut ex: E, h: Tensor, w_ih: Tensor, w_hh: Tensor, b_ih: Tensor, b_hh: Tensor,
    B: Int, T: Int, F: Int, Hs: Int, cell: Int, lengths: Optional[FP] = None,
    reverse: Bool = False, final: Bool = False,
) raises -> Tensor:
    """One recurrent layer over h (B, T, F) from a zero state: (B, T, hidden), every step's state.

    `reverse` (lane nn-recurrent): over each row's steps in reverse order, from its own last valid step (the
    output past a row's length is 0, PyTorch's padding); `final`: the final state (B, 1, hidden) instead.

    With `lengths` (B float32 row lengths on the executor; lane seq-blocks-3) a row's padded steps
    (at or past its length) are packed-sequence steps: their inputs are replaced by +0.0 (a select on
    the executor, so no value of theirs, not even inf or NaN, reaches a product) and the cell's length
    mask carries the state through them (rnn_scan_op); their outputs repeat the state at the row's
    last valid step."""
    var src = h
    if lengths:
        var cond = nn_rnn_pad_mask[E, False](tape, ex, lengths.value(), T, B)
        var c3: List[Int] = [B, T, 1]
        cond = tape.view_nd(ex, cond, _sh(c3))
        var zp = tape.reserve(ex, 1)
        _fill(ex, zp, 1, Float32(0))
        var zero = tape.variable(ex, zp, 1, 1, False)
        src = imp_where(tape, ex, cond, zero, h)
    var tp: List[Int] = [1, 0, 2]
    var xt = tape.permute(ex, src, tp)
    var tm = tape.view_nd(ex, xt, ShapeN.matrix(T * B, F))
    # nn-recurrent: `reverse` is the same scan walking time from T - 1 down (rnn_scan_op); its output is in time
    # order. `final` is the state after the last step walked: time T - 1 forward, time 0 reverse.
    var y = rnn_scan_op(tape, ex, tm, w_ih, w_hh, b_ih, b_hh, cell, T, B,
                        nn_rnn_reverse_lengths(lengths) if reverse else lengths, reverse)
    if final:
        return nn_rnn_final(tape, ex, y, T, B, Hs, 0 if reverse else T - 1)
    var y3: List[Int] = [T, B, Hs]
    var yt = tape.view_nd(ex, y, _sh(y3))
    return tape.permute(ex, yt, tp)


def _batch_norm_bare[E: Exec](
    mut tape: Tape, mut ex: E, P: FP, Gr: FP, off: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, h: Tensor,
    B: Int, train: Bool,
) raises -> Tensor:
    """batch_norm1d / 2d / 3d with affine=False, track_running_stats=False or both (lane w1369): the same bodies
    (rankn_batch_norm_core) with the scale and shift, or the running statistics, left out. Without running
    statistics the rows of the call normalize themselves in training and in prediction, as torch.nn.BatchNorm*d
    does; one value a channel has no spread and is refused in PyTorch's words."""
    var channels = _x(xargs, i, 0)
    var tracked = _x(xargs, i, 4) == 0
    var gamma: Optional[Tensor] = None
    var beta: Optional[Tensor] = None
    var at = off
    if _x(xargs, i, 3) == 0:
        gamma = _p(tape, ex, P, Gr, off, 1, channels, train)
        beta = _p(tape, ex, P, Gr, off + channels, 1, channels, train)
        at += 2 * channels
    var running: Optional[FP] = None
    if tracked:
        running = P.unsafe_offset(at)
    var rest = cur.count() // channels
    if not tracked and B * rest < 2:
        raise Error("ValueError: Expected more than 1 value per channel when training, got input size ["
                    + String(B) + ", " + String(channels) + "]")
    var dims: List[Int] = [B, channels, rest]
    var x3 = tape.view_nd(ex, h, _sh(dims))
    return rankn_batch_norm_core(tape, ex, x3, gamma, beta, running, f, bn_momentum(xargs, i), train or not tracked)


def block_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN,
    P: FP, Gr: FP, off: Int, h: Tensor, other: Optional[Tensor], train: Bool, lengths: Optional[FP] = None,
    rt: Int = 0,
) raises -> Tensor:
    """Record block layer i on the tape from h (B,) + cur; `other` is the earlier output a multiply
    layer reads; `lengths` the batch rows' sequence lengths a recurrent layer reads (None: none); `rt` the
    call's BlockKindRuntime (autograd/nn_block_kinds.mojo; 0: none) the block kinds and a tied head read."""
    var B = tape.rows(h) * tape.cols(h) // cur.count()
    var a0 = _x(xargs, i, 0)
    var a1 = _x(xargs, i, 1)
    if code == LAYER_SILU:
        return imp_unary(tape, ex, h, IMP_SILU)
    if code == LAYER_GELU:
        return imp_unary(tape, ex, h, IMP_GELU_TANH if a0 == 1 else IMP_GELU_ERF)
    if code == LAYER_SOFTPLUS:
        return imp_unary(tape, ex, h, IMP_SOFTPLUS)
    if code == LAYER_RMS_NORM:
        var w = _p(tape, ex, P, Gr, off, 1, cur.cols(), train)
        return graph_rms_norm(tape, ex, h, w, f)
    if code == LAYER_ROTARY:
        return graph_rotary(tape, ex, h, a0, 0, f)
    if code == LAYER_MULTIPLY:
        if not other:
            raise Error("model: multiply reads an earlier output")
        return tape.multiply(ex, h, other.value())
    if code == LAYER_NARROW:
        return rankn_narrow(tape, ex, h, a0 + 1, a1, _x(xargs, i, 2))
    if code == LAYER_EMBEDDING:
        var table = _p(tape, ex, P, Gr, off, a0, a1, train)
        var ids = List[Tensor]()
        ids.append(h)
        var axes: List[Int] = [0]
        return imp_gather_nd(tape, ex, table, ids, axes)
    if code == LAYER_ATTENTION:
        var hh = _heads(xargs, i)
        var T = cur.d[0]
        var D = cur.d[1]
        var hd = D // hh[0]
        var nq = D * hh[0] * hd
        var nk = D * hh[1] * hd
        var wq = _p(tape, ex, P, Gr, off, D, hh[0] * hd, train)
        var wk = _p(tape, ex, P, Gr, off + nq, D, hh[1] * hd, train)
        var wv = _p(tape, ex, P, Gr, off + nq + nk, D, hh[1] * hd, train)
        var wo = _p(tape, ex, P, Gr, off + nq + 2 * nk, hh[0] * hd, D, train)
        return block_attention(tape, ex, h, wq, wk, wv, wo, B, T, D, hh[0], hh[1], _x(xargs, i, 2) == 1, f,
                               _x(xargs, i, 3), _x(xargs, i, 4) == 1)
    if code == LAYER_RECURRENT:
        var T = cur.d[0]
        var F = cur.d[1]
        var cell = _cell(a1)
        var gh = gates_of(cell) * a0
        if _x(xargs, i, 5) == 1:  # lane w1369: bias=False
            return block_recurrent(
                tape, ex, h, _p(tape, ex, P, Gr, off, gh, F, train), _p(tape, ex, P, Gr, off + gh * F, gh, a0, train),
                zero_bias(tape, ex, gh, train), zero_bias(tape, ex, gh, train), B, T, F, a0, cell, lengths,
                _x(xargs, i, 2) == 1, _x(xargs, i, 3) == 1)
        var w_ih = _p(tape, ex, P, Gr, off, gh, F, train)
        var w_hh = _p(tape, ex, P, Gr, off + gh * F, gh, a0, train)
        var b_ih = _p(tape, ex, P, Gr, off + gh * F + gh * a0, 1, gh, train)
        var b_hh = _p(tape, ex, P, Gr, off + gh * F + gh * a0 + gh, 1, gh, train)
        return block_recurrent(tape, ex, h, w_ih, w_hh, b_ih, b_hh, B, T, F, a0, cell, lengths,
                               _x(xargs, i, 2) == 1, _x(xargs, i, 3) == 1)  # nn-recurrent: reverse, final
    if code == LAYER_BATCH_NORM:
        # (B, C, rest): the channel axis is the sample's first; running statistics after weight and bias
        if _x(xargs, i, 3) + _x(xargs, i, 4) != 0:
            return _batch_norm_bare(tape, ex, P, Gr, off, xargs, i, f, cur, h, B, train)
        var gamma = _p(tape, ex, P, Gr, off, 1, a0, train)
        var beta = _p(tape, ex, P, Gr, off + a0, 1, a0, train)
        var bd = rn_dims(cur)
        var xd = List[Int]()
        xd.append(B)
        xd.append(a0)
        var rest = 1
        for k in range(1, len(bd)):  # small-loop(ndim: the sample rank, at most 3): shape metadata, no data
            rest *= bd[k]
        xd.append(rest)
        var x3 = tape.view_nd(ex, h, _sh(xd))
        return rankn_batch_norm(tape, ex, x3, gamma, beta, P.unsafe_offset(off).unsafe_offset(2 * a0), f, bn_momentum(xargs, i), train)
    if code == LAYER_SELECTIVE_SCAN:
        var dim = _scan_dim(xargs, i, cur)
        var u = rankn_narrow(tape, ex, h, 2, 0, dim)
        var dl = rankn_narrow(tape, ex, h, 2, dim, dim)
        var bm = rankn_narrow(tape, ex, h, 2, 2 * dim, a0)
        var cm = rankn_narrow(tape, ex, h, 2, 2 * dim + a0, a0)
        var a_log = _p(tape, ex, P, Gr, off, dim, a0, train)
        var d_skip = _p(tape, ex, P, Gr, off + dim * a0, 1, dim, train)
        return graph_selective_scan(tape, ex, u, dl, bm, cm, a_log, d_skip)
    if code == LAYER_SSD_SCAN:  # Mamba-2 (lane neural-blocks-3)
        var wide = a0 * SSD_HEADDIM + 2 * SSD_STATES
        var xbc = rankn_narrow(tape, ex, h, 2, 0, wide)
        var dts = rankn_narrow(tape, ex, h, 2, wide, a0)
        var a_log2 = _p(tape, ex, P, Gr, off, 1, a0, train)
        var d_skip2 = _p(tape, ex, P, Gr, off + a0, 1, a0, train)
        return graph_ssd_scan(tape, ex, xbc, dts, a_log2, d_skip2)
    # Mamba-3 (lane neural-blocks-3-m3): [v | k | q | dt | A | trap] as narrow views
    if code == LAYER_TRAPEZOID_SCAN:
        var tv = _trap_v(xargs, i, cur)
        var tk = a0 * _x(xargs, i, 1)
        var v = rankn_narrow(tape, ex, h, 2, 0, tv)
        var k = rankn_narrow(tape, ex, h, 2, tv, tk)
        var q = rankn_narrow(tape, ex, h, 2, tv + tk, tk)
        var dt = rankn_narrow(tape, ex, h, 2, tv + 2 * tk, a0)
        var av = rankn_narrow(tape, ex, h, 2, tv + 2 * tk + a0, a0)
        var tr = rankn_narrow(tape, ex, h, 2, tv + 2 * tk + 2 * a0, a0)
        var t_skip = _p(tape, ex, P, Gr, off, 1, a0, train)
        return graph_trapezoid_scan(tape, ex, v, k, q, dt, av, tr, t_skip, a0)
    # lm_head (lane neural-blocks-3-lm): the logits (B,) + cur[:-1] + (vocab,), h @ weight^T
    if code == LAYER_LM_HEAD:
        # p090n-blocks: a tied head reads its embedding's table (one word compare a recorded head)
        if lm_head_tie(xargs, i) >= 0:
            return graph_transformer_linear(tape, ex, h, nbk_tied_weight(tape, ex, xargs, i, cur.cols(), P, train, rt))
        var w = _p(tape, ex, P, Gr, off, a0, cur.cols(), train)
        return graph_transformer_linear(tape, ex, h, w)
    # end lm_head
    # nn-conv begin
    if is_nn_conv(code):
        return nnc_forward(tape, ex, code, xargs, i, f, cur, P, Gr, off, h, train)
    # nn-conv end
    # nn-activations begin
    if is_nn_activation(code):
        return nn_act_forward(tape, ex, code, a0, f, cur, P, Gr, off, h, train)
    # nn-activations end
    # nn-norms begin: (B,) + (C, *) samples; weight and bias first, then the running statistics (bn_state)
    if code == LAYER_GROUP_NORM:
        var gc = a1
        var gw: Optional[Tensor] = None
        var gb: Optional[Tensor] = None
        if _x(xargs, i, 2) == 1:
            gw = _p(tape, ex, P, Gr, off, 1, gc, train)
            gb = _p(tape, ex, P, Gr, off + gc, 1, gc, train)
        return graph_group_norm(tape, ex, h, B, gc, cur.count() // gc, a0, gw, gb, f)
    if code == LAYER_INSTANCE_NORM:
        var iw: Optional[Tensor] = None
        var ib: Optional[Tensor] = None
        var affine = _x(xargs, i, 3) == 1
        if affine:
            iw = _p(tape, ex, P, Gr, off, 1, a0, train)
            ib = _p(tape, ex, P, Gr, off + a0, 1, a0, train)
        var running: Optional[FP] = None
        if _x(xargs, i, 4) == 1:
            running = P.unsafe_offset(off).unsafe_offset(2 * a0 if affine else 0)
        return graph_instance_norm(tape, ex, h, B, a0, cur.count() // a0, iw, ib, running, bn_momentum(xargs, i), f,
                                   train)
    # nn-norms end
    # nn-losses-2 begin
    if code == LAYER_LOG_SOFTMAX:
        return nn_log_softmax_forward(tape, ex, a0, cur, h)
    # nn-losses-2 end
    # nn-conv3d begin
    if is_conv3d_layer(code):
        return conv3d_layer_forward(tape, ex, code, xargs, i, cur, P, Gr, off, h, train)
    # nn-conv3d end
    if code == LAYER_PROJECTED_LSTM:
        var F = cur.d[1]
        var projection = _x(xargs, i, 4)
        var gh = 4 * a0
        var wi = _p(tape, ex, P, Gr, off, gh, F, train)
        var wh = _p(tape, ex, P, Gr, off + gh * F, gh, projection, train)
        var bias = off + gh * (F + projection)
        var bare = _x(xargs, i, 5) == 1  # lane w1369: bias=False
        var bi = zero_bias(tape, ex, gh, False) if bare else _p(tape, ex, P, Gr, bias, 1, gh, train)
        var bh = zero_bias(tape, ex, gh, False) if bare else _p(tape, ex, P, Gr, bias + gh, 1, gh, train)
        var hr = _p(tape, ex, P, Gr, bias if bare else bias + 2 * gh, projection, a0, train)
        var axes: List[Int] = [1, 0, 2]
        var xt = tape.permute(ex, h, axes)
        var lens = Optional[Tensor](None)
        if lengths:
            lens = tape.variable(ex, lengths.value(), B, 1, False)
        var reverse = _x(xargs, i, 2) == 1
        if _x(xargs, i, 3) == 1:
            var states = projected_lstm[E, True](tape, ex, xt, wi, wh, bi, bh, hr, reverse, None, None, lens)
            return tape.view_nd(ex, states[1], rn_shape([B, 1, projection], "projected LSTM final"))
        var states = projected_lstm(tape, ex, xt, wi, wh, bi, bh, hr, reverse, None, None, lens)
        return tape.permute(ex, states[0], axes)
    # nn-layers-3d: after every older code (only an unknown code reaches here)
    if is_nn_layers3d(code):
        return nn_layers3d_forward(tape, ex, code, xargs, i, f, cur, P, Gr, off, h, train)
    # nn-3d-infer: after every code of before (nn-layers-3d's included); h is (B,) + cur, so sample axis k is tensor axis k + 1
    if code == LAYER_FLIP:
        return rankn_flip(tape, ex, h, flip_sample_mask(a0, cur.ndim, "model") << 1)
    # fft-3: after every code of before (flip's included)
    if is_nn_afno(code):
        if len(tape.fft_rule) == 0 and tape.is_recording():
            tape.fft_rule = fn_rule_fft_words()  # lane w1119: its transforms' derivative, the FFT family's, once per tape
        return nn_afno_forward(tape, ex, code, xargs, i, f, cur, P, Gr, off, h, train)
    # nn-extra: after every code of before (afno2d's included)
    if is_nn_extra(code):
        return nn_extra_forward(tape, ex, code, a0, a1, f, cur, h)
    # p090n-blocks: after every code of before (nn-extra's included)
    if is_nn_block_kind(code):
        return nbk_forward(tape, ex, code, xargs, i, f, cur, P, Gr, off, h, train, rt)
    # p090n-kinds2: after every code of before (the block kinds' included)
    if is_nn_moe(code):
        return nn_moe_forward(tape, ex, code, xargs, i, cur, P, Gr, off, h, train)
    # nf-leftovers-2: after every code of before (moe's included); the call's graph rides in the block runtime
    if is_nn_graph_kind(code):
        return ngk_forward(tape, ex, code, xargs, i, f, cur, P, Gr, off, h, train, nbk_graph_address(rt))
    if is_nn_sparsemax(code):  # after every code of before
        return nn_sparsemax_forward(tape, ex, code, a0, a1, cur, h)
    if is_nn_quadratic(code):  # after every code of before
        return nn_quadratic_forward(tape, ex, code, xargs, i, f, cur, P, Gr, off, h, train)
    if is_nn_equilibrium(code):  # after every code of before
        return nn_equilibrium_forward(tape, ex, code, xargs, i, f, cur, P, Gr, off, h, train)
    raise Error("model: unknown block code " + String(code))


# lm_head (lane neural-blocks-3-lm)
def block_lm_head_loss[E: Exec](
    mut tape: Tape, mut ex: E, xargs: List[Int], i: Int, cur: ShapeN, P: FP, Gr: FP, off: Int,
    hidden: Tensor, codes: Tensor, train: Bool, rt: Int = 0, ignore: Bool = False, ignore_index: Int = -100,
) raises -> Tensor:
    """The token cross-entropy of lm_head layer i from its input `hidden` ((B,) + cur) against `codes` (one
    class value per token, B * cur.rows() of them): the fused head-and-loss op (autograd/lm_head_v2_graph.mojo),
    which never forms the logits; the mean over every token. `ignore` (lane p090n-bytelm2, the call's decision):
    tokens whose code is ignore_index train nothing and the mean is over the others."""
    var width = cur.cols()
    var rows = tape.rows(hidden) * tape.cols(hidden) // width
    # p090n-blocks: a tied head's weight is its embedding's table (`rt` the call's BlockKindRuntime)
    var w: Tensor
    if lm_head_tie(xargs, i) >= 0:
        w = nbk_tied_weight(tape, ex, xargs, i, width, P, train, rt)
    else:
        w = _p(tape, ex, P, Gr, off, _x(xargs, i, 0), width, train)
    return graph_lm_head_v2(tape, ex, hidden, w, codes, rows, _x(xargs, i, 0), width, ignore, ignore_index)
# end lm_head


# ---------------------------------------------------------------- backward
struct ModelRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The backward of a version-2 Sequential description: ImportRules (import family + RankNRules,
    which holds NeuralRules and TransformerPrimitiveRules) plus RecurrentRules (16..18); the block kinds'
    recorded step-op runs (tags 108..111) through StepOpRules over the call's step entries at `scratch`."""

    #: p090n-blocks: the address of the call's BlockStepScratch (autograd/nn_block_kinds.mojo
    #: BlockKindRuntime.scratch_address); 0 for a model without block kinds, whose backward is the one of before
    var scratch: Int

    def __init__(out self):
        self.scratch = 0

    def __init__(out self, scratch: Int):
        self.scratch = scratch

    @staticmethod
    def _recurrent(tag: Int) -> Bool:
        return tag == RNN_LINEAR or tag == RNN_LAYER or tag == RNN_LAST_STEP

    @staticmethod
    def _ssm(tag: Int) -> Bool:
        return tag >= SSM_TAG_FIRST and tag <= SSM_TAG_LAST

    def supports(self, tag: Int) -> Bool:
        # nn-attention begin
        if nn_attention_rule(tag):
            return True
        # nn-attention end
        # nn-losses-2 begin
        if NnCtcRules.owns(tag):
            return True
        # nn-losses-2 end
        if Self._recurrent(tag):
            return True
        # lm_head (lane neural-blocks-3-lm): the fused head's tag, StepOpRules' own answers
        if tag == LM_HEAD_V2_TAG:
            return True
        if Self._ssm(tag):
            return SsmRules().supports(tag)
        # nn-conv begin
        if NnConvRules.owns(tag):
            return NnConvRules().supports(tag)
        # nn-conv end
        # p090n-blocks: the block step tags, after every tag of before
        if step_tag_code(tag) != 0:
            return self.scratch != 0
        # p090n-kinds2: the moe layer's three tags (route_ops' MoeRules), after every tag of before
        if moe_owns(tag):
            return True
        # nf-leftovers-2: the graph and spectral layers' tag (NgkRules), after every tag of before
        if ngk_owns(tag):
            return True
        if NnSparsemaxRules.owns(tag):  # after every tag of before
            return True
        if NnQuadraticRules.owns(tag):  # after every tag of before
            return True
        if NnEquilibriumRules.owns(tag):  # after every tag of before
            return True
        return ImportRules().supports(tag)

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # nn-attention begin
        if nn_attention_rule(tag):
            return NNAttentionRules().zeroed_destination(tag, saved, edge)
        # nn-attention end
        # nn-losses-2 begin
        if NnCtcRules.owns(tag):
            return NnCtcRules().zeroed_destination(tag, saved, edge)
        # nn-losses-2 end
        if Self._recurrent(tag):
            return RecurrentRules().zeroed_destination(tag, saved, edge)
        if tag == LM_HEAD_V2_TAG:
            return StepOpRules(0).zeroed_destination(tag, saved, edge)
        if Self._ssm(tag):
            return SsmRules().zeroed_destination(tag, saved, edge)
        # nn-conv begin
        if NnConvRules.owns(tag):
            return NnConvRules().zeroed_destination(tag, saved, edge)
        # nn-conv end
        if step_tag_code(tag) != 0:
            return StepOpRules(self.scratch).zeroed_destination(tag, saved, edge)
        if moe_owns(tag):
            return False  # route_ops MoeRules: every launch stores every destination word
        if ngk_owns(tag):
            return NgkRules().zeroed_destination(tag, saved, edge)
        if NnSparsemaxRules.owns(tag):
            return NnSparsemaxRules().zeroed_destination(tag, saved, edge)
        if NnQuadraticRules.owns(tag):
            return NnQuadraticRules().zeroed_destination(tag, saved, edge)
        if NnEquilibriumRules.owns(tag):
            return NnEquilibriumRules().zeroed_destination(tag, saved, edge)
        return ImportRules().zeroed_destination(tag, saved, edge)

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # nn-attention begin
        if nn_attention_rule(tag):
            return NNAttentionRules().writes_total(tag, saved, edge)
        # nn-attention end
        # nn-losses-2 begin
        if NnCtcRules.owns(tag):
            return NnCtcRules().writes_total(tag, saved, edge)
        # nn-losses-2 end
        if Self._recurrent(tag):
            return RecurrentRules().writes_total(tag, saved, edge)
        if tag == LM_HEAD_V2_TAG:
            return StepOpRules(0).writes_total(tag, saved, edge)
        if Self._ssm(tag):
            return SsmRules().writes_total(tag, saved, edge)
        # nn-conv begin
        if NnConvRules.owns(tag):
            return NnConvRules().writes_total(tag, saved, edge)
        # nn-conv end
        if step_tag_code(tag) != 0:
            return StepOpRules(self.scratch).writes_total(tag, saved, edge)
        if moe_owns(tag):
            return False  # route_ops MoeRules: the plain contract (the tape adds x's two contributions)
        if ngk_owns(tag):
            return False
        if NnSparsemaxRules.owns(tag):
            return NnSparsemaxRules().writes_total(tag, saved, edge)
        if NnQuadraticRules.owns(tag):
            return NnQuadraticRules().writes_total(tag, saved, edge)
        if NnEquilibriumRules.owns(tag):
            return NnEquilibriumRules().writes_total(tag, saved, edge)
        return ImportRules().writes_total(tag, saved, edge)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        # nn-attention begin
        if nn_attention_rule(tag):
            NNAttentionRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
            return
        # nn-attention end
        # nn-losses-2 begin
        if NnCtcRules.owns(tag):
            NnCtcRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
            return
        # nn-losses-2 end
        if Self._recurrent(tag):
            RecurrentRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        elif tag == LM_HEAD_V2_TAG:
            StepOpRules(0).apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        elif Self._ssm(tag):
            SsmRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        # nn-conv begin
        elif NnConvRules.owns(tag):
            NnConvRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        # nn-conv end
        # p090n-blocks: the block step tags (StepOpRules' rule over the call's step entries)
        elif step_tag_code(tag) != 0:
            StepOpRules(self.scratch).apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        # p090n-kinds2: the moe layer's nodes, route_ops' MoeRules over the node's own sizes and routing buffers
        elif moe_owns(tag):
            # the node's sizes and routing buffers ride in its saved words (autograd/nn_moe.mojo: i0 T, i1 D, i2 F,
            # i3 E, i4 k, i5 renorm, i6 hidden_act's code; p0 picks, p1 logits, p2 order, p3 poff)
            MoeRules(saved.i0, saved.i1, saved.i2, saved.i3, saved.i4, saved.i5, saved.p0, saved.p1, saved.p2,
                     saved.p3, saved.i6).apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        # nf-leftovers-2: the graph and spectral layers' node, the layer's neuralops backward program
        elif ngk_owns(tag):
            NgkRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        elif NnSparsemaxRules.owns(tag):
            NnSparsemaxRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        elif NnQuadraticRules.owns(tag):
            NnQuadraticRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        elif NnEquilibriumRules.owns(tag):
            NnEquilibriumRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)
        else:
            ImportRules().apply(ex, tag, saved, output, upstream, inputs, gradients, rows, cols)


# ---------------------------------------------------------------- weight import / export (load_state_dict, state_dict)
def block_tensor_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int, torch_layout: Bool) -> List[Int]:
    """The shape of block layer i's parameter tensor `slot` as a source gives it: PyTorch's layout
    (torch_layout; a projection weight (out, in)) or params_' own (a projection weight (in, out))."""
    var out = List[Int]()
    if code == LAYER_RMS_NORM:
        out.append(cur.cols())
    elif code == LAYER_EMBEDDING:
        out.append(_x(xargs, i, 0))
        out.append(_x(xargs, i, 1))
    elif code == LAYER_ATTENTION:
        var hh = _heads(xargs, i)
        var d = cur.d[1]
        var hd = d // hh[0]
        var fi = d if slot < 3 else hh[0] * hd
        var fo = d if slot == 3 else (hh[0] if slot == 0 else hh[1]) * hd
        if torch_layout:
            out.append(fo)
            out.append(fi)
        else:
            out.append(fi)
            out.append(fo)
    elif code == LAYER_RECURRENT:
        # PyTorch's layout is params_' own
        var hsz = _x(xargs, i, 0)
        var gh = gates_of(_cell_of(_x(xargs, i, 1))) * hsz
        out.append(gh)
        if slot == 0:
            out.append(cur.d[1])
        elif slot == 1:
            out.append(hsz)
    elif code == LAYER_PROJECTED_LSTM:
        var H = _x(xargs, i, 0)
        var P = _x(xargs, i, 4)
        out.append(P if slot == 4 else 4 * H)
        if slot == 0:
            out.append(cur.d[1])
        elif slot == 1:
            out.append(P)
        elif slot == 4:
            out.append(H)
    elif code == LAYER_BATCH_NORM:
        out.append(_x(xargs, i, 0))
    elif code == LAYER_SELECTIVE_SCAN:
        var dim = _scan_dim(xargs, i, cur)
        out.append(dim)
        if slot == 0:
            out.append(_x(xargs, i, 0))
    elif code == LAYER_SSD_SCAN:  # Mamba-2 (lane neural-blocks-3): A_log and D are (heads)
        out.append(_x(xargs, i, 0))
    elif code == LAYER_TRAPEZOID_SCAN:  # Mamba-3 (lane neural-blocks-3-m3): D is (heads)
        out.append(_x(xargs, i, 0))
    # lm_head (lane neural-blocks-3-lm): (vocab, features) in both layouts (PyTorch's Linear weight)
    elif code == LAYER_LM_HEAD:
        if lm_head_tie(xargs, i) < 0:
            out.append(_x(xargs, i, 0))
            out.append(cur.cols())
    # end lm_head
    # nn-attention begin
    if nn_attention_is(code):
        return nn_attention_tensor_dims(code, xargs, i, cur, slot, torch_layout)
    # nn-attention end
    # nn-conv begin
    elif is_nn_conv(code):
        return nnc_tensor_dims(code, xargs, i, cur, slot)
    # nn-conv end
    # nn-activations begin
    elif is_nn_activation(code):
        return nn_act_tensor_dims(code, _x(xargs, i, 0))
    # nn-activations end
    # nn-norms begin: every tensor is (channels,)
    elif code == LAYER_GROUP_NORM:
        out.append(_x(xargs, i, 1))
    elif code == LAYER_INSTANCE_NORM:
        out.append(_x(xargs, i, 0))
    # nn-norms end
    # nn-conv3d begin
    # nn-layers-3d: one range test as before; codes 79, 80 tested only past it (log_softmax and projected_lstm,
    # which fall through here, pay one Int compare more per table call; nothing else does)
    if code >= LAYER_CONV3D:
        if code <= LAYER_ADAPTIVE_AVGPOOL3D:
            return conv3d_layer_dims(code, xargs, i, cur, slot)
        if is_nn_layers3d(code):
            return nn_layers3d_dims(code, xargs, i, cur, slot)
        if is_nn_afno(code):
            return nn_afno_dims(code, xargs, i, cur, slot)
        if is_nn_block_kind(code):
            return nbk_dims(code, xargs, i, cur, slot)
        if is_nn_moe(code):
            return nn_moe_dims(code, xargs, i, cur, slot)
        if is_nn_graph_kind(code):
            return ngk_dims(code, xargs, i, cur, slot)
        if is_nn_quadratic(code):
            return nn_quadratic_dims(code, xargs, i, cur, slot)
        if is_nn_equilibrium(code):
            return nn_equilibrium_dims(code, xargs, i, cur, slot)
    # nn-conv3d end
    return out^


def block_tensor_transposed(code: Int, slot: Int) -> Bool:
    """True when PyTorch's layout of the tensor is the transpose of params_' (the attention projections)."""
    # nn-attention begin: out_proj.weight is a whole transpose; in_proj_weight's blocks are weight_import's
    if code == LAYER_NN_MHA:
        return slot == 1
    # nn-attention end
    return code == LAYER_ATTENTION
