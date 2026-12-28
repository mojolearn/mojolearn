# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The fused blocks as Sequential layer kinds (lane p090n-blocks, 2026-12-01): codes 95..98, and the tied
language-model head.

  code  layer              arguments (a0 .. a5; f the scalar)                          step op (block_step_ops)
  95    mamba1_block       0 .. 0                                                        OPS_M1_STEP 81
  96    mamba2_block       0, dt_limit[1]'s float32 bits, 0 ..; f = dt_limit[0]          OPS_M2_STEP 82
  97    mamba3_block       0 .. 0                                                        OPS_M3_STEP 83
  98    transformer_block  n_heads, n_kv_heads, intermediate_size, window, the option    OPS_ATTN_STEP 84
                           flags (_TF_*), norm_eps's float32 bits; f = rope_theta

AGENTS.md "Fused kernels stay": each kind CALLS its block's fused kernels through the block's existing tape op,
the recorded (zero-state prefill) run of the session's block step op, exactly as `ops.Session.mamba_step` /
`attention_step` record it in a recording session (autograd/ops_api.mojo `OpsSession._block_step`): on a device
column `mamba_step_train_run` / `attn_step_train_run`, on the host column the executor's host arm
(`Exec.step_run(..., record=True)`, autograd/block_step_host.mojo), one custom node over [x, weights] whose VJP is
StepOpRules' (autograd/rules_step_ops.mojo, reached through ModelRules' `scratch`). Nothing here re-composes a
block from generic layers and no kernel is written or edited here.

The layer's input is a (length, d_model) sample, the blocks' (B, L, d_model) layout; the output has its shape.
Residual and pre-norm are the block's own (the kernels add the residual): nothing is added around them.

Parameters. The layer's slice of params_ IS the block's packed weights tensor (`block_weight_sizes` order,
every piece at its `block_offsets` slot), so the step op reads the parameters in place and its weight gradient
lands in the gradient vector in place: no pack, no copy per step. The tables list each PRESENT piece under the
block class's name and shape (state_dict, load_state_dict, checkpoints); a piece's size in `nbk_sizes` runs to
the next present piece's slot (the alignment gap and the slots of absent optional pieces belong to the piece
before them, are zero at init, take a zero gradient and are never read). The shapes are the block classes' (the
PyTorch (out, in) layout), the same for both import layouts.

Initialisation. The block classes take their weights and have no initializer; the seeded init here is
mamba_ssm's and PyTorch's where a closed form exists (norm weights 1, biases of norms 0, D 1, Mamba-1's A_log
the S4D-real log(1 .. 16) of every row, every projection, convolution and bias uniform in +-1 / sqrt(fan_in)
(nn.Linear's and nn.Conv1d's default)), and two deterministic stand-ins where the reference draws: dt's bias
inv_softplus(0.01) = -4.600166 for every channel (mamba_ssm draws dt log-uniform in [0.001, 0.1]; 0.01 is that
range's geometric mean) and Mamba-2's per-head A_log log(1 .. H) (mamba_ssm draws A uniform in [1, 16]).

The run state. A recorded run needs a carried-state tensor and its integer words (the zero state: the run fills
them) and, on a device column, the step entries (`BlockStepScratch`). `BlockKindRuntime` holds them for one fit
or predict call (autograd/model.mojo makes it when the description has one of these kinds or a tied head, and
releases it at the end); the forward finds it through the forward topology. A model without these layers makes
none and pays nothing: no runtime, no lookups, the same calls as before.

The tied head: `lm_head(tie=j)` reads layer j's embedding table (vocab, features) as its weight, one parameter
tensor. The head's use is a second leaf over the same values whose gradient lands in a buffer of the runtime;
after the backward `fold_ties` adds it into the table's gradient (the embedding's contribution first, then the
head's: one fixed order on every column), before the optimizer step.
"""
from std.math import isfinite
from std.memory import bitcast
from sequence.exec_trait import Exec
from sequence.exec_device import DeviceExec
from sequence.ops import FP, Args, OP_FILL
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_with_batch
from autograd.ops import OP_AG_ACCUMULATE
from autograd.model_ops import OP_AGM_INIT_UNIFORM
from autograd.ssm_ops import OP_SSM_S4D_INIT
from autograd.block_step_ops import (
    OPS_M1_STEP, OPS_M2_STEP, OPS_M3_STEP, OPS_ATTN_STEP, BLOCK_PART_WEIGHTS, BLOCK_PART_STATE, BlockStepScratch,
    block_weight_sizes, block_offsets, block_guard, block_part_floats, block_int_words, step_train_tag,
    attn_step_train_run, mamba_step_train_run,
    block_kernels_place,  # audit-driver
)
from transformer.block_options import BlockOptions, DEFAULT_MAX_POSITIONS
from mamba.checks.mamba_fixture import MambaDims, D_STATE, D_CONV
from mamba.checks.mamba2_fixture import Mamba2Dims, M2_D_CONV
from mamba.checks.mamba3_fixture import Mamba3Dims, M3_D_STATE
from checks.numerics import ftz, identical_div, identical_sqrt
# nf-leftovers-2 (2026-12-02): the call's graph of the graph layers (autograd/nn_graph_kinds.mojo), held here
from autograd.nn_graph_kinds import NgkGraph, ngk_has_graph_layer

comptime LAYER_MAMBA1_BLOCK = 95
comptime LAYER_MAMBA2_BLOCK = 96
comptime LAYER_MAMBA3_BLOCK = 97
comptime LAYER_TRANSFORMER_BLOCK = 98
comptime NBK_FIRST = LAYER_MAMBA1_BLOCK
comptime NBK_LAST = LAYER_TRANSFORMER_BLOCK
comptime _ARGS = 6

#: transformer_block's option flags (a4)
comptime _TF_QKV_BIAS = 1
comptime _TF_O_BIAS = 2
comptime _TF_NORM_BIAS = 4
comptime _TF_MLP_BIAS = 8
comptime _TF_QK_NORM = 16
comptime _TF_NORM_SHIFT = 5     # 2 bits: 0 rmsnorm, 1 layernorm, 2 rmsnorm_offset (BlockOptions.norm_kind)
comptime _TF_MLP_SHIFT = 7      # 3 bits: 0 swiglu, 1 gelu, 2 gelu_tanh, 3 geglu, 4 geglu_tanh (mlp_kind)
comptime _TF_ROPE_SHIFT = 10    # 16 bits: rope_dim, 0 = head_dim

#: inv_softplus(0.01): dt's bias at init (module note)
comptime NBK_DT_BIAS = Float32(-4.600166)

#: lm_head's tie words: a1 the tied embedding layer's index, a2 1 when tied (an untied head's words are those of
#: before: (vocab, 0, 0, 0, 0, 0))
comptime LM_HEAD_TIED = 1


def is_nn_block_kind(code: Int) -> Bool:
    return code >= NBK_FIRST and code <= NBK_LAST


def _x(xargs: List[Int], i: Int, k: Int) -> Int:
    return xargs[_ARGS * i + k]


def lm_head_tie(xargs: List[Int], i: Int) -> Int:
    """The embedding layer an lm_head layer i is tied to, -1 when it has its own weight."""
    if _x(xargs, i, 2) == LM_HEAD_TIED:
        return _x(xargs, i, 1)
    return -1


def nbk_step_code(code: Int) -> Int:
    if code == LAYER_MAMBA1_BLOCK:
        return OPS_M1_STEP
    if code == LAYER_MAMBA2_BLOCK:
        return OPS_M2_STEP
    if code == LAYER_MAMBA3_BLOCK:
        return OPS_M3_STEP
    return OPS_ATTN_STEP


def _label(code: Int) -> String:
    if code == LAYER_MAMBA1_BLOCK:
        return "Mamba1Block"
    if code == LAYER_MAMBA2_BLOCK:
        return "Mamba2Block"
    if code == LAYER_MAMBA3_BLOCK:
        return "Mamba3Block"
    return "TransformerBlock"


# ---------------------------------------------------------------- the transformer block's options
def _tf_flag(xargs: List[Int], i: Int, bit: Int) -> Bool:
    return (_x(xargs, i, 4) & bit) != 0


def _tf_norm(xargs: List[Int], i: Int) -> Int:
    return (_x(xargs, i, 4) >> _TF_NORM_SHIFT) & 3


def _tf_mlp(xargs: List[Int], i: Int) -> Int:
    return (_x(xargs, i, 4) >> _TF_MLP_SHIFT) & 7


def _tf_gated(xargs: List[Int], i: Int) -> Bool:
    """BlockOptions.gated(): swiglu, geglu and geglu_tanh have a gate projection."""
    var mk = _tf_mlp(xargs, i)
    return mk == 0 or mk == 3 or mk == 4


def _tf_options(xargs: List[Int], i: Int, f: Float32, head_dim: Int, length: Int) raises -> BlockOptions:
    """The block options record of transformer_block layer i (validated)."""
    var o = BlockOptions()
    o.rope_theta = f
    var rd = (_x(xargs, i, 4) >> _TF_ROPE_SHIFT) & 0xFFFF
    o.rope_dim = 0 if rd == head_dim else rd
    # the absolute-position ceiling: the record's default unless the sequence is longer (as
    # `Session.attention_block` sets it from max_positions)
    if length > o.max_positions:
        o.max_positions = length
    o.qkv_bias = _tf_flag(xargs, i, _TF_QKV_BIAS)
    o.o_bias = _tf_flag(xargs, i, _TF_O_BIAS)
    o.norm_kind = _tf_norm(xargs, i)
    o.norm_eps = bitcast[DType.float32](Int32(_x(xargs, i, 5)))
    o.norm_bias = _tf_flag(xargs, i, _TF_NORM_BIAS)
    o.mlp_kind = _tf_mlp(xargs, i)
    o.mlp_bias = _tf_flag(xargs, i, _TF_MLP_BIAS)
    o.qk_norm = _tf_flag(xargs, i, _TF_QK_NORM)
    o.validate(head_dim)
    return o^


def nbk_ints(code: Int, xargs: List[Int], i: Int, f: Float32, b: Int, length: Int, d_model: Int) raises -> List[Int]:
    """The step op's integers for a batch of b sequences of `length` tokens: [b, d_model] for a Mamba block;
    OPS_ATTN_STEP's eight (s_max = the sequence length) and, when the options are not the default record, the
    seventeen option words."""
    if code != LAYER_TRANSFORMER_BLOCK:
        var m: List[Int] = [b, d_model]
        return m^
    var nh = _x(xargs, i, 0)
    var hd = d_model // nh
    var ints: List[Int] = [b, d_model, nh, _x(xargs, i, 1), hd, _x(xargs, i, 2), length, _x(xargs, i, 3)]
    var o = _tf_options(xargs, i, f, hd, length)
    if not o.is_default():
        var words = o.to_params()
        for k in range(len(words)):  # small-loop(17 option words): argument words, no data
            ints.append(words[k])
    return ints^


def nbk_check_fit(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN) raises:
    """A fit's refusal of a block layer it cannot train, before any work (lane audit-t2misc, 2026-12-06): the
    decoder layer's backward exists only for the default block (autograd/rules_transformer.mojo, the tape's
    `transformer backward` refusal), which a fit used to reach only after its first forward. The options record is the
    one the step op runs with (`nbk_ints`, the same `_tf_options` at the sample's length). Once per layer per fit."""
    if code != LAYER_TRANSFORMER_BLOCK:
        return
    var dm = cur.d[1]
    var nh = _x(xargs, i, 0)
    var o = _tf_options(xargs, i, f, dm // nh, cur.d[0])
    if not o.is_default():
        raise Error("model fit: layer " + String(i) + " (transformer_block) has no backward for its options: fit "
                    + "trains the default decoder block only (RMSNorm at eps 1e-6, SwiGLU, full rotary at theta "
                    + "10000, no biases, no qk norm, no softcap, sequences up to "
                    + String(DEFAULT_MAX_POSITIONS) + " tokens); a block with other options runs forward and "
                    + "predict")


def nbk_floats(code: Int, xargs: List[Int], i: Int, f: Float32) -> List[Float32]:
    """Mamba-2's dt clamp (lo, hi); no float arguments for the others."""
    var out = List[Float32]()
    if code == LAYER_MAMBA2_BLOCK:
        out.append(f)
        out.append(bitcast[DType.float32](Int32(_x(xargs, i, 1))))
    return out^


# ---------------------------------------------------------------- description
def nbk_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i on its (length, d_model) sample; the output has the same shape."""
    var what = name + " (" + _label(code) + ")"
    if cur.ndim != 2:
        raise Error(what + ": the input must be (length, d_model): one row of d_model features a token")
    var dm = cur.d[1]
    if code == LAYER_MAMBA2_BLOCK:
        var hi = bitcast[DType.float32](Int32(_x(xargs, i, 1)))
        if not isfinite(f) or not (f >= Float32(0)) or not (hi > f):
            raise Error(what + ": dt_limit must be (lo, hi) with 0 <= lo < hi (hi may be inf)")
    elif code == LAYER_TRANSFORMER_BLOCK:
        var nh = _x(xargs, i, 0)
        var nkv = _x(xargs, i, 1)
        if nh < 1 or dm % nh != 0:
            raise Error(what + ": d_model " + String(dm) + " must be a multiple of n_heads " + String(nh))
        if nkv < 1 or nh % nkv != 0:
            raise Error(what + ": n_heads must be a multiple of n_kv_heads")
        if _x(xargs, i, 2) < 1:
            raise Error(what + ": intermediate_size must be positive")
        if _x(xargs, i, 3) < 0:
            raise Error(what + ": window must be >= 0")
        if _tf_norm(xargs, i) > 2 or _tf_mlp(xargs, i) > 4:
            raise Error(what + ": malformed option words")
    for k in range(_ARGS):  # small-loop(6 layer words): description check, no data
        var used = code == LAYER_TRANSFORMER_BLOCK or (code == LAYER_MAMBA2_BLOCK and k == 1)
        if not used and _x(xargs, i, k) != 0:
            raise Error(what + ": malformed layer words")
    # the block's own refusals (Mamba-2 / Mamba-3 need d_model a multiple of 32; the attention dimensions and
    # options are LlamaDims' and BlockOptions'): the layout is computed here once per description
    _ = block_weight_sizes(nbk_step_code(code), nbk_ints(code, xargs, i, f, 1, cur.d[0], dm))
    return cur


def _names_of(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """Every weight piece's name in `block_weight_sizes` order (an absent optional piece's name is "")."""
    if code == LAYER_MAMBA1_BLOCK:
        var a: List[String] = [
            ".norm.weight", ".in_proj.weight", ".conv1d.weight", ".conv1d.bias", ".x_proj.weight", ".dt_proj.weight",
            ".dt_proj.bias", ".A_log", ".D", ".out_proj.weight",
        ]
        return a^
    if code == LAYER_MAMBA2_BLOCK:
        var b: List[String] = [
            ".block_norm.weight", ".in_proj.weight", ".conv1d.weight", ".conv1d.bias", ".dt_bias", ".A_log", ".D",
            ".norm.weight", ".out_proj.weight",
        ]
        return b^
    if code == LAYER_MAMBA3_BLOCK:
        var c: List[String] = [
            ".block_norm.weight", ".in_proj.weight", ".dt_bias", ".B_norm.weight", ".C_norm.weight", ".B_bias",
            ".C_bias", ".D", ".out_proj.weight",
        ]
        return c^
    var qkv = _tf_flag(xargs, i, _TF_QKV_BIAS)
    var nb = _tf_flag(xargs, i, _TF_NORM_BIAS)
    var mb = _tf_flag(xargs, i, _TF_MLP_BIAS)
    var qk = _tf_flag(xargs, i, _TF_QK_NORM)
    var gated = _tf_gated(xargs, i)
    # `Session.attention_block`'s twenty pieces (autograd/block_step_ops.mojo block_weight_sizes)
    var t = List[String](capacity=20)
    t.append(String(".input_layernorm.weight"))
    t.append(String(".post_attention_layernorm.weight"))
    t.append(String(".q_proj.weight"))
    t.append(String(".k_proj.weight"))
    t.append(String(".v_proj.weight"))
    t.append(String(".o_proj.weight"))
    t.append(_opt(".gate_proj.weight", gated))
    t.append(String(".up_proj.weight"))
    t.append(String(".down_proj.weight"))
    t.append(_opt(".q_proj.bias", qkv))
    t.append(_opt(".k_proj.bias", qkv))
    t.append(_opt(".v_proj.bias", qkv))
    t.append(_opt(".o_proj.bias", _tf_flag(xargs, i, _TF_O_BIAS)))
    t.append(_opt(".input_layernorm.bias", nb))
    t.append(_opt(".post_attention_layernorm.bias", nb))
    t.append(_opt(".up_proj.bias", mb))
    t.append(_opt(".down_proj.bias", mb))
    t.append(_opt(".gate_proj.bias", mb and gated))
    t.append(_opt(".q_norm.weight", qk))
    t.append(_opt(".k_norm.weight", qk))
    return t^


def _opt(name: String, present: Bool) -> String:
    """An optional piece's name, "" when the options leave it out."""
    if present:
        return name
    return String("")


def _dims_of(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN) raises -> List[List[Int]]:
    """Every weight piece's shape (the block class's), `block_weight_sizes` order; an absent piece []."""
    var dm = cur.d[1]
    var out = List[List[Int]]()
    if code == LAYER_MAMBA1_BLOCK:
        var d = MambaDims.of(dm)
        var di = d.d_inner
        var r = d.dt_rank
        out.append([dm])
        out.append([2 * di, dm])
        out.append([di, 1, D_CONV])
        out.append([di])
        out.append([d.x_proj_rows(), di])
        out.append([di, r])
        out.append([di])
        out.append([di, D_STATE])
        out.append([di])
        out.append([dm, di])
        return out^
    if code == LAYER_MAMBA2_BLOCK:
        var d2 = Mamba2Dims.of(dm)
        var cd = d2.conv_dim()
        var h = d2.nheads
        out.append([dm])
        out.append([d2.d_in_proj(), dm])
        out.append([cd, 1, M2_D_CONV])
        out.append([cd])
        out.append([h])
        out.append([h])
        out.append([h])
        out.append([d2.d_inner])
        out.append([dm, d2.d_inner])
        return out^
    if code == LAYER_MAMBA3_BLOCK:
        var d3 = Mamba3Dims.of(dm)
        var h3 = d3.nheads
        out.append([dm])
        out.append([d3.d_in_proj(), dm])
        out.append([h3])
        out.append([M3_D_STATE])
        out.append([M3_D_STATE])
        out.append([h3, M3_D_STATE])
        out.append([h3, M3_D_STATE])
        out.append([h3])
        out.append([dm, d3.d_inner])
        return out^
    var nh = _x(xargs, i, 0)
    var nkv = _x(xargs, i, 1)
    var it = _x(xargs, i, 2)
    var hd = dm // nh
    var qw = nh * hd
    var kw = nkv * hd
    var names = _names_of(code, xargs, i)
    var full: List[List[Int]] = [
        [dm], [dm], [qw, dm], [kw, dm], [kw, dm], [dm, qw], [it, dm], [it, dm], [dm, it], [qw], [kw], [kw], [dm],
        [dm], [dm], [it], [dm], [it], [hd], [hd],
    ]
    for k in range(len(full)):  # small-loop(20 pieces of the block): layout metadata, no data
        if names[k] == "":
            out.append(List[Int]())
        else:
            out.append(full[k].copy())
    return out^


def _padded(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN) raises -> List[Int]:
    """Per present piece: the floats from its slot to the next present piece's slot (the last: to the end)."""
    var scode = nbk_step_code(code)
    var sizes = block_weight_sizes(scode, nbk_ints(code, xargs, i, f, 1, cur.d[0], cur.d[1]))
    var offs = block_offsets(sizes, block_guard(scode))
    var starts = List[Int]()
    for k in range(len(sizes)):  # small-loop(at most 20 pieces of the block): layout arithmetic, no data
        if sizes[k] > 0:
            starts.append(offs[k])
    starts.append(offs[len(offs) - 1])
    var out = List[Int]()
    for k in range(len(starts) - 1):  # small-loop(the present pieces): layout arithmetic, no data
        out.append(starts[k + 1] - starts[k])
    return out^


def nbk_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """The floats of each present piece's region of params_ (module note: a region runs to the next piece)."""
    # the table functions do not raise: nbk_shape validated the description first (parse_model_v2 calls
    # block_shape before block_param_sizes), so a raise here is unreachable; an empty list would be refused
    # downstream by the tables' count checks
    try:
        return _padded(code, xargs, i, Float32(_rope_or_default(xargs, i)), cur)
    except:
        return List[Int]()


def _rope_or_default(xargs: List[Int], i: Int) -> Float32:
    # The layout of the weights does not depend on rope_theta (f); the tables that have no f validate the
    # options with the default theta. # the BlockOptions default is 10000
    return Float32(10000.0)


def nbk_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """The block class's names of the present pieces, in packing order."""
    var all = _names_of(code, xargs, i)
    var out = List[String]()
    for k in range(len(all)):  # small-loop(at most 20 pieces): names, no data
        if all[k] != "":
            out.append(all[k])
    return out^


def nbk_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int) -> List[Int]:
    """The shape of present piece `slot` (the block class's (out, in) layout, both import layouts)."""
    try:
        var all = _dims_of(code, xargs, i, _rope_or_default(xargs, i), cur)
        var seen = 0
        for k in range(len(all)):  # small-loop(at most 20 pieces): layout metadata, no data
            if len(all[k]) == 0:
                continue
            if seen == slot:
                return all[k].copy()
            seen += 1
    except:
        pass
    return List[Int]()


def nbk_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """One entry per present piece, for the tables' count (block_init_bounds); the init itself is nbk_init,
    which model_init_params calls for these codes instead of the generic per-tensor loop."""
    var n = len(nbk_names(code, xargs, i))
    return List[Float32](length=n, fill=Float32(0))


# ---------------------------------------------------------------- init
def _fill[E: Exec](mut ex: E, dst: FP, n: Int, value: Float32) raises:
    var a = Args()
    a.p0 = dst
    a.f0 = value
    ex.launch[OP_FILL](a, n)


def _uniform[E: Exec](mut ex: E, dst: FP, n: Int, first: Int, seed: UInt64, bound: Float32) raises:
    """model.mojo `_init_uniform`'s launch (the seeded draw keyed by the word's params_ index `first`)."""
    var a = Args()
    a.p0 = dst
    a.i2 = first
    a.i3 = Int(seed & UInt64(0xFFFF))
    a.i4 = Int((seed >> 16) & UInt64(0xFFFF))
    a.i5 = Int((seed >> 32) & UInt64(0xFFFF))
    a.i6 = Int((seed >> 48) & UInt64(0xFFFF))
    a.f0 = bound
    ex.launch[OP_AGM_INIT_UNIFORM](a, n)


def _fan_bound(fan_in: Int) -> Float32:
    """nn.Linear's and nn.Conv1d's default bound 1 / sqrt(fan_in)."""
    return ftz(identical_div(Float32(1), ftz(identical_sqrt(Float32(fan_in)))))


#: per piece, how it is initialised: _I_ONE fill 1, _I_ZERO fill 0, _I_FAN uniform +-1/sqrt(the piece's last dim
#: (its fan_in)), _I_CONV uniform +-1/sqrt(d_conv), _I_DT_W uniform +-dt_rank^-0.5, _I_DT_BIAS fill NBK_DT_BIAS,
#: _I_S4D log(1 .. last dim) along every row
comptime _I_ONE = 0
comptime _I_ZERO = 1
comptime _I_FAN = 2
comptime _I_CONV = 3
comptime _I_DT_W = 4
comptime _I_DT_BIAS = 5
comptime _I_S4D = 6


def _rules(code: Int, xargs: List[Int], i: Int) -> List[Int]:
    """Per piece (`block_weight_sizes` order, absent ones included) its init rule."""
    if code == LAYER_MAMBA1_BLOCK:
        # norm, in_proj, conv w, conv b, x_proj, dt_proj w, dt_proj b, A_log, D, out_proj
        var a: List[Int] = [_I_ONE, _I_FAN, _I_CONV, _I_CONV, _I_FAN, _I_DT_W, _I_DT_BIAS, _I_S4D, _I_ONE, _I_FAN]
        return a^
    if code == LAYER_MAMBA2_BLOCK:
        # block norm, in_proj, conv w, conv b, dt_bias, A_log (per head), D, gated norm, out_proj
        var b: List[Int] = [_I_ONE, _I_FAN, _I_CONV, _I_CONV, _I_DT_BIAS, _I_S4D, _I_ONE, _I_ONE, _I_FAN]
        return b^
    if code == LAYER_MAMBA3_BLOCK:
        # block norm, in_proj, dt_bias, B_norm, C_norm, B_bias, C_bias, D, out_proj
        var c: List[Int] = [_I_ONE, _I_FAN, _I_DT_BIAS, _I_ONE, _I_ONE, _I_ZERO, _I_ZERO, _I_ONE, _I_FAN]
        return c^
    # an offset RMSNorm stores w with the scale 1 + w: its weight starts at 0
    var nw = _I_ZERO if _tf_norm(xargs, i) == 2 else _I_ONE
    var t: List[Int] = [
        nw, nw, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_FAN, _I_ZERO,
        _I_ZERO, _I_FAN, _I_FAN, _I_FAN, nw, nw,
    ]
    return t^


def nbk_init[E: Exec](
    mut ex: E, code: Int, xargs: List[Int], i: Int, cur: ShapeN, P: FP, off: Int, seed: UInt64,
) raises:
    """Initialise layer i's packed weights at P + off (module note: zero gaps, each piece by its rule)."""
    var scode = nbk_step_code(code)
    var dm = cur.d[1]
    var ints = nbk_ints(code, xargs, i, _rope_or_default(xargs, i), 1, cur.d[0], dm)
    var sizes = block_weight_sizes(scode, ints)
    var offs = block_offsets(sizes, block_guard(scode))
    _fill(ex, P.unsafe_offset(off), offs[len(offs) - 1], Float32(0))
    var dims = _dims_of(code, xargs, i, _rope_or_default(xargs, i), cur)
    var rules = _rules(code, xargs, i)
    for k in range(len(sizes)):  # driver-loop: over the block's weight pieces
        var n = sizes[k]
        if n == 0:
            continue
        var at = off + offs[k]
        var rule = rules[k]
        var d = dims[k].copy()
        if rule == _I_ONE:
            _fill(ex, P.unsafe_offset(at), n, Float32(1))
        elif rule == _I_FAN:
            # the piece's fan_in: an (out, in) weight's last dimension; a bias takes its weight's fan_in
            var fan = d[len(d) - 1] if len(d) == 2 else dm
            if code == LAYER_TRANSFORMER_BLOCK and len(d) == 1:
                # biases: q/k/v and up/gate read d_model, o reads q width, down reads intermediate
                fan = dims[5][1] if k == 12 else (dims[8][1] if k == 16 else dm)
            _uniform(ex, P.unsafe_offset(at), n, at, seed, _fan_bound(fan))
        elif rule == _I_CONV:
            _uniform(ex, P.unsafe_offset(at), n, at, seed, _fan_bound(D_CONV))
        elif rule == _I_DT_W:
            _uniform(ex, P.unsafe_offset(at), n, at, seed, _fan_bound(d[1]))
        elif rule == _I_DT_BIAS:
            _fill(ex, P.unsafe_offset(at), n, NBK_DT_BIAS)
        elif rule == _I_S4D:
            var sa = Args()
            sa.p0 = P.unsafe_offset(at)
            sa.i0 = d[len(d) - 1]
            ex.launch[OP_SSM_S4D_INIT](sa, n)
        # _I_ZERO: the region's fill above


# ---------------------------------------------------------------- the run state of one fit or predict call
struct BlockKindRuntime(Movable):
    """The step entries (device columns), the carried-state and word tensors of every block layer and the
    tied heads' gradient buffers of one fit or predict call (module note). Executor storage only through
    `ex.alloc`; `release` frees it and drops every step entry over it."""

    var steps: BlockStepScratch
    #: per block layer: its index, its state / words storage, the state's capacity, its weights' address
    var layer: List[Int]
    var s_addr: List[Int]
    var s_cap: List[Int]
    var q_addr: List[Int]
    var w_addr: List[Int]
    #: per tied head: its index, the table's params_ offset, its gradient buffer (0 in predict) and size
    var tie_layer: List[Int]
    var tie_off: List[Int]
    var tie_grad: List[Int]
    var tie_n: List[Int]
    #: nf-leftovers-2: the call's graph (autograd/nn_graph_kinds.mojo NgkGraph; empty for a model without a graph
    #: layer and for a call given no graph)
    var graph: NgkGraph

    def __init__(out self):
        self.steps = BlockStepScratch()
        self.layer = List[Int]()
        self.s_addr = List[Int]()
        self.s_cap = List[Int]()
        self.q_addr = List[Int]()
        self.w_addr = List[Int]()
        self.tie_layer = List[Int]()
        self.tie_off = List[Int]()
        self.tie_grad = List[Int]()
        self.tie_n = List[Int]()
        self.graph = NgkGraph()

    def scratch_address(mut self) -> Int:
        """The address StepOpRules reads the step entries at (ModelRules' `scratch`); stable for the call
        (the runtime is a local of the call that owns it and never moves)."""
        return Int(MutPointer(to=self.steps))

    def add_tie[E: Exec](mut self, mut ex: E, layer: Int, table_off: Int, n: Int, train: Bool) raises:
        self.tie_layer.append(layer)
        self.tie_off.append(table_off)
        self.tie_n.append(n)
        if train:
            self.tie_grad.append(Int(ex.alloc(n)))
        else:
            self.tie_grad.append(0)

    def tie_of(self, layer: Int) raises -> Int:
        for k in range(len(self.tie_layer)):  # driver-loop: over tied heads (one per model, usually)
            if self.tie_layer[k] == layer:
                return k
        raise Error("model: layer " + String(layer) + " (lm_head) is tied but the call holds no tie record")

    def _slot[E: Exec](mut self, mut ex: E, layer: Int, words: Int) raises -> Int:
        for k in range(len(self.layer)):  # driver-loop: over the model's block layers
            if self.layer[k] == layer:
                return k
        self.layer.append(layer)
        self.s_addr.append(0)
        self.s_cap.append(0)
        var q = 0
        if words > 0:
            var qp = ex.alloc(words)
            _fill(ex, qp, words, Float32(0))
            q = Int(qp)
        self.q_addr.append(q)
        self.w_addr.append(0)
        return len(self.layer) - 1

    def buffers[E: Exec](mut self, mut ex: E, layer: Int, w: FP, state_floats: Int, words: Int) raises -> List[FP]:
        """[state, words] of block layer `layer` holding at least `state_floats` (a batch larger than any
        before reallocates it once and drops the step entries over the old one); words is placeholder p2 when
        the block carries none (Mamba-1)."""
        var k = self._slot(ex, layer, words)
        if self.s_cap[k] < state_floats:
            if self.s_addr[k] != 0:
                self.steps.forget(self.s_addr[k])
                ex.step_forget(self.s_addr[k])
                ex.free(FP(unsafe_from_address=self.s_addr[k]))
            self.s_addr[k] = Int(ex.alloc(state_floats))
            self.s_cap[k] = state_floats
        self.w_addr[k] = Int(w)
        var out: List[FP] = [FP(unsafe_from_address=self.s_addr[k])]
        if self.q_addr[k] != 0:
            out.append(FP(unsafe_from_address=self.q_addr[k]))
        return out^

    def fold_ties[E: Exec](self, mut ex: E, Gr: FP) raises:
        """After a backward: each tied table's gradient += its head's (the embedding's use first)."""
        for k in range(len(self.tie_layer)):  # driver-loop: over tied heads
            if self.tie_grad[k] == 0:
                continue
            var a = Args()
            a.p0 = FP(unsafe_from_address=self.tie_grad[k])
            a.p1 = Gr.unsafe_offset(self.tie_off[k])
            ex.launch[OP_AG_ACCUMULATE](a, self.tie_n[k])

    def weights_changed[E: Exec](mut self, mut ex: E):
        """After an optimizer step: the block weights were rewritten in place (both arms), as `load_block`
        tells the session's step entries (autograd/ops_api.mojo)."""
        for k in range(len(self.w_addr)):  # driver-loop: over the model's block layers
            if self.w_addr[k] != 0:
                self.steps.weights_changed(self.w_addr[k])
                ex.step_weights_changed(self.w_addr[k])

    def release[E: Exec](mut self, mut ex: E) raises:
        """Drop every step entry over this call's storage (device table and host arm) and free it."""
        for k in range(len(self.layer)):  # driver-loop: over the model's block layers
            if self.w_addr[k] != 0:
                self.steps.forget(self.w_addr[k])
                ex.step_forget(self.w_addr[k])
            if self.s_addr[k] != 0:
                self.steps.forget(self.s_addr[k])
                ex.step_forget(self.s_addr[k])
                ex.free(FP(unsafe_from_address=self.s_addr[k]))
                self.s_addr[k] = 0
            if self.q_addr[k] != 0:
                self.steps.forget(self.q_addr[k])
                ex.step_forget(self.q_addr[k])
                ex.free(FP(unsafe_from_address=self.q_addr[k]))
                self.q_addr[k] = 0
        for k in range(len(self.tie_grad)):  # driver-loop: over tied heads
            if self.tie_grad[k] != 0:
                ex.free(FP(unsafe_from_address=self.tie_grad[k]))
                self.tie_grad[k] = 0
        self.graph.release(ex)  # nf-leftovers-2: the graph's executor copies and views
        self.steps.clear()


comptime _RtRef = MutPointer[BlockKindRuntime, MutUntrackedOrigin]


def nbk_graph_address(rt: Int) -> Int:
    """nf-leftovers-2: the address of the call's NgkGraph inside the BlockKindRuntime at `rt` (0: no runtime)."""
    if rt == 0:
        return 0
    var r = _RtRef(unsafe_from_address=rt)
    return Int(MutPointer(to=r[].graph))


def nbk_graph_input(rt: Int, words_addr: Int) raises:
    """nf-leftovers-2: hand the call's graph words (autograd/model_descriptor.mojo MODEL_GRAPH_MARK) to the
    runtime at `rt`; a call with graph words and no graph layer is refused (a model without a graph layer
    refuses graph=)."""
    if words_addr == 0:
        return
    if rt == 0:
        raise Error("ValueError: graph= is for a model with a graph layer (gcn_conv, sage_conv, gat_conv, gin_conv)")
    var r = _RtRef(unsafe_from_address=rt)
    r[].graph.set_input(words_addr)


def nbk_runtime_wanted(kinds: List[Int], xargs: List[Int], lm_head_code: Int) -> Bool:
    """True when a description has a block kind, a tied lm_head or (nf-leftovers-2) a graph layer (the call then
    makes a runtime)."""
    if ngk_has_graph_layer(kinds):
        return True
    for i in range(len(kinds)):  # driver-loop: over layers (operation setup)
        if is_nn_block_kind(kinds[i]):
            return True
        if kinds[i] == lm_head_code and lm_head_tie(xargs, i) >= 0:
            return True
    return False


def nbk_kernels_place[E: Exec](mut ex: E, kinds: List[Int]) raises:
    """audit-driver (2026-12-08): a rank of a multi-GPU fit or training step (autograd/model.mojo `_fit_set_place`,
    once a placement): when the description has a fused block kind, the tuned block kernels' per-context stores get
    `ex`'s entries now (autograd/block_step_ops.mojo `block_kernels_place`), so the ranks' threads, each on its own
    context, only read those stores' lists while their shards run. Nothing on the host column (one executor)."""
    comptime if E.IS_DEVICE:
        for i in range(len(kinds)):  # driver-loop: over layers (placement, once)
            if is_nn_block_kind(kinds[i]):
                block_kernels_place(rebind[DeviceExec](ex).ctx)
                return


def nbk_runtime_setup[E: Exec](
    mut rt: BlockKindRuntime, mut ex: E, kinds: List[Int], xargs: List[Int], param_off: List[Int],
    lm_head_code: Int, train: Bool,
) raises:
    """Record the tied heads of a description (their tables' offsets; gradient buffers when training)."""
    for i in range(len(kinds)):  # driver-loop: over layers (operation setup)
        if kinds[i] == lm_head_code:
            var j = lm_head_tie(xargs, i)
            if j >= 0:
                rt.add_tie(ex, i, param_off[j], _x(xargs, j, 0) * _x(xargs, j, 1), train)


def nbk_tied_weight[E: Exec](
    mut tape: Tape, mut ex: E, xargs: List[Int], i: Int, width: Int, P: FP, train: Bool, rt: Int,
) raises -> Tensor:
    """The weight of tied lm_head layer i: the embedding's (vocab, width) table read in place; in training its
    gradient lands in the runtime's buffer (fold_ties adds it into the table's)."""
    if rt == 0:
        raise Error("model: layer " + String(i) + " (lm_head tied to an embedding) needs the call's block runtime: "
                    + "it runs inside fit, predict, forward, the training steps and sliding_window_inference")
    var r = _RtRef(unsafe_from_address=rt)
    var k = r[].tie_of(i)
    var vocab = _x(xargs, i, 0)
    var at = P.unsafe_offset(r[].tie_off[k])
    if train:
        if r[].tie_grad[k] == 0:
            raise Error("model: the tied head of layer " + String(i) + " has no gradient buffer")
        return tape.variable_into(ex, at, FP(unsafe_from_address=r[].tie_grad[k]), vocab, width)
    return tape.variable(ex, at, vocab, width, False)


def nbk_check_tie(kinds: List[Int], xargs: List[Int], j: Int, i: Int, vocab: Int, width: Int,
                  embedding_code: Int, name: String) raises:
    """parse_model_v2's check of lm_head layer i tied to layer j: an earlier embedding of (vocab, width)."""
    var what = name + " (LMHead)"
    if j < 0 or j >= i:
        raise Error(what + ": tie must name an earlier layer")
    if kinds[j] != embedding_code:
        raise Error(what + ": tie must name an embedding layer")
    if _x(xargs, j, 0) != vocab or _x(xargs, j, 1) != width:
        raise Error(what + ": the tied embedding is (" + String(_x(xargs, j, 0)) + ", " + String(_x(xargs, j, 1))
                    + "); the head needs (" + String(vocab) + ", " + String(width) + ")")


# ---------------------------------------------------------------- forward
def nbk_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN,
    P: FP, Gr: FP, off: Int, h: Tensor, train: Bool, rt: Int,
) raises -> Tensor:
    """Record block layer i from h ((B,) + (length, d_model)): the block's recorded step-op run (module note).
    The output has h's shape. Host work here is the operand list and the layout arithmetic, once per recorded
    node."""
    if rt == 0:
        raise Error("model: layer " + String(i) + " (" + _label(code) + ") needs the call's block runtime: it runs "
                    + "inside fit, predict, forward, the training steps and sliding_window_inference")
    var r = _RtRef(unsafe_from_address=rt)
    var length = cur.d[0]
    var dm = cur.d[1]
    var B = tape.rows(h) * tape.cols(h) // cur.count()
    var scode = nbk_step_code(code)
    var ints = nbk_ints(code, xargs, i, f, B, length, dm)
    var fs = nbk_floats(code, xargs, i, f)
    var nw = block_part_floats(scode, ints, BLOCK_PART_WEIGHTS)
    var ns = block_part_floats(scode, ints, BLOCK_PART_STATE)
    var nq = block_int_words(scode)
    var wp = P.unsafe_offset(off)
    var w: Tensor
    if train:
        w = tape.variable_into(ex, wp, Gr.unsafe_offset(off), 1, nw)
    else:
        w = tape.variable(ex, wp, 1, nw, False)
    var xb = tape.value_of(ex, h)
    var sq = r[].buffers(ex, i, wp, ns, nq)
    var bufs: List[FP] = [xb, wp, sq[0]]
    var counts: List[Int] = [B * length * dm, nw, ns]
    if nq > 0:
        bufs.append(sq[1])
        counts.append(nq)
    var shape = rn_with_batch(B, cur, "model")
    var y = tape.reserve(ex, B * length * dm)
    comptime if E.IS_DEVICE:
        if scode == OPS_ATTN_STEP:
            _ = attn_step_train_run(rebind[DeviceExec](ex), r[].steps, bufs, counts, ints, y)
        else:
            _ = mamba_step_train_run(rebind[DeviceExec](ex), r[].steps, scode, bufs, counts, ints, fs, y)
    else:
        # the executor's host arm: the same zero-state prefill over the host block body, stages kept
        ex.step_run(scode, bufs, counts, ints, fs, y, True)
    if not train:
        return tape.variable_nd(ex, y, shape, False)
    var saved = Args()
    saved.p0 = wp
    saved.p1 = sq[0]
    if nq > 0:
        saved.p2 = sq[1]
    var inputs: List[Tensor] = [h, w]
    return tape.custom_nd(ex, inputs, y, shape, step_train_tag(scode), saved)
