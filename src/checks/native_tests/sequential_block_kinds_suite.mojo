# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's fused block layer kinds (lane p090n-kinds2, 2026-12-01; the kinds are lane p090n-blocks'):
`mamba1_block`, `mamba2_block`, `mamba3_block` and `transformer_block` are the block's own Session step op
(`Session.mamba_step` / `Session.attention_step` in a recording session), and the tied `lm_head`'s table gradient
is the derivative of the recorded loss.

  0  mamba1_block       (b 2, length 3, d_model 8)
  1  mamba2_block       (b 2, length 3, d_model 32, dt_limit (0, inf))
  2  mamba3_block       (b 2, length 3, d_model 32)
  3  transformer_block  (b 2, length 3, d_model 8, 2 heads, 2 kv heads, intermediate 16, full causal)
     Each: the model `block -> flatten -> linear(1)` (the description a Sequential sends; the block is layer 0),
     its forward run to the block's output (`_ModelForwardTopology.stop`, as the token loss stops before its head)
     on the block's runtime, then the backward with a seed of ones through ModelRules over the runtime's step
     entries. Against it, the block made by `Session.mamba_block` / `attention_block` from the same pieces, the
     step recorded on the same tokens and `backward(sum(y))` (a seed of ones too). Word for word: the output, the
     gradient of the packed weights (the layer's slice of params_ IS the packed layout: its offset 0 and the next
     layer's offset the packed count are checked first) and the gradient of x.
  4  lm_head(tie=0) over embedding(7, 4) on (5,) id samples, b 2, the token cross-entropy as the fit records it
     (model_token_loss, the backward, then BlockKindRuntime.fold_ties): every word of the table's gradient (the
     embedding's use plus the head's) against the central finite difference of the recorded loss, h = 1/128,
     |g - fd| <= 3e-3 (1 + |fd|) (neural_blocks.mojo's rule).
  5  moe (lane p090n-kinds2, code 99; b 2, (4, 8) samples, intermediate 16, 4 experts, top 2, renormalised): the
     model `moe -> flatten -> linear(1)` run to the layer's output and back with a seed of ones, against
     MoEBlock's own backward (autograd/route_ops.mojo moe_tape_train_step) on the same tokens and weights with dy
     ones: the output, x's gradient and the router, gate_up_proj and down_proj gradients word for word (the layer's
     slice of params_ is router | gate_up_proj | down_proj in MoEBlock's layout).

The step op's integers and floats of both sides are the layer's own (nbk_ints / nbk_floats of the parsed
description), so the two sides run one kernel sequence on the same words. Weights and tokens are a fixed finite
pattern (norm weights 1). Suite module (no `main`): `sequential_block_kinds.mojo` runs it, serially on each column
(the sessions go through the process-wide session table and share the one device)."""
from std.memory import bitcast
from autograd.tape import Tape, Tensor
from autograd.model import model_token_loss, _ModelForwardTopology, _model_forward_prepared
from autograd.model_description import ModelSpec, parse_model
from autograd.model_blocks import ModelRules, LAYER_EMBEDDING, LAYER_LM_HEAD
from autograd.model_execution import model_float_words
from autograd.nn_block_kinds import (
    LAYER_MAMBA1_BLOCK, LAYER_MAMBA2_BLOCK, LAYER_MAMBA3_BLOCK, LAYER_TRANSFORMER_BLOCK, LM_HEAD_TIED,
    BlockKindRuntime, nbk_runtime_setup, nbk_ints, nbk_floats, nbk_step_code,
)
from autograd.block_step_ops import OPS_M2_STEP, OPS_ATTN_STEP, BLOCK_PART_WEIGHTS, block_weight_sizes, block_part_floats
from autograd.ops_api import ops_session
from autograd.nn_moe import LAYER_MOE
from autograd.route_ops import moe_tape_train_step
from sequence.ops import FP
from autograd.ops_block_frontend import session_block_create, session_block_step
from autograd.ops_frontend_impl import clip_high_unbounded
from transformer.block_options import BlockOptions
from core.cast_in import CastIn
from sequence.exec_trait import Exec
from checks.native_tests.ops_higher_common import tensor, total, values, gradient
from checks.native_tests.core_ops_common import dims2
from checks.native_tests.kit import all_finite
from checks.native_tests.training_sequential_common import SeqModel, L_LINEAR, L_FLATTEN
from checks.native_tests.testsuite_cases import require

comptime SEQUENTIAL_BLOCK_KINDS_CASES = 6
comptime _B = 2
comptime _L = 3
# the tied head's model
comptime _TV = 7
comptime _TF = 4
comptime _TL = 5
comptime _H = Float64(1.0) / Float64(128)


def _kind(unit: Int) -> Int:
    if unit == 0:
        return LAYER_MAMBA1_BLOCK
    if unit == 1:
        return LAYER_MAMBA2_BLOCK
    if unit == 2:
        return LAYER_MAMBA3_BLOCK
    return LAYER_TRANSFORMER_BLOCK


def _d_model(code: Int) -> Int:
    # Mamba-2 and Mamba-3 need d_model a multiple of 32 (64-wide heads over d_inner = 2 d_model)
    if code == LAYER_MAMBA2_BLOCK or code == LAYER_MAMBA3_BLOCK:
        return 32
    return 8


def _block_model(code: Int) -> SeqModel:
    """`block -> flatten -> linear(1, bias=False)` on (length, d_model) samples, the layer words Sequential sends."""
    var m = SeqModel()
    m.sample = [_L, _d_model(code)]
    if code == LAYER_MAMBA2_BLOCK:
        # dt_limit (0, inf): lo the layer's float, hi's float32 bits in a1
        m.layer(code, 0, Int(bitcast[DType.int32](clip_high_unbounded())), f=0.0)
    elif code == LAYER_TRANSFORMER_BLOCK:
        # n_heads 2, n_kv_heads 2, intermediate 16, window 0, default options, norm_eps's bits; rope_theta 10000
        var eps_bits = Int(bitcast[DType.int32](BlockOptions().norm_eps))
        m.layer(code, 2, 2, 16, 0, 0, eps_bits, f=10000.0)
    else:
        m.layer(code)
    m.layer(L_FLATTEN)
    m.layer(L_LINEAR, 1, 0)
    return m^


def _pattern(n: Int, salt: Int, scale: Float32) -> List[Float32]:
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture values)
        out[i] = Float32((i * 7 + salt * 5 + 3) % 11 - 5) * scale
    return out^


def _pieces(scode: Int, ints: List[Int], mut flat: List[Float32]) raises -> List[CastIn]:
    """The block's present weight pieces (block_weight_sizes order) over `flat`: the norm weights 1 (the first
    piece; attention's first two), every other piece a small fixed pattern."""
    var sizes = block_weight_sizes(scode, ints)
    var count = 0
    for k in range(len(sizes)):  # small-loop(at most 20 pieces)
        count += sizes[k]
    flat = List[Float32](length=count + 1, fill=Float32(0))
    var at = 0
    var out = List[CastIn]()
    for k in range(len(sizes)):  # small-loop(at most 20 pieces)
        if sizes[k] == 0:
            continue
        var is_norm = k == 0 or (scode == OPS_ATTN_STEP and k == 1)
        for i in range(sizes[k]):  # small-loop(fixture values)
            if is_norm:
                flat[at + i] = Float32(1.0)
            else:
                flat[at + i] = Float32((i * 7 + k * 5 + 3) % 11 - 5) * Float32(0.03)
        out.append(CastIn.f32_c(Int(flat.unsafe_ptr()) + 4 * at, sizes[k], 1))
        at += sizes[k]
    return out^


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths differ (" + String(len(a)) + " vs " + String(len(b)) + ")")
    for i in range(len(a)):  # small-loop(fixture words)
        require(bitcast[DType.uint32](a[i]) == bitcast[DType.uint32](b[i]),
                what + ": word " + String(i) + " differs (" + String(a[i]) + " vs " + String(b[i]) + ")")


def _block_is_session_op[E: Exec & Movable & Deinitable, KIND: Int](mut ex: E, rid: Int, unit: Int) raises:
    """Fixtures 0-3 (module note). `ex` the model's executor, `rid` a recording session of the same column."""
    var code = _kind(unit)
    var dm = _d_model(code)
    var tag = "block kind " + String(code)
    var m = _block_model(code)
    var spec = parse_model(m.program(_L * dm), model_float_words(m.table()))
    var scode = nbk_step_code(code)
    var ints = nbk_ints(code, spec.xargs, 0, spec.farg[0], _B, _L, dm)
    var fs = nbk_floats(code, spec.xargs, 0, spec.farg[0])
    var nw = block_part_floats(scode, ints, BLOCK_PART_WEIGHTS)
    require(spec.param_off[0] == 0 and spec.param_off[2] == nw,
            tag + ": the layer's slice of params_ must be the packed weights (" + String(nw) + " floats)")
    var xv = _pattern(_B * _L * dm, 4, Float32(0.11))
    var x3: List[Int] = [_B, _L, dm]
    # ---- the session's step op
    var s = ops_session[E, KIND](rid)
    var flat = List[Float32]()
    var given = _pieces(scode, ints, flat)
    var block = session_block_create[E, KIND](rid, scode, ints, given, True)
    _ = len(flat)  # keep-alive past the staging copies
    var packed = values(s[], block[0], dims2(1, nw))
    var sx = tensor(s[], xv, x3, True)
    var config: List[Int] = [scode]
    for k in range(len(ints)):  # small-loop(the op's integers)
        config.append(ints[k])
    var lo = fs[0] if scode == OPS_M2_STEP else Float32(0)
    var hi = fs[1] if scode == OPS_M2_STEP else Float32(0)
    var sy = session_block_step[E, KIND](rid, sx, block[0], block[1], block[2], config, lo, hi,
                                         scode == OPS_ATTN_STEP)
    var loss = total(s[], sy)
    s[].backward(loss, False)
    var y_session = values(s[], sy, x3)
    var gw_session = gradient(s[], block[0], dims2(1, nw))
    var gx_session = gradient(s[], sx, x3)
    all_finite[DType.float32](y_session, tag + ": the session's output")
    # ---- the layer, through the model's forward and ModelRules
    var params = List[Float32](length=spec.n_params, fill=Float32(0))
    for k in range(nw):  # small-loop(fixture words)
        params[k] = packed[k]
    var tape = Tape()
    var holder = Tape()
    var pt = holder.tensor(ex, params, 1, len(params))
    var zeros = List[Float32](length=len(params), fill=Float32(0))
    var gt = holder.tensor(ex, zeros, 1, len(params))
    var x = tape.tensor(ex, xv, _B, _L * dm, True)
    var rt = BlockKindRuntime()
    nbk_runtime_setup(rt, ex, spec.kinds, spec.xargs, spec.param_off, LAYER_LM_HEAD, True)
    var topology = _ModelForwardTopology(spec)
    topology.stop = 1
    topology.set_blocks(Int(MutPointer(to=rt)))
    var y = _model_forward_prepared(tape, ex, spec, holder.value(pt), holder.value(gt), x, True, UInt64(0), 0,
                                    topology)
    var y_layer = tape.values(ex, y)
    var ones = List[Float32](length=len(y_layer), fill=Float32(1))
    var seed = tape.tensor(ex, ones, tape.rows(y), tape.cols(y))
    tape.backward_with_rules(ex, y, seed, ModelRules(rt.scratch_address()))
    var grads = holder.values(ex, gt)
    var gx_layer = tape.gradients(ex, x)
    rt.release(ex)
    var gw_layer = List[Float32](length=nw, fill=Float32(0))
    for k in range(nw):  # small-loop(fixture words)
        gw_layer[k] = grads[k]
    _same(y_layer, y_session, tag + ": the layer's output vs the session step op's")
    _same(gw_layer, gw_session, tag + ": the packed weights' gradient vs the session step op's")
    _same(gx_layer, gx_session, tag + ": x's gradient vs the session step op's")
    tape.release(ex)
    holder.release(ex)
    s[].reset()


# ---------------------------------------------------------------- the tied head
def _tied_spec() raises -> ModelSpec:
    var m = SeqModel()
    m.sample = [_TL]
    m.layer(LAYER_EMBEDDING, _TV, _TF)
    m.layer(LAYER_LM_HEAD, _TV, 0, LM_HEAD_TIED)
    return parse_model(m.program(_TL), model_float_words(m.table()))


def _ids() -> List[Float32]:
    var out = List[Float32](length=_B * _TL, fill=Float32(0))
    for i in range(len(out)):  # small-loop(10 ids)
        out[i] = Float32((i * 3 + 1) % _TV)
    return out^


def _targets() -> List[Float32]:
    var out = List[Float32](length=_B * _TL, fill=Float32(0))
    for i in range(len(out)):  # small-loop(10 targets)
        out[i] = Float32((i * 5 + 2) % _TV)
    return out^


def _tied_run[E: Exec](mut ex: E, spec: ModelSpec, params: List[Float32], grad: Bool,
                       mut gw: List[Float32]) raises -> Float32:
    """The recorded token loss of the tied model; with grad, the table's gradient after fold_ties."""
    var tape = Tape()
    var holder = Tape()
    var pt = holder.tensor(ex, params, 1, len(params))
    var zeros = List[Float32](length=len(params), fill=Float32(0))
    var gt = holder.tensor(ex, zeros, 1, len(params))
    var x = tape.tensor(ex, _ids(), _B, _TL)
    var codes = tape.tensor(ex, _targets(), _B, _TL)
    var rt = BlockKindRuntime()
    nbk_runtime_setup(rt, ex, spec.kinds, spec.xargs, spec.param_off, LAYER_LM_HEAD, grad)
    var loss = model_token_loss(tape, ex, spec, holder.value(pt), holder.value(gt), x, codes, grad, UInt64(0), 0,
                                Int(MutPointer(to=rt)))
    var lv = tape.values(ex, loss)
    if grad:
        tape.backward_scalar_with_rules(ex, loss, ModelRules(rt.scratch_address()))
        rt.fold_ties(ex, holder.value(gt))
        gw = holder.values(ex, gt)
    rt.release(ex)
    tape.release(ex)
    holder.release(ex)
    return lv[0]


def _tied_head_fd[E: Exec](mut ex: E) raises:
    """Fixture 4 (module note)."""
    var spec = _tied_spec()
    require(spec.n_params == _TV * _TF, "tied lm_head: the head must own no tensor (the table is the embedding's)")
    var params = _pattern(spec.n_params, 9, Float32(0.0625))
    var gw = List[Float32]()
    var lv = _tied_run(ex, spec, params, True, gw)
    require(lv == lv, "tied lm_head: the loss is not a number")
    all_finite[DType.float32](gw, "tied lm_head: the table's gradient")
    var none = List[Float32]()
    for k in range(spec.n_params):  # small-loop(28 table words): every word probed
        var up = params.copy()
        var down = params.copy()
        up[k] = Float32(Float64(params[k]) + _H)
        down[k] = Float32(Float64(params[k]) - _H)
        var lp = Float64(_tied_run(ex, spec, up, False, none))
        var lm = Float64(_tied_run(ex, spec, down, False, none))
        var fd = (lp - lm) / (Float64(up[k]) - Float64(down[k]))
        var g = Float64(gw[k])
        require(abs(g - fd) <= 3e-3 * (1.0 + abs(fd)),
                "tied lm_head: table word " + String(k) + ": gradient " + String(g) + ", finite difference "
                + String(fd))


# ---------------------------------------------------------------- the moe layer
comptime _ML = 4
comptime _MD = 8
comptime _MF = 16
comptime _ME = 4
comptime _MK = 2


def _upload[E: Exec](mut ex: E, v: List[Float32]) raises -> FP:
    var p = ex.alloc(len(v))
    ex.upload(p, FP(unsafe_from_address=Int(v.unsafe_ptr())), len(v))
    return p


def _down[E: Exec](mut ex: E, p: FP, n: Int) raises -> List[Float32]:
    var out = List[Float32](length=n, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(out.unsafe_ptr())), p, n)
    return out^


def _slice(v: List[Float32], start: Int, n: Int) -> List[Float32]:
    var out = List[Float32](length=n, fill=Float32(0))
    for k in range(n):  # small-loop(fixture words)
        out[k] = v[start + k]
    return out^


def _moe_is_moe_block[E: Exec](mut ex: E) raises:
    """Fixture 5 (module note)."""
    var m = SeqModel()
    m.sample = [_ML, _MD]
    m.layer(LAYER_MOE, _MF, _ME, _MK, 1)
    m.layer(L_FLATTEN)
    m.layer(L_LINEAR, 1, 0)
    var spec = parse_model(m.program(_ML * _MD), model_float_words(m.table()))
    var nr = _ME * _MD
    var ng = _ME * 2 * _MF * _MD
    var nd = _ME * _MD * _MF
    require(spec.param_off[0] == 0 and spec.param_off[2] == nr + ng + nd,
            "moe: the layer's slice of params_ must be router | gate_up_proj | down_proj")
    var T = _B * _ML
    var xv = _pattern(T * _MD, 6, Float32(0.125))
    var params = List[Float32](length=spec.n_params, fill=Float32(0))
    var w = _pattern(nr + ng + nd, 8, Float32(0.0625))
    for k in range(len(w)):  # small-loop(fixture words)
        params[k] = w[k]
    # ---- the layer
    var tape = Tape()
    var holder = Tape()
    var pt = holder.tensor(ex, params, 1, len(params))
    var zeros = List[Float32](length=len(params), fill=Float32(0))
    var gt = holder.tensor(ex, zeros, 1, len(params))
    var x = tape.tensor(ex, xv, _B, _ML * _MD, True)
    var topology = _ModelForwardTopology(spec)
    topology.stop = 1
    var y = _model_forward_prepared(tape, ex, spec, holder.value(pt), holder.value(gt), x, True, UInt64(0), 0,
                                    topology)
    var y_layer = tape.values(ex, y)
    var ones = List[Float32](length=len(y_layer), fill=Float32(1))
    var seed = tape.tensor(ex, ones, tape.rows(y), tape.cols(y))
    tape.backward_with_rules(ex, y, seed, ModelRules())
    var grads = holder.values(ex, gt)
    var gx_layer = tape.gradients(ex, x)
    tape.release(ex)
    holder.release(ex)
    # ---- MoEBlock's own forward and backward on the same words
    var wr = _slice(w, 0, nr)
    var wgu = _slice(w, nr, ng)
    var wdn = _slice(w, nr + ng, nd)
    var dy = List[Float32](length=T * _MD, fill=Float32(1))
    var X = _upload(ex, xv)
    var Wg = _upload(ex, wr)
    var Gu = _upload(ex, wgu)
    var Dn = _upload(ex, wdn)
    var DY = _upload(ex, dy)
    var DX = ex.alloc(T * _MD)
    var DWg = ex.alloc(nr)
    var DGu = ex.alloc(ng)
    var DDn = ex.alloc(nd)
    var Y = ex.alloc(T * _MD)
    var L = ex.alloc(T * _ME)
    var Sel = ex.alloc(T * _MK)
    var W = ex.alloc(T * _MK)
    moe_tape_train_step(ex, X, Wg, Gu, Dn, DY, DX, DWg, DGu, DDn, Y, L, Sel, W, T, _MD, _MF, _ME, _MK, 1)
    # the host sources stay alive past the uploads (the step ends on a sync)
    _ = len(xv)
    _ = len(wr)
    _ = len(wgu)
    _ = len(wdn)
    _ = len(dy)
    all_finite[DType.float32](y_layer, "moe: the layer's output")
    _same(y_layer, _down(ex, Y, T * _MD), "moe: the layer's output vs MoEBlock's")
    _same(gx_layer, _down(ex, DX, T * _MD), "moe: x's gradient vs MoEBlock's")
    _same(_slice(grads, 0, nr), _down(ex, DWg, nr), "moe: the router's gradient vs MoEBlock's")
    _same(_slice(grads, nr, ng), _down(ex, DGu, ng), "moe: gate_up_proj's gradient vs MoEBlock's")
    _same(_slice(grads, nr + ng, nd), _down(ex, DDn, nd), "moe: down_proj's gradient vs MoEBlock's")
    var bufs: List[FP] = [X, Wg, Gu, Dn, DY, DX, DWg, DGu, DDn, Y, L, Sel, W]
    for k in range(len(bufs)):  # small-loop(13 fixture buffers)
        ex.free(bufs[k])


def fixture[E: Exec & Movable & Deinitable, KIND: Int](mut ex: E, rid: Int, unit: Int) raises:
    """`ex` the model's executor, `rid` a fresh recording session of the same column."""
    if unit < 4:
        _block_is_session_op[E, KIND](ex, rid, unit)
    elif unit == 4:
        _tied_head_fd(ex)
    elif unit == 5:
        _moe_is_moe_block(ex)
    else:
        raise Error("sequential_block_kinds: no fixture " + String(unit))
