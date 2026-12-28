# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse mixture-of-experts block as a Sequential layer (lane p090n-kinds2, 2026-12-01): layer code 99.

  code  layer  arguments (a0 .. a5; f unused)                                     tape nodes (autograd/route_ops.mojo)
  99    moe    intermediate_size, num_experts, top_k, options, 0, 0               MOE_ROUTE, MOE_HIDDEN, MOE_OUT
  (options: norm_topk_prob + 2 * hidden_act's code, sequence/moe_act.mojo)

The block is `mojolearn.MoEBlock`'s (Mixtral's `MixtralSparseMoeBlock`): the router's softmax over the experts, the
top_k kept (renormalised when norm_topk_prob), each chosen expert down_proj(silu(gate) * up), the weighted sum. The
input is any sample whose last axis is the model dimension D (hidden_size, taken from the input); every position
is a token, T = B x (the sample's count / D); the output has the input's shape.

The layer runs MoEBlock's OWN kernels and its OWN backward (AGENTS.md "Fused kernels stay"; no second copy of the
math): the forward is the launch sequence of `moe_tape_train_step` (autograd/route_ops.mojo): OP_MOE_ROUTE, the
grouping of the pairs by expert (training only: the VJPs read it), OP_MOE_HIDDEN and OP_MOE_OUT in their item forms
(the forms whose h the VJPs index), into tape storage; in training it records the same three custom nodes
(MOE_ROUTE over [x, router], MOE_HIDDEN over [x, gate_up], MOE_OUT over [h, down, w]) whose VJPs are route_ops'
MoeRules, reached through ModelRules (autograd/model_blocks.mojo) with this layer's sizes and routing buffers in
each node's saved words (i0 T, i1 D, i2 F, i3 E, i4 k, i5 renorm, i6 hidden_act's code; p0 picks, p1 logits, p2 order, p3 poff), so a model may hold several MoE layers. The tape adds x's two
contributions (route and hidden) as moe_tape_train_step's does.

Parameters, MoEBlock's names and shapes (Hugging Face's layout, the same in both import layouts): router (E, D),
gate_up_proj (E, 2F, D), down_proj (E, D, F), in that order in params_. MoEBlock draws N(0, 0.02^2); the seeded
Sequential init is uniform (every Sequential init is): +-1/sqrt(D) for the router and gate_up_proj, +-1/sqrt(F) for
down_proj (nn.Linear's default bound, the in-features of each projection).

Host work here is shape metadata and the argument words, once per recorded node."""
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_with_batch
from autograd.route_ops import MOE_ROUTE, MOE_HIDDEN, MOE_OUT, moe_group_pairs, moe_backward_shape_check
from sequence.exec_trait import Exec
from sequence.moe_act_words import moe_options
from sequence.moe_act_launch import moe_launch_hidden
from sequence.ops import FP, Args, OP_MOE_OUT, OP_MOE_ROUTE
from checks.numerics import ftz, identical_div, identical_sqrt

comptime LAYER_MOE = 99
comptime _ARGS = 6


def is_nn_moe(code: Int) -> Bool:
    return code == LAYER_MOE


def moe_owns(tag: Int) -> Bool:
    """The MoE layer's three tape tags (route_ops' MOE_ROUTE .. MOE_OUT), for ModelRules."""
    return tag >= MOE_ROUTE and tag <= MOE_OUT


def _x(xargs: List[Int], i: Int, k: Int) -> Int:
    return xargs[_ARGS * i + k]


# ---------------------------------------------------------------- description
def nn_moe_shape(code: Int, xargs: List[Int], i: Int, f: Float32, cur: ShapeN, name: String) raises -> ShapeN:
    """Validate layer i; the output has the input's shape."""
    var what = name + " (MoEBlock)"
    var D = cur.cols()
    var F = _x(xargs, i, 0)
    var En = _x(xargs, i, 1)
    var k = _x(xargs, i, 2)
    if D < 1:
        raise Error(what + ": the input's last axis (hidden_size) must be positive")
    if F < 1:
        raise Error(what + ": intermediate_size must be positive")
    if En < 1:
        raise Error(what + ": num_experts must be positive")
    if k < 1 or k > En:
        raise Error(what + ": top_k must be between 1 and num_experts")
    _ = moe_options(_x(xargs, i, 3))  # (refuses a word that is no block's)
    if _x(xargs, i, 4) != 0 or _x(xargs, i, 5) != 0:
        raise Error(what + ": malformed layer words")
    return cur


def nn_moe_sizes(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Int]:
    """router, gate_up_proj, down_proj."""
    var out = List[Int]()
    if code == LAYER_MOE:
        var D = cur.cols()
        var F = _x(xargs, i, 0)
        var En = _x(xargs, i, 1)
        out.append(En * D)
        out.append(En * 2 * F * D)
        out.append(En * D * F)
    return out^


def nn_moe_names(code: Int, xargs: List[Int], i: Int) -> List[String]:
    """MoEBlock's names of nn_moe_sizes' tensors."""
    var out = List[String]()
    if code == LAYER_MOE:
        out.append(".router")
        out.append(".gate_up_proj")
        out.append(".down_proj")
    return out^


def _fan_bound(fan_in: Int) -> Float32:
    """nn.Linear's default bound 1 / sqrt(fan_in)."""
    return ftz(identical_div(Float32(1), ftz(identical_sqrt(Float32(fan_in)))))


def nn_moe_bounds(code: Int, xargs: List[Int], i: Int, cur: ShapeN) -> List[Float32]:
    """Uniform in +-1/sqrt(D) (router, gate_up_proj) and +-1/sqrt(F) (down_proj) (module note)."""
    var out = List[Float32]()
    if code == LAYER_MOE:
        out.append(_fan_bound(cur.cols()))
        out.append(_fan_bound(cur.cols()))
        out.append(_fan_bound(_x(xargs, i, 0)))
    return out^


def nn_moe_dims(code: Int, xargs: List[Int], i: Int, cur: ShapeN, slot: Int) -> List[Int]:
    """The shape of tensor `slot`: MoEBlock's (Hugging Face's) layout, params_' own too."""
    var out = List[Int]()
    if code == LAYER_MOE:
        var D = cur.cols()
        var F = _x(xargs, i, 0)
        var En = _x(xargs, i, 1)
        out.append(En)
        if slot == 0:
            out.append(D)
        elif slot == 1:
            out.append(2 * F)
            out.append(D)
        else:
            out.append(D)
            out.append(F)
    return out^


# ---------------------------------------------------------------- forward
def _moe_forward_launches[E: Exec, grouped: Bool](
    mut ex: E, X: FP, Wg: FP, Gu: FP, Dn: FP, Y: FP, L: FP, Sel: FP, W: FP, Pr: FP, H: FP, order: FP, poff: FP,
    T: Int, D: Int, F: Int, En: Int, k: Int, renorm: Int, act: Int,
) raises:
    """moe_tape_train_step's forward launches (autograd/route_ops.mojo), in its order with its arguments, into the
    caller's buffers; `grouped` (training) adds the grouping its VJPs read. No sync."""
    var P = T * k
    var a = Args()
    a.p0 = X
    a.p1 = Wg
    a.p2 = L
    a.p3 = Sel
    a.p4 = W
    a.p5 = Pr
    a.i0 = D
    a.i1 = En
    a.i2 = k
    a.i3 = renorm
    ex.launch[OP_MOE_ROUTE](a, T)
    comptime if grouped:
        moe_group_pairs(ex, Sel, order, poff, P, En)
    var b = Args()
    b.p0 = X
    b.p1 = Gu
    b.p2 = Sel
    b.p3 = H
    b.i0 = D
    b.i1 = F
    b.i2 = k
    # b.i4 = b.i6 = 0 (Args' zeros): the item body, h in pair order
    moe_launch_hidden(ex, b, P * F, act)
    var c = Args()
    c.p0 = H
    c.p1 = Dn
    c.p2 = Sel
    c.p3 = W
    c.p4 = Y
    c.i0 = D
    c.i1 = F
    c.i2 = k
    ex.launch[OP_MOE_OUT](c, T * D)


def nn_moe_forward[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, xargs: List[Int], i: Int, cur: ShapeN,
    P: FP, Gr: FP, off: Int, h: Tensor, train: Bool,
) raises -> Tensor:
    """Record MoE layer i on the tape from h ((B,) + cur); the output has h's shape (module note)."""
    if code != LAYER_MOE:
        raise Error("model: unknown MoE layer code " + String(code))
    var D = cur.cols()
    var F = _x(xargs, i, 0)
    var En = _x(xargs, i, 1)
    var k = _x(xargs, i, 2)
    var chosen = moe_options(_x(xargs, i, 3))
    var renorm = chosen[0]
    var act = chosen[1]
    var B = tape.rows(h) * tape.cols(h) // cur.count()
    var T = B * (cur.count() // D)
    moe_backward_shape_check(T, D, F, En, k)
    var Pn = T * k
    var n_router = En * D
    var n_gate_up = En * 2 * F * D
    var Wg = P.unsafe_offset(off)
    var Gu = Wg.unsafe_offset(n_router)
    var Dn = Gu.unsafe_offset(n_gate_up)
    var X = tape.value_of(ex, h)
    # every buffer is tape storage, kept to the next reset (through the backward) and reused by the next batch
    var Y = tape.reserve(ex, T * D)
    var L = tape.reserve(ex, T * En)
    var Sel = tape.reserve(ex, Pn)
    var W = tape.reserve(ex, Pn)
    var Pr = tape.reserve(ex, T * En)
    var H = tape.reserve(ex, Pn * F)
    var shape = rn_with_batch(B, cur, "model")
    if not train:
        _moe_forward_launches[E, False](ex, X, Wg, Gu, Dn, Y, L, Sel, W, Pr, H, Pr, Pr, T, D, F, En, k, renorm, act)
        return tape.variable_nd(ex, Y, shape, False)
    var order = tape.reserve(ex, Pn)
    var poff = tape.reserve(ex, En + 1)
    _moe_forward_launches[E, True](ex, X, Wg, Gu, Dn, Y, L, Sel, W, Pr, H, order, poff, T, D, F, En, k, renorm, act)
    var wg = tape.variable_into(ex, Wg, Gr.unsafe_offset(off), En, D)
    var gu = tape.variable_into(ex, Gu, Gr.unsafe_offset(off).unsafe_offset(n_router), En, 2 * F * D)
    var dn = tape.variable_into(ex, Dn, Gr.unsafe_offset(off).unsafe_offset(n_router).unsafe_offset(n_gate_up), En, D * F)
    var saved = Args()
    saved.i0 = T
    saved.i1 = D
    saved.i2 = F
    saved.i3 = En
    saved.i4 = k
    saved.i5 = renorm
    saved.i6 = act
    saved.p0 = Sel
    saved.p1 = L
    saved.p2 = order
    saved.p3 = poff
    var route_in: List[Tensor] = [h, wg]
    var w = tape.custom(ex, route_in, W, T, k, MOE_ROUTE, saved)
    var hidden_in: List[Tensor] = [h, gu]
    var hh = tape.custom(ex, hidden_in, H, Pn, F, MOE_HIDDEN, saved)
    var out_in: List[Tensor] = [hh, dn, w]
    return tape.custom_nd(ex, out_in, Y, shape, MOE_OUT, saved)
