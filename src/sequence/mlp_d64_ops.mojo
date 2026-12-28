# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MULTI-LAYER PERCEPTRON'S ELEMENT BODIES IN IEEE BINARY64 (lane w972, 2026-12-27; docs/plans/OPEN_WORK_0.9.2.md
section E1c): every launch of a fit and of a predict with operand_format='float64' beside the layer products, which are
gemm/f64_cells.mojo's (linalg.matmul_fp64's own cell). One body an operation, written ONCE over core/d64_words.mojo's
binary64 words (a UInt64 an element: the bits of the double), so the same statements are the host column's loop and the
kernel of every GPU: `d64_apply[OP, KIND](t, a)` is element t of operation OP; `mlp_d64_kernel` launches it one thread
an element, `mlp_d64_host` runs it across the host's cores. The form that enqueues them is
sequence/mlp_f64_step.mojo `MLPStepF64`; the loop that asks for them is sequence/mlp_fit.mojo's one loop.

WHY THE SAME BITS ON EVERY COLUMN. Each statement is `dadd`, `dsub`, `dmul`, `ddiv`, `dsqrt`, `dexp`, `dlog` or a
comparison of core/d64_words.mojo: on the Apple GPU, which has no float64, core/soft_f64.mojo's correctly rounded
integer arithmetic; on the host, NVIDIA and AMD the binary64 unit on the bitcast word with every multiplication PINNED
(never fused into the addition that follows) and the square root the integer one in every kernel. IEEE 754 fixes the
result of each of those operations in round-to-nearest-even, exp and log are one body over them on every column, and
every sum below has ONE stated order (a thread's ascending chain, or blocks whose extent depends on the summed count
alone, never on the launch shape or the vendor). IN THESE BODIES A PRODUCT IS ROUNDED, THEN ADDED: a loss term, a
gradient's L2 term, a moment and a step are written with separate operations (the LAYER PRODUCT's step is the library's one
float64 rule, a fused multiply-add: gemm/f64_cells.mojo, THE DEFINITION).
Subnormals are kept (binary64 has no flush here). A NaN that is PUBLISHED (a parameter, an optimizer moment, a loss, an
activation, a probability) is the one canonical quiet word (`dcanon`), so a NaN answer is one word on every column.

THE OPERATIONS (each restates in binary64 the statement of sequence/mlp.mojo and sequence/ops.mojo it is the twin of,
which follow scikit-learn's `_multilayer_perceptron.py`, `_stochastic_optimizers.py` and `_base.py`; an Args layout is
the float32 twin's wherever the family's one loop builds it, and a scalar the loop holds as float32 travels here as the
bits of a float64 in an integer slot):

  D64_WIDEN        p1[t] = the float32 word p0[t], widened exactly (X, a float target: the C interface gives float32)
  D64_ONE_HOT      i1 = 0: p1[r, c] = 1 where the int32 code p0[r] is c (i0 columns); i1 = 1 (i0 = 1): p1[r] = the code as
                   a number; i1 = 2: the one-hot rows from codes held as binary64 NUMBERS (a gathered batch's)
  D64_GATHER       p2[b, o] = p0[row(i2 + b), o] (i1 columns) and, i3 > 0, p4[b, o] = p3[row(i2 + b), o] (i3 columns);
                   the rows are the float32 words p1 (whole numbers below 2^24, the epoch's order)
  D64_FOLLOW       the follower of a layer product, on the stored cell, KIND = 8 * the epilogue + the activation:
                     EPI_BIAS_ACT  p0[t] = act(p0[t] + p1[column]); i1 columns; act: z, 1 / (1 + exp(-z)),
                                   tanh z, or z > 0 ? z : 0 (a NaN gives 0, as the float32 form's relu does)
                     EPI_L2GRAD    p0[t] = (p0[t] + alpha p1[t]) / n; i4 the bits of alpha, i5 n (the batch's rows)
                     EPI_ACT_BWD   p0[t] = p0[t] act'(p1[t]) written through the activation's OUTPUT a:
                                   a (1 - a), 1 - a a, or a == 0 ? 0 : 1
  D64_SOFTMAX      row t of i1 columns: p1 = exp(p0 - the row's first largest) / their sum, the sum one ascending
                   chain; a NaN in the row makes the row NaN
  D64_COLSUM_DIV   p1[c] = (the sum over the i0 rows of p0[r, c], r ascending from +0.0) / i0; i2 columns
  D64_LB_PART      a batch's loss block, first launch (sequence/mlp.mojo op_mlp_lb_part's threads, its rows form):
                   p2 = p0 - p1 (the seed); p3[row] = the row's loss; p5 = the blocks' sums of squared weights.
                   KIND = the loss: squared sum (y - p)^2; Poisson sum y log(y / p) + (p - y) (0 log 0 = 0); log -sum y log(clip p) (+ (1 - y) log(1 - clip p) for the
                   binary loss), clip to [eps, 1 - eps] with eps = 2^-52, float64's epsilon as the reference's is
  D64_LB_FOLD      i11 = 2: the row blocks' sums and each layer's norm from its blocks; i11 = 3: the batch loss
                   data + (0.5 alpha) sum of the norms / B, data = sum / (B O) / 2 (squared) or sum / B (log);
                   i6 the bits of 0.5 alpha
  D64_EPOCH_PART / D64_EPOCH_FOLD   the epoch loss: sum over the batches of loss x rows, by blocks, / N
  D64_VAL_PART / D64_VAL_FOLD       early stopping's held-out sums: the hits, or r2_score's sums of each output
  D64_OPT          KIND OPT_SK_ADAM: m = b1 m + (1 - b1) g; v = b2 v + (1 - b2) g g; p += -lr_t m / (sqrt(v) + eps)
                   (i4 .. i9 the bits of b1, b2, eps, -lr_t, 1 - b1, 1 - b2: the last three computed once a batch); KIND OPT_SK_SGD: vel = mu vel - lr g; the step is
                   mu vel - lr g with the new vel under Nesterov (i2), else vel; p += step (i4, i5 the bits of lr, mu)
  D64_COPY         p1[t] = p0[t]
  D64_PROBA2       p1[r, 0] = 1 - p0[r], p1[r, 1] = p0[r]
  D64_EXP          p0[t] = exp(p0[t]): the output of loss='poisson'
  D64_LB_WEIGH, D64_L2_OVER, D64_VALW_PART   a weighted fit's three: the twins of sequence/mlp.mojo op_mlp_lb_weigh,
                   op_mlp_l2_over (i4 the bits of alpha) and op_mlp_valw_part, their slots
  D64_LBFGS        the vector steps of solver='lbfgs' over the parameters (x_linear/lbfgs.mojo's statements in binary64;
                   sequence/mlp_f64_step.mojo orders them), KIND:
                     QN_MOVE      p0 = p1 + s p2                          (i4 the bits of s)
                     QN_DIFF      p0 = p1 - p2
                     QN_NEGATE    p0 = -p1
                     QN_DOT_PART  p2[block] = the sum of p0 p1 over the block's entries of i0 (D64_VAL_FOLD folds them)
                     QN_MAX_PART  p2[block] = the largest |p0| of the block's entries of i0
                     QN_MAX_FOLD  p1[0] = the largest of the i1 words p0
                     QN_BACK      p0 = p0 - (rho p2[0]) p1                (i4 the bits of rho)
                     QN_FORTH     p0 = p0 + (rho p2[0] - rho p3[0]) p1    (i4 the bits of rho)
                     QN_SCALE     p0 = s p0                               (i4 the bits of s)
                     QN_FIRST     p0 = -(p1 / max(1, sqrt(p2[0])))

THE BLOCKS OF A FOLD are sequence/mlp.mojo `mlp_lb_block` / `mlp_lb_blocks` (the smallest power of two R >= 64 with
R R >= the extent): the float32 loss block's own rule, read and not restated, so a fold here adds the terms the float32
fold adds, in the same blocks and order, in binary64.

THE APPLE KERNELS' SIZE (AGENTS.md part 6: at most one million inlined instructions a Metal kernel). The activation,
the epilogue, the loss and the optimizer are COMPILE-TIME parameters (KIND), so a kernel holds one formula: exp, log and
tanh stand at ONE site each (the two logarithms of the binary loss are one site in a loop of two terms), and every chain
is a loop. By the counted sizes of the software doubles (a sum 461 instructions, a product 239, a quotient 200, a root 150,
exp 1,800 and log 2,100 as loops; tanh holds exp in its written-out form, 11,800) the largest is D64_FOLLOW with tanh,
about 18,000; D64_LB_PART with a log loss is about 10,000, every other one under 6,000. A launch of many long threads is
cut into slices on the Apple column, as a product is (gemm/launch_slices.mojo; `mlp_d64_enqueue`), each thread counted by
`d64_step_cost`.

`fast`: nothing here reads the numeric mode and there is no fast-only branch; a `fast` library runs this computation
with core/d64_words.mojo's pins relaxing as they do for every identical float64 body.

CARE: reached only by a model built with operand_format='float64' (the entry the member calls,
training/mlp_member.mojo `_model_entry_of`); no float32 fit, predict or kernel imports this file. State: none. Serial
by nature: nothing; every operation is one thread or one host task range an element, a row, a column or a block."""
# PROVENANCE: ~/mojolearn-evidence/w972/PROVENANCE.md. IEEE Std 754-2019 (binary64; roundTiesToEven; addition,
# multiplication, division and square root correctly rounded). The formulas are those sequence/mlp.mojo and
# sequence/ops.mojo of this repository state for the float32 fit, which cite scikit-learn's multi-layer perceptron for
# the mathematics (the logistic, tanh and rectifier activations and their derivatives, the squared and logarithmic
# losses, Adam: D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", arXiv:1412.6980; momentum and
# Nesterov's step: I. Sutskever et al., "On the importance of initialization and momentum in deep learning", ICML 2013).
# The words and their arithmetic are core/d64_words.mojo, core/soft_f64.mojo, core/special_d64.mojo `sd_expit_core` and
# core/tails64.mojo `tanh64` with its twin core/soft_f64.mojo `sf64_tanh`, called and not restated. No library's code
# was copied; no MAX source, MAX mixed-precision or training code, or other MAX-licensed material was read.
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext

from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dexp, dfrom_f32, dfrom_int, dgt, dlog, dlt,
    dmul, dneg, dsqrt, dsub, dto_int, dv, dw,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.soft_f64 import sf64_tanh
from core.special_d64 import sd_expit_core
from core.tails64 import tanh64
from gemm.launch_slices import SLICE_STEPS_SOFT_F64, launch_slice_cells
from sequence.act_values import ACT_IDENTITY, ACT_LOGISTIC, ACT_RELU, ACT_TANH
from sequence.mlp import (
    EPI_ACT_BWD, EPI_BIAS_ACT, EPI_L2GRAD, LOSS_BINARY_LOG, LOSS_POISSON, LOSS_SQUARED, MLP_VAL_HITS, MLP_VAL_RES, MLP_VAL_SUM,
    mlp_lb_block, mlp_lb_blocks,
)
from sequence.ops import OPT_SK_ADAM, OPT_SK_SGD

#: the operations (module note)
comptime D64_WIDEN = 1
comptime D64_ONE_HOT = 2
comptime D64_GATHER = 3
comptime D64_FOLLOW = 4
comptime D64_SOFTMAX = 5
comptime D64_COLSUM_DIV = 6
comptime D64_LB_PART = 7
comptime D64_LB_FOLD = 8
comptime D64_EPOCH_PART = 9
comptime D64_EPOCH_FOLD = 10
comptime D64_VAL_PART = 11
comptime D64_VAL_FOLD = 12
comptime D64_OPT = 13
comptime D64_COPY = 14
comptime D64_PROBA2 = 15
comptime D64_EXP = 16
comptime D64_LB_WEIGH = 17
comptime D64_L2_OVER = 18
comptime D64_VALW_PART = 19
comptime D64_LBFGS = 20

#: D64_LBFGS's kinds (module note)
comptime QN_MOVE = 0
comptime QN_DIFF = 1
comptime QN_NEGATE = 2
comptime QN_DOT_PART = 3
comptime QN_MAX_PART = 4
comptime QN_MAX_FOLD = 5
comptime QN_BACK = 6
comptime QN_FORTH = 7
comptime QN_SCALE = 8
comptime QN_FIRST = 9

#: threads a block of a launch
comptime D64_TPB = 256

#: the scalar operations of one step (a fused multiply-add's worth), for the host split's rule (gemm/host/f64_host.mojo's)
comptime _STEP_WORK = 6

#: a pointer to binary64 words (a float32 or int32 operand is read through it recast: `_f32`, `_i32`); a struct field
#: holds it (DArgs), so its origin is the untracked one and never AnyOrigin (AGENTS.md part 6)
comptime DP = MutPointer[UInt64, MutUntrackedOrigin]

#: float64's epsilon 2^-52 and 1 - 2^-52, the ends of the clipped probability (scikit-learn's `np.finfo(dtype).eps`)
comptime _EPS = UInt64(0x3CB0000000000000)
comptime _ONE_LESS_EPS = UInt64(0x3FEFFFFFFFFFFFFE)


@always_inline
def d64_follow_kind(epilogue: Int, activation: Int) -> Int:
    """D64_FOLLOW's KIND of an epilogue (sequence/mlp.mojo EPI_*) and an activation (sequence/act_values.mojo ACT_*)."""
    return 8 * epilogue + activation


def d64_step_cost(op: Int, kind: Int) -> Int:
    """What one turn of operation `op`'s chain (the whole element, where it has none) costs, in steps of a product: soft
    fused multiply-adds, by the counted sizes (an exponential about 12 of them, a logarithm about 28). Evaluated at
    compile time. D64_LB_PART's rows are counted by `d64_loss_term_cost`."""
    if op == D64_FOLLOW:
        if kind == d64_follow_kind(EPI_BIAS_ACT, ACT_LOGISTIC):
            return 15
        if kind == d64_follow_kind(EPI_BIAS_ACT, ACT_TANH):
            return 20
        return 2
    if op == D64_SOFTMAX or op == D64_EXP:
        return 15
    if op == D64_OPT:
        return 8
    return 1


def d64_loss_term_cost(loss: Int) -> Int:
    """What one output of a row's loss costs, in the same steps: a square, one logarithm, or the binary loss's two."""
    if loss == LOSS_SQUARED:
        return 2
    return 60 if loss == LOSS_BINARY_LOG else 30


@fieldwise_init
struct DArgs(ImplicitlyCopyable, Movable):
    """An operation's slots: six pointers and twelve integers (20 kernel arguments with the two thread bounds; Metal
    binds at most 31). An unused pointer holds a placeholder that is never read."""
    var p0: DP
    var p1: DP
    var p2: DP
    var p3: DP
    var p4: DP
    var p5: DP
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var i6: Int
    var i7: Int
    var i8: Int
    var i9: Int
    var i10: Int
    var i11: Int

    def __init__(out self):
        var d = DP(unsafe_from_address=64)  # a placeholder, never dereferenced
        self.p0 = d
        self.p1 = d
        self.p2 = d
        self.p3 = d
        self.p4 = d
        self.p5 = d
        self.i0 = 0
        self.i1 = 0
        self.i2 = 0
        self.i3 = 0
        self.i4 = 0
        self.i5 = 0
        self.i6 = 0
        self.i7 = 0
        self.i8 = 0
        self.i9 = 0
        self.i10 = 0
        self.i11 = 0


@always_inline
def d64_ptr(address: Int) -> DP:
    """The binary64 words at `address` (an executor's block, or host words)."""
    return DP(unsafe_from_address=address)


@always_inline
def d64_bits(x: Float64) -> Int:
    """A host float64 as the integer slot that carries it into a launch (`_word` reads it back): the host side only."""
    return Int(bitcast[DType.int64](x))


@always_inline
def _word(slot: Int) -> D64:
    """The binary64 word an integer slot carries (`d64_bits`)."""
    return bitcast[DType.uint64](Int64(slot))


@always_inline
def _ld(p: DP, i: Int) -> D64:
    return p.unsafe_load(i)


@always_inline
def _st(p: DP, i: Int, v: D64):
    p.unsafe_store(i, v)


@always_inline
def _f32(p: DP, i: Int) -> Float32:
    """Float32 word i of a block of float32 words."""
    return p.unsafe_bitcast[Float32]().unsafe_load(i)


@always_inline
def _i32(p: DP, i: Int) -> Int:
    """Int32 word i of a block of int32 words."""
    return Int(p.unsafe_bitcast[Int32]().unsafe_load(i))


@always_inline
def _dtanh(x: D64) -> D64:
    """tanh in binary64: core/tails64.mojo `tanh64` on the host, NVIDIA and AMD and its statement-for-statement twin
    core/soft_f64.mojo `sf64_tanh` on the Apple GPU (the pair the float64 Sequential's bodies use: one definition)."""
    comptime if is_apple_gpu():
        return sf64_tanh(x)
    else:
        return dw(tanh64(dv(x)))


@always_inline
def _act[ACT: Int](z: D64) -> D64:
    """act(z), the activation a compile-time choice (one formula a kernel)."""
    comptime if ACT == ACT_LOGISTIC:
        return sd_expit_core(z)
    elif ACT == ACT_TANH:
        return _dtanh(z)
    elif ACT == ACT_RELU:
        return z if dgt(z, D64_ZERO) else D64_ZERO
    else:
        return z


@always_inline
def _act_bwd[ACT: Int](d: D64, a: D64) -> D64:
    """d act'(.) written through the activation's output a."""
    comptime if ACT == ACT_LOGISTIC:
        return dmul(dmul(d, a), dsub(D64_ONE, a))
    elif ACT == ACT_TANH:
        return dmul(d, dsub(D64_ONE, dmul(a, a)))
    elif ACT == ACT_RELU:
        return D64_ZERO if deq(a, D64_ZERO) else d
    else:
        return d


@always_inline
def _fold(p: DP, first: Int, count: Int) -> D64:
    """p[first] + ... + p[first + count - 1], ascending from +0.0: one chain."""
    var acc = D64_ZERO
    for k in range(count):
        acc = dadd(acc, _ld(p, first + k))
    return acc


@always_inline
def _clip(p: D64) -> D64:
    """A probability held to [eps, 1 - eps]; a NaN stays one."""
    if dlt(p, _EPS):
        return _EPS
    if dgt(p, _ONE_LESS_EPS):
        return _ONE_LESS_EPS
    return p


@always_inline
def _row_loss[LOSS: Int](p: DP, y: DP, base: Int, outputs: Int) -> D64:
    """One row's loss term (sequence/mlp.mojo `mlp_row_loss` in binary64): the terms in the order of the outputs from
    +0.0, each a rounded product added. The logarithm stands at one site: the binary loss's two terms of an output are
    two turns of one loop."""
    var acc = D64_ZERO
    comptime if LOSS == LOSS_SQUARED:
        for o in range(outputs):
            var d = dsub(_ld(y, base + o), _ld(p, base + o))
            acc = dadd(acc, dmul(d, d))
        return acc
    elif LOSS == LOSS_POISSON:
        for o in range(outputs):
            var chance = _ld(p, base + o)
            var target = _ld(y, base + o)
            var term = dsub(chance, target)
            if not deq(target, D64_ZERO):
                term = dadd(dmul(target, dlog(ddiv(target, chance))), term)
            acc = dadd(acc, term)
        return acc
    else:
        comptime TERMS = 2 if LOSS == LOSS_BINARY_LOG else 1
        for o in range(outputs):
            var clipped = _clip(_ld(p, base + o))
            var target = _ld(y, base + o)
            for term in range(TERMS):
                var weight = target
                var chance = clipped
                if term == 1:
                    weight = dsub(D64_ONE, target)
                    chance = dsub(D64_ONE, clipped)
                if not deq(weight, D64_ZERO):
                    acc = dadd(acc, dmul(weight, dlog(chance)))
        return dneg(acc)


@always_inline
def _layer_at(a: DArgs, layer: Int) -> Tuple[Int, Int]:
    """Layer `layer`'s (offset, count) of the loss block's packing (i4 .. i11, four layers a launch)."""
    if layer == 0:
        return (a.i4, a.i5)
    if layer == 1:
        return (a.i6, a.i7)
    if layer == 2:
        return (a.i8, a.i9)
    return (a.i10, a.i11)


@always_inline
def _group_count(a: DArgs, layer: Int) -> Int:
    """D64_LB_FOLD's weight count of the group's layer `layer` (i6 .. i9; 0: absent)."""
    if layer == 0:
        return a.i6
    if layer == 1:
        return a.i7
    if layer == 2:
        return a.i8
    return a.i9


@always_inline
def _weight_block(a: DArgs, block: Int):
    """D64_LB_PART's weight-block thread `block` (the layers in order, each layer's blocks): p5[block] = the block's
    squared weights, a rounded square added a weight, ascending from +0.0."""
    var rest = block
    for layer in range(4):
        var at = _layer_at(a, layer)
        var blocks = mlp_lb_blocks(at[1])
        if rest < blocks:
            var span = mlp_lb_block(at[1])
            var low = rest * span
            var acc = D64_ZERO
            for k in range(min(span, at[1] - low)):
                var w = _ld(a.p4, at[0] + low + k)
                acc = dadd(acc, dmul(w, w))
            _st(a.p5, block, acc)
            return
        rest -= blocks


@always_inline
def _hit(p: DP, y: DP, row: Int, outputs: Int, target_width: Int) -> D64:
    """1 when row's predicted class is its target's, else 0 (sequence/mlp.mojo `mlp_val_hit` in binary64)."""
    if outputs == 1:
        return D64_ONE if dgt(_ld(p, row), D64_HALF) == dgt(_ld(y, row), D64_HALF) else D64_ZERO
    var best = 0
    var top = _ld(p, row * outputs)
    for j in range(1, outputs):
        var v = _ld(p, row * outputs + j)
        if dgt(v, top):
            top = v
            best = j
    if target_width == 1:
        return D64_ONE if dto_int(_ld(y, row)) == best else D64_ZERO
    return D64_ONE if dgt(_ld(y, row * outputs + best), D64_HALF) else D64_ZERO


@always_inline
def d64_apply[OP: Int, KIND: Int](t: Int, a: DArgs):
    """Element t of operation OP (module note, THE OPERATIONS); KIND its compile-time formula where it has one."""
    comptime if OP == D64_WIDEN:
        _st(a.p1, t, dfrom_f32(_f32(a.p0, t)))
    elif OP == D64_ONE_HOT:
        var width = a.i0
        var r = t // width
        var code = 0
        if a.i1 == 2:
            code = dto_int(_ld(a.p0, r))
        else:
            code = _i32(a.p0, r)
        if a.i1 == 1:
            _st(a.p1, t, dfrom_int(code))
            return
        _st(a.p1, t, D64_ONE if code == t - r * width else D64_ZERO)
    elif OP == D64_GATHER:
        if a.i3 > 0:
            var first = a.i0 * a.i1
            if t >= first:
                var t2 = t - first
                var b2 = t2 // a.i3
                var row2 = Int(_f32(a.p1, a.i2 + b2))
                _st(a.p4, t2, _ld(a.p3, row2 * a.i3 + (t2 - b2 * a.i3)))
                return
        var b = t // a.i1
        var row = Int(_f32(a.p1, a.i2 + b))
        _st(a.p2, t, _ld(a.p0, row * a.i1 + (t - b * a.i1)))
    elif OP == D64_FOLLOW:
        comptime EPILOGUE = KIND // 8
        comptime ACT = KIND % 8
        comptime if EPILOGUE == EPI_BIAS_ACT:
            var z = dadd(_ld(a.p0, t), _ld(a.p1, t % a.i1))
            _st(a.p0, t, dcanon(_act[ACT](z)))
        elif EPILOGUE == EPI_L2GRAD:
            var sum = dadd(_ld(a.p0, t), dmul(_word(a.i4), _ld(a.p1, t)))
            _st(a.p0, t, ddiv(sum, dfrom_int(a.i5)))
        else:
            comptime assert EPILOGUE == EPI_ACT_BWD and ACT != ACT_IDENTITY, "a follower of sequence/mlp.mojo EPI_*"
            _st(a.p0, t, _act_bwd[ACT](_ld(a.p0, t), _ld(a.p1, t)))
    elif OP == D64_SOFTMAX:
        var columns = a.i1
        var base = t * columns
        var top = _ld(a.p0, base)
        for c in range(1, columns):
            var v = _ld(a.p0, base + c)
            if dlt(top, v):
                top = v
        var total = D64_ZERO
        for c in range(columns):
            var e = dexp(dsub(_ld(a.p0, base + c), top))
            _st(a.p1, base + c, e)
            total = dadd(total, e)
        for c in range(columns):
            _st(a.p1, base + c, dcanon(ddiv(_ld(a.p1, base + c), total)))
    elif OP == D64_COLSUM_DIV:
        var acc = D64_ZERO
        for r in range(a.i0):
            acc = dadd(acc, _ld(a.p0, r * a.i2 + t))
        _st(a.p1, t, ddiv(acc, dfrom_int(a.i0)))
    elif OP == D64_LB_PART:
        var outputs = a.i1
        var rows = a.i2
        var cells = rows * outputs
        if t < cells:
            _st(a.p2, t, dsub(_ld(a.p0, t), _ld(a.p1, t)))
            return
        var r = t - cells
        if r < rows:
            _st(a.p3, r, _row_loss[KIND](a.p0, a.p1, r * outputs, outputs))
            return
        _weight_block(a, r - rows)
    elif OP == D64_LB_FOLD:
        if a.i11 == 2:
            if t < a.i5:
                var span = mlp_lb_block(a.i1)
                var low = t * span
                _st(a.p4, t, _fold(a.p0, low, min(span, a.i1 - low)))
                return
            var layer = t - a.i5
            if layer >= 4:
                return
            var count = _group_count(a, layer)
            if count <= 0:
                return
            var start = 0
            for before in range(layer):
                start += mlp_lb_blocks(_group_count(a, before))
            _st(a.p3, a.i10 + layer, _fold(a.p1, start, mlp_lb_blocks(count)))
            return
        # i11 = 3: the batch loss from the row blocks' sums (p0, i5 of them) and the layers' norms (p3, i3 of them)
        var rows = dfrom_int(a.i1)
        var data = _fold(a.p0, 0, a.i5)
        if a.i4 == LOSS_SQUARED:
            data = ddiv(ddiv(data, dfrom_int(a.i1 * a.i2)), D64_TWO)
        else:
            data = ddiv(data, rows)
        var norms = _fold(a.p3, 0, a.i3)
        _st(a.p2, a.i0, dcanon(dadd(data, ddiv(dmul(_word(a.i6), norms), rows))))
    elif OP == D64_EPOCH_PART:
        var span = a.i4
        var low = t * span
        var acc = D64_ZERO
        for batch in range(low, min(low + span, a.i0)):
            var first = batch * a.i1
            var rows = a.i1 if first + a.i1 <= a.i2 else a.i2 - first
            acc = dadd(acc, dmul(_ld(a.p0, batch), dfrom_int(rows)))
        _st(a.p1, t, acc)
    elif OP == D64_EPOCH_FOLD:
        _st(a.p2, a.i3, dcanon(ddiv(_fold(a.p0, 0, a.i0), dfrom_int(a.i2))))
    elif OP == D64_VAL_PART:
        var rows = a.i2
        var span = a.i4
        var blocks = mlp_lb_blocks(rows)
        var j = t // blocks
        var low = (t - j * blocks) * span
        var high = min(low + span, rows)
        var acc = D64_ZERO
        if a.i0 == MLP_VAL_HITS:
            for row in range(low, high):
                acc = dadd(acc, _hit(a.p0, a.p1, row, a.i1, a.i3))
        elif a.i0 == MLP_VAL_RES:
            for row in range(low, high):
                var d = dsub(_ld(a.p1, row * a.i1 + j), _ld(a.p0, row * a.i1 + j))
                acc = dadd(acc, dmul(d, d))
        elif a.i0 == MLP_VAL_SUM:
            for row in range(low, high):
                acc = dadd(acc, _ld(a.p1, row * a.i1 + j))
        else:
            var mean = _ld(a.p3, j)
            for row in range(low, high):
                var d = dsub(_ld(a.p1, row * a.i1 + j), mean)
                acc = dadd(acc, dmul(d, d))
        _st(a.p2, t, acc)
    elif OP == D64_VAL_FOLD:
        var total = _fold(a.p0, t * a.i1, a.i1)
        if a.i0 > 0:
            total = ddiv(total, dfrom_int(a.i0))
        _st(a.p1, t, dcanon(total))
    elif OP == D64_OPT:
        var p = _ld(a.p0, t)
        var g = _ld(a.p1, t)
        comptime if KIND == OPT_SK_ADAM:
            var m = dadd(dmul(_word(a.i4), _ld(a.p2, t)), dmul(_word(a.i8), g))
            var v = dadd(dmul(_word(a.i5), _ld(a.p3, t)), dmul(_word(a.i9), dmul(g, g)))
            _st(a.p2, t, dcanon(m))
            _st(a.p3, t, dcanon(v))
            var below = dadd(dsqrt(v), _word(a.i6))
            _st(a.p0, t, dcanon(dadd(p, ddiv(dmul(_word(a.i7), m), below))))
        else:
            comptime assert KIND == OPT_SK_SGD, "the binary64 optimizer is scikit-learn's Adam or its SGD"
            var mu = _word(a.i5)
            var scaled = dmul(_word(a.i4), g)
            var velocity = dsub(dmul(mu, _ld(a.p2, t)), scaled)
            _st(a.p2, t, dcanon(velocity))
            var step = velocity
            if (a.i2 & 1) != 0:
                step = dsub(dmul(mu, velocity), scaled)
            _st(a.p0, t, dcanon(dadd(p, step)))
    elif OP == D64_COPY:
        _st(a.p1, t, _ld(a.p0, t))
    elif OP == D64_EXP:
        _st(a.p0, t, dcanon(dexp(_ld(a.p0, t))))
    elif OP == D64_LB_WEIGH:
        var cells = a.i0 * a.i1
        var rows = dfrom_int(a.i0)
        if t < cells + a.i0:
            var row = t // a.i1 if t < cells else t - cells
            var share = ddiv(dmul(_ld(a.p3, row), rows), _ld(a.p4, 0))
            if t < cells:
                _st(a.p0, t, dmul(_ld(a.p0, t), share))
            else:
                _st(a.p1, row, dmul(_ld(a.p1, row), share))
            return
        var q = t - cells - a.i0
        _st(a.p2, q, dmul(_ld(a.p2, q), ddiv(rows, _ld(a.p4, 0))))
    elif OP == D64_L2_OVER:
        _st(a.p0, t, dadd(_ld(a.p0, t), dmul(ddiv(_word(a.i4), _ld(a.p2, 0)), _ld(a.p1, t))))
    elif OP == D64_VALW_PART:
        var rows = a.i2
        var span = a.i4
        var blocks = mlp_lb_blocks(rows)
        var j = t // blocks
        var low = (t - j * blocks) * span
        var high = min(low + span, rows)
        var acc = D64_ZERO
        if a.i0 == MLP_VAL_HITS:
            for row in range(low, high):
                acc = dadd(acc, dmul(_ld(a.p4, row), _hit(a.p0, a.p1, row, a.i1, a.i3)))
        elif a.i0 == MLP_VAL_RES:
            for row in range(low, high):
                var d = dsub(_ld(a.p1, row * a.i1 + j), _ld(a.p0, row * a.i1 + j))
                acc = dadd(acc, dmul(_ld(a.p4, row), dmul(d, d)))
        elif a.i0 == MLP_VAL_SUM:
            for row in range(low, high):
                acc = dadd(acc, dmul(_ld(a.p4, row), _ld(a.p1, row * a.i1 + j)))
        else:
            var mean = ddiv(_ld(a.p3, j), _ld(a.p5, 0))
            for row in range(low, high):
                var d = dsub(_ld(a.p1, row * a.i1 + j), mean)
                acc = dadd(acc, dmul(_ld(a.p4, row), dmul(d, d)))
        _st(a.p2, t, acc)
    elif OP == D64_LBFGS:
        comptime if KIND == QN_MOVE:
            _st(a.p0, t, dcanon(dadd(_ld(a.p1, t), dmul(_word(a.i4), _ld(a.p2, t)))))
        elif KIND == QN_DIFF:
            _st(a.p0, t, dsub(_ld(a.p1, t), _ld(a.p2, t)))
        elif KIND == QN_NEGATE:
            _st(a.p0, t, dneg(_ld(a.p1, t)))
        elif KIND == QN_DOT_PART:
            var span = mlp_lb_block(a.i0)
            var low = t * span
            var acc = D64_ZERO
            for k in range(low, min(low + span, a.i0)):
                acc = dadd(acc, dmul(_ld(a.p0, k), _ld(a.p1, k)))
            _st(a.p2, t, acc)
        elif KIND == QN_MAX_PART:
            var span = mlp_lb_block(a.i0)
            var low = t * span
            var top = D64_ZERO
            for k in range(low, min(low + span, a.i0)):
                var v = dabs(_ld(a.p0, k))
                if dgt(v, top):
                    top = v
            _st(a.p2, t, top)
        elif KIND == QN_MAX_FOLD:
            var top = D64_ZERO
            for k in range(a.i1):
                var v = _ld(a.p0, k)
                if dgt(v, top):
                    top = v
            _st(a.p1, 0, top)
        elif KIND == QN_BACK:
            var share = dmul(_word(a.i4), _ld(a.p2, 0))
            _st(a.p0, t, dsub(_ld(a.p0, t), dmul(share, _ld(a.p1, t))))
        elif KIND == QN_FORTH:
            var share = dsub(dmul(_word(a.i4), _ld(a.p2, 0)), dmul(_word(a.i4), _ld(a.p3, 0)))
            _st(a.p0, t, dadd(_ld(a.p0, t), dmul(share, _ld(a.p1, t))))
        elif KIND == QN_SCALE:
            _st(a.p0, t, dmul(_word(a.i4), _ld(a.p0, t)))
        else:
            comptime assert KIND == QN_FIRST, "a vector step of the binary64 L-BFGS"
            var norm = dsqrt(_ld(a.p2, 0))
            if not dgt(norm, D64_ONE):
                norm = D64_ONE
            _st(a.p0, t, dneg(ddiv(_ld(a.p1, t), norm)))
    else:
        comptime assert OP == D64_PROBA2, "an operation of sequence/mlp_d64_ops.mojo"
        var r = t // 2
        var chance = _ld(a.p0, r)
        if t - r * 2 == 0:
            _st(a.p1, t, dcanon(dsub(D64_ONE, chance)))
        else:
            _st(a.p1, t, chance)


def mlp_d64_kernel[OP: Int, KIND: Int](
    p0: DP, p1: DP, p2: DP, p3: DP, p4: DP, p5: DP,
    i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64, i8: Int64, i9: Int64,
    i10: Int64, i11: Int64, first: Int64, last: Int64,
):
    """One thread an element of operation OP, for the elements `[first, last)` (the GPU columns)."""
    var t = Int(first) + Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(last):
        var a = DArgs(p0, p1, p2, p3, p4, p5, Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6), Int(i7),
                      Int(i8), Int(i9), Int(i10), Int(i11))
        d64_apply[OP, KIND](t, a)


def mlp_d64_enqueue[OP: Int, KIND: Int](ctx: DeviceContext, a: DArgs, n: Int, steps: Int, begin: Int) raises:
    """Operation OP over the elements begin .. n - 1, enqueued on `ctx` (the caller's queue: the executor's): one launch,
    one thread an element. `steps`: the turns of one thread's longest chain (1 for an elementwise operation), each
    `d64_step_cost` steps; on the Apple column a launch of more than gemm/launch_slices.mojo SLICE_STEPS_SOFT_F64 steps
    in all is cut into slices of whole blocks with a wait between two, as a product is (macOS ends a launch that holds the
    GPU for seconds); every other column launches once and waits for nothing. Which elements a launch covers moves no
    bit."""
    if n <= begin:
        return
    comptime COST = d64_step_cost(OP, KIND)
    var per = launch_slice_cells(n - begin, max(steps, 1) * COST, SLICE_STEPS_SOFT_F64, D64_TPB)
    var first = begin
    while first < n:  # driver-loop: over launches (one, but for a long launch on Apple)
        var last = min(first + per, n)
        ctx.enqueue_function[mlp_d64_kernel[OP, KIND]](
            a.p0, a.p1, a.p2, a.p3, a.p4, a.p5,
            Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6), Int64(a.i7),
            Int64(a.i8), Int64(a.i9), Int64(a.i10), Int64(a.i11), Int64(first), Int64(last),
            grid_dim=((last - first + D64_TPB - 1) // D64_TPB, 1, 1),
            block_dim=(D64_TPB, 1, 1),
        )
        first = last
        if first < n:
            ctx.synchronize()


def mlp_d64_host[OP: Int, KIND: Int](a: DArgs, n: Int, steps: Int, begin: Int):
    """Operation OP over the elements begin .. n - 1 on the CPU column: contiguous element ranges across the host's
    workers (`steps`: as `mlp_d64_enqueue`'s, the grain rule's measure), the same body an element. A thread count moves no
    bit: an element writes its own words from words no other element of the launch writes."""
    var count = n - begin
    if count <= 0:
        return
    comptime COST = d64_step_cost(OP, KIND) * _STEP_WORK
    # (held below 2^62: the elements and the turns are each cut at 2^26, as the product's are)
    var tasks = host_predict_task_count_work(count, min(count, 1 << 26) * min(max(steps, 1), 1 << 26) * COST)
    var chunk = host_predict_chunk(count, tasks)

    def task(worker: Int) {imm a, imm count, imm chunk, imm begin}:
        for t in range(worker * chunk, min((worker + 1) * chunk, count)):  # parallel: this task's elements
            d64_apply[OP, KIND](begin + t, a)

    if tasks <= 1:
        task(0)
    else:
        host_parallelize(task, tasks)
