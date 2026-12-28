# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BINARY64 FORM OF THE MULTI-LAYER PERCEPTRON (lane w972, 2026-12-27; docs/plans/OPEN_WORK_0.9.2.md section E1c):
`MLPStepF64`, the form of sequence/mlp_fit.mojo `MLPStep` that MLPRegressor and MLPClassifier take with
operand_format='float64'. Forward, backward, loss, stopping rule and optimizer are IEEE binary64, the master weights and
the optimizer's moments are binary64 words, and a fit's whole trajectory is the same bits on Apple, NVIDIA and AMD GPUs
and on the CPU.

THE LOOP IS THE FAMILY'S ONE LOOP (sequence/mlp_fit.mojo `mlp_fit_step`, `mlp_predict_step`): the epochs, the shuffle,
the batches, the loss block, the stopping rule, early stopping and the checkpoint are its statements, instantiated with
this form (WIDE, WORDS = 2: the note above trait MLPStep says what that changes). This file is what a form is asked:
  the three products of a layer and their followers            `forward`, `train_forward`, `train_backward`
  the loop's launches in this form's word                      `launch_wide`: sequence/ops.mojo's operation word and
                                                               argument slots, sequence/mlp_d64_ops.mojo's body
  the optimizer's host scalars, as float64 words               `wide_reals`, `wide_resume`, `wide_rate`, `wide_power`,
                                                               `wide_invscaling`, `wide_adaptive`

THE LAYER (binary64 throughout; each launch one thread a cell or an element, on a device enqueued on the executor's own
queue with no wait and no word brought to the host):
  forward          Z  = A . W                 linalg.matmul_fp64's product (gemm/f64_cells.mojo `f64_cell`: one chain in
                                              the order of the contracted index, one fused multiply-add a step), then
                                              act(Z + b)  (softmax its own launch)
  weight gradient  dW = A^T . G               the same product, the activations read transposed, then (dW + alpha W) / rows
  input gradient   dA = G . W^T               the same product, the weights read transposed, then dA act'(A)
  intercept gradient: the column mean of G, one ascending chain a column.
THE CONTRACT. (1) Layer by layer: forward(x) == linalg.matmul_fp64(x, W) then the intercept and the activation of
sequence/mlp_d64_ops.mojo, bit for bit, on every column. (2) A fit's every step is the same bits on every column: each
operation is correctly rounded by IEEE 754 or one body over such operations, and each sum has one stated order.
checks/native_tests/f64_mlp_check.mojo asserts (1) on the host executor, a fit worked by hand whose answer float32
cannot hold, and, built for a GPU column, the device executor's forward, gradients and short fits against the host's.

ONE FLOAT64 PRODUCT RULE IN THE LIBRARY: a layer here, linalg.matmul_fp64 and a linear layer of a float64 `nn.Sequential`
(sequence/seq_wide.mojo) are the same chain of fused multiply-adds, the same words for the same operands
(gemm/f64_cells.mojo, THE LIBRARY'S ONE FLOAT64 PRODUCT RULE).

WHAT IS float32 AT THE DOOR, and widened exactly: X and a float target (the C interface's views are float32; a float32 is
a binary64 exactly, so a fit sees the numbers the caller's float32 array holds), and the Glorot start (float32 draws of
the family's one stream, widened once by the member, as `.astype(float64)` of a float32 start). Everything the fit
computes from them is binary64.

64-BIT WORDS IN AN EXECUTOR'S BLOCKS. An executor's `alloc` counts float32 words, and a block is always a whole allocation
(neither executor cuts one out of a larger one): the host's is allocated as float64 storage (sequence/exec.mojo `alloc`,
a stated 8-byte alignment), a device's is a device buffer of its own at offset 0 (sequence/exec_device.mojo `_pool_dev`,
`_idle_dev_take`; the driver aligns an allocation for every type of number). Every offset this form or the loop adds is a
multiple of WORDS = 2 float32 words. `_admit` holds the blocks it is handed to that once a fit or predict, in words, so a
block that starts elsewhere is a refusal and never an unaligned load.

REFUSED IN WORDS: a layer, a batch's activations or a batch's gradients past 2^30 elements (a product's kernel counts
in Int32). Every activation (identity, logistic, tanh, relu), both solvers (adam, sgd with its schedules, momentum and
Nesterov's step), the three losses and early stopping are served in binary64; nothing of a float64 fit runs in float32.

`fast`: no fast-only branch; a `fast` library runs this computation, with the identical loop (the note above trait
MLPStep) and core/d64_words.mojo's pins relaxing as they do for every identical float64 body.

UNTANGLED. sequence/mlp_fit.mojo does not import this file: the binary64 model table (sequence/f64_model_entries.mojo)
instantiates the loop with it in a library unit of its own (capi/split/unit_doublesnn.mojo), reached by the member
through sequence/seam_operand_model.mojo. An edit of this file, of sequence/mlp_d64_ops.mojo, of the binary64 product or of
the software doubles rebuilds that unit and no float32 unit and no unit of the reduced operand formats (operandsnn).

CARE: paid only by a model built with operand_format='float64'. A training batch of an L-layer net: 3 L - 1 products (L
forward, 2 L - 1 backward), 3 L
or fewer followers, L column means, the loop's own launches (one gather when the epoch's copy does not fit, three of the
loss block, one of the optimizer); no host read, no executor buffer after the first batch (the hidden gradients are
taken once a fit). The host scalars are a handful of float64 operations a batch, as the float32 loop's are.

STATE: the fit's float64 hyperparameters and rates, and the hidden layers' gradient buffers (the executor's). Serial by
nature: the per-layer driver loops."""
# PROVENANCE: ~/mojolearn-evidence/w972/PROVENANCE.md. IEEE Std 754-2019 (binary64); the layer's derivative rule and the
# optimizers' formulas are this repository's own float32 statements (sequence/mlp.mojo, sequence/ops.mojo, which cite
# scikit-learn's multi-layer perceptron) restated in binary64 by sequence/mlp_d64_ops.mojo. No library's code was
# copied; no MAX source, MAX mixed-precision or training code, or other MAX-licensed material was read.
from autograd.tape import Tape, Tensor
from checks.numerics import identical_pow64
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, ddiv, dgt, dmul, dneg, dsqrt, dsub, dv, dw
from core.device_lent import device_view
from gemm.f64_cells import F64_MAX_COUNT
from gemm.f64_device import f64_gemm_enqueue
from gemm.host.f64_host import f64_gemm_host_strides
from gemm.launch_slices import SLICE_STEPS_SOFT_F64
from sequence.act_values import ACT_IDENTITY, ACT_LOGISTIC, ACT_RELU, ACT_SOFTMAX, ACT_TANH
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.mlp import (
    ACT_EXP, EPI_ACT_BWD, EPI_BIAS_ACT, EPI_L2GRAD, LOSS_BINARY_LOG, LOSS_LOG, LOSS_POISSON, LOSS_SQUARED, MLP_VAL_HITS,
    mlp_lb_block, mlp_lb_blocks,
)
from sequence.mlp_d64_ops import (
    D64_COLSUM_DIV, D64_COPY, D64_EPOCH_FOLD, D64_EPOCH_PART, D64_EXP, D64_FOLLOW, D64_GATHER, D64_L2_OVER, D64_LB_FOLD,
    D64_LB_PART, D64_LB_WEIGH, D64_LBFGS, D64_ONE_HOT, D64_OPT, D64_PROBA2, D64_SOFTMAX, D64_VAL_FOLD, D64_VAL_PART,
    D64_VALW_PART, D64_WIDEN, DArgs, QN_BACK, QN_DIFF, QN_DOT_PART, QN_FIRST, QN_FORTH, QN_MAX_FOLD, QN_MAX_PART, QN_MOVE,
    QN_NEGATE, QN_SCALE, d64_bits, d64_follow_kind, d64_loss_term_cost, d64_ptr, mlp_d64_enqueue, mlp_d64_host,
)
from sequence.mlp_fit import MLP_WIDE_WIDEN, LbfgsMove, MLPNet, MLPStep
from sequence.ops import (
    FP, Args, OP_COPY, OP_GATHER_ROWS, OP_MLP_L2_OVER, OP_MLP_LB_EPOCH_FOLD, OP_MLP_LB_EPOCH_PART, OP_MLP_LB_FOLD,
    OP_MLP_LB_PART, OP_MLP_LB_PART_POISSON, OP_MLP_LB_WEIGH, OP_MLP_VAL_FOLD, OP_MLP_VAL_PART, OP_MLP_VALW_PART,
    OP_ONE_HOT, OP_OPT, OP_PROBA2, OPT_SK_ADAM, OPT_SK_SGD, dummy_ptr,
)
from x_linear.lbfgs import LBFGS_M
from x_linear.lbfgs_device import lbd_dr, lbd_g, lbd_s, lbd_th, lbd_y

#: the followers' compile-time kinds (sequence/mlp_d64_ops.mojo D64_FOLLOW)
comptime _BIAS = d64_follow_kind(EPI_BIAS_ACT, ACT_IDENTITY)
comptime _BIAS_LOGISTIC = d64_follow_kind(EPI_BIAS_ACT, ACT_LOGISTIC)
comptime _BIAS_TANH = d64_follow_kind(EPI_BIAS_ACT, ACT_TANH)
comptime _BIAS_RELU = d64_follow_kind(EPI_BIAS_ACT, ACT_RELU)
comptime _L2GRAD = d64_follow_kind(EPI_L2GRAD, ACT_IDENTITY)
comptime _BWD_LOGISTIC = d64_follow_kind(EPI_ACT_BWD, ACT_LOGISTIC)
comptime _BWD_TANH = d64_follow_kind(EPI_ACT_BWD, ACT_TANH)
comptime _BWD_RELU = d64_follow_kind(EPI_ACT_BWD, ACT_RELU)

#: the float32 words of a binary64 element (MLPStepF64.WORDS)
comptime _WORDS = 2

# solver='lbfgs' in binary64 (lane w987): the scalars its launches leave on the executor, binary64 words of `qn_words`
comptime _QN_GMAX = 0      # the largest |gradient| of the new point
comptime _QN_SLOPE = 1     # gradient . direction there
comptime _QN_GG = 2        # gradient . gradient (the first direction's scale)
comptime _QN_SY = 3        # the new pair's s . y, s . s, y . y
comptime _QN_SS = 4
comptime _QN_YY = 5
comptime _QN_DG = 6        # the trial's gradient . the direction it moved along
comptime _QN_READ = 7      # (the words above are read home; the recursion's below never are)
comptime _QN_ALPHA = 8     # s_k . q of the recursion's first pass, a word a slot of the ring
comptime _QN_BETA = _QN_ALPHA + LBFGS_M  # y_k . r of its second pass
comptime _QN_COUNT = _QN_BETA + LBFGS_M
# x_linear/lbfgs.mojo's constants: Armijo's, the strong Wolfe curvature's, the least s . y of a kept pair. The width of
# the objective's noise is this width's own: 1e-6 there for float32's 2^-23, scaled by 2^-29 to binary64's 2^-52
comptime _QN_ARMIJO = Float64(1e-4)
comptime _QN_CURVATURE = Float64(0.9)
comptime _QN_PAIR = Float64(1e-10)
comptime _QN_NOISE = Float64(2e-15)


def _enqueue[OP: Int, KIND: Int](ex: DeviceExec, a: DArgs, n: Int, steps: Int, begin: Int) raises:
    """Operation OP enqueued on the executor's own queue, behind the launches that write what it reads."""
    var ctx = ex.ctx.copy()
    mlp_d64_enqueue[OP, KIND](ctx, a, n, steps, begin)


def _run[E: Exec, //, OP: Int, KIND: Int](mut ex: E, a: DArgs, n: Int, steps: Int, begin: Int = 0) raises:
    """Operation OP (sequence/mlp_d64_ops.mojo) over the elements begin .. n - 1 on this executor's column: a device's
    one launch (or its slices on Apple), the host's split; the host executor has run every launch before it returns, so
    the order of the calls is the order of the work on both."""
    comptime if E.IS_DEVICE:
        _enqueue[OP, KIND](rebind[DeviceExec](ex), a, n, steps, begin)
    else:
        mlp_d64_host[OP, KIND](a, n, steps, begin)


def _loss_part[E: Exec, //, LOSS: Int](mut ex: E, d: DArgs, n: Int) raises:
    """The loss block's first launch: n threads of three lengths (sequence/mlp_d64_ops.mojo D64_LB_PART): rows x outputs
    subtractions, then a thread a row (its outputs' loss terms), then a thread a block of squared weights. NVIDIA and AMD,
    and Apple when the whole fits one slice: one launch. A larger one on Apple, and the host: the three ranges on their
    own, so that a slice is cut by its own threads' length and the host's workers share the rows (cut as one range, the
    rows, a small part of the count and nearly all of the work, would fall to one worker)."""
    var cells = d.i2 * d.i1
    var rows_end = cells + d.i2
    var row_steps = d.i1 * d64_loss_term_cost(LOSS)
    var block_steps = mlp_lb_block(max(max(d.i5, d.i7), max(d.i9, d.i11)))
    comptime if E.IS_DEVICE:
        if not TARGET_HAS_APPLE_GPU or max(row_steps, block_steps) <= SLICE_STEPS_SOFT_F64 // max(n, 1):
            _run[D64_LB_PART, LOSS](ex, d, n, 1)
            return
    _run[D64_LB_PART, LOSS](ex, d, cells, 1)
    _run[D64_LB_PART, LOSS](ex, d, rows_end, row_steps, cells)
    _run[D64_LB_PART, LOSS](ex, d, n, block_steps, rows_end)


def _product_device(
    ex: DeviceExec, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int, b_sj: Int
) raises:
    """THE product's launch (gemm/f64_device.mojo `f64_gemm_enqueue`: linalg.matmul_fp64's kernel) on the executor's
    queue: every word is the executor's own memory, viewed where it lies as 64-bit words."""
    var ctx = ex.ctx.copy()
    var product = device_view[DType.uint64](ctx, Int(c), m * n)
    var left = device_view[DType.uint64](ctx, Int(a), m * k)
    var right = device_view[DType.uint64](ctx, Int(b), k * n)
    f64_gemm_enqueue(ctx, product, left, right, m, n, k, a_si, a_sp, b_sp, b_sj)


def _product[E: Exec](
    mut ex: E, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int, b_sj: Int
) raises:
    """One binary64 product on this executor's column: C[i, j] = the chain over p of A[i * a_si + p * a_sp] *
    B[p * b_sp + j * b_sj] (gemm/f64_cells.mojo `f64_cell`), the strides the float32 launch of the same product passes.
    Three distinct blocks."""
    comptime if E.IS_DEVICE:
        _product_device(rebind[DeviceExec](ex), c, a, b, m, n, k, a_si, a_sp, b_sp, b_sj)
    else:
        f64_gemm_host_strides(Int(c), Int(a), Int(b), m, n, k, a_si, a_sp, b_sp, b_sj)


def _slots(a: Args) -> DArgs:
    """The loop's argument slots as a binary64 operation's (the first six pointers, the twelve integers; the float32
    scalars are not carried: this form's are its own float64 words)."""
    var d = DArgs()
    d.p0 = d64_ptr(Int(a.p0))
    d.p1 = d64_ptr(Int(a.p1))
    d.p2 = d64_ptr(Int(a.p2))
    d.p3 = d64_ptr(Int(a.p3))
    d.p4 = d64_ptr(Int(a.p4))
    d.p5 = d64_ptr(Int(a.p5))
    d.i0 = a.i0
    d.i1 = a.i1
    d.i2 = a.i2
    d.i3 = a.i3
    d.i4 = a.i4
    d.i5 = a.i5
    d.i6 = a.i6
    d.i7 = a.i7
    d.i8 = a.i8
    d.i9 = a.i9
    d.i10 = a.i10
    d.i11 = a.i11
    return d


struct MLPStepF64(MLPStep, Movable, Defaultable):
    """The binary64 form of a multi-layer perceptron's step (module note). One value a fit or a predict; its buffers
    are the executor's."""
    comptime WIDE: Bool = True
    comptime WORDS: Int = _WORDS

    #: the fit's hyperparameters and rates, binary64 words (`wide_reals`; a predict reads none)
    var rate_init: D64
    var rate: D64
    var beta_1: D64
    var beta_2: D64
    var epsilon: D64
    var momentum: D64
    var alpha: D64
    #: the L2 factor of `train_backward`: alpha, or 0 in a weighted fit, whose L2 term follows the backward
    var penalty: D64
    #: the L-BFGS state's host half (`wide_lbfgs_*`; empty for every other fit): the block partials and the scalars on
    #: the executor, the words read home, 1 / s . y of each ring slot, the newest pair's s . y / y . y, the pairs held,
    #: the ring's next slot, the iterate's loss and the slope along its direction
    var qn_parts: FP
    var qn_words: FP
    var qn_home: List[Float64]
    var qn_rho: List[Float64]
    var qn_gamma: Float64
    var qn_count: Int
    var qn_head: Int
    var qn_loss: Float64
    var qn_slope: Float64
    #: the running powers of beta_1 and beta_2 (Adam's bias corrections), advanced once a batch
    var power_1: D64
    var power_2: D64
    #: the batch rows the size check has passed (0: none yet)
    var rows: Int
    #: the batch rows the hidden gradients' buffers hold (0: none taken yet, as in every predict)
    var gradient_rows: Int
    #: layer j below the output layer: the gradient at its pre-activation, gradient_rows x sizes[j + 1] binary64 words
    var dz: List[FP]

    def __init__(out self):
        self.rate_init = D64_ONE
        self.rate = D64_ONE
        self.beta_1 = D64_ONE
        self.beta_2 = D64_ONE
        self.epsilon = D64_ONE
        self.momentum = D64_ONE
        self.alpha = D64_ONE
        self.penalty = D64_ONE
        self.qn_parts = dummy_ptr()
        self.qn_words = dummy_ptr()
        self.qn_home = List[Float64]()
        self.qn_rho = List[Float64]()
        self.qn_gamma = 1.0
        self.qn_count = 0
        self.qn_head = 0
        self.qn_loss = 0.0
        self.qn_slope = 0.0
        self.power_1 = D64_ONE
        self.power_2 = D64_ONE
        self.rows = 0
        self.gradient_rows = 0
        self.dz = List[FP]()

    # ---- the optimizer's host scalars (trait MLPStep `wide_*`; once a fit, a batch or an epoch, never an element)

    def wide_reals(mut self, reals: List[Float64]):
        """The request's float64 words, unrounded: [learning_rate_init, beta_1, beta_2, epsilon, momentum, power_t,
        alpha, tol] (sequence/ops_impl.mojo `mlp_fit_impl_step` checked there are eight)."""
        self.rate_init = dw(reals[0])
        self.rate = dw(reals[0])
        self.beta_1 = dw(reals[1])
        self.beta_2 = dw(reals[2])
        self.epsilon = dw(reals[3])
        self.momentum = dw(reals[4])
        self.alpha = dw(reals[6])
        self.penalty = self.alpha
        self.power_1 = D64_ONE
        self.power_2 = D64_ONE

    def wide_resume(mut self, rate: Float64, power_1: Float64, power_2: Float64):
        self.rate = dw(rate)
        self.power_1 = dw(power_1)
        self.power_2 = dw(power_2)

    def wide_rate(self) -> Float64:
        return dv(self.rate)

    def wide_power(self, which: Int) -> Float64:
        return dv(self.power_1) if which == 1 else dv(self.power_2)

    def wide_invscaling(mut self, samples: Int, power_t: Float64):
        """learning_rate_init / samples^power_t (the float32 loop's statement with the rate kept as a float64)."""
        self.rate = ddiv(self.rate_init, dw(identical_pow64(Float64(samples), power_t)))

    def wide_adaptive(mut self) -> Bool:
        if dgt(self.rate, dw(1e-6)):
            self.rate = ddiv(self.rate, dw(5.0))
            return True
        return False

    # ---- the loop's launches in binary64

    def _optimize[E: Exec](mut self, mut ex: E, slots: DArgs, kind: Int, n: Int) raises:
        """The optimizer's launch of a batch: scikit-learn's Adam with the step size lr sqrt(1 - beta_2^t) / (1 -
        beta_1^t) from the running powers (advanced here, one rounded product each a batch), or its SGD."""
        var d = slots
        if kind == OPT_SK_ADAM:
            self.power_1 = dmul(self.power_1, self.beta_1)
            self.power_2 = dmul(self.power_2, self.beta_2)
            var step_size = ddiv(dmul(self.rate, dsqrt(dsub(D64_ONE, self.power_2))), dsub(D64_ONE, self.power_1))
            d.i4 = d64_bits(dv(self.beta_1))
            d.i5 = d64_bits(dv(self.beta_2))
            d.i6 = d64_bits(dv(self.epsilon))
            # what no element changes, computed here once a batch: -lr_t, 1 - beta_1, 1 - beta_2
            d.i7 = d64_bits(dv(dneg(step_size)))
            d.i8 = d64_bits(dv(dsub(D64_ONE, self.beta_1)))
            d.i9 = d64_bits(dv(dsub(D64_ONE, self.beta_2)))
            _run[D64_OPT, OPT_SK_ADAM](ex, d, n, 1)
        else:
            d.i4 = d64_bits(dv(self.rate))
            d.i5 = d64_bits(dv(self.momentum))
            _run[D64_OPT, OPT_SK_SGD](ex, d, n, 1)

    def launch_wide[E: Exec, //, OP: Int](mut self, mut ex: E, a: Args, n: Int) raises:
        """The loop's operation OP in binary64 (trait MLPStep; sequence/mlp_d64_ops.mojo THE OPERATIONS). The operation
        is a compile-time parameter; a loss or an optimizer kind the slots carry is chosen here, once a launch, so a
        kernel holds one formula."""
        var d = _slots(a)
        comptime if OP == MLP_WIDE_WIDEN:
            _run[D64_WIDEN, 0](ex, d, n, 1)
        elif OP == OP_ONE_HOT:
            _run[D64_ONE_HOT, 0](ex, d, n, 1)
        elif OP == OP_GATHER_ROWS:
            _run[D64_GATHER, 0](ex, d, n, 1)
        elif OP == OP_MLP_LB_PART:
            if a.i3 != 1:
                raise Error("RuntimeError: mojolearn core: the binary64 loss block has the rows form only")
            if a.i0 == LOSS_SQUARED:
                _loss_part[LOSS_SQUARED](ex, d, n)
            elif a.i0 == LOSS_BINARY_LOG:
                _loss_part[LOSS_BINARY_LOG](ex, d, n)
            else:
                _loss_part[LOSS_LOG](ex, d, n)
        elif OP == OP_MLP_LB_FOLD:
            if a.i11 == 3:
                # the batch loss: 0.5 alpha as this form's float64 word (an exact halving)
                d.i6 = d64_bits(dv(dmul(D64_HALF, self.alpha)))
                _run[D64_LB_FOLD, 0](ex, d, n, a.i5 + a.i3)
            elif a.i11 == 2:
                _run[D64_LB_FOLD, 0](ex, d, n, mlp_lb_block(max(a.i1, max(max(a.i6, a.i7), max(a.i8, a.i9)))))
            else:
                raise Error("RuntimeError: mojolearn core: the binary64 loss block has the rows form only")
        elif OP == OP_MLP_LB_EPOCH_PART:
            _run[D64_EPOCH_PART, 0](ex, d, n, a.i4)
        elif OP == OP_MLP_LB_EPOCH_FOLD:
            _run[D64_EPOCH_FOLD, 0](ex, d, n, a.i0)
        elif OP == OP_MLP_VAL_PART:
            # a thread reads its block's rows: each row's outputs for the hits, one output for a regressor's sums
            _run[D64_VAL_PART, 0](ex, d, n, a.i4 * (a.i1 if a.i0 == MLP_VAL_HITS else 1))
        elif OP == OP_MLP_VAL_FOLD:
            _run[D64_VAL_FOLD, 0](ex, d, n, a.i1)
        elif OP == OP_OPT:
            self._optimize(ex, d, a.i0, n)
        elif OP == OP_COPY:
            _run[D64_COPY, 0](ex, d, n, 1)
        elif OP == OP_MLP_LB_PART_POISSON:
            _loss_part[LOSS_POISSON](ex, d, n)
        elif OP == OP_MLP_LB_WEIGH:
            _run[D64_LB_WEIGH, 0](ex, d, n, 1)
        elif OP == OP_MLP_L2_OVER:
            d.i4 = d64_bits(dv(self.alpha))
            _run[D64_L2_OVER, 0](ex, d, n, 1)
        elif OP == OP_MLP_VALW_PART:
            _run[D64_VALW_PART, 0](ex, d, n, a.i4 * (a.i1 if a.i0 == MLP_VAL_HITS else 1))
        else:
            comptime assert OP == OP_PROBA2, "an operation of the multi-layer perceptron's loop with a binary64 body"
            _run[D64_PROBA2, 0](ex, d, n, 1)

    # ---- solver='lbfgs' (sequence/mlp_lbfgs.mojo has the driver, the stops and the state's layout `lbd_*`, here in
    # binary64 words). x_linear/lbfgs.mojo's `lb_direction`, `lb_accept` and `lb_pair`, statement for statement: every
    # sum a blocked fold launched over the parameters, the recursion's scalars left on the executor, the decisions taken
    # here on the seven words read home. A unit waits three times: the trial, the new pair, the new direction.

    def wide_weighted(mut self):
        self.penalty = D64_ZERO

    def _qn_dot[E: Exec](mut self, mut ex: E, a: FP, b: FP, p: Int, slot: Int) raises:
        """qn_words[slot] = a . b over the p parameters: two launches."""
        var d = DArgs()
        d.p0 = d64_ptr(Int(a))
        d.p1 = d64_ptr(Int(b))
        d.p2 = d64_ptr(Int(self.qn_parts))
        d.i0 = p
        _run[D64_LBFGS, QN_DOT_PART](ex, d, mlp_lb_blocks(p), mlp_lb_block(p))
        var f = DArgs()
        f.p0 = d64_ptr(Int(self.qn_parts))
        f.p1 = d64_ptr(Int(self._qn_at(slot)))
        f.i1 = mlp_lb_blocks(p)
        _run[D64_VAL_FOLD, 0](ex, f, 1, f.i1)

    def _qn_at(self, slot: Int) -> FP:
        return self.qn_words.unsafe_offset(slot * _WORDS)

    def _qn_read[E: Exec](mut self, mut ex: E) raises:
        """The scalars' first words into `qn_home`: one wait."""
        ex.sync()
        ex.download(FP(unsafe_from_address=Int(self.qn_home.unsafe_ptr())), self.qn_words, _QN_READ * _WORDS)

    def _qn_descend[E: Exec](mut self, mut ex: E, g: FP, d: FP, p: Int) raises:
        """d = -g, and its slope."""
        var a = DArgs()
        a.p0 = d64_ptr(Int(d))
        a.p1 = d64_ptr(Int(g))
        _run[D64_LBFGS, QN_NEGATE](ex, a, p, 1)
        self._qn_dot(ex, g, d, p, _QN_SLOPE)
        self._qn_read(ex)

    def _qn_direction[E: Exec](mut self, mut ex: E, lw: FP, p: Int, o: Int, tol: Float64) raises -> Bool:
        """`lb_direction` at parity o: True when the fit ends there."""
        var g = lw.unsafe_offset(lbd_g(p, o) * _WORDS)
        var d = lw.unsafe_offset(lbd_dr(p, o) * _WORDS)
        var m = DArgs()
        m.p0 = d64_ptr(Int(g))
        m.p2 = d64_ptr(Int(self.qn_parts))
        m.i0 = p
        _run[D64_LBFGS, QN_MAX_PART](ex, m, mlp_lb_blocks(p), mlp_lb_block(p))
        var mf = DArgs()
        mf.p0 = d64_ptr(Int(self.qn_parts))
        mf.p1 = d64_ptr(Int(self._qn_at(_QN_GMAX)))
        mf.i1 = mlp_lb_blocks(p)
        _run[D64_LBFGS, QN_MAX_FOLD](ex, mf, 1, mf.i1)
        if self.qn_count == 0:
            self._qn_dot(ex, g, g, p, _QN_GG)
            var a = DArgs()
            a.p0 = d64_ptr(Int(d))
            a.p1 = d64_ptr(Int(g))
            a.p2 = d64_ptr(Int(self._qn_at(_QN_GG)))
            _run[D64_LBFGS, QN_FIRST](ex, a, p, 1)
        else:
            var c = DArgs()
            c.p0 = d64_ptr(Int(g))
            c.p1 = d64_ptr(Int(d))
            _run[D64_COPY, 0](ex, c, p, 1)
            for kk in range(self.qn_count):  # driver-loop: over the history's pairs, the newest first
                var k = (self.qn_head - 1 - kk + 2 * LBFGS_M) % LBFGS_M
                self._qn_dot(ex, lw.unsafe_offset((lbd_s(p) + k * p) * _WORDS), d, p, _QN_ALPHA + k)
                var a = DArgs()
                a.p0 = d64_ptr(Int(d))
                a.p1 = d64_ptr(Int(lw.unsafe_offset((lbd_y(p) + k * p) * _WORDS)))
                a.p2 = d64_ptr(Int(self._qn_at(_QN_ALPHA + k)))
                a.i4 = d64_bits(self.qn_rho[k])
                _run[D64_LBFGS, QN_BACK](ex, a, p, 1)
            var s = DArgs()
            s.p0 = d64_ptr(Int(d))
            s.i4 = d64_bits(self.qn_gamma)
            _run[D64_LBFGS, QN_SCALE](ex, s, p, 1)
            for kk in range(self.qn_count):  # driver-loop: over the history's pairs, the oldest first
                var k = (self.qn_head - self.qn_count + kk + 2 * LBFGS_M) % LBFGS_M
                self._qn_dot(ex, lw.unsafe_offset((lbd_y(p) + k * p) * _WORDS), d, p, _QN_BETA + k)
                var a = DArgs()
                a.p0 = d64_ptr(Int(d))
                a.p1 = d64_ptr(Int(lw.unsafe_offset((lbd_s(p) + k * p) * _WORDS)))
                a.p2 = d64_ptr(Int(self._qn_at(_QN_ALPHA + k)))
                a.p3 = d64_ptr(Int(self._qn_at(_QN_BETA + k)))
                a.i4 = d64_bits(self.qn_rho[k])
                _run[D64_LBFGS, QN_FORTH](ex, a, p, 1)
            var n = DArgs()
            n.p0 = d64_ptr(Int(d))
            n.p1 = d64_ptr(Int(d))
            _run[D64_LBFGS, QN_NEGATE](ex, n, p, 1)
        self._qn_dot(ex, g, d, p, _QN_SLOPE)
        self._qn_read(ex)
        if self.qn_home[_QN_GMAX] <= tol:
            return True
        if not (self.qn_home[_QN_SLOPE] < 0.0):
            # not a direction of descent: the history is dropped for the plain gradient
            self.qn_count = 0
            self.qn_head = 0
            self._qn_descend(ex, g, d, p)
            if not (self.qn_home[_QN_SLOPE] < 0.0):
                return True
        self.qn_slope = self.qn_home[_QN_SLOPE]
        return False

    def _qn_loss_at[E: Exec](self, mut ex: E, loss_at: FP) raises -> Float64:
        """The loss word of an evaluation, after a wait."""
        var word = List[Float64](length=1, fill=0.0)
        ex.download(FP(unsafe_from_address=Int(word.unsafe_ptr())), loss_at, _WORDS)
        return word[0]

    def wide_lbfgs_start[E: Exec](mut self, mut ex: E, lw: FP, p: Int, loss_at: FP, tol: Float64) raises -> LbfgsMove:
        self.qn_parts = ex.alloc(mlp_lb_blocks(p) * _WORDS)
        self.qn_words = ex.alloc(_QN_COUNT * _WORDS)
        self.qn_home = List[Float64](length=_QN_READ, fill=0.0)
        self.qn_rho = List[Float64](length=LBFGS_M, fill=0.0)
        self.qn_count = 0
        self.qn_head = 0
        var stop = self._qn_direction(ex, lw, p, 0, tol)
        self.qn_loss = self._qn_loss_at(ex, loss_at)
        return LbfgsMove(True, stop, self.qn_loss)

    def wide_lbfgs_trial[E: Exec](mut self, mut ex: E, lw: FP, p: Int, c: Int, step_size: Float64) raises:
        var a = DArgs()
        a.p0 = d64_ptr(Int(lw.unsafe_offset(lbd_th(p, 1 - c) * _WORDS)))
        a.p1 = d64_ptr(Int(lw.unsafe_offset(lbd_th(p, c) * _WORDS)))
        a.p2 = d64_ptr(Int(lw.unsafe_offset(lbd_dr(p, c) * _WORDS)))
        a.i4 = d64_bits(step_size)
        _run[D64_LBFGS, QN_MOVE](ex, a, p, 1)

    def wide_lbfgs_step[E: Exec](
        mut self, mut ex: E, lw: FP, p: Int, c: Int, loss_at: FP, step_size: Float64, tol: Float64,
    ) raises -> LbfgsMove:
        var o = 1 - c
        var g_new = lw.unsafe_offset(lbd_g(p, o) * _WORDS)
        self._qn_dot(ex, g_new, lw.unsafe_offset(lbd_dr(p, c) * _WORDS), p, _QN_DG)
        self._qn_read(ex)
        var loss = self._qn_loss_at(ex, loss_at)
        # `lb_accept`: Armijo, or inside the objective's own noise the strong Wolfe curvature test (a NaN is neither)
        var before = self.qn_loss
        var accepted = loss <= before + dv(dmul(dmul(dw(_QN_ARMIJO), dw(step_size)), dw(self.qn_slope)))
        if not accepted and loss <= before + (dv(dmul(dw(_QN_NOISE), dw(abs(before)))) + 1e-300):
            accepted = abs(self.qn_home[_QN_DG]) <= dv(dmul(dw(_QN_CURVATURE), dw(abs(self.qn_slope))))
        if not accepted:
            return LbfgsMove(False, False, loss)
        # `lb_pair`: s and y into the ring's next slot, kept when s . y is positive enough
        var k = self.qn_head
        var s_k = lw.unsafe_offset((lbd_s(p) + k * p) * _WORDS)
        var y_k = lw.unsafe_offset((lbd_y(p) + k * p) * _WORDS)
        var a = DArgs()
        a.p0 = d64_ptr(Int(s_k))
        a.p1 = d64_ptr(Int(lw.unsafe_offset(lbd_th(p, o) * _WORDS)))
        a.p2 = d64_ptr(Int(lw.unsafe_offset(lbd_th(p, c) * _WORDS)))
        _run[D64_LBFGS, QN_DIFF](ex, a, p, 1)
        var b = DArgs()
        b.p0 = d64_ptr(Int(y_k))
        b.p1 = d64_ptr(Int(g_new))
        b.p2 = d64_ptr(Int(lw.unsafe_offset(lbd_g(p, c) * _WORDS)))
        _run[D64_LBFGS, QN_DIFF](ex, b, p, 1)
        self._qn_dot(ex, s_k, y_k, p, _QN_SY)
        self._qn_dot(ex, s_k, s_k, p, _QN_SS)
        self._qn_dot(ex, y_k, y_k, p, _QN_YY)
        self._qn_read(ex)
        var sy = dw(self.qn_home[_QN_SY])
        var yy = dw(self.qn_home[_QN_YY])
        var least = dmul(dw(_QN_PAIR), dsqrt(dmul(dw(self.qn_home[_QN_SS]), yy)))
        if dgt(sy, least) and dgt(sy, D64_ZERO):
            self.qn_rho[k] = dv(ddiv(D64_ONE, sy))
            self.qn_head = (k + 1) % LBFGS_M
            self.qn_count = min(self.qn_count + 1, LBFGS_M)
        elif self.qn_count == LBFGS_M:
            self.qn_count = LBFGS_M - 1  # the slot held the oldest pair
        if self.qn_count > 0:
            # the scale s . y / y . y of the newest pair HELD (a skipped pair leaves the one before it)
            if self.qn_head != k:
                self.qn_gamma = dv(ddiv(sy, yy))
        self.qn_loss = loss
        var stop = self._qn_direction(ex, lw, p, o, tol)
        return LbfgsMove(True, stop, loss)

    # ---- the three products of a layer and their followers

    def _admit(mut self, net: MLPNet, P: FP, acts: List[FP], B: Int) raises:
        """A batch of up to B rows: once a fit at its batch size, again only for a larger held-out chunk; once a
        predict. A block past a product kernel's count, or one that starts between two 64-bit words (module note), is
        refused here, before any launch."""
        if B <= self.rows:
            return
        for j in range(net.n_layers()):  # driver-loop: over layers
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            if B > F64_MAX_COUNT // fi or B > F64_MAX_COUNT // fo or fi > F64_MAX_COUNT // fo:
                raise Error("ValueError: mojolearn: operand_format='float64' multiplies a layer's weights, a batch's "
                    + "activations and a batch's gradients as whole arrays of at most 2^30 elements each; layer "
                    + String(j) + " has " + String(fi) + " inputs and " + String(fo) + " outputs at " + String(B)
                    + " rows a batch. Use a smaller batch_size (solver='lbfgs' takes every row as one batch)")
        var starts = Int(P)
        for j in range(len(acts)):  # driver-loop: over layers
            starts |= Int(acts[j])
        if starts & 7 != 0:
            raise Error("RuntimeError: mojolearn core: operand_format='float64' reads 64-bit words, and a block of this "
                + "executor does not start at a multiple of 8 bytes")
        self.rows = B

    def _take_gradients[E: Exec](mut self, mut ex: E, net: MLPNet, B: Int) raises:
        """The hidden layers' gradient buffers for batches of up to B rows: once a fit, at its first batch (every
        later one has as many rows or fewer)."""
        if B <= self.gradient_rows:
            return
        for j in range(len(self.dz)):  # driver-loop: over layers below the output layer
            ex.free(self.dz[j])
        self.dz.clear()
        for j in range(net.n_layers() - 1):  # driver-loop: over layers below the output layer
            self.dz.append(ex.alloc(B * net.sizes[j + 1] * _WORDS))
        self.gradient_rows = B

    def _bias_act[E: Exec](mut self, mut ex: E, slots: DArgs, n: Int, act: Int) raises:
        """The forward's follower, act(Z + b) in place, the activation chosen once a launch."""
        if act == ACT_LOGISTIC:
            _run[D64_FOLLOW, _BIAS_LOGISTIC](ex, slots, n, 1)
        elif act == ACT_TANH:
            _run[D64_FOLLOW, _BIAS_TANH](ex, slots, n, 1)
        elif act == ACT_RELU:
            _run[D64_FOLLOW, _BIAS_RELU](ex, slots, n, 1)
        else:
            _run[D64_FOLLOW, _BIAS](ex, slots, n, 1)

    def forward[E: Exec](mut self, mut ex: E, net: MLPNet, P: FP, acts: List[FP], B: Int) raises:
        """acts[0] holds the rows [B, D] as binary64 words; acts[j + 1] <- act(A_j . W_j + b_j) (module note, THE
        LAYER)."""
        self._admit(net, P, acts, B)
        var L = net.n_layers()
        for j in range(L):  # driver-loop: over layers
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            var act = net.out_act if j == L - 1 else net.act
            _product(ex, acts[j + 1], acts[j], P.unsafe_offset(net.w_off(j) * _WORDS), B, fo, fi, fi, 1, fo, 1)
            var f = DArgs()
            f.p0 = d64_ptr(Int(acts[j + 1]))
            f.p1 = d64_ptr(Int(P.unsafe_offset(net.b_off(j) * _WORDS)))
            f.i1 = fo
            # (the codes from ACT_SOFTMAX up are an output's own launch: softmax, and the Poisson loss's exponential)
            self._bias_act(ex, f, B * fo, ACT_IDENTITY if act >= ACT_SOFTMAX else act)
            if act == ACT_EXP:
                var e = DArgs()
                e.p0 = d64_ptr(Int(acts[j + 1]))
                _run[D64_EXP, 0](ex, e, B * fo, 1)
            elif act == ACT_SOFTMAX:
                # in place, a thread a row
                var s = DArgs()
                s.p0 = d64_ptr(Int(acts[j + 1]))
                s.p1 = d64_ptr(Int(acts[j + 1]))
                s.i1 = fo
                _run[D64_SOFTMAX, 0](ex, s, B, fo)

    def train_forward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, P: FP, Gr: FP, acts: List[FP], B: Int, alpha: Float32,
    ) raises -> Tensor:
        """A training batch's forward: `forward`. Nothing is recorded on the tape (the backward below is the hand
        chain of the same launches); the answer names no node. `alpha` (float32) is not read: this form's is its own
        float64 word."""
        self.forward(ex, net, P, acts, B)
        return Tensor(0, 0, -1)

    def train_backward[E: Exec](
        mut self, mut tape: Tape, mut ex: E, net: MLPNet, logits: Tensor, delta: FP, P: FP, Gr: FP, acts: List[FP],
        B: Int, alpha: Float32,
    ) raises:
        """A training batch's backward from `delta` [B, O], the loss's gradient at the output layer's pre-activation,
        the output layer first (module note, THE LAYER): every parameter's gradient into its slot of Gr."""
        self._take_gradients(ex, net, B)
        var L = net.n_layers()
        var j = L - 1
        while j >= 0:  # driver-loop: over layers, the output layer first
            var fi = net.sizes[j]
            var fo = net.sizes[j + 1]
            var weights = P.unsafe_offset(net.w_off(j) * _WORDS)
            var g = delta
            if j < L - 1:  # an if, never a pointer ternary
                g = self.dz[j]
            # dW = (A^T . G + alpha W) / B: the activations read transposed through their strides
            var into = Gr.unsafe_offset(net.w_off(j) * _WORDS)
            _product(ex, into, acts[j], g, fi, fo, B, 1, fi, fo, 1)
            var w = DArgs()
            w.p0 = d64_ptr(Int(into))
            w.p1 = d64_ptr(Int(weights))
            w.i4 = d64_bits(dv(self.penalty))
            w.i5 = B
            _run[D64_FOLLOW, _L2GRAD](ex, w, fi * fo, 1)
            # db = the column mean of G
            var c = DArgs()
            c.p0 = d64_ptr(Int(g))
            c.p1 = d64_ptr(Int(Gr.unsafe_offset(net.b_off(j) * _WORDS)))
            c.i0 = B
            c.i2 = fo
            _run[D64_COLSUM_DIV, 0](ex, c, fo, B)
            if j > 0:
                # the gradient at the layer below's pre-activation: (G . W^T) act'(A_j), the weights read transposed
                _product(ex, self.dz[j - 1], g, weights, B, fi, fo, fo, 1, 1, fo)
                if net.act != ACT_IDENTITY:
                    var x = DArgs()
                    x.p0 = d64_ptr(Int(self.dz[j - 1]))
                    x.p1 = d64_ptr(Int(acts[j]))
                    if net.act == ACT_LOGISTIC:
                        _run[D64_FOLLOW, _BWD_LOGISTIC](ex, x, B * fi, 1)
                    elif net.act == ACT_TANH:
                        _run[D64_FOLLOW, _BWD_TANH](ex, x, B * fi, 1)
                    else:
                        _run[D64_FOLLOW, _BWD_RELU](ex, x, B * fi, 1)
            j -= 1
