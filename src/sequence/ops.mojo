# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEQUENCE LANE'S OPERATIONS: one scalar body per output element, the
same source compiled into a GPU kernel (`sequence/exec_device.mojo`, one
thread per element) and into a host loop (`sequence/exec.mojo::HostExec`,
ascending element order). Nothing here knows which one runs it.

IDENTICAL by construction (IDENTITY_PATHS.md "The rule"):
  * every reduction is ONE thread's ascending loop (GEMM over k, column sums
    over rows, the loss over its elements); no atomics, no tree whose shape
    depends on the launch;
  * every product is `identical_mul`, every product-plus-sum is
    `identical_mul_add` (the contraction pin), every quotient
    `identical_div`, every transcendental the `identical_*` seam;
  * every value written is passed through `ftz` (the denormal pin), and every
    operand read from a caller's buffer too;
  * no computed NaN reaches an output: the softmax subtracts the row max, the
    log reads a sum >= 1.
"""
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    identical_div,
    identical_exp,
    identical_log,
    identical_mul,
    identical_mul_add,
    identical_sigmoid,
    identical_sqrt,
    identical_tanh,
)

from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from std.math import fma as _std_fma
from std.memory import bitcast
from core.lse_line import lse_line_max, lse_line_park_sum, lse_softmax_from_max
from core.nan_canon import nan_canon_value_f32  # lane w703d: a parameter that became NaN is stored as the one NaN word
# lane w605a: torch.optim.SGD / Adam / AdamW's one element body (op_opt and the standalone optimizers' oracle)
from sequence.opt_torch_body import torch_sgd_element, torch_adam_element

# TOMBSTONE: MOJOLEARN_NN42_INPUT_BIAS_FUSED (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at c906dcaf57.
# Restore: git apply experiments/removed/MOJOLEARN_NN42_INPUT_BIAS_FUSED.patch
# (Sweep 2026-11-15: NN42_INPUT_BIAS_FUSED = False removed; autograd/rules_recurrent.mojo keeps the bias in GX.)

from core.f32_pointer import FP
from training.maximize import maximize_negate  # lane w661 (task O): op_opt_neg's sign flip (a std-only leaf)
from training.amsgrad_scalars import amsgrad_update  # lane w1065: amsgrad's one element update
# THE fast dispatch (lane fast-neural, 2026-12-02): where the build does not promise identical bits,
# gemm_dot, sigm and tanh_ return their sequence/ops_fast.mojo bodies; the identical bodies below are unchanged.
# sequence/ops_fast.mojo is fast-only: each of the three imports its body inside its `comptime if FAST_BUILD` branch.
from checks.mode_policy import FAST_BUILD

#: lane/apple-fast-tier (2026-10-02). Under FAST `identical_mul_add` is the
#: unfused `a * b + c` (two roundings, two instructions); the board's theta
#: row ran FAST 1,747 ms against IDENTICAL's 388 on taxi-hourly, one thread
#: per series on fma chains, so the fused `fma` is the A/B arm:
#: every sequence `fma3` is one fused multiply-add under FAST on Apple.
#: Default since the M3 A/B (lane/apple-fast-tier 78d5b99d1, theta
#: taxi-hourly, n=1): with MOJOLEARN_SEQ_THETA_REG, 1,769 -> 220 ms,
#: forecast_rmse 49.28 -> 49.02. It reaches every x_sequence lane that calls
#: `fma3` (theta, nm, ets, ets_team, croston, garch, stl, prophet, vecar,
#: mlp, moe, layernorm, adafactor, coop, fit_team), FAST + Apple only.
#: The old -D MOJOLEARN_SEQ_FAST_FMA=1 is harmless. IDENTICAL keeps its
#: pinned contraction.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_FMA_OFF (old path; EXP:542 KEPT on the M3 only, no NVIDIA/AMD A/B: FAST is Apple only) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 2f67dc66d0.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_FMA_OFF.patch
comptime SEQ_FAST_FMA = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU

#: The CPU identity gate's negative control (-D MOJOLEARN_HOST_SABOTAGE=1,
#: host binding only): the GEMM reduction runs k DESCENDING, so every trained
#: model this binary returns differs from the device's.
comptime SEQUENCE_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()
#: nr-small D9 (2026-10-04): softmax / cross-entropy rows compute each exp
#: once and park it in the output row (the same flushed word the second exp
#: produced, so the same bits on every column and the host).
# TOMBSTONE: MOJOLEARN_IDN_SEQ_SOFTMAX_ONE_EXP_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 38b93382d0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_SOFTMAX_ONE_EXP_OFF.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path umbrella; EXP:2438 DELETED) read deleted here 2026-11-15 by lane/expdel2-29-neural; code recoverable at 38b93382d0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-29-neural.patch

#: Apple FAST switches of lane/apple-fast-tsa2. Default ON for FAST + Apple
#: since the M3 A/B (n=1, quality same; STL taxi-hourly 359.0 -> 7.0 ms,
#: VAR 7.6 -> 5.0 ms); the `_OFF` rollbacks are deleted; the old
#: `-D MOJOLEARN_TSA2_VAR` / `-D MOJOLEARN_TSA2_STL` are now harmless.
#: IDENTICAL compiles the code above and below unchanged.
#: TSA2_VAR: VAR's fit queues every launch behind one upload
#: and ends on one wait (providers/python/sequence_pyapi.mojo::var_fit_py); the residual
#: and sigma_u products fuse their epilogues (sequence/vecar.mojo).
#: TSA2_STL: STL's LOESS passes as one thread per output
#: point over every series (sequence/stl_grid.mojo), the inner iterations
#: queued, one wait per fit (providers/python/sequence_pyapi.mojo::stl_py).
comptime _TSA2_FAST_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
# TOMBSTONE: MOJOLEARN_TSA2_VAR_OFF (old path; promoted on the M3 only, FAST is Apple only so no NVIDIA/AMD A/B is owed) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at b23d7039b8.
# Restore: git apply experiments/removed/MOJOLEARN_TSA2_VAR_OFF.patch
comptime TSA2_VAR = _TSA2_FAST_APPLE
# TOMBSTONE: MOJOLEARN_TSA2_STL_OFF (old path; promoted on the M3 only, FAST is Apple only so no NVIDIA/AMD A/B is owed) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at eb3180868d.
# Restore: git apply experiments/removed/MOJOLEARN_TSA2_STL_OFF.patch
comptime TSA2_STL = _TSA2_FAST_APPLE
# TOMBSTONE: MOJOLEARN_SEQ_FAST_VAR_SPEC (DROPPED-noise) deleted 2026-10-03 by dfbdc7943; code recoverable at dfbdc7943^.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_VAR_SPEC.patch; record in docs/TOMBSTONES.md.
#: lane/apple-fast-gap-tsa (docs/apple-fast/notes/gap-tsa.md@d1c4050591), on the
#: TSA2_VAR fit, FAST + Apple only.
#: SEQ_FAST_VAR_ONECOPY: params, resid, sigma_u and the status word lie in
#: one span of the workspace, so one device-to-host copy replaces four.
#: Default since the M3 A/B (n=1, quality identical; var taxi-hourly
#: 5.9 -> 5.1 ms, synthetic 6.2 -> 5.0 ms); the old
#: -D MOJOLEARN_SEQ_FAST_VAR_ONECOPY is harmless.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_VAR_ONECOPY_OFF (old path; EXP:558 DROPPED-noise record, the one copy is the kept path) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at c860d9566d.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_VAR_ONECOPY_OFF.patch
comptime SEQ_FAST_VAR_ONECOPY = TSA2_VAR
#: MOJOLEARN_SEQ_FAST_VAR_COOP (FAST + Apple default, rollback _OFF): VAR's
#: R-long one-thread folds (providers/python/sequence_pyapi.mojo `_var_fit_queued`: the
#: column scale's two passes over R rows, Z^T Z and Z^T Ys, the sigma_u
#: product) ran one thread per cell, each a ~R-step chain of strided loads
#: (R = n_obs - p) that waits on memory at every step, a few dozen to a
#: thousand threads on the whole GPU. Under this switch they run one
#: simdgroup per cell (sequence/coop.mojo): coalesced loads, the same fma
#: chain (coop_dot) or the same maximum, so the same words. The VAR GEMMs ask
#: for it with Args.i11 = 1 (op_gemm reads i0..i8 only); no other GEMM moves.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-05,
#: rab13-varcoop): var synthetic 4.96 -> 2.73 ms, taxi-hourly 5.01 -> 3.55 ms,
#: forecast_rmse identical. KEEP: the FAST + Apple default, so it holds
#: wherever TSA2_VAR does.
# TOMBSTONE: MOJOLEARN_SEQ_FAST_VAR_COOP_OFF (superseded: SEQ_FAST_VAR_COOP KEEP, M3 rab13-varcoop var synthetic
# 4.96 -> 2.73 ms, taxi-hourly 5.01 -> 3.55 ms, forecast_rmse identical) deleted 2026-11-15 by lane/expdel-04-neural;
# code recoverable at 72b582962f.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_FAST_VAR_COOP_OFF.patch
comptime SEQ_FAST_VAR_COOP = TSA2_VAR

# ------------------------------------------------------------------ op codes
comptime OP_GEMM = 1
comptime OP_BIAS = 2
comptime OP_COLSUM = 3
comptime OP_CELL_FWD = 4
comptime OP_CELL_BWD = 5
comptime OP_GATHER_SEQ = 6
comptime OP_GATHER_ROWS = 7
comptime OP_MSE = 8
comptime OP_CE = 9
comptime OP_SUM = 10
comptime OP_OPT = 11
#: lane w661 (task O, item 1): op_opt with the gradient negated in the register (torch's `maximize=True`: `grad =
#: -grads[i]`, the first statement of every per-tensor body), the compile-time variant op_opt_with[True]; the sequence
#: optimizers' step chooses it ONCE, at construction (sequence/opt_entry_abi.mojo SO_STEP_MAXIMIZE), so OP_OPT's own
#: code is unchanged and a minimizing step pays nothing. 89 was free in this family.
comptime OP_OPT_NEG = 89
comptime OP_FILL = 12
comptime OP_COPY = 13
comptime OP_SEQ_OUT = 14
comptime OP_SOFTMAX = 15
comptime OP_STL = 16
#: the seasonal strength of a decomposition OP_STL wrote (sequence/stl.mojo `op_stl_strength`); no family's range holds it
comptime OP_STL_STRENGTH = 7840
comptime OP_VAR_DESIGN = 17
comptime OP_COLSCALE = 18
comptime OP_CHOLSOLVE = 19
comptime OP_ROWSCALE = 20
comptime OP_VAR_FORECAST = 21
comptime OP_SUB = 22
comptime OP_SCALE = 23
comptime OP_ACT = 24
comptime OP_ACT_BWD = 25
comptime OP_MLP_ROWLOSS = 26
comptime OP_SUMSQ = 27
comptime OP_MLP_BLOSS = 28
comptime OP_L2GRAD = 29
comptime OP_DIVS = 30
comptime OP_AF_ALPHA = 31
comptime OP_AF_ROW = 32
comptime OP_AF_COL = 33
comptime OP_AF_RMEAN = 34
comptime OP_AF_UPDATE_MAT = 35
comptime OP_AF_VEC = 36
comptime OP_AF_DENOM = 37
comptime OP_AF_APPLY = 38
comptime OP_SEG_SUMSQ = 39
comptime OP_LAMB_UPD = 40
comptime OP_LAMB_RATIO = 41
comptime OP_LN_FWD = 43
comptime OP_LN_BWD_X = 44
comptime OP_LN_BWD_W = 45
comptime OP_THETA = 46
comptime OP_CROSTON = 47
comptime OP_ETS = 48
comptime OP_GARCH = 49
comptime OP_PROPHET_FEATURES = 50
comptime OP_PROPHET_FIT = 51
comptime OP_PROPHET_PREDICT = 52
comptime OP_MOE_ROUTE = 53
comptime OP_MOE_HIDDEN = 54
comptime OP_MOE_OUT = 55
comptime OP_ETS_LIK = 56
comptime OP_ETS_INIT = 57
comptime OP_CELL_FWD_H = 58
comptime OP_CELL_BWD_H = 59
#: op_cell_bwd_h with the sequence-length mask (lane seq-blocks-3): one launch a backward step with lengths
comptime OP_CELL_BWD_H_MASK = 88
comptime OP_GEMM_EPI = 60
comptime OP_COLSUM_DIV = 61
comptime OP_GEMM_EPI_TAIL = 62
comptime OP_CHUNK_SUMSQ = 63
comptime OP_GEMM_SPLITK = 64
comptime OP_PROPHET_FG_PART = 65
comptime OP_PROPHET_FG_SUM = 66
comptime OP_AF_BLK_SUMSQ = 67
# LAMB's multi-tensor ops (lane gap-optimizers): one launch over every
# tensor, the per-tensor norms in the blocked order (sequence/adafactor.mojo)
comptime OP_LAMB_BLK = 68
comptime OP_LAMB_SEGFOLD = 69
comptime OP_LAMB_CLIP = 70
comptime OP_LAMB_TRUST = 71
comptime OP_LAMB_APPLY_ALL = 72
#: lane/apple-fast-tsa2 (reached only under TSA2_VAR / TSA2_STL)
comptime OP_VAR_RESID = 73
comptime OP_VAR_SIGMA = 74
comptime OP_STL_SEAS = 75
comptime OP_STL_MA = 76
comptime OP_STL_LOESS = 77
comptime OP_STL_DESEAS = 78
comptime OP_STL_FINISH = 79
#: cpu2-l11-neural (2026-10-04): MLPClassifier's target and binary
#: probability layouts on the executor, not in host NumPy.
comptime OP_ONE_HOT = 80
comptime OP_PROBA2 = 81
#: lane n5-prophet-adaboost-loops (2026-11-09): FAST Prophet's long-series
#: L-BFGS on the device (sequence/prophet.mojo op_prophet_lb_*), every series
#: of the batch at once; the driver reads one word per chunk of evaluations.
comptime OP_PROPHET_LB_YMAX = 82
comptime OP_PROPHET_LB_INIT = 83
comptime OP_PROPHET_LB_YDIV = 84
comptime OP_PROPHET_LB_STEP = 85
comptime OP_PROPHET_LB_ACTIVE = 86
comptime OP_PROPHET_LB_OUT = 87
# nr-small (2026-10-04), sequence/mlp.mojo: the MLP fit's blocked L2 and
# batch-loss folds, the device epoch order and the device epoch loss
comptime OP_AF_STACK = 94  # lane w1047: Adafactor's tensors of more than two dimensions (sequence/adafactor.mojo)
comptime OP_MLP_L2PART = 90
comptime OP_MLP_L2FOLD = 91
comptime OP_MLP_ROWPART = 92
comptime OP_MLP_PERM = 93
# (Sweep 2026-11-15: OP_MLP_EPOCH_LOSS (94) removed: no caller emits it since lane/expdel2-29-neural.)
# lane ag-pass3-lossblock (2026-10-19), sequence/mlp.mojo MLP_LOSSBLOCK: the
# MLP fit's per-batch loss block (seed, row-loss and L2 block partials in one
# launch, one fold) and the blocked epoch loss; a range of its own (1600..),
# registered in sequence/dispatch.mojo.
comptime OP_MLP_LB_PART = 1600
comptime OP_MLP_LB_FOLD = 1601
comptime OP_MLP_LB_EPOCH_PART = 1602
comptime OP_MLP_LB_EPOCH_FOLD = 1603
#: lane m1-followups-misc: the small MLP program's device non-finite refusal
#: (autograd/small_mlp_program.mojo): p1[i0] = 1 when p0[t] is NaN or infinite.
comptime OP_MLP_NONFINITE = 1604
#: lane w698 (sequence/mlp.mojo): the MLP fit's early-stopping score, launched by an early_stopping fit only: the
#: held-out rows' block partials (hits, squared residuals, the targets' sums) and their fold
comptime OP_MLP_VAL_PART = 1605
comptime OP_MLP_VAL_FOLD = 1606
#: lane w987 (sequence/mlp.mojo): the MLP fit with a Poisson loss or sample weights, launched by such a fit only: the
#: loss block's first launch for the Poisson loss, the batch's weights applied to the block, the L2 term over the
#: weights' sum, and the weighted held-out sums
comptime OP_MLP_LB_PART_POISSON = 1607
comptime OP_MLP_LB_WEIGH = 1608
comptime OP_MLP_L2_OVER = 1609
comptime OP_MLP_VALW_PART = 1610
#: one row block of the full batch's gradient added to the sum (solver='lbfgs' over more rows than one block)
comptime OP_MLP_ROWS_ADD = 1611
comptime OP_MLP_LB_FIRST = OP_MLP_LB_PART
comptime OP_MLP_LB_LAST = OP_MLP_ROWS_ADD
#: lane cpu4-python: p0[t] = t (float32, exact below 2^24): the unshuffled
#: epoch order of the RNN fit, built on the executor.
comptime OP_SEQ_IOTA = 95
#: lane cpu4-python: ProphetForecaster's scaled time and seasonal phases on the
#: executor (soft binary64, `sequence/prophet.mojo` op_prophet_prep).
comptime OP_PROPHET_PREP = 96
#: lane ne1-a-decomp-tsa (N031): op_theta's forecast-only tail from its own
#: fitted info row (sequence/theta.mojo op_theta_forecast).
comptime OP_THETA_FORECAST = 99
#: lane w705b: ETS's forecast from its fit's kept final states, no estimation (sequence/ets.mojo op_ets_forecast).
comptime OP_ETS_FORECAST = 100
#: TOMBSTONE (lane/postmerge-act-5, 2026-10-09: -D MOJOLEARN_IDN_AF_VEC_FUSED (Adafactor fused vector step)): OP_AF_VFUSE = 97 and OP_AF_VFIN = 98
#: was NOISE: NV 13.671 -> 13.738 ms (1.00x, nv2 v1010/v1012), AMD 8.620 -> 8.186 ms (0.95x, a1141/a1143), avg 0.98x, digest aa99a3dc unchanged. Deleted; codes 97/98 stay unused; recoverable at main 0a7b206f1.

# ------------------------------------------------------------------ cells
comptime CELL_RNN_TANH = 0
comptime CELL_RNN_RELU = 1
comptime CELL_LSTM = 2
comptime CELL_GRU = 3

# ------------------------------------------------------------------ optimizers
comptime OPT_SGD = 0
comptime OPT_ADAM = 1
comptime OPT_ADAMW = 2
comptime OPT_RMSPROP = 3
comptime OPT_ADAGRAD = 4
comptime OPT_SK_ADAM = 5
comptime OPT_SK_SGD = 6
comptime OPT_LION = 7
comptime OPT_ADAMAX = 8
comptime OPT_NADAM = 9
#: lane w1065: torch's Adam / AdamW with amsgrad=True, codes of their own (10 .. 13 are autograd/nn_optim.mojo's), so no
#: other kind tests for them: Adam's words and p4 the running maximum of the second moment (torch's max_exp_avg_sq)
comptime OPT_ADAM_AMSGRAD = 14
comptime OPT_ADAMW_AMSGRAD = 15


def gates_of(cell: Int) -> Int:
    if cell == CELL_LSTM:
        return 4
    if cell == CELL_GRU:
        return 3
    return 1


def dummy_ptr() -> FP:
    """A placeholder for an unused pointer slot; never dereferenced."""
    return FP(unsafe_from_address=64)


@fieldwise_init
struct Args(ImplicitlyCopyable, Movable):
    """The argument slots every operation reads: twelve buffers, twelve
    integers, eight floats. An unused slot holds a placeholder."""

    var p0: FP
    var p1: FP
    var p2: FP
    var p3: FP
    var p4: FP
    var p5: FP
    var p6: FP
    var p7: FP
    var p8: FP
    var p9: FP
    var p10: FP
    var p11: FP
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
    var f0: Float32
    var f1: Float32
    var f2: Float32
    var f3: Float32
    var f4: Float32
    var f5: Float32
    var f6: Float32
    var f7: Float32

    def __init__(out self):
        var d = dummy_ptr()
        self.p0 = d
        self.p1 = d
        self.p2 = d
        self.p3 = d
        self.p4 = d
        self.p5 = d
        self.p6 = d
        self.p7 = d
        self.p8 = d
        self.p9 = d
        self.p10 = d
        self.p11 = d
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
        self.f0 = 0.0
        self.f1 = 0.0
        self.f2 = 0.0
        self.f3 = 0.0
        self.f4 = 0.0
        self.f5 = 0.0
        self.f6 = 0.0
        self.f7 = 0.0


@always_inline
def ld(p: FP, i: Int) -> Float32:
    return ftz(p.unsafe_load(i))


@always_inline
def st(p: FP, i: Int, v: Float32):
    p.unsafe_store(i, ftz(v))


@always_inline
def st_param(p: FP, i: Int, v: Float32):
    """An optimizer update's store of a PARAMETER (lane w703d): `st`, and in `identical` a NaN as the one NaN word
    (core/nan_canon.mojo `nan_canon_value_f32`, the select every update body of every column stores a parameter
    through), so the stepped parameters need no publishing pass after the update, on the device or on the host. One
    compare and select an element, in the launch that writes it; after the flush, so no arithmetic touches the word."""
    p.unsafe_store(i, nan_canon_value_f32(ftz(v)))


@always_inline
def mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def fma3(a: Float32, b: Float32, c: Float32) -> Float32:
    comptime if SEQ_FAST_FMA:
        return ftz(_std_fma(a, b, c))
    return ftz(identical_mul_add(a, b, c))


# TOMBSTONE: MOJOLEARN_IDN_SEQ_FMA (loser: noise, theta 1.00x, damped-ets ~1.0x, bits changed) deleted 2026-10-11 by 0c8ea9eeb; code recoverable at 0c8ea9eeb^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SEQ_FMA.patch


@always_inline
def add(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def sub(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


comptime SUMSQ_STAGE = 64
#: lane ag-pass5-gemm (PASS5_IDEAS idea 1 Part B, default on NVIDIA and
#: AMD, since deleted): `gemm_dot` staged 64 terms a round instead of
#: 16 (K = 512: 32 -> 8 load rounds; the recurrent cells' K = H = 64: 4 -> 1
#: a gate), then the remainder in guarded rounds of 16 (no dependent
#: one-load-a-term tail). A register-budget rule, never a shape: 64 + 64
#: staged floats fit every NVIDIA / AMD thread, and these launches sit at
#: 0.1-1.7 waves a CU where occupancy does not bind. Apple keeps the old
#: width (Apple is not tuned by IDENTICAL A/Bs; its FAST work is the M3
#: peer's). SAME BITS: the fold is the same chain, acc = fma3(A(k), B(k),
#: acc), k ascending from acc0, on the same `ld`-flushed words; only how
#: many loads are in flight before the fmas changes.
# DEFAULT OFF since 2026-10-19 (orchestrator): on AMD MI325X the 64-wide stage cost the HIGGS MLP 30% (fused arm 0.361 ->
# 0.250 s with it off, same bits 8f410a4ae2d620af) and spilled the one-thread recurrent cells 2.7x before 3c5f15500; NVIDIA
# never measured it (the L40S pod lost its runtime during the A/B).
# TOMBSTONE: MOJOLEARN_IDN_GEMM_STAGE64 (opt-in arm; AMD loser, NVIDIA never measured) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 6a66db5157.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GEMM_STAGE64.patch
# TOMBSTONE: MOJOLEARN_IDN_GEMM_STAGE_OFF (force-off of the deleted arm, EXP:2164 PENDING) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at 6a66db5157.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GEMM_STAGE_OFF.patch
# (Sweep 2026-11-15: the unread GEMM_STAGE_V2 = False constant removed.)
comptime GEMM_STAGE = 16
#: lane ag-pass5-recurrent (2026-10-19, orchestrator p6-01 AMD bisect): the
#: recurrent trainers ran 2.7x slower on the AMD MI325X after GEMM_STAGE_V2
#: landed (426dc4b2c, after d85d180f7): lstm 0.1206 -> 0.329, gru 0.102 ->
#: 0.289, rnn 0.067 -> 0.196 s a fit, with every pass-6 define off, while the
#: MLP (tiled kernels, not gemm_dot) got faster. The recurrent ops fold
#: through gemm_dot inside one-thread-per-element bodies that keep the cell's
#: state live around it: the forward cell (G gate folds over K = H), the
#: backward cell (K = G H) and the recurrent weight gradients' split-K stage 0
#: (OP_GEMM_SPLITK, K = a 512-row block). 64 + 64 staged floats on top of
#: that state are where idea 3 (d) expected spills. So those three bodies take
#: the 16-wide staging (the pre-V2 code, word for word).
# TOMBSTONE: MOJOLEARN_SEQ_REC_STAGE64 (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-29-neural; code recoverable at d5aeff2e08.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_REC_STAGE64.patch
# The 64-wide branch of gemm_dot (its `wide` parameter) went with it: no caller set it.
comptime COLSUM_STAGE = 32
comptime SUMSQ_VEC = 4


@always_inline
def sumsq_fold(p: FP, start: Int, n: Int, stride: Int) -> Float32:
    """sum_{k < n} p[start + k stride]^2, k ascending, one fma per term (the
    lane's one-thread reduction). The values are LOADED SUMSQ_STAGE at a time
    before they are folded (contiguous runs as 16-byte vector loads once the
    address is 16-byte aligned), so a GPU thread keeps many loads in flight
    instead of waiting out each one; the fold itself is the same chain of
    fmas in the same order, so the bits are those of the plain loop."""
    var acc = Float32(0.0)
    var k = 0
    if stride == 1:
        # scalar head up to a 16-byte boundary
        while k < n and (Int(p.unsafe_offset(start + k)) & 15) != 0:
            var w = ld(p, start + k)
            acc = fma3(w, w, acc)
            k += 1
        while k + SUMSQ_STAGE <= n:
            var v = SIMD[DType.float32, SUMSQ_STAGE]()
            comptime for j in range(SUMSQ_STAGE // SUMSQ_VEC):
                var q = (p.unsafe_offset(start + k + j * SUMSQ_VEC)).unsafe_load[width=SUMSQ_VEC, alignment=16]()
                comptime for i in range(SUMSQ_VEC):
                    v[j * SUMSQ_VEC + i] = ftz(q[i])
            comptime for j in range(SUMSQ_STAGE):
                acc = fma3(v[j], v[j], acc)
            k += SUMSQ_STAGE
    else:
        while k + SUMSQ_STAGE <= n:
            var v = SIMD[DType.float32, SUMSQ_STAGE]()
            comptime for j in range(SUMSQ_STAGE):
                v[j] = ld(p, start + (k + j) * stride)
            comptime for j in range(SUMSQ_STAGE):
                acc = fma3(v[j], v[j], acc)
            k += SUMSQ_STAGE
    while k < n:
        var w = ld(p, start + k * stride)
        acc = fma3(w, w, acc)
        k += 1
    return acc


@always_inline
def sigm(x: Float32) -> Float32:
    comptime if FAST_BUILD:
        from sequence.ops_fast import sigmoid_fast
        return sigmoid_fast(x)
    return ftz(identical_sigmoid(x))


@always_inline
def tanh_(x: Float32) -> Float32:
    comptime if FAST_BUILD:
        from sequence.ops_fast import tanh_fast
        return tanh_fast(x)
    return ftz(identical_tanh(x))


# ------------------------------------------------------------------ bodies
@always_inline
def gemm_dot(
    pa: FP, abase: Int, sak: Int, pb: FP, bbase: Int, sbk: Int, K: Int, acc0: Float32
) -> Float32:
    """THE GEMM REDUCTION: acc0 + sum_k pa[abase + k sak] pb[k sbk + bbase],
    k ascending, one fused multiply-add per term. `op_gemm` and the fused
    recurrent steps (`op_cell_fwd_h`, `op_cell_bwd_h`) all fold through it, so
    one seam (5500) holds every GEMM of the lane."""
    comptime if FAST_BUILD:
        from sequence.ops_fast import gemm_dot_fast
        return gemm_dot_fast(pa, abase, sak, pb, bbase, sbk, K, acc0)
    var acc = acc0
    comptime if SEQUENCE_HOST_SABOTAGE:
        var k = K - 1
        while k >= 0:
            acc = fma3(ld(pa, abase + k * sak), ld(pb, k * sbk + bbase), acc)
            k -= 1
    else:
        # GEMM_STAGE terms are LOADED before they are folded (a thread keeps
        # that many loads in flight instead of waiting out each one); the
        # fold is the same chain of fmas in the same order.
        var k = 0
        while k + GEMM_STAGE <= K:
            var va = SIMD[DType.float32, GEMM_STAGE]()
            var vb = SIMD[DType.float32, GEMM_STAGE]()
            comptime for i in range(GEMM_STAGE):
                va[i] = ld(pa, abase + (k + i) * sak)
                vb[i] = ld(pb, (k + i) * sbk + bbase)
            comptime for i in range(GEMM_STAGE):
                acc = fma3(va[i], vb[i], acc)
            k += GEMM_STAGE
        while k < K:
            acc = fma3(ld(pa, abase + k * sak), ld(pb, k * sbk + bbase), acc)
            k += 1
    return acc


def op_gemm(t: Int, a: Args):
    """C[m, n] (row stride i8) = (i7 ? C[m, n] : 0) + sum_k A(m, k) B(k, n),
    k ascending, one fused multiply-add per term. A(m, k) = p0[m*i3 + k*i4],
    B(k, n) = p1[k*i5 + n*i6]; i0=M, i1=N, i2=K."""
    var n_cols = a.i1
    var m = t // n_cols
    var n = t - m * n_cols
    var ci = m * a.i8 + n
    var acc = Float32(0.0)
    if a.i7 != 0:
        acc = ld(a.p2, ci)
    var abase = m * a.i3
    var bbase = n * a.i6
    acc = gemm_dot(a.p0, abase, a.i4, a.p1, bbase, a.i5, a.i2, acc)
    st(a.p2, ci, acc)


def op_gemm_splitk(t: Int, a: Args):
    """FAST (apple2) and, since nr-small D3, IDENTICAL's blocked recurrent
    weight gradients (sequence/recurrent.mojo `wgrad_blocked`, the block
    size a function of K alone): op_gemm with K split into S = i9 blocks of i10.
    i11 == 0: thread t = s MN + mn folds block s of cell mn from zero into
    p3[t]; i11 == 1: thread mn adds the S partials in order (onto C when
    i7) into C. A different order from op_gemm's one chain: FAST only, for
    the few-cell, long-K products (VAR's normal equations)."""
    var N = a.i1
    var MN = a.i0 * N
    if a.i11 == 0:
        var s = t // MN
        var mn = t - s * MN
        var m = mn // N
        var n = mn - m * N
        var k0 = s * a.i10
        var kc = min(a.i2, k0 + a.i10) - k0
        st(a.p3, t, gemm_dot(a.p0, m * a.i3 + k0 * a.i4, a.i4, a.p1, n * a.i6 + k0 * a.i5, a.i5, kc, Float32(0.0)))
        return
    var m = t // N
    var n = t - m * N
    var ci = m * a.i8 + n
    var acc = Float32(0.0)
    if a.i7 != 0:
        acc = ld(a.p2, ci)
    for s in range(a.i9):
        acc = add(acc, ld(a.p3, s * MN + t))
    st(a.p2, ci, acc)


def op_bias(t: Int, a: Args):
    """Y[r, c] = X[r, c] + b[c]; X row stride i2, Y row stride i3, i1 = C."""
    var r = t // a.i1
    var c = t - r * a.i1
    st(a.p2, r * a.i3 + c, add(ld(a.p0, r * a.i2 + c), ld(a.p1, c)))


def op_colsum(t: Int, a: Args):
    """out[c] = (i3 ? out[c] : 0) + sum_r X[r*i2 + c], r ascending; i0 = R."""
    var acc = Float32(0.0)
    if a.i3 != 0:
        acc = ld(a.p1, t)
    # staged loads, the same adds in the same order (as gemm_dot)
    var r = 0
    while r + COLSUM_STAGE <= a.i0:
        var v = SIMD[DType.float32, COLSUM_STAGE]()
        comptime for i in range(COLSUM_STAGE):
            v[i] = ld(a.p0, (r + i) * a.i2 + t)
        comptime for i in range(COLSUM_STAGE):
            acc = add(acc, v[i])
        r += COLSUM_STAGE
    while r < a.i0:
        acc = add(acc, ld(a.p0, r * a.i2 + t))
        r += 1
    st(a.p1, t, acc)


comptime SEQ_LENGTHS_SABOTAGE_MASK = is_defined["MOJOLEARN_SEQ_BLOCKS_SABOTAGE_MASK"]()


@always_inline
def recurrent_step_padded(step: Int, length: Float32) -> Bool:
    # Below 2^24 the usual float comparison is exact. At a larger rounded
    # tie, compare the nonnegative integer position with its rounded word.
    # The raw length can be device-computed; never cast NaN or infinity to Int.
    var pos = Float32(step)
    if step > (1 << 24) and pos == length:
        return UInt64(step) >= UInt64(pos)
    return pos >= length


def op_cell_fwd(t: Int, a: Args):
    """One time step of the cell for element t = b*H + u.
    p0 GX [B, G*H] (input projection + b_ih), p1 GH [B, G*H] (h @ W_hh^T +
    b_hh), p2 ACT out [B, G*H], p3 h_prev, p4 c_prev, p5 h out, p6 c out;
    i0 cell, i2 H.
    Sequence lengths (i9 = 1; lane seq-blocks-2): p10 holds the batch rows'
    lengths (float32 words, exact below 2^24) and i8 the step; a row whose
    length is at most the step is past its end, and the step copies its
    h_prev (and c_prev) to h out (c out): its padded steps never enter the
    state, so h_T is the state at the row's own last valid step."""
    var cell = a.i0
    var H = a.i2
    var G = gates_of(cell)
    var b = t // H
    var u = t - b * H
    var row = b * G * H
    var past = recurrent_step_padded(a.i8, ld(a.p10, b)) if a.i9 != 0 else False
    comptime if SEQ_LENGTHS_SABOTAGE_MASK:
        # the sabotage arm (lane seq-blocks-3, test builds only): off by one, a row's own last step is masked
        past = a.i9 != 0 and recurrent_step_padded(a.i8 + 1, ld(a.p10, b))
    if past:
        st(a.p5, t, ld(a.p3, t))
        if cell == CELL_LSTM:
            st(a.p6, t, ld(a.p4, t))
        return
    if cell == CELL_RNN_TANH:
        var h = tanh_(add(ld(a.p0, row + u), ld(a.p1, row + u)))
        st(a.p2, row + u, h)
        st(a.p5, t, h)
    elif cell == CELL_RNN_RELU:
        var v = add(ld(a.p0, row + u), ld(a.p1, row + u))
        var h = v if v > Float32(0.0) else Float32(0.0)
        st(a.p2, row + u, h)
        st(a.p5, t, h)
    elif cell == CELL_LSTM:
        var ig = sigm(add(ld(a.p0, row + u), ld(a.p1, row + u)))
        var fg = sigm(add(ld(a.p0, row + H + u), ld(a.p1, row + H + u)))
        var gg = tanh_(add(ld(a.p0, row + 2 * H + u), ld(a.p1, row + 2 * H + u)))
        var og = sigm(add(ld(a.p0, row + 3 * H + u), ld(a.p1, row + 3 * H + u)))
        var c = fma3(fg, ld(a.p4, t), mul(ig, gg))
        var h = mul(og, tanh_(c))
        st(a.p2, row + u, ig)
        st(a.p2, row + H + u, fg)
        st(a.p2, row + 2 * H + u, gg)
        st(a.p2, row + 3 * H + u, og)
        st(a.p6, t, c)
        st(a.p5, t, h)
    else:
        # GRU, PyTorch's gate order (r, z, n) and its update
        # h' = n + z * (h - n)
        var r = sigm(add(ld(a.p0, row + u), ld(a.p1, row + u)))
        var z = sigm(add(ld(a.p0, row + H + u), ld(a.p1, row + H + u)))
        var n = tanh_(fma3(r, ld(a.p1, row + 2 * H + u), ld(a.p0, row + 2 * H + u)))
        var h = fma3(z, sub(ld(a.p3, t), n), n)
        st(a.p2, row + u, r)
        st(a.p2, row + H + u, z)
        st(a.p2, row + 2 * H + u, n)
        st(a.p5, t, h)


def op_cell_bwd(t: Int, a: Args):
    """The step's backward for element t = b*H + u.
    p0 ACT [B, G*H], p1 GH [B, G*H], p2 h_prev, p3 c_prev, p4 c_t,
    p5 dh (recurrent, in), p6 dHout[t] (from above, in), p7 dc (in/out),
    p8 dGX out, p9 dGH out, p10 dh_direct out; i0 cell, i2 H.
    Sequence lengths (i9 = 1; launched as OP_CELL_BWD only, never through
    op_cell_bwd_h, whose p11 is W_hh): p11 holds the batch rows' lengths
    and i8 the step. A step past a row's end is the identity of the forward
    (h_out = h_prev, c_out = c_prev): its gate gradients are zero, so it adds
    nothing to any weight or bias gradient, and the whole dh it received goes
    to the earlier step as the direct part; dc passes through unchanged."""
    _cell_bwd_body(t, a, a.p4, a.p11, a.i9 != 0)


@always_inline
def _cell_bwd_body(t: Int, a: Args, c_t: FP, lens: FP, masked: Bool):
    """op_cell_bwd's one body, with c_t and the rows' lengths `lens` (read only when `masked`, i8 the step) as
    explicit pointers. Lane diverge-metal-1 (2026-12-01): the masked callers used to copy the Args and re-point
    p4 / p11 inside the kernel (p4 = p3 + (-B H if i4 < 0 else B H), p11 = the lengths) before a call into this
    body. Only the Apple GPU column of every length-masked recurrent lane differed (gru / bigru / lstm lengths,
    padding labels, weighted steps, ctc, the session's per-step weighted GRU whose forward parts agreed and
    whose gradients did not, the streamed resumes), the Metal pointer-select defect of autograd/ops.mojo
    _ld_right. Every caller now hands the kernel-argument pointers (or p3 plus a host-set offset) straight in:
    the same words on every column."""
    var cell = a.i0
    var H = a.i2
    var G = gates_of(cell)
    var b = t // H
    var u = t - b * H
    var row = b * G * H
    var dh = add(ld(a.p5, t), ld(a.p6, t))
    if masked and recurrent_step_padded(a.i8, ld(lens, b)):
        for g in range(G):
            st(a.p8, row + g * H + u, Float32(0.0))
            st(a.p9, row + g * H + u, Float32(0.0))
        st(a.p10, t, dh)
        return
    if cell == CELL_RNN_TANH:
        var h = ld(a.p0, row + u)
        var da = mul(dh, sub(Float32(1.0), mul(h, h)))
        st(a.p8, row + u, da)
        st(a.p9, row + u, da)
        st(a.p10, t, Float32(0.0))
    elif cell == CELL_RNN_RELU:
        var h = ld(a.p0, row + u)
        var da = dh if h > Float32(0.0) else Float32(0.0)
        st(a.p8, row + u, da)
        st(a.p9, row + u, da)
        st(a.p10, t, Float32(0.0))
    elif cell == CELL_LSTM:
        var ig = ld(a.p0, row + u)
        var fg = ld(a.p0, row + H + u)
        var gg = ld(a.p0, row + 2 * H + u)
        var og = ld(a.p0, row + 3 * H + u)
        var tc = tanh_(ld(c_t, t))
        var dc = fma3(mul(dh, og), sub(Float32(1.0), mul(tc, tc)), ld(a.p7, t))
        var dog = mul(dh, tc)
        var dig = mul(dc, gg)
        var dgg = mul(dc, ig)
        var dfg = mul(dc, ld(a.p3, t))
        var dai = mul(mul(dig, ig), sub(Float32(1.0), ig))
        var daf = mul(mul(dfg, fg), sub(Float32(1.0), fg))
        var dag = mul(dgg, sub(Float32(1.0), mul(gg, gg)))
        var dao = mul(mul(dog, og), sub(Float32(1.0), og))
        st(a.p8, row + u, dai)
        st(a.p8, row + H + u, daf)
        st(a.p8, row + 2 * H + u, dag)
        st(a.p8, row + 3 * H + u, dao)
        st(a.p9, row + u, dai)
        st(a.p9, row + H + u, daf)
        st(a.p9, row + 2 * H + u, dag)
        st(a.p9, row + 3 * H + u, dao)
        st(a.p7, t, mul(dc, fg))
        st(a.p10, t, Float32(0.0))
    else:
        var r = ld(a.p0, row + u)
        var z = ld(a.p0, row + H + u)
        var n = ld(a.p0, row + 2 * H + u)
        var ghn = ld(a.p1, row + 2 * H + u)
        var dz = mul(dh, sub(ld(a.p2, t), n))
        var dn = mul(dh, sub(Float32(1.0), z))
        var dan = mul(dn, sub(Float32(1.0), mul(n, n)))
        var dar = mul(mul(mul(dan, ghn), r), sub(Float32(1.0), r))
        var daz = mul(mul(dz, z), sub(Float32(1.0), z))
        st(a.p8, row + u, dar)
        st(a.p8, row + H + u, daz)
        st(a.p8, row + 2 * H + u, dan)
        st(a.p9, row + u, dar)
        st(a.p9, row + H + u, daz)
        st(a.p9, row + 2 * H + u, mul(dan, r))
        st(a.p10, t, mul(dh, z))


def op_cell_fwd_h(t: Int, a: Args):
    """ONE LAUNCH PER TIME STEP (Apple speed, 2026-09-28): the step's hidden
    projection, its bias and the cell, which were three launches (`op_gemm`
    of h_prev @ W_hh^T into GH, `op_bias` of b_hh, `op_cell_fwd`). Element
    t = b*H + u computes GH[b, g*H + u] for its own G gates with the same
    fold (`gemm_dot`, k ascending from 0) and the same bias add, stores them
    where the GEMM did, then runs `op_cell_fwd` verbatim, which reads only
    those G columns. Same arithmetic in the same order: the same bits.
    Args as `op_cell_fwd`, plus p7 W_hh [G*H, H], p8 b_hh [G*H]."""
    var H = a.i2
    var GH = gates_of(a.i0) * H
    var b = t // H
    var u = t - b * H
    for g in range(gates_of(a.i0)):
        var n = g * H + u
        st(a.p1, b * GH + n, cell_gh_chain(a, b, n))
    op_cell_fwd(t, a)


@always_inline
def cell_gh_chain(a: Args, b: Int, n: Int) -> Float32:
    """THE STEP PROJECTION of one gate unit (lane rnn-scan): GH[b, n] = h_prev[b, :] (p3) . W_hh[n, :] (p7) + b_hh[n]
    (p8), gemm_dot's chain (k ascending from +0.0), then the bias add: the fused step's word and the unsplit GEMM's
    (OP_GEMM_EPI stores ftz(acc), its follower adds b_hh). op_cell_fwd_h and the scans (sequence/recurrent_scan.mojo
    scan_gh_value) call this one body; i2 = H."""
    var H = a.i2
    var acc = gemm_dot(a.p3, b * H, 1, a.p7, n * H, 1, H, Float32(0.0))
    return add(ftz(acc), ld(a.p8, n))


def op_cell_bwd_h(t: Int, a: Args):
    """ONE LAUNCH PER TIME STEP of the backward: the previous (later) step's
    recurrent GEMM dh[b, u] += sum_k dGH_{s+1}[b, k] W_hh[k, u] (which was a
    launch of its own after every `op_cell_bwd`) folded into the start of
    this step's cell backward. Element t = b*H + u owns dh[t]: it folds the
    same terms in the same order (`gemm_dot`, k ascending, from the direct
    part the later step stored), stores the sum where the GEMM did, then runs
    `op_cell_bwd` verbatim. Args as `op_cell_bwd`, plus p11 W_hh, i3 = 1 when
    a later step exists (0 at s = T - 1, where dh and dc are zero), i4 the
    offset of dGH_{s+1} from p9 (B*G*H).
    Lane fx-rnn-cnn-fit (2026-11-19): at i3 = 0 the element stores the zeros
    of its own dh[t] and dc[t] before the cell reads them. They were two
    OP_FILL launches over the same B*H words before every layer's backward
    chain (autograd/rules_recurrent.mojo _layer_bwd); element t reads and
    writes only index t of both buffers, so the cell reads the same +0.0
    words: the same bits. The scan's first step repeats its own zero stores."""
    _cell_bwd_recurrent(t, a)
    op_cell_bwd(t, a)


@always_inline
def _cell_bwd_recurrent(t: Int, a: Args):
    """op_cell_bwd_h's first part: dh[t] += dGH_{s+1} W_hh (p11) from the direct part, or at i3 = 0 the
    zeros of dh[t] and dc[t]."""
    if a.i3 != 0:
        var H = a.i2
        var GH = gates_of(a.i0) * H
        var b = t // H
        var u = t - b * H
        var acc = gemm_dot(a.p9.unsafe_offset(a.i4), b * GH, 1, a.p11, u, H, GH, ld(a.p5, t))
        st(a.p5, t, acc)
    else:
        st(a.p5, t, Float32(0.0))
        st(a.p7, t, Float32(0.0))


@always_inline
def op_cell_bwd_masked(t: Int, a: Args, lens: FP):
    """`op_cell_bwd` with the sequence-length mask: the rows' lengths `lens`, i8 the step, c_t in p4. The scans'
    masked cell (autograd/kernels/recurrent_scan.mojo _bwd_cell). No Args slot is re-pointed (_cell_bwd_body)."""
    _cell_bwd_body(t, a, a.p4, lens, True)


def op_cell_bwd_h_mask(t: Int, a: Args):
    """ONE LAUNCH a backward step with sequence lengths (OP_CELL_BWD_H_MASK, lane seq-blocks-3): op_cell_bwd_h's
    Args with p4 holding the rows' lengths instead of c_t, i8 the step, and i5 the host-set offset of c_t from p3
    (+B H: c_prev's next row block; -B H in the reverse direction, lane nn-recurrent). It was two launches a step
    (OP_GEMM, then OP_CELL_BWD with the mask), the same fold (gemm_dot from the direct part is op_gemm's
    accumulate) and the same cell: the same words. Lane diverge-metal-1 (2026-12-01): c_t was a select inside
    the kernel and the lengths a re-pointed copy of the Args (the Apple GPU's gradients differed); both are now
    the kernel's own argument pointers, p3 + i5 the same pointer-plus-integer form as p9 + i4."""
    _cell_bwd_recurrent(t, a)
    _cell_bwd_body(t, a, a.p3.unsafe_offset(a.i5), a.p4, True)


def op_gather_seq(t: Int, a: Args):
    """out[s, b, d] = X[idx[i3 + b], s, d]: batch-first rows to time-major.
    i0 T, i1 B, i2 D.
    Sequence lengths (i4 = 1; lane seq-blocks-2): p3 holds every row's
    length (float32 words, in the rows' own order); a step at or past the
    row's length stores +0.0, so the values in padded steps never reach a
    product (not even 0 * inf in a weight gradient)."""
    var T = a.i0
    var B = a.i1
    var D = a.i2
    var s = t // (B * D)
    var rem = t - s * B * D
    var b = rem // D
    var d = rem - b * D
    var row = Int(a.p1.unsafe_load(a.i3 + b))
    if a.i4 != 0 and recurrent_step_padded(s, ld(a.p3, row)):
        a.p2.unsafe_store(t, Float32(0.0))
        return
    a.p2.unsafe_store(t, ld(a.p0, (row * T + s) * D + d))


def op_gather_rows(t: Int, a: Args):
    """out[b, o] = Y[idx[i2 + b], o]; i1 O. With i3 = O2 > 0 (apple2: two
    gathers in one launch) threads from i0 i1 on gather p3 [., O2] into p4."""
    if a.i3 > 0:
        var n1 = a.i0 * a.i1
        if t >= n1:
            var t2 = t - n1
            var b2 = t2 // a.i3
            var o2 = t2 - b2 * a.i3
            var row2 = Int(a.p1.unsafe_load(a.i2 + b2))
            a.p4.unsafe_store(t2, ld(a.p3, row2 * a.i3 + o2))
            return
    var b = t // a.i1
    var o = t - b * a.i1
    var row = Int(a.p1.unsafe_load(a.i2 + b))
    a.p2.unsafe_store(t, ld(a.p0, row * a.i1 + o))


def op_mse(t: Int, a: Args):
    """grad = (yhat - y) * f0 (the squared-error seed; the loss value is
    autograd/losses.mojo loss_value_into's). Lane m1-followups-misc deleted
    its unread p3 store of (yhat - y)^2."""
    var d = sub(ld(a.p0, t), ld(a.p1, t))
    st(a.p2, t, mul(d, a.f0))


def op_mlp_nonfinite(t: Int, a: Args):
    """p1[i0] = 1.0 when p0[t] is NaN or infinite (p1[i0] filled with 0
    first). Every writer stores the same word, so the flag does not depend
    on the order the threads run in. The test is on the exponent's bits: no
    float comparison a `fast` build may take for finite."""
    if (bitcast[DType.uint32](a.p0.unsafe_load(t)) & UInt32(0x7F800000)) == UInt32(0x7F800000):
        a.p1.unsafe_store(a.i0, Float32(1))


def op_ce(t: Int, a: Args):
    """Softmax cross-entropy of row t: p0 logits [B, C], p1 labels [B] (as
    float), p2 grad [B, C] = (softmax - onehot) * f0 (lane m1-followups-misc
    deleted the unread p3 row-loss store; the loss value is loss_value_into's).
    The max is subtracted first, so no exp overflows and the log reads a sum
    >= 1; the max is the value, so a tie does not matter."""
    var C = a.i1
    var base = t * C
    # the row's first maximum and its exp-sum, each exp parked in the grad row and read back for the division:
    # core/lse_line.mojo, the one body of softmax (audit lane w530-t5a, 2026-12-20: the serial ascending sum that stood
    # here is gone; the sum is the fold32 order, bits change on every column)
    var m = lse_line_max(a.p0, base, 1, C)
    var y = Int(a.p1.unsafe_load(t))
    var s = lse_line_park_sum(a.p0, a.p2, base, 1, C, m)
    for c in range(C):
        var p = ftz(identical_div(ld(a.p2, base + c), s))
        if c == y:
            p = sub(p, Float32(1.0))
        st(a.p2, base + c, mul(p, a.f0))


def op_sum(t: Int, a: Args):
    """p1[i0] = (sum_{k < i1} p0[k], k ascending) * f0; one thread."""
    var acc = Float32(0.0)
    for k in range(a.i1):
        acc = add(acc, ld(a.p0, k))
    st(a.p1, a.i0, mul(acc, a.f0))


@always_inline
def lerp(s: Float32, e: Float32, w: Float32) -> Float32:
    """torch.lerp: s + w (e - s) for w < 0.5, else e - (e - s)(1 - w)
    (DEVIATION 5507: the two-branch form, one body for Adamax, NAdam and
    Adafactor)."""
    if w < Float32(0.5):
        return fma3(w, sub(e, s), s)
    return sub(e, mul(sub(e, s), sub(Float32(1.0), w)))


def op_opt(t: Int, a: Args):
    """One optimizer update of parameter t, PyTorch's rules.
    p0 param, p1 grad, p2 s1, p3 s2, p4 s3; i0 kind, i1 step (1-based),
    i2 flags (bit0 nesterov / centered, bit1 maximize-free momentum on);
    f0 lr, f1 beta1 / momentum / lr_decay, f2 beta2 / alpha, f3 eps,
    f4 weight_decay, f5 host scalar A, f6 host scalar B, f7 dampening /
    rmsprop momentum."""
    op_opt_with(t, a, a.i1, a.f5, a.f6, a.f7)


def op_opt_neg(t: Int, a: Args):
    """OP_OPT_NEG: op_opt on the negated gradient (torch's `maximize=True`), the same slots and words as op_opt."""
    op_opt_with[True](t, a, a.i1, a.f5, a.f6, a.f7)


@always_inline
def op_opt_with[NEG: Bool = False](t: Int, a: Args, step_no: Int, f5: Float32, f6: Float32, f7: Float32):
    """op_opt's one body, with the step number (i1) and the host scalars (f5, f6, f7) given: the GradScaler's gated step
    (autograd/amp_ops.mojo op_amp_step) reads them from the scaler's cell. GIVEN, NEVER WRITTEN INTO A COPY OF THE ARGS
    (2026-12-17): a kernel that copies its Args and changes a field loses the pointers on Metal, and no store landed.
    NEG (lane w661, task O item 1): torch's `maximize=True`, `grad = -grads[i]` before everything else of the body (the
    weight decay, both moments, the update), the sign bit flipped in the register (training/maximize.mojo, exact,
    `-(+0.0)` is `-0.0`); g * g of the second moments is sign-free, so the one negation serves every kind. NEG False
    compiles to op_opt's code as it was."""
    var kind = a.i0
    var p = ld(a.p0, t)
    var g = ld(a.p1, t)
    comptime if NEG:
        g = maximize_negate(g)
    var lr = a.f0
    var wd = a.f4
    if kind == OPT_SGD:
        # torch.optim.SGD: d_p = g + wd p; buf = mu buf + (1 - damp) d_p
        # (buf = d_p on the first step); nesterov d_p = d_p + mu buf.
        # lane w605a: THE ONE BODY of the standalone optimizer and this fit
        # (sequence/opt_torch_body.mojo; bits change on every column)
        var mu = a.f1
        var started = step_no != 1
        var buf0 = ld(a.p2, t) if mu != Float32(0.0) and started else Float32(0.0)
        var r = torch_sgd_element[SEQ_FAST_FMA](p, g, buf0, started, mu, sub(Float32(1.0), f7), wd,
                                                (a.i2 & 1) != 0, -lr)
        if mu != Float32(0.0):
            st(a.p2, t, r[1])
        st_param(a.p0, t, r[0])
    elif kind == OPT_ADAM or kind == OPT_ADAMW:
        # f5 = lr / (1 - beta1^t), f6 = sqrt(1 - beta2^t), both host scalars.
        # lane w605a: THE ONE BODY of the standalone optimizer and this fit
        # (sequence/opt_torch_body.mojo: contract seams O1 .. O14; bits change
        # on every column). AdamW's 1 - lr wd and 1 - beta are the contract's
        # host scalars, each one rounding, made here per element as before
        var b1 = a.f1
        var b2 = a.f2
        var r = torch_adam_element[SEQ_FAST_FMA](
            p, g, ld(a.p2, t), ld(a.p3, t), kind == OPT_ADAMW, wd, sub(Float32(1.0), mul(lr, wd)), b1,
            sub(Float32(1.0), b1), b2, sub(Float32(1.0), b2), f6, a.f3, f5)
        st(a.p2, t, r[1])
        st(a.p3, t, r[2])
        st_param(a.p0, t, r[0])
    elif kind == OPT_RMSPROP:
        # torch.optim.RMSprop: v = alpha v + (1 - alpha) g^2; centered:
        # gavg = alpha gavg + (1 - alpha) g, avg = sqrt(v - gavg^2) + eps,
        # else sqrt(v) + eps; momentum mu: buf = mu buf + g / avg,
        # p -= lr buf; else p -= lr g / avg
        if wd != Float32(0.0):
            g = fma3(wd, p, g)
        var alpha = a.f2
        var v = fma3(alpha, ld(a.p3, t), mul(mul(sub(Float32(1.0), alpha), g), g))
        st(a.p3, t, v)
        var avg: Float32
        if (a.i2 & 1) != 0:
            var ga = fma3(alpha, ld(a.p4, t), mul(sub(Float32(1.0), alpha), g))
            st(a.p4, t, ga)
            var var_ = sub(v, mul(ga, ga))
            if var_ < Float32(0.0):
                var_ = Float32(0.0)
            avg = add(ftz(identical_sqrt(var_)), a.f3)
        else:
            avg = add(ftz(identical_sqrt(v)), a.f3)
        var mu = f7
        if mu > Float32(0.0):
            var buf = fma3(mu, ld(a.p2, t), ftz(identical_div(g, avg)))
            st(a.p2, t, buf)
            st_param(a.p0, t, fma3(-lr, buf, p))
        else:
            st_param(a.p0, t, fma3(-lr, ftz(identical_div(g, avg)), p))
    elif kind == OPT_SK_ADAM:
        # sklearn AdamOptimizer: m, v as Adam; p += -lr_t m / (sqrt(v) + eps),
        # lr_t = lr sqrt(1 - b2^t) / (1 - b1^t) a host scalar (f5)
        var b1 = a.f1
        var b2 = a.f2
        var m = fma3(b1, ld(a.p2, t), mul(sub(Float32(1.0), b1), g))
        var v = fma3(b2, ld(a.p3, t), mul(sub(Float32(1.0), b2), mul(g, g)))
        st(a.p2, t, m)
        st(a.p3, t, v)
        var den = add(ftz(identical_sqrt(v)), a.f3)
        st_param(a.p0, t, add(p, ftz(identical_div(mul(-f5, m), den))))
    elif kind == OPT_SK_SGD:
        # sklearn SGDOptimizer: vel = mu vel - lr g; nesterov: the step is
        # mu vel - lr g with the new vel, else vel; p += step
        var mu = a.f1
        var lg = mul(lr, g)
        var vel = fma3(mu, ld(a.p2, t), -lg)
        st(a.p2, t, vel)
        var step = vel
        if (a.i2 & 1) != 0:
            step = fma3(mu, vel, -lg)
        st_param(a.p0, t, add(p, step))
    elif kind == OPT_LION:
        # Lion (Chen et al. 2023; lion-pytorch): p *= 1 - lr wd;
        # p -= lr sign(b1 m + (1 - b1) g); m = b2 m + (1 - b2) g
        var b1 = a.f1
        var b2 = a.f2
        var pd = mul(p, sub(Float32(1.0), mul(lr, wd)))
        var m = ld(a.p2, t)
        var c = fma3(b1, m, mul(sub(Float32(1.0), b1), g))
        var u = Float32(0.0)
        if c > Float32(0.0):
            u = Float32(1.0)
        elif c < Float32(0.0):
            u = Float32(-1.0)
        st_param(a.p0, t, fma3(-lr, u, pd))
        st(a.p2, t, fma3(b2, m, mul(sub(Float32(1.0), b2), g)))
    elif kind == OPT_ADAMAX:
        # torch Adamax: m.lerp_(g, 1 - b1); u = max(b2 u, |g| + eps);
        # p += -clr m / u, clr = lr / (1 - b1^t) (f5)
        if wd != Float32(0.0):
            g = fma3(wd, p, g)
        var m = lerp(ld(a.p2, t), g, sub(Float32(1.0), a.f1))
        var ub = mul(a.f2, ld(a.p3, t))
        var ga = add(abs(g), a.f3)
        var u = ub if ub > ga else ga
        st(a.p2, t, m)
        st(a.p3, t, u)
        st_param(a.p0, t, fma3(-f5, ftz(identical_div(m, u)), p))
    elif kind == OPT_NADAM:
        # torch NAdam: m.lerp_(g, 1 - b1); v = b2 v + (1 - b2) g g;
        # den = sqrt(v / bc2) + eps; p += c1 g / den; p += c2 m / den
        # (f5 bc2, f6 c1, f7 c2; flags bit0 decoupled weight decay)
        if wd != Float32(0.0):
            if (a.i2 & 1) != 0:
                p = mul(p, sub(Float32(1.0), mul(lr, wd)))
            else:
                g = fma3(wd, p, g)
        var m = lerp(ld(a.p2, t), g, sub(Float32(1.0), a.f1))
        var v = fma3(a.f2, ld(a.p3, t), mul(mul(sub(Float32(1.0), a.f2), g), g))
        st(a.p2, t, m)
        st(a.p3, t, v)
        var den = add(ftz(identical_sqrt(ftz(identical_div(v, f5)))), a.f3)
        var p1 = fma3(f6, ftz(identical_div(g, den)), p)
        st_param(a.p0, t, fma3(f7, ftz(identical_div(m, den)), p1))
    elif kind == OPT_ADAGRAD:
        # torch.optim.Adagrad: clr = lr / (1 + (t - 1) lr_decay) (f5, host);
        # sum += g^2; p -= clr g / (sqrt(sum) + eps)
        if wd != Float32(0.0):
            g = fma3(wd, p, g)
        var s = fma3(g, g, ld(a.p3, t))
        st(a.p3, t, s)
        var std = add(ftz(identical_sqrt(s)), a.f3)
        st_param(a.p0, t, fma3(-f5, ftz(identical_div(g, std)), p))
    elif kind == OPT_ADAM_AMSGRAD or kind == OPT_ADAMW_AMSGRAD:
        # lane w1065: THE ONE BODY of amsgrad (training/amsgrad_scalars.mojo amsgrad_update, the optimizers' over arrays
        # and the bound ones'), Adam's two host scalars; last of the chain, so no other kind evaluates this test
        var r = amsgrad_update(p, g, ld(a.p2, t), ld(a.p3, t), ld(a.p4, t), kind == OPT_ADAMW_AMSGRAD, False, a.f1,
                               a.f2, a.f3, wd, lr, f5, f6)
        st(a.p2, t, r[1])
        st(a.p3, t, r[2])
        st(a.p4, t, r[3])
        st_param(a.p0, t, r[0])


def op_fill(t: Int, a: Args):
    a.p0.unsafe_store(t, a.f0)


def op_seq_iota(t: Int, a: Args):
    """p0[t] = t as float32 (t < 2^24: exact)."""
    a.p0.unsafe_store(t, Float32(t))


def op_copy(t: Int, a: Args):
    a.p1.unsafe_store(t, a.p0.unsafe_load(t))


def op_one_hot(t: Int, a: Args):
    """From int32 class codes (their bits in p0's words): with i1 = 0,
    p1[r, c] = 1.0 if code[r] is c else 0.0 over an (N, i0) row-major
    target; with i1 = 1 (i0 = 1), p1[r] = Float32(code[r]). Exact.
    i1 = 2 (lane stream-fits-2: a streamed nll fit's batch): the one-hot
    of i1 = 0 from class indices held as float32 VALUES (a batch source's
    target words, admitted whole numbers below i0).
    i1 = 3 / 4 (lane care-2-neural): a training step's class indices as
    float32 values NOT yet admitted, admitted here (_one_hot_admitted)."""
    if a.i1 >= 3:
        _one_hot_admitted(t, a)
        return
    var k = a.i0
    var r = t // k
    var code = Int(bitcast[DType.int32](a.p0.unsafe_load(r)))
    if a.i1 == 2:
        code = Int(a.p0.unsafe_load(r))
    if a.i1 == 1:
        a.p1.unsafe_store(t, Float32(code))
        return
    var c = t - r * k
    var v = Float32(0.0)
    if code == c:
        v = Float32(1.0)
    a.p1.unsafe_store(t, v)


@always_inline
def _one_hot_admitted(t: Int, a: Args):
    """op_one_hot's i1 = 3 / 4 forms (lane care-2-neural, 2026-12-02): Sequential's training step's class indices,
    float32 VALUES in p0 (the binding's copy), each to be a whole number from 0 to i2 - 1. The admission the step
    did on the host, one comparison a row before any launch (autograd/model.mojo model_step_class_targets), is
    made here, in the launch that expands the targets: a row whose index is not admitted has its first thread
    (c = 0) store the index into the flag word p2[0] (zero-filled by the caller; every refused value is nonzero:
    negative, fractional, >= i2 >= 1 or NaN), and the step refuses on it after its existing setup sync, before
    the training loop. i1 = 3 (i0 = 1; p0 may be p1, each thread reads and writes its own word): p1[r] = the
    index as a float (a negative zero becomes 0, as the host admission wrote it). i1 = 4: the one-hot rows of the
    i1 = 2 form over an (N, i0) target. A refused row's words are 0 (never read: the step refuses)."""
    var k = a.i0
    var r = t // k
    var c = t - r * k
    var v = a.p0.unsafe_load(r)
    var code = -1
    if v >= Float32(0) and v < Float32(a.i2):
        var w = Int(v)
        if Float32(w) == v:
            code = w
    # (lane w695) i3 = 1 (the i1 = 3 form only): f0 is compile's ignore_index, whose rows are no class (torch's
    # cross_entropy): such a row is admitted as the ignored code -1 (the masked loss leaves it out) and raises no flag.
    # Audit w695b (Care): the ignore test is read only for a row that is NO class index (`code < 0`, the compare the
    # old body made first), so a row holding a class index pays nothing more than before, on every form
    var ignored = False
    if code < 0:
        ignored = a.i3 != 0 and a.i1 == 3 and v == a.f0
        if c == 0 and not ignored:
            a.p2.unsafe_store(0, v)
    if a.i1 == 3:
        a.p1.unsafe_store(t, Float32(code) if code >= 0 else (Float32(-1.0) if ignored else Float32(0.0)))
        return
    var one = Float32(0.0)
    if code == c:
        one = Float32(1.0)
    a.p1.unsafe_store(t, one)


def op_proba2(t: Int, a: Args):
    """p1[r, 0] = 1 - p0[r], p1[r, 1] = p0[r]: a logistic output as the
    two-column probability (one float32 subtraction, as NumPy's `1 - p`)."""
    var r = t // 2
    var p = a.p0.unsafe_load(r)
    if t - r * 2 == 0:
        a.p1.unsafe_store(t, Float32(1.0) - p)
    else:
        a.p1.unsafe_store(t, p)


def op_seq_out(t: Int, a: Args):
    """out[(i3 + b), s, h] = src[s, b, h]: time-major back to batch-first.
    i0 T, i1 B, i2 H."""
    var T = a.i0
    var B = a.i1
    var H = a.i2
    var b = t // (T * H)
    var rem = t - b * T * H
    var s = rem // H
    var h = rem - s * H
    a.p1.unsafe_store(((a.i3 + b) * T + s) * H + h, a.p0.unsafe_load((s * B + b) * H + h))


def op_softmax(t: Int, a: Args):
    """p1[t, :] = softmax(p0[t, :]) over i1 columns, the row max first."""
    var C = a.i1
    var base = t * C
    var m = lse_line_max(a.p0, base, 1, C)  # the row's first maximum (core/lse_line.mojo: the loop that stood here, the same words)
    # core/lse_line.mojo, the one body (the fold32 sum since 2026-12-20): each exp once, parked in the
    # output row (p1 may be p0: element c is read before it is written),
    # read back for the division. The same flushes as the statements that
    # stood here.
    lse_softmax_from_max(a.p0, a.p1, base, 1, C, m)
