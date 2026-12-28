# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimizers and learning-rate schedules `Sequential.compile` offers
beyond sgd / momentum / adam / adamw and constant / step / exponential
(lane nn-optim, 2026-11-23).

No new update or schedule math is written here. Every optimizer step is
the product's existing body:

  rmsprop, adagrad  sequence/ops.mojo op_opt (torch.optim.RMSprop and
                    Adagrad), through sequence/recurrent.mojo opt_step: ONE
                    OP_OPT launch over the flat parameter vector a step, the
                    host scalars (Adagrad's lr / (1 + (t - 1) lr_decay))
                    from opt_scalars, once a step.
  lamb              sequence/lamb_core.mojo lamb_core (timm's Lamb, the
                    public LAMB optimizer's body): per step, with the global
                    gradient clip on, 3 launches for the clip coefficient,
                    1 for the moments and the update direction, 2 for the
                    per-tensor trust ratios (only when weight_decay != 0 or
                    always_adapt) and 1 that updates every tensor: 7 at most,
                    nothing read back. Its buffers and its tensor table are
                    allocated and uploaded ONCE per fit (`NnLamb`).

and every schedule value is the product's existing schedule body, one host
scalar a step or an epoch (never per parameter):

  multi_step        autograd/model.mojo epoch_lr: lr gamma^k, k the
                    milestones passed (the exponential form at epoch k).
  cosine,           sequence/lr_table.mojo lr_spec_value (LR_COSINE, the
  cosine_warm_      public WarmupCosineLR's exact float32): eta_min +
  restarts          (lr - eta_min)(1 + cos(pi T_cur / T)) / 2.
  linear_warmup     lr_table LR_LINEAR (WarmupLinearLR), every step's value
                    filled ONCE per fit.
  one_cycle         lr_table LR_ONECYCLE (OneCycleLR), every step's value
                    filled ONCE per fit.
  reduce_on_        torch.optim.lr_scheduler.ReduceLROnPlateau (mode 'min',
  plateau           threshold_mode 'rel') on the monitored loss the fit
                    already computes each epoch (the validation loss with
                    validation_data, else the epoch's training loss): one
                    float64 rule an epoch on the host, no extra pass.

The schedule's eight argument words (`NN_SCHED_ARGS`, compile's
`sched_args`) by schedule:
  multi_step        the milestones (epochs, any order, a repeat counts again; -1 unused); the ones past the eighth
                    follow (autograd/sequential_compile_words.mojo SEQ_MS_MARK)
  cosine            [T_max (any number but 0), eta_min]
  cosine_warm_..    [T_0, eta_min, T_mult]
  linear_warmup     [warmup_steps, total_steps]
  one_cycle         [total_steps, pct_start, div_factor, final_div_factor,
                     linear (1) or cos (0), three_phase]
  reduce_on_plateau [factor, patience, threshold, cooldown, min_lr, eps]

The optimizer words (OptConfig): rmsprop f2 alpha, f7 momentum, flags bit0
centered; adagrad f1 lr_decay, f2 initial_accumulator_value; lamb f1 beta1,
f2 beta2, f7 max_grad_norm (0: no clip), flags timm's (bit0 trust_clip,
bit1 always_adapt, bit2 grad_averaging, bit3 bias_correction, bit4 clip).

This module imports nothing of autograd/model.mojo (which imports it).
"""
from std.memory import bitcast
from std.sys.compile import is_defined
from checks.numerics import ftz, identical_mul, identical_mul64, pinned_mul_f64
from sequence.exec_trait import Exec
from std.math import floor, sqrt
from sequence.ops import FP, Args, OPT_ADAGRAD, OPT_ADAM, OPT_ADAMAX, OPT_ADAMW, OPT_NADAM, OPT_RMSPROP, OPT_SGD, dummy_ptr
from sequence.recurrent import OptConfig, OptState, opt_step
from sequence.lamb_core import lamb_core, lamb_table
from sequence.lr_table import LR_COSINE, LR_LINEAR, LR_ONECYCLE, LrSpec, cos_sin_pi, lr_spec_fill, lr_spec_value
from autograd.optim import clip_tensor_table, clip_tensors_norm  # lane w995: the fit's clip in the contract's order
from autograd.nn_optim_ops import (
    NNO_ACCUM_ADD, NNO_ACCUM_FINISH, NNO_ACCUM_FIRST, OP_NNO_ACCUM, OP_NNO_ADADELTA, OP_NNO_CLIP_APPLY, OP_NNO_RADAM,
    OP_NNO_OPT2_NEG,
)
from checks.numerics import identical_pow64
from autograd.amp_ops import amp_radam_scalars  # lane mixed-precision2: RAdam's step scalars, one body

# ---------------------------------------------------------------- codes (this lane's group)
#: Sequential optimizer codes (bindings/mojolearn/_x_sequence_model.py _OPT): rmsprop and adagrad are
#: op_opt's own kinds; lamb runs lamb_core (no op_opt kind; 10 is clear of sequence/ops.mojo OPT_* 0..9)
comptime NN_OPT_RMSPROP = OPT_RMSPROP
comptime NN_OPT_ADAGRAD = OPT_ADAGRAD
comptime NN_OPT_LAMB = 10
comptime NN_OPT_ADAFACTOR = 11
# lane p090n-optim (2026-12-01): torch.optim.NAdam and Adamax are op_opt's own kinds (sequence/ops.mojo, the session
# optimizers' bodies); RAdam and Adadelta run autograd/nn_optim_ops.mojo (nn_opt2_step), codes clear of OPT_* 0..9
comptime NN_OPT_ADAMAX = OPT_ADAMAX
comptime NN_OPT_NADAM = OPT_NADAM
comptime NN_OPT_RADAM = 12
comptime NN_OPT_ADADELTA = 13

#: Sequential schedule codes (_SCHED); 0..2 (constant, step, exponential) are autograd/model.mojo's
comptime NN_SCHED_MULTI_STEP = 3
comptime NN_SCHED_COSINE = 4
comptime NN_SCHED_WARM_RESTARTS = 5
comptime NN_SCHED_LINEAR_WARMUP = 6
comptime NN_SCHED_ONE_CYCLE = 7
comptime NN_SCHED_PLATEAU = 8
# lane p090n-optim (2026-12-01): LinearLR, ConstantLR, PolynomialLR (per epoch), CyclicLR and a linear warmup into a
# cosine to eta_min (per optimizer step)
comptime NN_SCHED_LINEAR = 9
comptime NN_SCHED_CONSTANT_FACTOR = 10
comptime NN_SCHED_POLYNOMIAL = 11
comptime NN_SCHED_CYCLIC = 12
comptime NN_SCHED_WARMUP_COSINE = 13
comptime NN_SCHED_FIRST = NN_SCHED_MULTI_STEP
comptime NN_SCHED_LAST = NN_SCHED_WARMUP_COSINE

#: CyclicLR's modes (the schedule's argument word 4)
comptime NN_CYCLIC_TRIANGULAR = 0
comptime NN_CYCLIC_TRIANGULAR2 = 1
comptime NN_CYCLIC_EXP_RANGE = 2

#: The training words of compile (lane p090n-optim): max_grad_norm (every optimizer but lamb, which clips inside
#: lamb_core with f7), clip_grad_value and accumulation_steps. They travel after the schedule's NN_SCHED_ARGS words,
#: behind this mark, only when one of them is set (a model compiled without them sends and saves the words it did
#: before): [NN_TRAIN_MARK, max_grad_norm (0: none), clip_grad_value (0: none), accumulation_steps].
comptime NN_TRAIN_MARK = 0x4E4E5457
comptime NN_TRAIN_WORDS = 4

#: Sabotage arms (checks/native_tests/nn_optim.mojo must FAIL with each; never in a product build):
#: LAMB takes the whole vector as one tensor (one trust ratio), SCHED shifts every cosine epoch and every per-step
#: schedule step by one. (RMSPROP, which left a centered RMSprop's gradient average in the unsaved third buffer, is
#: gone with lane stream-fits, 2026-11-25: every buffer is saved now, so swapping two of them is no fault.)
comptime NN_SAB_LAMB = is_defined["MOJOLEARN_NN_OPTIM_SABOTAGE_LAMB"]()
comptime NN_SAB_SCHED = is_defined["MOJOLEARN_NN_OPTIM_SABOTAGE_SCHED"]()

#: argument words of a schedule (compile's sched_args, the fit's float tail, the checkpoint record)
comptime NN_SCHED_ARGS = 8

comptime NN_LAMB_ALWAYS_ADAPT = 2
comptime NN_LAMB_GRAD_AVERAGING = 4
comptime NN_LAMB_BIAS_CORRECTION = 8
comptime NN_LAMB_CLIP = 16


def nn_sched_per_step(sched: Int) -> Bool:
    """Whether the schedule's value changes every optimizer step (else every epoch)."""
    # lane p090n-optim: cyclic and warmup_cosine after the older two (once per fit)
    return sched == NN_SCHED_LINEAR_WARMUP or sched == NN_SCHED_ONE_CYCLE or sched == NN_SCHED_CYCLIC or (
        sched == NN_SCHED_WARMUP_COSINE
    )


def _whole(v: Float64) -> Bool:
    return v == v and Float64(Int(v)) == v


def _finite(v: Float64) -> Bool:
    return v == v and abs(v) <= 1.7976931348623157e308


@always_inline
def nn_lr_served(rate: Float32) -> Bool:
    # (lane w719, run r18: 0 is served, as torch.optim's `if not 0.0 <= lr` serves it: a step that moves nothing;
    # it was refused, though the optimizer objects take it)
    # Float32.MAX is +inf in Mojo; MAX_FINITE is the largest finite float32 (an lr of 1e100 narrows to inf)
    return rate >= Float32(0) and rate <= Float32.MAX_FINITE


# ---------------------------------------------------------------- admission (compile and fit call this one body)
def nn_optim_admit(
    kind: Int, flags: Int, f1: Float64, f2: Float64, eps: Float64, wd: Float64, f7: Float64,
    sched: Int, args: List[Float64],
) raises:
    """The refusals of this lane's optimizers and schedules, in words. The
    compile door and check_fit (autograd/model.mojo) both call it."""
    if not (_finite(f1) and _finite(f2) and _finite(eps) and _finite(wd) and _finite(f7)):
        raise Error("ValueError: the optimizer's hyperparameters must be finite numbers")
    if kind == NN_OPT_RMSPROP:
        if f2 < 0.0 or f2 >= 1.0:
            raise Error("ValueError: rmsprop's alpha must be in [0, 1)")
        if f7 < 0.0:
            raise Error("ValueError: rmsprop's momentum must be >= 0")
        if eps < 0.0 or wd < 0.0:
            raise Error("ValueError: rmsprop's eps and weight_decay must be >= 0")
    elif kind == NN_OPT_ADAGRAD:
        if f1 < 0.0:
            raise Error("ValueError: adagrad's lr_decay must be >= 0")
        if f2 < 0.0:
            raise Error("ValueError: adagrad's initial_accumulator_value must be >= 0")
        if eps < 0.0 or wd < 0.0:
            raise Error("ValueError: adagrad's eps and weight_decay must be >= 0")
    elif kind == NN_OPT_LAMB:
        if f1 < 0.0 or f1 >= 1.0 or f2 < 0.0 or f2 >= 1.0:
            raise Error("ValueError: lamb's beta1 and beta2 must be in [0, 1)")
        if eps < 0.0 or wd < 0.0:
            raise Error("ValueError: lamb's eps and weight_decay must be >= 0")
        if f7 < 0.0:
            raise Error("ValueError: lamb's max_grad_norm must be >= 0 (None: no clip)")
    elif kind == NN_OPT_ADAFACTOR:
        if eps < 0.0 or wd < 0.0:
            raise Error("ValueError: adafactor eps and weight_decay must be nonnegative")
    elif kind != OPT_SGD and kind != OPT_ADAM and kind != OPT_ADAMW:
        # lane p090n-optim: the four kinds of this lane, tested after every older kind
        if kind == NN_OPT_NADAM or kind == NN_OPT_ADAMAX or kind == NN_OPT_RADAM:
            if f1 < 0.0 or f1 >= 1.0 or f2 < 0.0 or f2 >= 1.0:
                raise Error("ValueError: beta1 and beta2 must be in [0, 1)")
            if eps < 0.0 or wd < 0.0:
                raise Error("ValueError: eps and weight_decay must be >= 0")
            if kind == NN_OPT_NADAM and f7 < 0.0:
                raise Error("ValueError: nadam's momentum_decay must be >= 0")
        elif kind == NN_OPT_ADADELTA:
            if f2 < 0.0 or f2 > 1.0:
                raise Error("ValueError: adadelta's rho must be in [0, 1]")
            if eps < 0.0 or wd < 0.0:
                raise Error("ValueError: adadelta's eps and weight_decay must be >= 0")
        else:
            raise Error("ValueError: unknown optimizer code " + String(kind))
    if sched < NN_SCHED_FIRST:
        return
    if sched > NN_SCHED_LAST:
        raise Error("ValueError: unknown learning-rate schedule code " + String(sched))
    if len(args) < NN_SCHED_ARGS or (len(args) > NN_SCHED_ARGS and sched != NN_SCHED_MULTI_STEP):
        raise Error("ValueError: the schedule needs its " + String(NN_SCHED_ARGS) + " argument words")
    for i in range(len(args)):  # small-loop(the schedule's argument words, once per fit)
        if not _finite(args[i]):
            raise Error("ValueError: the schedule's arguments must be finite numbers")
    # (multi_step: torch checks nothing of its milestones; `nn_multi_step_count` says which count)
    if sched == NN_SCHED_COSINE:
        # torch checks nothing of T_max and only divides by it: a fractional or negative one is served, 0 is not
        if args[0] == 0.0:
            raise Error("ValueError: cosine's T_max must not be 0")
        if args[1] < 0.0:
            raise Error("ValueError: eta_min must be >= 0")
    elif sched == NN_SCHED_WARM_RESTARTS:
        if not _whole(args[0]) or args[0] < 1.0:
            raise Error("ValueError: cosine_warm_restarts needs T_0, a whole number of epochs >= 1")
        if not _whole(args[2]) or args[2] < 1.0:
            raise Error("ValueError: T_mult must be a whole number >= 1")
        if args[1] < 0.0:
            raise Error("ValueError: eta_min must be >= 0")
    elif sched == NN_SCHED_LINEAR_WARMUP:
        if not _whole(args[1]) or args[1] < 1.0:
            raise Error("ValueError: linear_warmup needs total_steps, a whole number of steps >= 1")
        if not _whole(args[0]) or args[0] < 0.0 or args[0] >= args[1]:
            raise Error("ValueError: warmup_steps must be a whole number from 0 to total_steps - 1")
    elif sched == NN_SCHED_ONE_CYCLE:
        if not _whole(args[0]) or args[0] < 1.0:
            raise Error("ValueError: one_cycle needs total_steps, a whole number of steps >= 1")
        # torch's OneCycleLR admits pct_start in [0, 1] (`pct_start < 0 or pct_start > 1` raises), as the
        # OneCycleLR class does (training/optimizer_schedule_plan.mojo, the same text); this refused 0 and 1, and NaN
        # passed it
        if not (args[1] >= 0.0 and args[1] <= 1.0):
            raise Error("ValueError: pct_start must lie in [0, 1]")
        if args[2] <= 0.0 or args[3] <= 0.0:
            raise Error("ValueError: div_factor and final_div_factor must be > 0")
        if (args[4] != 0.0 and args[4] != 1.0) or (args[5] != 0.0 and args[5] != 1.0):
            raise Error("ValueError: anneal_strategy must be 'cos' or 'linear' and three_phase a bool")
    elif sched == NN_SCHED_PLATEAU:
        if args[0] <= 0.0 or args[0] >= 1.0:
            raise Error("ValueError: reduce_on_plateau's factor must be in (0, 1)")
        if not _whole(args[1]) or args[1] < 0.0 or not _whole(args[3]) or args[3] < 0.0:
            raise Error("ValueError: patience and cooldown must be whole numbers >= 0")
        if args[2] < 0.0 or args[4] < 0.0 or args[5] < 0.0:
            raise Error("ValueError: threshold, min_lr and eps must be >= 0")
    # lane p090n-optim: the five schedules of this lane, tested after every older code
    elif sched == NN_SCHED_LINEAR:
        # torch LinearLR's own refusals
        if args[0] <= 0.0 or args[0] > 1.0:
            raise Error("ValueError: start_factor must be in (0, 1]")
        if args[1] < 0.0 or args[1] > 1.0:
            raise Error("ValueError: end_factor must be in [0, 1]")
        if not _whole(args[2]) or args[2] < 1.0:
            raise Error("ValueError: total_iters must be a whole number of epochs >= 1")
    elif sched == NN_SCHED_CONSTANT_FACTOR:
        # torch ConstantLR: 0 <= factor <= 1
        if args[0] < 0.0 or args[0] > 1.0:
            raise Error("ValueError: constant_factor's factor must be in [0, 1]")
        if not _whole(args[1]) or args[1] < 0.0:
            raise Error("ValueError: total_iters must be a whole number of epochs >= 0")
    elif sched == NN_SCHED_POLYNOMIAL:
        if not _whole(args[0]) or args[0] < 1.0:
            raise Error("ValueError: total_iters must be a whole number of epochs >= 1")
        if args[1] < 0.0:
            raise Error("ValueError: power must be >= 0")
    elif sched == NN_SCHED_CYCLIC:
        # [base_lr (-1: each group's lr), max_lr, step_size_up, step_size_down, mode, gamma]
        if args[0] != -1.0 and args[0] < 0.0:
            raise Error("ValueError: base_lr must be >= 0")
        if args[1] <= 0.0:
            raise Error("ValueError: cyclic needs max_lr > 0")
        if args[2] <= 0.0 or args[3] <= 0.0:
            raise Error("ValueError: step_size_up and step_size_down must be > 0")
        if args[4] != Float64(NN_CYCLIC_TRIANGULAR) and args[4] != Float64(NN_CYCLIC_TRIANGULAR2) and (
            args[4] != Float64(NN_CYCLIC_EXP_RANGE)
        ):
            raise Error("ValueError: mode must be 'triangular', 'triangular2' or 'exp_range'")
        if args[5] <= 0.0:
            raise Error("ValueError: cyclic's gamma must be > 0")
    elif sched == NN_SCHED_WARMUP_COSINE:
        # [warmup_steps, total_steps, eta_min], linear_warmup's step words
        if not _whole(args[1]) or args[1] < 1.0:
            raise Error("ValueError: warmup_cosine needs total_steps, a whole number of steps >= 1")
        if not _whole(args[0]) or args[0] < 0.0 or args[0] >= args[1]:
            raise Error("ValueError: warmup_steps must be a whole number from 0 to total_steps - 1")
        if args[2] < 0.0:
            raise Error("ValueError: eta_min must be >= 0")


def nn_train_admit(clip_norm: Float64, clip_value: Float64, accum: Int) raises:
    """The refusals of compile's training words (lane p090n-optim); compile and model_fit_setup call it."""
    if not (_finite(clip_norm) and clip_norm >= 0.0):
        raise Error("ValueError: max_grad_norm must be a finite number >= 0 (None or 0: no clip)")
    if not (_finite(clip_value) and clip_value >= 0.0):
        raise Error("ValueError: clip_grad_value must be a finite number >= 0 (None or 0: no clamp)")
    if accum < 1 or accum > 65536:
        raise Error("ValueError: accumulation_steps must be a whole number from 1 to 65536")


# ---------------------------------------------------------------- schedules
def _cosine_value(lr: Float32, eta_min: Float64, done_in: Int, period: Int) raises -> Float32:
    """eta_min + (lr - eta_min)(1 + cos(pi done / period)) / 2 (done = 0: lr), lr_table's exact float32."""
    var done = done_in
    if done <= 0:
        return lr
    comptime if NN_SAB_SCHED:
        done += 1
    var r = lr_spec_value(LrSpec(LR_COSINE, 0, period, 0, Float64(lr), eta_min, 0.0, 0.0), done)
    if r.status != 0:
        raise Error("model fit: the cosine schedule's value is out of float32 range (status "
                    + String(r.status) + ")")
    return r.value


def nn_cos_pi64(p_in: Float64) -> Float64:
    """cos(pi p) for any p: reduced exactly into [0, 1] (cos is even and 2-periodic), then sequence/lr_table.mojo
    cos_sin_pi's binary64 series (host arithmetic, every product pinned: the same word on every column)."""
    var p = p_in if p_in >= 0.0 else -p_in
    # w95-census-c (2026-12-14): 2 floor(.) pinned (exact either way; census sites _base_epoch_lr, _step_rate64 2/0)
    p = p - identical_mul64(2.0, floor(p * 0.5))
    if p > 1.0:
        p = 2.0 - p
    return cos_sin_pi(p)[0]


def nn_cosine_rate64(lr: Float64, eta_min: Float64, done: Int, period: Float64) -> Float64:
    """eta_min + (lr - eta_min)(1 + cos(pi done / period)) / 2 (done 0: lr itself), torch's closed form in binary64."""
    if done <= 0:
        return lr
    return eta_min + identical_mul64(lr - eta_min, 1.0 + nn_cos_pi64(Float64(done) / period)) / 2.0


@always_inline
def nn_cosine_whole(period: Float64) -> Bool:
    """Whether CosineAnnealingLR's T_max is a whole number of epochs, whose cycle is counted in integers; any other
    T_max (torch divides by it, whatever it is) takes `nn_cosine_rate64` at the epoch itself."""
    return abs(period) >= 1.0 and abs(period) < 1.0e15 and _whole(period)


def nn_multi_step_count(args: List[Float64], epoch: Int) -> Int:
    """The milestones passed by zero-based epoch `epoch` (torch MultiStepLR: lr gamma^k). torch steps by a Counter of
    them, so one that is no whole epoch >= 0 (an unused word's -1, a fractional or negative milestone) counts at none."""
    var k = 0
    for i in range(len(args)):  # small-loop(the milestones, once per epoch)
        if args[i] >= 0.0 and args[i] <= Float64(epoch) and _whole(args[i]):
            k += 1
    return k


def nn_epoch_lr(sched: Int, lr: Float32, args: List[Float64], epoch: Int) raises -> Float32:
    """The per-epoch value of cosine and cosine_warm_restarts at zero-based
    epoch `epoch` (multi_step and plateau are autograd/model.mojo's)."""
    if sched == NN_SCHED_COSINE:
        # torch CosineAnnealingLR's closed form, eta_min + (lr - eta_min)(1 + cos(pi e / T_max)) / 2 at every
        # epoch: past T_max it rises again (period 2 T_max; lane nn-integrate, 2026-11-23: it stayed at eta_min,
        # which PyTorch does not do). cos(pi e / T) = cos(pi (2T - e) / T), so the table's 0..T covers it.
        if not nn_cosine_whole(args[0]):
            # a fractional T_max (lane w854; it was refused): the binary64 closed form, rounded once
            var at = epoch
            comptime if NN_SAB_SCHED:
                at += 1
            var v = nn_cosine_rate64(Float64(lr), args[1], at, args[0])
            if not _finite(v) or abs(v) > 3.4028234663852886e38:
                raise Error("model fit: the cosine schedule's value is out of float32 range")
            return Float32(v)
        var period = Int(abs(args[0]))
        var done = epoch % (2 * period)
        if done > period:
            done = 2 * period - done
        return _cosine_value(lr, args[1], done, period)
    if sched == NN_SCHED_WARM_RESTARTS:
        # torch CosineAnnealingWarmRestarts at whole epochs: T_cur and T_i of the epoch's cycle
        var period = Int(args[0])
        var mult = Int(args[2])
        var cur = epoch
        while cur >= period:  # driver-loop: over the restarts before this epoch (logarithmic for T_mult > 1)
            cur -= period
            period *= mult
        return _cosine_value(lr, args[1], cur, period)
    # lane p090n-optim: LinearLR, ConstantLR and PolynomialLR, after the older codes
    if sched == NN_SCHED_LINEAR or sched == NN_SCHED_CONSTANT_FACTOR or sched == NN_SCHED_POLYNOMIAL:
        return nn_factor_lr(sched, lr, args, epoch)
    return lr


def nn_factor(sched: Int, args: List[Float64], epoch_in: Int) -> Float64:
    """The multiplicative factor of the base rate at zero-based epoch `epoch_in`, PyTorch's closed forms (float64,
    every product that meets an addition pinned against contraction, so every host computes the same word):
      linear (LinearLR)            start + (end - start) min(T, e) / T       [start_factor, end_factor, T]
      constant_factor (ConstantLR) factor for e < T, then 1                  [factor, T]
      polynomial (PolynomialLR)    (1 - min(T, e) / T)^power                 [T, power]"""
    var epoch = epoch_in
    comptime if NN_SAB_SCHED:
        epoch += 1
    if sched == NN_SCHED_LINEAR:
        var total = Int(args[2])
        var done = Float64(min(total, epoch))
        return args[0] + pinned_mul_f64(args[1] - args[0], done) / Float64(total)
    if sched == NN_SCHED_CONSTANT_FACTOR:
        # torch's closed form is factor + (e >= T)(1 - factor): exactly 1 past T, written as 1
        return args[0] if epoch < Int(args[1]) else 1.0
    var total = Int(args[0])
    var left = 1.0 - Float64(min(total, epoch)) / Float64(total)
    return identical_pow64(left, args[1])


def nn_factor_lr(sched: Int, lr: Float32, args: List[Float64], epoch: Int) raises -> Float32:
    """lr times nn_factor, rounded once to float32."""
    var v = pinned_mul_f64(Float64(lr), nn_factor(sched, args, epoch))
    if not _finite(v) or abs(v) > 3.4028234663852886e38:
        raise Error("model fit: the schedule's rate is out of float32 range")
    return Float32(v)


def nn_cyclic_value(base: Float64, args: List[Float64], it_in: Int) -> Float64:
    """torch CyclicLR's rate at its iteration `it_in` (the optimizer steps taken before this one), float64:
    cycle = floor(1 + it / (up + down)), x = 1 + it / (up + down) - cycle, the scale x / r below r = up / (up +
    down) and (x - 1) / (r - 1) above, then base + (max_lr - base) scale f with f 1 (triangular), 1 / 2^(cycle - 1)
    (triangular2) or gamma^it (exp_range)."""
    var it = it_in
    comptime if NN_SAB_SCHED:
        it += 1
    var up = args[2]
    var total = up + args[3]
    var ratio = up / total
    var q = Float64(it) / total
    var cycle = floor(1.0 + q)
    var x = 1.0 + q - cycle
    var scale: Float64
    if x <= ratio:
        scale = x / ratio
    else:
        scale = (x - 1.0) / (ratio - 1.0)
    var height = pinned_mul_f64(args[1] - base, scale)
    var mode = Int(args[4])
    if mode == NN_CYCLIC_TRIANGULAR2:
        height = height / identical_pow64(2.0, cycle - 1.0)
    elif mode == NN_CYCLIC_EXP_RANGE:
        height = pinned_mul_f64(height, identical_pow64(args[5], Float64(it)))
    return base + height


@always_inline
def nn_step_spec(sched: Int, lr: Float32, args: List[Float64]) -> LrSpec:
    """THE TABLE SPEC OF A PER-STEP SCHEDULE (lane w662, task O: one body for the fit's rates, `nn_step_lrs`, and a
    standalone schedule object's step, training/schedule_member.mojo `_rate`): linear_warmup LR_LINEAR [warmup_steps,
    total_steps, min_lr (the fit's args[2] is 0: compile never sets it)], warmup_cosine LR_COSINE [warmup_steps,
    total_steps, eta_min], one_cycle LR_ONECYCLE [total_steps, pct_start, div_factor, final_div_factor, linear,
    three_phase]; the rate `lr` is the base (one_cycle's max_lr). The same words nn_step_lrs built in place before."""
    if sched == NN_SCHED_LINEAR_WARMUP:
        return LrSpec(LR_LINEAR, Int(args[0]), Int(args[1]), 0, Float64(lr), args[2], 0.0, 0.0)
    if sched == NN_SCHED_ONE_CYCLE:
        return LrSpec(LR_ONECYCLE, 1 if args[4] != 0.0 else 0, 1 if args[5] != 0.0 else 0, Int(args[0]),
                      Float64(lr), args[2], args[3], args[1])
    return LrSpec(LR_COSINE, Int(args[0]), Int(args[1]), 0, Float64(lr), args[2], 0.0, 0.0)


@always_inline
def nn_cyclic_rate(base: Float64, args: List[Float64], it: Int) raises -> Float32:
    """CyclicLR's rate at its iteration `it` (nn_cyclic_value) rounded once to float32, refused out of float32 range:
    the fit's per-step fill (`nn_step_lrs`) and a standalone CyclicLR's step (lane w662: one body)."""
    var v = nn_cyclic_value(base, args, it)
    if not _finite(v) or v < 0.0 or v > 3.4028234663852886e38:
        raise Error("model fit: the cyclic schedule's rate at step " + String(it + 1) + " is out of float32 range")
    return Float32(v)


def nn_step_lrs(sched: Int, lr: Float32, args: List[Float64], first: Int, count: Int) raises -> List[Float32]:
    """The rates of one-based optimizer steps first .. first + count - 1 of a
    per-step schedule, filled ONCE per fit (lr_table's lr_spec_fill)."""
    var rates = List[Float32](length=max(count, 1), fill=lr)
    if count < 1:
        return rates^
    if sched == NN_SCHED_CYCLIC:
        # lane p090n-optim: cyclic (nn_cyclic_value, one float64 rate a step rounded to float32); lane w662: the
        # rounding and range refusal are nn_cyclic_rate's (one body with a standalone CyclicLR), base hoisted as before
        var base = Float64(lr) if args[0] == -1.0 else args[0]
        for k in range(count):  # driver-loop: over the fit's optimizer steps (once per fit, host scalars)
            rates[k] = nn_cyclic_rate(base, args, first + k - 1)
        return rates^
    if sched == NN_SCHED_ONE_CYCLE:
        var total = Int(args[0])
        if first + count - 1 > total:
            raise Error("ValueError: model fit: one_cycle's total_steps is " + String(total)
                        + " and this fit runs optimizer steps " + String(first) + " to "
                        + String(first + count - 1))
    # lane p090n-optim: warmup_cosine (the public WarmupCosineLR's table: lr t / w over the warmup, then eta_min +
    # (lr - eta_min)(1 + cos(pi (t - w) / (total - w))) / 2, eta_min from total_steps on); lane w662: the spec of
    # every table schedule is nn_step_spec's (one body with a standalone schedule's step)
    var spec = nn_step_spec(sched, lr, args)
    var t0 = first
    comptime if NN_SAB_SCHED:
        t0 += 1
    var r = lr_spec_fill(spec, t0, count, rates.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]())
    if r[0] != 0:
        raise Error("model fit: the schedule's value at step " + String(first + r[1])
                    + " is out of float32 range (status " + String(r[0]) + ")")
    return rates^


struct NnPlateau(Copyable, Movable):
    """torch ReduceLROnPlateau's state (mode 'min', threshold_mode 'rel'):
    the current rate (float64, as torch keeps it), the best metric, the bad
    epochs and the cooldown counter. Four words of the fit state."""
    var lr: Float64
    var best: Float64
    var bad: Int
    var cool: Int

    def __init__(out self, lr: Float64):
        self.lr = lr
        self.best = Float64(1.0e308) * Float64(10.0)  # +inf, torch's mode_worse
        self.bad = 0
        self.cool = 0

    def epoch_end(mut self, metric: Float64, args: List[Float64]):
        """torch's step(metrics): improve test rel(min) a < best (1 - threshold);
        the cooldown zeroes the bad count; past patience the rate becomes
        max(lr factor, min_lr) when that changes it by more than eps. Lane
        w662: the improve test and the reduction are `nn_plateau_better` /
        `nn_plateau_lr` (one body with a standalone ReduceLROnPlateau's step,
        training/schedule_member.mojo); here at mode 'min', threshold_mode
        'rel', compile-time words, so the fit's epoch end does the same work."""
        if nn_plateau_better[False, False](metric, self.best, args[2]):
            self.best = metric
            self.bad = 0
        else:
            self.bad += 1
        if self.cool > 0:
            self.cool -= 1
            self.bad = 0
        if self.bad > Int(args[1]):
            self.lr = nn_plateau_lr(self.lr, args[0], args[4], args[5])
            self.cool = Int(args[3])
            self.bad = 0


@always_inline
def nn_plateau_better[MAX: Bool, ABS: Bool](metric: Float64, best: Float64, threshold: Float64) -> Bool:
    """torch ReduceLROnPlateau's `_is_better` (torch 2.11 lr_scheduler.py:1757-1768): min rel a < best (1 -
    threshold), min abs a < best - threshold, max rel a > best (threshold + 1), max abs a > best + threshold. The mode
    is a compile-time word (the fit's is min / rel; a standalone schedule picks one of four once per step)."""
    comptime if MAX:
        comptime if ABS:
            return metric > best + threshold
        else:
            return metric > pinned_mul_f64(best, threshold + 1.0)
    else:
        comptime if ABS:
            return metric < best - threshold
        else:
            return metric < pinned_mul_f64(best, 1.0 - threshold)


@always_inline
def nn_plateau_lr(lr: Float64, factor: Float64, min_lr: Float64, eps: Float64) -> Float64:
    """torch's `_reduce_lr` of one group: max(lr factor, min_lr), taken only when it changes lr by more than eps."""
    var new_lr = max(pinned_mul_f64(lr, factor), min_lr)
    if lr - new_lr > eps:
        return new_lr
    return lr


# ---------------------------------------------------------------- the step
struct NnLamb(Movable):
    """LAMB's buffers and tensor table, allocated and uploaded once per fit
    (sequence/ops_impl.mojo lamb_step_impl's, per call there). Empty for
    every other optimizer."""
    var on: Bool
    var nt: Int
    var nb: Int
    var tab: List[Float32]
    var U: FP
    var TAB: FP
    var partsA: FP
    var partsB: FP
    var nrm: FP
    var ratio: FP
    var scal: FP

    def __init__[E: Exec](out self, mut ex: E, cfg: OptConfig, offsets: List[Int], n: Int) raises:
        self.on = cfg.kind == NN_OPT_LAMB
        self.nt = 0
        self.nb = 0
        self.tab = List[Float32]()
        self.U = dummy_ptr()
        self.TAB = dummy_ptr()
        self.partsA = dummy_ptr()
        self.partsB = dummy_ptr()
        self.nrm = dummy_ptr()
        self.ratio = dummy_ptr()
        self.scal = dummy_ptr()
        if not self.on:
            return
        # the parameter tensors' offsets, rising strictly from 0 to n (the checkpoint layout's tensors,
        # autograd/model_checkpoint.mojo model_layout; a model the layout does not cover is one tensor)
        var offs = List[Int]()
        offs.append(0)
        for k in range(1, len(offsets)):  # driver-loop: over parameter tensors (description metadata)
            comptime if NN_SAB_LAMB:
                break
            if offsets[k] > offs[len(offs) - 1] and offsets[k] <= n:
                offs.append(offsets[k])
        if offs[len(offs) - 1] < n:
            offs.append(n)
        self.nt = len(offs) - 1
        self.nb = lamb_table(offs, self.tab)
        self.TAB = ex.alloc(len(self.tab))
        ex.upload(self.TAB, FP(unsafe_from_address=Int(self.tab.unsafe_ptr())), len(self.tab))
        self.U = ex.alloc(n)
        self.partsA = ex.alloc(self.nb)
        self.partsB = ex.alloc(self.nb)
        self.nrm = ex.alloc(self.nt)
        self.ratio = ex.alloc(self.nt)
        self.scal = ex.alloc(1)
        var f = List[Float32](length=1, fill=Float32(1.0))
        ex.upload(self.scal, FP(unsafe_from_address=Int(f.unsafe_ptr())), 1)
        ex.sync()
        _ = f^

    def release[E: Exec](mut self, mut ex: E) raises:
        if not self.on:
            return
        ex.sync()
        ex.free(self.U)
        ex.free(self.TAB)
        ex.free(self.partsA)
        ex.free(self.partsB)
        ex.free(self.nrm)
        ex.free(self.ratio)
        ex.free(self.scal)
        self.on = False


def nn_opt_keeps_third(kind: Int, flags: Int) -> Bool:
    """Whether a Sequential fit keeps a third optimizer state buffer (lane stream-fits, 2026-11-25): centered
    RMSprop's momentum buffer (op_opt's p2 slot, s3 below; with momentum 0 it stays 0). The fit uploads and
    downloads it (`optimizer_w_`), the checkpoint saves it, restore_best_weights keeps it; every other optimizer
    has two buffers and allocates nothing for a third."""
    return kind == NN_OPT_RMSPROP and (flags & 1) != 0


def nn_opt_step[E: Exec](
    mut ex: E, cfg: OptConfig, mut st: OptState, t: Int, lr: Float32,
    P: FP, Gr: FP, s1: FP, s2: FP, s3: FP, n: Int, lamb: NnLamb,
) raises:
    """One optimizer step of a Sequential fit: lamb_core for LAMB, else opt_step's
    one OP_OPT launch. The saved buffers are s1 and s2 (optimizer_m_,
    optimizer_v_), and for centered RMSprop s3 (optimizer_w_,
    nn_opt_keeps_third): it keeps its gradient average (op_opt's p4) in s1
    and its momentum buffer in s3."""
    if cfg.kind == NN_OPT_LAMB:
        var bc1 = Float32(1.0)
        var bc2 = Float32(1.0)
        if (cfg.flags & NN_LAMB_BIAS_CORRECTION) != 0:
            # lamb_bias's products, one a step, carried in the fit state (FS_PW1, FS_PW2)
            st.pw1 = ftz(identical_mul(st.pw1, cfg.f1))
            st.pw2 = ftz(identical_mul(st.pw2, cfg.f2))
            bc1 = Float32(1.0) - st.pw1
            bc2 = Float32(1.0) - st.pw2
        lamb_core(ex, P, Gr, s1, s2, lamb.U, lamb.TAB, lamb.partsA, lamb.partsB, lamb.nrm, lamb.ratio, lamb.scal,
                  n, lamb.nt, lamb.nb, cfg.flags, lr, cfg.f1, cfg.f2, cfg.eps, cfg.wd, cfg.f7, bc1, bc2)
    elif cfg.kind == NN_OPT_RMSPROP and (cfg.flags & 1) != 0:
        opt_step(ex, cfg, st, t, lr, P, Gr, s3, s2, s1, n)
    else:
        opt_step(ex, cfg, st, t, lr, P, Gr, s1, s2, s3, n)


# ---------------------------------------------------------------- lane p090n-optim: radam, adadelta, the training words
def nn_radam_scalars(b1: Float32, b2: Float32, t: Int, lr: Float32) -> Tuple[Float32, Float32]:
    """(A, rectified) of RAdam's step t (one-based), torch's _single_tensor_radam in float64 on the host:
    bc1 = 1 - b1^t, bc2 = 1 - b2^t, rho_inf = 2 / (1 - b2) - 1, rho_t = rho_inf - 2 t b2^t / bc2; for rho_t > 5,
    rect = sqrt((rho_t - 4)(rho_t - 2) rho_inf / ((rho_inf - 4)(rho_inf - 2) rho_t)) and A = lr rect sqrt(bc2) / bc1
    (the element body divides by sqrt(v) + eps), else A = lr / bc1 (the unadapted step). Every product that meets
    an addition is pinned; sqrt and division are correctly rounded, so every host gives the same two words.
    The body is autograd/amp_ops.mojo amp_radam_scalars (lane mixed-precision2 moved it there, word for word: the
    GradScaler's device-side prepare reads the same formula with the taken-step count)."""
    return amp_radam_scalars(b1, b2, t, lr)


def nn_opt2_step[E: Exec, NEG: Bool = False](mut ex: E, cfg: OptConfig, t: Int, lr: Float32, P: FP, Gr: FP, s1: FP, s2: FP, n: Int) raises:
    """One RAdam or Adadelta step of a Sequential fit: ONE launch over the flat parameter vector
    (autograd/nn_optim_ops.mojo), the host scalars once a step. s1 and s2 are the saved buffers (optimizer_m_,
    optimizer_v_): RAdam's moments, Adadelta's accumulated update and square average. Lane w703a: the standalone
    optimizers' step over arrays too (sequence/ops_impl.mojo, sequence/opt_resident.mojo); NEG their maximize=True."""
    var a = nn_opt2_args(cfg, t, lr)
    a.p0 = P
    a.p1 = Gr
    a.p2 = s1
    a.p3 = s2
    nn_opt2_launch[E, NEG](ex, cfg.kind, a, n)


def nn_opt2_args(cfg: OptConfig, t: Int, lr: Float32) -> Args:
    """The words of step t of RAdam or Adadelta without its pointers: once a step (a step over a caller's device tensors
    launches once a tensor on them, sequence/opt_resident.mojo opt_resident_step_dev; lane w703a)."""
    var a = Args()
    a.i1 = t
    a.i2 = cfg.flags
    a.f0 = lr
    a.f1 = cfg.f1
    a.f2 = cfg.f2
    a.f3 = cfg.eps
    a.f4 = cfg.wd
    if cfg.kind == NN_OPT_RADAM:
        var sc = nn_radam_scalars(cfg.f1, cfg.f2, t, lr)
        a.f5 = sc[0]
        a.f6 = sc[1]
    a.i3 = 0 if cfg.kind == NN_OPT_RADAM else 1  # (read by the maximize kernel alone)
    return a


@always_inline
def nn_opt2_launch[E: Exec, NEG: Bool](mut ex: E, kind: Int, a: Args, n: Int) raises:
    """The one launch of a RAdam or Adadelta step (NEG: maximize=True) over n words."""
    comptime if NEG:
        ex.launch[OP_NNO_OPT2_NEG](a, n)
    else:
        if kind == NN_OPT_RADAM:
            ex.launch[OP_NNO_RADAM](a, n)
        else:
            ex.launch[OP_NNO_ADADELTA](a, n)


def nn_opt2_kind(kind: Int) -> Bool:
    """Whether the optimizer's step is nn_opt2_step (RAdam, Adadelta)."""
    return kind == NN_OPT_RADAM or kind == NN_OPT_ADADELTA


struct NnTrainLane(Movable):
    """What a Sequential fit does around the optimizer step for compile's training words and this lane's two
    optimizers, resolved ONCE per fit. `on` is False for every fit compiled without max_grad_norm (lamb aside),
    clip_grad_value, accumulation_steps > 1, radam or adadelta: such a fit allocates nothing here and its loop
    takes the step it took before (one Bool test a batch, autograd/model.mojo).

    Per batch, when on (`before_step`): with accumulation_steps k > 1 the batch's gradients join the group's
    accumulator (one launch; none for a group of one batch) and only the group's last batch (every k-th, and the
    epoch's last) steps, with the group's mean gradient; then the clip: clip_grad_norm_ over the model's parameter
    tensors in the contract's order (autograd/optim.mojo clip_tensors_norm: every tensor's norm, then their norm) and
    clip_grad_value_, applied in one launch. The optimizer step counter of a fit with k > 1 is the optimizer steps
    taken, epoch * ceil(n_batches / k) + the group's index + 1 (a function of the position, so a resumed fit
    continues it); with k = 1 it is the batch counter, as before.

    THE CLIP IN ONE ORDER (lane w995, 2026-12-28). The norm was a flat fold of the whole parameter vector
    (OP_AGO_SUMSQ_PART over sqrt(n)-word blocks, then OP_AGO_NORM_ACC's chain), which no other clip of the library
    takes: a bound optimizer's step (sequence/model_live_step.mojo live_clip), the optimizers over arrays and the
    standalone contract (training/IDENTICAL_OPTIMIZER_CONTRACT.md section 3) take torch's own shape, the norm of the
    per-tensor norms, in the contract's leaf and tree order. The fit now calls that one function over the same
    tensor table (`offsets`: the checkpoint layout's tensors, as NnLamb reads them), so `fit` with max_grad_norm
    and the same optimizer bound to the model and stepped by hand give the same words. BITS CHANGE for every fit
    compiled with max_grad_norm, on every column together. Cost a clipped step: three launches (the leaves, one
    thread a tensor, one thread) where the flat fold took two (the blocks, one thread); the table and the nodes
    are made once a fit; nothing is read back, as before. A fit without max_grad_norm launches nothing here."""
    var on: Bool
    var kind_on: Bool
    var accum: Int
    var clip_norm: Float32
    var clip_value: Float32
    var per_epoch: Int
    var A: FP
    var tab: List[Float32]
    var TAB: FP
    var nodes: FP
    var cell: FP
    var nt: Int
    var leaves: Int

    def __init__[E: Exec](
        out self, mut ex: E, kind: Int, clip_norm: Float32, clip_value: Float32, accum: Int, n: Int, n_batches: Int,
        offsets: List[Int],
    ) raises:
        self.kind_on = nn_opt2_kind(kind)
        self.accum = max(accum, 1)
        self.clip_norm = clip_norm
        self.clip_value = clip_value
        self.on = self.kind_on or self.accum > 1 or clip_norm > Float32(0) or clip_value > Float32(0)
        self.per_epoch = (n_batches + self.accum - 1) // self.accum
        self.A = dummy_ptr()
        self.tab = List[Float32]()
        self.TAB = dummy_ptr()
        self.nodes = dummy_ptr()
        self.cell = dummy_ptr()
        self.nt = 0
        self.leaves = 0
        if self.accum > 1:
            self.A = ex.alloc(n)
        if clip_norm > Float32(0):
            # the parameter tensors' offsets, rising strictly from 0 to n (NnLamb's reading of the same list: a
            # model the layout does not cover is one tensor)
            var offs = List[Int]()
            offs.append(0)
            for k in range(1, len(offsets)):  # driver-loop: over parameter tensors (description metadata, once a fit)
                if offsets[k] > offs[len(offs) - 1] and offsets[k] <= n:
                    offs.append(offsets[k])
            if offs[len(offs) - 1] < n:
                offs.append(n)
            self.nt = len(offs) - 1
            self.leaves = clip_tensor_table(offs, self.tab)
            self.TAB = ex.alloc(len(self.tab))
            ex.upload(self.TAB, FP(unsafe_from_address=Int(self.tab.unsafe_ptr())), len(self.tab))
            self.nodes = ex.alloc(self.leaves + self.nt)
            self.cell = ex.alloc(2)
            ex.sync()  # the table's host words are read by the upload: held (self.tab) and landed before the first step

    def release[E: Exec](mut self, mut ex: E) raises:
        if self.accum > 1 or self.clip_norm > Float32(0):
            ex.sync()
        if self.accum > 1:
            ex.free(self.A)
        if self.clip_norm > Float32(0):
            ex.free(self.TAB)
            ex.free(self.nodes)
            ex.free(self.cell)
        self.accum = 1
        self.clip_norm = Float32(0)

    def first_step(self, epoch: Int, consumed: Int) -> Int:
        """The one-based optimizer step of the first group starting at batch `consumed` of `epoch` (k > 1)."""
        return epoch * self.per_epoch + consumed // self.accum + 1

    def step_of(self, epoch: Int, bi: Int) -> Int:
        """The one-based optimizer step that batch `bi` of `epoch` belongs to (k > 1)."""
        return epoch * self.per_epoch + bi // self.accum + 1

    def before_step[E: Exec](mut self, mut ex: E, Gr: FP, n: Int, bi: Int, n_batches: Int) raises -> Bool:
        """The accumulation and the clip of batch `bi` (of n_batches); True when the optimizer steps after it."""
        if self.accum > 1:
            var j = bi % self.accum
            var g = min(self.accum, n_batches - (bi - j))
            if g > 1:
                var a = Args()
                a.p0 = Gr
                a.p1 = self.A
                if j == 0:
                    a.i0 = NNO_ACCUM_FIRST
                elif j < g - 1:
                    a.i0 = NNO_ACCUM_ADD
                else:
                    a.i0 = NNO_ACCUM_FINISH
                    a.f0 = Float32(g)
                ex.launch[OP_NNO_ACCUM](a, n)
            if j < g - 1:
                return False
        var bits = 0
        if self.clip_norm > Float32(0):
            # [total_norm, coef] into the cell, the contract's order (the struct's note); nothing read back
            clip_tensors_norm(ex, Gr, n, self.TAB, self.nodes, self.cell, self.nt, self.leaves, self.clip_norm)
            bits = 1
        if self.clip_value > Float32(0):
            bits |= 2
        if bits != 0:
            var c = Args()
            c.p0 = Gr
            c.p1 = self.cell  # read only with the norm clip (bit 0)
            c.i0 = bits
            c.f0 = self.clip_value
            ex.launch[OP_NNO_CLIP_APPLY](c, n)
        return True
