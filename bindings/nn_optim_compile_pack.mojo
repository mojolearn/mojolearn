# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK of `Sequential.compile`'s optimizer and schedule arguments (lane
nn-optim, 2026-11-23): the optimizer words (flags, f1, f2, eps,
weight_decay, f7) of every optimizer and the schedule's NN_SCHED_ARGS
argument words (autograd/nn_optim.mojo), each argument read once here at
compile and admitted by the one native admission body (nn_optim_admit)
that the fit calls again. Called by bindings/sequential_description_pack.mojo
sequential_compile; nothing here runs in a fit.

compile's positional options (python/mojolearn/_x_sequence_model.py):
  0 loss, 1 optimizer, 2 lr, 3 momentum, 4 nesterov, 5 beta1, 6 beta2,
  7 eps, 8 weight_decay, 9 schedule, 10 step_size, 11 gamma,
  12 huber_delta, 13 tol, 14 n_iter_no_change,
  15 reduction, 16 pos_weight, 17 beta, 18 blank, 19 zero_infinity
  (lanes nn-losses / nn-losses-2: read by sequential_compile),
  20 alpha, 21 centered, 22 lr_decay, 23 initial_accumulator_value,
  24 max_grad_norm, 25 trust_clip, 26 always_adapt,
  27 milestones, 28 T_max, 29 eta_min, 30 T_0, 31 T_mult,
  32 warmup_steps, 33 total_steps, 34 pct_start, 35 anneal_strategy,
  36 div_factor, 37 final_div_factor, 38 three_phase,
  39 factor, 40 patience, 41 threshold, 42 cooldown, 43 min_lr,
  44 cycle_momentum (one_cycle)
  (lane nn-integrate, 2026-11-23: the five loss options sit before the optimizer's).
"""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_setitem, py_type
from bindings.sequential_keys_unpack import sequential_keys
from autograd.nn_optim import (
    NN_OPT_ADAFACTOR, NN_LAMB_BIAS_CORRECTION, NN_LAMB_CLIP, NN_LAMB_GRAD_AVERAGING, NN_SCHED_ARGS, NN_SCHED_COSINE,
    NN_SCHED_LINEAR_WARMUP, NN_SCHED_MULTI_STEP, NN_SCHED_ONE_CYCLE, NN_SCHED_PLATEAU, NN_SCHED_WARM_RESTARTS,
    nn_optim_admit,
)
# lane p090n-optim (2026-12-01)
from autograd.nn_optim import (
    NN_CYCLIC_EXP_RANGE, NN_CYCLIC_TRIANGULAR, NN_CYCLIC_TRIANGULAR2, NN_OPT_ADADELTA, NN_OPT_ADAMAX, NN_OPT_NADAM,
    NN_OPT_RADAM, NN_SCHED_CONSTANT_FACTOR, NN_SCHED_CYCLIC, NN_SCHED_LINEAR, NN_SCHED_POLYNOMIAL,
    NN_SCHED_WARMUP_COSINE, nn_train_admit,
)
from autograd.nn_losses3_ops import NN_IGNORE_INDEX_DEFAULT, NN_MARGIN_P_DEFAULT, nn_loss_admit  # lane p090n-loss2

comptime NN_COMPILE_OPTIONS = 45

# lane p090n-optim: compile's fourth options tuple (bindings/mojolearn/_x_sequence_model.py), the arguments of this
# lane's optimizers, schedules, training words and losses
comptime NN_COMPILE_EXTRA = 21
comptime _X_START_FACTOR = 0
comptime _X_END_FACTOR = 1
comptime _X_TOTAL_ITERS = 2
comptime _X_POWER = 3
comptime _X_BASE_LR = 4
comptime _X_MAX_LR = 5
comptime _X_STEP_SIZE_UP = 6
comptime _X_STEP_SIZE_DOWN = 7
comptime _X_MODE = 8
comptime _X_SCALE_FN = 9
comptime _X_SCALE_MODE = 10
comptime _X_MOMENTUM_DECAY = 11
comptime _X_DECOUPLED = 12
comptime _X_RHO = 13
comptime _X_CLIP_GRAD_VALUE = 14
comptime _X_ACCUMULATION_STEPS = 15
comptime NN_X_LOG_INPUT = 16
comptime NN_X_FULL = 17
comptime NN_X_MARGIN = 18
# lane p090n-loss2: cross_entropy's and nll's ignore_index, multi_margin's p (autograd/nn_losses3_ops.mojo)
comptime NN_X_IGNORE_INDEX = 19
comptime NN_X_P = 20


def _f(b: PythonObject, v: PythonObject) raises -> Float64:
    return Float64(py=py_call(b.float, v))


def _or(b: PythonObject, v: PythonObject, default: Float64) raises -> Float64:
    return default if v is None else _f(b, v)


def _clip_norm(b: PythonObject, v: PythonObject, lamb: Bool) raises -> Float64:
    """max_grad_norm's word (lane p090n-loss2): 'auto' (the default) is timm's 1.0 for lamb and no clip for
    every other optimizer; None and 0 do not clip; a number is the norm (admitted >= 0 by the callers)."""
    if v is None:
        return 0.0
    if py_type(v) is b.str:
        if String(py=py_call(b.str, v)) == "auto":
            return 1.0 if lamb else 0.0
        raise Error("ValueError: max_grad_norm must be a number >= 0, None or 'auto'")
    return _f(b, v)


def _need(b: PythonObject, v: PythonObject, what: String) raises -> Float64:
    if v is None:
        raise Error("ValueError: " + what)
    return _f(b, v)


def nn_optim_compile_words(
    dst: PythonObject, options: PythonObject, optimizer: String, schedule_code: Int, b: PythonObject,
    extra: PythonObject,
) raises:
    """Set dst's flags, f1, f2, eps, weight_decay, f7 and sched_args from
    compile's options, with each optimizer's PyTorch defaults for the
    arguments left None (momentum 0.9 for 'momentum', 0 for rmsprop; eps
    1e-8, adagrad 1e-10, lamb 1e-6, adadelta 1e-6; weight_decay 0, lamb
    0.01), and admit them (autograd/nn_optim.mojo nn_optim_admit).

    `extra` (lane p090n-optim) is compile's fourth tuple (NN_COMPILE_EXTRA
    values: this lane's optimizer, schedule and training arguments), or
    None for a parameter group's words (bindings/nn_pgseq_compile_pack.mojo:
    groups refuse this lane's optimizers and schedules first). With it, the
    training words are admitted and stored as dst['train_words'] when set."""
    if len(options) != NN_COMPILE_OPTIONS:
        raise Error("TypeError: compile takes " + String(NN_COMPILE_OPTIONS) + " option values")
    if extra is not None and len(extra) != NN_COMPILE_EXTRA:
        raise Error("TypeError: compile takes " + String(NN_COMPILE_EXTRA) + " values in its fourth options tuple")
    var nk = sequential_keys()
    var flags = 0
    var f1 = Float64(0.0)
    var f2 = Float64(0.0)
    var f7 = Float64(0.0)
    var eps = _or(b, options[7], 1e-8)
    var wd = _or(b, options[8], 0.0)
    var kind = 0
    if optimizer == "adam" or optimizer == "adamw":
        kind = 1 if optimizer == "adam" else 2
        f1 = _f(b, options[5])
        f2 = _f(b, options[6])
    elif optimizer == "momentum":
        flags = 1 if Bool(py=options[4]) else 0
        f1 = _or(b, options[3], 0.9)
    elif optimizer == "rmsprop":
        kind = 3
        flags = 1 if Bool(py=options[21]) else 0
        f2 = _f(b, options[20])
        f7 = _or(b, options[3], 0.0)
    elif optimizer == "adagrad":
        kind = 4
        eps = _or(b, options[7], 1e-10)
        f1 = _f(b, options[22])
        f2 = _f(b, options[23])
    elif optimizer == "adafactor":
        kind = NN_OPT_ADAFACTOR
        eps = _or(b, options[7], 1.1920928955078125e-7)
    elif optimizer == "lamb":
        kind = 10
        eps = _or(b, options[7], 1e-6)
        wd = _or(b, options[8], 0.01)
        f1 = _f(b, options[5])
        f2 = _f(b, options[6])
        flags = NN_LAMB_GRAD_AVERAGING | NN_LAMB_BIAS_CORRECTION
        if Bool(py=options[25]):
            flags |= 1
        if Bool(py=options[26]):
            flags |= 2
        # lane p090n-loss2: max_grad_norm's default 'auto' is timm's 1.0 here (the documented default before lane
        # p090n-optim), None and 0 do not clip (as before p090n-optim made None mean 1.0)
        f7 = _clip_norm(b, options[24], True)
        if f7 > 0.0:
            flags |= NN_LAMB_CLIP
    # lane p090n-optim: torch.optim.NAdam, Adamax, RAdam and Adadelta, after every older name
    elif optimizer == "nadam" or optimizer == "adamax" or optimizer == "radam":
        kind = NN_OPT_NADAM if optimizer == "nadam" else (NN_OPT_ADAMAX if optimizer == "adamax" else NN_OPT_RADAM)
        f1 = _f(b, options[5])
        f2 = _f(b, options[6])
        if optimizer != "adamax":
            if extra is not None and Bool(py=extra[_X_DECOUPLED]):
                flags = 1
            if optimizer == "nadam":
                f7 = _or(b, extra[_X_MOMENTUM_DECAY], 4e-3) if extra is not None else 4e-3
    elif optimizer == "adadelta":
        kind = NN_OPT_ADADELTA
        eps = _or(b, options[7], 1e-6)
        f2 = _or(b, extra[_X_RHO], 0.9) if extra is not None else 0.9
    var args = List[Float64](length=NN_SCHED_ARGS, fill=0.0)
    if schedule_code == NN_SCHED_MULTI_STEP:
        var ms = options[27]
        if ms is None or len(ms) < 1 or len(ms) > NN_SCHED_ARGS:
            raise Error("ValueError: multi_step needs milestones: 1 to 8 rising epochs")
        for k in range(NN_SCHED_ARGS):  # small-loop(8 milestone words)
            args[k] = _f(b, ms[k]) if k < len(ms) else -1.0
    elif schedule_code == NN_SCHED_COSINE:
        args[0] = _need(b, options[28], "cosine needs T_max (epochs)")
        args[1] = _f(b, options[29])
    elif schedule_code == NN_SCHED_WARM_RESTARTS:
        args[0] = _need(b, options[30], "cosine_warm_restarts needs T_0 (epochs)")
        args[1] = _f(b, options[29])
        args[2] = _f(b, options[31])
    elif schedule_code == NN_SCHED_LINEAR_WARMUP:
        args[0] = _f(b, options[32])
        args[1] = _need(b, options[33], "linear_warmup needs total_steps (optimizer steps)")
    elif schedule_code == NN_SCHED_ONE_CYCLE:
        # lane nn-integrate (2026-11-23): PyTorch's OneCycleLR also cycles the momentum (or Adam's beta1)
        # between 0.85 and 0.95 by default; this schedule cycles the learning rate only, so the default is
        # refused in words rather than giving different results silently
        if Bool(py=options[44]):
            raise Error("ValueError: one_cycle with cycle_momentum=True (PyTorch's default) is not available: "
                        + "this schedule cycles the learning rate only; pass cycle_momentum=False")
        var anneal = String(py=py_call(b.str, options[35]))
        if anneal != "cos" and anneal != "linear":
            raise Error("ValueError: anneal_strategy must be 'cos' or 'linear'")
        args[0] = _need(b, options[33], "one_cycle needs total_steps (optimizer steps)")
        args[1] = _f(b, options[34])
        args[2] = _f(b, options[36])
        args[3] = _f(b, options[37])
        args[4] = 1.0 if anneal == "linear" else 0.0
        args[5] = 1.0 if Bool(py=options[38]) else 0.0
    elif schedule_code == NN_SCHED_PLATEAU:
        # lane p090n-optim: factor defaults to None, ReduceLROnPlateau's 0.1 here (ConstantLR's 1/3 below)
        args[0] = _or(b, options[39], 0.1)
        args[1] = _f(b, options[40])
        args[2] = _f(b, options[41])
        args[3] = _f(b, options[42])
        args[4] = _f(b, options[43])
        args[5] = 1e-8
    # lane p090n-optim: the five schedules of this lane, after every older code (their arguments in `extra`)
    elif schedule_code >= NN_SCHED_LINEAR:
        if extra is None:
            raise Error("ValueError: this schedule is not available with param_groups")
        if schedule_code == NN_SCHED_LINEAR:
            args[0] = _f(b, extra[_X_START_FACTOR])
            args[1] = _f(b, extra[_X_END_FACTOR])
            args[2] = _f(b, extra[_X_TOTAL_ITERS])
        elif schedule_code == NN_SCHED_CONSTANT_FACTOR:
            args[0] = _or(b, options[39], 1.0 / 3.0)
            args[1] = _f(b, extra[_X_TOTAL_ITERS])
        elif schedule_code == NN_SCHED_POLYNOMIAL:
            args[0] = _f(b, extra[_X_TOTAL_ITERS])
            args[1] = _f(b, extra[_X_POWER])
        elif schedule_code == NN_SCHED_CYCLIC:
            if Bool(py=options[44]):
                raise Error("ValueError: cyclic with cycle_momentum=True (PyTorch's default) is not available: "
                            + "this schedule cycles the learning rate only; pass cycle_momentum=False")
            if extra[_X_SCALE_FN] is not None:
                raise Error("TypeError: scale_fn takes a Python function, which a fit cannot call; use "
                            + "mode='triangular', 'triangular2' or 'exp_range'")
            var scale_mode = String(py=py_call(b.str, extra[_X_SCALE_MODE]))
            if scale_mode != "cycle" and scale_mode != "iterations":
                raise Error("ValueError: scale_mode must be 'cycle' or 'iterations'")
            var mode = String(py=py_call(b.str, extra[_X_MODE]))
            var code = -1
            if mode == "triangular":
                code = NN_CYCLIC_TRIANGULAR
            elif mode == "triangular2":
                code = NN_CYCLIC_TRIANGULAR2
            elif mode == "exp_range":
                code = NN_CYCLIC_EXP_RANGE
            else:
                raise Error("ValueError: mode must be 'triangular', 'triangular2' or 'exp_range'")
            args[0] = _or(b, extra[_X_BASE_LR], -1.0)
            if extra[_X_BASE_LR] is not None and args[0] < 0.0:
                raise Error("ValueError: base_lr must be >= 0")
            args[1] = _need(b, extra[_X_MAX_LR], "cyclic needs max_lr")
            args[2] = _f(b, extra[_X_STEP_SIZE_UP])
            args[3] = _or(b, extra[_X_STEP_SIZE_DOWN], args[2])
            args[4] = Float64(code)
            args[5] = _or(b, options[11], 1.0)
        elif schedule_code == NN_SCHED_WARMUP_COSINE:
            args[0] = _f(b, options[32])
            args[1] = _need(b, options[33], "warmup_cosine needs total_steps (optimizer steps)")
            args[2] = _f(b, options[29])
    nn_optim_admit(kind, flags, f1, f2, eps, wd, f7, schedule_code, args)
    # lane p090n-optim: the training words (autograd/nn_optim.mojo NN_TRAIN_MARK), stored only when one is set, so
    # a model compiled without them keeps the options, fit words and checkpoint it had
    if extra is not None:
        var clip_norm = 0.0 if optimizer == "lamb" else _clip_norm(b, options[24], False)
        var clip_value = _or(b, extra[_X_CLIP_GRAD_VALUE], 0.0)
        var acc = extra[_X_ACCUMULATION_STEPS]
        if acc is None or py_type(acc) is b.bool or py_type(acc) is b.float:
            raise Error("TypeError: accumulation_steps must be an integer >= 1")
        var accum_f = _f(b, acc)
        if not (accum_f >= 1.0 and accum_f <= 65536.0 and Float64(Int(accum_f)) == accum_f):
            raise Error("ValueError: accumulation_steps must be a whole number from 1 to 65536")
        nn_train_admit(clip_norm, clip_value, Int(accum_f))
        if clip_norm > 0.0 or clip_value > 0.0 or accum_f > 1.0:
            py_setitem(dst, PythonObject("train_words"),
                       Python.tuple(PythonObject(clip_norm), PythonObject(clip_value), PythonObject(Int(accum_f))))
        # lane p090n-loss2: the loss words (autograd/nn_losses3_ops.mojo NN_LOSS_MARK), stored only when one differs
        # from its default, so a model compiled without them keeps the options, fit words and checkpoint it had.
        # ignore_index None (compile's default) is PyTorch's -100 for cross_entropy and nll; token_cross_entropy masks
        # only when the caller GIVES ignore_index (lane p090n-sambafix: the third word, NN_LOSS_TOKEN_MASK), so a
        # token model compiled without it trains the unmasked head with no scan of its ids
        var ignore = extra[NN_X_IGNORE_INDEX]
        var margin_p = extra[NN_X_P]
        if ignore is not None and (py_type(ignore) is b.bool or py_type(ignore) is b.float or py_type(ignore) is b.str):
            raise Error("TypeError: ignore_index must be an integer or None")
        if margin_p is None or py_type(margin_p) is b.bool or py_type(margin_p) is b.float or py_type(margin_p) is b.str:
            raise Error("TypeError: p must be the integer 1 or 2")
        var ignore_f = Float64(NN_IGNORE_INDEX_DEFAULT) if ignore is None else _f(b, ignore)
        var p_f = _f(b, margin_p)
        nn_loss_admit(ignore_f, p_f)
        var token_mask = 0
        if ignore is not None and py_type(options[0]) is b.str and String(py=options[0]) == "token_cross_entropy":
            token_mask = 1
        if ignore_f != Float64(NN_IGNORE_INDEX_DEFAULT) or p_f != Float64(NN_MARGIN_P_DEFAULT) or token_mask != 0:
            py_setitem(dst, PythonObject("loss_words"),
                       Python.tuple(PythonObject(Int(ignore_f)), PythonObject(Int(p_f)), PythonObject(token_mask)))
    py_setitem(dst, nk[].k_flags, PythonObject(flags))
    py_setitem(dst, nk[].k_f1, PythonObject(f1))
    py_setitem(dst, nk[].k_f2, PythonObject(f2))
    py_setitem(dst, nk[].k_eps, PythonObject(eps))
    py_setitem(dst, nk[].k_weight_decay, PythonObject(wd))
    py_setitem(dst, nk[].k_f7, PythonObject(f7))
    var words = Python.list()
    for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
        _ = py_call(words.append, PythonObject(args[k]))
    py_setitem(dst, nk[].k_sched_args, py_call(b.tuple, words))
