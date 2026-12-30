# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sequence lane's typed entries over `Exec`, moved word for word out of
the Python door (`providers/python/sequence_pyapi.mojo`, lane thin-neural): each `<name>_impl`
takes the call's addresses and integer parameters as `List[Int]` and its
float parameters as `List[Float64]` (the door's `py_ints` / `py_f64s`), and
returns the count the door hands back. `fptr`, `ival` and `fval` here read
those lists with the door's null and range checks. No Python here."""
from std.memory import bitcast
from sequence.perf3_seq_resident_words import seq_resident_words
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt
from sequence.exec_trait import Exec
from sequence.lengths import check_recurrent_lengths
from sequence.ops import OP_THETA_FORECAST
from sequence.prophet_prep import prophet_features_on
from sequence.prophet import OP_PROPHET_GROWTH_FIT, OP_PROPHET_GROWTH_PREDICT, PROPHET_FLAT, PROPHET_LOGISTIC
from sequence.prophet import OP_PROPHET_SLOPE, OP_PROPHET_GROWTH_SLOPE  # lane w1116
from sequence.forecast_interval import OP_VAR_LOGDET
from sequence.ops import TSA2_STL, TSA2_VAR
from sequence.ops import FP, OP_STL, OP_SEG_SUMSQ, OP_LAMB_UPD, OP_LAMB_RATIO, OP_LAMB_BLK, OP_LAMB_SEGFOLD, OP_LAMB_CLIP, OP_LAMB_TRUST, OP_LAMB_APPLY_ALL, OP_THETA, OP_CROSTON, OP_ETS, OP_GARCH, OP_PROPHET_FEATURES, OP_PROPHET_FIT, OP_PROPHET_PREDICT, OP_DIVS, OP_FILL, OP_VAR_DESIGN, OP_COLSCALE, OP_CHOLSOLVE, OP_ROWSCALE, OP_VAR_FORECAST, OP_SUB, OP_SCALE, Args, OPT_ADAGRAD, OPT_ADAM, OPT_ADAMW, OPT_RMSPROP, OPT_SGD, OPT_LION, OPT_SK_ADAM, OPT_SK_SGD, OPT_NADAM
from sequence.recurrent import gemm
from sequence.mlp_fit import MLPNet, MLPStep, MLPStepF32, mlp_fit_step, mlp_predict_step  # lane w951: the step's form
from sequence.mlp import ACT_EXP, LOSS_POISSON  # lane w987
from sequence.mlp_fit import SOLVER_LBFGS
from sequence.mlp_lbfgs import mlp_fit_lbfgs_step
from sequence.recurrent import TASK_CE, TASK_LABELS, TASK_MSE, Net, OptConfig, OptState, RnnOptions, opt_scalars_reach, opt_step
from sequence.rnn_fit import rnn_fit  # lane untangle-nn: the fit loops moved unchanged to sequence/rnn_fit.mojo
from sequence.rnn_fit import rnn_fit_stream  # lane stream-fits
from autograd.batch_source import (
    BATCH_SOURCE_FIT_WORDS, batch_source_fit_held, batch_source_check_classes, batch_source_class_counts,
    RNN_STREAM_BALANCED,
)
from autograd.rules_recurrent import AutogradRnnStep, rnn_predict, rnn_predict_options
from autograd.route_ops import moe_tape_train_step
from autograd.profile import ag_profile_on, ag_profile_report, ag_profile_reset
from autograd.profile import ag_profile_fit_begin, ag_profile_fit_end
from autograd.nn_optim import NN_OPT_ADADELTA, NN_OPT_RADAM, nn_opt2_step  # lane w703a: RAdam, Adadelta over arrays
from sequence.ets import ets_final_width, ets_scratch
from sequence.ets_forms import OP_ETS_FORECAST_FORMS, ets_form
from sequence.ets_wide import ets_wide_applies
from sequence.ets_wide_impl import ets_wide_fits
from core.host_predict_threads import host_list_ptr
from sequence.ops import OP_ETS_FORECAST, OP_STL_STRENGTH
from sequence.garch import GARCH_GRID, GARCH_GRID_N, garch_general_words, garch_nm_words, garch_snap_words
from sequence.garch_spec import OP_GARCH_LAW, GarchSpec
from sequence.garch_words import GARCH_DIST_COUNT, GARCH_DIST_NORMAL
from sequence.adafactor import af_col_floats, af_elements
from sequence.adafactor_update import adafactor_core
from std.os import getenv as _getenv_seq
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU

#: lane apple-fast-gap-optim (2026-10-03, docs/apple-fast/notes/gap-optim.md@d1c4050591),
#: FAST + Apple only. Skipped fills, no bit moves:
#:  MOJOLEARN_AF_FAST_NOFILL: Adafactor's P, G and variance buffers are bound
#:    by their upload (`Exec.bind`), not zero filled first.
#:  MOJOLEARN_LN_FAST_NOFILL: LayerNorm's x and dy likewise (sequence/layer_ops_impl.mojo).
comptime _PY_APPLE_FAST = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
#: AF_FAST_NOFILL OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-05, rab10-afnofill): adafactor 393.2 -> 380.1 ms, digest identical
#: A == B. KEEP: the FAST + Apple default since then. No conflict with
#: AF_FAST_RESIDENT (also a default): the resident step does not go through
#: `adafactor_step_impl`'s per-call path, so with RESIDENT on the Adafactor
#: class no longer reaches it; NOFILL covers the RESIDENT_OFF rollback.
#: Every other build (IDENTICAL, FAST off Apple) keeps the alloc + upload form.
# TOMBSTONE: MOJOLEARN_AF_FAST_NOFILL_OFF (superseded: AF_FAST_NOFILL won M3 rab10-afnofill 393.2 -> 380.1 ms, digest
# identical) deleted 2026-11-15 by lane/expdel-04-neural; code recoverable at 4ebe87a042.
# Restore: git apply experiments/removed/MOJOLEARN_AF_FAST_NOFILL_OFF.patch
comptime AF_NOFILL = _PY_APPLE_FAST
# (LN_FAST_NOFILL, its outcome and its tombstone went with layer_norm_impl to sequence/layer_ops_impl.mojo; audit w981a)


# fptr, iptr, ival, fval, net_of and rnn_lengths_of: moved unchanged to the leaf sequence/ops_args.mojo (sub-lane
# split-stack-nn: the estimators' admission reads its words without compiling these kernels)
from sequence.ops_args import fptr, iptr, ival, fval, net_of, rnn_lengths_of


def opt_of[OPT2: Bool = False](ip: List[Int], at: Int, fp: List[Float64], fat: Int) raises -> OptConfig:
    """The optimizer words of a request. OPT2 (lane w703a): RAdam's or Adadelta's (autograd/nn_optim.mojo), whose step
    op_opt has no arm for; every other request is refused those kinds as before."""
    var kind = ival(ip, at)
    comptime if OPT2:
        if kind != NN_OPT_RADAM and kind != NN_OPT_ADADELTA:
            raise Error("sequence: unknown optimizer kind " + String(kind))
    else:
        if kind < OPT_SGD or kind > OPT_NADAM or kind == OPT_SK_ADAM or kind == OPT_SK_SGD:
            raise Error("sequence: unknown optimizer kind " + String(kind))
    return OptConfig(kind, ival(ip, at + 1), fval(fp, fat), fval(fp, fat + 1), fval(fp, fat + 2),
                     fval(fp, fat + 3), fval(fp, fat + 4))


def rnn_fit_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64],
                          x_device: Bool = False, y_device: Bool = False, vx_device: Bool = False,
                          vy_device: Bool = False) raises -> Int:
    """addrs = [X, y, params (in/out), losses, lrs (, lengths)];
    ip = [cell, D, H, L, O, task, N, T, epochs, bs, opt_kind, opt_flags,
    shuffle, seed_lo, seed_hi]; fp = [f1, f2, eps, weight_decay, f7,
    initial_accumulator]. Lane cpu4-python: no order or step arrays cross
    in; `rnn_fit` builds each epoch's order on the executor (losses and lrs
    hold epochs * ceil(N / bs) words). The optional sixth address holds N
    float32 sequence lengths (rnn_lengths_of; 0 = none). The optional
    seventh address (lane alm-neural, 2026-11-24) holds the fit loop's
    record words (sequence/fit_loop_words.mojo; 0 = none).

    THE STREAMED FORM (lane stream-fits, 2026-11-25; fit(source=), partial_fit(source=)): the options form's
    28 integers, then the batch source's words (autograd/batch_source.mojo batch_source_fit_words: the address of
    the source the handle's owner keeps in the door's image, and max_steps the most steps to run; lane
    w3i11-source-keep) and the stream flags (RNN_STREAM_BALANCED; lane stream-fits-2); 18 addresses: the options
    form's 16 (X and y 0: the source holds the rows), the estimator's saved source part (SOURCE_PART_WORDS int64
    words, out) and the position (RNN_STREAM_POSITION_WORDS int64 words, out: the consumed (epoch, batch) and the
    steps run). The source stands at the position to train from (the door seeks it) and is trained here in place
    by sequence/recurrent.mojo rnn_fit_stream, never opened or closed; ip[6] N is unused and ip[7] T is the padded
    length. Sample weights and h_0 / c_0 are per record (src.n rows)."""
    var streamed = len(ip) == 16 + RNN_FIT_OPTION_INTS + BATCH_SOURCE_FIT_WORDS
    var extended = len(ip) == 15 + RNN_FIT_OPTION_INTS or streamed
    if streamed:
        if len(addrs) != 18 or len(fp) != 6 + RNN_FIT_OPTION_FLOATS:
            raise Error("rnn_fit: the streamed form requires 18 addresses, the options form's words and the "
                        + "source's words")
    elif extended:
        if len(addrs) != 16 or len(fp) != 6 + RNN_FIT_OPTION_FLOATS:
            raise Error("rnn_fit: the options form requires 16 addresses, 28 integer and 9 float parameters")
    elif (len(addrs) < 5 or len(addrs) > 7) or len(ip) != 15 or len(fp) != 6:
        raise Error("rnn_fit: requires 5 (to 7) addresses, 15 integer and 6 float parameters")
    var x_addr = addrs[0]
    var y_addr = addrs[1]
    var p_addr = addrs[2]
    var losses_addr = addrs[3]
    var lrs_addr = addrs[4]
    var net = net_of(ip)
    if extended:
        net.dirs = ival(ip, 15)
    var task = ival(ip, 5)
    var N = ival(ip, 6)
    var T = ival(ip, 7)
    var epochs = ival(ip, 8)
    var bs = ival(ip, 9)
    var shuffle = ival(ip, 12) != 0
    var seed = (UInt64(ival(ip, 14)) << 32) | UInt64(ival(ip, 13))
    if task != TASK_MSE and task != TASK_CE and task != TASK_LABELS:
        raise Error("rnn_fit: task must be 0 (mse), 1 (cross-entropy) or 2 (a logistic output a label)")
    if task == TASK_CE and net.O < 2:
        raise Error("rnn_fit: cross-entropy needs at least two classes")
    # The sample indices of the order stay below N < 2^24, so the float32
    # order the device gathers with is exact.
    if N < 1 or T < 1 or epochs < 1 or bs < 1 or N >= 16777216 or epochs * N >= 2147483647:
        raise Error("rnn_fit: N, T, epochs and batch size must be >= 1, N < 2^24 and epochs * N < 2^31 - 1")
    if ival(ip, 13) < 0 or ival(ip, 14) < 0:
        raise Error("rnn_fit: the seed words must be non-negative 32-bit values")
    var cfg = opt_of(ip, 10, fp, 0)
    if streamed:
        # lane stream-fits: the kept source's words (lane w3i11-source-keep: its address, used in place)
        var words = List[Int]()
        for k in range(BATCH_SOURCE_FIT_WORDS):  # small-loop(the source words)
            words.append(ival(ip, 15 + RNN_FIT_OPTION_INTS + k))
        var flags = ival(ip, 15 + RNN_FIT_OPTION_INTS + BATCH_SOURCE_FIT_WORDS)
        if flags < 0 or flags > RNN_STREAM_BALANCED:
            raise Error("rnn_fit: damaged stream flags")
        if addrs[16] == 0 or addrs[17] == 0:
            raise Error("rnn_fit: damaged batch source words")
        var held = batch_source_fit_held(words)
        var kept = held[0]
        var total = held[1]
        ref src = kept[]
        # 'balanced' class weights (the run side's one admission read of the targets counts them)
        var balanced_words = List[Float32](length=max(1, net.O), fill=Float32(0))
        var opts_s = rnn_fit_options_of(addrs, ip, fp, net, task, src.n, T, epochs, True)
        opts_s.labels = task == TASK_LABELS
        # every option of the array fit runs (lanes fable-finalize, stream-fits-2; sequence/recurrent.mojo
        # rnn_fit_stream): weights and initial states per record, validation, early stopping and restore_best
        # on the passes over the source
        if (opts_s.patience > 0 or opts_s.restore) and opts_s.nv == 0:
            raise Error("ValueError: fit(source=): early stopping and restore_best monitor validation_data")
        if opts_s.nv > 0 and opts_s.patience > 0 and opts_s.epochs < 1:
            raise Error("rnn_fit: damaged validation curve words")
        if task == TASK_CE:
            if flags == RNN_STREAM_BALANCED:
                if opts_s.has_cw:
                    raise Error("rnn_fit: class_weight is either 'balanced' or given")
                var counts = batch_source_class_counts(src, net.O, opts_s.seq_out, "fit(source=)")
                var counted = 0
                for c in range(net.O):  # small-loop(classes)
                    counted += counts[c]
                for c in range(net.O):  # small-loop(classes)
                    if counts[c] == 0:
                        raise Error("ValueError: class_weight='balanced' needs every class in the source's "
                                    + "targets; class " + String(c) + " has none")
                    # scikit-learn's compute_class_weight('balanced'), narrowed to float32 as the array fit's
                    balanced_words[c] = Float32(Float64(counted) / (Float64(net.O) * Float64(counts[c])))
                # weights all 1 (every class equally often) are no weights, as the array fit's plan has it
                var ones = True
                for c in range(net.O):  # small-loop(classes)
                    ones = ones and balanced_words[c] == Float32(1.0)
                if not ones:
                    opts_s.has_cw = True
                    opts_s.cw = FP(unsafe_from_address=Int(balanced_words.unsafe_ptr()))
            else:
                batch_source_check_classes(src, net.O, "fit(source=)")
        elif flags == RNN_STREAM_BALANCED:
            raise Error("ValueError: class_weight is for classifiers")
        var profile_s = ag_profile_fit_begin()
        rnn_fit_stream[AutogradRnnStep](ex, net, task, src, total, T, seed, fptr(p_addr, "params"),
                                        fptr(losses_addr, "losses"), fptr(lrs_addr, "lrs"), cfg, fval(fp, 5),
                                        addrs[6], opts_s, addrs[16], addrs[17])
        if profile_s:
            ag_profile_fit_end("rnn_fit_stream cell=" + String(ival(ip, 0)))
        _ = balanced_words^  # read through opts_s.cw by the fit above
        return net.n_params()
    var lengths = rnn_lengths_of(addrs[5] if len(addrs) >= 6 else 0, N, T, "fit")
    var loop_words = addrs[6] if len(addrs) >= 7 else 0
    var opts = RnnOptions()
    if extended:
        opts = rnn_fit_options_of(addrs, ip, fp, net, task, N, T, epochs, Bool(lengths), vx_device, vy_device)
    opts.labels = task == TASK_LABELS
    var rows = N * (T if opts.seq_out else 1)
    if task == TASK_CE and not y_device:
        # (lane w1121) a y READ IN PLACE in the image's member store holds the words the core's own encoder put
        # there (or its device cast of them, core/member_device_io.mojo `member_y_floats`), so there is nothing to
        # bring home and admit here, as MLP_FIT's device-store target has none
        var y = fptr(y_addr, "y")
        for i in range(rows):  # admission: one comparison per label on the host, before any launch
            var v = Int(y.unsafe_load(i))
            if v < 0 or v >= net.O or Float32(v) != y.unsafe_load(i):
                raise Error("rnn_fit: a label is not a class index below the class count")
    # MOJOLEARN_AG_PROFILE (lane ag-pass5-gemm): this fit's launch profile,
    # counted by the executor, printed after it (the MLP trainer's table;
    # the recurrent fit used to count its launches and print nothing)
    var profile = ag_profile_fit_begin()
    # the backward runs on the tape (AutogradRnnStep)
    # TOMBSTONE: MOJOLEARN_AUTOGRAD_RNN_OFF (hand glue, superseded by the tape) deleted 2026-10-19 by e88ae4e38; code recoverable at e88ae4e38^.
    # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_RNN_OFF.patch
    if x_addr < 0 and not x_device:
        raise Error("rnn_fit: a device-store X needs the device image's dispatch")
    if y_addr < 0 and not y_device:
        raise Error("rnn_fit: a device-store y needs the device image's dispatch, beside an X there")
    rnn_fit[AutogradRnnStep](ex, net, task, fptr(x_addr, "X"), fptr(y_addr, "y"), N, T, epochs, bs, shuffle, seed,
                             fptr(p_addr, "params"), fptr(losses_addr, "losses"), fptr(lrs_addr, "lrs"), cfg, fval(fp, 5), lengths,
                             loop_words, x_device, opts, y_device)
    if profile:
        ag_profile_fit_end("rnn_fit cell=" + String(ival(ip, 0)))
    return net.n_params()


#: Lane rnn-parity: the option words rnn_fit's options form appends (RnnOptions; xseq_run_rnn_fit writes them):
#: ints [dirs, seq_out, no_bias, has_sw, sw_steps, has_cw, has_h0, has_c0, nv, patience, restore, has_vl,
#: has_state], floats [dropout, clip_grad_norm, tol], addresses after lengths and loop_words [sw, cw, h0, c0, vx,
#: vy, vl, vcurve, state] (0 for what is absent).
comptime RNN_FIT_OPTION_INTS = 13
comptime RNN_FIT_OPTION_FLOATS = 3
#: rnn_predict's options form: after the lengths word, [dirs, seq_out, has_h0, has_c0, want_state, h0, c0,
#: state_h, state_c] (addresses as words, 0 when absent).
comptime RNN_PREDICT_OPTION_INTS = 9


def _bit(ip: List[Int], i: Int, what: String) raises -> Bool:
    var v = ival(ip, i)
    if v != 0 and v != 1:
        raise Error("rnn options: " + what + " must be 0 or 1")
    return v == 1


def _admit_weights(p: FP, n: Int, what: String) raises:
    """Every weight finite and >= 0, and at least one > 0 (one comparison per weight, before any launch)."""
    var positive = False
    for i in range(n):  # admission: one comparison per weight on the host, before any launch
        var v = p.unsafe_load(i)
        if v != v or v < Float32(0.0) or v > Float32(3.4028234663852886e38):
            raise Error("ValueError: " + what + " must be finite and non-negative")
        positive = positive or v > Float32(0.0)
    if not positive:
        raise Error("ValueError: " + what + " must have a positive total")


def rnn_fit_options_of(addrs: List[Int], ip: List[Int], fp: List[Float64], net: Net, task: Int, N: Int, T: Int,
                       epochs: Int, has_lens: Bool, vx_device: Bool = False,
                       vy_device: Bool = False) raises -> RnnOptions:
    """The RnnOptions of rnn_fit's options form, with their refusals. `vx_device` / `vy_device` (lane w1121a): the
    validation words at `addrs[11]` / `addrs[12]` are addresses of the image's member store, which the device
    dispatch resolved from a slot word (sequence/seq_x_slot.mojo), so the fit reads those rows where they lie."""
    var o = RnnOptions()
    o.vx_device = vx_device
    o.vy_device = vy_device
    var b = 15
    if net.dirs != 1 and net.dirs != 2:
        raise Error("ValueError: rnn_fit: the directions must be 1 or 2")
    o.seq_out = _bit(ip, b + 1, "output")
    o.no_bias = _bit(ip, b + 2, "bias")
    o.has_sw = _bit(ip, b + 3, "sample_weight")
    o.sw_steps = _bit(ip, b + 4, "sample_weight per step")
    o.has_cw = _bit(ip, b + 5, "class_weight")
    o.has_h0 = _bit(ip, b + 6, "h_0")
    o.has_c0 = _bit(ip, b + 7, "c_0")
    o.nv = ival(ip, b + 8)
    o.patience = ival(ip, b + 9)
    o.restore = _bit(ip, b + 10, "restore_best")
    o.has_vl = _bit(ip, b + 11, "validation lengths")
    o.has_state = _bit(ip, b + 12, "optimizer state")
    o.dropout = fval(fp, 6)
    o.clip = fval(fp, 7)
    o.tol = fval(fp, 8)
    o.epochs = epochs
    if not (o.dropout >= Float32(0.0) and o.dropout < Float32(1.0)):
        raise Error("ValueError: dropout must be in [0, 1)")
    if not (o.clip >= Float32(0.0)) or not (o.tol >= Float32(0.0)):
        raise Error("ValueError: clip_grad_norm and tol must be >= 0")
    if o.nv < 0 or o.nv >= 16777216 or o.patience < 0:
        raise Error("ValueError: the validation rows and n_iter_no_change must be >= 0")
    if o.sw_steps and not (o.has_sw and o.seq_out):
        raise Error("ValueError: sample_weight per step needs output='sequence'")
    if o.has_cw and task != TASK_CE:
        raise Error("ValueError: class_weight is for classifiers")
    if o.has_c0 and not o.has_h0:
        raise Error("ValueError: c_0 needs h_0")
    if o.has_c0 and net.cell != 2:
        raise Error("ValueError: c_0 is the LSTM's cell state")
    if o.nv > 0 and o.has_h0:
        raise Error("ValueError: validation with h_0 is not carried: validate from zero states")
    if o.nv > 0 and o.has_vl != has_lens:
        raise Error("ValueError: give lengths for both the training and the validation sequences, or for neither")
    var S = T if o.seq_out else 1
    if o.has_sw:
        o.sw = fptr(addrs[7], "sample_weight")
        _admit_weights(o.sw, N * S if o.sw_steps else N, "sample_weight")
    if o.has_cw:
        o.cw = fptr(addrs[8], "class_weight")
        _admit_weights(o.cw, net.O, "class_weight")
    if o.has_h0:
        o.h0 = fptr(addrs[9], "h_0")
        if o.has_c0:
            o.c0 = fptr(addrs[10], "c_0")
    if o.nv > 0:
        o.vx = fptr(addrs[11], "validation X")
        o.vy = fptr(addrs[12], "validation y")
        if o.has_vl:
            _ = rnn_lengths_of(addrs[13], o.nv, T, "validation")
            o.vl = fptr(addrs[13], "validation lengths")
        o.vcurve = fptr(addrs[14], "validation curve")
        if task == TASK_CE and not vy_device:
            # (lane w1121a) validation labels IN A SLOT are this fit's own words: the member gathered them on the
            # device out of the target it already admitted there, so there is nothing to read back and compare
            for i in range(o.nv * S):  # admission: one comparison per validation label
                var v = Int(o.vy.unsafe_load(i))
                if v < 0 or v >= net.O or Float32(v) != o.vy.unsafe_load(i):
                    raise Error("ValueError: a validation label is not one of the fitted classes")
    if o.has_state:
        o.state = fptr(addrs[15], "optimizer state")
    return o


def rnn_predict_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], x_device: Bool = False) raises -> Int:
    """addrs = [X, params, out, seq (ignored unless want_seq)], optionally
    followed by the resident-block words (sequence/perf3_seq_resident_words.mojo);
    ip = [cell, D, H, L, O, task, N, T, chunk, want_seq (, lengths address:
    N float32 sequence lengths, 0 = none)]. (lane w1152) An `out` (audit w1152a: or a `seq`, or a final
    state) below 0 is THE FOLD X WORD of a hand-off slot, where that answer is left (autograd/rules_recurrent.mojo
    `_rnn_given`); the device image's member alone gives one."""
    var extended = len(ip) == 11 + RNN_PREDICT_OPTION_INTS
    if len(ip) != 10 and len(ip) != 11 and not extended:
        raise Error("rnn_predict: requires 4 addresses and 10 (or 11, or 20) integer parameters")
    var resident = seq_resident_words(addrs, 4, "rnn_predict")
    var x_addr = addrs[0]
    var p_addr = addrs[1]
    var out_addr = addrs[2]
    var seq_addr = addrs[3]
    var net = net_of(ip)
    var task = ival(ip, 5)
    var N = ival(ip, 6)
    var T = ival(ip, 7)
    var chunk = ival(ip, 8)
    var want = ival(ip, 9) != 0
    if N < 1 or T < 1 or chunk < 1 or N >= 16777216:
        raise Error("rnn_predict: N, T and chunk must be >= 1 and N < 2^24")
    var seq = fptr(seq_addr, "seq") if want else fptr(out_addr, "out")
    var lengths = rnn_lengths_of(ip[10] if len(ip) >= 11 else 0, N, T, "predict")
    if x_addr < 0 and not x_device:
        raise Error("rnn_predict: a device-store X needs the device image's dispatch")
    if extended:
        # lane rnn-parity: directions, every step's head, initial states, final states
        net.dirs = ival(ip, 11)
        if net.dirs != 1 and net.dirs != 2:
            raise Error("ValueError: rnn_predict: the directions must be 1 or 2")
        var o = RnnOptions()
        o.seq_out = _bit(ip, 12, "output")
        o.has_h0 = _bit(ip, 13, "h_0")
        o.has_c0 = _bit(ip, 14, "c_0")
        var want_state = _bit(ip, 15, "state")
        if o.has_h0:
            o.h0 = fptr(ival(ip, 16), "h_0")
            if o.has_c0:
                o.c0 = fptr(ival(ip, 17), "c_0")
        var sh = fptr(ival(ip, 18), "state h") if want_state else fptr(out_addr, "out")
        var sc = fptr(ival(ip, 19), "state c") if want_state and net.cell == 2 else fptr(out_addr, "out")
        if want:
            seq = fptr(seq_addr, "seq")
        rnn_predict_options(ex, net, task, o, fptr(x_addr, "X"), N, T, fptr(p_addr, "params"), fptr(out_addr, "out"),
                            seq, want, chunk, resident, lengths, x_device, sh, sc, want_state)
        return N * net.O
    rnn_predict(ex, net, task, fptr(x_addr, "X"), N, T, fptr(p_addr, "params"),
                fptr(out_addr, "out"), seq, want, chunk, resident, lengths, x_device)
    return N * net.O


def opt_slots(cfg: OptConfig) -> Tuple[Bool, Bool, Bool]:
    """Which of state1, state2, state3 `sequence/ops.mojo::op_opt` reads or
    writes for this configuration; the others are neither uploaded nor
    downloaded (lane py-sequence)."""
    var k = cfg.kind
    if k == OPT_SGD:
        return (cfg.f1 != Float32(0.0), False, False)
    if k == OPT_RMSPROP:
        return (cfg.f7 > Float32(0.0), True, (cfg.flags & 1) != 0)
    if k == OPT_ADAGRAD:
        return (False, True, False)
    if k == OPT_LION:
        return (True, False, False)
    # Adam, AdamW, Adamax, NAdam (and RAdam, Adadelta: autograd/nn_optim_ops.mojo's s1, s2)
    return (True, True, False)


def opt_step_impl[E: Exec, NEG: Bool = False, OPT2: Bool = False](
    mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """One optimizer step over a flat float32 buffer, in place.
    addrs = [params, grads, state1, state2, state3 (, scalars)];
    ip = [n, kind, flags, t (, t0)]; fp = [lr, f1, f2, eps, weight_decay, f7].
    `scalars` (float32[3]: beta1^t0, beta2^t0, NAdam's mu product) is the
    host scalars' running state after step t0 (t0 = 0: not yet run, the
    buffer is ignored); the call advances it through step t and writes it
    back, so a caller that passes it every step pays O(1) per step. Without
    it, or with t0 < t - 1, the steps t0 + 1 .. t - 1 are replayed (the
    state is a function of t alone, so both give the same bits). Only the
    state slots the kind uses cross the host-device boundary. OPT2 (lane
    w703a): RAdam and Adadelta, whose step is autograd/nn_optim.mojo
    nn_opt2_step (its scalars are powers of t: nothing carried)."""
    if len(addrs) < 5 or len(addrs) > 6 or len(ip) != len(addrs) - 1 or len(fp) != 6:
        raise Error("optimizer_step: requires 5 (or 6) addresses, 4 (or 5) integer and 6 float parameters")
    var p_addr = addrs[0]
    var g_addr = addrs[1]
    var n = ival(ip, 0)
    var t = ival(ip, 3)
    if n < 1 or t < 1:
        raise Error("optimizer_step: n and the one-based step t must be >= 1")
    var cfg = opt_of[OPT2](ip, 1, fp, 1)
    var st = OptState()
    var k0 = 1
    var carry = len(addrs) == 6
    var sc = fptr(addrs[5], "scalars") if carry else fptr(p_addr, "params")
    if carry:
        var t0 = ival(ip, 4)
        if t0 < 0 or t0 >= t:
            raise Error("optimizer_step: the scalars' step t0 must satisfy 0 <= t0 < t")
        if t0 > 0:
            st.pw1 = sc.unsafe_load(0)
            st.pw2 = sc.unsafe_load(1)
            st.mu_prod = sc.unsafe_load(2)
            k0 = t0 + 1
    opt_scalars_reach(cfg, st, k0, t)
    var used = opt_slots(cfg)
    var hp = fptr(p_addr, "params")
    # `bind`: the host column updates the caller's arrays in place (OP_OPT
    # never writes the gradient slot); the device uploads copies. A slot
    # the kind never touches is not bound: the element body never
    # dereferences it, so it is handed the params buffer.
    var P = ex.bind(hp, n)
    var G = ex.bind(fptr(g_addr, "grads"), n)
    var h1 = fptr(addrs[2], "state1") if used[0] else hp
    var h2 = fptr(addrs[3], "state2") if used[1] else hp
    var h3 = fptr(addrs[4], "state3") if used[2] else hp
    var s1 = ex.bind(h1, n) if used[0] else P
    var s2 = ex.bind(h2, n) if used[1] else P
    var s3 = ex.bind(h3, n) if used[2] else P
    # NEG (lane w661, task O): maximize=True's compile-time variant, chosen by the caller once per optimizer
    comptime if OPT2:
        nn_opt2_step[E, NEG](ex, cfg, t, fval(fp, 0), P, G, s1, s2, n)
    else:
        opt_step[E, NEG](ex, cfg, st, t, fval(fp, 0), P, G, s1, s2, s3, n)
    # the copies share one wait (apple2)
    ex.download_async(hp, P, n)
    if used[0]:
        ex.download_async(h1, s1, n)
    if used[1]:
        ex.download_async(h2, s2, n)
    if used[2]:
        ex.download_async(h3, s3, n)
    ex.sync()
    if carry:
        sc.unsafe_store(0, st.pw1)
        sc.unsafe_store(1, st.pw2)
        sc.unsafe_store(2, st.mu_prod)
    return n


def stl_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """STL over a batch of series (`sequence/stl.mojo`).
    addrs = [y (B, n), season, trend, weights, resid (each B, n, written)];
    ip = [B, n, period, seasonal, trend, low_pass, degrees (s + 2 t + 4 l),
    seasonal_jump, trend_jump, low_pass_jump, inner_iter, outer_iter]."""
    if len(addrs) != 5 or len(ip) != 12:
        raise Error("stl: requires 5 addresses and 12 integer parameters")
    stl_check(ip)
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    comptime if TSA2_STL:
        # lane/apple-fast-tsa2: the passes as one thread per point over the
        # batch (sequence/stl_grid.mojo), the inner iterations queued, one
        # wait. Jump 1 everywhere and no robust outer pass (the board's
        # configuration); anything else keeps the one-thread-per-series op.
        from sequence.ops_impl_fast import _stl_grid_impl
        var np_ = ival(ip, 2)
        if (ival(ip, 7) == 1 and ival(ip, 8) == 1 and ival(ip, 9) == 1
                and ival(ip, 11) == 0 and n >= 2 * np_):
            return _stl_grid_impl(ex, addrs, B, n, np_, ival(ip, 3), ival(ip, 4), ival(ip, 5), ival(ip, 6), ival(ip, 10))
    var a = stl_launch(ex, addrs[0], ip)
    # the outputs' copies behind one wait, here and in every fit below (a `download` waits by itself)
    ex.download_async(fptr(addrs[1], "output"), a.p1, B * n)
    ex.download_async(fptr(addrs[2], "output"), a.p2, B * n)
    ex.download_async(fptr(addrs[3], "output"), a.p3, B * n)
    ex.download_async(fptr(addrs[4], "output"), a.p4, B * n)
    ex.sync()
    return B * n


def stl_strength_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """The seasonal strength of each series, max(0, 1 - var(resid) / var(season + resid)) of its decomposition
    (`sequence/stl.mojo` `op_stl_strength`; Wang, Smith and Hyndman 2006): addrs = [y (B, n), strength (B) out], ip as
    `stl_impl`. The components stay where the passes wrote them; B words come back."""
    if len(addrs) != 2 or len(ip) != 12:
        raise Error("stl strength: requires 2 addresses and 12 integer parameters")
    stl_check(ip)
    var B = ival(ip, 0)
    var a = stl_launch(ex, addrs[0], ip)
    a.p7 = ex.alloc(B)
    ex.launch[OP_STL_STRENGTH](a, B)
    ex.download(fptr(addrs[1], "strength"), a.p7, B)
    return B


def stl_check(ip: List[Int]) raises:
    """`stl_impl`'s twelve words, refused where the smoothers do not take them. Once per call."""
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var np_ = ival(ip, 2)
    if B < 1 or n < 1:
        raise Error("stl: at least one series of at least one observation")
    if np_ < 2:
        raise Error("stl: period must be a positive integer >= 2")
    for k in range(3, 6):
        var v = ival(ip, k)
        if v < 3 or v % 2 == 0:
            raise Error("stl: seasonal, trend and low_pass must be odd integers >= 3")
    if ival(ip, 4) <= np_ or ival(ip, 5) <= np_:
        raise Error("stl: trend and low_pass must exceed the period")
    var degs = ival(ip, 6)
    if degs < 0 or degs > 7:
        raise Error("stl: every degree must be 0 or 1")
    for k in range(7, 10):
        if ival(ip, k) < 1:
            raise Error("stl: every jump must be a positive integer")
    if ival(ip, 10) < 1 or ival(ip, 11) < 0:
        raise Error("stl: inner_iter must be >= 1 and outer_iter >= 0")


def stl_launch[E: Exec](mut ex: E, y_address: Int, ip: List[Int]) raises -> Args:
    """The decomposition of the series at `y_address` queued, one element a series; the words `op_stl` ran on, its
    outputs in p1 .. p4 (season, trend, weights, resid)."""
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var np_ = ival(ip, 2)
    var degs = ival(ip, 6)
    var n2 = n + 2 * np_
    var y = ex.alloc(B * n)
    ex.take(y, fptr(y_address, "y"), B * n)  # (lane w1180c: host words, or the slot a word below 0 names)
    var outs = List[FP]()
    for _ in range(4):
        outs.append(ex.alloc(B * n))
    var work = ex.alloc(B * 5 * n2)
    var sortbuf = ex.alloc(B * n)
    var a = Args()
    a.p0 = y
    a.p1 = outs[0]
    a.p2 = outs[1]
    a.p3 = outs[2]
    a.p4 = outs[3]
    a.p5 = work
    a.p6 = sortbuf
    a.i0 = n
    a.i1 = np_
    a.i2 = ival(ip, 3)
    a.i3 = ival(ip, 4)
    a.i4 = ival(ip, 5)
    a.i5 = degs
    a.i6 = ival(ip, 7)
    a.i7 = ival(ip, 8)
    a.i8 = ival(ip, 9)
    a.i9 = ival(ip, 10)
    a.i10 = ival(ip, 11)
    ex.launch[OP_STL](a, B)
    return a


# `_stl_grid_impl` (`stl_impl` on Apple `fast`, TSA2_STL) is in sequence/ops_impl_fast.mojo (fast-only), imported
# inside `stl_impl`'s `comptime if TSA2_STL` branch.


def var_fit_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """VAR(p) by OLS (`sequence/vecar.mojo`). addrs = [y (n, K), params (m, K),
    sigma_u (K, K), resid (n - p, K)], each output written; ip = [n, K, p,
    k_trend] (1 the constant, 2 with t, 3 with t and t^2), and with exogenous
    regressors a fifth address, exog (n, kx), and a fifth word, kx. Returns 0, or 1 + the design column whose Cholesky
    pivot was not positive (nothing is written then).
    THE ORDER SEARCH'S FORM: addrs = [y, ld (1), 0, 0, exog or 0], ip = [n, K,
    p, k_trend, kx, 1]: the same fit, of which only ld, the log-determinant
    of the residuals' cross products (K, K), is written (-inf of a singular
    one). It is taken where the products are; nothing else is downloaded."""
    var search = len(addrs) == 5 and len(ip) == 6
    if not search and (len(addrs) != len(ip) or (len(ip) != 4 and len(ip) != 5)):
        raise Error("var_fit: requires 4 addresses and 4 integer parameters (5 and 5 with exog)")
    var n = ival(ip, 0)
    var K = ival(ip, 1)
    var p = ival(ip, 2)
    var kt = ival(ip, 3)
    var kx = ival(ip, 4) if len(ip) >= 5 else 0
    var R = n - p
    var m = kt + kx + K * p
    if K < 1 or p < 0 or kt < 0 or kt > 3 or kx < 0 or m < 1:
        raise Error("var_fit: K >= 1, p >= 0, k_trend 0 to 3 and at least one regressor")
    if R - m < 1:
        raise Error("var_fit: too few observations for the lag order (need n - p > k_trend + k_exog + K p)")
    comptime if TSA2_VAR:
        from sequence.ops_impl_fast import _var_fit_queued
        if kx == 0 and p > 0 and not search:
            return _var_fit_queued(ex, addrs, n, K, p, kt, R, m)
    var y = ex.alloc(n * K)
    ex.upload(y, fptr(addrs[0], "y"), n * K)
    var Z = ex.alloc(R * m)
    var Ys = ex.alloc(R * K)
    var sc = ex.alloc(m)
    var G = ex.alloc(m * m)
    var Bm = ex.alloc(m * K)
    var F = ex.alloc(R * K)
    var Rs = ex.alloc(R * K)
    var S = ex.alloc(K * K)
    var status = ex.alloc(1)
    var a = Args()
    a.p0 = y
    a.p1 = Z
    a.p2 = Ys
    a.i0 = K
    a.i1 = p
    a.i2 = kt
    a.i3 = m
    a.i5 = max(m, K)
    a.i6 = kt + kx if p > 0 else a.i5
    if kx > 0:
        a.i4 = kx
        a.p3 = ex.alloc(n * kx)
        ex.upload(a.p3, fptr(addrs[4], "exog"), n * kx)
    ex.launch[OP_VAR_DESIGN](a, R * a.i5)
    var b = Args()
    b.p0 = Z
    b.p1 = sc
    b.i0 = R
    b.i1 = m
    ex.launch[OP_COLSCALE](b, m)
    gemm(ex, Z, Z, G, m, m, R, 1, m, m, 1, False, m)
    gemm(ex, Z, Ys, Bm, m, K, R, 1, m, K, 1, False, K)
    var c = Args()
    c.p0 = G
    c.p1 = Bm
    c.p2 = status
    c.i0 = m
    c.i1 = K
    ex.launch[OP_CHOLSOLVE](c, 1)
    var st = List[Float32](length=1, fill=Float32(0.0))
    var code = 0
    if not search:
        ex.download(FP(unsafe_from_address=Int(st.unsafe_ptr())), status, 1)
        code = Int(st[0])
        if code != 0:
            return code
    gemm(ex, Z, Bm, F, R, K, m, m, 1, K, 1, False, K)
    var d = Args()
    d.p0 = Ys
    d.p1 = F
    d.p2 = Rs
    ex.launch[OP_SUB](d, R * K)
    gemm(ex, Rs, Rs, S, K, K, R, 1, K, K, 1, False, K)
    if search:
        # the products factored by the solve's own op with no right-hand side (Bm stands for it, not read), then the
        # library's log-determinant fold of the factor's diagonal; the two words come back behind the one wait (after a
        # refused design the launches above ran on an unsolved Bm, and `code` is answered without reading ld)
        var ws = ex.alloc(K + 2)  # the diagonal, the log-determinant, the factor's status
        var g = Args()
        g.p0 = S
        g.p1 = Bm
        g.p2 = ws.unsafe_offset(K + 1)
        g.i0 = K
        ex.launch[OP_CHOLSOLVE](g, 1)
        var w = Args()
        w.p0 = S
        w.p1 = ws
        w.p2 = ws.unsafe_offset(K)
        w.p3 = ws.unsafe_offset(K + 1)
        w.i0 = K
        ex.launch[OP_VAR_LOGDET](w, 1)
        ex.download_async(FP(unsafe_from_address=Int(st.unsafe_ptr())), status, 1)
        ex.download_async(fptr(addrs[1], "log-determinant"), w.p2, 1)
        ex.sync()
        code = Int(st[0])
        return code
    var e = Args()
    e.p0 = S
    e.f0 = Float32(1.0) / Float32(R - m)
    ex.launch[OP_SCALE](e, K * K)
    var f = Args()
    f.p0 = Bm
    f.p1 = sc
    f.i1 = K
    ex.launch[OP_ROWSCALE](f, m * K)
    # three copies, one wait (lane gap-prep2: a download waits by itself, so
    # the three were three waits after the one above); the same words
    ex.download_async(fptr(addrs[1], "params"), Bm, m * K)
    ex.download_async(fptr(addrs[2], "sigma_u"), S, K * K)
    ex.download_async(fptr(addrs[3], "resid"), Rs, R * K)
    ex.sync()
    return 0


# `_var_fit_queued` and its `_var_gemm_coop` (`var_fit_impl` on Apple `fast`, TSA2_VAR) are in
# sequence/ops_impl_fast.mojo (fast-only), imported inside `var_fit_impl`'s `comptime if TSA2_VAR` branch.


def var_forecast_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """addrs = [y_last (p, K), params (m, K), out (h, K)]; ip = [K, p, k_trend, h]; with exogenous regressors
    a fourth address, their future values (h, kx), and a fifth word, kx (the powers of t of a trend are the first
    of them)."""
    if len(addrs) + 1 != len(ip) or (len(ip) != 4 and len(ip) != 5):
        raise Error("var_forecast: requires 3 addresses and 4 integer parameters (4 and 5 with exog)")
    var K = ival(ip, 0)
    var p = ival(ip, 1)
    var kt = ival(ip, 2)
    var h = ival(ip, 3)
    var kx = ival(ip, 4) if len(ip) == 5 else 0
    if K < 1 or p < 0 or kt < 0 or kt > 1 or h < 1 or kx < 0:
        raise Error("var_forecast: K, h >= 1, p >= 0 and k_trend 0 or 1")
    var m = kt + kx + K * p
    var a = Args()
    a.i0 = K
    a.i1 = p
    a.i2 = kt
    a.i3 = h
    a.i4 = kx
    if kx > 0:
        a.p3 = ex.alloc(h * kx)
        ex.upload(a.p3, fptr(addrs[3], "future exog"), h * kx)
    comptime if TSA2_VAR:
        # lane/apple-fast-tsa2: the two inputs bound (uploaded over, no zero
        # fill first); the recursion and its download as below
        if p > 0:
            a.p0 = ex.bind(fptr(addrs[0], "y"), p * K)
        a.p1 = ex.bind(fptr(addrs[1], "params"), m * K)
    else:
        if p > 0:
            a.p0 = ex.alloc(p * K)
            ex.upload(a.p0, fptr(addrs[0], "y"), p * K)
        a.p1 = ex.alloc(m * K)
        ex.upload(a.p1, fptr(addrs[1], "params"), m * K)
    # an input the model has not is never read: a buffer of the call stands in its place (the threadgroup kernel takes
    # each pointer as an argument of its own)
    if p == 0:
        a.p0 = a.p1
    if kx == 0:
        a.p3 = a.p1
    a.p2 = ex.alloc(h * K)
    ex.launch[OP_VAR_FORECAST](a, 1)
    ex.download(fptr(addrs[2], "out"), a.p2, h * K)
    return h * K


def _mlp_net(ip: List[Int], at: Int, D: Int, O: Int, act: Int, out_act: Int) raises -> MLPNet:
    var nh = ival(ip, at)
    var sizes = List[Int]()
    sizes.append(D)
    for k in range(nh):
        var h = ival(ip, at + 1 + k)
        if h < 1:
            raise Error("mlp: every hidden layer needs at least one unit")
        sizes.append(h)
    sizes.append(O)
    if act < 0 or act > 3 or out_act < 0 or out_act > ACT_EXP:
        raise Error("mlp: unknown activation code")
    return MLPNet(sizes^, act, out_act)


def mlp_fit_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64],
                          x_device: Bool = False, y_device: Bool = False) raises -> Int:
    """MLP_FIT in the float32 form (sequence/mlp_fit.mojo `MLPStepF32`): `mlp_fit_impl_step`, which has the request's
    words. The name and the signature every caller had before the seam (lane w951); once per fit."""
    var step = MLPStepF32()
    return mlp_fit_impl_step(ex, step, addrs, ip, fp, x_device, y_device)


def mlp_fit_impl_step[E: Exec, S: MLPStep](mut ex: E, mut step: S, addrs: List[Int], ip: List[Int],
                                           fp: List[Float64], x_device: Bool = False,
                                           y_device: Bool = False) raises -> Int:
    """MLP_FIT's request, in the form `step` of its layer products (sequence/mlp_fit.mojo `MLPStep`).
    addrs = [X (N, D), Y (N, O), params (in/out), loss_curve (max_iter, out)
    (, fit loop record words: sequence/fit_loop_words.mojo, lane alm-neural)];
    ip = [N, D, O, act, out_act, loss, solver, lr_schedule, nesterov, batch,
    max_iter, shuffle, seed, n_iter_no_change, n_hidden, h_1, ..., h_n];
    fp = [lr, beta1, beta2, eps, momentum, power_t, alpha, tol]. Returns n_iter.
    EARLY STOPPING (lane w698): twelve addresses (the checkpoint's five are 0 without one), the last two the N float32
    order words [training rows | held-out rows] and the max_iter float64 validation scores (out), and one more ip word
    after the target-codes flag (then always given): the held-out row count.
    THE EXTENDED REQUEST (lane w987; loss 3 (Poisson) needs none of it): thirteen addresses, the twelve (each 0 where the
    fit has none) and the N float32 sample weights (0: none), and two more ip words after the target-codes flag: the
    held-out row count (0: none) and max_fun, solver 2's evaluation cap. Solver 2 (lbfgs) is served by this request only;
    it reads neither the rate, the momenta, the batch, the shuffle words nor a checkpoint's addresses."""
    if ((len(addrs) != 4 and len(addrs) != 5 and len(addrs) != 10 and len(addrs) != 12 and len(addrs) != 13)
            or len(fp) != 8 or len(ip) < 15):
        raise Error("mlp_fit: invalid descriptor length")
    var N = ival(ip, 0)
    var D = ival(ip, 1)
    var O = ival(ip, 2)
    if N < 1 or D < 1 or O < 1 or N >= 16777216:
        raise Error("mlp_fit: N, D, O >= 1 and N < 2^24")
    var net = _mlp_net(ip, 14, D, O, ival(ip, 3), ival(ip, 4))
    var n_ip = 15 + len(net.sizes) - 2
    # cpu2-l11-neural: an optional trailing flag: 1 = Y holds N int32 class
    # codes and the one-hot target is built on the executor, 2 = the codes
    # are the (N, 1) float target.
    var extended = len(addrs) == 13
    var early = len(addrs) == 12
    if extended:
        if len(ip) != n_ip + 3:
            raise Error("mlp_fit: the hidden layer count does not match the sizes given")
        early = ival(ip, n_ip + 1) != 0
    elif early:
        if len(ip) != n_ip + 2:
            raise Error("mlp_fit: the hidden layer count does not match the sizes given")
    elif len(ip) != n_ip and len(ip) != n_ip + 1:
        raise Error("mlp_fit: the hidden layer count does not match the sizes given")
    var n_val = ival(ip, n_ip + 1) if early else 0
    if early and (n_val < 2 or n_val >= N or addrs[10] == 0 or addrs[11] == 0):
        raise Error("mlp_fit: early stopping needs its order and score storage, two held-out rows and a training row")
    var y_codes = 0
    if len(ip) > n_ip:
        y_codes = ival(ip, n_ip)
        if y_codes < 0 or y_codes > 2 or (y_codes == 2 and O != 1):
            raise Error("mlp_fit: the target-codes flag must be 0, 1 or 2 (2 with one output)")
    var batch = ival(ip, 9)
    var max_iter = ival(ip, 10)
    if batch < 1 or max_iter < 1:
        raise Error("mlp_fit: batch_size and max_iter must be >= 1")
    # MOJOLEARN_AG_PROFILE (lane ag-pass2-kernels): this fit's launch
    # profile, counted by the executor, printed after it
    var profile = ag_profile_on()
    if profile:
        ag_profile_reset()
    # Lane vdf-scope-neural: an X word below zero names a slot of the device
    # image's member store; only the device dispatch resolves it.
    if addrs[0] < 0 and not x_device:
        raise Error("mlp_fit: a device-store X needs the device image's dispatch")
    if addrs[1] < 0 and not y_device:
        raise Error("mlp_fit: a device-store y needs the device image's dispatch, beside an X there")
    var checkpoint = len(addrs) == 10 or (len(addrs) >= 12 and addrs[5] != 0)
    var loss = ival(ip, 5)
    var solver = ival(ip, 6)
    var weights = Optional[FP](None)
    if extended and addrs[12] != 0:
        weights = Optional[FP](fptr(addrs[12], "sample_weight"))
    var general = Bool(weights) or loss == LOSS_POISSON
    if (loss == LOSS_POISSON) != (net.out_act == ACT_EXP) or loss < 0 or loss > LOSS_POISSON:
        raise Error("mlp_fit: the loss code does not match the output activation")
    if solver < 0 or solver > SOLVER_LBFGS or (solver == SOLVER_LBFGS and not extended):
        raise Error("mlp_fit: unknown solver code")
    if checkpoint and (addrs[5] == 0 or addrs[7] == 0):
        raise Error("mlp_fit: missing optimizer checkpoint storage")
    # A WIDE form (lane w972; sequence/mlp_fit.mojo, the note above trait MLPStep: operand_format='float64') takes the
    # eight float words unrounded, once a fit; every other form reads them as float32 below, as before (compile time).
    comptime if S.WIDE:
        step.wide_reals(fp)
    var n_iter: Int
    if solver == SOLVER_LBFGS:
        n_iter = mlp_fit_lbfgs_step(
            ex, step, net, fptr(addrs[0], "X"), fptr(addrs[1], "Y"), N, fptr(addrs[2], "params"),
            fptr(addrs[3], "loss_curve"), loss, max_iter, ival(ip, n_ip + 2), fval(fp, 6), fp[7], y_codes, addrs[4],
            x_device, weights, y_device)
    elif early and general:
        n_iter = mlp_fit_step[True, True](
            ex, step, net, fptr(addrs[0], "X"), fptr(addrs[1], "Y"), N, fptr(addrs[2], "params"),
            fptr(addrs[3], "loss_curve"), loss, solver, ival(ip, 7), ival(ip, 8) != 0,
            batch, max_iter, ival(ip, 11) != 0, UInt64(ival(ip, 12)), ival(ip, 13),
            fval(fp, 0), fval(fp, 1), fval(fp, 2), fval(fp, 3), fval(fp, 4),
            fp[5], fval(fp, 6), fp[7], y_codes, addrs[4], x_device, addrs[5], addrs[6], addrs[7],
            addrs[8], addrs[9], n_val, addrs[10], addrs[11], weights, y_device)
    elif general:
        n_iter = mlp_fit_step[False, True](
            ex, step, net, fptr(addrs[0], "X"), fptr(addrs[1], "Y"), N, fptr(addrs[2], "params"),
            fptr(addrs[3], "loss_curve"), loss, solver, ival(ip, 7), ival(ip, 8) != 0,
            batch, max_iter, ival(ip, 11) != 0, UInt64(ival(ip, 12)), ival(ip, 13),
            fval(fp, 0), fval(fp, 1), fval(fp, 2), fval(fp, 3), fval(fp, 4),
            fp[5], fval(fp, 6), fp[7], y_codes, addrs[4] if len(addrs) >= 5 else 0, x_device,
            addrs[5] if checkpoint else 0, addrs[6] if checkpoint else 0,
            addrs[7] if checkpoint else 0, addrs[8] if checkpoint else 0,
            addrs[9] if checkpoint else 0, 0, 0, 0, weights, y_device)
    elif early:
        n_iter = mlp_fit_step[True](
            ex, step, net, fptr(addrs[0], "X"), fptr(addrs[1], "Y"), N, fptr(addrs[2], "params"),
            fptr(addrs[3], "loss_curve"), ival(ip, 5), ival(ip, 6), ival(ip, 7), ival(ip, 8) != 0,
            batch, max_iter, ival(ip, 11) != 0, UInt64(ival(ip, 12)), ival(ip, 13),
            fval(fp, 0), fval(fp, 1), fval(fp, 2), fval(fp, 3), fval(fp, 4),
            fp[5], fval(fp, 6), fp[7], y_codes, addrs[4], x_device, addrs[5], addrs[6], addrs[7],
            addrs[8], addrs[9], n_val, addrs[10], addrs[11], y_device=y_device)
    else:
        n_iter = mlp_fit_step(
            ex, step, net, fptr(addrs[0], "X"), fptr(addrs[1], "Y"), N, fptr(addrs[2], "params"),
            fptr(addrs[3], "loss_curve"), ival(ip, 5), ival(ip, 6), ival(ip, 7), ival(ip, 8) != 0,
            batch, max_iter, ival(ip, 11) != 0, UInt64(ival(ip, 12)), ival(ip, 13),
            fval(fp, 0), fval(fp, 1), fval(fp, 2), fval(fp, 3), fval(fp, 4),
            fp[5], fval(fp, 6), fp[7], y_codes, addrs[4] if len(addrs) >= 5 else 0, x_device,
            addrs[5] if checkpoint else 0, addrs[6] if checkpoint else 0,
            addrs[7] if checkpoint else 0, addrs[8] if checkpoint else 0,
            addrs[9] if checkpoint else 0, y_device=y_device)
    if profile:
        print("AG_PROFILE fit=mlp_fit")
        print(ag_profile_report())
    return n_iter


def mlp_predict_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], x_device: Bool = False) raises -> Int:
    """MLP_PREDICT in the float32 form (sequence/mlp_fit.mojo `MLPStepF32`): `mlp_predict_impl_step`. The name and the
    signature every caller had before the seam (lane w951); once per predict."""
    var step = MLPStepF32()
    return mlp_predict_impl_step(ex, step, addrs, ip, x_device)


def mlp_predict_impl_step[E: Exec, S: MLPStep](mut ex: E, mut step: S, addrs: List[Int], ip: List[Int],
                                               x_device: Bool = False) raises -> Int:
    """MLP_PREDICT's request, in the form `step` of its layer products (sequence/mlp_fit.mojo `MLPStep`).
    addrs = [X (N, D), params, out (N, O)]; ip = [N, D, O, act, out_act,
    chunk, n_hidden, h_1, ..., h_n]."""
    if len(ip) < 7:
        raise Error("mlp_predict: requires 3 addresses and >= 7 integer parameters")
    var resident = seq_resident_words(addrs, 3, "mlp_predict")
    var N = ival(ip, 0)
    var D = ival(ip, 1)
    var O = ival(ip, 2)
    var chunk = ival(ip, 5)
    if N < 1 or D < 1 or O < 1 or chunk < 1:
        raise Error("mlp_predict: N, D, O, chunk >= 1")
    var net = _mlp_net(ip, 6, D, O, ival(ip, 3), ival(ip, 4))
    # cpu2-l11-neural: an optional trailing flag, 1 = a one-output net writes
    # the (N, 2) probability [1 - p, p] into `out`.
    var n_ip = 7 + len(net.sizes) - 2
    var proba2 = len(ip) == n_ip + 1 and ival(ip, n_ip) == 1 and O == 1
    # TOMBSTONE: MOJOLEARN_AUTOGRAD_PREDICT (folded in: the tape forward is the one predict path) deleted 2026-11-08 by c3b7dc42e6; code recoverable at c3b7dc42e6^.
    # Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_PREDICT.patch
    # mlp_predict is the tape's forward in inference mode (the former mlp_predict_autograd).
    if addrs[0] < 0 and not x_device:
        raise Error("mlp_predict: a device-store X needs the device image's dispatch")
    # lane w1041: a negative `out` word names a slot of the hand-off store; the host pointer is then never written, and
    # the parameters' own stands in its place
    var to = min(addrs[2], 0)
    mlp_predict_step(ex, step, net, fptr(addrs[0], "X"), N, fptr(addrs[1], "params"),
                     fptr(addrs[1] if to < 0 else addrs[2], "out"), chunk, proba2, resident, x_device, to)
    if proba2:
        return N * 2
    return N * O


def adafactor_step_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64],
                                 maximize: Bool = False) raises -> Int:
    """One Adafactor step of ONE tensor, in place (`sequence/adafactor.mojo`).
    addrs = [param, grad, row_var (R) or variance (n), col_var (C; ignored for
    a vector)]; ip = [R, C, t] with C = 0 for a vector of R values;
    fp = [lr, beta2_decay, eps1, eps2, d, weight_decay]."""
    if len(addrs) != 4 or len(ip) != 3 or len(fp) != 6:
        raise Error("adafactor_step: requires 4 addresses, 3 integer and 6 float parameters")
    var R = ival(ip, 0)
    var C = ival(ip, 1)
    var t = ival(ip, 2)
    if R < 1 or C < 0 or t < 1:
        raise Error("adafactor_step: R >= 1, C >= 0 and the one-based step t >= 1")
    var n = af_elements(R, C)  # C the columns word (sequence/adafactor.mojo): 0, a matrix's columns or a stack's
    var wide = max(af_col_floats(C), 1)
    var hp = fptr(addrs[0], "param")
    var h1 = fptr(addrs[2], "row_var / variance")
    var P: FP
    var G: FP
    var S1: FP
    var S2: FP
    comptime if AF_NOFILL:
        P = ex.bind(hp, n)
        G = ex.bind(fptr(addrs[1], "grad"), n)
        S1 = ex.bind(h1, n if C == 0 else R)
        if C > 0:
            S2 = ex.bind(fptr(addrs[3], "col_var"), wide)
        else:
            S2 = ex.alloc(1)
    else:
        P = ex.alloc(n)
        G = ex.alloc(n)
        S1 = ex.alloc(n if C == 0 else R)
        S2 = ex.alloc(wide)
        ex.upload(P, hp, n)
        ex.upload(G, fptr(addrs[1], "grad"), n)
        ex.upload(S1, h1, n if C == 0 else R)
        if C > 0:
            ex.upload(S2, fptr(addrs[3], "col_var"), wide)
    adafactor_core(ex, P, G, S1, S2, R, C, t, fp, maximize)
    ex.download_async(hp, P, n)
    ex.download_async(h1, S1, n if C == 0 else R)
    if C > 0:
        ex.download_async(fptr(addrs[3], "col_var"), S2, wide)
    ex.sync()
    return n


def lamb_offsets(ip: List[Int], at: Int, nt: Int) raises -> List[Int]:
    """ip[at .. at + nt]: the tensor offsets, rising strictly from 0, below
    2^31 (exact in the int32 table; the float offsets of the per-tensor
    ops capped a step below 2^24 values)."""
    var offs = List[Int]()
    for k in range(nt + 1):
        var o = ival(ip, at + k)
        if (k == 0 and o != 0) or (k > 0 and o <= offs[k - 1]) or o >= 2147483647:
            raise Error("lamb_step: offsets must rise strictly from 0, below 2^31 - 1")
        offs.append(o)
    return offs^



# lamb_table, lamb_bias and lamb_core moved word for word to sequence/lamb_core.mojo (lane nn-optim,
# 2026-11-23): Sequential's LAMB runs the same body.
from sequence.lamb_core import lamb_bias, lamb_core, lamb_core_scaled, lamb_scale_given, lamb_table


def lamb_step_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """One LAMB step over packed tensors, in place (`sequence/adafactor.mojo`,
    timm's Lamb; `lamb_core`). addrs = [params, grads, exp_avg, exp_avg_sq]
    (flat); ip = [n_tensors, t, flags, off_0, ..., off_n] with flags bit0
    trust_clip, bit1 always_adapt, bit2 grad_averaging, bit3
    bias_correction, bit4 the global gradient-norm clip; fp = [lr, beta1,
    beta2, eps, weight_decay, max_grad_norm (, t0 (, the clip's coefficient
    taken over several groups' gradients: no clip launch here))]. An optional fifth
    address, float32[2], receives (beta1^t, beta2^t), the words a state dict
    shows (fp[6] is the step they last held); the corrections are functions
    of t alone (`lamb_bias`), nothing is read from it. The resident route
    (`sequence/opt_resident.mojo`)
    runs the same `lamb_core` with the moments kept on the device."""
    var given = len(addrs) == 5 and len(fp) == 8
    if len(addrs) < 4 or len(addrs) > 5 or (len(fp) != len(addrs) + 2 and not given) or len(ip) < 5:
        raise Error("lamb_step: requires 4 (or 5) addresses, >= 5 integer and 6 (or 7, 8) float parameters")
    var nt = ival(ip, 0)
    var t = ival(ip, 1)
    var flags = ival(ip, 2)
    if nt < 1 or t < 1 or len(ip) != 4 + nt:
        raise Error("lamb_step: n_tensors >= 1, t >= 1 and n_tensors + 1 offsets")
    var offs = lamb_offsets(ip, 3, nt)
    var n = offs[nt]
    var tab = List[Float32]()
    var nb = lamb_table(offs, tab)
    var carry = len(addrs) == 5
    var t0 = 0
    if carry and (flags & 8) != 0:
        t0 = Int(fp[6])
        if t0 < 0 or t0 >= t or Float64(t0) != fp[6]:
            raise Error("lamb_step: the scalars' step t0 must be an integer with 0 <= t0 < t")
    var sc = fptr(addrs[4], "scalars") if carry else fptr(addrs[0], "params")
    var bias = lamb_bias(flags, t, fval(fp, 1), fval(fp, 2))
    var hp = fptr(addrs[0], "params")
    var hm = fptr(addrs[2], "exp_avg")
    var hv = fptr(addrs[3], "exp_avg_sq")
    # `bind`: the host column runs on the caller's arrays in place (G is
    # only read); the device uploads copies
    var P = ex.bind(hp, n)
    var G = ex.bind(fptr(addrs[1], "grads"), n)
    var M = ex.bind(hm, n)
    var V = ex.bind(hv, n)
    var TAB = ex.alloc(len(tab))
    ex.upload(TAB, FP(unsafe_from_address=Int(tab.unsafe_ptr())), len(tab))
    var U = ex.alloc(n)
    var partsA = ex.alloc(nb)
    var partsB = ex.alloc(nb)
    var nrm = ex.alloc(nt)
    var ratio = ex.alloc(nt)
    var scal = ex.alloc(1)
    if given:
        lamb_scale_given(ex, scal, fval(fp, 7))
        lamb_core_scaled(ex, P, G, M, V, U, TAB, partsA, partsB, ratio, scal, n, nt, nb, flags,
                         fval(fp, 0), fval(fp, 1), fval(fp, 2), fval(fp, 3), fval(fp, 4), bias[0], bias[1])
    else:
        lamb_core(ex, P, G, M, V, U, TAB, partsA, partsB, nrm, ratio, scal, n, nt, nb, flags,
                  fval(fp, 0), fval(fp, 1), fval(fp, 2), fval(fp, 3), fval(fp, 4), fval(fp, 5),
                  bias[0], bias[1])
    ex.download_async(hp, P, n)
    ex.download_async(hm, M, n)
    ex.download_async(hv, V, n)
    ex.sync()
    _ = tab^
    if carry and (flags & 8) != 0:
        sc.unsafe_store(0, bias[2])
        sc.unsafe_store(1, bias[3])
    return n


# (layer_norm_impl and the moe_forward entries: sequence/layer_ops_impl.mojo since audit w981a, moved unchanged: the
# layer operations' unit reads no fit)


def theta_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """statsforecast's Theta family over a batch of series (`sequence/theta.mojo`).
    addrs = [y (B, n), forecast (B, h) out, info (B, 8) out];
    ip = [B, n, h, season_length, model (-1 auto, 0 STM, 1 OTM, 2 DSTM,
    3 DOTM), decomposition (0 multiplicative, 1 additive), fixed mask];
    fp = [initial_smoothed, alpha, theta] (read where fixed)."""
    if len(addrs) != 3 or len(ip) != 7 or len(fp) != 3:
        raise Error("theta: requires 3 addresses, 7 integer and 3 float parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var h = ival(ip, 2)
    var m = ival(ip, 3)
    var model = ival(ip, 4)
    if B < 1 or n <= 3 or h < 1 or m < 1 or model < -1 or model > 3:
        raise Error("theta: B >= 1, n > 3 (the reference refuses tiny series), h >= 1, season_length >= 1")
    var stride = n + n + m + 5 * (n + h) + n + 64 + 12 + h
    var Y = ex.alloc(B * n)
    ex.take(Y, fptr(addrs[0], "y"), B * n)
    var F = ex.alloc(B * h)
    var I = ex.alloc(B * 8)
    var S = ex.alloc(B * stride)
    var a = Args()
    a.p0 = Y
    a.p1 = F
    a.p2 = I
    a.p3 = S
    a.i0 = n
    a.i1 = h
    a.i2 = m
    a.i3 = model
    a.i4 = ival(ip, 5)
    a.i5 = ival(ip, 6)
    a.i6 = stride
    a.f0 = fval(fp, 0)
    a.f1 = fval(fp, 1)
    a.f2 = fval(fp, 2)
    ex.launch[OP_THETA](a, B)
    ex.download_async(fptr(addrs[2], "info"), I, B * 8)
    ex.give(fptr(addrs[1], "forecast"), F, B * h)
    ex.sync()
    return B * h


def theta_forecast_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """`theta_impl`'s forecast from its own fitted info rows, no fit (lane
    ne1-a-decomp-tsa, N031; sequence/theta.mojo op_theta_forecast).
    addrs = [y (B, n), info (B, 8) in (theta's info output), forecast (B, h)
    out]; ip = [B, n, h, season_length]. Returns B * h."""
    if len(addrs) != 3 or len(ip) != 4:
        raise Error("theta_forecast: requires 3 addresses and 4 integer parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var h = ival(ip, 2)
    var m = ival(ip, 3)
    if B < 1 or n <= 3 or h < 1 or m < 1:
        raise Error("theta: B >= 1, n > 3 (the reference refuses tiny series), h >= 1, season_length >= 1")
    # theta_impl's scratch row, so op_theta_forecast reads op_theta's layout
    var stride = n + n + m + 5 * (n + h) + n + 64 + 12 + h
    var Y = ex.alloc(B * n)
    ex.take(Y, fptr(addrs[0], "y"), B * n)
    var I = ex.alloc(B * 8)
    ex.upload(I, fptr(addrs[1], "info"), B * 8)
    var F = ex.alloc(B * h)
    var S = ex.alloc(B * stride)
    var a = Args()
    a.p0 = Y
    a.p1 = F
    a.p2 = I
    a.p3 = S
    a.i0 = n
    a.i1 = h
    a.i2 = m
    a.i6 = stride
    ex.launch[OP_THETA_FORECAST](a, B)
    ex.give(fptr(addrs[2], "forecast"), F, B * h)
    ex.sync()
    return B * h


def croston_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """addrs = [y (B, n), mean (B) out]; ip = [B, n, variant]
    (`sequence/croston.mojo`)."""
    if len(addrs) != 2 or len(ip) != 3:
        raise Error("croston: requires 2 addresses and 3 integer parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var v = ival(ip, 2)
    if B < 1 or n < 1 or v < 0 or v > 2:
        raise Error("croston: B, n >= 1 and variant 0 (classic), 1 (optimized) or 2 (SBA)")
    var Y = ex.alloc(B * n)
    ex.take(Y, fptr(addrs[0], "y"), B * n)
    var M = ex.alloc(B)
    var S = ex.alloc(B * 2 * n)
    var a = Args()
    a.p0 = Y
    a.p1 = M
    a.p2 = S
    a.i0 = n
    a.i1 = v
    ex.launch[OP_CROSTON](a, B)
    ex.give(fptr(addrs[1], "mean"), M, B)
    ex.sync()
    return B


def croston_forecast_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """Croston's flat forecast (pyglue-sweep, Oct 3: it was numpy's repeat).
    addrs = [mean (B), forecast (B, h) out]; ip = [B, h]. Every cell of row b
    is mean[b]: a fill of 1 then `op_rowscale` (1 * mean is mean exactly)."""
    if len(addrs) != 2 or len(ip) != 2:
        raise Error("croston_forecast: requires 2 addresses and 2 integer parameters")
    var B = ival(ip, 0)
    var h = ival(ip, 1)
    if B < 1 or h < 1:
        raise Error("croston_forecast: B >= 1 and h >= 1")
    var M = ex.alloc(B)
    ex.take(M, fptr(addrs[0], "mean"), B)
    var F = ex.alloc(B * h)
    var f = Args()
    f.p0 = F
    f.f0 = Float32(1.0)
    ex.launch[OP_FILL](f, B * h)
    var a = Args()
    a.p0 = F
    a.p1 = M
    a.i1 = h
    ex.launch[OP_ROWSCALE](a, B * h)
    ex.give(fptr(addrs[1], "forecast"), F, B * h)
    ex.sync()
    return B * h


#: ETS's FAST Nelder-Mead stall stop (sequence/nm.mojo): the fit ends once
#: its best value has not dropped by more than ETS_FAST_STALL_REL |best| for
#: ETS_FAST_STALL_ITERS iterations. FAST only; chosen by the paired quality
#: sweep in tools/sequence_quality.py:
#: ETS's simplex still gains more than 1e-6 |best| every 50 to 300 iterations
#: at the 1000 cap, so no stall stop ends it early; the stop stays opt-in.
comptime ETS_FAST_STALL_ITERS = 0   # off: the sweep found no stop that saves time (below)
comptime ETS_FAST_STALL_REL = Float32(1e-6)


def ets_fit_args(mask: Int, fp: List[Float64], stall_iters: Int) raises -> Args:
    """The words every ETS fit launch shares: the fixed settings (mask, alpha, beta, phi, gamma) and the FAST stop."""
    var a = Args()
    a.i5 = mask
    a.f0 = fval(fp, 0)
    a.f1 = fval(fp, 1)
    a.f2 = fval(fp, 2)
    a.f3 = fval(fp, 3)
    a.i9 = stall_iters
    a.f4 = fval(fp, 4) if len(fp) == 5 else ETS_FAST_STALL_REL
    return a


def ets_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """ETS over a batch of series (`sequence/ets.mojo`).
    addrs = [y (B, n), forecast (B, h) out, info (B, 10) out, seasonal states (B, m) out,
    final states (B, 2 + m) out (m 1 without a season; what `ets_forecast_impl` forecasts from)];
    ip = [B, n, h, error (0 A, 1 M), trend (0 N, 1 A), damped, fixed mask, season (0 N, 1 A, 2 M), m];
    fp = [alpha, beta, phi, gamma] (read where fixed). FAST: an optional
    10th integer and 5th float override the Nelder-Mead stall stop
    (ETS_FAST_STALL_ITERS / ETS_FAST_STALL_REL; 0 iterations: off)."""
    if len(addrs) != 5 or (len(ip) != 9 and len(ip) != 10) or (len(fp) != 4 and len(fp) != 5):
        raise Error("ets: requires 5 addresses, 9 (or 10) integer and 4 (or 5) float parameters")
    var B = ival(ip, 0)
    var n = ival(ip, 1)
    var h = ival(ip, 2)
    var season = ival(ip, 7)
    var m = ival(ip, 8) if season != 0 else 1
    if B < 1 or n < 4 or h < 1:
        raise Error("ets: B >= 1, n >= 4 and h >= 1")
    if season < 0 or season > 2 or (season != 0 and (m < 2 or n <= m)):
        raise Error("ets: a season needs m >= 2 and n > m")
    var Y = ex.alloc(B * n)
    ex.take(Y, fptr(addrs[0], "y"), B * n)
    var F = ex.alloc(B * h)
    var I = ex.alloc(B * 10)
    var SS = ex.alloc(B * m)
    var FS = ex.alloc(B * ets_final_width(m))
    var a = ets_fit_args(ival(ip, 6), fp, ival(ip, 9) if len(ip) == 10 else ETS_FAST_STALL_ITERS)
    a.p0 = Y
    a.p1 = F
    a.p2 = I
    a.p4 = SS
    a.p5 = FS
    a.i0 = n
    a.i1 = h
    a.i2 = ival(ip, 3)
    a.i3 = ival(ip, 4)
    a.i4 = ival(ip, 5)
    a.i6 = season
    a.i7 = m
    if ets_wide_applies(m):
        # a season too long for a thread's registers: the one candidate of a table
        var row: List[Float32] = [Float32(0.0), Float32(ets_form(a.i2, a.i3, season, a.i4 != 0))]
        var table = ex.alloc(2)
        ex.upload(table, host_list_ptr(row), 2)
        a.i10 = B
        ets_wide_fits(ex, a, table, 1)
        _ = len(row)  # uploaded through its pointer above
    else:
        a.i8 = ets_scratch(n, m)
        a.p3 = ex.alloc(B * a.i8)
        ex.launch[OP_ETS](a, B)
    ex.download_async(fptr(addrs[2], "info"), I, B * 10)
    if season != 0:
        ex.download_async(fptr(addrs[3], "seasonal states"), SS, B * m)
    ex.download_async(fptr(addrs[4], "final states"), FS, B * ets_final_width(m))
    ex.give(fptr(addrs[1], "forecast"), F, B * h)
    ex.sync()
    return B * h


def ets_forecast_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """`ets_impl`'s forecast at any horizon from its own final states, no
    estimation and no series (sequence/ets.mojo op_ets_forecast).
    addrs = [final states (B, 2 + m) in, info (B, 10) in, forecast (B, h) out];
    ip = [B, h, trend (0 N, 1 A), season (0 N, 1 A, 2 M), m]; trend 3: each series has a model of its own, its info
    row's word 9 (sequence/ets_forms.mojo), and the final states' rows are as wide as m asks. Returns B * h."""
    if len(addrs) != 3 or len(ip) != 5:
        raise Error("ets_forecast: requires 3 addresses and 5 integer parameters")
    var B = ival(ip, 0)
    var h = ival(ip, 1)
    var season = ival(ip, 3)
    var m = ival(ip, 4) if season != 0 else 1
    if B < 1 or h < 1:
        raise Error("ets_forecast: B >= 1 and h >= 1")
    if season < 0 or season > (3 if ival(ip, 2) == 3 else 2) or (season != 0 and m < 2):
        raise Error("ets_forecast: a season needs m >= 2")
    var width = ets_final_width(m)
    var S = ex.alloc(B * width)
    ex.upload(S, fptr(addrs[0], "final states"), B * width)
    var I = ex.alloc(B * 10)
    ex.upload(I, fptr(addrs[1], "info"), B * 10)
    var F = ex.alloc(B * h)
    var a = Args()
    a.p0 = S
    a.p1 = F
    a.p2 = I
    a.i1 = h
    a.i3 = ival(ip, 2)
    a.i6 = season
    a.i7 = m
    if a.i3 == 3:
        ex.launch[OP_ETS_FORECAST_FORMS](a, B)
    else:
        ex.launch[OP_ETS_FORECAST](a, B)
    ex.give(fptr(addrs[2], "forecast"), F, B * h)
    ex.sync()
    return B * h


#: GARCH's FAST Nelder-Mead stall stop (as ETS_FAST_STALL_*): float32 never
#: meets the reference's tol_std 1e-6 at -loglik ~ 100, so a capped simplex
#: ran both 2000-iteration runs; FAST ends a run whose best value has stopped
#: moving. Chosen by the paired quality sweep (tools/sequence_quality.py).
comptime GARCH_FAST_STALL_ITERS = 50
comptime GARCH_FAST_STALL_REL = Float32(1e-5)


def garch_fit_args[E: Exec](mut ex: E, spec: GarchSpec, addrs: List[Int], ip: List[Int]) raises -> Args:
    """The arguments every GARCH fit kernel reads alike (sequence/garch.mojo op_garch): the inputs uploaded, the
    outputs' buffers, the orders and the general form's words."""
    var a = Args()
    a.p0 = ex.alloc(spec.B * spec.n)
    ex.take(a.p0, fptr(addrs[0], "y"), spec.B * spec.n)
    a.p1 = ex.alloc(spec.B * spec.width())
    a.p2 = ex.alloc(spec.B * 4)
    a.p3 = ex.alloc(spec.B * spec.n)
    a.p4 = ex.alloc(spec.B * spec.h)
    if spec.general:
        a.p8 = ex.alloc(max(2 * spec.nl, 1))
        ex.upload(a.p8, fptr_of(spec.windows), len(spec.windows))
        a.p9 = ex.alloc(max(spec.n * spec.kx, 1))
        if spec.kx > 0:
            ex.upload(a.p9, fptr(addrs[5], "regressors"), spec.n * spec.kx)
        a.f2 = spec.power
        a.f3 = Float32(spec.hold)
        a.f4 = Float32(spec.nl)
        a.f5 = Float32(spec.kx)
    a.i0 = spec.n
    a.i1 = spec.h
    a.i2 = spec.p
    a.i3 = spec.o
    a.i4 = spec.q
    a.i5 = spec.cm
    a.i7 = ival(ip, 7) if spec.stall else GARCH_FAST_STALL_ITERS
    a.f0 = Float32(Float64(ival(ip, 8)) * 1e-9) if spec.stall else GARCH_FAST_STALL_REL
    return a


def garch_fit_outputs[E: Exec](mut ex: E, spec: GarchSpec, addrs: List[Int], a: Args) raises:
    """The fit's four outputs, behind one wait; the parameters, the volatility and the forecast into slots of the hand-off
    store where the caller names those (lane w1180)."""
    ex.give(fptr(addrs[1], "params"), a.p1, spec.B * spec.width())
    ex.download_async(fptr(addrs[2], "info"), a.p2, spec.B * 4)
    ex.give(fptr(addrs[3], "sigma"), a.p3, spec.B * spec.n)
    ex.give(fptr(addrs[4], "forecast"), a.p4, spec.B * spec.h)
    ex.sync()


def garch_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """GARCH(p, o, q) over a batch of series (`sequence/garch.mojo`).
    addrs = [y (B, n), params (B, 1 + 1 + p + o + q) out, info (B, 4) out,
    sigma (B, n) out, variance forecast (B, h) out];
    ip = [B, n, h, p, o, q, constant mean]. FAST: an optional 8th and 9th
    override the Nelder-Mead stall stop (iterations, relative drop in units
    of 1e-9; GARCH_FAST_STALL_*; 0 iterations: off). An optional 10th is the
    innovation density, whose shapes end each params row; with it, an 8th word
    < 0 keeps the default stall stop. The general form's words (a power, a
    regression mean, held-back observations) and its sixth address, the mean's
    regressors (n, kx): sequence/garch_spec.mojo."""
    var spec = GarchSpec(len(addrs), ip)
    var B = spec.B
    var general = garch_general_words(spec.regressors(), spec.n - spec.hold) if spec.general else 0
    var np_ = spec.search()
    var stride = (4 * (spec.n - spec.hold) + 64 + garch_nm_words(np_, spec.lag(), spec.h) + general
                  + garch_snap_words(np_))
    var a = garch_fit_args(ex, spec, addrs, ip)
    a.p5 = ex.alloc(B * stride)
    a.i6 = stride
    var plain = spec.dist == GARCH_DIST_NORMAL and not spec.general
    comptime if GARCH_GRID:
        if plain and spec.lag() <= 1:
            # lane/apple-fast-seq: the starting-value grid as one element per
            # (series, candidate) before the fit (sequence/garch.mojo
            # _garch_grid_cell); the fit reads its argmin (i8 2)
            var G = ex.alloc(B * GARCH_GRID_N)
            a.p6 = G
            a.i8 = 1
            ex.launch[OP_GARCH](a, B * GARCH_GRID_N)
            a.i8 = 2
    if plain:
        ex.launch[OP_GARCH](a, B)
    else:
        var law = spec.dist + (GARCH_DIST_COUNT if spec.general else 0)
        comptime for LAW in range(2 * GARCH_DIST_COUNT):
            comptime if LAW != GARCH_DIST_NORMAL:
                if law == LAW:
                    ex.launch[OP_GARCH_LAW + LAW](a, B)
    garch_fit_outputs(ex, spec, addrs, a)
    return B


def _prophet_X[E: Exec](mut ex: E, frac_addr: Int, orders_addr: Int, h_addr: Int,
                        N: Int, ns: Int, nh: Int, K: Int) raises -> FP:
    var X = ex.alloc(N * K)
    var Fr = ex.alloc(N * max(ns, 1))
    var Od = ex.alloc(max(ns, 1))
    var H = ex.alloc(N * max(nh, 1))
    if ns > 0:
        ex.take(Fr, fptr(frac_addr, "frac"), N * ns)  # (lane w1180: a Prophet's arrays, by address or by a slot's word)
        ex.upload(Od, fptr(orders_addr, "orders"), ns)
    if nh > 0:
        ex.upload(H, fptr(h_addr, "holidays"), N * nh)
    var a = Args()
    a.p0 = Fr
    a.p1 = Od
    a.p2 = H
    a.p3 = X
    a.i0 = ns
    a.i1 = nh
    a.i2 = K
    if K > 0:
        ex.launch[OP_PROPHET_FEATURES](a, N)
    return X


#: FAST's prophet fit runs its likelihood over point chunks on the device
#: (apple2) from this many points; a smaller series keeps a thread each.
comptime PROPHET_FAST_MIN_N = 16384


# PROPHET_LB_CHUNK (the evaluations between two reads of the running-series word) is with the fast long-series fit,
# in sequence/ops_impl_fast.mojo (fast-only).


# TOMBSTONE: _prophet_fg_dev + lbfgs_prophet_host (FAST Prophet's host L-BFGS driver: theta uploaded and gradient + sse downloaded with a sync per evaluation, one series at a time) deleted 2026-11-09 by b70c3eda7c; code recoverable at b70c3eda7c^.
# Restore: git apply experiments/removed/PROPHET_FAST_HOST_LBFGS.patch


def prophet_growth_word(addrs: List[Int], ip: List[Int], addresses: Int, words: Int, what: String) raises -> Int:
    """The growth of a Prophet call: 0 (linear) from its `addresses` addresses and `words` words, or the
    word after those (PROPHET_LOGISTIC, PROPHET_FLAT) with two addresses more, the capacity's and the floor's (0 each
    for a flat trend)."""
    if len(addrs) == addresses and len(ip) == words:
        return 0
    if len(addrs) != addresses + 2 or len(ip) != words + 1:
        raise Error(what + ": requires " + String(addresses) + " addresses and " + String(words)
            + " integer parameters (two and one more with a growth word)")
    var growth = ival(ip, words)
    if growth != PROPHET_LOGISTIC and growth != PROPHET_FLAT:
        raise Error(what + ": the growth word is 1 (logistic) or 2 (flat)")
    if growth == PROPHET_LOGISTIC and (addrs[addresses] == 0 or addrs[addresses + 1] == 0):
        raise Error(what + ": a logistic trend reads a capacity and a floor")
    return growth


def prophet_growth_args[E: Exec](mut ex: E, mut a: Args, addrs: List[Int], at: Int, growth: Int, n: Int) raises:
    """The growth ops' own arguments: i6 the growth, p10 the capacity and p11 the floor (n each) from addresses `at`
    and `at + 1`; a flat trend reads neither."""
    a.i6 = growth
    if growth == PROPHET_LOGISTIC:
        a.p10 = ex.alloc(n)
        a.p11 = ex.alloc(n)
        ex.upload(a.p10, fptr(addrs[at], "cap"), n)
        ex.upload(a.p11, fptr(addrs[at + 1], "floor"), n)


def prophet_fit_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """The Prophet-style fit over a batch of series sharing t
    (`sequence/prophet.mojo`). addrs = [y (B, N), t (N, scaled), frac (N, ns),
    orders (ns, as floats), holidays (N, nh), changepoints (S, scaled),
    prior scales (K), params (B, 3 + S + K) out, info (B, 4) out];
    ip = [B, N, ns, nh, K, S, multiplicative, max_iter]; fp = [tau]. A
    logistic or flat trend adds two addresses, the capacity and the floor
    (N each), and a ninth word, the growth (`prophet_growth_word`)."""
    var growth = prophet_growth_word(addrs, ip, 9, 8, "prophet_fit")
    if len(fp) != 1:
        raise Error("prophet_fit: requires 1 float parameter")
    var B = ival(ip, 0)
    var N = ival(ip, 1)
    var ns = ival(ip, 2)
    var nh = ival(ip, 3)
    var K = ival(ip, 4)
    var S = ival(ip, 5)
    if B < 1 or N < 2 or ns < 0 or nh < 0 or K < 0 or S < 0:
        raise Error("prophet_fit: B >= 1, N >= 2 and nonnegative counts")
    var P = 3 + S + K
    var stride = N + P + (6 + 2 * 5) * P + 2 * 5
    if growth != 0:
        stride += N  # the scaled capacity (op_prophet_growth_fit)
    var X = _prophet_X(ex, addrs[2], addrs[3], addrs[4], N, ns, nh, K)
    var Y = ex.alloc(B * N)
    ex.take(Y, fptr(addrs[0], "y"), B * N)
    var T = ex.alloc(N)
    ex.take(T, fptr(addrs[1], "t"), N)
    var C_ = ex.alloc(max(S, 1))
    if S > 0:
        ex.take(C_, fptr(addrs[5], "changepoints"), S)
    var Sg = ex.alloc(max(K, 1))
    if K > 0:
        ex.upload(Sg, fptr(addrs[6], "prior scales"), K)
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        # FAST (apple2), a long series: the fast-only body (sequence/ops_impl_fast.mojo), named only here
        from sequence.ops_impl_fast import prophet_fit_long_fast
        if N >= PROPHET_FAST_MIN_N and growth == 0:
            return prophet_fit_long_fast(ex, addrs, ip, fp, B, N, K, S, P, X, Y, T, C_, Sg)
    var Pm = ex.alloc(B * P)
    var I = ex.alloc(B * 4)
    var W = ex.alloc(B * stride)
    var a = Args()
    a.p0 = Y
    a.p1 = T
    a.p2 = X
    a.p3 = C_
    a.p4 = Sg
    a.p5 = Pm
    a.p6 = I
    a.p7 = W
    a.i0 = N
    a.i1 = K
    a.i2 = S
    a.i3 = ival(ip, 6)
    a.i4 = stride
    a.i5 = ival(ip, 7)
    a.f0 = fval(fp, 0)
    if growth != 0:
        prophet_growth_args(ex, a, addrs, 9, growth, N)
        ex.launch[OP_PROPHET_GROWTH_FIT](a, B)
    else:
        ex.launch[OP_PROPHET_FIT](a, B)
    ex.give(fptr(addrs[7], "params"), Pm, B * P)
    ex.give(fptr(addrs[8], "info"), I, B * 4)
    ex.sync()
    return B


def prophet_slope_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """The gradient of the Prophet fit's objective at given parameters, every series (lane w1116;
    sequence/prophet.mojo `_prophet_slope`: one thread a series, on the column that fitted). addrs = [y (B, N), t (N,
    scaled), frac (N, ns), orders (ns, as floats), holidays (N, nh), changepoints (S, scaled), prior scales (K),
    params (B, 3 + S + K), info (B, 4), gradient (B, 3 + S + K) out]; ip = [B, N, ns, nh, K, S, multiplicative];
    fp = [tau]. A logistic or flat trend adds two addresses, the capacity and the floor (N each), and an eighth word,
    the growth (`prophet_growth_word`). The inputs are `prophet_fit_impl`'s, with the fit's params and info read
    where it writes them."""
    var growth = prophet_growth_word(addrs, ip, 10, 7, "prophet_slope")
    if len(fp) != 1:
        raise Error("prophet_slope: requires 1 float parameter")
    var B = ival(ip, 0)
    var N = ival(ip, 1)
    var ns = ival(ip, 2)
    var nh = ival(ip, 3)
    var K = ival(ip, 4)
    var S = ival(ip, 5)
    if B < 1 or N < 2 or ns < 0 or nh < 0 or K < 0 or S < 0:
        raise Error("prophet_slope: B >= 1, N >= 2 and nonnegative counts")
    var P = 3 + S + K
    var stride = N
    if growth != 0:
        stride += N  # the scaled capacity (`_prophet_slope`)
    var X = _prophet_X(ex, addrs[2], addrs[3], addrs[4], N, ns, nh, K)
    var Y = ex.alloc(B * N)
    ex.take(Y, fptr(addrs[0], "y"), B * N)
    var T = ex.alloc(N)
    ex.take(T, fptr(addrs[1], "t"), N)
    var C_ = ex.alloc(max(S, 1))
    if S > 0:
        ex.take(C_, fptr(addrs[5], "changepoints"), S)
    var Sg = ex.alloc(max(K, 1))
    if K > 0:
        ex.upload(Sg, fptr(addrs[6], "prior scales"), K)
    var Pm = ex.alloc(B * P)
    ex.take(Pm, fptr(addrs[7], "params"), B * P)
    var I = ex.alloc(B * 4)
    ex.take(I, fptr(addrs[8], "info"), B * 4)
    var W = ex.alloc(B * stride)
    var G = ex.alloc(B * P)
    var a = Args()
    a.p0 = Y
    a.p1 = T
    a.p2 = X
    a.p3 = C_
    a.p4 = Sg
    a.p5 = Pm
    a.p6 = I
    a.p7 = W
    a.p8 = G
    a.i0 = N
    a.i1 = K
    a.i2 = S
    a.i3 = ival(ip, 6)
    a.i4 = stride
    a.f0 = fval(fp, 0)
    if growth != 0:
        prophet_growth_args(ex, a, addrs, 10, growth, N)
        ex.launch[OP_PROPHET_GROWTH_SLOPE](a, B)
    else:
        ex.launch[OP_PROPHET_SLOPE](a, B)
    ex.download_async(fptr(addrs[9], "gradient"), G, B * P)
    ex.sync()
    return B


def prophet_design_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """The feature columns a Prophet model multiplies its seasonal and holiday coefficients by, at given times (lane
    w1116: what `prophet_fit_impl` and `prophet_predict_days_impl` build on the executor and never hand back). addrs
    = [days (M) float64, periods (ns) float64, orders (ns, as floats), holidays (M, nh), t (M) out, X (M, K) out];
    ip = [M, ns, nh, K]; fp = [start, t_scale]. t is the scaled time (days - start) / t_scale; row i of X holds, for
    each seasonality in order, the pairs sin, cos of 2 pi (j + 1) frac for j below its order (frac the time's phase
    in the period), then the nh holiday columns: `prophet_features_on` and `op_prophet_features`, the launches the
    fit and the predict make, so these are the words they read."""
    if len(addrs) != 6 or len(ip) != 4 or len(fp) != 2:
        raise Error("prophet_design: requires 6 addresses, 4 integer and 2 float parameters")
    var M = ival(ip, 0)
    var ns = ival(ip, 1)
    var nh = ival(ip, 2)
    var K = ival(ip, 3)
    if M < 1 or ns < 0 or nh < 0 or K < 0:
        raise Error("prophet_design: M >= 1 and nonnegative counts")
    var on = prophet_features_on(ex, addrs[0], addrs[1], M, ns, fp[0], fp[1])
    var X = ex.alloc(M * max(K, 1))
    var Od = ex.alloc(max(ns, 1))
    var H = ex.alloc(M * max(nh, 1))
    if ns > 0:
        ex.upload(Od, fptr(addrs[2], "orders"), ns)
    if nh > 0:
        ex.upload(H, fptr(addrs[3], "holidays"), M * nh)
    var fa = Args()
    fa.p0 = on[1]
    fa.p1 = Od
    fa.p2 = H
    fa.p3 = X
    fa.i0 = ns
    fa.i1 = nh
    fa.i2 = K
    if K > 0:
        ex.launch[OP_PROPHET_FEATURES](fa, M)
    ex.download_async(fptr(addrs[4], "t"), on[0], M)
    if K > 0:
        ex.download_async(fptr(addrs[5], "X"), X, M * K)
    ex.sync()
    return M * K


def prophet_predict_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int]) raises -> Int:
    """addrs = [params (B, P), info (B, 4), t (M, scaled), frac (M, ns),
    orders (ns), holidays (M, nh), changepoints (S), yhat (B, M) out,
    trend (B, M) out]; ip = [B, M, ns, nh, K, S, multiplicative]; a
    logistic or flat trend's words as `prophet_fit_impl`'s (M each)."""
    var growth = prophet_growth_word(addrs, ip, 9, 7, "prophet_predict")
    var B = ival(ip, 0)
    var M = ival(ip, 1)
    var ns = ival(ip, 2)
    var nh = ival(ip, 3)
    var K = ival(ip, 4)
    var S = ival(ip, 5)
    if B < 1 or M < 1:
        raise Error("prophet_predict: B, M >= 1")
    var P = 3 + S + K
    var X = _prophet_X(ex, addrs[3], addrs[4], addrs[5], M, ns, nh, K)
    var Pm = ex.alloc(B * P)
    ex.take(Pm, fptr(addrs[0], "params"), B * P)
    var I = ex.alloc(B * 4)
    ex.take(I, fptr(addrs[1], "info"), B * 4)
    var T = ex.alloc(M)
    ex.take(T, fptr(addrs[2], "t"), M)
    var C = ex.alloc(max(S, 1))
    if S > 0:
        ex.take(C, fptr(addrs[6], "changepoints"), S)
    var Yh = ex.alloc(B * M)
    var Tr = ex.alloc(B * M)
    var a = Args()
    a.p0 = Pm
    a.p1 = I
    a.p2 = T
    a.p3 = X
    a.p4 = C
    a.p5 = Yh
    a.p6 = Tr
    a.i0 = M
    a.i1 = K
    a.i2 = S
    a.i3 = ival(ip, 6)
    if growth != 0:
        prophet_growth_args(ex, a, addrs, 9, growth, M)
        ex.launch[OP_PROPHET_GROWTH_PREDICT](a, B * M)
    else:
        ex.launch[OP_PROPHET_PREDICT](a, B * M)
    ex.give(fptr(addrs[7], "yhat"), Yh, B * M)
    ex.give(fptr(addrs[8], "trend"), Tr, B * M)
    ex.sync()
    return B * M


def prophet_predict_days_impl[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """`prophet_features` then `prophet_predict` in one call, the scaled
    times and the seasonal phases kept on the executor between them (lane
    ne1-a-decomp-tsa, N032: no host feature matrix). addrs = [days (M)
    float64, periods (ns) float64, params (B, P), info (B, 4), orders (ns),
    holidays (M, nh), changepoints (S), yhat (B, M) out, trend (B, M) out];
    ip = [B, M, ns, nh, K, S, multiplicative]; fp = [start, t_scale]. The
    same launches over the same words as the two calls (the times and
    phases the host copy would have carried back), so the same bits. A
    logistic or flat trend's words as `prophet_fit_impl`'s (M each)."""
    var growth = prophet_growth_word(addrs, ip, 9, 7, "prophet_predict_days")
    if len(fp) != 2:
        raise Error("prophet_predict_days: requires 2 float parameters")
    var B = ival(ip, 0)
    var M = ival(ip, 1)
    var ns = ival(ip, 2)
    var nh = ival(ip, 3)
    var K = ival(ip, 4)
    var S = ival(ip, 5)
    var on = prophet_features_on(ex, addrs[0], addrs[1], M, ns, fp[0], fp[1])
    if B < 1 or M < 1:
        raise Error("prophet_predict: B, M >= 1")
    var P = 3 + S + K
    # `_prophet_X` with the phases already on the executor (`on[1]`, the
    # (M, max(ns, 1)) block the host frac carried).
    var X = ex.alloc(M * K)
    var Od = ex.alloc(max(ns, 1))
    var H = ex.alloc(M * max(nh, 1))
    if ns > 0:
        ex.upload(Od, fptr(addrs[4], "orders"), ns)
    if nh > 0:
        ex.upload(H, fptr(addrs[5], "holidays"), M * nh)
    var fa = Args()
    fa.p0 = on[1]
    fa.p1 = Od
    fa.p2 = H
    fa.p3 = X
    fa.i0 = ns
    fa.i1 = nh
    fa.i2 = K
    if K > 0:
        ex.launch[OP_PROPHET_FEATURES](fa, M)
    var Pm = ex.alloc(B * P)
    ex.take(Pm, fptr(addrs[2], "params"), B * P)
    var I = ex.alloc(B * 4)
    ex.take(I, fptr(addrs[3], "info"), B * 4)
    var C = ex.alloc(max(S, 1))
    if S > 0:
        ex.take(C, fptr(addrs[6], "changepoints"), S)
    var Yh = ex.alloc(B * M)
    var Tr = ex.alloc(B * M)
    var a = Args()
    a.p0 = Pm
    a.p1 = I
    a.p2 = on[0]
    a.p3 = X
    a.p4 = C
    a.p5 = Yh
    a.p6 = Tr
    a.i0 = M
    a.i1 = K
    a.i2 = S
    a.i3 = ival(ip, 6)
    if growth != 0:
        prophet_growth_args(ex, a, addrs, 9, growth, M)
        ex.launch[OP_PROPHET_GROWTH_PREDICT](a, B * M)
    else:
        ex.launch[OP_PROPHET_PREDICT](a, B * M)
    ex.give(fptr(addrs[7], "yhat"), Yh, B * M)
    ex.give(fptr(addrs[8], "trend"), Tr, B * M)
    ex.sync()
    return B * M

def fptr_of(xs: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(xs.unsafe_ptr()))


# (the MoE forward's entries: sequence/layer_ops_impl.mojo, with their tombstone; audit w981a)
