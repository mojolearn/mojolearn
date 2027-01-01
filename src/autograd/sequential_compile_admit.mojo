# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEQUENTIAL.COMPILE'S ADMISSION, IN CORE (lane NN2a, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 4.2, 5): the
door's `sequential_compile` (bindings/sequential_description_pack.mojo:1424-1523) and `nn_optim_compile_words`
(bindings/nn_optim_compile_pack.mojo:97-305), every check in their order and words, as the configure method's schema
hook (`sequential_configure_hook`, on its first parameter `loss`; lane w650, S6: configure takes a loss object, an
optimizer object and a schedule object, whose words `seq_configure_options` reads once into the 75 option values of
the old signature's order, the order of the door's option tuples: bindings/mojolearn/_x_sequence_model.py:2733-2736;
`seq_compile_words` below is their one body). The admissions the fit repeats are the same core bodies
(autograd/nn_optim.mojo `nn_optim_admit`, `nn_train_admit`; autograd/nn_losses3_ops.mojo `nn_loss_admit`).

THE COMPILE WORDS (the method's option words; the door's `_options` dict, read by the member's fit exactly where the
door's fit reads the dict: bindings/sequential_execution_pack.mojo:211-218 and `_sequential_fit_scalars` :402-458):
  [0] the loss code (_x_sequence_model.py _LOSS); [1] the reduction code; [2] the optimizer code (_OPT); [3] flags;
  [4] the schedule code (_SCHED); [5] step_size; [6] n_iter_no_change; [7] lr; [8] f1; [9] f2; [10] eps;
  [11] weight_decay; [12] f7; [13] tol; [14] gamma; [15] the loss scalar (huber_delta / beta / pos_weight / the ctc
  blank word / the poisson variant / margin / 1.0); [16 .. 23] the schedule's eight argument words; [24] 1: the
  training words follow; [25 .. 27] clip_norm, clip_value, accumulation_steps; [28] 1: the loss words follow;
  [29 .. 31] ignore_index, p, the token mask.

`param_groups` and `no_decay` (lane nn2b2): a list of nn.ParamGroup spec values and a suffix text (or texts), admitted
by `seq_compile_groups_encode` (the door's `pgseq_compile_groups`) after the refusal with the optimizers and schedules
that never take groups, and stored after the compile words (SEQ_PG_MARK).

Python-free; once per compile call (never inside a fit's loop). Serial by nature.
"""
from core.member_schema_types import SchemaNested  # lane w650: configure's objects (`_object_of`, `_w`)
# lane w650 (S6): the loss objects' words (a leaf)
from autograd.sequential_loss_spec import (
    SEQ_LOSS_WORDS, SEQ_LOSS_W_CODE, SEQ_LOSS_W_REDUCTION, SEQ_LOSS_W_SCALAR, SEQ_LOSS_W_IGNORE, SEQ_LOSS_W_FLAGS,
    SEQ_LOSS_W_P, SEQ_LOSS_W_WEIGHTS, seq_is_loss_kind, seq_loss_name,
)
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_INT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_ARRAY,
)
# lane nn2b2: compile(param_groups=, no_decay=) (the ParamGroup reader is a leaf: no cycle through the schema table)
from training.param_group_spec import param_group_read
from training.schedule_spec_words import schedule_milestone_word  # lane w854: MultiStepLR's milestone words
from autograd.nn_pg import pg_admit_key
from autograd.nn_pgseq import PGSEQ_GROUP_WORDS, pgseq_admit_schedule
from core.member_schema_text import schema_word_put, schema_text_type
from autograd.sequential_admit import seq_py_float, seq_py_truthy, seq_py_is_int, seq_py_int, seq_py_items
from autograd.nn_optim import (
    NN_OPT_ADAFACTOR, NN_LAMB_BIAS_CORRECTION, NN_LAMB_CLIP, NN_LAMB_GRAD_AVERAGING, NN_SCHED_ARGS, NN_SCHED_COSINE,
    NN_SCHED_LINEAR_WARMUP, NN_SCHED_MULTI_STEP, NN_SCHED_ONE_CYCLE, NN_SCHED_PLATEAU, NN_SCHED_WARM_RESTARTS,
    NN_CYCLIC_EXP_RANGE, NN_CYCLIC_TRIANGULAR, NN_CYCLIC_TRIANGULAR2, NN_OPT_ADADELTA, NN_OPT_ADAMAX, NN_OPT_NADAM,
    NN_OPT_RADAM, NN_SCHED_CONSTANT_FACTOR, NN_SCHED_CYCLIC, NN_SCHED_LINEAR, NN_SCHED_POLYNOMIAL,
    NN_SCHED_WARMUP_COSINE, nn_optim_admit, nn_train_admit, nn_lr_served,
)
from autograd.nn_losses3_ops import NN_IGNORE_INDEX_DEFAULT, NN_MARGIN_P_DEFAULT, nn_loss_admit
# lane mixed-precision: compile(autocast=, grad_scaler=, ...)
from autograd.amp_words import (
    AmpConfig, NN_AMP_MARK, NN_AMP_WORDS, AMP_INIT_SCALE, AMP_GROWTH_FACTOR, AMP_BACKOFF_FACTOR, AMP_GROWTH_INTERVAL,
    nn_amp_admit, nn_amp_admit_fit,
)
from autograd.amp_ops import AMP_OFF, AMP_FLOAT16, AMP_BFLOAT16
from autograd.nn_optim import NN_OPT_LAMB
from sequence.ops import OPT_ADAM_AMSGRAD, OPT_ADAMW_AMSGRAD  # lane w1065

# lane untangle3 (untangle-nn-AUDIT H): the compile words, the loss codes, the group and language-model word layouts and
# their two readers SPLIT out unchanged into the leaf the Sequential member names (autograd/sequential_compile_words.mojo)
from autograd.sequential_compile_words import (
    SEQ_C_LOSS, SEQ_C_REDUCTION, SEQ_C_OPT, SEQ_C_FLAGS, SEQ_C_SCHED, SEQ_C_STEP_SIZE, SEQ_C_NO_CHANGE, SEQ_C_LR,
    SEQ_C_F1, SEQ_C_F2, SEQ_C_EPS, SEQ_C_WD, SEQ_C_F7, SEQ_C_TOL, SEQ_C_GAMMA, SEQ_C_SCALAR, SEQ_C_SCHED_ARGS,
    SEQ_C_TRAIN, SEQ_C_LOSS_WORDS, SEQ_COMPILE_WORDS, SEQ_LOSS_MSE, SEQ_LOSS_CROSS_ENTROPY, SEQ_LOSS_BCE_WITH_LOGITS,
    SEQ_LOSS_HUBER, SEQ_LOSS_TOKEN_CROSS_ENTROPY, SEQ_LOSS_L1, SEQ_LOSS_SMOOTH_L1, SEQ_LOSS_NLL, SEQ_LOSS_KL_DIV,
    SEQ_LOSS_CTC, SEQ_LOSS_DICE, SEQ_LOSS_DICE_CE, SEQ_LOSS_BCE, SEQ_LOSS_POISSON_NLL, SEQ_LOSS_SOFT_MARGIN,
    SEQ_LOSS_MULTILABEL_SOFT_MARGIN, SEQ_LOSS_HINGE_EMBEDDING, SEQ_LOSS_MULTI_MARGIN, SEQ_PG_MARK, SEQ_LM_FORM,
    SEQ_LM_DIMS, SEQ_LM_WORDS, SEQ_CW_MARK, SEQ_MS_MARK,
)

#: the door's NN_SCALE_FN_WORDS (bindings/sequential_keys_unpack.mojo:19)
comptime _SCALE_FN_WORDS = "TypeError: scale_fn takes a Python function, which a fit cannot call; use mode='triangular', 'triangular2' or 'exp_range'"

# the parameters' places in the signature (= the door's option tuples joined: 0 .. 44 the first two, 45 param_groups,
# 46 no_decay, 47 .. 67 the fourth tuple)
comptime _O_LOSS = 0
comptime _O_OPTIMIZER = 1
comptime _O_LR = 2
comptime _O_MOMENTUM = 3
comptime _O_NESTEROV = 4
comptime _O_BETA1 = 5
comptime _O_BETA2 = 6
comptime _O_EPS = 7
comptime _O_WD = 8
comptime _O_SCHEDULE = 9
comptime _O_STEP_SIZE = 10
comptime _O_GAMMA = 11
comptime _O_HUBER = 12
comptime _O_TOL = 13
comptime _O_NO_CHANGE = 14
comptime _O_REDUCTION = 15
comptime _O_POS_WEIGHT = 16
comptime _O_BETA = 17
comptime _O_BLANK = 18
comptime _O_ZERO_INFINITY = 19
comptime _O_ALPHA = 20
comptime _O_CENTERED = 21
comptime _O_LR_DECAY = 22
comptime _O_INITIAL_ACC = 23
comptime _O_MAX_GRAD_NORM = 24
comptime _O_TRUST_CLIP = 25
comptime _O_ALWAYS_ADAPT = 26
comptime _O_MILESTONES = 27
comptime _O_T_MAX = 28
comptime _O_ETA_MIN = 29
comptime _O_T_0 = 30
comptime _O_T_MULT = 31
comptime _O_WARMUP = 32
comptime _O_TOTAL_STEPS = 33
comptime _O_PCT_START = 34
comptime _O_ANNEAL = 35
comptime _O_DIV_FACTOR = 36
comptime _O_FINAL_DIV = 37
comptime _O_THREE_PHASE = 38
comptime _O_FACTOR = 39
comptime _O_PATIENCE = 40
comptime _O_THRESHOLD = 41
comptime _O_COOLDOWN = 42
comptime _O_MIN_LR = 43
comptime _O_CYCLE_MOMENTUM = 44
comptime _O_PARAM_GROUPS = 45
comptime _O_NO_DECAY = 46
comptime _X = 47  # the fourth tuple's first value
comptime _X_START_FACTOR = _X + 0
comptime _X_END_FACTOR = _X + 1
comptime _X_TOTAL_ITERS = _X + 2
comptime _X_POWER = _X + 3
comptime _X_BASE_LR = _X + 4
comptime _X_MAX_LR = _X + 5
comptime _X_STEP_SIZE_UP = _X + 6
comptime _X_STEP_SIZE_DOWN = _X + 7
comptime _X_MODE = _X + 8
comptime _X_SCALE_FN = _X + 9
comptime _X_SCALE_MODE = _X + 10
comptime _X_MOMENTUM_DECAY = _X + 11
comptime _X_DECOUPLED = _X + 12
comptime _X_RHO = _X + 13
comptime _X_CLIP_GRAD_VALUE = _X + 14
comptime _X_ACCUMULATION_STEPS = _X + 15
comptime _X_LOG_INPUT = _X + 16
comptime _X_FULL = _X + 17
comptime _X_MARGIN = _X + 18
comptime _X_IGNORE_INDEX = _X + 19
comptime _X_P = _X + 20
comptime _COMPILE_PARAMS = _X + 21
# lane mixed-precision (2026-12-07): compile's mixed-precision options, after every older parameter (autograd/amp.mojo):
# autocast (None | 'float16' | 'bfloat16'), grad_scaler (bool), init_scale, growth_factor, backoff_factor,
# growth_interval (torch.amp.GradScaler's). A schema without them (the six values absent) compiles as before.
comptime _A_AUTOCAST = _COMPILE_PARAMS + 0
comptime _A_GRAD_SCALER = _COMPILE_PARAMS + 1
comptime _A_INIT_SCALE = _COMPILE_PARAMS + 2
comptime _A_GROWTH_FACTOR = _COMPILE_PARAMS + 3
comptime _A_BACKOFF_FACTOR = _COMPILE_PARAMS + 4
comptime _A_GROWTH_INTERVAL = _COMPILE_PARAMS + 5
comptime _AMP_PARAMS = 6
# lane w600 (S2, PYTORCH_ALIGNMENT_2026-12-21 F3): torch's per-class `weight` of cross_entropy / nll, after the
# mixed-precision options (keyword-only, last): accepted by name, refused when given (the compiled fit reads no
# per-class weight). A schema without it compiles as before.
comptime _W_WEIGHT = _COMPILE_PARAMS + _AMP_PARAMS


def _class_weight_words(v: SchemaValue, loss_name: String) raises -> List[Float64]:
    """compile(weight=...) (lane w600a, S2; torch's `weight` of CrossEntropyLoss / NLLLoss, torch/nn/functional.py
    cross_entropy / nll_loss): one finite weight per class, in the order of the fitted `classes_` (the sorted labels,
    a label equal to ignore_index not among them), read once per compile. Given with any other loss, refused in words
    (torch's other losses have no per-class weight of this meaning). The fit checks the count against the classes.
    Lane w1369: one weight an output of bce, bce_with_logits and multilabel_soft_margin, one a class of multi_margin;
    poisson_nll's one number is its eps (autograd/sequential_loss_spec.mojo THE LOSS WORDS)."""
    if (loss_name != "cross_entropy" and loss_name != "nll" and loss_name != "bce" and loss_name != "bce_with_logits"
            and loss_name != "multilabel_soft_margin" and loss_name != "multi_margin" and loss_name != "poisson_nll"):
        raise Error("ValueError: Sequential.configure: weight= is the weight of the classes or outputs of a "
            + "classification loss; loss='" + loss_name + "' takes none")
    if v.kind != SCHEMA_VALUE_NUMBERS and v.kind != SCHEMA_VALUE_ARRAY:
        raise Error("TypeError: Sequential.configure: weight must be a 1-D sequence of numbers, one per class, or None")
    if v.kind == SCHEMA_VALUE_ARRAY and v.cols > 1 and len(v.numbers) != v.cols:
        raise Error("ValueError: Sequential.configure: weight must be 1-D, one value per class")
    var n = len(v.numbers)
    if n < 1:
        raise Error("ValueError: Sequential.configure: weight must hold one value per class; it is empty")
    var out = List[Float64](capacity=n)
    for k in range(n):  # small-loop(the classes' weights, once per compile)
        var x = v.numbers[k]
        if not (x == x and x > -3.0e38 and x < 3.0e38):
            raise Error("ValueError: Sequential.configure: weight[" + String(k) + "] is not a finite float32 value")
        out.append(Float64(Float32(x)))
    return out^


def _text(v: SchemaValue) -> String:
    """A TEXT value's text; any other value matches no name (the door's `name in dict` of a non-str)."""
    return v.text.copy() if v.kind == SCHEMA_VALUE_TEXT else String("\x00")


def seq_loss_code(name: String) -> Int:
    """The loss code of a loss name (_x_sequence_model.py _LOSS), -1 for no loss."""
    if name == "mse":
        return SEQ_LOSS_MSE
    if name == "cross_entropy":
        return SEQ_LOSS_CROSS_ENTROPY
    if name == "bce_with_logits":
        return SEQ_LOSS_BCE_WITH_LOGITS
    if name == "huber":
        return SEQ_LOSS_HUBER
    if name == "token_cross_entropy":
        return SEQ_LOSS_TOKEN_CROSS_ENTROPY
    if name == "l1":
        return SEQ_LOSS_L1
    if name == "smooth_l1":
        return SEQ_LOSS_SMOOTH_L1
    if name == "nll":
        return SEQ_LOSS_NLL
    if name == "kl_div":
        return SEQ_LOSS_KL_DIV
    if name == "ctc":
        return SEQ_LOSS_CTC
    if name == "dice":
        return SEQ_LOSS_DICE
    if name == "dice_ce":
        return SEQ_LOSS_DICE_CE
    if name == "bce":
        return SEQ_LOSS_BCE
    if name == "poisson_nll":
        return SEQ_LOSS_POISSON_NLL
    if name == "soft_margin":
        return SEQ_LOSS_SOFT_MARGIN
    if name == "multilabel_soft_margin":
        return SEQ_LOSS_MULTILABEL_SOFT_MARGIN
    if name == "hinge_embedding":
        return SEQ_LOSS_HINGE_EMBEDDING
    if name == "multi_margin":
        return SEQ_LOSS_MULTI_MARGIN
    return -1


#: lane w1065: the option words of Adam and AdamW with amsgrad=True (never shown: configure takes the object)
comptime _ADAM_AMSGRAD = "adam amsgrad"
comptime _ADAMW_AMSGRAD = "adamw amsgrad"


def _optimizer_code(name: String) -> Int:
    """_x_sequence_model.py _OPT ('momentum' is SGD with a momentum buffer)."""
    if name == "sgd" or name == "momentum":
        return 0
    if name == "adam":
        return 1
    if name == "adamw":
        return 2
    if name == "rmsprop":
        return 3
    if name == "adagrad":
        return 4
    if name == "lamb":
        return 10
    if name == "adafactor":
        return 11
    if name == "adamax":
        return 8
    if name == "nadam":
        return 9
    if name == "radam":
        return 12
    if name == "adadelta":
        return 13
    # lane w1065: an Adam / AdamW object with amsgrad=True (`_optimizer_into`)
    if name == _ADAM_AMSGRAD:
        return OPT_ADAM_AMSGRAD
    if name == _ADAMW_AMSGRAD:
        return OPT_ADAMW_AMSGRAD
    return -1


def _schedule_code(name: String) -> Int:
    """_x_sequence_model.py _SCHED."""
    if name == "constant":
        return 0
    if name == "step":
        return 1
    if name == "exponential":
        return 2
    if name == "multi_step":
        return 3
    if name == "cosine":
        return 4
    if name == "cosine_warm_restarts":
        return 5
    if name == "linear_warmup":
        return 6
    if name == "one_cycle":
        return 7
    if name == "reduce_on_plateau":
        return 8
    if name == "linear":
        return 9
    if name == "constant_factor":
        return 10
    if name == "polynomial":
        return 11
    if name == "cyclic":
        return 12
    if name == "warmup_cosine":
        return 13
    return -1


def _reduction_code(name: String) -> Int:
    if name == "mean":
        return 0
    if name == "sum":
        return 1
    if name == "batchmean":
        return 2
    return -1


def _or(v: SchemaValue, default: Float64) raises -> Float64:
    """The door's `_or`: the default for None, else float()."""
    return default if v.kind == SCHEMA_VALUE_NONE else seq_py_float(v)


def _need(v: SchemaValue, what: String) raises -> Float64:
    if v.kind == SCHEMA_VALUE_NONE:
        raise Error("ValueError: " + what)
    return seq_py_float(v)


def _clip_norm(v: SchemaValue, lamb: Bool) raises -> Float64:
    """The door's `_clip_norm`: 'auto' is timm's 1.0 for lamb, no clip otherwise; None does not clip."""
    if v.kind == SCHEMA_VALUE_NONE:
        return 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        if v.text == "auto":
            return 1.0 if lamb else 0.0
        raise Error("ValueError: max_grad_norm must be a number >= 0, None or 'auto'")
    return seq_py_float(v)


def _amp_words(o: List[SchemaValue], opt: Int) raises -> List[Float64]:
    """compile's mixed-precision options (lane mixed-precision; autograd/amp.mojo): their refusals and the
    NN_AMP_WORDS words [NN_AMP_MARK, dtype, scaler, init_scale, growth_factor, backoff_factor, growth_interval], or
    nothing when autocast is None and grad_scaler is False."""
    ref ac = o[_A_AUTOCAST]
    var kind = AMP_OFF
    if ac.kind != SCHEMA_VALUE_NONE:
        if ac.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: autocast must be None, 'float16' or 'bfloat16'")
        if ac.text == "float16":
            kind = AMP_FLOAT16
        elif ac.text == "bfloat16":
            kind = AMP_BFLOAT16
        else:
            raise Error("ValueError: autocast must be None, 'float16' or 'bfloat16'")
    var scaler = seq_py_truthy(o[_A_GRAD_SCALER])
    if kind == AMP_OFF and not scaler:
        return List[Float64]()
    ref gi = o[_A_GROWTH_INTERVAL]
    if not seq_py_is_int(gi):
        raise Error("TypeError: growth_interval must be an integer")
    var init_scale = seq_py_float(o[_A_INIT_SCALE])
    var growth = seq_py_float(o[_A_GROWTH_FACTOR])
    var backoff = seq_py_float(o[_A_BACKOFF_FACTOR])
    var interval = seq_py_float(gi)
    nn_amp_admit(kind, scaler, init_scale, growth, backoff, interval)
    var cfg = AmpConfig()
    cfg.kind = kind
    cfg.scaler = scaler
    nn_amp_admit_fit(cfg, opt, False, opt == NN_OPT_ADAFACTOR, opt == NN_OPT_LAMB, opt == NN_OPT_RADAM
                     or opt == NN_OPT_ADADELTA)
    # audit w673: no conditional inside a typed list literal (this session's compile lesson)
    var scaler_word = Float64(1.0) if scaler else Float64(0.0)
    var w: List[Float64] = [Float64(NN_AMP_MARK), Float64(kind), scaler_word]
    if scaler:
        w.append(init_scale)
        w.append(growth)
        w.append(backoff)
        w.append(interval)
    else:
        w.append(AMP_INIT_SCALE)
        w.append(AMP_GROWTH_FACTOR)
        w.append(AMP_BACKOFF_FACTOR)
        w.append(Float64(AMP_GROWTH_INTERVAL))
    return w^


# ---------------------------------------------------------------------------------------------------------------
# lane w650 (S6, docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task S, decisions T2 + T4): CONFIGURE TAKES OBJECTS.
# `configure(loss, optimizer, scheduler=None, *, max_grad_norm, clip_grad_value, accumulation_steps, tol,
# n_iter_no_change, param_groups, no_decay, autocast, grad_scaler)`: a loss object of mojolearn.nn
# (autograd/sequential_loss_spec.mojo), an optimizer of mojolearn.optim made WITHOUT parameters (the model supplies
# them: training/optim_member.mojo `_bind_entry`), a schedule of mojolearn.optim and a GradScaler. Their words are
# read ONCE here into the 75 option values the compile words have always been built from (`seq_compile_words`, which
# LanguageModel and the parameter groups call as before), so the stored words, the fit, the training step and its
# cost are exactly what the old string form gave for the same settings: nothing new per step, batch or epoch.
# The old form (loss='mse', optimizer='adam', lr=..., the ~70 flattened options) is removed (TOMBSTONE below).
# TOMBSTONE: Sequential.configure's string tables and flattened options (the public form) deleted 2026-12-23 by lane
# w650; code recoverable at the parent of that commit. Restore: docs/TOMBSTONES.md "Sequential.configure: the string
# tables and the flattened options".
comptime _N_LOSS = 0
comptime _N_OPTIMIZER = 1
comptime _N_SCHEDULER = 2
comptime _N_MAX_GRAD_NORM = 3
comptime _N_CLIP_VALUE = 4
comptime _N_ACCUMULATION = 5
comptime _N_TOL = 6
comptime _N_NO_CHANGE = 7
comptime _N_PARAM_GROUPS = 8
comptime _N_NO_DECAY = 9
comptime _N_AUTOCAST = 10
comptime _N_GRAD_SCALER = 11
comptime _CONFIGURE_PARAMS = 12
#: the families and kinds configure reads (core/member_families.mojo; core/schema/nn_optim.json, nn_schedule.json)
comptime _FAMILY_NN_LAYER = 64
comptime _FAMILY_NN_OPTIM = 66
comptime _FAMILY_NN_SCHEDULE = 67
comptime _K_SGD = 0
comptime _K_ADAM = 1
comptime _K_ADAMW = 2
comptime _K_RMSPROP = 3
comptime _K_ADAGRAD = 4
comptime _K_LION = 5
comptime _K_ADAFACTOR = 6
comptime _K_LAMB = 7
comptime _K_ADAMAX = 8
comptime _K_NADAM = 9
comptime _K_GRAD_SCALER = 11
comptime _K_RADAM = 12
comptime _K_ADADELTA = 13
comptime _S_STEP = 0
comptime _S_EXPONENTIAL = 1
comptime _S_ONECYCLE = 2
comptime _S_CONSTANT = 3
comptime _S_WARMUP_LINEAR = 4
comptime _S_WARMUP_COSINE = 5
comptime _S_MULTI_STEP = 6
comptime _S_COSINE = 7
comptime _S_WARM_RESTARTS = 8
comptime _S_PLATEAU = 9
comptime _S_LINEAR = 10
comptime _S_POLYNOMIAL = 11
comptime _S_CYCLIC = 12
comptime _S_CONSTANT_FACTOR = 13  # task O's torch-meaning ConstantLR (the hand-off in `_schedule_into`)
#: MultiStepLR's words: [1] the milestone count, the milestones at `schedule_milestone_word`
#: (training/schedule_spec_words.mojo)
comptime _MS_COUNT = 1
comptime _MS_GAMMA = 10
comptime _MS_LAST_EPOCH = 11


def _sv_int(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, x, String(""))


def _sv_float(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _sv_bool(x: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if x else 0.0, String(""))


def _sv_text(x: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, x)


def _sv_none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _configure_defaults() -> List[SchemaValue]:
    """The 75 option values of the compile words at the old signature's defaults (the order of the `_O_*`, `_X_*`,
    `_A_*` and `_W_WEIGHT` places above; the same values LanguageModel's list gives its first 68). Once per configure."""
    var o: List[SchemaValue] = [
        _sv_text("mse"), _sv_text("adam"), _sv_float(0.001), _sv_none(), _sv_bool(False),
        _sv_float(0.9), _sv_float(0.999), _sv_none(), _sv_none(), _sv_text("constant"),
        _sv_int(1.0), _sv_none(), _sv_float(1.0), _sv_float(1e-4), _sv_int(0.0),
        _sv_text("mean"), _sv_float(1.0), _sv_float(1.0), _sv_int(0.0), _sv_bool(False),
        _sv_float(0.99), _sv_bool(False), _sv_float(0.0), _sv_float(0.0), _sv_none(),
        _sv_bool(False), _sv_bool(False), _sv_none(), _sv_none(), _sv_float(0.0),
        _sv_none(), _sv_int(1.0), _sv_int(0.0), _sv_none(), _sv_float(0.3),
        _sv_text("cos"), _sv_float(25.0), _sv_float(1e4), _sv_bool(False), _sv_none(),
        _sv_int(10.0), _sv_float(1e-4), _sv_int(0.0), _sv_float(0.0), _sv_bool(True),
        _sv_none(), _sv_none(),
        _sv_float(1.0 / 3.0), _sv_float(1.0), _sv_int(5.0), _sv_float(1.0), _sv_none(),
        _sv_none(), _sv_int(2000.0), _sv_none(), _sv_text("triangular"), _sv_none(),
        _sv_text("cycle"), _sv_float(4e-3), _sv_bool(False), _sv_float(0.9), _sv_none(),
        _sv_int(1.0), _sv_bool(True), _sv_bool(False), _sv_float(1.0), _sv_int(-100.0),
        _sv_int(1.0),
        _sv_none(), _sv_bool(False), _sv_float(65536.0), _sv_float(2.0), _sv_float(0.5), _sv_int(2000.0),
        _sv_none(),
    ]
    return o^


def _object_of(v: SchemaValue, what: String, takes: String, family: Int) raises -> Int:
    """The kind of the object `v` gives configure's `what`, refused in words when it is not one (`takes` says what
    it takes; a text is an old loss / optimizer / schedule name, removed in lane w650)."""
    if v.kind == SCHEMA_VALUE_TEXT:
        raise Error("TypeError: Sequential.configure: " + what + " takes " + takes + "; a name such as '" + v.text
            + "' is not taken: give the object itself")
    if v.kind != SCHEMA_VALUE_ESTIMATOR or len(v.nested) < 1:
        raise Error("TypeError: Sequential.configure: " + what + " takes " + takes)
    ref n = v.nested[0]
    if n.family != family or len(n.words) < 1:
        raise Error("TypeError: Sequential.configure: " + what + " takes " + takes + ", got "
            + (n.name.copy() if n.name.byte_length() > 0 else String("another object")))
    return n.kind


def _w(n: SchemaNested, k: Int, default: Float64) -> Float64:
    """Word k of a nested object's words (`default` past their end)."""
    return n.words[k] if k < len(n.words) else default


def _no(cond: Bool, cls: String, text: String) raises:
    if cond:
        raise Error("ValueError: Sequential.configure: " + cls + ": " + text)


def _loss_into(mut o: List[SchemaValue], v: SchemaValue) raises:
    """The loss object's words (autograd/sequential_loss_spec.mojo THE LOSS WORDS) into the option values."""
    var kind = _object_of(v, "loss", "a loss of mojolearn.nn (nn.MSELoss(), nn.CrossEntropyLoss(), ...)",
                          _FAMILY_NN_LAYER)
    ref n = v.nested[0]
    if not seq_is_loss_kind(kind) or len(n.words) < SEQ_LOSS_WORDS:
        raise Error("TypeError: Sequential.configure: loss takes a loss of mojolearn.nn (nn.MSELoss(), "
            + "nn.CrossEntropyLoss(), ...), got " + n.name)
    var code = Int(n.words[SEQ_LOSS_W_CODE])
    var name = seq_loss_name(code)
    o[_O_LOSS] = _sv_text(name)
    var red = Int(n.words[SEQ_LOSS_W_REDUCTION])
    o[_O_REDUCTION] = _sv_text(String("sum") if red == 1 else (String("batchmean") if red == 2 else String("mean")))
    var scalar = n.words[SEQ_LOSS_W_SCALAR]
    var flags = Int(n.words[SEQ_LOSS_W_FLAGS])
    if code == SEQ_LOSS_HUBER:
        o[_O_HUBER] = _sv_float(scalar)
    elif code == SEQ_LOSS_SMOOTH_L1:
        o[_O_BETA] = _sv_float(scalar)
    elif code == SEQ_LOSS_BCE_WITH_LOGITS:
        o[_O_POS_WEIGHT] = _sv_float(scalar)
    elif code == SEQ_LOSS_CTC:
        o[_O_BLANK] = _sv_int(scalar)
        o[_O_ZERO_INFINITY] = _sv_bool((flags & 1) != 0)
    elif code == SEQ_LOSS_POISSON_NLL:
        o[_X_LOG_INPUT] = _sv_bool((flags & 1) != 0)
        o[_X_FULL] = _sv_bool((flags & 2) != 0)
    elif code == SEQ_LOSS_HINGE_EMBEDDING or code == SEQ_LOSS_MULTI_MARGIN:
        o[_X_MARGIN] = _sv_float(scalar)
    elif code == SEQ_LOSS_CROSS_ENTROPY or code == SEQ_LOSS_KL_DIV:
        # lane w1369: -label_smoothing, or 2 for log_target (1 otherwise), in the place a loss without a scalar of its
        # own reads below (`seq_compile_words`' last branch)
        o[_O_HUBER] = _sv_float(scalar)
    o[_X_IGNORE_INDEX] = _sv_int(n.words[SEQ_LOSS_W_IGNORE])
    o[_X_P] = _sv_int(n.words[SEQ_LOSS_W_P])
    var count = Int(n.words[SEQ_LOSS_W_WEIGHTS])
    if count > 0:
        if len(n.words) < SEQ_LOSS_WORDS + count:
            raise Error("RuntimeError: mojolearn core: " + n.name + "'s class weights are cut short")
        var items = List[Float64](capacity=count)
        for k in range(count):  # small-loop(the classes' weights, once per configure)
            items.append(n.words[SEQ_LOSS_WORDS + k])
        o[_W_WEIGHT] = SchemaValue(items^)


def _optimizer_into(mut o: List[SchemaValue], v: SchemaValue) raises -> Int:
    """The optimizer object's NEW words (training/optim_member.mojo THE C FORM) into the option values; returns its
    kind. A setting the fit's optimizer does not have is refused in words naming it."""
    var kind = _object_of(v, "optimizer", "an optimizer of mojolearn.optim made without parameters "
                          + "(optim.AdamW(lr=1e-3), optim.SGD(lr=0.1, momentum=0.9), ...)", _FAMILY_NN_OPTIM)
    ref n = v.nested[0]
    var cls = n.name.copy()
    o[_O_LR] = _sv_float(_w(n, 1, 0.001))
    # lane w667 (task O): an optimizer made with `groups` (NEW word 256, training/optim_member.mojo `_new_groups`) names
    # its groups' parameters by their COUNT over arrays it is given; configure's model names them by layer or name in
    # configure's own param_groups (the same ParamGroup values, autograd/nn_pgseq.mojo): refused here, never ignored
    _no(_w(n, 256, 0.0) != 0.0, cls, "parameter groups are configure's: give them as configure(param_groups=[...]) "
        + "(each ParamGroup naming its 'layers' or parameter names), and the optimizer none")
    if kind == _K_SGD or kind == _K_ADAM or kind == _K_ADAMW:
        # the torch trio: [6] accumulation_steps [7] maximize [8] resident [15 ..] module (lane w662: words 9 .. 13,
        # the removed lr_schedule, and its refusal here are gone: a schedule takes its optimizer)
        _no(_w(n, 6, 1.0) != 1.0, cls, "accumulation_steps is configure's (configure(accumulation_steps=...))")
        _no(_w(n, 7, 0.0) != 0.0, cls, "maximize=True is not served by Sequential's fit (it minimizes the loss)")
        _no(_w(n, 8, -1.0) != -1.0, cls, "resident is the standalone optimizer's; Sequential's fit keeps its "
            + "optimizer state with the model: give resident=None")
        _no(_w(n, 15, 0.0) != 0.0, cls, "an optimizer given to configure is made without parameters (the model "
            + "supplies them), not over module=")
    if kind == _K_SGD:
        # [2] momentum [3] dampening [4] weight_decay [5] nesterov: momentum 0 is the fit's 'sgd', else 'momentum'
        _no(_w(n, 3, 0.0) != 0.0, cls, "dampening is not served by Sequential's fit; give dampening=0")
        var momentum = _w(n, 2, 0.0)
        o[_O_WD] = _sv_float(_w(n, 4, 0.0))
        if momentum == 0.0:
            o[_O_OPTIMIZER] = _sv_text("sgd")
        else:
            o[_O_OPTIMIZER] = _sv_text("momentum")
            o[_O_MOMENTUM] = _sv_float(momentum)
            o[_O_NESTEROV] = _sv_bool(_w(n, 5, 0.0) != 0.0)
    elif kind == _K_ADAM or kind == _K_ADAMW:
        # [2] beta1 [3] beta2 [4] eps [5] weight_decay [14] amsgrad (0 / 1) [20] Adam's decoupled_weight_decay
        # (lane w655, task O: Adam(decoupled_weight_decay=True) is AdamW's rule, so the fit's 'adamw')
        # lane w1065: amsgrad=True is a kind of its own (its fit keeps max_exp_avg_sq, `nn_opt_keeps_third`)
        var decoupled = kind == _K_ADAMW or _w(n, 20, 0.0) != 0.0
        if _w(n, 14, 0.0) > 0.0:
            o[_O_OPTIMIZER] = _sv_text(String(_ADAMW_AMSGRAD) if decoupled else String(_ADAM_AMSGRAD))
        else:
            o[_O_OPTIMIZER] = _sv_text(String("adamw") if decoupled else String("adam"))
        o[_O_BETA1] = _sv_float(_w(n, 2, 0.9))
        o[_O_BETA2] = _sv_float(_w(n, 3, 0.999))
        o[_O_EPS] = _sv_float(_w(n, 4, 1e-8))
        o[_O_WD] = _sv_float(_w(n, 5, 0.0))
    elif kind == _K_RMSPROP:
        # [2] alpha [3] eps [4] weight_decay [5] momentum [6] centered [7] maximize (lane w655) [12 ..] module
        _no(_w(n, 12, 0.0) != 0.0, cls, "an optimizer given to configure is made without parameters, not over module=")
        _no(_w(n, 7, 0.0) != 0.0, cls, "maximize=True is not served by Sequential's fit (it minimizes the loss)")
        o[_O_OPTIMIZER] = _sv_text("rmsprop")
        o[_O_ALPHA] = _sv_float(_w(n, 2, 0.99))
        o[_O_EPS] = _sv_float(_w(n, 3, 1e-8))
        o[_O_WD] = _sv_float(_w(n, 4, 0.0))
        o[_O_MOMENTUM] = _sv_float(_w(n, 5, 0.0))
        o[_O_CENTERED] = _sv_bool(_w(n, 6, 0.0) != 0.0)
    elif kind == _K_ADAGRAD:
        # [2] lr_decay [3] weight_decay [4] initial_accumulator_value [5] eps [6] maximize (lane w655) [12 ..] module
        _no(_w(n, 12, 0.0) != 0.0, cls, "an optimizer given to configure is made without parameters, not over module=")
        _no(_w(n, 6, 0.0) != 0.0, cls, "maximize=True is not served by Sequential's fit (it minimizes the loss)")
        o[_O_OPTIMIZER] = _sv_text("adagrad")
        o[_O_LR_DECAY] = _sv_float(_w(n, 2, 0.0))
        o[_O_WD] = _sv_float(_w(n, 3, 0.0))
        o[_O_INITIAL_ACC] = _sv_float(_w(n, 4, 0.0))
        o[_O_EPS] = _sv_float(_w(n, 5, 1e-10))
    elif kind == _K_ADAFACTOR:
        # [2] beta2_decay [3] eps1 [4] eps1 given [5] eps2 [6] d [7] weight_decay [8] maximize [12 ..] module: the
        # fit's Adafactor is torch's at beta2_decay -0.8, eps2 1e-3 and d 1 (its eps is torch's eps1, None: the float32
        # machine epsilon)
        _no(_w(n, 12, 0.0) != 0.0, cls, "an optimizer given to configure is made without parameters, not over module=")
        _no(_w(n, 2, -0.8) != -0.8 or _w(n, 5, 1e-3) != 1e-3 or _w(n, 6, 1.0) != 1.0, cls,
            "Sequential's fit trains Adafactor at beta2_decay=-0.8, eps=(eps1, 1e-3) and d=1.0")
        _no(_w(n, 8, 0.0) != 0.0, cls, "maximize=True is not served by Sequential's fit (it minimizes the loss)")
        o[_O_OPTIMIZER] = _sv_text("adafactor")
        o[_O_EPS] = _sv_float(_w(n, 3, 0.0)) if _w(n, 4, 0.0) != 0.0 else _sv_none()
        o[_O_WD] = _sv_float(_w(n, 7, 0.0))
    elif kind == _K_LAMB:
        # [2] bias_correction [3] beta1 [4] beta2 [5] eps [6] weight_decay [7] grad_averaging [8] max_grad_norm
        # [9] max_grad_norm given [10] trust_clip [11] always_adapt [12 ..] module
        _no(_w(n, 12, 0.0) != 0.0, cls, "an optimizer given to configure is made without parameters, not over module=")
        _no(_w(n, 2, 1.0) == 0.0 or _w(n, 7, 1.0) == 0.0, cls,
            "Sequential's fit trains LAMB with bias_correction=True and grad_averaging=True")
        o[_O_OPTIMIZER] = _sv_text("lamb")
        o[_O_BETA1] = _sv_float(_w(n, 3, 0.9))
        o[_O_BETA2] = _sv_float(_w(n, 4, 0.999))
        o[_O_EPS] = _sv_float(_w(n, 5, 1e-6))
        o[_O_WD] = _sv_float(_w(n, 6, 0.01))
        o[_O_MAX_GRAD_NORM] = _sv_float(_w(n, 8, 1.0)) if _w(n, 9, 1.0) != 0.0 else _sv_none()
        o[_O_TRUST_CLIP] = _sv_bool(_w(n, 10, 0.0) != 0.0)
        o[_O_ALWAYS_ADAPT] = _sv_bool(_w(n, 11, 0.0) != 0.0)
    elif kind == _K_ADAMAX or kind == _K_NADAM or kind == _K_RADAM:
        # [2] beta1 [3] beta2 [4] eps [5] weight_decay; NAdam [6] momentum_decay [7] decoupled_weight_decay; RAdam
        # [6] decoupled_weight_decay [7] maximize; [12 ..] module (RAdam's: lane w703)
        # lane w655 (task O): Adamax's maximize is word 6, NAdam's word 8 (RAdam's word 7, as before)
        var maximize_word = 7 if kind == _K_RADAM else (8 if kind == _K_NADAM else 6)
        _no(_w(n, 12, 0.0) != 0.0 or _w(n, maximize_word, 0.0) != 0.0, cls,
            "an optimizer given to configure is made without parameters and minimizes (no module=, no maximize)")
        o[_O_OPTIMIZER] = _sv_text(String("adamax") if kind == _K_ADAMAX else (String("nadam") if kind == _K_NADAM
                                   else String("radam")))
        o[_O_BETA1] = _sv_float(_w(n, 2, 0.9))
        o[_O_BETA2] = _sv_float(_w(n, 3, 0.999))
        o[_O_EPS] = _sv_float(_w(n, 4, 1e-8))
        o[_O_WD] = _sv_float(_w(n, 5, 0.0))
        if kind == _K_NADAM:
            o[_X_MOMENTUM_DECAY] = _sv_float(_w(n, 6, 4e-3))
            o[_X_DECOUPLED] = _sv_bool(_w(n, 7, 0.0) != 0.0)
        elif kind == _K_RADAM:
            o[_X_DECOUPLED] = _sv_bool(_w(n, 6, 0.0) != 0.0)
    elif kind == _K_ADADELTA:
        # [2] rho [3] eps [4] weight_decay [5] maximize [12 ..] module (lane w703)
        _no(_w(n, 12, 0.0) != 0.0, cls, "an optimizer given to configure is made without parameters, not over module=")
        _no(_w(n, 5, 0.0) != 0.0, cls, "maximize=True is not served by Sequential's fit (it minimizes the loss)")
        o[_O_OPTIMIZER] = _sv_text("adadelta")
        o[_X_RHO] = _sv_float(_w(n, 2, 0.9))
        o[_O_EPS] = _sv_float(_w(n, 3, 1e-6))
        o[_O_WD] = _sv_float(_w(n, 4, 0.0))
    elif kind == _K_LION:
        raise Error("ValueError: Sequential.configure: Lion is not one of the optimizers Sequential's fit trains "
            + "with (SGD, Adam, AdamW, RMSprop, Adagrad, Adafactor, LAMB, Adamax, NAdam, RAdam, Adadelta)")
    else:
        raise Error("TypeError: Sequential.configure: optimizer takes an optimizer of mojolearn.optim, got " + cls)
    return kind


def _schedule_into(mut o: List[SchemaValue], v: SchemaValue, optimizer: SchemaValue) raises:
    """The schedule object's NEW words (training/schedule_member.mojo NEW WORDS) into the option values; None is the
    constant rate. Lane w662 (task O): a schedule takes its optimizer first, as torch's; the training's rate is the
    optimizer's lr (`_optimizer_into`), the base rate of the schedule as torch's `initial_lr`, except OneCycleLR's
    max_lr, which sets it as torch's OneCycleLR sets the optimizer's (StepLR's / ExponentialLR's base_lr and the warmup
    schedules' peak_lr are removed). The schedule must be made over the optimizer configure is given (`optimizer`,
    its C handle; the schedule's words 43, 44: training/schedule_member.mojo `_W_OPT`)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return
    var kind = _object_of(v, "scheduler", "a learning-rate schedule of mojolearn.optim (StepLR, CosineAnnealingLR, "
                          + "OneCycleLR, ...) or None", _FAMILY_NN_SCHEDULE)
    ref n = v.nested[0]
    var cls = n.name.copy()
    if optimizer.kind == SCHEMA_VALUE_ESTIMATOR and len(optimizer.nested) > 0:
        var held = Int(_w(n, 43, 0.0)) + (Int(_w(n, 44, 0.0)) << 32)
        if held != Int(optimizer.nested[0].handle):
            raise Error("ValueError: Sequential.configure: scheduler " + cls + " was made over another optimizer; "
                + "make it over the optimizer given to configure (" + cls + "(optimizer, ...))")
    if kind == _S_STEP:
        o[_O_SCHEDULE] = _sv_text("step")
        o[_O_STEP_SIZE] = _sv_int(_w(n, 2, 1.0))
        o[_O_GAMMA] = _sv_float(_w(n, 3, 0.1))
        _no(_w(n, 4, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    elif kind == _S_EXPONENTIAL:
        o[_O_SCHEDULE] = _sv_text("exponential")
        o[_O_GAMMA] = _sv_float(_w(n, 2, 0.1))
        _no(_w(n, 3, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    elif kind == _S_ONECYCLE:
        # [1] max_lr [2] total_steps [3] pct_start [4] anneal_strategy (0 cos, 1 linear) [5] div_factor
        # [6] final_div_factor [7] three_phase [8] cycle_momentum (lane w655: torch's default True, which the fit
        # refuses in its words below: it cycles the rate only) [11] total_steps given [12] epochs [14] steps_per_epoch
        o[_O_SCHEDULE] = _sv_text("one_cycle")
        o[_O_LR] = _sv_float(_w(n, 1, 0.0))
        var total = _w(n, 2, 0.0) if _w(n, 11, 0.0) != 0.0 else _w(n, 12, 0.0) * _w(n, 14, 0.0)
        o[_O_TOTAL_STEPS] = _sv_int(total)
        o[_O_PCT_START] = _sv_float(_w(n, 3, 0.3))
        o[_O_ANNEAL] = _sv_text(String("linear") if _w(n, 4, 0.0) == 1.0 else String("cos"))
        o[_O_DIV_FACTOR] = _sv_float(_w(n, 5, 25.0))
        o[_O_FINAL_DIV] = _sv_float(_w(n, 6, 1e4))
        o[_O_THREE_PHASE] = _sv_bool(_w(n, 7, 0.0) != 0.0)
        o[_O_CYCLE_MOMENTUM] = _sv_bool(_w(n, 8, 1.0) != 0.0)
    elif kind == _S_CONSTANT or kind == _S_WARMUP_LINEAR or kind == _S_WARMUP_COSINE:
        # [2] warmup_steps [3] total_steps [4] total_steps given [5] min_lr (lane w662: the peak rate is the optimizer's;
        # word 1, the removed peak_lr, is no longer read)
        var warmup = _w(n, 2, 0.0)
        if kind == _S_CONSTANT:
            _no(warmup != 0.0, cls, "a warmup is served by WarmupLinearLR and WarmupCosineLR; ConstantWithWarmupLR is "
                + "the optimizer's constant rate here (warmup_steps=0)")
            return
        _no(_w(n, 4, 0.0) == 0.0, cls, "Sequential's fit needs total_steps (optimizer steps)")
        o[_O_WARMUP] = _sv_int(warmup)
        o[_O_TOTAL_STEPS] = _sv_int(_w(n, 3, 0.0))
        if kind == _S_WARMUP_LINEAR:
            _no(_w(n, 5, 0.0) != 0.0, cls, "Sequential's fit decays linearly to 0: give min_lr=0.0")
            o[_O_SCHEDULE] = _sv_text("linear_warmup")
        else:
            o[_O_SCHEDULE] = _sv_text("warmup_cosine")
            o[_O_ETA_MIN] = _sv_float(_w(n, 5, 0.0))
    elif kind == _S_MULTI_STEP:
        var count = Int(_w(n, _MS_COUNT, 0.0))
        var items = List[Float64](capacity=count)
        for k in range(count):  # small-loop(the milestones, once per configure)
            items.append(_w(n, schedule_milestone_word(k), 0.0))
        o[_O_SCHEDULE] = _sv_text("multi_step")
        o[_O_MILESTONES] = SchemaValue(items^)
        o[_O_GAMMA] = _sv_float(_w(n, _MS_GAMMA, 0.1))
        _no(_w(n, _MS_LAST_EPOCH, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    elif kind == _S_COSINE:
        o[_O_SCHEDULE] = _sv_text("cosine")
        o[_O_T_MAX] = _sv_float(_w(n, 1, 0.0))
        o[_O_ETA_MIN] = _sv_float(_w(n, 2, 0.0))
        _no(_w(n, 3, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    elif kind == _S_WARM_RESTARTS:
        o[_O_SCHEDULE] = _sv_text("cosine_warm_restarts")
        o[_O_T_0] = _sv_float(_w(n, 1, 0.0))
        o[_O_T_MULT] = _sv_int(_w(n, 2, 1.0))
        o[_O_ETA_MIN] = _sv_float(_w(n, 3, 0.0))
        _no(_w(n, 4, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    elif kind == _S_PLATEAU:
        # [1] mode (0 'min') [2] factor [3] patience [4] threshold [5] threshold_mode (0 'rel') [6] cooldown
        # [7] min_lr [8] eps
        _no(_w(n, 1, 0.0) != 0.0, cls, "Sequential's fit lowers the rate when the loss stops falling: give mode='min'")
        _no(_w(n, 5, 0.0) != 0.0, cls, "Sequential's fit compares relative improvements: give threshold_mode='rel'")
        _no(_w(n, 8, 1e-8) != 1e-8, cls, "Sequential's fit skips rate changes below 1e-8 (PyTorch's eps default)")
        o[_O_SCHEDULE] = _sv_text("reduce_on_plateau")
        o[_O_FACTOR] = _sv_float(_w(n, 2, 0.1))
        o[_O_PATIENCE] = _sv_int(_w(n, 3, 10.0))
        o[_O_THRESHOLD] = _sv_float(_w(n, 4, 1e-4))
        o[_O_COOLDOWN] = _sv_int(_w(n, 6, 0.0))
        o[_O_MIN_LR] = _sv_float(_w(n, 7, 0.0))
    elif kind == _S_LINEAR:
        o[_O_SCHEDULE] = _sv_text("linear")
        o[_X_START_FACTOR] = _sv_float(_w(n, 1, 1.0 / 3.0))
        o[_X_END_FACTOR] = _sv_float(_w(n, 2, 1.0))
        o[_X_TOTAL_ITERS] = _sv_int(_w(n, 3, 5.0))
        _no(_w(n, 4, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    elif kind == _S_POLYNOMIAL:
        o[_O_SCHEDULE] = _sv_text("polynomial")
        o[_X_TOTAL_ITERS] = _sv_int(_w(n, 1, 5.0))
        o[_X_POWER] = _sv_float(_w(n, 2, 1.0))
        _no(_w(n, 3, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    elif kind == _S_CYCLIC:
        # [1] base_lr [2] given [3] max_lr [4] given [5] step_size_up [6] step_size_down [7] given [8] mode
        # (0 triangular, 1 triangular2, 2 exp_range) [9] gamma [10] scale_mode (0 cycle, 1 iterations)
        # [11] cycle_momentum [12] base_momentum [13] max_momentum [14] last_epoch (training/schedule_member.mojo)
        o[_O_SCHEDULE] = _sv_text("cyclic")
        o[_X_BASE_LR] = _sv_float(_w(n, 1, 0.0)) if _w(n, 2, 0.0) != 0.0 else _sv_none()
        o[_X_MAX_LR] = _sv_float(_w(n, 3, 0.0)) if _w(n, 4, 0.0) != 0.0 else _sv_none()
        o[_X_STEP_SIZE_UP] = _sv_int(_w(n, 5, 2000.0))
        o[_X_STEP_SIZE_DOWN] = _sv_int(_w(n, 6, 0.0)) if _w(n, 7, 0.0) != 0.0 else _sv_none()
        var mode = Int(_w(n, 8, 0.0))
        o[_X_MODE] = _sv_text(String("triangular2") if mode == 1 else (String("exp_range") if mode == 2
                              else String("triangular")))
        o[_O_GAMMA] = _sv_float(_w(n, 9, 1.0))
        o[_X_SCALE_MODE] = _sv_text(String("iterations") if _w(n, 10, 0.0) == 1.0 else String("cycle"))
        o[_O_CYCLE_MOMENTUM] = _sv_bool(_w(n, 11, 1.0) != 0.0)
        _no(_w(n, 14, -1.0) != -1.0, cls, "the fit starts at step 0: give last_epoch=-1")
    elif kind == _S_CONSTANT_FACTOR:
        # torch's ConstantLR(factor=1/3, total_iters=5, last_epoch=-1), the fit's constant_factor: its class is task O's
        # (docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task O: "ConstantLR with torch's meaning (configure's
        # 'constant_factor' body) and the warmup form under its Hugging Face name"), kind 13 with the words
        # [1] factor [2] total_iters [3] last_epoch (lane w655: made; the warmup form is ConstantWithWarmupLR, kind 3)
        o[_O_SCHEDULE] = _sv_text("constant_factor")
        o[_O_FACTOR] = _sv_float(_w(n, 1, 1.0 / 3.0))
        o[_X_TOTAL_ITERS] = _sv_int(_w(n, 2, 5.0))
        _no(_w(n, 3, -1.0) != -1.0, cls, "the fit starts at epoch 0: give last_epoch=-1")
    else:
        # audit w673: SequentialLR, ChainedScheduler, LambdaLR and MultiplicativeLR (kinds 14 .. 17) are schedules of
        # mojolearn.optim too; the words said "takes a learning-rate schedule ..., got SequentialLR", which is one
        raise Error("ValueError: Sequential.configure: Sequential's fit does not train with " + cls + "; give StepLR, "
            + "ExponentialLR, MultiStepLR, CosineAnnealingLR, CosineAnnealingWarmRestarts, ReduceLROnPlateau, LinearLR, "
            + "PolynomialLR, ConstantLR, OneCycleLR, CyclicLR, WarmupLinearLR, WarmupCosineLR or "
            + "ConstantWithWarmupLR(warmup_steps=0), or None")


def _scaler_into(mut o: List[SchemaValue], v: SchemaValue) raises:
    """grad_scaler: None (no scaling) or a GradScaler (training/optim_member.mojo: [1] init_scale [2] growth_factor
    [3] backoff_factor [4] growth_interval [5] enabled) into the mixed-precision option values."""
    if v.kind == SCHEMA_VALUE_NONE:
        return
    var kind = _object_of(v, "grad_scaler", "a mojolearn.optim.GradScaler or None", _FAMILY_NN_OPTIM)
    ref n = v.nested[0]
    if kind != _K_GRAD_SCALER:
        raise Error("TypeError: Sequential.configure: grad_scaler takes a mojolearn.optim.GradScaler or None, got "
            + n.name)
    if _w(n, 5, 1.0) == 0.0:
        return  # GradScaler(enabled=False): no scaling, as torch's
    o[_A_GRAD_SCALER] = _sv_bool(True)
    o[_A_INIT_SCALE] = _sv_float(_w(n, 1, 65536.0))
    o[_A_GROWTH_FACTOR] = _sv_float(_w(n, 2, 2.0))
    o[_A_BACKOFF_FACTOR] = _sv_float(_w(n, 3, 0.5))
    o[_A_GROWTH_INTERVAL] = _sv_int(_w(n, 4, 2000.0))


def seq_configure_options(f: List[SchemaValue]) raises -> List[SchemaValue]:
    """configure's 12 final values (loss, optimizer, scheduler and the training options) as the 75 option values of
    the compile words (`seq_compile_words`). Once per configure call."""
    if len(f) != _CONFIGURE_PARAMS:
        raise Error("RuntimeError: mojolearn core: Sequential.configure reads " + String(_CONFIGURE_PARAMS)
            + " parameters, got " + String(len(f)))
    var o = _configure_defaults()
    _loss_into(o, f[_N_LOSS])
    var kind = _optimizer_into(o, f[_N_OPTIMIZER])
    _schedule_into(o, f[_N_SCHEDULER], f[_N_OPTIMIZER])
    if f[_N_MAX_GRAD_NORM].kind != SCHEMA_VALUE_NONE:
        _no(kind == _K_LAMB, "LAMB", "LAMB clips with its own max_grad_norm (LAMB(max_grad_norm=...)); give "
            + "configure's max_grad_norm=None")
        o[_O_MAX_GRAD_NORM] = f[_N_MAX_GRAD_NORM].copy()
    o[_X_CLIP_GRAD_VALUE] = f[_N_CLIP_VALUE].copy()
    o[_X_ACCUMULATION_STEPS] = f[_N_ACCUMULATION].copy()
    o[_O_TOL] = f[_N_TOL].copy()
    o[_O_NO_CHANGE] = f[_N_NO_CHANGE].copy()
    o[_O_PARAM_GROUPS] = f[_N_PARAM_GROUPS].copy()
    o[_O_NO_DECAY] = f[_N_NO_DECAY].copy()
    o[_A_AUTOCAST] = f[_N_AUTOCAST].copy()
    _scaler_into(o, f[_N_GRAD_SCALER])
    return o^


def seq_compile_words(o: List[SchemaValue]) raises -> List[Float64]:
    """compile's checks and words (module note) from its 75 option values in the old signature's order (configure's
    objects read into them by `seq_configure_options`; LanguageModel's own list)."""
    if len(o) != _COMPILE_PARAMS and len(o) != _COMPILE_PARAMS + _AMP_PARAMS and len(o) != _W_WEIGHT + 1:
        raise Error("RuntimeError: mojolearn core: Sequential.configure reads " + String(_COMPILE_PARAMS) + ", "
            + String(_COMPILE_PARAMS + _AMP_PARAMS) + " or " + String(_W_WEIGHT + 1) + " parameters, got "
            + String(len(o)))
    var loss_name = _text(o[_O_LOSS])
    # lane w600a (S2): torch's per-class weight of cross_entropy and nll, read once here (`_class_weight_words`)
    var class_weight = List[Float64]()
    if len(o) > _W_WEIGHT and o[_W_WEIGHT].kind != SCHEMA_VALUE_NONE:
        class_weight = _class_weight_words(o[_W_WEIGHT], loss_name)
    var optimizer = _text(o[_O_OPTIMIZER])
    var schedule = _text(o[_O_SCHEDULE])
    var loss = seq_loss_code(loss_name)
    if loss < 0:
        raise Error("ValueError: loss must name a supported Sequential loss")
    var opt = _optimizer_code(optimizer)
    if opt < 0:
        raise Error("ValueError: optimizer must name a supported Sequential optimizer")
    var sched = _schedule_code(schedule)
    if sched < 0:
        raise Error("ValueError: schedule must name a supported Sequential schedule")
    var w = List[Float64](length=SEQ_COMPILE_WORDS, fill=0.0)
    w[SEQ_C_LOSS] = Float64(loss)
    w[SEQ_C_OPT] = Float64(opt)
    w[SEQ_C_LR] = seq_py_float(o[_O_LR])
    w[SEQ_C_SCHED] = Float64(sched)
    # ---- nn_optim_compile_words (bindings/nn_optim_compile_pack.mojo:97)
    var flags = 0
    var f1 = Float64(0.0)
    var f2 = Float64(0.0)
    var f7 = Float64(0.0)
    var eps = _or(o[_O_EPS], 1e-8)
    var wd = _or(o[_O_WD], 0.0)
    var kind = 0
    if optimizer == "adam" or optimizer == "adamw" or optimizer == _ADAM_AMSGRAD or optimizer == _ADAMW_AMSGRAD:
        kind = opt
        f1 = seq_py_float(o[_O_BETA1])
        f2 = seq_py_float(o[_O_BETA2])
    elif optimizer == "momentum":
        flags = 1 if seq_py_truthy(o[_O_NESTEROV]) else 0
        f1 = _or(o[_O_MOMENTUM], 0.9)
    elif optimizer == "rmsprop":
        kind = 3
        flags = 1 if seq_py_truthy(o[_O_CENTERED]) else 0
        f2 = seq_py_float(o[_O_ALPHA])
        f7 = _or(o[_O_MOMENTUM], 0.0)
    elif optimizer == "adagrad":
        kind = 4
        eps = _or(o[_O_EPS], 1e-10)
        f1 = seq_py_float(o[_O_LR_DECAY])
        f2 = seq_py_float(o[_O_INITIAL_ACC])
    elif optimizer == "adafactor":
        kind = NN_OPT_ADAFACTOR
        eps = _or(o[_O_EPS], 1.1920928955078125e-7)
    elif optimizer == "lamb":
        kind = 10
        eps = _or(o[_O_EPS], 1e-6)
        wd = _or(o[_O_WD], 0.01)
        f1 = seq_py_float(o[_O_BETA1])
        f2 = seq_py_float(o[_O_BETA2])
        flags = NN_LAMB_GRAD_AVERAGING | NN_LAMB_BIAS_CORRECTION
        if seq_py_truthy(o[_O_TRUST_CLIP]):
            flags |= 1
        if seq_py_truthy(o[_O_ALWAYS_ADAPT]):
            flags |= 2
        f7 = _clip_norm(o[_O_MAX_GRAD_NORM], True)
        if f7 > 0.0:
            flags |= NN_LAMB_CLIP
    elif optimizer == "nadam" or optimizer == "adamax" or optimizer == "radam":
        kind = NN_OPT_NADAM if optimizer == "nadam" else (NN_OPT_ADAMAX if optimizer == "adamax" else NN_OPT_RADAM)
        f1 = seq_py_float(o[_O_BETA1])
        f2 = seq_py_float(o[_O_BETA2])
        if optimizer != "adamax":
            if seq_py_truthy(o[_X_DECOUPLED]):
                flags = 1
            if optimizer == "nadam":
                f7 = _or(o[_X_MOMENTUM_DECAY], 4e-3)
    elif optimizer == "adadelta":
        kind = NN_OPT_ADADELTA
        eps = _or(o[_O_EPS], 1e-6)
        f2 = _or(o[_X_RHO], 0.9)
    var args = List[Float64](length=NN_SCHED_ARGS, fill=0.0)
    var milestones = List[Float64]()  # MultiStepLR's that a fit's epoch can equal, in the order given
    if sched == NN_SCHED_MULTI_STEP:
        ref ms = o[_O_MILESTONES]
        if ms.kind == SCHEMA_VALUE_NONE:
            raise Error("ValueError: multi_step needs milestones: a list of epochs")
        if ms.kind != SCHEMA_VALUE_NUMBERS and ms.kind != SCHEMA_VALUE_TEXT:
            # Python's len() of a scalar
            raise Error("TypeError: object of type '" + schema_text_type(ms) + "' has no len()")
        var values = seq_py_items(ms)
        for k in range(len(values)):  # small-loop(the milestones, once per configure)
            # torch's Counter key that no epoch equals (a fractional or negative number) never fires: no word of the fit
            var m = values[k]
            if m >= 0.0 and m < 9.0e15 and Float64(Int(m)) == m:
                milestones.append(m)
        for k in range(NN_SCHED_ARGS):  # small-loop(8 milestone words)
            args[k] = milestones[k] if k < len(milestones) else -1.0
    elif sched == NN_SCHED_COSINE:
        args[0] = _need(o[_O_T_MAX], "cosine needs T_max (epochs)")
        args[1] = seq_py_float(o[_O_ETA_MIN])
    elif sched == NN_SCHED_WARM_RESTARTS:
        args[0] = _need(o[_O_T_0], "cosine_warm_restarts needs T_0 (epochs)")
        args[1] = seq_py_float(o[_O_ETA_MIN])
        args[2] = seq_py_float(o[_O_T_MULT])
    elif sched == NN_SCHED_LINEAR_WARMUP:
        args[0] = seq_py_float(o[_O_WARMUP])
        args[1] = _need(o[_O_TOTAL_STEPS], "linear_warmup needs total_steps (optimizer steps)")
    elif sched == NN_SCHED_ONE_CYCLE:
        if seq_py_truthy(o[_O_CYCLE_MOMENTUM]):
            raise Error("ValueError: one_cycle with cycle_momentum=True (PyTorch's default) is not available: "
                + "this schedule cycles the learning rate only; pass cycle_momentum=False")
        var anneal = _text(o[_O_ANNEAL]) if o[_O_ANNEAL].kind == SCHEMA_VALUE_TEXT else String("")
        if anneal != "cos" and anneal != "linear":
            raise Error("ValueError: anneal_strategy must be 'cos' or 'linear'")
        args[0] = _need(o[_O_TOTAL_STEPS], "one_cycle needs total_steps (optimizer steps)")
        args[1] = seq_py_float(o[_O_PCT_START])
        args[2] = seq_py_float(o[_O_DIV_FACTOR])
        args[3] = seq_py_float(o[_O_FINAL_DIV])
        args[4] = 1.0 if anneal == "linear" else 0.0
        args[5] = 1.0 if seq_py_truthy(o[_O_THREE_PHASE]) else 0.0
    elif sched == NN_SCHED_PLATEAU:
        args[0] = _or(o[_O_FACTOR], 0.1)
        args[1] = seq_py_float(o[_O_PATIENCE])
        args[2] = seq_py_float(o[_O_THRESHOLD])
        args[3] = seq_py_float(o[_O_COOLDOWN])
        args[4] = seq_py_float(o[_O_MIN_LR])
        args[5] = 1e-8
    elif sched >= NN_SCHED_LINEAR:
        if sched == NN_SCHED_LINEAR:
            args[0] = seq_py_float(o[_X_START_FACTOR])
            args[1] = seq_py_float(o[_X_END_FACTOR])
            args[2] = seq_py_float(o[_X_TOTAL_ITERS])
        elif sched == NN_SCHED_CONSTANT_FACTOR:
            args[0] = _or(o[_O_FACTOR], 1.0 / 3.0)
            args[1] = seq_py_float(o[_X_TOTAL_ITERS])
        elif sched == NN_SCHED_POLYNOMIAL:
            args[0] = seq_py_float(o[_X_TOTAL_ITERS])
            args[1] = seq_py_float(o[_X_POWER])
        elif sched == NN_SCHED_CYCLIC:
            if seq_py_truthy(o[_O_CYCLE_MOMENTUM]):
                raise Error("ValueError: cyclic with cycle_momentum=True (PyTorch's default) is not available: "
                    + "this schedule cycles the learning rate only; pass cycle_momentum=False")
            if o[_X_SCALE_FN].kind != SCHEMA_VALUE_NONE:
                raise Error(_SCALE_FN_WORDS)
            var scale_mode = _text(o[_X_SCALE_MODE])
            if scale_mode != "cycle" and scale_mode != "iterations":
                raise Error("ValueError: scale_mode must be 'cycle' or 'iterations'")
            var mode = _text(o[_X_MODE])
            var code = -1
            if mode == "triangular":
                code = NN_CYCLIC_TRIANGULAR
            elif mode == "triangular2":
                code = NN_CYCLIC_TRIANGULAR2
            elif mode == "exp_range":
                code = NN_CYCLIC_EXP_RANGE
            else:
                raise Error("ValueError: mode must be 'triangular', 'triangular2' or 'exp_range'")
            args[0] = _or(o[_X_BASE_LR], -1.0)
            if o[_X_BASE_LR].kind != SCHEMA_VALUE_NONE and args[0] < 0.0:
                raise Error("ValueError: base_lr must be >= 0")
            args[1] = _need(o[_X_MAX_LR], "cyclic needs max_lr")
            args[2] = seq_py_float(o[_X_STEP_SIZE_UP])
            args[3] = _or(o[_X_STEP_SIZE_DOWN], args[2])
            args[4] = Float64(code)
            args[5] = _or(o[_O_GAMMA], 1.0)
        elif sched == NN_SCHED_WARMUP_COSINE:
            args[0] = seq_py_float(o[_O_WARMUP])
            args[1] = _need(o[_O_TOTAL_STEPS], "warmup_cosine needs total_steps (optimizer steps)")
            args[2] = seq_py_float(o[_O_ETA_MIN])
    nn_optim_admit(kind, flags, f1, f2, eps, wd, f7, sched, args)
    # the training words (stored only when one is set)
    var clip_norm = 0.0 if optimizer == "lamb" else _clip_norm(o[_O_MAX_GRAD_NORM], False)
    var clip_value = _or(o[_X_CLIP_GRAD_VALUE], 0.0)
    ref acc = o[_X_ACCUMULATION_STEPS]
    if acc.kind == SCHEMA_VALUE_NONE or acc.kind == SCHEMA_VALUE_BOOL or acc.kind == SCHEMA_VALUE_FLOAT:
        raise Error("TypeError: accumulation_steps must be an integer >= 1")
    var accum_f = seq_py_float(acc)
    if not (accum_f >= 1.0 and accum_f <= 65536.0 and Float64(Int(accum_f)) == accum_f):
        raise Error("ValueError: accumulation_steps must be a whole number from 1 to 65536")
    nn_train_admit(clip_norm, clip_value, Int(accum_f))
    if clip_norm > 0.0 or clip_value > 0.0 or accum_f > 1.0:
        w[SEQ_C_TRAIN] = 1.0
        w[SEQ_C_TRAIN + 1] = clip_norm
        w[SEQ_C_TRAIN + 2] = clip_value
        w[SEQ_C_TRAIN + 3] = Float64(Int(accum_f))
    # the loss words (stored only when one differs from its default)
    ref ignore = o[_X_IGNORE_INDEX]
    ref margin_p = o[_X_P]
    if ignore.kind != SCHEMA_VALUE_NONE and (ignore.kind == SCHEMA_VALUE_BOOL or ignore.kind == SCHEMA_VALUE_FLOAT
                                             or ignore.kind == SCHEMA_VALUE_TEXT):
        raise Error("TypeError: ignore_index must be an integer or None")
    if (margin_p.kind == SCHEMA_VALUE_NONE or margin_p.kind == SCHEMA_VALUE_BOOL or margin_p.kind == SCHEMA_VALUE_FLOAT
            or margin_p.kind == SCHEMA_VALUE_TEXT):
        raise Error("TypeError: p must be the integer 1 or 2")
    var ignore_f = Float64(NN_IGNORE_INDEX_DEFAULT) if ignore.kind == SCHEMA_VALUE_NONE else seq_py_float(ignore)
    var p_f = seq_py_float(margin_p)
    nn_loss_admit(ignore_f, p_f)
    var token_mask = 0
    # lane w600 (S2): ignore_index's default is torch's -100 now (was None, read as -100): -100 asks for no token mask,
    # because a target of -100 lies outside every vocabulary and the fit finds it itself (autograd/model.mojo
    # `_token_ids`: the masked head for that fit only), so a default compile keeps its words and its unmasked head
    if (ignore.kind != SCHEMA_VALUE_NONE and loss_name == "token_cross_entropy"
            and ignore_f != Float64(NN_IGNORE_INDEX_DEFAULT)):
        token_mask = 1
    if ignore_f != Float64(NN_IGNORE_INDEX_DEFAULT) or p_f != Float64(NN_MARGIN_P_DEFAULT) or token_mask != 0:
        w[SEQ_C_LOSS_WORDS] = 1.0
        w[SEQ_C_LOSS_WORDS + 1] = Float64(Int(ignore_f))
        w[SEQ_C_LOSS_WORDS + 2] = Float64(Int(p_f))
        w[SEQ_C_LOSS_WORDS + 3] = Float64(token_mask)
    w[SEQ_C_FLAGS] = Float64(flags)
    w[SEQ_C_F1] = f1
    w[SEQ_C_F2] = f2
    w[SEQ_C_EPS] = eps
    w[SEQ_C_WD] = wd
    w[SEQ_C_F7] = f7
    for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
        w[SEQ_C_SCHED_ARGS + k] = args[k]
    # ---- back in sequential_compile (bindings/sequential_description_pack.mojo:1453)
    w[SEQ_C_STEP_SIZE] = Float64(seq_py_int(o[_O_STEP_SIZE]))
    w[SEQ_C_GAMMA] = 0.1 if o[_O_GAMMA].kind == SCHEMA_VALUE_NONE else seq_py_float(o[_O_GAMMA])
    var reduction = _reduction_code(_text(o[_O_REDUCTION]))
    if reduction < 0:
        raise Error("ValueError: reduction must be 'mean', 'sum' or 'batchmean'")
    # the door's `scalar`, float() once at the end: huber_delta unless the loss names another word
    var scalar = 0.0
    if loss_name == "smooth_l1":
        scalar = seq_py_float(o[_O_BETA])
    elif loss_name == "bce_with_logits":
        scalar = seq_py_float(o[_O_POS_WEIGHT])
    elif loss_name == "ctc":
        ref blank = o[_O_BLANK]
        if not seq_py_is_int(blank) or blank.integer < 0 or blank.integer > 16777215:
            raise Error("ValueError: blank must be a non-negative integer class index")
        if reduction == 2:
            raise Error("ValueError: ctc takes reduction='mean' or 'sum'")
        var zero_infinity = seq_py_truthy(o[_O_ZERO_INFINITY])
        var blank_index = Int(blank.integer)
        scalar = Float64(-1 - blank_index) if zero_infinity else Float64(blank_index)
    elif loss_name == "poisson_nll":
        var variant = (0 if seq_py_truthy(o[_X_LOG_INPUT]) else 1) + (2 if seq_py_truthy(o[_X_FULL]) else 0)
        scalar = Float64(variant)
    elif loss_name == "hinge_embedding" or loss_name == "multi_margin":
        ref margin = o[_X_MARGIN]
        if margin.kind == SCHEMA_VALUE_NONE or margin.kind == SCHEMA_VALUE_BOOL or margin.kind == SCHEMA_VALUE_TEXT:
            raise Error("TypeError: margin must be a number")
        scalar = seq_py_float(margin)
    elif loss_name == "bce" or loss_name == "soft_margin" or loss_name == "multilabel_soft_margin":
        scalar = 1.0
    else:
        scalar = seq_py_float(o[_O_HUBER])
    w[SEQ_C_SCALAR] = scalar
    w[SEQ_C_REDUCTION] = Float64(reduction)
    w[SEQ_C_TOL] = seq_py_float(o[_O_TOL])
    w[SEQ_C_NO_CHANGE] = Float64(seq_py_int(o[_O_NO_CHANGE]))
    # lane mixed-precision: autocast and the GradScaler, admitted here and at the fit (autograd/amp.mojo), stored after
    # the compile words behind NN_AMP_MARK (before any group words) only when one is on (lane w600: a schema with
    # `weight` after them reads them the same)
    if len(o) >= _COMPILE_PARAMS + _AMP_PARAMS:
        var amp = _amp_words(o, opt)
        if len(amp) > 0:
            # audit-amp: lane mixed-precision2 trains autocast with param_groups (the loop's grouped AMP instances).
            # Removed (amp-fix, 2026-12-08): the refusal of grad_scaler with param_groups that stood here; the scaler
            # steps the groups now (autograd/amp.mojo amp_step_groups).
            for k in range(len(amp)):  # small-loop(7: the mixed-precision words)
                w.append(amp[k])
    # lane w600a (S2): the per-class weights after the mixed-precision words, before any group words
    # (autograd/sequential_compile_words.mojo SEQ_CW_MARK): nothing stored when weight is None
    if len(class_weight) > 0:
        w.append(Float64(SEQ_CW_MARK))
        w.append(Float64(len(class_weight)))
        for k in range(len(class_weight)):  # small-loop(the classes' weights, once per compile)
            w.append(class_weight[k])
    # lane w854: MultiStepLR's milestones past the eighth (autograd/sequential_compile_words.mojo SEQ_MS_MARK)
    if len(milestones) > NN_SCHED_ARGS:
        w.append(Float64(SEQ_MS_MARK))
        w.append(Float64(len(milestones) - NN_SCHED_ARGS))
        for k in range(NN_SCHED_ARGS, len(milestones)):  # small-loop(the further milestones, once per compile)
            w.append(milestones[k])
    # param_groups and no_decay (the door :1509-1519): the optimizers and schedules that never take groups refuse
    # them first, in the door's words; then the groups are admitted and stored after the compile words (lane nn2b2:
    # bindings/nn_pgseq_compile_pack.mojo `pgseq_compile_groups` in core, `seq_compile_groups_encode`)
    if o[_O_PARAM_GROUPS].kind != SCHEMA_VALUE_NONE or o[_O_NO_DECAY].kind != SCHEMA_VALUE_NONE:
        if (optimizer == "nadam" or optimizer == "adamax" or optimizer == "radam" or optimizer == "adadelta"
                or sched >= NN_SCHED_LINEAR):
            # lane w650 (S6): the public names (the objects configure takes), never the internal option words
            raise Error("ValueError: param_groups and no_decay are not available with NAdam, Adamax, RAdam, Adadelta "
                + "or the schedules LinearLR, PolynomialLR, CyclicLR and WarmupCosineLR")
        seq_compile_groups_encode(o, optimizer, sched, opt, w)
    return w^


# ---------------------------------------------------------------------------------------------------------------
# compile(param_groups=, no_decay=) (lane nn2b2; bindings/nn_pgseq_compile_pack.mojo `pgseq_compile_groups`, its checks
# in its order and words). param_groups is a list of nn.ParamGroup spec values (training/param_group_spec.mojo: each
# group's given keys in the dict's order), no_decay a text or a list of texts. The groups follow the compile words:
#   [32] SEQ_PG_MARK, [33] U (user groups), then per group: L, its L layer indices, N, then per name its byte count
#   and bytes; then S (no_decay suffixes), per suffix its byte count and bytes; then W, then the W PGSEQ words (the U
#   user groups', the default group's, then, with suffixes, each of their no-decay twins: the door's "words").
# The member decodes them once at compile (`seq_compile_groups_decode`) and resolves them against the program's
# tensors once per program rebuild (autograd/nn_pgseq.mojo pgseq_resolve). Once per compile call.
# SEQ_PG_MARK and the decoder: autograd/sequential_compile_words.mojo (lane untangle3, moved unchanged), imported above.


def _pg_where(g: Int) -> String:
    return "param_groups[" + String(g) + "]"


def _pg_words_of(var o: List[SchemaValue], optimizer: String, no_decay_twin: Bool) raises -> List[Float64]:
    """The door's `_group_words`: one group's PGSEQ_GROUP_WORDS words from compile's options with the group's values
    put in (compile's own body, the groups taken out so it does not recurse)."""
    o[_O_PARAM_GROUPS] = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    o[_O_NO_DECAY] = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var lr = seq_py_float(o[_O_LR])
    if not nn_lr_served(Float32(lr)):
        raise Error("ValueError: a parameter group's lr must be 0 or more and finite in float32")
    var c = seq_compile_words(o)
    var w = List[Float64](capacity=PGSEQ_GROUP_WORDS)
    w.append(lr)
    w.append(c[SEQ_C_FLAGS])
    w.append(c[SEQ_C_F1])
    w.append(c[SEQ_C_F2])
    w.append(c[SEQ_C_EPS])
    w.append(0.0 if no_decay_twin else c[SEQ_C_WD])
    w.append(c[SEQ_C_F7])
    w.append(0.0)
    return w^


def _pg_put(mut o: List[SchemaValue], g: Int, key: String, v: SchemaValue, optimizer: String, kind: Int) raises:
    """The door's `_put`: group g's `key` into its copy of compile's options, refusing in words what a group cannot
    set."""
    var where = _pg_where(g)
    if key == "max_grad_norm" or key == "trust_clip" or key == "always_adapt":
        raise Error("ValueError: " + where + ": '" + key + "' is optimizer-wide: the clip is computed over the "
            + "gradients of every group; pass it to configure, not to a group")
    if key == "dampening":
        raise Error("ValueError: " + where + ": Sequential.configure has no 'dampening'")
    if optimizer == "sgd" and (key == "momentum" or key == "nesterov"):
        raise Error("ValueError: " + where + ": SGD with momentum=0 has no momentum; configure with "
            + "optim.SGD(momentum=...) to give groups their own momentum")
    pg_admit_key(kind, key, g)
    if key == "lr":
        o[_O_LR] = v.copy()
    elif key == "weight_decay":
        o[_O_WD] = v.copy()
    elif key == "momentum":
        o[_O_MOMENTUM] = v.copy()
    elif key == "nesterov":
        o[_O_NESTEROV] = v.copy()
    elif key == "betas":
        if len(v.numbers) != 2:
            raise Error("ValueError: " + where + ": betas must be two values (beta1, beta2)")
        o[_O_BETA1] = SchemaValue(SCHEMA_VALUE_FLOAT, v.numbers[0], String(""))
        o[_O_BETA2] = SchemaValue(SCHEMA_VALUE_FLOAT, v.numbers[1], String(""))
    elif key == "beta1":
        o[_O_BETA1] = v.copy()
    elif key == "beta2":
        o[_O_BETA2] = v.copy()
    elif key == "eps":
        o[_O_EPS] = v.copy()
    elif key == "alpha":
        o[_O_ALPHA] = v.copy()
    elif key == "centered":
        o[_O_CENTERED] = v.copy()
    elif key == "lr_decay":
        o[_O_LR_DECAY] = v.copy()
    elif key == "initial_accumulator_value":
        o[_O_INITIAL_ACC] = v.copy()
    else:
        raise Error("ValueError: " + where + ": unknown parameter group key '" + key + "'")


def _put_text(mut w: List[Float64], text: String):
    var bytes = text.as_bytes()
    w.append(Float64(len(bytes)))
    for j in range(len(bytes)):  # small-loop(one name's bytes, once per compile)
        w.append(Float64(Int(bytes[j])))


def seq_compile_groups_encode(o: List[SchemaValue], optimizer: String, sched: Int, kind: Int,
                              mut w: List[Float64]) raises:
    """`pgseq_compile_groups`: admit param_groups and no_decay and store them after the compile words (module note
    above). Nothing is stored when both are None."""
    pgseq_admit_schedule(sched)
    ref groups = o[_O_PARAM_GROUPS]
    var handles = List[Int]()
    if groups.kind != SCHEMA_VALUE_NONE:
        if groups.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            raise Error("TypeError: param_groups must be a list of dicts")
        for j in range(len(groups.handles)):  # driver-loop: over the given groups (compile, once)
            handles.append(Int(groups.handles[j]))
    var suffixes = List[String]()
    ref nd = o[_O_NO_DECAY]
    if nd.kind != SCHEMA_VALUE_NONE:
        if nd.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: no_decay must be a parameter-name suffix such as 'bias', or a list of them")
        if len(nd.texts) == 0:
            suffixes.append(nd.text.copy())
        for j in range(len(nd.texts)):  # driver-loop: over the no_decay suffixes (compile, once)
            suffixes.append(nd.texts[j].copy())
        if len(suffixes) < 1:
            raise Error("TypeError: no_decay must be a parameter-name suffix such as 'bias', or a list of them")
        for j in range(len(suffixes)):  # driver-loop: over the no_decay suffixes (compile, once)
            if suffixes[j].byte_length() < 1:
                raise Error("TypeError: no_decay must hold parameter-name suffixes such as 'bias'")
    var head = List[Float64]()
    var words = List[Float64]()
    head.append(SEQ_PG_MARK)
    head.append(Float64(len(handles)))
    for g in range(len(handles)):  # driver-loop: over parameter groups (compile, once)
        var spec = param_group_read(handles[g])
        if spec.has_layers == spec.has_params:
            raise Error("ValueError: " + _pg_where(g) + " takes 'layers' (layer indices) or 'params' (parameter names "
                + "such as '0.weight'), one of the two")
        # the member list must be a list (Python's isinstance(members, (list, tuple)))
        for k in range(len(spec.keys)):  # small-loop(the group's keys)
            var key = spec.keys[k].copy()
            if (key == "layers" or key == "params") and (spec.values[k].kind == SCHEMA_VALUE_INT
                    or (spec.values[k].kind == SCHEMA_VALUE_TEXT and len(spec.values[k].texts) == 0)):
                raise Error("TypeError: " + _pg_where(g) + "['" + key + "'] must be a list")
        if spec.has_layers:
            if not spec.layers_ok:
                raise Error("TypeError: " + _pg_where(g) + "['layers'] holds layer indices (integers >= 0)")
            if len(spec.layers) < 1:
                raise Error("ValueError: " + _pg_where(g) + " has no parameters")
            for i in range(len(spec.layers)):  # driver-loop: over the group's layers (compile, once)
                if spec.layers[i] < 0:
                    raise Error("TypeError: " + _pg_where(g) + "['layers'] holds layer indices (integers >= 0)")
        else:
            if len(spec.ids) > 0:
                raise Error("TypeError: " + _pg_where(g) + "['params'] holds parameter names such as '0.weight' "
                    + "(model.state_dict()'s keys)")
            if len(spec.names) < 1:
                raise Error("ValueError: " + _pg_where(g) + " has no parameters")
        head.append(Float64(len(spec.layers)))
        for i in range(len(spec.layers)):  # driver-loop: over the group's layers (compile, once)
            head.append(Float64(spec.layers[i]))
        head.append(Float64(len(spec.names)))
        for i in range(len(spec.names)):  # driver-loop: over the group's names (compile, once)
            _put_text(head, spec.names[i])
        var opts = o.copy()
        for k in range(len(spec.keys)):  # driver-loop: over the group's keys (compile, once)
            var key = spec.keys[k].copy()
            if key == "layers" or key == "params":
                continue
            _pg_put(opts, g, key, spec.values[k], optimizer, kind)
        var gw = _pg_words_of(opts^, optimizer, False)
        for k in range(PGSEQ_GROUP_WORDS):  # small-loop(8: a group's words)
            words.append(gw[k])
    # the default group: compile's own settings
    var d = _pg_words_of(o.copy(), optimizer, False)
    for k in range(PGSEQ_GROUP_WORDS):  # small-loop(8: a group's words)
        words.append(d[k])
    if len(suffixes) > 0:
        # each group's no-decay twin (its words with weight_decay 0), the user groups' then the default's
        var U = len(handles)
        for g in range(U + 1):  # driver-loop: over parameter groups (compile, once)
            for k in range(PGSEQ_GROUP_WORDS):  # small-loop(8: a group's words)
                words.append(0.0 if k == 5 else words[g * PGSEQ_GROUP_WORDS + k])
    head.append(Float64(len(suffixes)))
    for j in range(len(suffixes)):  # driver-loop: over the no_decay suffixes (compile, once)
        _put_text(head, suffixes[j])
    head.append(Float64(len(words)))
    for k in range(len(head)):  # driver-loop: over the stored group words (compile, once)
        w.append(head[k])
    for k in range(len(words)):  # driver-loop: over the PGSEQ words (compile, once)
        w.append(words[k])


def sequential_configure_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                              validate: Bool) raises:
    """configure's admission and words (module note): its objects read once into the option values
    (`seq_configure_options`), then compile's one body. Once per configure call (lane w650: was
    `sequential_compile_hook` over the 75 flattened options)."""
    try:
        var w = seq_compile_words(seq_configure_options(finals))
        for k in range(len(w)):  # small-loop(the compile words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^


# ---------------------------------------------------------------------------------------------------------------
# LanguageModel (lane NN2a; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2 "named constructor LanguageModel of 63.0", grammar
# C56): bindings/sequential_language_model_unpack.mojo `language_model_plan` :125-158 and `_lm_compile_parts`
# :176-257, their checks in their order and words. THE LANGUAGE MODEL WORDS (the Sequential member's NEW words of the
# LanguageModel form, sequence/sequential_member.mojo): [0] 2; [1 .. 9] the config's batch, length, d_model, n_heads,
# n_kv, head_dim, intermediate, n_layers, vocab_size; [10 .. 41] the compile words of
# compile(loss="token_cross_entropy", optimizer="adamw", lr, beta1, beta2, eps, weight_decay[, ignore_index]) with
# every other option at compile's default (THE COMPILE WORDS above). The layers are autograd/sequential_describe.mojo
# `seq_language_model`'s. `parameters=` (initial weights by registry name or one flat vector) is c_pending in the
# schema: an array given to a constructor has no C form yet that the member reads (lane NN2a RESULT).
# SEQ_LM_FORM, SEQ_LM_DIMS, SEQ_LM_WORDS: autograd/sequential_compile_words.mojo (lane untangle3, moved unchanged).
#: LanguageModelConfig's limit on the sequence length (training/byte_lm_config.mojo validate; the door's LM_MAX_LENGTH)
comptime SEQ_LM_MAX_LENGTH = 8192
#: LM_BYTE's config specification (lane LM2: core/schema/lm_byte.json LanguageModelConfig):
#: its NEW word 0 is 2.0, words 1 .. 10 batch .. vocab_size, chunked_lm_head_v2
comptime _LM_CONFIG_KIND_WORD = 2.0


def _sv(kind: Int, x: Float64) -> SchemaValue:
    return SchemaValue(kind, x, String(""))


def _st(x: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, x)


def seq_language_model_words(o: List[SchemaValue]) raises -> List[Float64]:
    """LanguageModel(config, parameters, lr, betas, eps, weight_decay, numeric_mode, device, ignore_index) admitted
    (the door's `language_model_plan`, then compile's own admission of its options): THE LANGUAGE MODEL WORDS."""
    var dims: List[Int] = [2, 32, 32, 4, 2, 8, 64, 2, 256]  # LanguageModelConfig's defaults
    var names: List[String] = ["batch", "length", "d_model", "n_heads", "n_kv", "head_dim", "intermediate",
                               "n_layers", "vocab_size"]
    ref config = o[0]
    if config.kind != SCHEMA_VALUE_NONE:
        if (config.kind != SCHEMA_VALUE_ESTIMATOR or len(config.nested) < 1
                or len(config.nested[0].words) < 1 + SEQ_LM_DIMS or config.nested[0].words[0] != _LM_CONFIG_KIND_WORD):
            raise Error("TypeError: config must be a LanguageModelConfig or None")
        ref cw = config.nested[0].words
        for k in range(SEQ_LM_DIMS):  # small-loop(9 config dimensions): admission, no data
            var x = cw[1 + k]
            if not (x >= 1.0) or Float64(Int(x)) != x:
                raise Error("ValueError: " + names[k] + " must be an integer >= 1")
            dims[k] = Int(x)
    if dims[1] > SEQ_LM_MAX_LENGTH:
        raise Error("ValueError: LanguageModel: length must be at most " + String(SEQ_LM_MAX_LENGTH))
    if dims[2] != dims[3] * dims[5]:
        raise Error("ValueError: LanguageModel: d_model must equal n_heads * head_dim")
    if dims[3] % dims[4] != 0:
        raise Error("ValueError: LanguageModel: n_heads must be a multiple of n_kv")
    if dims[5] % 2 != 0:
        raise Error("ValueError: LanguageModel: head_dim must be even (rotary embeddings rotate pairs)")
    if dims[8] < 2:
        raise Error("ValueError: LanguageModel: vocab_size must be at least 2")
    ref betas = o[3]
    if betas.kind != SCHEMA_VALUE_NUMBERS:
        raise Error("ValueError: betas must be a pair of floats")
    var pair = seq_py_items(betas)
    if len(pair) != 2:
        raise Error("ValueError: betas must be a pair of floats")
    # compile's 68 options (`_lm_compile_parts`): this call's and compile's defaults, in the signature's order
    var none = _sv(SCHEMA_VALUE_NONE, 0.0)
    var no = _sv(SCHEMA_VALUE_BOOL, 0.0)
    var yes = _sv(SCHEMA_VALUE_BOOL, 1.0)
    var c: List[SchemaValue] = [
        _st("token_cross_entropy"), _st("adamw"), o[2].copy(), none.copy(), no.copy(),
        _sv(SCHEMA_VALUE_FLOAT, pair[0]), _sv(SCHEMA_VALUE_FLOAT, pair[1]), o[4].copy(), o[5].copy(), _st("constant"),
        _sv(SCHEMA_VALUE_INT, 1.0), none.copy(), _sv(SCHEMA_VALUE_FLOAT, 1.0), _sv(SCHEMA_VALUE_FLOAT, 1e-4),
        _sv(SCHEMA_VALUE_INT, 0.0), _st("mean"), _sv(SCHEMA_VALUE_FLOAT, 1.0), _sv(SCHEMA_VALUE_FLOAT, 1.0),
        _sv(SCHEMA_VALUE_INT, 0.0), no.copy(),
        _sv(SCHEMA_VALUE_FLOAT, 0.99), no.copy(), _sv(SCHEMA_VALUE_FLOAT, 0.0), _sv(SCHEMA_VALUE_FLOAT, 0.0),
        none.copy(), no.copy(), no.copy(), none.copy(), none.copy(), _sv(SCHEMA_VALUE_FLOAT, 0.0), none.copy(),
        _sv(SCHEMA_VALUE_INT, 1.0), _sv(SCHEMA_VALUE_INT, 0.0), none.copy(), _sv(SCHEMA_VALUE_FLOAT, 0.3), _st("cos"),
        _sv(SCHEMA_VALUE_FLOAT, 25.0), _sv(SCHEMA_VALUE_FLOAT, 1e4), no.copy(), none.copy(), _sv(SCHEMA_VALUE_INT, 10.0),
        _sv(SCHEMA_VALUE_FLOAT, 1e-4), _sv(SCHEMA_VALUE_INT, 0.0), _sv(SCHEMA_VALUE_FLOAT, 0.0), yes.copy(),
        none.copy(), none.copy(),
        _sv(SCHEMA_VALUE_FLOAT, 1.0 / 3.0), _sv(SCHEMA_VALUE_FLOAT, 1.0), _sv(SCHEMA_VALUE_INT, 5.0),
        _sv(SCHEMA_VALUE_FLOAT, 1.0), none.copy(), none.copy(), _sv(SCHEMA_VALUE_INT, 2000.0), none.copy(),
        _st("triangular"), none.copy(), _st("cycle"), _sv(SCHEMA_VALUE_FLOAT, 4e-3), no.copy(),
        _sv(SCHEMA_VALUE_FLOAT, 0.9), none.copy(), _sv(SCHEMA_VALUE_INT, 1.0), yes.copy(), no.copy(),
        _sv(SCHEMA_VALUE_FLOAT, 1.0), o[8].copy(), _sv(SCHEMA_VALUE_INT, 1.0),
    ]
    var compiled = seq_compile_words(c)
    var w = List[Float64](capacity=SEQ_LM_WORDS)
    w.append(Float64(SEQ_LM_FORM))
    for k in range(SEQ_LM_DIMS):  # small-loop(9 config dimensions)
        w.append(Float64(dims[k]))
    for k in range(len(compiled)):  # small-loop(the compile words)
        w.append(compiled[k])
    return w^


def sequential_language_model_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                   validate: Bool) raises:
    """LanguageModel's admission and NEW words (above), on its first parameter. Once per construction."""
    try:
        var w = seq_language_model_words(finals)
        for k in range(len(w)):  # small-loop(the language model's words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^
