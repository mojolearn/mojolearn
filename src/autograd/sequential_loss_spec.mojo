# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LOSS OBJECTS OF mojolearn.nn (lane w650, 2026-12-23; docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task S6,
decision T2 + T4): `nn.MSELoss()`, `nn.CrossEntropyLoss(ignore_index=..., weight=...)`, `nn.HuberLoss(delta=...)`,
... one class per loss Sequential's fit trains with, with PyTorch's class name and constructor arguments and defaults
(torch/nn/modules/loss.py, PyTorch 2.14.1). A loss object is a SPECIFICATION (family NN_LAYER, role spec, kinds
SEQ_LOSS_KIND_FIRST ..): it holds its words and computes nothing; `Sequential.configure(loss, optimizer, scheduler)`
reads its words ONCE into the compile words the fit has always read (autograd/sequential_compile_admit.mojo
`seq_configure_options`), so the loss bodies that exist stay the one implementation.

ONE ROW PER CLASS: the configure row of core/schema/nn_sequential.json carries a "losses" list and
tools/ops/gen_member_schema.py `loss_estimators` makes each class from it (as `declaration_estimators` makes the
layer declarations): its parameters in PyTorch's order, the first carrying `sequential_loss_hook`, the kind and the
loss code fixed words.

THE LOSS WORDS (SEQ_LOSS_WORDS, then the class weights' tail):
  [0] the class's kind (fixed)          [1] the loss code (fixed: SEQ_LOSS_* of autograd/sequential_compile_words.mojo)
  [2] reduction: 0 'mean', 1 'sum', 2 'batchmean' (KLDivLoss only)
  [3] the loss scalar: HuberLoss delta, SmoothL1Loss beta, BCEWithLogitsLoss pos_weight (None: 1.0), CTCLoss blank,
      HingeEmbeddingLoss / MultiMarginLoss margin, CrossEntropyLoss -label_smoothing when it is not 0, KLDivLoss 2
      when log_target (lane w1369); 1.0 for every other loss
  [4] ignore_index (CrossEntropyLoss, NLLLoss, TokenCrossEntropyLoss; -100 for every other)
  [5] flags: bit 0 CTCLoss zero_infinity or PoissonNLLLoss log_input, bit 1 PoissonNLLLoss full
  [6] MultiMarginLoss p (1 for every other)
  [7] K, the count of the numbers that follow (0: none), then the K numbers: the weights of `weight` (one a class of
      CrossEntropyLoss / NLLLoss / MultiMarginLoss, one an output of BCELoss / BCEWithLogitsLoss /
      MultiLabelSoftMarginLoss), or PoissonNLLLoss's eps
A setting the fit cannot compute is refused here in words naming the parameter (reduction='none': one loss per element,
and a fit trains on one number). PyTorch's deprecated size_average / reduce are read as torch reads them (audit w673).
Once per construction; nothing of it is read after configure (Care: no word is read in a fit's loop). Lane w1369 serves
label_smoothing, log_target, eps and the outputs' weights, which were refused: the losses composed for them are in
autograd/model.mojo (`_smoothed_cross_entropy`, `_output_weighted_loss`), apart from the fused bodies every other loss
keeps.

A leaf: imports the schema value types, the text helpers and the loss codes only.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_text_repr, schema_word_put
from autograd.sequential_compile_words import (
    SEQ_LOSS_MSE, SEQ_LOSS_CROSS_ENTROPY, SEQ_LOSS_BCE_WITH_LOGITS, SEQ_LOSS_HUBER, SEQ_LOSS_TOKEN_CROSS_ENTROPY,
    SEQ_LOSS_L1, SEQ_LOSS_SMOOTH_L1, SEQ_LOSS_NLL, SEQ_LOSS_KL_DIV, SEQ_LOSS_CTC, SEQ_LOSS_DICE, SEQ_LOSS_DICE_CE,
    SEQ_LOSS_BCE, SEQ_LOSS_POISSON_NLL, SEQ_LOSS_SOFT_MARGIN, SEQ_LOSS_MULTILABEL_SOFT_MARGIN,
    SEQ_LOSS_HINGE_EMBEDDING, SEQ_LOSS_MULTI_MARGIN,
)

#: the loss classes' kinds in family NN_LAYER (after the layer declarations' 128 .. 1023; the generator gives them
#: in the rows' order: tools/ops/gen_member_schema.py LOSS_KIND_FIRST, LOSS_KIND_LAST)
comptime SEQ_LOSS_KIND_FIRST = 1024
comptime SEQ_LOSS_KIND_LAST = 1087
comptime SEQ_LOSS_W_CODE = 1
comptime SEQ_LOSS_W_REDUCTION = 2
comptime SEQ_LOSS_W_SCALAR = 3
comptime SEQ_LOSS_W_IGNORE = 4
comptime SEQ_LOSS_W_FLAGS = 5
comptime SEQ_LOSS_W_P = 6
comptime SEQ_LOSS_W_WEIGHTS = 7
comptime SEQ_LOSS_WORDS = 8
#: torch's ignore_index default (autograd/nn_losses3_ops.mojo NN_IGNORE_INDEX_DEFAULT, the same value)
comptime _IGNORE_DEFAULT = -100


@always_inline
def seq_is_loss_kind(kind: Int) -> Bool:
    """Whether `kind` is a loss object's (two compares)."""
    return kind >= SEQ_LOSS_KIND_FIRST and kind <= SEQ_LOSS_KIND_LAST


def seq_loss_name(code: Int) -> String:
    """The compile words' loss name of loss code `code` (autograd/sequential_compile_admit.mojo `seq_loss_code`'s
    inverse; "" for no loss): the internal name seq_compile_words admits, never a public form."""
    if code == SEQ_LOSS_MSE:
        return String("mse")
    if code == SEQ_LOSS_CROSS_ENTROPY:
        return String("cross_entropy")
    if code == SEQ_LOSS_BCE_WITH_LOGITS:
        return String("bce_with_logits")
    if code == SEQ_LOSS_HUBER:
        return String("huber")
    if code == SEQ_LOSS_TOKEN_CROSS_ENTROPY:
        return String("token_cross_entropy")
    if code == SEQ_LOSS_L1:
        return String("l1")
    if code == SEQ_LOSS_SMOOTH_L1:
        return String("smooth_l1")
    if code == SEQ_LOSS_NLL:
        return String("nll")
    if code == SEQ_LOSS_KL_DIV:
        return String("kl_div")
    if code == SEQ_LOSS_CTC:
        return String("ctc")
    if code == SEQ_LOSS_DICE:
        return String("dice")
    if code == SEQ_LOSS_DICE_CE:
        return String("dice_ce")
    if code == SEQ_LOSS_BCE:
        return String("bce")
    if code == SEQ_LOSS_POISSON_NLL:
        return String("poisson_nll")
    if code == SEQ_LOSS_SOFT_MARGIN:
        return String("soft_margin")
    if code == SEQ_LOSS_MULTILABEL_SOFT_MARGIN:
        return String("multilabel_soft_margin")
    if code == SEQ_LOSS_HINGE_EMBEDDING:
        return String("hinge_embedding")
    if code == SEQ_LOSS_MULTI_MARGIN:
        return String("multi_margin")
    return String("")


def _fixed(e: SchemaEstimator, at: Int) -> Float64:
    """Fixed NEW word `at` of `e` (-1.0 when the row fixes none there)."""
    for k in range(len(e.fixed_index)):  # small-loop(the class's few fixed words)
        if e.fixed_index[k] == at:
            return e.fixed_value[k]
    return -1.0


def _at(e: SchemaEstimator, name: String) -> Int:
    """The place of parameter `name` among the class's parameters (= its final value's), -1 when it has none."""
    for k in range(len(e.params)):  # small-loop(the loss class's few parameters, once per construction)
        if e.params[k].name == name:
            return k
    return -1


def _number(v: SchemaValue, cls: String, name: String) raises -> Float64:
    """A real number's value (an int or a float; a bool is refused, as torch's float arguments take none here)."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT:
        if not (v.number == v.number and v.number > -1.7e308 and v.number < 1.7e308):
            raise Error("ValueError: " + cls + ": " + name + " must be a finite number")
        return v.number
    raise Error("TypeError: " + cls + ": " + name + " must be a real number, got " + schema_text_repr(v))


def _integer(v: SchemaValue, cls: String, name: String) raises -> Int:
    """An exact int's value (a bool, a float and a text are refused, as torch's int arguments)."""
    if v.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + cls + ": " + name + " must be an integer, got " + schema_text_repr(v))
    return Int(v.integer)


def _flag(v: SchemaValue) -> Bool:
    """Python's bool() of a bool, an int or a float (a text or None: False only for None)."""
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    return v.number != 0.0


def _refused(cls: String, text: String) -> Error:
    return Error("ValueError: " + cls + ": " + text)


def seq_loss_spec_words(e: SchemaEstimator, f: List[SchemaValue]) raises -> List[Float64]:
    """A loss object's words (module note) from its parameters' final values in its signature order."""
    var cls = e.name.copy()
    var code = Int(_fixed(e, SEQ_LOSS_W_CODE))
    if seq_loss_name(code).byte_length() == 0:
        raise Error("RuntimeError: mojolearn core: " + cls + " fixes no loss code")
    var w = List[Float64](length=SEQ_LOSS_WORDS, fill=0.0)
    w[0] = Float64(e.kind)
    w[SEQ_LOSS_W_CODE] = Float64(code)
    w[SEQ_LOSS_W_SCALAR] = 1.0
    w[SEQ_LOSS_W_IGNORE] = Float64(_IGNORE_DEFAULT)
    w[SEQ_LOSS_W_P] = 1.0
    # reduction (every class has it)
    var k = _at(e, "reduction")
    var reduction = String("mean")
    if k >= 0:
        if f[k].kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: " + cls + ": reduction must be a str, got " + schema_text_repr(f[k]))
        reduction = f[k].text.copy()
    # PyTorch's deprecated size_average / reduce (torch/nn/_reduction.py legacy_get_string, which torch/nn/modules/
    # loss.py _Loss.__init__ calls when either is not None): audit w673 serves them as torch reads them (a mapping read
    # once per construction: None is True; both true 'mean', reduce true and size_average false 'sum', reduce false
    # 'none', refused below as every 'none' is) instead of refusing them; given beside a reduction other than the
    # default they are two spellings of one setting and refused (torch lets the legacy pair win)
    var legacy = False
    var size_average = True
    var reduce = True
    k = _at(e, "size_average")
    if k >= 0 and f[k].kind != SCHEMA_VALUE_NONE:
        legacy = True
        size_average = _flag(f[k])
    k = _at(e, "reduce")
    if k >= 0 and f[k].kind != SCHEMA_VALUE_NONE:
        legacy = True
        reduce = _flag(f[k])
    if legacy:
        if reduction != "mean":
            raise _refused(cls, "give reduction or PyTorch's deprecated size_average / reduce, not both")
        if not reduce:
            raise _refused(cls, "reduce=False is PyTorch's reduction='none', one loss per element, and Sequential's "
                + "fit trains on one number; give reduction='mean' or 'sum'")
        reduction = String("mean") if size_average else String("sum")
    if reduction == "mean":
        w[SEQ_LOSS_W_REDUCTION] = 0.0
    elif reduction == "sum":
        w[SEQ_LOSS_W_REDUCTION] = 1.0
    elif reduction == "batchmean" and code == SEQ_LOSS_KL_DIV:
        w[SEQ_LOSS_W_REDUCTION] = 2.0
    elif reduction == "none":
        raise _refused(cls, "reduction='none' gives one loss per element, and Sequential's fit trains on one number; "
            + "give reduction='mean' or 'sum'")
    else:
        raise _refused(cls, "reduction must be 'mean' or 'sum'" + (String(" or 'batchmean'") if code == SEQ_LOSS_KL_DIV
            else String("")) + ", got '" + reduction + "'")
    # the loss scalar
    if code == SEQ_LOSS_HUBER:
        w[SEQ_LOSS_W_SCALAR] = _number(f[_at(e, "delta")], cls, "delta")
    elif code == SEQ_LOSS_SMOOTH_L1:
        w[SEQ_LOSS_W_SCALAR] = _number(f[_at(e, "beta")], cls, "beta")
    elif code == SEQ_LOSS_BCE_WITH_LOGITS:
        ref pw = f[_at(e, "pos_weight")]
        if pw.kind == SCHEMA_VALUE_NONE:
            w[SEQ_LOSS_W_SCALAR] = 1.0
        elif (pw.kind == SCHEMA_VALUE_NUMBERS or pw.kind == SCHEMA_VALUE_ARRAY) and len(pw.numbers) == 1:
            w[SEQ_LOSS_W_SCALAR] = pw.numbers[0]
        elif pw.kind == SCHEMA_VALUE_NUMBERS or pw.kind == SCHEMA_VALUE_ARRAY:
            raise _refused(cls, "pos_weight must be None or one number: Sequential's fit weighs the positive class "
                + "of every output by one factor (a tensor of one value per output is not served)")
        else:
            w[SEQ_LOSS_W_SCALAR] = _number(pw, cls, "pos_weight")
    elif code == SEQ_LOSS_CTC:
        var blank = _integer(f[_at(e, "blank")], cls, "blank")
        if blank < 0 or blank > 16777215:
            raise _refused(cls, "blank must be a non-negative integer class index")
        w[SEQ_LOSS_W_SCALAR] = Float64(blank)
        if _flag(f[_at(e, "zero_infinity")]):
            w[SEQ_LOSS_W_FLAGS] = 1.0
    elif code == SEQ_LOSS_HINGE_EMBEDDING or code == SEQ_LOSS_MULTI_MARGIN:
        w[SEQ_LOSS_W_SCALAR] = _number(f[_at(e, "margin")], cls, "margin")
    # ignore_index (CrossEntropyLoss, NLLLoss, TokenCrossEntropyLoss)
    k = _at(e, "ignore_index")
    if k >= 0:
        w[SEQ_LOSS_W_IGNORE] = Float64(_integer(f[k], cls, "ignore_index"))
    # PoissonNLLLoss: log_input, full; its eps, when it is not torch's default 1e-8, is the tail's one number
    if code == SEQ_LOSS_POISSON_NLL:
        var flags = (1 if _flag(f[_at(e, "log_input")]) else 0) + (2 if _flag(f[_at(e, "full")]) else 0)
        w[SEQ_LOSS_W_FLAGS] = Float64(flags)
        var eps = _number(f[_at(e, "eps")], cls, "eps")
        if eps != 1e-8:
            if not (eps > -3.0e38 and eps < 3.0e38):
                raise _refused(cls, "eps must be a finite float32 value")
            w[SEQ_LOSS_W_WEIGHTS] = 1.0
            w.append(eps)
    # MultiMarginLoss: p 1 or 2
    k = _at(e, "p")
    if k >= 0:
        # torch compares the value (`if p != 1 and p != 2`, torch/nn/modules/loss.py MultiMarginLoss.__init__) and its
        # kernel takes it as a Scalar (`p.toInt()`, aten/src/ATen/native/LossMultiMargin.cpp): 2.0 and True are served
        ref given = f[k]
        var number = (given.kind == SCHEMA_VALUE_INT or given.kind == SCHEMA_VALUE_FLOAT
                      or given.kind == SCHEMA_VALUE_BOOL)
        if not number or (given.number != 1.0 and given.number != 2.0):
            raise _refused(cls, "only p == 1 and p == 2 supported")
        w[SEQ_LOSS_W_P] = given.number
    # CrossEntropyLoss: label_smoothing; KLDivLoss: log_target
    k = _at(e, "label_smoothing")
    if k >= 0 and _number(f[k], cls, "label_smoothing") != 0.0:
        var smoothing = f[k].number
        if smoothing < 0.0 or smoothing > 1.0:
            raise _refused(cls, "label_smoothing must be between 0.0 and 1.0. Got: " + schema_text_repr(f[k]))
        w[SEQ_LOSS_W_SCALAR] = -smoothing
    k = _at(e, "log_target")
    if k >= 0 and _flag(f[k]):
        w[SEQ_LOSS_W_SCALAR] = 2.0
    # weight (the tail): one value a class of CrossEntropyLoss / NLLLoss and MultiMarginLoss, one an output of the
    # binary losses (lane w1369: torch broadcasts a 1-D weight along the outputs; a weight of the batch's own shape
    # would name the rows of one batch, which a fit that draws its batches does not hold still: refused as not 1-D)
    k = _at(e, "weight")
    if k >= 0 and f[k].kind != SCHEMA_VALUE_NONE:
        ref v = f[k]
        var each = String("class") if (code == SEQ_LOSS_CROSS_ENTROPY or code == SEQ_LOSS_NLL
                                       or code == SEQ_LOSS_MULTI_MARGIN) else String("output")
        if v.kind != SCHEMA_VALUE_NUMBERS and v.kind != SCHEMA_VALUE_ARRAY:
            raise Error("TypeError: " + cls + ": weight must be a 1-D sequence of numbers, one per " + each + ", or None")
        if v.kind == SCHEMA_VALUE_ARRAY and v.cols > 1 and len(v.numbers) != v.cols:
            raise _refused(cls, "weight must be 1-D, one value per " + each)
        var n = len(v.numbers)
        if n < 1:
            raise _refused(cls, "weight must hold one value per " + each + "; it is empty")
        w[SEQ_LOSS_W_WEIGHTS] = Float64(n)
        for j in range(n):  # small-loop(the classes' weights, once per construction)
            var x = v.numbers[j]
            if not (x == x and x > -3.0e38 and x < 3.0e38):
                raise _refused(cls, "weight[" + String(j) + "] is not a finite float32 value")
            w.append(x)
    return w^


def sequential_loss_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """A loss object's admission and words (module note), on its first parameter. Once per construction."""
    try:
        var w = seq_loss_spec_words(e, finals)
        for k in range(len(w)):  # small-loop(the loss object's words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^
