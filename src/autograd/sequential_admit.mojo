# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEQUENTIAL'S LAYER ADMISSION, IN CORE (lane NN2a, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 4.2): the layer
admission and argument normalisation that the Python door does over Python objects (bindings/
sequential_description_pack.mojo `_sequential_add_named` :374, `_added_kind` :915, the helpers :41-262 and
:1191-1241, the attention admission :1694-1891), moved into typed Mojo for the C library's Sequential member
(sequence/sequential_member.mojo; the records are appended by autograd/sequential_describe.mojo). No Python, no call
into any language; the words are the door's, record for record, so a model built through C and the same model built
through Python describe the same layers and train to the same bits on one column.

THE RECORD (the door's `_layers` tuple (code, a0, a1, f, args)): code, a0, a1, f (the float argument as passed, a
Float64), args (six ints).

THE LAYER METHODS' ADMISSION (`sequential_layer_hook`, C16, on the first parameter of every layer method of
core/schema/nn_sequential.json; the other parameters are "ignored": the hook reads their final values in Python's
order). It runs the door's checks in the door's order, in the door's words (a door text without a class prefix is
Python's ValueError: bindings/py_error_raise.mojo `native_error_raise`'s fallthrough, so it carries "ValueError: "
here; a "TypeError: " text stays one; a "NotImplementedError: " text is a ValueError whose message keeps that prefix,
as Python shows it), and packs the method's option words in one of these FORMS (word 0):

  SEQ_FORM_RECORD 1        words 1 .. 10: one finished record (code, a0, a1, f, args[6])
  SEQ_FORM_RECURRENT 2     [2, code, hidden, cell, stack, bidirectional, dropout, final, projection, bias=False]
  SEQ_FORM_MULTIPLY 3      [3, source]: the range against the model's layer count is the member's (`seq_multiply`)
  SEQ_FORM_LM_HEAD 4       [4, tie None, tie an int, tie, vocab None, vocab refused, vocab]: every check reads the
                           model (`seq_lm_head`), in the door's order
  SEQ_FORM_ENCODER 5 / SEQ_FORM_DECODER 6
                           [form, d, heads, dff, p, gelu, eps, norm_first, self_flags, memory, cross_flags]
  SEQ_FORM_LAYOUT 8        [8, time_major, the layer's own form ...] (lane w640b): a sequence layer's PyTorch
                           batch_first (lstm, gru, rnn, multihead_attention, the transformer layers; time_major 1 is
                           batch_first=False, the default): the model notes it and appends the inner form
                           (autograd/sequential_describe.mojo `seq_add_form`, `seq_note_layout`)
  SEQ_FORM_PADDED_CONV 9   [9, the pad layer's code, the padding, its axes (1, 2 or 3; of three the padding is `_triple`'s
                           packed word), circular, the convolution's SEQ_FORM_RECORD with no padding] (lane w1369): conv1d /
                           conv2d / conv3d with padding_mode 'reflect', 'replicate' or 'circular', as PyTorch runs it: the
                           input padded, then the convolution

The member appends a record, or builds the form's records against its description (`seq_add_form`). The
containers taking Sequential models (residual_block, parallel, gated, transformer_encoder, transformer_decoder) are
c_pending in the schema (a nested Sequential's layers cross states).

C VALUES FOR PYTHON VALUES: an int is an INT; a float a FLOAT (Python's `_integer` refuses it, as here); a bool a
BOOL (not an int: the door's integer types are `int` and NumPy's); a tuple of ints an INTEGERS value (its `exact`
elements), a tuple of floats a NUMBERS value of doubles: the C kinds tell them apart as Python does (`_items`); a str a
TEXT, iterated as its characters where the door calls tuple() on it.

Python-free; once per added layer (the model build: never inside a fit's loop). Serial by nature.
"""
from std.math import isfinite, inf
from std.memory import bitcast
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_schema_types import SchemaNested  # lane w640b: a nested standalone layer (seq_spec_form_words)
from core.cluster_member_words import member_words_append_text
from sequence.moe_act_words import MOE_PRELU_WORDS, moe_act_code
from autograd.fno_layers import FNO_SKIP_GATE, FNO_SKIP_IDENTITY, FNO_SKIP_LINEAR, fno_kept, fno_mlp_channels  # a leaf
from neuralops.gcn_loops_rule import GCN_LOOPS_UNSAID, gcn_adds_loops
from core.member_schema_text import (
    schema_text_repr, schema_text_type, schema_text_str, schema_parse_float, schema_parse_int, schema_word_put,
    schema_characters,
)

# ---- the layer codes (autograd/model.mojo LAYER_*; the door's context `layer_codes`, _x_sequence_model.py:14-75)
comptime SEQ_LINEAR = 1
comptime SEQ_RELU = 2
comptime SEQ_SIGMOID = 3
comptime SEQ_TANH = 4
comptime SEQ_SOFTMAX = 5
comptime SEQ_LAYER_NORM = 6
comptime SEQ_DROPOUT = 7
comptime SEQ_RESIDUAL = 8
comptime SEQ_RESHAPE = 9
comptime SEQ_PERMUTE = 10
comptime SEQ_FLATTEN = 11
comptime SEQ_CONV2D = 12
# lane w640 (S3): a conv1d / conv2d record's sixth word is groups | (dilation - 1) << CONV_DILATION_SHIFT. The same
# number as autograd/model.mojo CONV_DILATION_SHIFT, which decodes it; written twice because this admission module
# imports no kernel module (its compile closure stays the schema's), and the two are one encoding.
comptime CONV_DILATION_SHIFT = 21
comptime CONV_DILATION_WORD = 1 << CONV_DILATION_SHIFT
comptime CONV_DILATION_MAX = 1024
comptime SEQ_MAX_POOL2D = 13
comptime SEQ_AVG_POOL2D = 14
comptime SEQ_CONV1D = 15
comptime SEQ_MAX_POOL1D = 16
comptime SEQ_AVG_POOL1D = 17
comptime SEQ_ADAPTIVE_AVG_POOL1D = 18
comptime SEQ_BRANCH = 19
comptime SEQ_CONCAT = 20
comptime SEQ_SILU = 32
comptime SEQ_GELU = 33
comptime SEQ_SOFTPLUS = 34
comptime SEQ_RMS_NORM = 35
comptime SEQ_ROTARY = 36
comptime SEQ_MULTIPLY = 37
comptime SEQ_NARROW = 38
comptime SEQ_EMBEDDING = 39
comptime SEQ_ATTENTION = 40
comptime SEQ_RECURRENT = 41
comptime SEQ_SELECTIVE_SCAN = 42
comptime SEQ_SSD_SCAN = 43
comptime SEQ_TRAPEZOID_SCAN = 44
comptime SEQ_LM_HEAD = 45
comptime SEQ_BATCH_NORM = 46
comptime SEQ_IDENTITY = 47
comptime SEQ_LEAKY_RELU = 48
comptime SEQ_ELU = 49
comptime SEQ_PRELU = 50
comptime SEQ_MISH = 51
comptime SEQ_HARDSWISH = 52
comptime SEQ_HARDSIGMOID = 53
comptime SEQ_GROUP_NORM = 54
comptime SEQ_INSTANCE_NORM = 55
comptime SEQ_CONV_TRANSPOSE1D = 56
comptime SEQ_CONV_TRANSPOSE2D = 57
comptime SEQ_ADAPTIVE_AVG_POOL2D = 58
comptime SEQ_ADAPTIVE_MAX_POOL2D = 59
comptime SEQ_ADAPTIVE_MAX_POOL1D = 60
comptime SEQ_GLOBAL_MAX_POOL = 61
comptime SEQ_CONSTANT_PAD = 62
comptime SEQ_REFLECTION_PAD = 63
comptime SEQ_REPLICATION_PAD = 64
comptime SEQ_UPSAMPLE = 65
comptime SEQ_PIXEL_SHUFFLE = 66
comptime SEQ_MHA = 67
comptime SEQ_POS_ENC = 72
comptime SEQ_CONV3D = 73
comptime SEQ_MAX_POOL3D = 74
comptime SEQ_AVG_POOL3D = 75
comptime SEQ_ADAPTIVE_AVG_POOL3D = 76
comptime SEQ_LOG_SOFTMAX = 77
comptime SEQ_PROJECTED_LSTM = 78
comptime SEQ_CONV_TRANSPOSE3D = 79
comptime SEQ_UPSAMPLE3D = 80
comptime SEQ_FLIP = 81
comptime SEQ_AFNO2D = 82
comptime SEQ_RELU6 = 83
comptime SEQ_HARDTANH = 84
comptime SEQ_SELU = 85
comptime SEQ_CELU = 86
comptime SEQ_SOFTSIGN = 87
comptime SEQ_TANHSHRINK = 88
comptime SEQ_LOGSIGMOID = 89
comptime SEQ_HARDSHRINK = 90
comptime SEQ_SOFTSHRINK = 91
comptime SEQ_THRESHOLD = 92
comptime SEQ_SOFTMIN = 93
comptime SEQ_GLU = 94
comptime SEQ_MAMBA1_BLOCK = 95
comptime SEQ_MAMBA2_BLOCK = 96
comptime SEQ_MAMBA3_BLOCK = 97
comptime SEQ_TRANSFORMER_BLOCK = 98
comptime SEQ_MOE = 99
comptime SEQ_GCN_CONV = 100
comptime SEQ_SAGE_CONV = 101
comptime SEQ_GAT_CONV = 102
comptime SEQ_GIN_CONV = 103
comptime SEQ_SPECTRAL_CONV1D = 104
comptime SEQ_SPARSEMAX = 105
comptime SEQ_QUADRATIC_PROGRAM = 106
comptime SEQ_EQUILIBRIUM = 107
comptime SEQ_SPECTRAL_CONV2D = 108
comptime SEQ_SPECTRAL_CONV3D = 109

# ---- the option-word forms (module note)
comptime SEQ_FORM_RECORD = 1
comptime SEQ_FORM_RECURRENT = 2
comptime SEQ_FORM_MULTIPLY = 3
comptime SEQ_FORM_LM_HEAD = 4
comptime SEQ_FORM_ENCODER = 5
comptime SEQ_FORM_DECODER = 6
# (7 is SEQ_FORM_SPEC, below) lane w640b: a sequence layer's batch_first prefix (`seq_layout_form`)
comptime SEQ_FORM_LAYOUT = 8
comptime SEQ_FORM_PADDED_CONV = 9
comptime SEQ_RECORD_WORDS = 10
#: multihead_attention's key/value source words (the door's _NN_SELF, _NN_MEMORY_UNSET)
comptime SEQ_MHA_SELF = -2
comptime SEQ_MHA_MEMORY_UNSET = -3
#: a packed triple (1, 1, 1): avg_pool3d's windows (the door's _UNIT_DILATION)
comptime _UNIT_DILATION = 1 + (1 << 10) + (1 << 20)


def seq_record_words(code: Int, a0: Int, a1: Int, f: Float64, args: List[Int]) -> List[Float64]:
    """A SEQ_FORM_RECORD's option words (module note)."""
    var w: List[Float64] = [Float64(SEQ_FORM_RECORD), Float64(code), Float64(a0), Float64(a1), f]
    for k in range(6):  # small-loop(the six argument words)
        w.append(Float64(args[k]) if k < len(args) else 0.0)
    return w^



# ---------------------------------------------------------------------------------------------------------------
# Python's semantics over a C value (module note: C VALUES FOR PYTHON VALUES)


def _is_int(v: SchemaValue) -> Bool:
    """The door's `_integer`: an exact int (a bool and a float are not)."""
    return v.kind == SCHEMA_VALUE_INT


def _int(v: SchemaValue) -> Int:
    return Int(v.integer)


def _pos(v: SchemaValue, name: String, low: Int) raises -> Int:
    """The door's `_positive`: an int >= low, else its ValueError."""
    if not _is_int(v) or _int(v) < low:
        raise Error("ValueError: " + name + " must be an integer >= " + String(low))
    return _int(v)


def _truthy(v: SchemaValue) -> Bool:
    """Python's bool() of the value."""
    if v.kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        return len(v.numbers) > 0 or len(v.exact) > 0
    return True


def _is_number(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL


def _num(v: SchemaValue) -> Float64:
    if v.kind == SCHEMA_VALUE_INT:
        return Float64(Int(v.integer))
    return v.number


def _float(v: SchemaValue) raises -> Float64:
    """Python's float() of the value, with its errors."""
    if _is_number(v):
        return _num(v)
    if v.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_float(v.text)
        if not parsed.ok:
            raise Error("ValueError: could not convert string to float: " + schema_text_repr(v))
        return parsed.number
    raise Error("TypeError: float() argument must be a string or a real number, not '" + schema_text_type(v) + "'")


def _compare_refusal(v: SchemaValue, op: String, other: String) -> String:
    return ("TypeError: '" + op + "' not supported between instances of '" + schema_text_type(v) + "' and '" + other
        + "'")


def _gt(v: SchemaValue, x: Float64) raises -> Bool:
    """Python's `v > x` with an int on the right (a str, None or tuple raises its TypeError)."""
    if not _is_number(v):
        raise Error(_compare_refusal(v, ">", "int"))
    return _num(v) > x


def _ge(v: SchemaValue, x: Float64) raises -> Bool:
    if not _is_number(v):
        raise Error(_compare_refusal(v, ">=", "int"))
    return _num(v) >= x


def _lt(v: SchemaValue, x: Float64) raises -> Bool:
    if not _is_number(v):
        raise Error(_compare_refusal(v, "<", "int"))
    return _num(v) < x


def _le(v: SchemaValue, x: Float64) raises -> Bool:
    if not _is_number(v):
        raise Error(_compare_refusal(v, "<=", "int"))
    return _num(v) <= x


def _seq_like(v: SchemaValue) -> Bool:
    """isinstance(v, (tuple, list)): a NUMBERS value (a 1-D ARRAY is an ndarray, not a tuple)."""
    return v.kind == SCHEMA_VALUE_NUMBERS


struct _Items(Movable):
    """tuple(v)'s elements: each its number and whether it is an int."""
    var values: List[Float64]
    var ints: List[Bool]

    def __init__(out self):
        self.values = List[Float64]()
        self.ints = List[Bool]()


def _items(v: SchemaValue) raises -> _Items:
    """Python's tuple(v): a tuple's / array's elements, a str's characters (never integers), else the TypeError of a
    non-iterable. INT FROM FLOAT AS PYTHON TELLS THEM (lane NN2a2, 2026-12-07): the C value kinds carry them apart, an
    INTEGERS value (MOJOLEARN_VALUE_INTEGERS: `exact` holds the int64 elements) is a tuple of ints, a NUMBERS value of
    doubles (MOJOLEARN_VALUE_TUPLE) a tuple of floats, so `(1, 2)` and `(1.0, 2.0)` are told apart and the float tuple
    is refused where the door's `_integer` refuses a float (was: an integral double read as an int)."""
    var acc = _Items()
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        var exact = len(v.exact) > 0
        var n = len(v.exact) if exact else len(v.numbers)
        for k in range(n):  # small-loop(the elements of one argument value, at most a handful)
            if exact:
                acc.values.append(Float64(Int(v.exact[k])))
                acc.ints.append(True)
            else:
                acc.values.append(v.numbers[k])
                acc.ints.append(False)
        return acc^
    if v.kind == SCHEMA_VALUE_TEXT:
        var characters = schema_characters(v.text)
        for _ in range(len(characters)):  # small-loop(the characters of one argument str)
            acc.values.append(0.0)
            acc.ints.append(False)
        return acc^
    raise Error("TypeError: '" + schema_text_type(v) + "' object is not iterable")


def _item_pos(items: _Items, k: Int, name: String, low: Int) raises -> Int:
    """The door's `_positive` of tuple element k."""
    if not items.ints[k] or Int(items.values[k]) < low:
        raise Error("ValueError: " + name + " must be an integer >= " + String(low))
    return Int(items.values[k])


def _triple(v: SchemaValue, name: String, low: Int) raises -> Int:
    """The door's `_triple` (:57): an int or a tuple of three, each >= low and at most 1023, packed d | h << 10 |
    w << 20."""
    var dd: Int
    var hh: Int
    var ww: Int
    if _is_int(v):
        dd = _pos(v, name, low)
        hh = dd
        ww = dd
    else:
        if not _seq_like(v):
            raise Error("ValueError: " + name + " must be an integer or a tuple of three integers")
        var items = _items(v)
        if len(items.values) != 3:
            raise Error("ValueError: " + name + " must be an integer or a tuple of three integers")
        dd = _item_pos(items, 0, name, low)
        hh = _item_pos(items, 1, name, low)
        ww = _item_pos(items, 2, name, low)
    if dd > 1023 or hh > 1023 or ww > 1023:
        raise Error("ValueError: " + name + " must be at most 1023")
    return dd | (hh << 10) | (ww << 20)


def _half_of_window(kernel: Int, padding: Int, dilation: Int) -> Bool:
    """PyTorch's pooling rule pad <= ((kernel_size - 1) * dilation + 1) // 2 on every axis (the door's)."""
    for k in range(3):  # small-loop(3: depth, height, width)
        var shift = 10 * k
        var kk = (kernel >> shift) & 1023
        var dd = (dilation >> shift) & 1023
        if ((padding >> shift) & 1023) > ((kk - 1) * dd + 1) // 2:
            return False
    return True


def _ct3_small(packed: Int, name: String) raises -> Int:
    """A 10-bit triple repacked as 7-bit (the door's `_ct3_small`), each at most 127."""
    var acc = 0
    for k in range(3):  # small-loop(3: depth, height, width)
        var v = (packed >> (10 * k)) & 1023
        if v > 127:
            raise Error("ValueError: " + name + " must be at most 127")
        acc |= v << (7 * k)
    return acc


def _f32_bits(x: Float64) -> Int:
    return Int(bitcast[DType.int32](Float32(x)))


def _pair(v: SchemaValue, name: String, keep: Bool) raises -> Tuple[Int, Int]:
    """The door's `_nnc_pair` (:1192): (height, width) of an int or a pair (a 1-tuple: (0, its length))."""
    if _seq_like(v):
        var items = _items(v)
        if len(items.values) == 1:
            return (0, _item_pos(items, 0, name, 1))
        if len(items.values) != 2:
            raise Error("ValueError: " + name + " must be an integer or a pair of integers")
        return (_item_pos(items, 0, name, 1), _item_pos(items, 1, name, 1))
    var one: Int
    if keep and v.kind == SCHEMA_VALUE_NONE:
        one = 0
    else:
        one = _pos(v, name, 1)
    return (one, one)


def _pad_one(v: SchemaValue, negative: Bool) raises -> Int:
    if not _is_int(v):
        raise Error("ValueError: padding must hold integers")
    var x = _int(v)
    if x < 0 and not negative:
        raise Error("ValueError: padding must be non-negative")
    return x


def _pads(v: SchemaValue, two: Bool, negative: Bool) raises -> List[Int]:
    """The door's `_nnc_pads` (:1214): [left, right, top, bottom]."""
    var acc = List[Int](length=4, fill=0)
    var n = 4 if two else 2
    if _seq_like(v):
        var items = _items(v)
        if len(items.values) != n:
            raise Error("ValueError: padding must be an integer or a tuple of " + String(n) + " integers")
        for k in range(n):  # small-loop(at most four pad sides)
            if not items.ints[k]:
                raise Error("ValueError: padding must hold integers")
            var x = Int(items.values[k])
            if x < 0 and not negative:
                raise Error("ValueError: padding must be non-negative")
            acc[k] = x
    else:
        var x = _pad_one(v, negative)
        for k in range(n):  # small-loop(at most four pad sides)
            acc[k] = x
    return acc^


def _flip_mask(v: SchemaValue) raises -> Int:
    """The door's `_flip_dims_mask` (:84)."""
    var items = _Items()
    if _is_int(v):
        items.values.append(_num(v))
        items.ints.append(True)
    else:
        if not _seq_like(v):
            raise Error("ValueError: dims must be an integer or a tuple of integers")
        items = _items(v)
    if len(items.values) < 1:
        raise Error("ValueError: dims must name at least one axis")
    var mask = 0
    for k in range(len(items.values)):  # small-loop(at most eight flip axes)
        if not items.ints[k]:
            raise Error("ValueError: dims must hold integers")
        var dim = Int(items.values[k])
        if dim == 0:
            raise Error("ValueError: dims: 0 is the batch axis; flip the sample axes (1 for the first)")
        if dim > 8 or dim < -8:
            raise Error("ValueError: dims must lie in [-8, 8]")
        var bit = (dim - 1) if dim > 0 else (8 - dim - 1)
        if (mask >> bit) & 1 == 1:
            raise Error("ValueError: dims: an axis is given twice")
        mask |= 1 << bit
    return mask


def _dropout_p(v: SchemaValue) raises -> Float64:
    """The door's `_nn_dropout` (:1702): a number (not a bool or str), in [0, 1)."""
    if v.kind == SCHEMA_VALUE_NONE or v.kind == SCHEMA_VALUE_BOOL or v.kind == SCHEMA_VALUE_TEXT:
        raise Error("TypeError: dropout must be a number")
    var p = _float(v)
    if not (p >= 0.0 and p < 1.0):
        raise Error("ValueError: dropout must be in [0, 1)")
    return p


def _nn_float(v: SchemaValue, name: String) raises -> Float64:
    if v.kind == SCHEMA_VALUE_NONE or v.kind == SCHEMA_VALUE_BOOL or v.kind == SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + name + " must be a number")
    return _float(v)


def _flag(v: SchemaValue, name: String) raises -> Bool:
    """The door's `_nn_flag`: an exact bool."""
    if v.kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: " + name + " must be True or False")
    return v.number != 0.0


def _source(v: SchemaValue, absent: Int, name: String) raises -> Int:
    """The door's `_nn_source`."""
    if v.kind == SCHEMA_VALUE_NONE:
        return absent
    if not _is_int(v) or _int(v) < -1:
        raise Error("ValueError: " + name + " must be -1 (the model input) or the index of an earlier layer")
    return _int(v)


def seq_layout_form(batch_first: SchemaValue, var inner: List[Float64]) raises -> List[Float64]:
    """A sequence layer's form behind its LAYOUT prefix (lane w640b; PyTorch's batch_first, served both ways, default
    False): [SEQ_FORM_LAYOUT, 1: batch_first=False (the model's sequence inputs are (length, batch, ...)), the
    layer's own form ...]. autograd/sequential_describe.mojo `seq_add_form` notes the layout on the model (every
    sequence layer of a model must agree) and appends the inner form. Was: batch_first=False refused. Once per layer."""
    var time_major = not _flag(batch_first, "batch_first")
    var w = List[Float64](capacity=2 + len(inner))
    w.append(Float64(SEQ_FORM_LAYOUT))
    w.append(1.0 if time_major else 0.0)
    for k in range(len(inner)):  # small-loop(one layer's form words)
        w.append(inner[k])
    return w^


def _bool_word(v: SchemaValue) -> Int:
    return 1 if _truthy(v) else 0


# ---------------------------------------------------------------------------------------------------------------
# THE HOOK (module note)


def _put_all(mut words: List[Float64], w: List[Float64]):
    for k in range(len(w)):  # small-loop(the method's option words)
        schema_word_put(words, k, w[k])


def sequential_layer_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """Every layer method's admission and words (module note). `e` is the method's keyword view (its `function` the
    method's name); `finals` its parameters' final values in the method's (Python's) order. Once per added layer."""
    try:
        var w = seq_layer_words(e.function, finals)
        # (lane w685: an upsample call that states no rank is chosen by the model's input when it is added; one
        # compare of the method's name per added layer)
        if e.function == "upsample" and seq_upsample_axes(finals) == 0:
            w = seq_upsample_by_rank_words(finals, w)
        _put_all(words, w)
    except error:
        if validate:
            raise error^


def _rec(code: Int, a0: Int, a1: Int, f: Float64, args: List[Int]) -> List[Float64]:
    return seq_record_words(code, a0, a1, f, args)


def _rec0(code: Int, a0: Int, a1: Int, f: Float64) -> List[Float64]:
    var args: List[Int] = [a0, a1, 0, 0, 0, 0]
    return seq_record_words(code, a0, a1, f, args)


def _bn(o: List[SchemaValue], dims: Int) raises -> List[Float64]:
    """batch_norm1d / 2d / 3d (the door's `_bn_layer`, :146)."""
    var channels = _pos(o[0], "num_features", 1)
    if not _gt(o[1], 0.0):
        raise Error("ValueError: eps must be positive")
    if o[2].kind == SCHEMA_VALUE_NONE:
        raise Error("ValueError: momentum=None (a cumulative average) is not supported; give a momentum in [0, 1]")
    if not (_ge(o[2], 0.0) and _le(o[2], 1.0)):
        raise Error("ValueError: momentum must be in [0, 1]")
    var f = _float(o[1])
    var bits = _f32_bits(_float(o[2]))
    # lane w1369: the fourth and fifth words are set where the scale and shift, or the running statistics, are left out
    var args: List[Int] = [channels, bits, dims, 1 - _bool_word(o[3]), 1 - _bool_word(o[4]), 0]
    return _rec(SEQ_BATCH_NORM, channels, bits, f, args)


def _in(o: List[SchemaValue], dims: Int) raises -> List[Float64]:
    """instance_norm1d / 2d / 3d (the door's `_in_layer`, :174)."""
    var channels = _pos(o[0], "num_features", 1)
    if not _gt(o[1], 0.0):
        raise Error("ValueError: eps must be positive")
    if o[2].kind == SCHEMA_VALUE_NONE:
        raise Error("ValueError: momentum=None (a cumulative average) is not supported; give a momentum in [0, 1]")
    if not (_ge(o[2], 0.0) and _le(o[2], 1.0)):
        raise Error("ValueError: momentum must be in [0, 1]")
    var f = _float(o[1])
    var bits = _f32_bits(_float(o[2]))
    var args: List[Int] = [channels, bits, dims, _bool_word(o[3]), _bool_word(o[4]), 0]
    return _rec(SEQ_INSTANCE_NORM, channels, bits, f, args)


def _up3(o: List[SchemaValue], mode: Int) raises -> List[Float64]:
    """The 3-D upsampling's words (the door's `_up3_layer`, :196) from (size, scale_factor, mode, align_corners): the
    record SEQ_UPSAMPLE3D, its kernel the 3-D one (lane w685: built by upsample for a call stating three spatial axes,
    by the Upsample specification and by UNet's 3-D decoder; the method upsample3d that ran it is removed)."""
    if (o[0].kind == SCHEMA_VALUE_NONE) == (o[1].kind == SCHEMA_VALUE_NONE):
        raise Error("ValueError: upsample takes either size or scale_factor")
    var align = 0
    if o[3].kind != SCHEMA_VALUE_NONE:
        if mode == 0:
            raise Error("ValueError: align_corners can only be set with mode 'trilinear'")
        align = _bool_word(o[3])
    var od = 0
    var oh = 0
    var ow = 0
    var f = 0.0
    if o[0].kind != SCHEMA_VALUE_NONE:
        if _is_int(o[0]):
            od = _pos(o[0], "size", 1)
            oh = od
            ow = od
        else:
            if not _seq_like(o[0]):
                raise Error("ValueError: size must be an integer or a (depth, height, width) triple of integers")
            var items = _items(o[0])
            if len(items.values) != 3:
                raise Error("ValueError: size must be an integer or a (depth, height, width) triple of integers")
            od = _item_pos(items, 0, "size", 1)
            oh = _item_pos(items, 1, "size", 1)
            ow = _item_pos(items, 2, "size", 1)
    else:
        if not (o[1].kind == SCHEMA_VALUE_INT or o[1].kind == SCHEMA_VALUE_FLOAT) or not (_num(o[1]) > 0.0):
            raise Error("ValueError: scale_factor must be one positive number (the same on every axis; give size for "
                + "different output sizes per axis)")
        f = _num(o[1])
    var args: List[Int] = [od, oh, ow, mode, align, 0]
    return _rec(SEQ_UPSAMPLE3D, od, oh, f, args)


def _upsample_axes(v: SchemaValue) raises -> Int:
    """The spatial axes a size or scale_factor value states: its tuple's length (1, 2 or 3); 0 for a number or None
    (lane w685)."""
    if not _seq_like(v):
        return 0
    var n = len(_items(v).values)
    if n < 1 or n > 3:
        raise Error("ValueError: upsample: size and scale_factor hold one value per spatial axis (1, 2 or 3 of them)")
    return n


def _upsample_scale(v: SchemaValue) raises -> SchemaValue:
    """scale_factor as the one factor the records hold (a tuple's equal elements; a number or None as it is)."""
    if not _seq_like(v):
        return v.copy()
    var items = _items(v)
    for k in range(1, len(items.values)):  # small-loop(the spatial axes, at most 3)
        if items.values[k] != items.values[0]:
            raise Error("ValueError: scale_factor must be one positive number (the same on every axis; give size for "
                + "different output sizes per axis)")
    if not (items.values[0] > 0.0):
        raise Error("ValueError: scale_factor must be one positive number (the same on every axis; give size for "
            + "different output sizes per axis)")
    return _v_float(items.values[0])


def seq_upsample_axes(o: List[SchemaValue]) raises -> Int:
    """THE RANK OF ONE upsample CALL (lane w685; PyTorch's one nn.Upsample, whose rank is its input's): 3 when the
    call states three spatial axes (a size or scale_factor triple, mode 'trilinear', dims=3), 1 when it states one or
    two (a 1- or 2-tuple, 'linear', 'bilinear', dims=1 or 2: the record that reads 1-D or 2-D from its input when the
    model is built), 0 when it states none (a number and 'nearest': chosen by the model's input when the layer is
    added, `sequential_layer_hook`). Ways that state different ranks are refused. Once per added layer."""
    var mode_name = schema_text_str(o[2])
    var mode_axes = 0
    if mode_name == "linear":
        mode_axes = 1
    elif mode_name == "bilinear":
        mode_axes = 2
    elif mode_name == "trilinear":
        mode_axes = 3
    elif mode_name != "nearest":
        raise Error("ValueError: mode must be 'nearest', 'linear', 'bilinear' or 'trilinear'")
    var dims = 0
    if len(o) > 4 and o[4].kind != SCHEMA_VALUE_NONE:
        dims = _pos(o[4], "dims", 1)
        if dims > 3:
            raise Error("ValueError: dims must be 1, 2 or 3 (the spatial axes upsampled)")
    var stated: List[Int] = [_upsample_axes(o[0]), _upsample_axes(o[1]), mode_axes, dims]
    var three = False
    var fewer = False
    for k in range(len(stated)):  # small-loop(the four ways a call states its axes)
        if stated[k] == 3:
            three = True
        elif stated[k] > 0:
            fewer = True
    if three and fewer:
        raise Error("ValueError: upsample: size, scale_factor, mode and dims state different numbers of spatial axes")
    return 3 if three else (1 if fewer else 0)


def _upsample(o: List[SchemaValue]) raises -> List[Float64]:
    """upsample's words (lane w685: one name, upsample3d folded in; the two records and their kernels are the ones
    the two names built): the 3-D record (`_up3`) for a call stating three spatial axes, else the 1-D / 2-D record
    (SEQ_UPSAMPLE, its axes read from the input when the model is built). A scale_factor tuple is its one factor."""
    if (o[0].kind == SCHEMA_VALUE_NONE) == (o[1].kind == SCHEMA_VALUE_NONE):
        raise Error("ValueError: upsample takes either size or scale_factor")
    var axes = seq_upsample_axes(o)
    var mode_name = schema_text_str(o[2])
    var one = List[SchemaValue](capacity=4)
    one.append(o[0].copy())
    one.append(_upsample_scale(o[1]))
    one.append(o[2].copy())
    one.append(o[3].copy())
    if axes == 3:
        return _up3(one, 0 if mode_name == "nearest" else 1)
    var mode = 0 if mode_name == "nearest" else (1 if mode_name == "linear" else 2)
    var align = 0
    if one[3].kind != SCHEMA_VALUE_NONE:
        if mode == 0:
            raise Error("ValueError: align_corners can only be set with mode 'linear' or 'bilinear'")
        align = _bool_word(one[3])
    var oh = 0
    var ow = 0
    var f = 0.0
    if one[0].kind != SCHEMA_VALUE_NONE:
        var hw = _pair(one[0], "size", False)
        oh = hw[0]
        ow = hw[1]
    else:
        if not (one[1].kind == SCHEMA_VALUE_INT or one[1].kind == SCHEMA_VALUE_FLOAT) or not (_num(one[1]) > 0.0):
            raise Error("ValueError: scale_factor must be a positive number")
        f = _num(one[1])
    return _rec(SEQ_UPSAMPLE, oh, ow, f, [oh, ow, mode, align, 0, 0])


def seq_upsample_by_rank_words(o: List[SchemaValue], two: List[Float64]) raises -> List[Float64]:
    """An upsample call that states no rank (seq_upsample_axes 0: a number and 'nearest') as the Upsample
    specification's form (SEQ_FORM_SPEC, `seq_add_spec`): its 1-D / 2-D record `two` and its 3-D record, the one
    chosen by the model's input when the layer is added (a (channels, depth, height, width) input takes the 3-D one;
    word [3] = 2: an input not known yet keeps the 1-D / 2-D record, read at the build, as before lane w685). Once
    per added layer."""
    var w = List[Float64](length=1 + SEQ_SPEC_WORDS, fill=0.0)
    w[0] = Float64(SEQ_FORM_SPEC)
    w[1] = Float64(SEQ_SPEC_UPSAMPLE)
    w[1 + 3] = 2.0
    for k in range(len(two)):  # small-loop(one record's form words)
        w[1 + SEQ_SPEC_RECORD + k] = two[k]
    var three = _up3(o, 0)
    for k in range(len(three)):  # small-loop(one record's form words)
        w[1 + SEQ_SPEC_RECORD3 + k] = three[k]
    return w^


def _afno(o: List[SchemaValue]) raises -> List[Float64]:
    """afno2d (the door's `_afno_layer`, :237)."""
    var hidden = _pos(o[0], "hidden_size", 1)
    var blocks = _pos(o[1], "num_blocks", 1)
    var factor = _pos(o[4], "hidden_size_factor", 1)
    if hidden % blocks != 0:
        raise Error("ValueError: hidden_size " + String(hidden) + " should be divisible by num_blocks "
            + String(blocks))
    if not _ge(o[2], 0.0):
        raise Error("ValueError: sparsity_threshold must be non-negative")
    if not (_ge(o[3], 0.0) and _le(o[3], 1.0)):
        raise Error("ValueError: hard_thresholding_fraction must be in [0, 1]")
    var f = _float(o[2])
    var bits = _f32_bits(_float(o[3]))
    var args: List[Int] = [hidden, blocks, factor, bits, 0, 0]
    return _rec(SEQ_AFNO2D, hidden, blocks, f, args)


def _padded_conv(mode: String, padding: Int, axes: Int, bare: List[Float64]) -> List[Float64]:
    """SEQ_FORM_PADDED_CONV: a pad layer of `mode` and the convolution `bare`, a record that pads nothing of its own."""
    var words: List[Float64] = [
        Float64(SEQ_FORM_PADDED_CONV), Float64(SEQ_REFLECTION_PAD if mode == "reflect" else SEQ_REPLICATION_PAD),
        Float64(padding), Float64(axes), Float64(1.0 if mode == "circular" else 0.0)]
    for k in range(len(bare)):  # small-loop(one record's form words)
        words.append(bare[k])
    return words^


def seq_layer_words(name: String, o: List[SchemaValue]) raises -> List[Float64]:
    """The admission and option words of layer method `name` from its arguments `o` in Python's order (the door's
    `_sequential_add_named` / `_added_kind` / attention branches, one per kind, in their words). Also the body of
    `Sequential.add(kind, *args)` (sequence/sequential_member.mojo) and of the layer specifications
    (`seq_spec_words`)."""
    var n = len(o)
    # ---- the layers without arguments (the door's last branch: a zero-word record)
    if n == 0:
        var code = seq_bare_code(name)
        if code < 0:
            raise Error("ValueError: kind must name a supported Sequential layer")
        return _rec(code, 0, 0, 0.0, List[Int](length=6, fill=0))
    if name == "linear":
        if not _is_int(o[0]) or _int(o[0]) < 1:
            raise Error("ValueError: out_features must be a positive integer")
        return _rec0(SEQ_LINEAR, _int(o[0]), _bool_word(o[1]), 0.0)
    if name == "layer_norm":
        if not _gt(o[0], 0.0):
            raise Error("ValueError: eps must be positive")
        return _rec0(SEQ_LAYER_NORM, 0, 0, _float(o[0]))
    if name == "dropout":
        if not (_ge(o[0], 0.0) and _lt(o[0], 1.0)):
            raise Error("ValueError: p must be in [0, 1)")
        return _rec0(SEQ_DROPOUT, 0, 0, _float(o[0]))
    if name == "residual" or name == "branch":
        if not _is_int(o[0]):
            raise Error("ValueError: source must be -1 or the index of an earlier layer")
        var code = SEQ_RESIDUAL if name == "residual" else SEQ_BRANCH
        return _rec0(code, _int(o[0]), 0, 0.0)
    if name == "reshape" or name == "permute":
        var reshape = name == "reshape"
        var label = String("shape") if reshape else String("axes")
        var items = _items(o[0])
        var args = List[Int]()
        if reshape:
            if len(items.values) < 1 or len(items.values) > 6:
                raise Error("ValueError: shape must list 1 to 6 dimensions")
            for k in range(len(items.values)):  # small-loop(at most six shape arguments)
                var x = Int(items.values[k])
                if not items.ints[k] or not (x >= 1 or x == -1):
                    raise Error("ValueError: shape must hold positive integers or -1")
                args.append(x)
        else:
            if len(items.values) < 1 or len(items.values) > 6:
                raise Error("ValueError: axes must list 1 to 6 axes")
            for k in range(len(items.values)):  # small-loop(a sample's axis permutation)
                args.append(_item_pos(items, k, label, 0))
        while len(args) < 6:  # small-loop(the unused description argument slots)
            args.append(0 if reshape else -1)
        return _rec(SEQ_RESHAPE if reshape else SEQ_PERMUTE, 0, 0, 0.0, args)
    if name == "conv2d" or name == "conv1d":
        # lane w640 (S3): torch.nn.LazyConv2d / LazyConv1d's order (out_channels, kernel_size, stride, padding,
        # dilation, groups, bias, padding_mode); was (.., padding, bias, groups), where torch's fifth positional,
        # dilation, became bias. dilation is packed above the groups (autograd/model.mojo CONV_DILATION_SHIFT).
        var oc = _pos(o[0], "out_channels", 1)
        var kernel = _pos(o[1], "kernel_size", 1)
        var stride = _pos(o[2], "stride", 1)
        var dilation = _pos(o[4], "dilation", 1)
        var padding: Int
        if o[3].kind == SCHEMA_VALUE_TEXT:
            # PyTorch's padding strings: 'valid' no padding; 'same' (stride 1 only, as torch) the output keeps the
            # input's size, dilation (kernel_size - 1) split evenly (torch pads an odd total unevenly: refused here)
            if o[3].text == "valid":
                padding = 0
            elif o[3].text == "same":
                if stride != 1:
                    raise Error("ValueError: padding='same' is not supported for strided convolutions")
                var total = dilation * (kernel - 1)
                if total % 2 != 0:
                    raise Error("ValueError: padding='same' needs dilation * (kernel_size - 1) even (symmetric "
                        + "padding); give the padding as an integer")
                padding = total // 2
            else:
                raise Error("ValueError: padding must be a non-negative integer, 'valid' or 'same'")
        else:
            padding = _pos(o[3], "padding", 0)
        var groups = _pos(o[5], "groups", 1)
        var padding_mode = schema_text_str(o[7])
        if padding_mode != "zeros" and padding_mode != "reflect" and padding_mode != "replicate" and (
                padding_mode != "circular"):
            raise Error("ValueError: " + name + ": padding_mode must be 'zeros', 'reflect', 'replicate' or 'circular'")
        if groups >= CONV_DILATION_WORD or dilation > CONV_DILATION_MAX:
            raise Error("ValueError: " + name + ": groups must be below 2097152 and dilation at most 1024")
        var args: List[Int] = [oc, kernel, stride, padding, _bool_word(o[6]),
                               groups | ((dilation - 1) << CONV_DILATION_SHIFT)]
        if padding_mode != "zeros" and padding > 0:
            # lane w1369: a pad layer and the convolution without padding, one module (SEQ_FORM_PADDED_CONV)
            args[3] = 0
            return _padded_conv(padding_mode, padding, 2 if name == "conv2d" else 1,
                                _rec(SEQ_CONV2D if name == "conv2d" else SEQ_CONV1D, oc, kernel, 0.0, args))
        return _rec(SEQ_CONV2D if name == "conv2d" else SEQ_CONV1D, oc, kernel, 0.0, args)
    if name == "max_pool2d" or name == "avg_pool2d":
        var kernel = _pos(o[0], "kernel_size", 1)
        var stride = kernel if o[1].kind == SCHEMA_VALUE_NONE else _pos(o[1], "stride", 1)
        return _rec0(SEQ_MAX_POOL2D if name == "max_pool2d" else SEQ_AVG_POOL2D, kernel, stride, 0.0)
    if name == "max_pool1d" or name == "avg_pool1d":
        var kernel = _pos(o[0], "kernel_size", 1)
        var stride = kernel if o[1].kind == SCHEMA_VALUE_NONE else _pos(o[1], "stride", 1)
        var padding = _pos(o[2], "padding", 0)
        if 2 * padding > kernel:
            raise Error("ValueError: padding must be at most half of kernel_size")
        var args: List[Int] = [kernel, stride, padding, 0, 0, 0]
        return _rec(SEQ_MAX_POOL1D if name == "max_pool1d" else SEQ_AVG_POOL1D, kernel, stride, 0.0, args)
    if name == "adaptive_avg_pool1d":
        var size = _pos(o[0], "output_size", 1)
        var args: List[Int] = [size, 0, 0, 0, 0, 0]
        return _rec(SEQ_ADAPTIVE_AVG_POOL1D, size, 0, 0.0, args)
    if name == "concat":
        var items = _items(o[0])
        var axis = Float64(_pos(o[1], "axis", 0))
        if len(items.values) < 1 or len(items.values) > 6:
            raise Error("ValueError: sources must list 1 to 6 layers")
        var args = List[Int]()
        for k in range(len(items.values)):  # small-loop(at most six concat sources)
            if not items.ints[k] or Int(items.values[k]) < -1:
                raise Error("ValueError: sources must hold -1 or indices of earlier layers")
            args.append(Int(items.values[k]))
        while len(args) < 6:  # small-loop(the unused description argument slots)
            args.append(-2)
        return _rec(SEQ_CONCAT, args[0], args[1], axis, args)
    if name == "gelu":
        var form = schema_text_str(o[0])
        if form != "none" and form != "tanh":
            raise Error("ValueError: approximate must be 'none' or 'tanh'")
        var a0 = 1 if form == "tanh" else 0
        return _rec(SEQ_GELU, a0, 0, 0.0, [a0, 0, 0, 0, 0, 0])
    if name == "rms_norm":
        if o[0].kind == SCHEMA_VALUE_NONE:  # PyTorch's None: float32's machine epsilon, as Session.rms_norm's
            return _rec(SEQ_RMS_NORM, 0, 0, 1.1920928955078125e-07, List[Int](length=6, fill=0))
        if not _gt(o[0], 0.0):
            raise Error("ValueError: eps must be positive")
        return _rec(SEQ_RMS_NORM, 0, 0, _float(o[0]), List[Int](length=6, fill=0))
    if name == "rotary":
        var head_dim = _pos(o[0], "head_dim", 2)
        if not _gt(o[1], 0.0):
            raise Error("ValueError: theta must be positive")
        return _rec(SEQ_ROTARY, head_dim, 0, _float(o[1]), [head_dim, 0, 0, 0, 0, 0])
    if name == "multiply":
        if not _is_int(o[0]):
            raise Error("TypeError: source must be -1 or the index of an earlier layer")
        return [Float64(SEQ_FORM_MULTIPLY), Float64(_int(o[0]))]
    if name == "narrow":
        var axis = _pos(o[0], "axis", 0)
        var start = _pos(o[1], "start", 0)
        var length = _pos(o[2], "length", 1)
        return _rec(SEQ_NARROW, axis, start, 0.0, [axis, start, length, 0, 0, 0])
    if name == "embedding":
        var num = _pos(o[0], "num_embeddings", 1)
        var dim = _pos(o[1], "embedding_dim", 1)
        return _rec(SEQ_EMBEDDING, num, dim, 0.0, [num, dim, 0, 0, 0, 0])
    if name == "attention":
        var heads = _pos(o[0], "heads", 1)
        var kv = heads if o[1].kind == SCHEMA_VALUE_NONE else _pos(o[1], "kv_heads", 1)
        var window = _pos(o[4], "window", 0)
        if not _gt(o[3], 0.0):
            raise Error("ValueError: theta must be positive")
        return _rec(SEQ_ATTENTION, heads, kv, _float(o[3]),
                    [heads, kv, _bool_word(o[2]), window, _bool_word(o[5]), 0])
    if name == "selective_scan":
        var states = _pos(o[0], "d_state", 1)
        if states != 4 and states != 8 and states != 16:
            raise Error("ValueError: d_state must be 4, 8 or 16")
        return _rec(SEQ_SELECTIVE_SCAN, states, 0, 0.0, [states, 0, 0, 0, 0, 0])
    if name == "ssd_scan":
        var heads = _pos(o[0], "heads", 1)
        return _rec(SEQ_SSD_SCAN, heads, 0, 0.0, [heads, 0, 0, 0, 0, 0])
    if name == "trapezoid_scan":
        var heads = _pos(o[0], "heads", 1)
        var states = _pos(o[1], "d_state", 1)
        return _rec(SEQ_TRAPEZOID_SCAN, heads, states, 0.0, [heads, states, 0, 0, 0, 0])
    if name == "lm_head":
        # every check reads the model (seq_lm_head): the values and their own verdicts travel in the words
        var vocab_none = o[0].kind == SCHEMA_VALUE_NONE
        var vocab_bad = not vocab_none and (not _is_int(o[0]) or _int(o[0]) < 2)
        var tie_none = o[1].kind == SCHEMA_VALUE_NONE
        return [Float64(SEQ_FORM_LM_HEAD), 1.0 if tie_none else 0.0, 1.0 if _is_int(o[1]) else 0.0,
                Float64(_int(o[1])) if _is_int(o[1]) else 0.0, 1.0 if vocab_none else 0.0,
                1.0 if vocab_bad else 0.0, Float64(_int(o[0])) if (not vocab_none and not vocab_bad) else 0.0]
    if name == "rnn" or name == "lstm" or name == "gru" or name == "projected_lstm":
        # lane w640b (S4): PyTorch's nn.LSTM / GRU / RNN order without input_size (`_row_recurrent`): hidden_size,
        # num_layers, [rnn: nonlinearity,] bias, batch_first, dropout, bidirectional, [lstm: proj_size,] output (was
        # hidden_size, num_layers, bidirectional, dropout, output[, proj_size]); batch_first served both ways (the
        # LAYOUT prefix, `seq_layout_form`), PyTorch's default False
        var lstm = name == "lstm" or name == "projected_lstm"
        var hidden = _pos(o[0], "hidden_size", 1)
        var stack = _pos(o[1], "num_layers", 1)
        var at = 2
        if name == "rnn":
            if o[2].kind != SCHEMA_VALUE_TEXT or (o[2].text != "tanh" and o[2].text != "relu"):
                raise Error("ValueError: nonlinearity must be 'tanh' or 'relu'")
            at = 3
        var bare = 0 if _flag(o[at], "bias") else 1
        var drop_at = at + 2
        var both_at = at + 3
        var out_at = at + 5 if lstm else at + 4
        var projection = _pos(o[at + 4], "proj_size", 0) if lstm else 0
        if projection >= hidden or (name == "projected_lstm" and projection == 0):
            raise Error("ValueError: projected LSTM needs 0 < proj_size < hidden_size")
        var code = SEQ_PROJECTED_LSTM if projection > 0 else SEQ_RECURRENT
        # BLOCK_CELL_* (autograd/model_blocks.mojo): 0 rnn, 1 lstm, 2 gru, 3 rnn with nonlinearity 'relu'
        var cell = (3 if o[2].text == "relu" else 0) if name == "rnn" else (1 if lstm else 2)
        if o[both_at].kind != SCHEMA_VALUE_BOOL:
            raise Error("ValueError: bidirectional must be True or False")
        var both = o[both_at].number != 0.0
        if not (_ge(o[drop_at], 0.0) and _lt(o[drop_at], 1.0)):
            raise Error("ValueError: dropout must be in [0, 1)")
        var form = o[out_at].text.copy() if o[out_at].kind == SCHEMA_VALUE_TEXT else String("")
        if form != "sequence" and form != "final":
            raise Error("ValueError: output must be 'sequence' or 'final'")
        var final = form == "final"
        if stack > 1 or both or final:
            var stacked: List[Float64] = [Float64(SEQ_FORM_RECURRENT), Float64(code), Float64(hidden), Float64(cell),
                                          Float64(stack), 1.0 if both else 0.0, _float(o[drop_at]),
                                          1.0 if final else 0.0, Float64(projection), Float64(bare)]
            return seq_layout_form(o[at + 1], stacked^)
        return seq_layout_form(o[at + 1], _rec(code, hidden, cell, 0.0, [hidden, cell, 0, 0, projection, bare]))
    if name == "batch_norm1d":
        return _bn(o, 1)
    if name == "batch_norm2d":
        return _bn(o, 2)
    if name == "leaky_relu" or name == "elu":
        var label = String("negative_slope") if name == "leaky_relu" else String("alpha")
        var value = _float(o[0])
        if not isfinite(value) or not isfinite(Float32(value)):
            raise Error("ValueError: " + label + " must be a finite number")
        return _rec(SEQ_LEAKY_RELU if name == "leaky_relu" else SEQ_ELU, 0, 0, value, List[Int](length=6, fill=0))
    if name == "prelu":
        var count = _pos(o[0], "num_parameters", 1)
        var init = Float32(_float(o[1]))
        if not isfinite(init) or not (init > Float32(-1)):
            raise Error("ValueError: init must be a finite number greater than -1")
        var init_bits = Int(bitcast[DType.int32](init))
        return _rec(SEQ_PRELU, count, init_bits, 0.0, [count, init_bits, 0, 0, 0, 0])
    if name == "conv3d":
        var oc = _pos(o[0], "out_channels", 1)
        var kernel = _triple(o[1], "kernel_size", 1)
        var stride = _triple(o[2], "stride", 1)
        var same = False
        var padding: Int
        if o[3].kind == SCHEMA_VALUE_TEXT:
            if o[3].text == "same":
                same = True
            elif o[3].text != "valid":
                raise Error("ValueError: padding must be an integer, a tuple of three integers, 'valid' or 'same'")
            padding = 0
        else:
            padding = _triple(o[3], "padding", 0)
        var dilation = _triple(o[4], "dilation", 1)
        if same:
            if stride != (1 | (1 << 10) | (1 << 20)):
                raise Error("ValueError: padding='same' is not supported for strided convolutions")
            padding = 0
            for k in range(3):  # small-loop(3: depth, height, width)
                var shift = 10 * k
                var total = ((dilation >> shift) & 1023) * (((kernel >> shift) & 1023) - 1)
                if total % 2 != 0:
                    raise Error("ValueError: padding='same' needs dilation * (kernel_size - 1) even on every axis "
                        + "(symmetric padding); give the padding as integers")
                padding |= (total // 2) << shift
        var groups = _pos(o[5], "groups", 1)
        var padding_mode = schema_text_str(o[7])  # (lane w1440: LazyConv3d's and the method's, as conv1d and conv2d)
        if padding_mode != "zeros" and padding_mode != "reflect" and padding_mode != "replicate" and (
                padding_mode != "circular"):
            raise Error("ValueError: conv3d: padding_mode must be 'zeros', 'reflect', 'replicate' or 'circular'")
        var flags = _bool_word(o[6]) + 2 * groups
        if padding_mode != "zeros" and padding != 0:
            return _padded_conv(padding_mode, padding, 3,
                                _rec(SEQ_CONV3D, oc, kernel, 0.0, [oc, kernel, stride, 0, flags, dilation]))
        return _rec(SEQ_CONV3D, oc, kernel, 0.0, [oc, kernel, stride, padding, flags, dilation])
    if name == "max_pool3d":
        if _truthy(o[4]):
            raise Error("ValueError: return_indices is not supported: max_pool3d returns the pooled values only")
        var kernel = _triple(o[0], "kernel_size", 1)
        var stride = kernel if o[1].kind == SCHEMA_VALUE_NONE else _triple(o[1], "stride", 1)
        var padding = _triple(o[2], "padding", 0)
        var dilation = _triple(o[3], "dilation", 1)
        if not _half_of_window(kernel, padding, dilation):
            raise Error("ValueError: padding must be at most half of kernel_size")
        return _rec(SEQ_MAX_POOL3D, kernel, stride, 0.0, [kernel, stride, padding, dilation, _bool_word(o[5]), 0])
    if name == "avg_pool3d":
        var kernel = _triple(o[0], "kernel_size", 1)
        var stride = kernel if o[1].kind == SCHEMA_VALUE_NONE else _triple(o[1], "stride", 1)
        var padding = _triple(o[2], "padding", 0)
        if not _half_of_window(kernel, padding, _UNIT_DILATION):
            raise Error("ValueError: padding must be at most half of kernel_size")
        var divisor = 0 if o[5].kind == SCHEMA_VALUE_NONE else _pos(o[5], "divisor_override", 1)
        return _rec(SEQ_AVG_POOL3D, kernel, stride, 0.0,
                    [kernel, stride, padding, _bool_word(o[4]), _bool_word(o[3]), divisor])
    if name == "adaptive_avg_pool3d":
        var size = _triple(o[0], "output_size", 1)
        return _rec(SEQ_ADAPTIVE_AVG_POOL3D, size, 0, 0.0, [size, 0, 0, 0, 0, 0])
    if name == "multihead_attention" or name == "positional_encoding":
        return _attention_layer(name, o)
    if name == "transformer_encoder_layer" or name == "transformer_decoder_layer":
        return _transformer_layer_words(name, o)
    if name == "conv_transpose1d" or name == "conv_transpose2d":
        var oc = _pos(o[0], "out_channels", 1)
        var kernel = _pos(o[1], "kernel_size", 1)
        var stride = _pos(o[2], "stride", 1)
        var padding = _pos(o[3], "padding", 0)
        var out_pad = _pos(o[4], "output_padding", 0)
        var groups = _pos(o[5], "groups", 1)
        var dilation = _pos(o[7], "dilation", 1)
        if out_pad >= stride:
            raise Error("ValueError: output_padding must be smaller than stride")
        if oc % groups != 0:
            raise Error("ValueError: groups must divide out_channels")
        var code = SEQ_CONV_TRANSPOSE1D if name == "conv_transpose1d" else SEQ_CONV_TRANSPOSE2D
        return _rec(code, oc, kernel, Float64(dilation),
                    [oc, kernel, stride, padding, out_pad, 2 * groups + _bool_word(o[6])])
    if name == "adaptive_avg_pool2d" or name == "adaptive_max_pool2d":
        var hw = _pair(o[0], "output_size", True)
        var code = SEQ_ADAPTIVE_AVG_POOL2D if name == "adaptive_avg_pool2d" else SEQ_ADAPTIVE_MAX_POOL2D
        return _rec(code, hw[0], hw[1], 0.0, [hw[0], hw[1], 0, 0, 0, 0])
    if name == "adaptive_max_pool1d":
        var size = _pos(o[0], "output_size", 1)
        return _rec(SEQ_ADAPTIVE_MAX_POOL1D, size, 0, 0.0, [size, 0, 0, 0, 0, 0])
    if (name == "zero_pad1d" or name == "zero_pad2d" or name == "constant_pad1d" or name == "constant_pad2d"
            or name == "reflection_pad1d" or name == "reflection_pad2d" or name == "replication_pad1d"
            or name == "replication_pad2d"):
        var constant = name.startswith("constant")
        var two = name.endswith("2d")
        var pads = _pads(o[0], two, name.startswith("zero") or constant)
        var f = 0.0
        if constant:
            if not (o[1].kind == SCHEMA_VALUE_INT or o[1].kind == SCHEMA_VALUE_FLOAT):
                raise Error("ValueError: value must be a number")
            f = _num(o[1])
        var code = SEQ_CONSTANT_PAD
        if name.startswith("reflection"):
            code = SEQ_REFLECTION_PAD
        elif name.startswith("replication"):
            code = SEQ_REPLICATION_PAD
        return _rec(code, pads[0], pads[1], f, [pads[0], pads[1], pads[2], pads[3], 2 if two else 1, 0])
    if name == "upsample":
        return _upsample(o)
    if name == "pixel_shuffle" or name == "pixel_unshuffle":
        var label = String("upscale_factor") if name == "pixel_shuffle" else String("downscale_factor")
        var factor = _pos(o[0], label, 1)
        var a1 = 0 if name == "pixel_shuffle" else 1
        return _rec(SEQ_PIXEL_SHUFFLE, factor, a1, 0.0, [factor, a1, 0, 0, 0, 0])
    if name == "group_norm":
        var groups = _pos(o[0], "num_groups", 1)
        var channels = _pos(o[1], "num_channels", 1)
        if channels % groups != 0:
            raise Error("ValueError: num_channels must be divisible by num_groups")
        if not _gt(o[2], 0.0):
            raise Error("ValueError: eps must be positive")
        return _rec(SEQ_GROUP_NORM, groups, channels, _float(o[2]), [groups, channels, _bool_word(o[3]), 0, 0, 0])
    if name == "instance_norm1d":
        return _in(o, 1)
    if name == "instance_norm2d":
        return _in(o, 2)
    if name == "log_softmax":
        if not _is_int(o[0]):
            raise Error("ValueError: dim must be an integer axis")
        return _rec(SEQ_LOG_SOFTMAX, _int(o[0]), 0, 0.0, [_int(o[0]), 0, 0, 0, 0, 0])
    # ---- the kinds added after 0.9.0 (the door's `_added_kind`)
    if name == "conv_transpose3d":
        var oc = _pos(o[0], "out_channels", 1)
        var kernel = _triple(o[1], "kernel_size", 1)
        var stride = _triple(o[2], "stride", 1)
        var padding = _triple(o[3], "padding", 0)
        var out_pad = _ct3_small(_triple(o[4], "output_padding", 0), "output_padding")
        var dilation = _ct3_small(_triple(o[7], "dilation", 1), "dilation")
        var groups = _pos(o[5], "groups", 1)
        if groups > 1023:
            raise Error("ValueError: groups must be at most 1023")
        if oc % groups != 0:
            raise Error("ValueError: groups must divide out_channels")
        for k in range(3):  # small-loop(3: depth, height, width)
            if ((out_pad >> (7 * k)) & 127) >= ((stride >> (10 * k)) & 1023):
                raise Error("ValueError: output_padding must be smaller than stride")
        return _rec(SEQ_CONV_TRANSPOSE3D, oc, kernel, 0.0,
                    [oc, kernel, stride, padding, out_pad | (_bool_word(o[6]) << 21), dilation | (groups << 21)])
    # TOMBSTONE: SEQUENTIAL_UPSAMPLE3D (removed API: folded into upsample) deleted 2026-12-23 by lane w685; code
    # recoverable at lane/w677-nn-state-dict-init a70f804b23 (the upsample3d branch: mode 'nearest' or 'trilinear'
    # then `_up3`; `_upsample` runs `_up3` for a call that states three spatial axes).
    # Restore: experiments/removed/SEQUENTIAL_UPSAMPLE3D.patch (OWED: docs/TOMBSTONES.md).
    if name == "batch_norm3d":
        return _bn(o, 3)
    if name == "instance_norm3d":
        return _in(o, 3)
    if name == "flip":
        var mask = _flip_mask(o[0])
        return _rec(SEQ_FLIP, mask, 0, 0.0, [mask, 0, 0, 0, 0, 0])
    if name == "afno2d":
        return _afno(o)
    if name == "hardtanh" or name == "threshold":
        var hard = name == "hardtanh"
        var first = Float32(_float(o[0]))
        var second = Float32(_float(o[1]))
        var pair = String("min_val and max_val") if hard else String("threshold and value")
        if not isfinite(first) or not isfinite(second):
            raise Error("ValueError: " + pair + " must be finite numbers")
        if hard and not (second > first):
            raise Error("ValueError: max_val must be greater than min_val")
        var second_bits = Int(bitcast[DType.int32](second))
        return _rec(SEQ_HARDTANH if hard else SEQ_THRESHOLD, 1, second_bits, _float(o[0]),
                    [1, second_bits, 0, 0, 0, 0])
    if name == "celu" or name == "hardshrink" or name == "softshrink":
        var label = String("alpha") if name == "celu" else String("lambd")
        var value = Float32(_float(o[0]))
        if not isfinite(value):
            raise Error("ValueError: " + label + " must be a finite number")
        if name == "celu" and value == Float32(0):
            raise Error("ValueError: alpha must not be 0")
        if name == "softshrink" and value < Float32(0):
            raise Error("ValueError: lambd must be 0 or greater")
        var code = SEQ_CELU if name == "celu" else (SEQ_HARDSHRINK if name == "hardshrink" else SEQ_SOFTSHRINK)
        return _rec(code, 1, 0, _float(o[0]), [1, 0, 0, 0, 0, 0])
    if name == "softmin" or name == "glu" or name == "sparsemax":
        if not _is_int(o[0]):
            raise Error("ValueError: dim must be an integer axis")
        var axis_code = SEQ_SOFTMIN if name == "softmin" else (SEQ_GLU if name == "glu" else SEQ_SPARSEMAX)
        return _rec(axis_code, _int(o[0]), 1, 0.0, [_int(o[0]), 1, 0, 0, 0, 0])
    if name == "mamba2_block":
        var lim = o[0].copy()
        if not _seq_like(lim):
            raise Error("ValueError: dt_limit must be a (lo, hi) pair of floats")
        var items = _items(lim)
        if len(items.values) != 2:
            raise Error("ValueError: dt_limit must be a (lo, hi) pair of floats")
        var lo = Float32(items.values[0])
        var hi = Float32(items.values[1])
        if not isfinite(lo) or not (lo >= Float32(0)) or not (hi > lo):
            raise Error("ValueError: dt_limit must be (lo, hi) with 0 <= lo < hi (hi may be inf)")
        var hi_bits = Int(bitcast[DType.int32](hi))
        return _rec(SEQ_MAMBA2_BLOCK, 0, hi_bits, items.values[0], [0, hi_bits, 0, 0, 0, 0])
    if name == "transformer_block":
        return _transformer_block(o)
    if name == "moe":
        var inter = _pos(o[0], "intermediate_size", 1)
        var experts = _pos(o[1], "num_experts", 1)
        var top_k = _pos(o[2], "top_k", 1)
        if top_k > experts:
            raise Error("ValueError: top_k must be between 1 and num_experts")
        if o[3].kind != SCHEMA_VALUE_BOOL:
            raise Error("ValueError: norm_topk_prob must be True or False")
        var act = moe_act_code(o[4].text) if o[4].kind == SCHEMA_VALUE_TEXT else -1
        if act < 0:
            raise Error("ValueError: moe: hidden_act must be 'silu', 'swish', 'gelu', 'gelu_pytorch_tanh', 'relu', "
                + "'relu6', 'leaky_relu', 'sigmoid', 'tanh', 'mish', 'linear', 'quick_gelu', 'gelu_10', 'laplace' or "
                + "'relu2'" + MOE_PRELU_WORDS)
        return _rec(SEQ_MOE, inter, experts, 0.0, [inter, experts, top_k, _bool_word(o[3]) + 2 * act, 0, 0])
    if name == "gcn_conv":
        var oc = _pos(o[0], "out_channels", 1)
        var flags = List[Int]()
        for k in range(1, 5):  # small-loop(4 flags)
            if k == 2 and o[k].kind == SCHEMA_VALUE_NONE:
                flags.append(GCN_LOOPS_UNSAID)
                continue
            if o[k].kind != SCHEMA_VALUE_BOOL:
                raise Error("TypeError: gcn_conv's flags must be True or False")
            flags.append(_bool_word(o[k]))
        flags[1] = 1 if gcn_adds_loops(flags[1], flags[2] == 1) else 0
        return _rec(SEQ_GCN_CONV, oc, flags[3], 0.0, [oc, flags[3], flags[0], flags[1], flags[2], 0])
    if name == "sage_conv":
        var oc = _pos(o[0], "out_channels", 1)
        if o[1].kind != SCHEMA_VALUE_BOOL:
            raise Error("TypeError: bias must be True or False")
        var bias = _bool_word(o[1])
        return _rec(SEQ_SAGE_CONV, oc, bias, 0.0, [oc, bias, 0, 0, 0, 0])
    if name == "gat_conv":
        var oc = _pos(o[0], "out_channels", 1)
        var heads = _pos(o[1], "heads", 1)
        if o[2].kind != SCHEMA_VALUE_BOOL or o[4].kind != SCHEMA_VALUE_BOOL or o[5].kind != SCHEMA_VALUE_BOOL:
            raise Error("TypeError: gat_conv's concat, add_self_loops and bias must be True or False")
        var slope = _float(o[3])
        if not isfinite(slope) or slope < 0.0:
            raise Error("ValueError: negative_slope must be a finite number, 0 or greater")
        return _rec(SEQ_GAT_CONV, oc, heads, slope,
                    [oc, heads, _bool_word(o[2]), _bool_word(o[5]), _bool_word(o[4]), 0])
    if name == "gin_conv":
        var hidden = _pos(o[0], "hidden_channels", 1)
        var oc = _pos(o[1], "out_channels", 1)
        var eps = _float(o[2])
        if not isfinite(eps):
            raise Error("ValueError: eps must be a finite number")
        return _rec(SEQ_GIN_CONV, hidden, oc, Float64(Float32(1.0 + eps)), [hidden, oc, 0, 0, 0, 0])
    if name == "spectral_conv1d":
        var oc = _pos(o[0], "out_channels", 1)
        var modes = _pos(o[1], "modes", 1)
        return _rec(SEQ_SPECTRAL_CONV1D, oc, modes, 0.0, [oc, modes, 0, 0, 0, 0])
    if name == "spectral_conv2d" or name == "spectral_conv3d":
        var oc = _pos(o[0], "out_channels", 1)
        var m1 = _pos(o[1], "modes1", 1)
        var m2 = _pos(o[2], "modes2", 1)
        if name == "spectral_conv2d":
            return _rec(SEQ_SPECTRAL_CONV2D, oc, m1, 0.0, [oc, m1, m2, 0, 0, 0])
        return _rec(SEQ_SPECTRAL_CONV3D, oc, m1, 0.0, [oc, m1, m2, _pos(o[3], "modes3", 1), 0, 0])
    if name == "quadratic_program":
        var rows = _pos(o[0], "n_ineq", 1)
        var equations = _pos(o[1], "n_eq", 0)
        if not _gt(o[2], 0.0) or not isfinite(Float32(_num(o[2]))) or Float32(_num(o[2])) == Float32(0):
            raise Error("ValueError: regularization must be a finite number above 0")
        return _rec(SEQ_QUADRATIC_PROGRAM, rows, equations, _num(o[2]), [rows, equations, 0, 0, 0, 0])
    if name == "equilibrium":
        var steps = _pos(o[0], "max_iter", 1)
        # (the residual is a 64-bit number near 1: below 1e-14 no solve could settle)
        if not _gt(o[1], 0.0) or not isfinite(Float32(_num(o[1]))) or _num(o[1]) < 1e-14:
            raise Error("ValueError: tol must be a finite number of 1e-14 or more")
        return _rec(SEQ_EQUILIBRIUM, steps, 0, _num(o[1]), [steps, 0, 0, 0, 0, 0])
    # a layer without arguments called with some (the door's last `_added_kind` branch)
    if seq_bare_code(name) >= 0:
        raise Error("TypeError: " + name + " takes no arguments")
    raise Error("ValueError: kind must name a supported Sequential layer")


def seq_bare_code(name: String) -> Int:
    """The code of a layer method that takes no arguments (relu .. global_max_pool), -1 for any other name."""
    if name == "relu":
        return SEQ_RELU
    if name == "sigmoid":
        return SEQ_SIGMOID
    if name == "tanh":
        return SEQ_TANH
    if name == "softmax":
        return SEQ_SOFTMAX
    if name == "flatten":
        return SEQ_FLATTEN
    if name == "silu":
        return SEQ_SILU
    if name == "softplus":
        return SEQ_SOFTPLUS
    if name == "identity":
        return SEQ_IDENTITY
    if name == "mish":
        return SEQ_MISH
    if name == "hardswish":
        return SEQ_HARDSWISH
    if name == "hardsigmoid":
        return SEQ_HARDSIGMOID
    if name == "relu6":
        return SEQ_RELU6
    if name == "selu":
        return SEQ_SELU
    if name == "softsign":
        return SEQ_SOFTSIGN
    if name == "tanhshrink":
        return SEQ_TANHSHRINK
    if name == "logsigmoid":
        return SEQ_LOGSIGMOID
    if name == "mamba1_block":
        return SEQ_MAMBA1_BLOCK
    if name == "mamba3_block":
        return SEQ_MAMBA3_BLOCK
    if name == "global_max_pool":
        return SEQ_GLOBAL_MAX_POOL
    return -1


# ---------------------------------------------------------------------------------------------------------------
# THE DEFAULTS TABLE (lane nn-gaps, 2026-12-09; checks-c PRODUCT GAPS 1-3): every Sequential layer kind that takes
# arguments, its parameters in Python's order and each one's default (or REQUIRED), the old package's `_arguments`
# tables (e8b04101e1^ bindings/sequential_description_pack.mojo `_sequential_add_named` :374-911, `_added_kind`
# :915-1190, `_nn_attention_layer` :1733, `_nn_attention_container` :1812; the names and defaults are those of
# core/schema/nn_sequential.json's layer methods, which take the same parameters). `Sequential.add('<name>')` with a
# name alone reads it (`seq_add_named_words`), as the old `add(kind)` did with no further arguments:
#   - a kind of 0.9.0 (`late` False): the defaults go through the kind's own admission (`seq_layer_words`, the body of
#     its method), so `add('leaky_relu')` is `leaky_relu()`; a kind with a required parameter is refused in the old
#     words "TypeError: <kind> is missing <parameter>" (`_arguments`' last loop: the first required name);
#   - a kind added after 0.9.0 (`late` True): with every parameter defaulted, the same as above (hardtanh, celu,
#     hardshrink, softshrink, softmin, glu: PyTorch's defaults; sparsemax: the last axis; mamba2_block: dt_limit
#     (0, inf)); with a required one, the old zero-word record ("a bare add of one is appended with zero words and
#     refused when the description is parsed", the door :897-903): `add('threshold')` is accepted here and refused when
#     the model is built in the old words "threshold and value are required" (autograd/nn_extra.mojo `nn_extra_shape`).
# Once per added layer (the model build), never inside a fit's loop.


struct SeqKindDefaults(Movable):
    """One row of the defaults table: the kind's record code (-1: no Sequential layer of that name; 0: a container,
    whose layers its own method adds), whether it was added after 0.9.0, its parameter names and default values in
    Python's order, and how many leading parameters are required (their slot holds None)."""
    var code: Int
    var late: Bool
    var names: List[String]
    var defaults: List[SchemaValue]
    var required: Int

    def __init__(out self, code: Int, late: Bool):
        self.code = code
        self.late = late
        self.names = List[String]()
        self.defaults = List[SchemaValue]()
        self.required = 0

    def req(mut self, var name: String):
        """A required parameter (no default)."""
        self.names.append(name^)
        self.defaults.append(_v_none())
        self.required += 1

    def opt(mut self, var name: String, var value: SchemaValue):
        """A parameter and its default."""
        self.names.append(name^)
        self.defaults.append(value^)


def _v_none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _v_int(x: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(x), Int64(x), String(""))


def _v_float(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _v_bool(x: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, Float64(1.0) if x else Float64(0.0), String(""))


def _v_text(var x: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, x^)


def _v_pair(lo: Float64, hi: Float64) -> SchemaValue:
    """A tuple of two floats (a NUMBERS value: Python's (0.0, float('inf')))."""
    var items: List[Float64] = [lo, hi]
    return SchemaValue(items^)


def _row_conv(code: Int, late: Bool) -> SeqKindDefaults:
    """conv1d / conv2d / conv3d (out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode: PyTorch's
    LazyConv order, lane w640)."""
    var t = SeqKindDefaults(code, late)
    t.req("out_channels")
    t.req("kernel_size")
    t.opt("stride", _v_int(1))
    t.opt("padding", _v_int(0))
    t.opt("dilation", _v_int(1))
    t.opt("groups", _v_int(1))
    t.opt("bias", _v_bool(True))
    t.opt("padding_mode", _v_text("zeros"))
    return t^


def _row_conv_transpose(code: Int, late: Bool) -> SeqKindDefaults:
    """conv_transpose1d / 2d / 3d (out_channels, kernel_size, stride, padding, output_padding, groups, bias,
    dilation)."""
    var t = SeqKindDefaults(code, late)
    t.req("out_channels")
    t.req("kernel_size")
    t.opt("stride", _v_int(1))
    t.opt("padding", _v_int(0))
    t.opt("output_padding", _v_int(0))
    t.opt("groups", _v_int(1))
    t.opt("bias", _v_bool(True))
    t.opt("dilation", _v_int(1))
    return t^


def _row_norm(code: Int, late: Bool, batch: Bool) -> SeqKindDefaults:
    """batch_norm1d / 2d / 3d (affine and track_running_stats True) and instance_norm1d / 2d / 3d (both False)."""
    var t = SeqKindDefaults(code, late)
    t.req("num_features")
    t.opt("eps", _v_float(1e-5))
    t.opt("momentum", _v_float(0.1))
    t.opt("affine", _v_bool(batch))
    t.opt("track_running_stats", _v_bool(batch))
    return t^


def _row_recurrent(name: String) -> SeqKindDefaults:
    """PyTorch's nn.LSTM / GRU / RNN order without input_size (lane w640b; was hidden_size, num_layers,
    bidirectional, dropout, output[, proj_size]): (hidden_size, num_layers, [rnn: nonlinearity,] bias, batch_first,
    dropout, bidirectional, [lstm: proj_size,] output); `output` Mojolearn's, last."""
    var t = SeqKindDefaults(SEQ_RECURRENT, False)
    t.req("hidden_size")
    t.opt("num_layers", _v_int(1))
    if name == "rnn":
        t.opt("nonlinearity", _v_text("tanh"))
    t.opt("bias", _v_bool(True))
    t.opt("batch_first", _v_bool(False))
    t.opt("dropout", _v_float(0.0))
    t.opt("bidirectional", _v_bool(False))
    if name == "lstm" or name == "projected_lstm":
        t.opt("proj_size", _v_int(0))
    t.opt("output", _v_text("sequence"))
    return t^


def _row_upsample(code: Int, late: Bool) -> SeqKindDefaults:
    """upsample (size, scale_factor, mode, align_corners; lane w685: upsample3d's row went with its name)."""
    var t = SeqKindDefaults(code, late)
    t.opt("size", _v_none())
    t.opt("scale_factor", _v_none())
    t.opt("mode", _v_text("nearest"))
    t.opt("align_corners", _v_none())
    return t^


def _row_one(code: Int, late: Bool, var name: String, var value: SchemaValue) -> SeqKindDefaults:
    """A kind of one parameter with a default."""
    var t = SeqKindDefaults(code, late)
    t.opt(name^, value^)
    return t^


def _row_required(code: Int, late: Bool, var first: String) -> SeqKindDefaults:
    """A kind whose first parameter is required (the rest are read only once it is given)."""
    var t = SeqKindDefaults(code, late)
    t.req(first^)
    return t^


def seq_kind_defaults(name: String) -> SeqKindDefaults:
    """THE DEFAULTS TABLE's row of kind `name` (lower case; section note); code -1 for a name that is no Sequential
    layer and for the layers that take no arguments (`seq_bare_code` answers those)."""
    # ---- the kinds of 0.9.0 (the door's `_sequential_add_named` branches, in its order)
    if name == "linear":
        var t = SeqKindDefaults(SEQ_LINEAR, False)
        t.req("out_features")  # lane w640 (S4): PyTorch's name (was units)
        t.opt("bias", _v_bool(True))
        return t^
    if name == "layer_norm":
        return _row_one(SEQ_LAYER_NORM, False, "eps", _v_float(1e-5))
    if name == "dropout":
        return _row_one(SEQ_DROPOUT, False, "p", _v_float(0.5))  # lane w640 (S4): PyTorch's default p=0.5
    if name == "residual":
        return _row_one(SEQ_RESIDUAL, False, "source", _v_int(-1))
    if name == "reshape":
        return _row_required(SEQ_RESHAPE, False, "shape")
    if name == "permute":
        return _row_required(SEQ_PERMUTE, False, "axes")
    if name == "conv2d":
        return _row_conv(SEQ_CONV2D, False)
    if name == "conv1d":
        return _row_conv(SEQ_CONV1D, False)
    if name == "max_pool2d" or name == "avg_pool2d":
        var t = SeqKindDefaults(SEQ_MAX_POOL2D if name == "max_pool2d" else SEQ_AVG_POOL2D, False)
        t.req("kernel_size")
        t.opt("stride", _v_none())
        return t^
    if name == "max_pool1d" or name == "avg_pool1d":
        var t = SeqKindDefaults(SEQ_MAX_POOL1D if name == "max_pool1d" else SEQ_AVG_POOL1D, False)
        t.req("kernel_size")
        t.opt("stride", _v_none())
        t.opt("padding", _v_int(0))
        return t^
    if name == "adaptive_avg_pool1d":
        return _row_one(SEQ_ADAPTIVE_AVG_POOL1D, False, "output_size", _v_int(1))
    if name == "branch":
        return _row_one(SEQ_BRANCH, False, "source", _v_int(-1))
    if name == "concat":
        var t = SeqKindDefaults(SEQ_CONCAT, False)
        t.req("sources")
        t.opt("axis", _v_int(0))
        return t^
    if name == "residual_block":
        var t = SeqKindDefaults(0, False)
        t.req("body")
        t.opt("shortcut", _v_none())
        return t^
    if name == "parallel":
        return SeqKindDefaults(0, False)  # its branches are positional (refused bare: `seq_add_named_words`)
    if name == "gelu":
        return _row_one(SEQ_GELU, False, "approximate", _v_text("none"))
    if name == "rms_norm":
        return _row_one(SEQ_RMS_NORM, False, "eps", _v_none())
    if name == "rotary":
        var t = SeqKindDefaults(SEQ_ROTARY, False)
        t.req("head_dim")
        t.opt("theta", _v_float(10000.0))
        return t^
    if name == "multiply":
        return _row_one(SEQ_MULTIPLY, False, "source", _v_int(-1))
    if name == "narrow":
        var t = SeqKindDefaults(SEQ_NARROW, False)
        t.req("axis")
        t.req("start")
        t.req("length")
        return t^
    if name == "embedding":
        var t = SeqKindDefaults(SEQ_EMBEDDING, False)
        t.req("num_embeddings")
        t.req("embedding_dim")
        return t^
    if name == "attention":
        var t = SeqKindDefaults(SEQ_ATTENTION, False)
        t.req("heads")
        t.opt("kv_heads", _v_none())
        t.opt("rotary", _v_bool(True))
        t.opt("theta", _v_float(10000.0))
        t.opt("window", _v_int(0))
        t.opt("causal", _v_bool(True))
        return t^
    if name == "gated":
        var t = SeqKindDefaults(0, False)
        t.req("gate")
        t.req("up")
        return t^
    if name == "selective_scan":
        return _row_one(SEQ_SELECTIVE_SCAN, False, "d_state", _v_int(16))
    if name == "ssd_scan":
        return _row_required(SEQ_SSD_SCAN, False, "heads")
    if name == "trapezoid_scan":
        var t = SeqKindDefaults(SEQ_TRAPEZOID_SCAN, False)
        t.req("heads")
        t.req("d_state")
        return t^
    if name == "lm_head":
        # (no required slot: vocab None with tie None is refused by the kind's own check, "lm_head is missing vocab")
        var t = SeqKindDefaults(SEQ_LM_HEAD, False)
        t.opt("vocab", _v_none())
        t.opt("tie", _v_none())
        return t^
    if name == "rnn" or name == "gru" or name == "lstm" or name == "projected_lstm":
        return _row_recurrent(name)
    if name == "batch_norm1d" or name == "batch_norm2d":
        return _row_norm(SEQ_BATCH_NORM, False, True)
    if name == "leaky_relu":
        return _row_one(SEQ_LEAKY_RELU, False, "negative_slope", _v_float(0.01))
    if name == "elu":
        return _row_one(SEQ_ELU, False, "alpha", _v_float(1.0))
    if name == "prelu":
        var t = SeqKindDefaults(SEQ_PRELU, False)
        t.opt("num_parameters", _v_int(1))
        t.opt("init", _v_float(0.25))
        return t^
    if name == "conv3d":
        return _row_conv(SEQ_CONV3D, False)
    if name == "max_pool3d":
        var t = SeqKindDefaults(SEQ_MAX_POOL3D, False)
        t.req("kernel_size")
        t.opt("stride", _v_none())
        t.opt("padding", _v_int(0))
        t.opt("dilation", _v_int(1))
        t.opt("return_indices", _v_bool(False))
        t.opt("ceil_mode", _v_bool(False))
        return t^
    if name == "avg_pool3d":
        var t = SeqKindDefaults(SEQ_AVG_POOL3D, False)
        t.req("kernel_size")
        t.opt("stride", _v_none())
        t.opt("padding", _v_int(0))
        t.opt("ceil_mode", _v_bool(False))
        t.opt("count_include_pad", _v_bool(True))
        t.opt("divisor_override", _v_none())
        return t^
    if name == "adaptive_avg_pool3d":
        return _row_required(SEQ_ADAPTIVE_AVG_POOL3D, False, "output_size")
    if name == "multihead_attention":
        var t = SeqKindDefaults(SEQ_MHA, False)
        t.req("embed_dim")
        t.req("num_heads")
        t.opt("dropout", _v_float(0.0))
        t.opt("bias", _v_bool(True))
        t.opt("add_bias_kv", _v_bool(False))
        t.opt("add_zero_attn", _v_bool(False))
        t.opt("kdim", _v_none())
        t.opt("vdim", _v_none())
        t.opt("batch_first", _v_bool(False))  # lane w640b: PyTorch's default (was True, False refused)
        t.opt("source", _v_none())
        t.opt("is_causal", _v_bool(False))
        t.opt("attn_mask", _v_none())
        t.opt("key_padding_mask", _v_bool(False))
        return t^
    if name == "positional_encoding":
        var t = SeqKindDefaults(SEQ_POS_ENC, False)
        t.req("d_model")
        t.opt("dropout", _v_float(0.1))
        t.opt("max_len", _v_int(5000))
        return t^
    if name == "transformer_encoder_layer" or name == "transformer_decoder_layer":
        var decoder = name == "transformer_decoder_layer"
        var t = SeqKindDefaults(0, False)
        t.req("d_model")
        t.req("nhead")
        t.opt("dim_feedforward", _v_int(2048))
        t.opt("dropout", _v_float(0.1))
        t.opt("activation", _v_text("relu"))
        t.opt("layer_norm_eps", _v_float(1e-5))
        t.opt("batch_first", _v_bool(False))  # lane w640b: PyTorch's default
        t.opt("norm_first", _v_bool(False))
        t.opt("bias", _v_bool(True))
        if decoder:
            t.opt("memory", _v_none())
            t.opt("tgt_is_causal", _v_bool(False))
            t.opt("tgt_key_padding_mask", _v_bool(False))
            t.opt("memory_key_padding_mask", _v_bool(False))
        else:
            t.opt("is_causal", _v_bool(False))
            t.opt("key_padding_mask", _v_bool(False))
        return t^
    if name == "transformer_encoder" or name == "transformer_decoder":
        var t = SeqKindDefaults(0, False)
        t.req(String("decoder_layer") if name == "transformer_decoder" else String("encoder_layer"))
        t.req("num_layers")
        if name == "transformer_decoder":
            t.req("memory")
        t.opt("norm", _v_none())
        return t^
    if name == "conv_transpose1d":
        return _row_conv_transpose(SEQ_CONV_TRANSPOSE1D, False)
    if name == "conv_transpose2d":
        return _row_conv_transpose(SEQ_CONV_TRANSPOSE2D, False)
    if name == "adaptive_avg_pool2d":
        return _row_required(SEQ_ADAPTIVE_AVG_POOL2D, False, "output_size")
    if name == "adaptive_max_pool2d":
        return _row_required(SEQ_ADAPTIVE_MAX_POOL2D, False, "output_size")
    if name == "adaptive_max_pool1d":
        return _row_required(SEQ_ADAPTIVE_MAX_POOL1D, False, "output_size")
    if name == "constant_pad1d" or name == "constant_pad2d":
        var t = SeqKindDefaults(SEQ_CONSTANT_PAD, False)
        t.req("padding")
        t.req("value")
        return t^
    if name == "zero_pad1d" or name == "zero_pad2d":
        return _row_required(SEQ_CONSTANT_PAD, False, "padding")
    if name == "reflection_pad1d" or name == "reflection_pad2d":
        return _row_required(SEQ_REFLECTION_PAD, False, "padding")
    if name == "replication_pad1d" or name == "replication_pad2d":
        return _row_required(SEQ_REPLICATION_PAD, False, "padding")
    if name == "upsample":
        return _row_upsample(SEQ_UPSAMPLE, False)
    if name == "pixel_shuffle":
        return _row_required(SEQ_PIXEL_SHUFFLE, False, "upscale_factor")
    if name == "pixel_unshuffle":
        return _row_required(SEQ_PIXEL_SHUFFLE, False, "downscale_factor")
    if name == "group_norm":
        var t = SeqKindDefaults(SEQ_GROUP_NORM, False)
        t.req("num_groups")
        t.req("num_channels")
        t.opt("eps", _v_float(1e-5))
        t.opt("affine", _v_bool(True))
        return t^
    if name == "instance_norm1d" or name == "instance_norm2d":
        return _row_norm(SEQ_INSTANCE_NORM, False, False)
    if name == "log_softmax":
        return _row_one(SEQ_LOG_SOFTMAX, False, "dim", _v_int(-1))
    # ---- the kinds added after 0.9.0 (the door's `_added_kind`)
    if name == "conv_transpose3d":
        return _row_conv_transpose(SEQ_CONV_TRANSPOSE3D, True)
    # TOMBSTONE: SEQUENTIAL_UPSAMPLE3D (removed API) deleted 2026-12-23 by lane w685; code recoverable at
    # lane/w677-nn-state-dict-init a70f804b23 (append('upsample3d')'s defaults row; append('upsample') stays).
    # Restore: experiments/removed/SEQUENTIAL_UPSAMPLE3D.patch (OWED: docs/TOMBSTONES.md).
    if name == "batch_norm3d":
        return _row_norm(SEQ_BATCH_NORM, True, True)
    if name == "instance_norm3d":
        return _row_norm(SEQ_INSTANCE_NORM, True, False)
    if name == "flip":
        return _row_required(SEQ_FLIP, True, "dims")
    if name == "afno2d":
        var t = SeqKindDefaults(SEQ_AFNO2D, True)
        t.req("hidden_size")
        t.opt("num_blocks", _v_int(8))
        t.opt("sparsity_threshold", _v_float(0.01))
        t.opt("hard_thresholding_fraction", _v_int(1))
        t.opt("hidden_size_factor", _v_int(1))
        return t^
    if name == "hardtanh":
        var t = SeqKindDefaults(SEQ_HARDTANH, True)
        t.opt("min_val", _v_float(-1.0))
        t.opt("max_val", _v_float(1.0))
        return t^
    if name == "threshold":
        var t = SeqKindDefaults(SEQ_THRESHOLD, True)
        t.req("threshold")
        t.req("value")
        return t^
    if name == "celu":
        return _row_one(SEQ_CELU, True, "alpha", _v_float(1.0))
    if name == "hardshrink":
        return _row_one(SEQ_HARDSHRINK, True, "lambd", _v_float(0.5))
    if name == "softshrink":
        return _row_one(SEQ_SOFTSHRINK, True, "lambd", _v_float(0.5))
    if name == "softmin":
        return _row_one(SEQ_SOFTMIN, True, "dim", _v_int(-1))
    if name == "glu":
        return _row_one(SEQ_GLU, True, "dim", _v_int(-1))
    if name == "sparsemax":
        var t = SeqKindDefaults(SEQ_SPARSEMAX, True)
        t.opt("dim", _v_int(-1))
        t.opt("k", _v_none())  # entmax's: how many scores it sorts first, which no answer depends on
        return t^
    if name == "mamba2_block":
        return _row_one(SEQ_MAMBA2_BLOCK, True, "dt_limit", _v_pair(0.0, inf[DType.float64]()))
    if name == "transformer_block":
        var t = SeqKindDefaults(SEQ_TRANSFORMER_BLOCK, True)
        t.req("n_heads")
        t.req("intermediate_size")
        t.opt("n_kv_heads", _v_none())
        t.opt("window", _v_int(0))
        t.opt("rope_theta", _v_float(10000.0))
        t.opt("rope_dim", _v_none())
        t.opt("rope_scaling", _v_none())
        t.opt("qkv_bias", _v_bool(False))
        t.opt("o_bias", _v_bool(False))
        t.opt("norm", _v_text("rmsnorm"))
        t.opt("norm_eps", _v_float(1e-6))
        t.opt("norm_bias", _v_bool(False))
        t.opt("mlp", _v_text("swiglu"))
        t.opt("mlp_bias", _v_bool(False))
        t.opt("qk_norm", _v_bool(False))
        t.opt("attn_softcap", _v_none())
        return t^
    if name == "moe":
        var t = SeqKindDefaults(SEQ_MOE, True)
        t.req("intermediate_size")
        t.opt("num_experts", _v_int(8))
        t.opt("top_k", _v_int(2))
        t.opt("norm_topk_prob", _v_bool(True))
        t.opt("hidden_act", _v_text("silu"))
        return t^
    if name == "gcn_conv":
        var t = SeqKindDefaults(SEQ_GCN_CONV, True)
        t.req("out_channels")
        t.opt("improved", _v_bool(False))
        t.opt("add_self_loops", _v_none())
        t.opt("normalize", _v_bool(True))
        t.opt("bias", _v_bool(True))
        return t^
    if name == "sage_conv":
        var t = SeqKindDefaults(SEQ_SAGE_CONV, True)
        t.req("out_channels")
        t.opt("bias", _v_bool(True))
        return t^
    if name == "gat_conv":
        var t = SeqKindDefaults(SEQ_GAT_CONV, True)
        t.req("out_channels")
        t.opt("heads", _v_int(1))
        t.opt("concat", _v_bool(True))
        t.opt("negative_slope", _v_float(0.2))
        t.opt("add_self_loops", _v_bool(True))
        t.opt("bias", _v_bool(True))
        return t^
    if name == "gin_conv":
        var t = SeqKindDefaults(SEQ_GIN_CONV, True)
        t.req("hidden_channels")
        t.req("out_channels")
        t.opt("eps", _v_float(0.0))
        return t^
    if name == "spectral_conv1d":
        var t = SeqKindDefaults(SEQ_SPECTRAL_CONV1D, True)
        t.req("out_channels")
        t.req("modes")
        return t^
    if name == "spectral_conv2d" or name == "spectral_conv3d":
        var t = SeqKindDefaults(SEQ_SPECTRAL_CONV2D if name == "spectral_conv2d" else SEQ_SPECTRAL_CONV3D, True)
        t.req("out_channels")
        t.req("modes1")
        t.req("modes2")
        if name == "spectral_conv3d":
            t.req("modes3")
        return t^
    if name == "quadratic_program":
        var t = SeqKindDefaults(SEQ_QUADRATIC_PROGRAM, True)
        t.req("n_ineq")
        t.opt("n_eq", _v_int(0))
        t.opt("regularization", _v_float(1e-4))
        return t^
    if name == "equilibrium":
        var t = SeqKindDefaults(SEQ_EQUILIBRIUM, True)
        t.opt("max_iter", _v_int(50))
        t.opt("tol", _v_float(1e-8))
        return t^
    return SeqKindDefaults(-1, False)


def seq_add_named_words(name: String) raises -> List[Float64]:
    """`Sequential.add('<name>')` with the name alone (the old `add(kind)` with no further arguments; the defaults
    table's note): a layer without arguments its record; a kind with arguments its defaults through its own admission,
    or the old refusal of a missing required argument, or (a kind added after 0.9.0 with a required argument) the old
    zero-word record its build refuses; any other name "kind must name a supported Sequential layer". Once per added
    layer."""
    var bare = seq_bare_code(name)
    if bare >= 0:
        return _rec(bare, 0, 0, 0.0, List[Int](length=6, fill=0))
    var row = seq_kind_defaults(name)
    if row.code < 0:
        raise Error("ValueError: kind must name a supported Sequential layer")
    if name == "parallel":
        # the door's `_parallel` of no branches (:1347)
        raise Error("ValueError: parallel takes 1 to 6 branches")
    if row.required > 0:
        if row.late:
            return _rec(row.code, 0, 0, 0.0, List[Int](length=6, fill=0))
        raise Error("TypeError: " + name + " is missing " + row.names[0])
    return seq_layer_words(name, row.defaults)


def _attention_layer(name: String, o: List[SchemaValue]) raises -> List[Float64]:
    """multihead_attention / positional_encoding (the door's `_nn_attention_layer`, :1733)."""
    if name == "positional_encoding":
        var dm = _pos(o[0], "d_model", 2)
        if dm % 2 != 0:
            raise Error("ValueError: d_model must be even")
        var p = _dropout_p(o[1])
        var ml = _pos(o[2], "max_len", 1)
        if ml > 8192:
            raise Error("ValueError: max_len must be at most 8192")
        return _rec(SEQ_POS_ENC, ml, dm, p, [ml, dm, 0, 0, 0, 0])
    var embed = _pos(o[0], "embed_dim", 1)
    var heads = _pos(o[1], "num_heads", 1)
    if embed % heads != 0:
        raise Error("ValueError: embed_dim must be divisible by num_heads")
    var p = _dropout_p(o[2])
    var bias = _flag(o[3], "bias")
    # lane w1369: the keys added after the source's (autograd/nn_attention.mojo NN_MHA_EXTRA_*)
    var extra = (1 if _flag(o[4], "add_bias_kv") else 0) + (2 if _flag(o[5], "add_zero_attn") else 0)
    var kdim = 0 if o[6].kind == SCHEMA_VALUE_NONE else _pos(o[6], "kdim", 1)
    var vdim = 0 if o[7].kind == SCHEMA_VALUE_NONE else _pos(o[7], "vdim", 1)
    if kdim != 0 and vdim != 0 and kdim != vdim:
        raise Error("ValueError: kdim and vdim must be equal: the keys and values are read from one source")
    if kdim == 0:
        kdim = vdim
    _ = _flag(o[8], "batch_first")  # lane w640b: served both ways (the LAYOUT prefix of the return; was True only)
    var source = _source(o[9], SEQ_MHA_SELF, "source")
    if source == SEQ_MHA_SELF and kdim != 0 and kdim != embed:
        raise Error("ValueError: self-attention takes kdim = vdim = embed_dim; give source= to attend to another layer")
    var causal = _flag(o[10], "is_causal")
    if o[11].kind != SCHEMA_VALUE_NONE:
        if not (o[11].kind == SCHEMA_VALUE_TEXT and o[11].text == "causal"):
            raise Error("ValueError: attn_mask takes None or 'causal' (a mask tensor is not supported: a Sequential "
                + "layer holds no tensor arguments; use is_causal=True for the causal mask)")
        causal = True
    var kpm = _flag(o[12], "key_padding_mask")
    var flags = (1 if bias else 0) + (2 if causal else 0) + (4 if kpm else 0)
    return seq_layout_form(o[8], _rec(SEQ_MHA, heads, flags, p, [heads, flags, source, embed,
                                                                 0 if kdim == embed else kdim, extra]))


def _transformer_layer_words(name: String, o: List[SchemaValue]) raises -> List[Float64]:
    """transformer_encoder_layer / transformer_decoder_layer's admission (the door :1863-1891) into its form's words;
    the records are the member's (`seq_transformer_layer`: they read the model's last index)."""
    var decoder = name == "transformer_decoder_layer"
    var dm = _pos(o[0], "d_model", 1)
    var heads = _pos(o[1], "nhead", 1)
    if dm % heads != 0:
        raise Error("ValueError: d_model must be divisible by nhead")
    var dff = _pos(o[2], "dim_feedforward", 1)
    var p = _dropout_p(o[3])
    if o[4].kind != SCHEMA_VALUE_TEXT or (o[4].text != "relu" and o[4].text != "gelu"):
        raise Error("ValueError: activation must be 'relu' or 'gelu'")
    var gelu = o[4].text == "gelu"
    var eps = _nn_float(o[5], "layer_norm_eps")
    if not (eps > 0.0):
        raise Error("ValueError: layer_norm_eps must be positive")
    _ = _flag(o[6], "batch_first")  # lane w640b: served both ways (the LAYOUT prefix of the return; was True only)
    var norm_first = _flag(o[7], "norm_first")
    # lane w1369: bias=False leaves the bias out of the attentions (their flag's bit 0), the linears and the layer
    # norms (autograd/sequential_describe.mojo `_transformer_bare` reads it off self_flags)
    var with_bias = 1 if _flag(o[8], "bias") else 0
    var self_flags = with_bias + (2 if _flag(o[10 if decoder else 9], "tgt_is_causal" if decoder else "is_causal") else 0)
    self_flags += 4 if _flag(o[11 if decoder else 10], "tgt_key_padding_mask" if decoder else "key_padding_mask") else 0
    var memory = 0
    var cross_flags = 0
    if decoder:
        memory = _source(o[9], SEQ_MHA_MEMORY_UNSET, "memory")
        cross_flags = with_bias + (4 if _flag(o[12], "memory_key_padding_mask") else 0)
    var inner: List[Float64] = [Float64(SEQ_FORM_DECODER if decoder else SEQ_FORM_ENCODER), Float64(dm),
                                Float64(heads), Float64(dff), p, 1.0 if gelu else 0.0, eps,
                                1.0 if norm_first else 0.0, Float64(self_flags), Float64(memory), Float64(cross_flags)]
    return seq_layout_form(o[6], inner^)


def _transformer_block(o: List[SchemaValue]) raises -> List[Float64]:
    """transformer_block (the door :1029-1097)."""
    var heads = _pos(o[0], "n_heads", 1)
    var inter = _pos(o[1], "intermediate_size", 1)
    var kv = heads
    if o[2].kind != SCHEMA_VALUE_NONE:
        kv = _pos(o[2], "n_kv_heads", 1)
    if heads % kv != 0:
        raise Error("ValueError: n_heads must be a multiple of n_kv_heads")
    if not _is_int(o[3]) or _int(o[3]) < 0:
        raise Error("ValueError: window must be an integer >= 0")
    var window = _int(o[3])
    var theta = Float32(_float(o[4]))
    if not isfinite(theta) or not (theta > Float32(0)):
        raise Error("ValueError: rope_theta must be a finite positive number")
    var rope_dim = 0
    if o[5].kind != SCHEMA_VALUE_NONE:
        rope_dim = _pos(o[5], "rope_dim", 2)
        if rope_dim > 0xFFFF:
            raise Error("ValueError: rope_dim must be at most 65535")
    if o[6].kind != SCHEMA_VALUE_NONE:
        raise Error("ValueError: transformer_block does not take rope_scaling; mojolearn.TransformerBlock does")
    if o[15].kind != SCHEMA_VALUE_NONE:
        raise Error("ValueError: transformer_block does not take attn_softcap; mojolearn.TransformerBlock does")
    var flags = 0
    var bit_names: List[String] = ["qkv_bias", "o_bias", "norm_bias", "mlp_bias", "qk_norm"]
    var bit_slots: List[Int] = [7, 8, 11, 13, 14]
    for k in range(5):  # small-loop(5 boolean options): admission, no data
        ref v = o[bit_slots[k]]
        if v.kind != SCHEMA_VALUE_BOOL:
            raise Error("ValueError: " + bit_names[k] + " must be True or False")
        if v.number != 0.0:
            flags |= 1 << k
    var norm = o[9].text.copy() if o[9].kind == SCHEMA_VALUE_TEXT else String("")
    var nk_kind = 0 if norm == "rmsnorm" else (1 if norm == "layernorm" else (2 if norm == "rmsnorm_offset" else -1))
    if nk_kind < 0:
        raise Error("ValueError: norm must be 'rmsnorm', 'layernorm' or 'rmsnorm_offset'")
    var mlp = o[12].text.copy() if o[12].kind == SCHEMA_VALUE_TEXT else String("")
    var mk_kind = -1
    if mlp == "swiglu":
        mk_kind = 0
    elif mlp == "gelu":
        mk_kind = 1
    elif mlp == "gelu_tanh":
        mk_kind = 2
    elif mlp == "geglu":
        mk_kind = 3
    elif mlp == "geglu_tanh":
        mk_kind = 4
    if mk_kind < 0:
        raise Error("ValueError: mlp must be 'swiglu', 'gelu', 'gelu_tanh', 'geglu' or 'geglu_tanh'")
    var eps = Float32(_float(o[10]))
    if not isfinite(eps) or not (eps > Float32(0)):
        raise Error("ValueError: norm_eps must be a finite positive number")
    flags |= (nk_kind << 5) | (mk_kind << 7) | (rope_dim << 10)
    var eps_bits = Int(bitcast[DType.int32](eps))
    return _rec(SEQ_TRANSFORMER_BLOCK, heads, kv, _float(o[4]), [heads, kv, inter, window, flags, eps_bits])


# ---------------------------------------------------------------------------------------------------------------
# THE QUERIES (core/schema/nn_sequential.json "query" of each method: the C call's flags = query + 1). The layer
# methods are numbered in the order of the Python class (bindings/mojolearn/_x_sequence_model.py:317-2383); the
# containers (29 residual_block, 30 parallel, 83 gated, 88 transformer_encoder, 89 transformer_decoder) keep their
# numbers and are c_pending.
comptime SEQ_QUERY_LAYERS_END = 107  # the layer methods are queries 0 .. 106
comptime SEQ_QUERY_LAYERS = 107
comptime SEQ_QUERY_COMPILE = 108
comptime SEQ_QUERY_ADD = 109
comptime SEQ_QUERY_QUADRATIC_PROGRAM = 131  # the layer method added after the numbers behind 106 were taken
comptime SEQ_QUERY_EQUILIBRIUM = 132  # as above
comptime SEQ_QUERY_SPECTRAL_CONV2D = 133  # as above
comptime SEQ_QUERY_SPECTRAL_CONV3D = 134  # as above


def seq_query_bare_code(query: Int) -> Int:
    """The record code of a layer method that takes no arguments, by its query (its option words are empty: no
    parameter carries the hook), -1 for any other query."""
    if query == 1:
        return SEQ_RELU
    if query == 2:
        return SEQ_SIGMOID
    if query == 3:
        return SEQ_TANH
    if query == 4:
        return SEQ_SOFTMAX
    if query == 11:
        return SEQ_FLATTEN
    if query == 31:
        return SEQ_SILU
    if query == 33:
        return SEQ_SOFTPLUS
    if query == 34:
        return SEQ_IDENTITY
    if query == 38:
        return SEQ_MISH
    if query == 39:
        return SEQ_HARDSWISH
    if query == 40:
        return SEQ_HARDSIGMOID
    if query == 41:
        return SEQ_RELU6
    if query == 43:
        return SEQ_SELU
    if query == 45:
        return SEQ_SOFTSIGN
    if query == 46:
        return SEQ_TANHSHRINK
    if query == 47:
        return SEQ_LOGSIGMOID
    if query == 73:
        return SEQ_MAMBA1_BLOCK
    if query == 75:
        return SEQ_MAMBA3_BLOCK
    if query == 95:
        return SEQ_GLOBAL_MAX_POOL
    return -1


# ---------------------------------------------------------------------------------------------------------------
# Python's semantics, for the other Sequential admissions (autograd/sequential_compile_admit.mojo, the member)


def seq_py_float(v: SchemaValue) raises -> Float64:
    """Python's float() of a C value, with its errors."""
    return _float(v)


def seq_py_truthy(v: SchemaValue) -> Bool:
    """Python's bool() of a C value."""
    return _truthy(v)


def seq_py_is_int(v: SchemaValue) -> Bool:
    """The door's `_integer`: an exact int (a bool and a float are not)."""
    return _is_int(v)


def seq_py_int(v: SchemaValue) raises -> Int:
    """Python's int() of a C value, with its errors (a float truncates; a str parses as int() parses)."""
    if v.kind == SCHEMA_VALUE_INT:
        return Int(v.integer)
    if v.kind == SCHEMA_VALUE_BOOL:
        return 1 if v.number != 0.0 else 0
    if v.kind == SCHEMA_VALUE_FLOAT:
        var x = v.number
        if x != x:
            raise Error("ValueError: cannot convert float NaN to integer")
        if not isfinite(x):
            raise Error("OverflowError: cannot convert float infinity to integer")
        return Int(x)
    if v.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_int(v.text)
        if not parsed.ok:
            raise Error("ValueError: invalid literal for int() with base 10: " + schema_text_repr(v))
        return Int(parsed.integer)
    raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not '"
        + schema_text_type(v) + "'")


def seq_py_items(v: SchemaValue) raises -> List[Float64]:
    """Python's tuple(v)'s numbers (module note: a str's characters are not numbers here: refused by the caller's
    float() of each, as Python's)."""
    var items = _items(v)
    var values = List[Float64]()
    swap(values, items.values)  # swap, not a field move: the aggregate stays whole (AGENTS.md part 6)
    return values^


def sequential_shape_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """Sequential's `input_shape` (the door's `_shape(input_shape, "input_shape", infer=False)`,
    bindings/sequential_description_pack.mojo:41, read by `_sequential_construct`): None, or 1 to 6 positive
    integers. Packs NEW word 1 = the dimension count (0 for None) and the dimensions after NEW word 1 (words 2 ..).
    Once per construction."""
    try:
        ref v = finals[at]
        if v.kind == SCHEMA_VALUE_NONE:
            schema_word_put(words, 1, 0.0)
            return
        var items = _items(v)
        if len(items.values) < 1 or len(items.values) > 6:
            raise Error("ValueError: input_shape must list 1 to 6 dimensions")
        for k in range(len(items.values)):  # small-loop(at most six dimensions)
            if not items.ints[k] or Int(items.values[k]) < 1:
                raise Error("ValueError: input_shape must hold positive integers")
        schema_word_put(words, 1, Float64(len(items.values)))
        for k in range(len(items.values)):  # small-loop(at most six dimensions)
            schema_word_put(words, 2 + k, items.values[k])
    except error:
        if validate:
            raise error^


# ---------------------------------------------------------------------------------------------------------------
# THE LAYER SPECIFICATIONS (lane NN2a; docs/plans/C_LIBRARY_NN_SURFACE.md 4.3: Conv3d, ConvTranspose2d,
# ConvTranspose3d, Upsample, AFNO2D, family NN_LAYER kinds 17 .. 21, role "spec"; bindings/mojolearn/
# _x_sequence_layers.py, their door bindings/sequential_native_pack.mojo `_sequential_layer_spec` :107-153).
#
# THE SPECIFICATION'S WORDS (its NEW words, which Sequential.add reads through the handle):
#   [0] its kind (17 .. 21); [1] 1: in_channels given (every class but Upsample and AFNO2D); [2] in_channels;
#   [3] 1: the record is chosen by the input's rank when added (an Upsample of a scalar size: its 3-D kind on a
#   (channels, depth, height, width) input); [4 .. 14] the record's FORM words (SEQ_FORM_RECORD); [15 .. 25] the 3-D
#   kind's record words (zeros unless [3] is 1). A Conv3d whose padding_mode is not 'zeros' and that pads holds the
#   method's SEQ_FORM_PADDED_CONV from [4] on in the record's place.
# Every argument is admitted at the specification's construction by the method form's own body (`seq_layer_words`),
# as the door runs Sequential.add's body on a scratch model, so a refusal is the method's words.
comptime SEQ_SPEC_CONV3D = 17
comptime SEQ_SPEC_CONV_TRANSPOSE2D = 18
comptime SEQ_SPEC_CONV_TRANSPOSE3D = 19
comptime SEQ_SPEC_UPSAMPLE = 20
comptime SEQ_SPEC_AFNO2D = 21
comptime SEQ_SPEC_WORDS = 26
comptime SEQ_SPEC_RECORD = 4
comptime SEQ_SPEC_RECORD3 = 15
#: the Sequential.add form of a specification's words (sequence/sequential_member.mojo): [7, the 26 words]
comptime SEQ_FORM_SPEC = 7


def seq_spec_class(kind: Int) -> String:
    """The Python class of specification kind `kind` (its refusals name it)."""
    if kind == SEQ_SPEC_CONV3D:
        return "Conv3d"
    if kind == SEQ_SPEC_CONV_TRANSPOSE2D:
        return "ConvTranspose2d"
    if kind == SEQ_SPEC_CONV_TRANSPOSE3D:
        return "ConvTranspose3d"
    if kind == SEQ_SPEC_UPSAMPLE:
        return "Upsample"
    return "AFNO2D"


def seq_spec_method(kind: Int) -> String:
    """The Sequential method whose body admits specification kind `kind`."""
    if kind == SEQ_SPEC_CONV3D:
        return "conv3d"
    if kind == SEQ_SPEC_CONV_TRANSPOSE2D:
        return "conv_transpose2d"
    if kind == SEQ_SPEC_CONV_TRANSPOSE3D:
        return "conv_transpose3d"
    if kind == SEQ_SPEC_UPSAMPLE:
        return "upsample"
    return "afno2d"


# ---------------------------------------------------------------------------------------------------------------
# THE LAYER DECLARATIONS (lane w640, task S4 of docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md, option D): PyTorch-style
# layer objects (`nn.Linear(784, 128)`, `nn.ReLU()`, `nn.LazyConv2d(8, 3)`) for `Sequential(*layers)` and
# `Sequential.append`. ONE schema row per layer: the Sequential method row (core/schema/nn_sequential.json) carries a
# "declaration" entry, and tools/ops/gen_member_schema.py `declaration_estimators` makes the class from it (family
# NN_LAYER, role spec, kinds SEQ_DECL_FIRST ..): the method's parameters with the same names, defaults and order,
# behind an optional explicit input size (torch's in_features / in_channels / num_features, which the method and the
# Lazy class infer) and an optional `inplace` (accepted, the answer is the same). Its admission is THE METHOD'S OWN
# BODY (`seq_layer_words`, below the hook), so a declaration and a builder call make the same record.
#
# THE DECLARATION'S WORDS (26, as a specification's: Sequential.add / append and Sequential(*layers) read them through
# the handle, autograd/sequential_describe.mojo `seq_add_spec`): [0] its kind; [1] 1: an explicit input size given;
# [2] that size; [3] 0; [4 .. 21] the method's form words (`seq_layer_words`; a layer without arguments: zeros, its
# record taken from the query at add); [22] the method's query, [23] 1: the class has the explicit size parameter
# first, [24] how many of the class's last parameters the method does not take (`inplace`, or the PyTorch arguments
# refused unless they are PyTorch's default: the row's "refused" list), [25] the size's name and axis
# (SEQ_DECL_SIZE_*): words 22 .. 25 are the class's FIXED words (the generator writes them from the row), read here
# and at add. Nothing of it is read after the layer is appended: a fit runs the model's records, whichever form built them (Care: once per declaration).
# (lane w640b: the fixed words moved from 15 .. 18 to 22 .. 25, so a form of up to 18 words fits: a sequence layer's
# form behind its SEQ_FORM_LAYOUT prefix, a record's 11 words or a transformer layer's 11, plus two)
comptime SEQ_DECL_FIRST = 128
comptime SEQ_DECL_LAST = 1023
comptime SEQ_DECL_W_QUERY = 22
comptime SEQ_DECL_W_FIRST = 23
comptime SEQ_DECL_W_LAST = 24
comptime SEQ_DECL_W_SIZE = 25
#: the explicit size's name and the input axis it is checked on (word 25)
comptime SEQ_DECL_SIZE_NONE = 0
comptime SEQ_DECL_SIZE_IN_FEATURES = 1    # the last axis (Linear)
comptime SEQ_DECL_SIZE_IN_CHANNELS = 2    # the first sample axis (the convolutions)
comptime SEQ_DECL_SIZE_NUM_FEATURES = 3   # the first sample axis (the batch and instance norms)
comptime SEQ_DECL_SIZE_INPUT_SIZE = 4     # the last axis (the recurrent layers)
comptime SEQ_DECL_SIZE_NORMALIZED = 5     # the last axis (RMSNorm's normalized_shape, one integer)
#: the Sequential layer methods by query (core/schema/nn_sequential.json "query" 0 .. 106, THE QUERIES below); a
#: declaration names its method by query. tools/ops/gen_member_schema.py `declaration_names_problems` checks this text
#: against the schema's queries, so the two cannot drift. (Query 24, which lane w685 left without a method when
#: upsample3d was folded into upsample, is sparsemax's; quadratic_program's, 131, lies behind the other methods':
#: SEQ_QUERY_QUADRATIC_PROGRAM; equilibrium's, 132, likewise.)
comptime SEQ_LAYER_METHOD_NAMES = (
    "linear relu sigmoid tanh softmax log_softmax layer_norm dropout residual reshape permute flatten conv2d "
    + "max_pool2d avg_pool2d conv1d max_pool1d avg_pool1d adaptive_avg_pool1d conv3d max_pool3d avg_pool3d "
    + "adaptive_avg_pool3d conv_transpose3d sparsemax batch_norm3d instance_norm3d branch concat residual_block "
    + "parallel silu gelu softplus identity leaky_relu elu prelu mish hardswish hardsigmoid relu6 hardtanh selu celu "
    + "softsign tanhshrink logsigmoid hardshrink softshrink threshold softmin glu rms_norm rotary multiply narrow "
    + "embedding attention lstm gru rnn batch_norm1d batch_norm2d group_norm instance_norm1d instance_norm2d flip "
    + "afno2d selective_scan ssd_scan trapezoid_scan lm_head mamba1_block mamba2_block mamba3_block "
    + "transformer_block moe gcn_conv sage_conv gat_conv gin_conv spectral_conv1d gated multihead_attention "
    + "positional_encoding transformer_encoder_layer transformer_decoder_layer transformer_encoder "
    + "transformer_decoder conv_transpose1d conv_transpose2d adaptive_avg_pool2d adaptive_max_pool2d "
    + "adaptive_max_pool1d global_max_pool zero_pad1d zero_pad2d constant_pad1d constant_pad2d reflection_pad1d "
    + "reflection_pad2d replication_pad1d replication_pad2d upsample pixel_shuffle pixel_unshuffle"
)


@always_inline
def seq_is_decl_kind(kind: Int) -> Bool:
    """Whether `kind` is a layer declaration's (two compares)."""
    return kind >= SEQ_DECL_FIRST and kind <= SEQ_DECL_LAST


def seq_layer_method_of_query(query: Int) raises -> String:
    """The layer method of query `query` (SEQ_LAYER_METHOD_NAMES): one walk over the names, once per declaration
    made or added (never in a fit)."""
    if query == SEQ_QUERY_QUADRATIC_PROGRAM:
        return String("quadratic_program")
    if query == SEQ_QUERY_EQUILIBRIUM:
        return String("equilibrium")
    if query == SEQ_QUERY_SPECTRAL_CONV2D:
        return String("spectral_conv2d")
    if query == SEQ_QUERY_SPECTRAL_CONV3D:
        return String("spectral_conv3d")
    var names = String(SEQ_LAYER_METHOD_NAMES).split(" ")
    if query < 0 or query >= len(names):
        raise Error("RuntimeError: mojolearn core: no Sequential layer method of query " + String(query))
    return String(names[query])


def seq_layer_query_of_method(method: String) raises -> Int:
    """The query of layer method `method` (SEQ_LAYER_METHOD_NAMES; lane w640b, a standalone layer's declaration):
    one walk over the names, once per standalone layer given (never in a fit)."""
    var names = String(SEQ_LAYER_METHOD_NAMES).split(" ")
    for q in range(len(names)):  # small-loop(the layer method names, once per layer given)
        if String(names[q]) == method:
            return q
    raise Error("RuntimeError: mojolearn core: no Sequential layer method " + method)


def seq_decl_size_name(code: Int) -> String:
    """The explicit size parameter's name of size code `code` (word 18), for the refusals."""
    if code == SEQ_DECL_SIZE_IN_FEATURES:
        return "in_features"
    if code == SEQ_DECL_SIZE_IN_CHANNELS:
        return "in_channels"
    if code == SEQ_DECL_SIZE_NUM_FEATURES:
        return "num_features"
    if code == SEQ_DECL_SIZE_INPUT_SIZE:
        return "input_size"
    return "normalized_shape"


@always_inline
def seq_decl_size_last_axis(code: Int) -> Bool:
    """Whether size code `code` is checked against the input's last axis (else its first sample axis)."""
    return (code == SEQ_DECL_SIZE_IN_FEATURES or code == SEQ_DECL_SIZE_INPUT_SIZE
            or code == SEQ_DECL_SIZE_NORMALIZED)


def _fixed_word(e: SchemaEstimator, at: Int) -> Float64:
    """Fixed NEW word `at` of `e` (0.0 when the row fixes none there)."""
    for k in range(len(e.fixed_index)):  # small-loop(the class's few fixed words)
        if e.fixed_index[k] == at:
            return e.fixed_value[k]
    return 0.0


def seq_decl_words(e: SchemaEstimator, f: List[SchemaValue]) raises -> List[Float64]:
    """A layer declaration's words (above) from its parameters' final values in its signature order: the explicit
    size (when the class has one) checked as the method checks a count, the method's arguments admitted by the
    method's own body; the last parameters the method does not take (word 24) are read by the schema alone."""
    var w = List[Float64](length=SEQ_SPEC_WORDS, fill=0.0)
    w[0] = Float64(e.kind)
    var query = Int(_fixed_word(e, SEQ_DECL_W_QUERY))
    var first = Int(_fixed_word(e, SEQ_DECL_W_FIRST))
    var last = Int(_fixed_word(e, SEQ_DECL_W_LAST))
    var size = Int(_fixed_word(e, SEQ_DECL_W_SIZE))
    w[SEQ_DECL_W_QUERY] = Float64(query)
    w[SEQ_DECL_W_FIRST] = Float64(first)
    w[SEQ_DECL_W_LAST] = Float64(last)
    w[SEQ_DECL_W_SIZE] = Float64(size)
    if first + last > len(f):
        raise Error("RuntimeError: mojolearn core: " + e.name + " packs fewer values than its fixed words name")
    if first == 1 and f[0].kind != SCHEMA_VALUE_NONE:
        w[1] = 1.0
        w[2] = Float64(_pos(f[0], seq_decl_size_name(size), 1))
    var args = List[SchemaValue](capacity=len(f) - first - last)
    for k in range(first, len(f) - last):  # small-loop(the method's arguments)
        args.append(f[k].copy())
    var method = seq_layer_method_of_query(query)
    var record = seq_layer_words(method, args)
    if len(record) > SEQ_DECL_W_QUERY - SEQ_SPEC_RECORD:
        raise Error("RuntimeError: mojolearn core: " + e.name + "'s layer form is longer than a declaration holds")
    for k in range(len(record)):  # small-loop(one layer's form words)
        w[SEQ_SPEC_RECORD + k] = record[k]
    return w^


def sequential_decl_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """A layer declaration's admission and words (above), on its first parameter. Once per construction."""
    try:
        var w = seq_decl_words(e, finals)
        for k in range(len(w)):  # small-loop(the declaration's words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^


def seq_decl_form(w: List[Float64], at: Int) raises -> List[Float64]:
    """The form words a declaration's words (spec word k at w[at + k]) append: the method's form its construction
    admitted, or, for a layer without arguments (nothing was packed: no parameter carried the hook), the method's own
    words with no arguments (`seq_layer_words` of an empty list, the bare record)."""
    if w[at + SEQ_SPEC_RECORD] != 0.0:
        var form = List[Float64](capacity=SEQ_DECL_W_QUERY - SEQ_SPEC_RECORD)
        for k in range(SEQ_SPEC_RECORD, SEQ_DECL_W_QUERY):  # small-loop(one layer's form words)
            form.append(w[at + k])
        return form^
    return seq_layer_words(seq_layer_method_of_query(Int(w[at + SEQ_DECL_W_QUERY])), List[SchemaValue]())


def seq_spec_words(kind: Int, f: List[SchemaValue]) raises -> List[Float64]:
    """A specification's words (above) from its parameters' final values in its class's signature order (the
    door's `_sequential_layer_spec`, its checks in its order and words)."""
    var name = seq_spec_class(kind)
    var w = List[Float64](length=SEQ_SPEC_WORDS, fill=0.0)
    w[0] = Float64(kind)
    var supplied = List[SchemaValue]()
    var mode_arg = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("zeros"))
    var recompute = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var in_channels = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if kind == SEQ_SPEC_CONV3D:
        # Conv3d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode)
        in_channels = f[0].copy()
        for k in range(1, 9):  # small-loop(conv3d's eight arguments)
            supplied.append(f[k].copy())
        mode_arg = f[8].copy()
    elif kind == SEQ_SPEC_CONV_TRANSPOSE2D or kind == SEQ_SPEC_CONV_TRANSPOSE3D:
        # (in_channels, out_channels, kernel_size, stride, padding, output_padding, groups, bias, dilation,
        # padding_mode)
        in_channels = f[0].copy()
        for k in range(1, 9):  # small-loop(the transposed convolution's eight arguments)
            supplied.append(f[k].copy())
        mode_arg = f[9].copy()
    elif kind == SEQ_SPEC_UPSAMPLE:
        # (size, scale_factor, mode, align_corners, recompute_scale_factor)
        for k in range(4):  # small-loop(upsample's four arguments)
            supplied.append(f[k].copy())
        recompute = f[4].copy()
    else:
        # AFNO2D(hidden_size, num_blocks, sparsity_threshold, hard_thresholding_fraction, hidden_size_factor)
        for k in range(5):  # small-loop(afno2d's five arguments)
            supplied.append(f[k].copy())
    var mode = mode_arg.text if mode_arg.kind == SCHEMA_VALUE_TEXT else String("")
    if kind == SEQ_SPEC_CONV3D:
        if mode != "zeros" and mode != "reflect" and mode != "replicate" and mode != "circular":
            raise Error("ValueError: " + name + ": padding_mode must be 'zeros', 'reflect', 'replicate' or 'circular'")
    elif mode != "zeros":
        raise Error("ValueError: " + name + ": padding_mode must be 'zeros' (the other padding modes are not "
            + "supported)")
    var method = seq_spec_method(kind)
    var by_rank = False
    if kind == SEQ_SPEC_UPSAMPLE:
        if recompute.kind != SCHEMA_VALUE_NONE and _truthy(recompute):
            raise Error("ValueError: " + name + ": recompute_scale_factor=True is not supported")
        ref size = supplied[0]
        var sequence = _seq_like(size)
        var three = sequence and len(_items(size).values) == 3
        # (lane w685: upsample builds the 3-D record itself for a size or scale_factor triple or 'trilinear', the
        # call stating its rank (`_upsample`; was the method upsample3d); a scalar call is chosen by the input's rank)
        var trilinear = supplied[2].kind == SCHEMA_VALUE_TEXT and supplied[2].text == "trilinear"
        if not three and not trilinear and not sequence and not _seq_like(supplied[1]):
            by_rank = True
    elif kind != SEQ_SPEC_AFNO2D:
        w[1] = 1.0
        w[2] = Float64(_pos(in_channels, "in_channels", 1))
    var record = seq_layer_words(method, supplied)
    for k in range(len(record)):  # small-loop(one layer's form words)
        w[SEQ_SPEC_RECORD + k] = record[k]
    if by_rank:
        w[3] = 1.0
        if schema_text_str(supplied[2]) == "nearest":
            # the 3-D kind admits the options a volume will meet (the door :146-150; lane w685: its body `_up3`, as
            # the removed upsample3d ran it, the scale a number here)
            var record3 = _up3(supplied, 0)
            for k in range(len(record3)):  # small-loop(one record's form words)
                w[SEQ_SPEC_RECORD3 + k] = record3[k]
    return w^


def sequential_spec_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """A layer specification's admission and words (above), on its first parameter; `e.kind` its kind. Once per
    construction."""
    try:
        var w = seq_spec_words(e.kind, finals)
        for k in range(len(w)):  # small-loop(the specification's words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^


def sequential_add_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """Sequential.add(kind) (the door's `sequential_add` :363, `_add_layer_object` :291): a layer specification's
    handle (its words, read here from the state the handle names: SEQ_FORM_SPEC), or a layer name alone: its words
    with the kind's defaults (`seq_add_named_words`, the defaults table; lane nn-gaps: was refused as "the C form does
    not carry yet" for every layer that takes arguments). Once per added layer."""
    try:
        ref v = finals[at]
        if v.kind == SCHEMA_VALUE_TEXT:
            var w = seq_add_named_words(v.text.lower())
            for k in range(len(w)):  # small-loop(one layer's option words)
                schema_word_put(words, k, w[k])
            return
        if v.kind != SCHEMA_VALUE_ESTIMATOR or len(v.nested) < 1:
            raise Error("ValueError: kind must name a supported Sequential layer")
        var w = seq_spec_form_words(v.nested[0])
        for k in range(len(w)):  # small-loop(the specification's form words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^


# lane w640b (S4; AGENTS.md "No duplicates": one class per layer name): THE STANDALONE LAYERS AS DECLARATIONS.
# nn.Conv2d, nn.Conv1d, nn.MaxPool2d / AvgPool2d / MaxPool1d / AvgPool1d, nn.BatchNorm2d / BatchNorm1d,
# nn.AdaptiveAvgPool2d / AdaptiveMaxPool2d (x_cnn/nn_cnn_admit.mojo), nn.LayerNorm and nn.Embedding are standalone
# layers (their own forward, backward and state_dict) AND, given to Sequential(*layers) or Sequential.append, the
# declaration of the Sequential layer of the same operation, as torch's one nn.Conv2d is both. No second class: their
# construction words (THE NEW WORDS of x_cnn/nn_cnn_admit.mojo's module note; LayerNorm's eps 1, elementwise_affine
# 2, bias 3, rank 4, dims 5..; Embedding's num_embeddings 1, embedding_dim 2, padding_idx given 3, plan 5, weight
# 6-8) are read here into the layer method's arguments and admitted by the method's own body (`seq_layer_words`),
# so the model is the one the builder method and a generated declaration make. A setting Sequential's layer does not
# serve is refused in words naming what it takes. The standalone layer's own weights are not carried: Sequential
# initialises its layers at build from the model's seed, as for every declaration (trained weights:
# Sequential.load_state_dict). Once per layer given, at construction; never in a fit.
comptime SEQ_STANDALONE_CONV2D = 0         # x_cnn/nn_cnn_admit.mojo NN_CNN_CONV2D
comptime SEQ_STANDALONE_CONV1D = 1
comptime SEQ_STANDALONE_MAXPOOL2D = 2
comptime SEQ_STANDALONE_AVGPOOL2D = 3
comptime SEQ_STANDALONE_MAXPOOL1D = 4
comptime SEQ_STANDALONE_AVGPOOL1D = 5
comptime SEQ_STANDALONE_BATCHNORM2D = 6
comptime SEQ_STANDALONE_BATCHNORM1D = 7
comptime SEQ_STANDALONE_ADAPTIVE_AVG2D = 9
comptime SEQ_STANDALONE_ADAPTIVE_MAX2D = 10
comptime SEQ_STANDALONE_LAYER_NORM = 14    # core/schema/nn_layers.json LayerNorm
comptime SEQ_STANDALONE_EMBEDDING = 16     # core/schema/nn_graph_layers.json Embedding
#: the kind word of a standalone layer's declaration words (the generator gives classes SEQ_DECL_FIRST ..
#: SEQ_DECL_LAST - 1: tools/ops/gen_member_schema.py DECLARATION_KIND_LAST)
comptime SEQ_DECL_STANDALONE = SEQ_DECL_LAST
comptime SEQ_STANDALONE_LAYER_FAMILY = 64  # core/member_families.mojo MEMBER_FAMILY_NN_LAYER


def _v_int_pair(a: Int, b: Int) -> SchemaValue:
    """A tuple of two ints (an INTEGERS value: Python's (a, b))."""
    var items: List[Float64] = [Float64(a), Float64(b)]
    var v = SchemaValue(items^)
    v.exact = [Int64(a), Int64(b)]
    return v^


def _standalone_refused(cls: String, text: String) -> Error:
    return Error("ValueError: " + cls + " in a Sequential: " + text)


def _standalone_same(a: Int, b: Int, what: String, cls: String) raises -> Int:
    """One value of a (height, width) pair whose two values must agree (Sequential's 2-D layers take one)."""
    if a != b:
        raise _standalone_refused(cls, what + " must be the same on both axes (Sequential's layer takes one "
            + what + "; give an integer)")
    return a


def seq_is_standalone_layer(family: Int, kind: Int) -> Bool:
    """Whether a nested state of `family` / `kind` is a standalone layer Sequential reads as a declaration."""
    if family != SEQ_STANDALONE_LAYER_FAMILY:
        return False
    return ((kind >= SEQ_STANDALONE_CONV2D and kind <= SEQ_STANDALONE_BATCHNORM1D)
            or kind == SEQ_STANDALONE_ADAPTIVE_AVG2D or kind == SEQ_STANDALONE_ADAPTIVE_MAX2D
            or kind == SEQ_STANDALONE_LAYER_NORM or kind == SEQ_STANDALONE_EMBEDDING)


def seq_standalone_decl_words(kind: Int, s: List[Float64], cls: String) raises -> List[Float64]:
    """A standalone layer's declaration words (the note above): its construction words `s` read into the arguments
    of its Sequential layer method, admitted by that method's body, with the explicit size it carries (in_channels,
    LayerNorm's normalized_shape) checked as a declaration's. Once per layer given."""
    var need = 3
    if kind <= SEQ_STANDALONE_CONV1D:
        need = 20
    elif kind <= SEQ_STANDALONE_AVGPOOL1D:
        need = 12
    elif kind <= SEQ_STANDALONE_BATCHNORM1D:
        need = 7
    elif kind == SEQ_STANDALONE_LAYER_NORM:
        need = 6
    elif kind == SEQ_STANDALONE_EMBEDDING:
        need = 9
    if len(s) < need:
        raise Error("RuntimeError: mojolearn core: " + cls + "'s construction words are shorter than its layer's")
    var method: String
    var args = List[SchemaValue]()
    var size_code = SEQ_DECL_SIZE_NONE
    var size = 0
    if kind == SEQ_STANDALONE_CONV2D or kind == SEQ_STANDALONE_CONV1D:
        var one = kind == SEQ_STANDALONE_CONV1D
        method = String("conv1d") if one else String("conv2d")
        var k = Int(s[4]) if one else _standalone_same(Int(s[3]), Int(s[4]), "kernel_size", cls)
        var st = Int(s[6]) if one else _standalone_same(Int(s[5]), Int(s[6]), "stride", cls)
        var dl = Int(s[12]) if one else _standalone_same(Int(s[11]), Int(s[12]), "dilation", cls)
        var modes: List[String] = [String("zeros"), String("reflect"), String("replicate"), String("circular")]
        var padding_mode = Int(s[15])
        if padding_mode < 0 or padding_mode > 3:
            raise _standalone_refused(cls, "padding_mode must be 'zeros', 'reflect', 'replicate' or 'circular'")
        var form = Int(s[19])
        args.append(_v_int(Int(s[2])))
        args.append(_v_int(k))
        args.append(_v_int(st))
        if form == 1:
            args.append(_v_text(String("same")))
        elif form == 2:
            args.append(_v_text(String("valid")))
        else:
            var left = Int(s[9])
            if Int(s[10]) != left or (not one and (Int(s[7]) != left or Int(s[8]) != left)):
                raise _standalone_refused(cls, "padding must be the same on every side (Sequential's layer takes "
                    + "one padding; give an integer)")
            args.append(_v_int(left))
        args.append(_v_int(dl))
        args.append(_v_int(Int(s[13])))
        args.append(_v_bool(s[14] != 0.0))
        args.append(_v_text(modes[padding_mode]))
        size_code = SEQ_DECL_SIZE_IN_CHANNELS
        size = Int(s[1])
    elif kind <= SEQ_STANDALONE_AVGPOOL1D:
        var one = kind == SEQ_STANDALONE_MAXPOOL1D or kind == SEQ_STANDALONE_AVGPOOL1D
        var maxed = kind == SEQ_STANDALONE_MAXPOOL2D or kind == SEQ_STANDALONE_MAXPOOL1D
        method = String("max_pool") if maxed else String("avg_pool")
        method += String("1d") if one else String("2d")
        if s[9] != 0.0:
            raise _standalone_refused(cls, "ceil_mode must be False (Sequential's pools floor the output size)")
        if (Int(s[8]) if one else _standalone_same(Int(s[7]), Int(s[8]), "dilation", cls)) != 1:
            raise _standalone_refused(cls, "dilation must be 1 (Sequential's pools take adjacent windows)")
        if kind == SEQ_STANDALONE_AVGPOOL2D and Int(s[11]) != 0:
            raise _standalone_refused(cls, "divisor_override must be None (Sequential's pool divides by the window)")
        var k = Int(s[2]) if one else _standalone_same(Int(s[1]), Int(s[2]), "kernel_size", cls)
        var st = Int(s[4]) if one else _standalone_same(Int(s[3]), Int(s[4]), "stride", cls)
        args.append(_v_int(k))
        args.append(_v_int(st))
        if one:
            if kind == SEQ_STANDALONE_AVGPOOL1D and Int(s[6]) != 0 and s[10] == 0.0:
                raise _standalone_refused(cls, "count_include_pad must be True with padding (Sequential's average "
                    + "pool counts the zero padding, as torch's default)")
            args.append(_v_int(Int(s[6])))
        elif Int(s[5]) != 0 or Int(s[6]) != 0:
            raise _standalone_refused(cls, "padding must be 0 (Sequential's 2-D pools take no padding: put a "
                + "nn.ZeroPad2d before the pool)")
    elif kind == SEQ_STANDALONE_BATCHNORM2D or kind == SEQ_STANDALONE_BATCHNORM1D:
        method = String("batch_norm2d") if kind == SEQ_STANDALONE_BATCHNORM2D else String("batch_norm1d")
        if s[4] != 0.0:
            raise _standalone_refused(cls, "momentum=None (a cumulative average) is not served: give a momentum in "
                + "[0, 1]")
        args.append(_v_int(Int(s[1])))
        args.append(_v_float(s[2]))
        args.append(_v_float(s[3]))
        args.append(_v_bool(s[5] != 0.0))
        args.append(_v_bool(s[6] != 0.0))
    elif kind == SEQ_STANDALONE_ADAPTIVE_AVG2D or kind == SEQ_STANDALONE_ADAPTIVE_MAX2D:
        method = String("adaptive_avg_pool2d") if kind == SEQ_STANDALONE_ADAPTIVE_AVG2D else String(
            "adaptive_max_pool2d")
        args.append(_v_int_pair(Int(s[1]), Int(s[2])))
    elif kind == SEQ_STANDALONE_LAYER_NORM:
        method = String("layer_norm")
        if Int(s[4]) != 1:
            raise _standalone_refused(cls, "normalized_shape must be one integer (Sequential's layer_norm "
                + "normalizes the last axis)")
        if s[2] == 0.0 or s[3] == 0.0:
            raise _standalone_refused(cls, "elementwise_affine and bias must be True (Sequential's layer_norm learns "
                + "a scale and a shift)")
        args.append(_v_float(s[1]))
        size_code = SEQ_DECL_SIZE_NORMALIZED
        size = Int(s[5])
    else:
        method = String("embedding")
        if s[3] != 0.0:
            raise _standalone_refused(cls, "padding_idx must be None (Sequential's embedding has no padding row)")
        if Int(s[5]) != 2:
            raise _standalone_refused(cls, "plan must be 'auto' (Sequential's embedding chooses its own)")
        if s[6] != 0.0 or s[7] != 0.0 or s[8] != 0.0:
            raise _standalone_refused(cls, "a given weight is not carried (Sequential initialises its layers when "
                + "it is built): load the table with Sequential.load_state_dict")
        args.append(_v_int(Int(s[1])))
        args.append(_v_int(Int(s[2])))
    var w = List[Float64](length=SEQ_SPEC_WORDS, fill=0.0)
    w[0] = Float64(SEQ_DECL_STANDALONE)
    w[SEQ_DECL_W_QUERY] = Float64(seq_layer_query_of_method(method))
    w[SEQ_DECL_W_SIZE] = Float64(size_code)
    if size_code != SEQ_DECL_SIZE_NONE:
        w[1] = 1.0
        w[2] = Float64(size)
    var record = seq_layer_words(method, args)
    if len(record) > SEQ_DECL_W_QUERY - SEQ_SPEC_RECORD:
        raise Error("RuntimeError: mojolearn core: " + cls + "'s layer form is longer than a declaration holds")
    for k in range(len(record)):  # small-loop(one layer's form words)
        w[SEQ_SPEC_RECORD + k] = record[k]
    return w^


def seq_is_spec_words(spec: List[Float64]) -> Bool:
    """Whether `spec` are a layer specification's or a layer declaration's words (their count and kind word)."""
    if len(spec) != SEQ_SPEC_WORDS:
        return False
    var kind = Int(spec[0])
    return (kind >= SEQ_SPEC_CONV3D and kind <= SEQ_SPEC_AFNO2D) or seq_is_decl_kind(kind)


def seq_spec_form_words(n: SchemaNested) raises -> List[Float64]:
    """The SEQ_FORM_SPEC words ([7, the 26 words]) Sequential.append and Sequential(*layers) append for a nested
    layer object: a specification's or declaration's words, a standalone layer's read as its declaration (lane
    w640b: `seq_standalone_decl_words`); a nested object that is none of these is refused in the words every language
    shows (a framework's own module, a model with a Python forward, is never run). Once per layer."""
    ref name = n.name
    if seq_is_standalone_layer(n.family, n.kind):
        var d = seq_standalone_decl_words(n.kind, n.words, name)
        var f = List[Float64](capacity=1 + SEQ_SPEC_WORDS)
        f.append(Float64(SEQ_FORM_SPEC))
        for k in range(SEQ_SPEC_WORDS):  # small-loop(the declaration's words)
            f.append(d[k])
        return f^
    ref spec = n.words
    if not seq_is_spec_words(spec):
        if name == "Sequential":
            raise Error("TypeError: a Sequential is not a layer of another Sequential here: give its layers in order, "
                + "or nest it with residual_block(body) or parallel(*branches)")
        raise Error("TypeError: " + (name if name.byte_length() > 0 else String("the object")) + " is not a "
            + "Mojolearn layer (mojolearn.nn); a module with its own Python forward is not run: export the model with "
            + "torch.onnx.export and load it with mojolearn.import_model")
    var w = List[Float64](capacity=1 + SEQ_SPEC_WORDS)
    w.append(Float64(SEQ_FORM_SPEC))
    for k in range(SEQ_SPEC_WORDS):  # small-loop(the specification's words)
        w.append(spec[k])
    return w^


#: Sequential(*layers)'s words after the input_shape's (lane w640, S4): NEW word SEQ_NEW_LAYERS_AT holds the layer
#: count, then each layer's SEQ_FORM_SPEC words (1 + SEQ_SPEC_WORDS) in order (sequence/sequential_member.mojo `_new`)
comptime SEQ_NEW_LAYERS_AT = 8
comptime SEQ_NEW_LAYER_WORDS = 1 + SEQ_SPEC_WORDS


def sequential_layers_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """Sequential(*layers) (PyTorch's nn.Sequential(*modules), lane w640 S4): each layer object's words, in order,
    after the input_shape's words (SEQ_NEW_LAYERS_AT). No layer: nothing is packed (the words of before). Once per
    construction."""
    try:
        ref v = finals[at]
        if v.kind == SCHEMA_VALUE_NONE:
            return
        if v.kind != SCHEMA_VALUE_ESTIMATOR_LIST and v.kind != SCHEMA_VALUE_ESTIMATOR:
            raise Error("TypeError: Sequential takes Mojolearn layers (mojolearn.nn) as its positional arguments")
        if len(v.nested) == 0:
            return
        schema_word_put(words, SEQ_NEW_LAYERS_AT, Float64(len(v.nested)))
        var at_word = SEQ_NEW_LAYERS_AT + 1
        for i in range(len(v.nested)):  # driver-loop: over the declared layers (model structure, once per model)
            var w = seq_spec_form_words(v.nested[i])
            for k in range(len(w)):  # small-loop(one layer's form words)
                schema_word_put(words, at_word + k, w[k])
            at_word += SEQ_NEW_LAYER_WORDS
    except error:
        if validate:
            raise error^


# ---------------------------------------------------------------------------------------------------------------
# UNet (lane NN2a; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2 "named constructor UNet of 63.0", grammar C56): the
# admission of bindings/sequential_unet_unpack.mojo `unet_plan` :76-151, its checks in its order and words. THE UNET
# WORDS (the Sequential member's NEW words of the UNet form, sequence/sequential_member.mojo): [0] 1; [1]
# in_channels; [2] out_channels; [3] height; [4] width; [5] the volume's depth (0: a 2-D U-Net); [6] depth;
# [7] base_channels; [8] 1: 'transposed'; [9] 1: 'trilinear'; [10] norm (0 None, 1 batch, 2 group, 3 instance);
# [11] num_groups. The layers are appended by autograd/sequential_describe.mojo `seq_unet`.
comptime SEQ_UNET_FORM = 1
comptime SEQ_UNET_WORDS = 12
comptime SEQ_UNET_MAX_DEPTH = 12


def seq_unet_words(o: List[SchemaValue]) raises -> List[Float64]:
    """UNet(in_channels, out_channels, size, depth, base_channels, upsampling, norm, num_groups) admitted (the door's
    `unet_plan`): THE UNET WORDS above."""
    var w = List[Float64](length=SEQ_UNET_WORDS, fill=0.0)
    w[0] = Float64(SEQ_UNET_FORM)
    w[1] = Float64(_pos(o[0], "in_channels", 1))
    w[2] = Float64(_pos(o[1], "out_channels", 1))
    var height = 0
    var width = 0
    var vdepth = 0
    ref size = o[2]
    if _seq_like(size) and len(_items(size).values) == 3:
        var items = _items(size)
        height = _item_pos(items, 1, "size", 1)
        width = _item_pos(items, 2, "size", 1)
        vdepth = _item_pos(items, 0, "size", 1)
    else:
        var hw = _pair(size, "size", False)
        height = hw[0]
        width = hw[1]
    if height < 1:
        raise Error("ValueError: size must be an integer or a (height, width) pair of integers")
    var depth = _pos(o[3], "depth", 1)
    if depth > SEQ_UNET_MAX_DEPTH:
        raise Error("ValueError: depth must be at most " + String(SEQ_UNET_MAX_DEPTH))
    var base = _pos(o[4], "base_channels", 1)
    var step = 1 << depth
    if height % step != 0 or width % step != 0:
        raise Error("ValueError: UNet: the height and width must be multiples of 2**depth = " + String(step)
            + " (each of the " + String(depth) + " poolings halves them); got " + String(height) + " x "
            + String(width))
    if vdepth > 0 and vdepth % step != 0:
        raise Error("ValueError: UNet: the depth, height and width must be multiples of 2**depth = " + String(step)
            + "; got " + String(vdepth) + " x " + String(height) + " x " + String(width))
    ref up = o[5]
    if up.kind != SCHEMA_VALUE_TEXT:
        raise Error("ValueError: upsampling must be 'transposed' or 'bilinear'")
    var transposed = True
    var trilinear = False
    if up.text == "transposed":
        transposed = True
    elif up.text == "bilinear":
        transposed = False
    else:
        if up.text != "trilinear":
            raise Error("ValueError: upsampling must be 'transposed', 'bilinear' or (for a 3-D U-Net) 'trilinear'")
        if vdepth == 0:
            raise Error("ValueError: upsampling='trilinear' is for a 3-D U-Net: give size as (depth, height, width)")
        transposed = False
        trilinear = True
    var norm = 0
    ref nv = o[6]
    if nv.kind != SCHEMA_VALUE_NONE:
        if nv.kind != SCHEMA_VALUE_TEXT:
            raise Error("ValueError: norm must be 'batch', 'group', 'instance' or None")
        if nv.text == "batch":
            norm = 1
        elif nv.text == "group":
            norm = 2
        elif nv.text == "instance":
            norm = 3
        else:
            raise Error("ValueError: norm must be 'batch', 'group', 'instance' or None")
    var groups = _pos(o[7], "num_groups", 1)
    if norm == 2 and base % groups != 0:
        raise Error("ValueError: base_channels must be divisible by num_groups")
    w[3] = Float64(height)
    w[4] = Float64(width)
    w[5] = Float64(vdepth)
    w[6] = Float64(depth)
    w[7] = Float64(base)
    w[8] = 1.0 if transposed else 0.0
    w[9] = 1.0 if trilinear else 0.0
    w[10] = Float64(norm)
    w[11] = Float64(groups)
    return w^


def sequential_unet_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """UNet's admission and NEW words (above), on its first parameter. Once per construction."""
    try:
        var w = seq_unet_words(finals)
        for k in range(len(w)):  # small-loop(the UNet words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^


# ---------------------------------------------------------------------------------------------------------------
# FNO (lane S7): the Fourier neural operator of Li et al. (2021) as a named constructor of Sequential, its dimension the
# count of `n_modes`. THE FNO WORDS (the member's NEW words of the FNO form): [0] 4; [1] the grid's axes (1, 2 or 3);
# [2] in_channels; [3] out_channels; [4] hidden_channels; [5] n_layers; [6] the lifting's hidden channels (0: the lifting is
# one linear map); [7] the projection's (0: likewise); [8 .. 10] the modes each spectral layer keeps of one sign along each
# axis (autograd/fno_layers.mojo `fno_kept` of n_modes); [11 .. 13] the grid's points (0: taken from X); [14] the channel
# MLP's hidden channels (0: no channel MLP); [15] the spectral convolution's skip and [16] the channel MLP's (FNO_SKIP_*).
# The layers are appended by autograd/sequential_describe.mojo `seq_fno`.
comptime SEQ_FNO_FORM = 4
comptime SEQ_FNO_WORDS = 17


def _fno_axes(v: SchemaValue, name: String) raises -> List[Int]:
    """One positive integer, or a tuple of one to three, an axis each."""
    var out = List[Int]()
    if _is_int(v):
        out.append(_pos(v, name, 1))
        return out^
    if not _seq_like(v):
        raise Error("ValueError: " + name + " must be an integer or a tuple of 1 to 3 integers, one for each axis of the grid")
    var items = _items(v)
    if len(items.values) < 1 or len(items.values) > 3:
        raise Error("ValueError: " + name + " must hold 1 to 3 integers, one for each axis of the grid, got "
                    + String(len(items.values)))
    for k in range(len(items.values)):  # small-loop(at most three axes)
        out.append(_item_pos(items, k, name, 1))
    return out^


def _fno_ratio(v: SchemaValue, name: String, hidden: Int) raises -> Int:
    """int(ratio * hidden_channels), 0 for a ratio of 0."""
    if not _ge(v, 0.0) or not isfinite(_num(v)):
        raise Error("ValueError: " + name + " must be a finite number of 0 or more")
    return Int(_num(v) * Float64(hidden))


def _fno_skip(v: SchemaValue, name: String) raises -> Int:
    """The code of a block's skip."""
    var text = schema_text_str(v)
    if text == "linear":
        return FNO_SKIP_LINEAR
    if text == "identity":
        return FNO_SKIP_IDENTITY
    if text == "soft-gating":
        return FNO_SKIP_GATE
    raise Error("ValueError: FNO: " + name + " must be 'linear', 'identity' or 'soft-gating', got " + schema_text_repr(v))


def seq_fno_words(o: List[SchemaValue]) raises -> List[Float64]:
    """FNO(n_modes, in_channels, out_channels, hidden_channels, n_layers, lifting_channel_ratio, projection_channel_ratio,
    positional_embedding, use_channel_mlp, channel_mlp_expansion, channel_mlp_skip, fno_skip, size) admitted: THE FNO WORDS
    above."""
    var modes = _fno_axes(o[0], "n_modes")
    var axes = len(modes)
    for k in range(axes - 1):  # small-loop(at most two axes before the last)
        if modes[k] % 2 != 0:
            raise Error("ValueError: FNO: n_modes must be even along every axis before the last, whose frequencies are kept of "
                        + "both signs, half of them each, got " + String(modes[k]))
    var w = List[Float64](length=SEQ_FNO_WORDS, fill=0.0)
    w[0] = Float64(SEQ_FNO_FORM)
    w[1] = Float64(axes)
    w[2] = Float64(_pos(o[1], "in_channels", 1))
    w[3] = Float64(_pos(o[2], "out_channels", 1))
    var hidden = _pos(o[3], "hidden_channels", 1)
    w[4] = Float64(hidden)
    w[5] = Float64(_pos(o[4], "n_layers", 1))
    w[6] = Float64(_fno_ratio(o[5], "lifting_channel_ratio", hidden))
    w[7] = Float64(_fno_ratio(o[6], "projection_channel_ratio", hidden))
    for k in range(axes):  # small-loop(at most three axes)
        w[8 + k] = Float64(fno_kept(modes[k], k == axes - 1))
    if o[7].kind != SCHEMA_VALUE_NONE:
        raise Error("ValueError: FNO: positional_embedding must be None: give the coordinates of the grid's points as channels of "
                    + "X, counted in in_channels, where the answer depends on the place")
    if _truthy(o[8]):
        if not _gt(o[9], 0.0) or not isfinite(_num(o[9])):
            raise Error("ValueError: FNO: channel_mlp_expansion must be a finite number above 0")
        w[14] = Float64(fno_mlp_channels(_num(o[9]), hidden))
    w[15] = Float64(_fno_skip(o[11], "fno_skip"))
    w[16] = Float64(_fno_skip(o[10], "channel_mlp_skip"))
    if o[12].kind != SCHEMA_VALUE_NONE:
        var size = _fno_axes(o[12], "size")
        if len(size) != axes:
            raise Error("ValueError: size must give the points of each axis, " + String(axes) + " as n_modes does, got "
                        + String(len(size)))
        for k in range(axes):  # small-loop(at most three axes)
            if fno_kept(modes[k], k == axes - 1) > size[k] // 2:
                raise Error("ValueError: FNO: n_modes must be at most the points of its axis, and along the last axis below "
                            + "twice half of them less one (the frequency of half the points is not kept): " + String(modes[k])
                            + " of " + String(size[k]))
            w[11 + k] = Float64(size[k])
    return w^


def sequential_fno_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """FNO's admission and NEW words (above), on its first parameter. Once per construction."""
    try:
        _put_all(words, seq_fno_words(finals))
    except error:
        if validate:
            raise error^


def layer_norm_shape_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """LayerNorm's `normalized_shape` (the door's `_norm_shape`, bindings/sequence_layers_native_door.mojo:121-137):
    an int (a bool is one: Python's isinstance) is one dimension, anything else is tuple()'d; each dimension is
    Python's int() of it and must be positive. Packs NEW word 4 = the rank and the dimensions after it (words 5 ..).
    Once per construction."""
    try:
        ref v = finals[at]
        var dims = List[Int]()
        if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
            dims.append(seq_py_int(v))
        elif v.kind == SCHEMA_VALUE_TEXT:
            # tuple() of a str: its characters, each read by int()
            var characters = schema_characters(v.text)
            for k in range(len(characters)):  # small-loop(the characters of one argument str)
                dims.append(seq_py_int(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, characters[k])))
        else:
            var items = _items(v)
            for k in range(len(items.values)):  # small-loop(the normalized shape's dimensions)
                var x = items.values[k]
                if not isfinite(x):
                    raise Error("ValueError: cannot convert float NaN to integer" if x != x
                        else "OverflowError: cannot convert float infinity to integer")
                dims.append(Int(x))
        if len(dims) == 0:
            raise Error("ValueError: normalized_shape must be positive")
        for k in range(len(dims)):  # small-loop(the normalized shape's dimensions)
            if dims[k] < 1:
                raise Error("ValueError: normalized_shape must be positive")
        schema_word_put(words, 4, Float64(len(dims)))
        for k in range(len(dims)):  # small-loop(the normalized shape's dimensions)
            schema_word_put(words, 5 + k, Float64(dims[k]))
    except error:
        if validate:
            raise error^


# ---------------------------------------------------------------------------------------------------------------
# Sequential.load (lane NN2a2; grammar C56 named constructor of family 63; lane w685: from_checkpoint removed): the path's
# UTF-8 bytes as the Sequential member's NEW words of the checkpoint form, [0] 3 (fixed), [1] the byte count, [2 ..]
# the bytes eight a word (core/cluster_member_words.mojo `member_words_append_text`); the member reads the file with
# the core's one reader (sequence/sequential_member.mojo `_new`).
comptime SEQ_CHECKPOINT_FORM = 3


def sequential_checkpoint_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                               validate: Bool) raises:
    """The checkpoint form's NEW words (above), on its `path` parameter (C58 "read": the reader refused an empty
    path). Once per construction."""
    try:
        ref v = finals[at]
        if v.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: expected str, bytes or os.PathLike object, not " + schema_text_type(v))
        schema_word_put(words, 0, Float64(SEQ_CHECKPOINT_FORM))
        schema_word_put(words, 1, Float64(v.text.byte_length()))
        words.resize(2, 0.0)
        member_words_append_text(words, v.text)
    except error:
        if validate:
            raise error^
