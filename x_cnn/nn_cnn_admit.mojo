# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CNN LAYERS' CONSTRUCTION, IN CORE (lane nn-cnn, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, 4.3, 8
family 64 kinds 0-11). The constructor admission that the Python doors make over Python objects, moved into typed
Mojo for the C library's layer member (x_cnn/nn_cnn_layer_member.mojo):

  Conv2d / Conv1d     bindings/xcnn_conv_native_door.mojo `_conv_init` :180-233 (`_dimension` :147, `_size_pair` :157)
  the four pools      bindings/xcnn_pool_native_door.mojo `xcnn_pool_init` :457-493 (`_pool_pair` :420, `_pool_bool`
                      :380, `_pool_int` :396, `_pool_scalar` :372, `_pool_shape_words` :434)
  BatchNorm2d / 1d    bindings/xcnn_bn_native_door.mojo `_bn_init` :95-122
  Dropout2d           bindings/xcnn_pool_native_door.mojo `xcnn_dropout_init` :988-1002 (`_dropout_probability` :981)
  the adaptive pools  bindings/xcnn_pool_native_door.mojo `xcnn_adaptive_init` :1149-1162
  BasicBlock          bindings/xcnn_conv_native_door.mojo `_block_init` :1082-1126

ONE HOOK PER CONSTRUCTOR (C16, on the estimator's first layer parameter in core/schema/nn_cnn_layers.json; every other
parameter but `numeric_mode` and `device` is "ignored": the hook reads the finals in the Python signature's order). The
checks run in the door's order and words. A door text without a class prefix ("mojolearn: ...") is Python's ValueError
(bindings/py_error_raise.mojo `native_error_raise`'s fallthrough), so it carries "ValueError: " here; a "TypeError: "
text stays one.

CHECK ORDER (lane nn-cnn2, as the doors): `device` FIRST (the schema lists it first, so the reader checks its value
before the hook; the hook raises the column's refusal of it, `nn_cnn_device_first`, before any layer argument), then
the layer's arguments, then `numeric_mode` LAST (the schema lists it last; the doors resolve it at the first call,
`_xcnn_mode_resolve`, after every constructor check: the C library resolves its route at construction, so the same
refusal comes after the same checks, at construction). `input_shape` of Conv2d / Conv1d / BatchNorm2d / BatchNorm1d /
BasicBlock is stored as given and read when a row input is reshaped, as the doors read it there (`_deferred_shape`:
the refusal Python raises at that read is packed into the NEW words and raised by the member at transform / fit); the
pools', Dropout2d's and the adaptive pools' are read at construction, as their doors read them (`_pool_shape_words`).

THE NEW WORDS (word 0 the kind, fixed in the schema):
  Conv2d 0 / Conv1d 1  [1] in_channels [2] out_channels [3] kh [4] kw [5] sh [6] sw [7] pad top [8] bottom [9] left
                       [10] right [11] dh [12] dw [13] groups [14] bias [15] padding_mode code (0 zeros, 1 reflect,
                       2 replicate, 3 circular) [16] seed low 32 bits [17] seed high 32 bits [18] 1: random_state None
                       (eight bytes of OS entropy, as `XseqStream(None)`) [19] padding form (0 sizes, 1 'same',
                       2 'valid') [20] input_shape rank r (0: None) [21 .. 21 + r) its dimensions
  MaxPool2d 2, AvgPool2d 3, MaxPool1d 4, AvgPool1d 5
                       [1] kh [2] kw [3] sh [4] sw [5] ph [6] pw [7] dh [8] dw [9] ceil_mode [10] count_include_pad
                       [11] divisor_override (0: None) [12] input_shape rank r [13 .. 13 + r)
  BatchNorm2d 6 / 1d 7 [1] num_features [2] eps [3] momentum [4] 1: momentum None [5] affine [6] track_running_stats
                       [7] input_shape rank r [8 .. 8 + r)
  Dropout2d 8          [1] p [2] seed low 32 [3] seed high 32 [4] input_shape rank r [5 .. 5 + r)
  AdaptiveAvgPool2d 9, AdaptiveMaxPool2d 10
                       [1] output height [2] output width [3] input_shape rank r [4 .. 4 + r)
  BasicBlock 11        [1] inplanes [2] planes [3] stride [4] downsample (resolved: 1 / 0) [5] seed low 32 [6] seed
                       high 32 (`random_state`, None is 0) [7] input_shape rank r [8 .. 8 + r)
  A deferred input_shape (Conv*, BatchNorm*, BasicBlock: `_deferred_shape`) packs -(n + 1) in the rank word and the n
  bytes of its refusal text after it (`_put_shape_or_text`; `nn_cnn_tail_count` gives the tail's length).

C VALUES FOR PYTHON VALUES (as autograd/sequential_admit.mojo): an int is an INT, a float a FLOAT, a bool a BOOL, a
tuple or list a NUMBERS (or INTEGERS) value, a str a TEXT. A 64-bit seed is split in two 32-bit words so a float64
word carries it exactly (x_cnn/cnn_member.mojo's form).

Python-free; once per construction (never inside a forward or a backward). Serial by nature.
"""
from std.math import isfinite
from std.ffi import external_call
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.member_schema_text import schema_word_put, schema_text_type
from autograd.sequential_admit import seq_py_int, seq_py_float, seq_py_truthy
from x_cnn.conv_run import (
    conv_run_check_config, conv_run_check_padding_mode, conv_run_text_pads, conv_run_size_pads, conv_run_pad_code,
)
from x_cnn.pool_run import pool_run_check_divisor, pool_run_check_probability, pool_run_check_dim
from core.device_route import DEVICE_GPU, DEVICE_CPU
from core.member_route_rule import member_route_device_refusal, MEMBER_ROUTE_DEVICE_DEFAULT

# ---- the kinds (C_LIBRARY_NN_SURFACE.md 8, family 64)
comptime NN_CNN_CONV2D = 0
comptime NN_CNN_CONV1D = 1
comptime NN_CNN_MAXPOOL2D = 2
comptime NN_CNN_AVGPOOL2D = 3
comptime NN_CNN_MAXPOOL1D = 4
comptime NN_CNN_AVGPOOL1D = 5
comptime NN_CNN_BATCHNORM2D = 6
comptime NN_CNN_BATCHNORM1D = 7
comptime NN_CNN_DROPOUT2D = 8
comptime NN_CNN_ADAPTIVE_AVG = 9
comptime NN_CNN_ADAPTIVE_MAX = 10
comptime NN_CNN_BASIC_BLOCK = 11
#: The last kind of this lane (the NN_LAYER kinds 0 .. 11; 12 .. 21 are other lanes').
comptime NN_CNN_LAST_KIND = 11

# ---- the fixed word counts (the input_shape's dimensions follow)
comptime NN_CNN_CONV_FIXED = 21
comptime NN_CNN_POOL_FIXED = 13
comptime NN_CNN_BN_FIXED = 8
comptime NN_CNN_DROPOUT_FIXED = 5
comptime NN_CNN_ADAPTIVE_FIXED = 4
comptime NN_CNN_BLOCK_FIXED = 8

comptime NN_CNN_PAD_SIZES = 0
comptime NN_CNN_PAD_SAME = 1
comptime NN_CNN_PAD_VALID = 2

comptime _TWO32 = 4294967296


def nn_cnn_py_error(error: Error) -> Error:
    """A door's refusal as Python shows it: a text without a class prefix ("mojolearn: ...") is a ValueError
    (bindings/py_error_raise.mojo `native_error_raise`); a prefixed one ("TypeError: ...") is kept."""
    var text = String(error)
    if nn_cnn_has_class(text):
        return Error(text)
    return Error("ValueError: " + text)


def nn_cnn_has_class(text: String) -> Bool:
    """Whether a refusal text already names its Python class (or is the member ABI's own words)."""
    return (text.startswith("ValueError: ") or text.startswith("TypeError: ") or text.startswith("RuntimeError: ")
        or text.startswith("IndexError: ") or text.startswith("AttributeError: ")
        or text.startswith("NotImplementedError: ") or text.startswith("OverflowError: ")
        or text.startswith("KeyError: ") or text.startswith("NotFittedError: ") or text.startswith("member ABI"))


def nn_cnn_seed_words(seed: UInt64) -> Tuple[Float64, Float64]:
    """A 64-bit seed as two exact float64 words (low 32 bits, high 32 bits)."""
    return (Float64(Int(seed & UInt64(0xFFFFFFFF))), Float64(Int(seed >> 32)))


def nn_cnn_seed_of(low: Float64, high: Float64) -> UInt64:
    """The 64-bit seed back from its two words."""
    return UInt64(Int(low)) | (UInt64(Int(high)) << 32)


# ---------------------------------------------------------------- the doors' value readers


def _dimension(v: SchemaValue, name: String) raises -> Int:
    """`_dimension(value, name)` (conv door :147): an int, float, bool, str or NumPy scalar, read by int()."""
    if v.kind != SCHEMA_VALUE_INT and v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_BOOL \
            and v.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + name + " requires a native numeric value")
    return seq_py_int(v)


def _element(v: SchemaValue, k: Int) -> SchemaValue:
    """Element k of a tuple value as its own value: an INT when the tuple's element is exact or integral (a C tuple
    does not say int from float: autograd/sequential_admit.mojo's DOUBT), else a FLOAT."""
    if len(v.exact) > 0:
        return SchemaValue(SCHEMA_VALUE_INT, Float64(Int(v.exact[k])), String(""))
    var x = v.numbers[k]
    if isfinite(x) and Float64(Int(x)) == x:
        return SchemaValue(SCHEMA_VALUE_INT, x, String(""))
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _count(v: SchemaValue) -> Int:
    return len(v.exact) if len(v.exact) > 0 else len(v.numbers)


def _is_sequence(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY


def _size_pair(v: SchemaValue, name: String, one: Bool) raises -> List[Int]:
    """`_size_pair(value, name, one)` (conv door :157): an int or bool n is (n, n) ((1, n) for a 1-D layer); a tuple
    or list of two (one) dimensions; anything else refused."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_BOOL:
        var n = _dimension(v, name)
        if one:
            return [1, n]
        return [n, n]
    if not _is_sequence(v):
        raise Error("TypeError: " + name + " requires a native integer or size sequence")
    if _count(v) != (1 if one else 2):
        raise Error("ValueError: " + name + " requires " + ("one dimension" if one else "a pair"))
    if one:
        return [1, _dimension(_element(v, 0), name)]
    return [_dimension(_element(v, 0), name), _dimension(_element(v, 1), name)]


def _pool_scalar(v: SchemaValue) raises:
    """`_pool_scalar` (pool door :372): an int, float, bool or NumPy scalar."""
    if v.kind != SCHEMA_VALUE_INT and v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: pool settings require native numeric scalars, not Python conversion hooks")


def _pool_int(v: SchemaValue) raises -> Int:
    """`_pool_int` (pool door :396): an exact int is itself; another admitted scalar is int() of it."""
    if v.kind == SCHEMA_VALUE_INT:
        return Int(v.integer)
    _pool_scalar(v)
    return seq_py_int(v)


def _pool_bool(v: SchemaValue) raises -> Bool:
    """`_pool_bool` (pool door :380): None is False, a str / tuple / list / dict its length, a scalar its truth."""
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() != 0
    if _is_sequence(v) or v.kind == SCHEMA_VALUE_DICT:
        return seq_py_truthy(v)
    _pool_scalar(v)
    return seq_py_truthy(v)


def _pool_pair(v: SchemaValue, name: String, one: Bool) raises -> List[Int]:
    """`_pool_pair` (pool door :420): a scalar a is (a, a) ((0, a) for a 1-D padding, (1, a) for its other
    settings); a sequence of two (one) values each `_pool_int`; anything else refused."""
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        var a = _pool_int(v)
        if one:
            return [0 if name == "padding" else 1, a]
        return [a, a]
    if not _is_sequence(v):
        # `_pool_sequence`: a str, None or dict is no sequence of dimensions (Python's sequential admission refuses
        # it before the length test)
        raise Error("ValueError: mojolearn: " + name + " must be an int or a matching tuple")
    var n = _count(v)
    if (one and n == 0) or (not one and n != 2):
        raise Error("ValueError: mojolearn: " + name + " must be an int or a matching tuple")
    var a = _pool_int(_element(v, 0))
    if one:
        return [0 if name == "padding" else 1, a]
    return [a, _pool_int(_element(v, 1))]


def _shape_words(v: SchemaValue, name: String) raises -> List[Int]:
    """A pool / Dropout2d / adaptive pool `input_shape` (`_pool_shape_words`, read at construction as the pool doors
    read it): None (no dimensions) or a sequence of dimensions, each `_pool_int`, nonnegative."""
    var dims = List[Int]()
    if v.kind == SCHEMA_VALUE_NONE:
        return dims^
    if not _is_sequence(v):
        raise Error("ValueError: mojolearn: " + name + " must be a sequence of dimensions")
    for k in range(_count(v)):  # small-loop(the input shape's dimensions)
        var word = _pool_int(_element(v, k))
        pool_run_check_dim(word)
        dims.append(word)
    return dims^


def _deferred_shape(v: SchemaValue, as_tuple: Bool) -> Tuple[List[Int], String]:
    """A Conv2d / Conv1d / BatchNorm / BasicBlock `input_shape`. Those doors STORE the value as given and read it only
    when a row input is reshaped (`_rows` :1634: `len(declared)` and `Int(py=declared[i])`; `_bn_rows` :412:
    `tuple(declared)` first, `as_tuple`), so a value Python cannot read is refused THERE, never at construction: the
    dimensions, or the refusal text that read raises (packed into the NEW words; the member raises it at transform /
    fit, x_cnn/nn_cnn_layer_member.mojo `_rows_input`). Python's words for each case: a value that is not a sequence
    (`object of type 'int' has no len()`, `'int' object is not iterable` after `tuple(...)`), a str's characters and a
    non-integral element (`'str' / 'float' object cannot be interpreted as an integer`)."""
    var dims = List[Int]()
    if v.kind == SCHEMA_VALUE_NONE:
        return (dims^, String(""))
    if v.kind == SCHEMA_VALUE_TEXT:
        if v.text.byte_length() == 0:
            return (dims^, String(""))
        return (dims^, String("TypeError: 'str' object cannot be interpreted as an integer"))
    if not _is_sequence(v):
        if as_tuple:
            return (dims^, "TypeError: '" + schema_text_type(v) + "' object is not iterable")
        return (dims^, "TypeError: object of type '" + schema_text_type(v) + "' has no len()")
    for k in range(_count(v)):  # small-loop(the input shape's dimensions)
        var e = _element(v, k)
        if e.kind != SCHEMA_VALUE_INT:
            return (List[Int](), "TypeError: '" + schema_text_type(e) + "' object cannot be interpreted as an integer")
        dims.append(Int(e.number))
    return (dims^, String(""))


def _put_shape(mut words: List[Float64], at: Int, dims: List[Int]):
    schema_word_put(words, at, Float64(len(dims)))
    for k in range(len(dims)):  # small-loop(the input shape's dimensions)
        schema_word_put(words, at + 1 + k, Float64(dims[k]))


def _put_shape_or_text(mut words: List[Float64], at: Int, shape: Tuple[List[Int], String]):
    """`_put_shape`, or (a refusal deferred to the row input's read, `_deferred_shape`) the word -(n + 1) and the n
    bytes of its text (x_cnn/nn_cnn_layers.mojo `nn_cnn_shape_words` reads either back)."""
    var text = shape[1].copy()
    if text.byte_length() == 0:
        _put_shape(words, at, shape[0])
        return
    var bytes = text.as_bytes()
    schema_word_put(words, at, Float64(-(len(bytes) + 1)))
    for k in range(len(bytes)):  # small-loop(one refusal text's bytes, once per construction)
        schema_word_put(words, at + 1 + k, Float64(Int(bytes[k])))


def nn_cnn_tail_count(word: Float64) -> Int:
    """The words after a layer's fixed NEW words: the input_shape's rank, or the deferred refusal text's bytes."""
    var r = Int(word)
    return r if r >= 0 else -r - 1


def _random_seed(v: SchemaValue, what: String) raises -> UInt64:
    """`int(random_state)` masked to 64 bits (`PyLong_AsUnsignedLongLongMask`): an int, float, bool or str (int() of
    it), else refused in `what`'s words."""
    if v.kind != SCHEMA_VALUE_INT and v.kind != SCHEMA_VALUE_FLOAT and v.kind != SCHEMA_VALUE_BOOL \
            and v.kind != SCHEMA_VALUE_TEXT:
        raise Error(what)
    if v.kind == SCHEMA_VALUE_INT:
        return UInt64(Int(v.integer))
    return UInt64(seq_py_int(v))


def _entropy() raises -> UInt64:
    """Eight bytes of OS entropy, little-endian (`XseqStream(None)`'s `os.urandom(8)`)."""
    var raw = List[UInt8](length=8, fill=0)
    var status = external_call["getentropy", Int32](raw.unsafe_ptr(), Int(8))
    if status != 0:
        raise Error("RuntimeError: OS entropy must return eight bytes")
    var seed = UInt64(0)
    for i in range(8):  # small-loop(one seed word from native entropy)
        seed |= UInt64(raw[i]) << UInt64(8 * i)
    return seed


# ---------------------------------------------------------------- Conv2d / Conv1d


def nn_cnn_conv_words(kind: Int, finals: List[SchemaValue], at: Int) raises -> List[Float64]:
    """`_conv_init` (conv door :180-233) over the finals in Python's order (in_channels, out_channels, kernel_size,
    stride, padding, dilation, groups, bias, padding_mode, random_state, input_shape); the words above."""
    var one = kind == NN_CNN_CONV1D
    var inc = _dimension(finals[at], "in_channels")
    var outc = _dimension(finals[at + 1], "out_channels")
    var k = _size_pair(finals[at + 2], "kernel_size", one)
    var s = _size_pair(finals[at + 3], "stride", one)
    var d = _size_pair(finals[at + 5], "dilation", one)
    var groups = _dimension(finals[at + 6], "groups")
    try:
        conv_run_check_config(inc, outc, groups, k, s, d)
    except error:
        raise nn_cnn_py_error(error)
    ref mode_value = finals[at + 8]
    if mode_value.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: padding_mode requires a native string")
    var mode = mode_value.text.copy()
    try:
        conv_run_check_padding_mode(mode)
    except error:
        raise nn_cnn_py_error(error)
    var pads: List[Int] = [0, 0, 0, 0]
    var form = NN_CNN_PAD_SIZES
    ref padding = finals[at + 4]
    try:
        if padding.kind == SCHEMA_VALUE_TEXT:
            pads = conv_run_text_pads(padding.text, k, s, d)
            form = NN_CNN_PAD_SAME if padding.text == "same" else NN_CNN_PAD_VALID
        else:
            pads = conv_run_size_pads(_size_pair(padding, "padding", one), one)
    except error:
        raise nn_cnn_py_error(error)
    var use_bias = seq_py_truthy(finals[at + 7])
    ref state = finals[at + 9]
    var fresh = state.kind == SCHEMA_VALUE_NONE
    var seed = UInt64(0)
    if not fresh:
        seed = _random_seed(state, "TypeError: random_state requires a native scalar, without conversion hooks")
    var shape = _deferred_shape(finals[at + 10], False)
    var words = List[Float64](length=NN_CNN_CONV_FIXED, fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(inc)
    words[2] = Float64(outc)
    words[3] = Float64(k[0])
    words[4] = Float64(k[1])
    words[5] = Float64(s[0])
    words[6] = Float64(s[1])
    words[7] = Float64(pads[0])
    words[8] = Float64(pads[1])
    words[9] = Float64(pads[2])
    words[10] = Float64(pads[3])
    words[11] = Float64(d[0])
    words[12] = Float64(d[1])
    words[13] = Float64(groups)
    words[14] = 1.0 if use_bias else 0.0
    words[15] = Float64(conv_run_pad_code(mode))
    var halves = nn_cnn_seed_words(seed)
    words[16] = halves[0]
    words[17] = halves[1]
    words[18] = 1.0 if fresh else 0.0
    words[19] = Float64(form)
    _put_shape_or_text(words, 20, shape)
    return words^


# ---------------------------------------------------------------- the pools


def nn_cnn_pool_words(kind: Int, finals: List[SchemaValue], at: Int) raises -> List[Float64]:
    """`xcnn_pool_init` (pool door :457-493). The finals in each class's Python order:
      MaxPool2d (kernel_size, stride, padding, dilation, ceil_mode, count_include_pad, input_shape) (_Pool2d's)
      AvgPool2d (kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override, input_shape)
      MaxPool1d (kernel_size, stride, padding, dilation, ceil_mode, input_shape)
      AvgPool1d (kernel_size, stride, padding, ceil_mode, count_include_pad, input_shape)
    The classes' constant arguments (dilation 1 of the average pools, count_include_pad True of MaxPool1d,
    divisor None but AvgPool2d's) are the constructors' own (_cnn_layers.py :214, :302, :333, :350)."""
    var one = kind == NN_CNN_MAXPOOL1D or kind == NN_CNN_AVGPOOL1D
    var maxed = kind == NN_CNN_MAXPOOL2D or kind == NN_CNN_MAXPOOL1D
    var kernel = _pool_pair(finals[at], "kernel_size", one)
    var stride = List[Int]()
    if finals[at + 1].kind == SCHEMA_VALUE_NONE:
        stride = _pool_pair(finals[at], "stride", one)
    else:
        stride = _pool_pair(finals[at + 1], "stride", one)
    var padding = _pool_pair(finals[at + 2], "padding", one)
    # the average pools pass dilation 1 (_cnn_layers.py :302, :350): `_pool_pair(1, "dilation", one)`
    var dilation: List[Int] = [1, 1]
    var ceil_at = at + 3
    if maxed:
        dilation = _pool_pair(finals[at + 3], "dilation", one)
        ceil_at = at + 4
    var ceil_mode = _pool_bool(finals[ceil_at])
    var include_pad = True
    var divisor = 0
    var shape_at = ceil_at + 1
    if kind == NN_CNN_MAXPOOL2D:
        # genfix (2026-12-07): MaxPool2d has no __init__ of its own: _Pool2d's (_cnn_layers.py :212) takes
        # count_include_pad after ceil_mode and the door admits and keeps it (`_pool_bool`, xcnn_pool_native_door.mojo
        # :466 / :483); MaxPool1d's own __init__ passes True (:333)
        include_pad = _pool_bool(finals[ceil_at + 1])
        shape_at = ceil_at + 2
    if not maxed:
        include_pad = _pool_bool(finals[ceil_at + 1])
        shape_at = ceil_at + 2
        if kind == NN_CNN_AVGPOOL2D:
            ref divisor_value = finals[ceil_at + 2]
            shape_at = ceil_at + 3
            if divisor_value.kind != SCHEMA_VALUE_NONE:
                divisor = _pool_int(divisor_value)
                try:
                    pool_run_check_divisor(divisor)
                except error:
                    raise nn_cnn_py_error(error)
    var shape = _shape_words(finals[shape_at], "input_shape")
    var words = List[Float64](length=NN_CNN_POOL_FIXED, fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(kernel[0])
    words[2] = Float64(kernel[1])
    words[3] = Float64(stride[0])
    words[4] = Float64(stride[1])
    words[5] = Float64(padding[0])
    words[6] = Float64(padding[1])
    words[7] = Float64(dilation[0])
    words[8] = Float64(dilation[1])
    words[9] = 1.0 if ceil_mode else 0.0
    words[10] = 1.0 if include_pad else 0.0
    words[11] = Float64(divisor)
    _put_shape(words, 12, shape)
    return words^


# ---------------------------------------------------------------- BatchNorm2d / BatchNorm1d


def nn_cnn_bn_words(kind: Int, finals: List[SchemaValue], at: Int) raises -> List[Float64]:
    """`_bn_init` (bn door :95-122) over (num_features, eps, momentum, affine, track_running_stats, input_shape):
    num_features is Python's int read (`Int(py=)`) and must be nonnegative; eps and momentum float() (momentum may
    be None: the cumulative average); affine and track_running_stats bool()."""
    ref count_value = finals[at]
    if count_value.kind != SCHEMA_VALUE_INT and count_value.kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: '" + schema_text_type(count_value) + "' object cannot be interpreted as an integer")
    var count = seq_py_int(count_value)
    if count < 0:
        raise Error("ValueError: num_features must be nonnegative")
    var eps = seq_py_float(finals[at + 1])
    ref momentum_value = finals[at + 2]
    var momentum_none = momentum_value.kind == SCHEMA_VALUE_NONE
    var momentum = 0.0 if momentum_none else seq_py_float(momentum_value)
    var affine = seq_py_truthy(finals[at + 3])
    var track = seq_py_truthy(finals[at + 4])
    var shape = _deferred_shape(finals[at + 5], True)
    var words = List[Float64](length=NN_CNN_BN_FIXED, fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(count)
    words[2] = eps
    words[3] = momentum
    words[4] = 1.0 if momentum_none else 0.0
    words[5] = 1.0 if affine else 0.0
    words[6] = 1.0 if track else 0.0
    _put_shape_or_text(words, 7, shape)
    return words^


# ---------------------------------------------------------------- Dropout2d


def nn_cnn_dropout_words(finals: List[SchemaValue], at: Int) raises -> List[Float64]:
    """`xcnn_dropout_init` (pool door :988-1002) over (p, random_state, input_shape): p an admitted scalar in
    [0, 1]; random_state None is 0, else an admitted scalar read by int() (masked to 64 bits where the mask words
    read it, `_dropout_words` :650)."""
    ref p_value = finals[at]
    _pool_scalar(p_value)
    var p = seq_py_float(p_value)
    try:
        pool_run_check_probability(p)
    except error:
        raise nn_cnn_py_error(error)
    ref state = finals[at + 1]
    var seed = UInt64(0)
    if state.kind != SCHEMA_VALUE_NONE:
        _pool_scalar(state)
        seed = _random_seed(state, "TypeError: pool settings require native numeric scalars, not Python conversion hooks")
    var shape = _shape_words(finals[at + 2], "input_shape")
    var words = List[Float64](length=NN_CNN_DROPOUT_FIXED, fill=0.0)
    words[0] = Float64(NN_CNN_DROPOUT2D)
    words[1] = p
    var halves = nn_cnn_seed_words(seed)
    words[2] = halves[0]
    words[3] = halves[1]
    _put_shape(words, 4, shape)
    return words^


# ---------------------------------------------------------------- the adaptive pools


def nn_cnn_adaptive_words(kind: Int, finals: List[SchemaValue], at: Int) raises -> List[Float64]:
    """`xcnn_adaptive_init` (pool door :1149-1162) over (output_size, input_shape): the output size is `_pool_pair`
    (positivity is the forward's check, `pool_run_check_output`, as the door's)."""
    var output = _pool_pair(finals[at], "output_size", False)
    var shape = _shape_words(finals[at + 1], "input_shape")
    var words = List[Float64](length=NN_CNN_ADAPTIVE_FIXED, fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(output[0])
    words[2] = Float64(output[1])
    _put_shape(words, 3, shape)
    return words^


# ---------------------------------------------------------------- BasicBlock


def nn_cnn_block_words(finals: List[SchemaValue], at: Int) raises -> List[Float64]:
    """`_block_init` (conv door :1082-1126) over (inplanes, planes, stride, downsample, random_state, input_shape):
    the three sizes `_dimension`; random_state None is 0, else int() of it; downsample None decides from the shapes
    (stride != 1 or inplanes != planes), else its truth. The sublayers' own checks (conv `_conv_init`, BatchNorm
    `_bn_init`) run when the member builds them, in the door's order."""
    var inc = _dimension(finals[at], "inplanes")
    var outc = _dimension(finals[at + 1], "planes")
    var stride = _dimension(finals[at + 2], "stride")
    ref ds = finals[at + 3]
    ref state = finals[at + 4]
    var seed = UInt64(0)
    if state.kind != SCHEMA_VALUE_NONE:
        seed = _random_seed(state, "TypeError: int() argument must be a string, a bytes-like object or a real number, "
            + "not '" + schema_text_type(state) + "'")
    var use_ds = (stride != 1 or inc != outc) if ds.kind == SCHEMA_VALUE_NONE else seq_py_truthy(ds)
    var shape = _deferred_shape(finals[at + 5], False)
    # the sublayers' configuration checks, in the door's order (conv1, bn1, conv2, bn2, then the shortcut's)
    try:
        conv_run_check_config(inc, outc, 1, [3, 3], [stride, stride], [1, 1])
        if outc < 0:
            raise Error("ValueError: num_features must be nonnegative")
        conv_run_check_config(outc, outc, 1, [3, 3], [1, 1], [1, 1])
        if use_ds:
            conv_run_check_config(inc, outc, 1, [1, 1], [stride, stride], [1, 1])
    except error:
        raise nn_cnn_py_error(error)
    var words = List[Float64](length=NN_CNN_BLOCK_FIXED, fill=0.0)
    words[0] = Float64(NN_CNN_BASIC_BLOCK)
    words[1] = Float64(inc)
    words[2] = Float64(outc)
    words[3] = Float64(stride)
    words[4] = 1.0 if use_ds else 0.0
    var halves = nn_cnn_seed_words(seed)
    words[5] = halves[0]
    words[6] = halves[1]
    _put_shape_or_text(words, 7, shape)
    return words^


# ---------------------------------------------------------------- the hook


def nn_cnn_construct_words(kind: Int, finals: List[SchemaValue], at: Int) raises -> List[Float64]:
    """The NEW words of kind `kind` from the finals starting at `at` (the constructor's first parameter)."""
    if kind == NN_CNN_CONV2D or kind == NN_CNN_CONV1D:
        return nn_cnn_conv_words(kind, finals, at)
    if kind >= NN_CNN_MAXPOOL2D and kind <= NN_CNN_AVGPOOL1D:
        return nn_cnn_pool_words(kind, finals, at)
    if kind == NN_CNN_BATCHNORM2D or kind == NN_CNN_BATCHNORM1D:
        return nn_cnn_bn_words(kind, finals, at)
    if kind == NN_CNN_DROPOUT2D:
        return nn_cnn_dropout_words(finals, at)
    if kind == NN_CNN_ADAPTIVE_AVG or kind == NN_CNN_ADAPTIVE_MAX:
        return nn_cnn_adaptive_words(kind, finals, at)
    if kind == NN_CNN_BASIC_BLOCK:
        return nn_cnn_block_words(finals, at)
    raise Error("member ABI: unknown CNN layer kind " + String(kind))


def nn_cnn_device_first(e: SchemaEstimator, finals: List[SchemaValue]) raises:
    """The doors check `device` FIRST (`xcnn_device_word` + `xcnn_device_init`, conv door :181-184, pool / bn doors
    likewise), before any layer argument: the reader has checked its value (the schema lists `device` first), and
    this is the column's own refusal of it (core/member_route_rule.mojo `member_route_device_refusal`, the words the
    route answers later for every estimator), raised here before the layer's arguments. One name scan of the
    parameters, once per construction."""
    for j in range(len(e.params)):  # small-loop(the constructor's parameters, once per construction)
        if e.params[j].name == "device" and j < len(finals):
            ref v = finals[j]
            if v.kind != SCHEMA_VALUE_TEXT:
                return
            var code = MEMBER_ROUTE_DEVICE_DEFAULT
            if v.text == "gpu":
                code = DEVICE_GPU
            elif v.text == "cpu":
                code = DEVICE_CPU
            var refusal = member_route_device_refusal(code)
            if refusal.byte_length() > 0:
                raise Error(refusal)
            return


def nn_cnn_layer_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """Every CNN layer's constructor admission and NEW words (C16, on its first layer parameter; `e.kind` its kind).
    The device's column refusal first (`nn_cnn_device_first`), then the layer's checks in the door's order. Once per
    construction."""
    try:
        nn_cnn_device_first(e, finals)
        var w = nn_cnn_construct_words(e.kind, finals, at)
        for k in range(len(w)):  # small-loop(the layer's NEW words)
            schema_word_put(words, k, w[k])
    except error:
        if validate:
            raise error^
