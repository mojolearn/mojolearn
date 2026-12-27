# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NUMPY'S repr OF A ONE-DIMENSIONAL ARRAY, ONE BODY (lane AUDIT-P3-M-MLPSEQ, 2026-12-06). Python-free.

Core refusal texts that print an array the Python door prints with `repr(ndarray)` (a classifier's fitted classes_
in "y holds the label 5, which is not one of the fitted classes array([0, 1])", scikit-learn's "Unknown label type:
(array([...]),)") build NumPy 2's default text here (numpy/_core/arrayprint.py, print options: linewidth 75,
threshold 1000, edgeitems 3, precision 8, floatmode 'maxprec', legacy off):

  * `_array_repr_implementation`: "array(" + the elements + ")" or, with extra words (the shape of a summarized
    array, a dtype that is not the default int64 / float64), "array(" + elements + "," then " " or a new line and
    six spaces, then "shape=(n,), dtype=...)";
  * `_formatArray` / `_extendLine`: the elements joined by ", " and wrapped at 75 columns (less the suffix's one
    character and max(len(","), len("]"))) under a 7-space hanging indent; more than 1000 elements summarized as the
    first and last 3 around "...";
  * IntegerFormat: every integer right-aligned to the widest of str(min) and str(max) of the shown elements;
  * FloatingFormat ('maxprec', unique): positional, every integer part right-aligned and every fraction left-aligned
    (space padded) to the widest, unless the largest nonzero |value| is >= 1e8, the smallest is < 1e-4 or their ratio
    is > 1000: then scientific, every mantissa zero padded to the longest fraction and every exponent to the longest
    (at least two digits);
  * a str array (dtype '<U<w>', w the longest element in code points): each element's repr, no padding.

The float body moved here from core/msel_scorer_run.mojo (lane w3f2-cal's `_numpy_array_repr`; that file imports it
from here: the SHARED NEED of audit-p3-m-mlpseq-RESULT.md), with one change: a float64's digits come from
core/member_schema_text.mojo `schema_float_repr` (the exact shortest digits, lane CFIX-2) instead of Mojo's own
printing. A float32's digits are still read from Mojo's `String(Float32)` (its shortest float32 digits): core has no
exact float32 shortest-digit body yet (a doubt in the RESULT).

Cost: once per refusal text (the elements printed, a handful of classes); never per row. Serial by nature: one
string.
"""
from std.math import isfinite
from core.float_text import schema_float_repr
from core.py_str_repr import py_str_repr

comptime _LINE_WIDTH = 75
comptime _THRESHOLD = 1000
comptime _EDGE_ITEMS = 3


struct NumpyDigits(Movable):
    """A finite float as its shortest round-trip decimal digits: value = (-1 if neg) d0.d1d2... x 10^e; digits [0]
    and e 0 for zero."""
    var neg: Bool
    var digits: List[Int]
    var e: Int

    def __init__(out self):
        self.neg = False
        self.digits = [0]
        self.e = 0


def numpy_digits(v: Float64, f32: Bool) -> NumpyDigits:
    """The shortest digits of `v` (of its float32 word when `f32`, as NumPy prints a float32 array), parsed from the
    shortest round-trip text in either its positional or its exponent form."""
    var text = String(Float32(v)) if f32 else schema_float_repr(v)
    var bytes = text.as_bytes()
    var result = NumpyDigits()
    var raw = List[Int]()
    var point = -1
    var exp = 0
    var i = 0
    var n = len(bytes)
    if n > 0 and bytes[0] == UInt8(ord("-")):
        result.neg = True
        i = 1
    while i < n:  # small-loop(the characters of one number)
        var c = bytes[i]
        if c == UInt8(ord(".")):
            point = len(raw)
        elif c == UInt8(ord("e")) or c == UInt8(ord("E")):
            var j = i + 1
            var minus = False
            if j < n and (bytes[j] == UInt8(ord("-")) or bytes[j] == UInt8(ord("+"))):
                minus = bytes[j] == UInt8(ord("-"))
                j += 1
            while j < n:  # small-loop(the exponent's digits)
                exp = exp * 10 + (Int(bytes[j]) - 48)
                j += 1
            if minus:
                exp = -exp
            break
        elif c >= UInt8(48) and c <= UInt8(57):
            raw.append(Int(c) - 48)
        i += 1
    if point < 0:
        point = len(raw)
    var lead = 0
    while lead < len(raw) and raw[lead] == 0:  # small-loop(the leading zeros)
        lead += 1
    if lead == len(raw):
        return result^
    var digits = List[Int]()
    for k in range(lead, len(raw)):  # small-loop(the significant digits)
        digits.append(raw[k])
    while len(digits) > 1 and digits[len(digits) - 1] == 0:  # small-loop(the trailing zeros)
        _ = digits.pop()
    result.e = point - 1 - lead + exp
    result.digits = digits^
    return result^


def numpy_round(mut d: NumpyDigits, keep: Int):
    """Round `d` to `keep` significant digits (half up), then drop trailing zeros."""
    if keep < 1 or len(d.digits) <= keep:
        return
    var up = d.digits[keep] >= 5
    while len(d.digits) > keep:  # small-loop(the dropped digits)
        _ = d.digits.pop()
    var at = keep - 1
    while up and at >= 0:  # small-loop(the carry)
        d.digits[at] += 1
        up = d.digits[at] == 10
        if up:
            d.digits[at] = 0
        at -= 1
    if up:
        d.digits.insert(0, 1)
        _ = d.digits.pop()
        d.e += 1
    while len(d.digits) > 1 and d.digits[len(d.digits) - 1] == 0:  # small-loop(the trailing zeros)
        _ = d.digits.pop()


def numpy_spaces(count: Int) -> String:
    var text = String("")
    for _ in range(count):  # small-loop(the padding)
        text += " "
    return text^


def numpy_float_elements(values: List[Float64], f32: Bool) -> List[String]:
    """Each value as NumPy's FloatingFormat prints it inside an array (module note)."""
    var max_a = 0.0
    var min_a = 0.0
    var nonzero = False
    for i in range(len(values)):  # small-loop(the shown values)
        var a = abs(Float64(Float32(values[i]))) if f32 else abs(values[i])
        if a == 0.0:
            continue
        if not nonzero or a > max_a:
            max_a = a
        if not nonzero or a < min_a:
            min_a = a
        nonzero = True
    var sci = nonzero and (max_a >= 1.0e8 or min_a < 0.0001 or max_a / min_a > 1000.0)
    var heads = List[String]()
    var fracs = List[String]()
    var exps = List[Int]()
    var left = 0
    var right = 0
    var exp_size = 2
    for i in range(len(values)):  # small-loop(the shown values)
        var d = numpy_digits(values[i], f32)
        var head = String("-") if d.neg else String("")
        var frac = String("")
        if sci:
            numpy_round(d, 9)
            head += String(d.digits[0])
            for k in range(1, len(d.digits)):  # small-loop(the fraction digits)
                frac += String(d.digits[k])
            exp_size = max(exp_size, String(abs(d.e)).byte_length())
        else:
            numpy_round(d, d.e + 9)
            if len(d.digits) == 1 and d.digits[0] == 0:
                head += "0"
            elif d.e < 0:
                head += "0"
                for _ in range(-d.e - 1):  # small-loop(the leading fraction zeros)
                    frac += "0"
                for k in range(len(d.digits)):  # small-loop(the fraction digits)
                    frac += String(d.digits[k])
            else:
                for k in range(d.e + 1):  # small-loop(the integer digits)
                    head += String(d.digits[k]) if k < len(d.digits) else String("0")
                for k in range(d.e + 1, len(d.digits)):  # small-loop(the fraction digits)
                    frac += String(d.digits[k])
        left = max(left, head.byte_length())
        right = max(right, frac.byte_length())
        exps.append(d.e)
        heads.append(head^)
        fracs.append(frac^)
    var words = List[String](capacity=len(values))
    for i in range(len(values)):  # small-loop(the shown values)
        var text = numpy_spaces(left - heads[i].byte_length()) + heads[i] + "." + fracs[i]
        if sci:
            for _ in range(right - fracs[i].byte_length()):  # small-loop(the mantissa's zero padding)
                text += "0"
            var shown = String(abs(exps[i]))
            text += String("e-") if exps[i] < 0 else String("e+")
            for _ in range(exp_size - shown.byte_length()):  # small-loop(the exponent's zero padding)
                text += "0"
            text += shown
        else:
            text += numpy_spaces(right - fracs[i].byte_length())
        words.append(text^)
    return words^


def _extend(mut s: String, mut line: String, word: String, width: Int, indent: String):
    """numpy/_core/arrayprint.py `_extendLine` (legacy off): wrap before `word` when it would pass `width`, unless
    the line holds only the indent."""
    var wrap = line.byte_length() + word.byte_length() > width
    if line.byte_length() <= indent.byte_length():
        wrap = False
    if wrap:
        var kept = line.copy()
        while kept.byte_length() > 0 and kept.endswith(" "):  # small-loop(the trailing spaces)
            var trimmed = String(kept.removesuffix(" "))  # a temporary: the call result may not alias `kept`
            kept = trimmed^
        s += kept + "\n"
        line = indent.copy()
    line += word


def numpy_shown(count: Int) -> List[Int]:
    """The element indexes NumPy prints of a vector of `count`: all, or the first and last edge items when the
    vector passes the threshold (summarized)."""
    var shown = List[Int]()
    if count > _THRESHOLD:
        for i in range(_EDGE_ITEMS):  # small-loop(the leading edge items)
            shown.append(i)
        for i in range(count - _EDGE_ITEMS, count):  # small-loop(the trailing edge items)
            shown.append(i)
    else:
        for i in range(count):  # small-loop(the elements, once per refusal)
            shown.append(i)
    return shown^


def numpy_layout(words: List[String], count: Int, dtype_word: String) -> String:
    """`repr` of a vector of `count` elements whose shown elements (`numpy_shown`) print as `words`; `dtype_word`
    the dtype extra ("" none, else e.g. "dtype=int32") (module note)."""
    var summary = count > _THRESHOLD
    var indent = numpy_spaces(7)
    var width = _LINE_WIDTH - 1 - 1  # linewidth less the suffix ")" or ",", less max(len(","), len("]"))
    var s = String("")
    var line = indent.copy()
    for i in range(len(words)):  # small-loop(the shown elements)
        if summary and i == _EDGE_ITEMS:
            _extend(s, line, String("..."), width, indent)
            line += ", "
        _extend(s, line, words[i], width, indent)
        if i + 1 < len(words):
            line += ", "
    s += line
    var body = String("[") + String(s.removeprefix(indent)) + "]"
    var extras = List[String]()
    if summary:
        extras.append("shape=(" + String(count) + ",)")
    if dtype_word.byte_length() > 0:
        extras.append(dtype_word)
    if len(extras) == 0:
        return "array(" + body + ")"
    var arr = "array(" + body + ","
    var extra = String("")
    for i in range(len(extras)):  # small-loop(the shape and dtype words)
        if i > 0:
            extra += ", "
        extra += extras[i]
    extra += ")"
    var last = arr.byte_length()
    var cut = arr.rfind("\n")
    if cut >= 0:
        last = arr.byte_length() - (cut + 1)
    if last + extra.byte_length() + 1 > _LINE_WIDTH:
        return arr + "\n" + numpy_spaces(6) + extra
    return arr + " " + extra


def numpy_float_array_repr(values: List[Float64], f32: Bool) -> String:
    """`repr(np.asarray(values, float32 if f32 else float64))` (module note; ", dtype=float32" for float32)."""
    var at = numpy_shown(len(values))
    var shown = List[Float64](capacity=len(at))
    for i in range(len(at)):  # small-loop(the shown elements)
        shown.append(values[at[i]])
    return numpy_layout(numpy_float_elements(shown, f32), len(values), String("dtype=float32") if f32 else String(""))


def numpy_int_array_repr(values: List[Int64], dtype_word: String) -> String:
    """`repr` of an integer vector (IntegerFormat: right-aligned to the widest of str(min) and str(max) of the shown
    elements); `dtype_word` "" for int64 (NumPy's default integer on a 64-bit build), else e.g. "dtype=int32"."""
    var at = numpy_shown(len(values))
    var width = 0
    for i in range(len(at)):  # small-loop(the shown elements)
        width = max(width, String(Int(values[at[i]])).byte_length())
    var words = List[String](capacity=len(at))
    for i in range(len(at)):  # small-loop(the shown elements)
        var text = String(Int(values[at[i]]))
        words.append(numpy_spaces(width - text.byte_length()) + text)
    return numpy_layout(words, len(values), dtype_word)


def numpy_text_array_repr(values: List[String]) -> String:
    """`repr` of a str vector: each element's repr, unpadded, then ", dtype='<U<w>'" with w the longest element in code
    points (NumPy's fixed-width unicode dtype)."""
    var at = numpy_shown(len(values))
    var words = List[String](capacity=len(at))
    for i in range(len(at)):  # small-loop(the shown elements)
        words.append(py_str_repr(values[at[i]]))
    var widest = 1
    for i in range(len(values)):  # small-loop(the elements, once per refusal)
        var points = 0
        var bytes = values[i].as_bytes()
        for b in range(len(bytes)):  # small-loop(the bytes of one element)
            if (Int(bytes[b]) & 0xC0) != 0x80:
                points += 1
        widest = max(widest, points)
    return numpy_layout(words, len(values), "dtype='<U" + String(widest) + "'")


def numpy_str_layout(words: List[String], count: Int) -> String:
    """`str` of a vector of `count` elements whose shown elements (`numpy_shown`) print as `words`
    (numpy/_core/arrayprint.py `_array_str_implementation`: array2string with separator " ", no prefix or suffix):
    the elements joined by " " and wrapped at 74 columns (the linewidth less max(len(""), len("]"))) under a one-space
    hanging indent, summarized as `numpy_layout`. scikit-learn's "%s" % ndarray (LabelEncoder.inverse_transform's
    unseen codes)."""
    var summary = count > _THRESHOLD
    var indent = String(" ")
    var width = _LINE_WIDTH - 1
    var s = String("")
    var line = indent.copy()
    for i in range(len(words)):  # small-loop(the shown elements)
        if summary and i == _EDGE_ITEMS:
            _extend(s, line, String("..."), width, indent)
            line += " "
        _extend(s, line, words[i], width, indent)
        if i + 1 < len(words):
            line += " "
    s += line
    return String("[") + String(s.removeprefix(indent)) + "]"


def numpy_int_array_str(values: List[Int64]) -> String:
    """`str` of an integer vector (IntegerFormat, as `numpy_int_array_repr`; module note)."""
    var at = numpy_shown(len(values))
    var width = 0
    for i in range(len(at)):  # small-loop(the shown elements)
        width = max(width, String(Int(values[at[i]])).byte_length())
    var words = List[String](capacity=len(at))
    for i in range(len(at)):  # small-loop(the shown elements)
        var text = String(Int(values[at[i]]))
        words.append(numpy_spaces(width - text.byte_length()) + text)
    return numpy_str_layout(words, len(values))


def numpy_float_array_str(values: List[Float64], f32: Bool) -> String:
    """`str` of a float vector (FloatingFormat over the finite shown values, as `numpy_float_elements`; a NaN or an
    infinity prints "nan" / "inf" / "-inf" right-aligned to the finite elements' width, as FloatingFormat pads them)."""
    var at = numpy_shown(len(values))
    var finite = List[Float64]()
    for i in range(len(at)):  # small-loop(the shown elements)
        var v = values[at[i]]
        if isfinite(v):
            finite.append(v)
    var formatted = numpy_float_elements(finite, f32)
    # FloatingFormat.fillFormat: with a non-finite value shown, pad_left grows so "nan", "inf" (and "-inf") fit, and
    # every element is right-aligned to the one width
    var width = 0
    for i in range(len(formatted)):  # small-loop(the finite shown elements)
        width = max(width, formatted[i].byte_length())
    for i in range(len(at)):  # small-loop(the shown elements)
        var v = values[at[i]]
        if not isfinite(v):
            width = max(width, 4 if (v == v and v < 0.0) else 3)
    var words = List[String](capacity=len(at))
    var taken = 0
    for i in range(len(at)):  # small-loop(the shown elements)
        var v = values[at[i]]
        var text: String
        if isfinite(v):
            text = formatted[taken].copy()
            taken += 1
        else:
            text = String("nan") if v != v else (String("inf") if v > 0.0 else String("-inf"))
        words.append(numpy_spaces(width - text.byte_length()) + text)
    return numpy_str_layout(words, len(values))
