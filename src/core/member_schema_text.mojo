# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCHEMA'S TEXT READINGS, ONE BODY EACH (lane SCHEMA-READER, 2026-12-06): Python's repr / str / type name of a
named value, the placeholder fill of a refusal text, and Python's int() / float() of a str (docs/plans/
SCHEMA_READER_SPEC.md C2, C3, C4). Imported by core/member_schema.mojo (the reader) and by the hook and finish
functions of core/*_schema.mojo, which core/member_schema_table.mojo imports (so a hook cannot import the reader
itself: this module imports only the types). Python-free; pure functions, no state.

Cost: once per refusal text or per numeric string of a construction or fit stage; never per row. Serial by nature.
"""
from std.memory import bitcast
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.py_str_repr import py_str_repr


def schema_repr_text(text: String) -> String:
    """Python's repr of a str: the core's one helper (core/py_str_repr.mojo; lane lm1b: this was a partial copy that
    escaped only a backslash and the quote, so a newline or a control character in a refused text was printed raw)."""
    return py_str_repr(text)


# ---- C38: exact decimal <-> binary64 conversion and the float texts (lane CFIX-2, 2026-12-06): moved unchanged to
# the leaf core/float_text.mojo (2026-12-14), imported back here so every importer finds them where they were
from core.float_text import (
    schema_infinity, schema_float_repr, schema_float32_repr, schema_float_fixed, schema_float_g, _decimal_binary64,
    _exact_binary64,
)


def schema_text_repr(value: SchemaValue) -> String:
    """Python's repr of the value (the {repr} of a refusal). A number with a nonempty `text` is a Python
    door's value whose own display the door gave (its str(), or the repr of an object of another type): it is
    used as it is, so both paths print what Python prints."""
    if value.kind != SCHEMA_VALUE_TEXT and value.text.byte_length() > 0:
        return value.text.copy()
    if value.kind == SCHEMA_VALUE_INT:
        return String(Int(value.integer))
    if value.kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(value.number)
    if value.kind == SCHEMA_VALUE_BOOL:
        return String("True") if value.number != 0.0 else String("False")
    if value.kind == SCHEMA_VALUE_TEXT:
        return py_str_repr(value.text)  # lane lm1b: the core's one repr(str) (was quoted, never escaped)
    if value.kind == SCHEMA_VALUE_NUMBERS:
        # Python's repr of a tuple of floats: (0.0, 1.0); one element (0.5,)
        var shown = String("(")
        for k in range(len(value.numbers)):  # small-loop(the elements of one tuple value, in a refusal text)
            if k > 0:
                shown += ", "
            shown += schema_float_repr(value.numbers[k])
        if len(value.numbers) == 1:
            shown += ","
        return shown + ")"
    if value.kind == SCHEMA_VALUE_ARRAY:
        # numpy's repr is the adapter's; the core prints the elements as nested lists (C5)
        var shown = String("[")
        var cols = value.cols
        for k in range(len(value.numbers)):  # small-loop(the elements of one array value, in a refusal text)
            if cols > 0 and k % cols == 0:
                shown += ", [" if k > 0 else "["
            elif k > 0:
                shown += ", "
            shown += schema_float_repr(value.numbers[k])
            if cols > 0 and k % cols == cols - 1:
                shown += "]"
        return shown + "]"
    if value.kind == SCHEMA_VALUE_DICT:
        var n = len(value.keys) if len(value.keys) > 0 else len(value.numbers) // 2
        var shown = String("{")
        for k in range(n):  # small-loop(the entries of one dict value, in a refusal text)
            if k > 0:
                shown += ", "
            if len(value.keys) > 0:
                shown += schema_repr_text(value.keys[k]) + ": " + schema_float_repr(value.numbers[k])
            else:
                shown += schema_float_repr(value.numbers[k]) + ": " + schema_float_repr(value.numbers[n + k])
        return shown + "}"
    if value.kind == SCHEMA_VALUE_ESTIMATOR or value.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        # a nested estimator (ABI 9, lane R1 READER-3): its class with no arguments shown (Python's repr lists the
        # non-default ones, which the core does not keep apart; the resolver's `text`, used above when it gave one,
        # is the display), or the handle when nothing resolved it
        var shown = String("[") if value.kind == SCHEMA_VALUE_ESTIMATOR_LIST else String("")
        for k in range(len(value.handles)):  # small-loop(the entries of one estimator value, in a refusal text)
            if k > 0:
                shown += ", "
            var one = String("")
            if value.handles[k] == Int64(-1):
                one = String("'drop'")
            elif value.handles[k] == Int64(-2):
                one = String("'passthrough'")
            elif k < len(value.nested) and value.nested[k].name.byte_length() > 0:
                one = value.nested[k].name + "()"
            else:
                one = "<state " + String(Int(value.handles[k])) + ">"
            if k < len(value.keys):
                one = "(" + schema_repr_text(value.keys[k]) + ", " + one + ")"
            shown += one
        return shown + "]" if value.kind == SCHEMA_VALUE_ESTIMATOR_LIST else shown
    return String("None")


def schema_text_str(value: SchemaValue) -> String:
    """Python's str of the value (the {str} of a refusal)."""
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.copy()
    return schema_text_repr(value)


def schema_text_type(value: SchemaValue) -> String:
    if value.kind == SCHEMA_VALUE_INT:
        return String("int")
    if value.kind == SCHEMA_VALUE_FLOAT:
        return String("float")
    if value.kind == SCHEMA_VALUE_BOOL:
        return String("bool")
    if value.kind == SCHEMA_VALUE_TEXT:
        return String("str")
    if value.kind == SCHEMA_VALUE_NUMBERS:
        return String("tuple")
    if value.kind == SCHEMA_VALUE_ARRAY:
        return String("ndarray")
    if value.kind == SCHEMA_VALUE_DICT:
        return String("dict")
    if value.kind == SCHEMA_VALUE_ESTIMATOR:
        # type(estimator).__name__: its class (lane R1 READER-3)
        if len(value.nested) > 0 and value.nested[0].name.byte_length() > 0:
            return value.nested[0].name.copy()
        return String("object")
    if value.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        return String("list")
    return String("NoneType")


def schema_text_fill(text: String, repr_text: String, str_text: String, type_name: String,
                     estimator: String) -> String:
    """A refusal text with {repr} {str} {type} {estimator} filled from displays the caller holds."""
    return (text.replace("{repr}", repr_text).replace("{str}", str_text).replace("{type}", type_name)
        .replace("{estimator}", estimator))


def schema_text_format(text: String, value: SchemaValue, estimator: String) -> String:
    """A refusal text with its four common placeholders filled from the value."""
    return schema_text_fill(text, schema_text_repr(value), schema_text_str(value), schema_text_type(value), estimator)


def schema_class_named(words: String, estimator: String) -> String:
    """THE ONE PLACE the class the caller made is put into a refusal that carries `{estimator}` and no value: a schema
    row's method text shared by two classes (kernel_svm.json `available_text`: SVC and NuSVC), and the words of a
    member that does not know its caller's class (the forecasters). Only when a text is refused with or, for a method
    a construction makes unavailable, kept: never on a call that succeeds. A raw member state, which has no class name
    (mojolearn_member_new), is called "estimator"."""
    if estimator.byte_length() == 0:
        return words.replace("{estimator}", "estimator")
    return words.replace("{estimator}", estimator)


# ---- C2: Python's int() / float() of a str


comptime _BOUND63 = UInt64(9223372036854775808)


struct SchemaParsed(Copyable, Movable):
    """A str read as Python's int() / float() reads it: `ok` it parsed; `number` its float64 view; `integer` the
    exact int (int()); `overflow` an int() beyond int64 (the reader's own refusal)."""
    var ok: Bool
    var number: Float64
    var integer: Int64
    var overflow: Bool

    def __init__(out self):
        self.ok = False
        self.number = 0.0
        self.integer = Int64(0)
        self.overflow = False


def _is_space(b: UInt8) -> Bool:
    """The ASCII whitespace str.strip() removes (spec Q2: Unicode whitespace is not stripped by the core)."""
    return b == 32 or (b >= 9 and b <= 13)


def _is_digit(b: UInt8) -> Bool:
    return b >= 48 and b <= 57


def _digits(bytes: List[UInt8], mut at: Int, mut kept: String) -> Int:
    """Read digits with single underscores between digits from `at` (Python's numeric literal rule), appending the
    digits to `kept`; the count of digits, or -1 for a misplaced underscore."""
    var count = 0
    while at < len(bytes):  # small-loop(the characters of one numeric string)
        var b = bytes[at]
        if _is_digit(b):
            kept += chr(Int(b))
            count += 1
            at += 1
        elif b == 95:  # "_"
            if count == 0 or at + 1 >= len(bytes) or not _is_digit(bytes[at + 1]):
                return -1
            at += 1
        else:
            break
    return count


def _stripped(text: String) -> List[UInt8]:
    var src = text.as_bytes()
    var first = 0
    var last = len(src)
    while first < last and _is_space(src[first]):  # small-loop(the leading spaces of one string)
        first += 1
    while last > first and _is_space(src[last - 1]):  # small-loop(the trailing spaces of one string)
        last -= 1
    var bytes = List[UInt8](capacity=last - first)
    for k in range(first, last):  # small-loop(the bytes of one numeric string)
        bytes.append(src[k])
    return bytes^


def schema_parse_int(text: String) -> SchemaParsed:
    """Python's int(text) for a str, base 10: strip, sign, digits with single underscores; no '.', no exponent."""
    var parsed = SchemaParsed()
    var bytes = _stripped(text)
    var at = 0
    var negative = False
    if at < len(bytes) and (bytes[at] == 43 or bytes[at] == 45):
        negative = bytes[at] == 45
        at += 1
    var kept = String("")
    var count = _digits(bytes, at, kept)
    if count <= 0 or at != len(bytes):
        return parsed^
    parsed.ok = True
    var digits = kept.as_bytes()
    var magnitude = UInt64(0)
    for k in range(len(digits)):  # small-loop(the digits of one numeric string)
        var d = UInt64(Int(digits[k]) - 48)
        if magnitude > (_BOUND63 - d) // 10:
            parsed.overflow = True
            parsed.number = -schema_infinity() if negative else schema_infinity()
            return parsed^
        magnitude = magnitude * 10 + d
    if not negative and magnitude >= _BOUND63:
        parsed.overflow = True
        parsed.number = schema_infinity()
        return parsed^
    var bits = bitcast[DType.int64](magnitude)
    var signed = Int64(0) - bits if negative else bits
    parsed.integer = signed
    parsed.number = Float64(Int(signed))
    return parsed^


def _lower_ascii(bytes: List[UInt8], first: Int) -> String:
    var shown = String("")
    for k in range(first, len(bytes)):  # small-loop(the letters of one special float word)
        var b = Int(bytes[k])
        shown += chr(b + 32 if b >= 65 and b <= 90 else b)
    return shown


def schema_parse_float(text: String) -> SchemaParsed:
    """Python's float(text) for a str: strip, sign, then inf / infinity / nan in any case, or digits with single
    underscores, an optional '.', an optional exponent; at least one mantissa digit."""
    var parsed = SchemaParsed()
    var bytes = _stripped(text)
    var at = 0
    var negative = False
    if at < len(bytes) and (bytes[at] == 43 or bytes[at] == 45):
        negative = bytes[at] == 45
        at += 1
    var word = _lower_ascii(bytes, at)
    if word == "inf" or word == "infinity":
        parsed.ok = True
        parsed.number = -schema_infinity() if negative else schema_infinity()
        return parsed^
    if word == "nan":
        parsed.ok = True
        # the one float64 NaN word, a bitcast constant (core/nan_canon.mojo `nan_f64`; was inf - inf, which run on the
        # host is the hardware's word: x86-64 0xFFF8000000000000), so a 'nan' parameter reads back one word everywhere
        parsed.number = bitcast[DType.float64](UInt64(0x7FF8000000000000))
        return parsed^
    var kept = String("-") if negative else String("")
    var whole = _digits(bytes, at, kept)
    if whole < 0:
        return parsed^
    var fraction = 0
    if at < len(bytes) and bytes[at] == 46:  # "."
        kept += "."
        at += 1
        if at < len(bytes) and bytes[at] == 95:
            return parsed^
        fraction = _digits(bytes, at, kept)
        if fraction < 0:
            return parsed^
    if whole + fraction == 0:
        return parsed^
    if at < len(bytes) and (bytes[at] == 101 or bytes[at] == 69):  # e / E
        kept += "e"
        at += 1
        if at < len(bytes) and (bytes[at] == 43 or bytes[at] == 45):
            kept += chr(Int(bytes[at]))
            at += 1
        if _digits(bytes, at, kept) <= 0:
            return parsed^
    if at != len(bytes):
        return parsed^
    # the grammar matched: read `kept` (sign, digits, '.', digits, 'e', sign, digits; underscores gone) exactly,
    # rounded to nearest-even as Python's float() rounds (C38's exact conversion; no float arithmetic, no atof)
    var src = kept.as_bytes()
    var mantissa = List[UInt8]()  # every mantissa digit (values 0..9), leading zeros included
    var after_point = -1  # digits after the '.', -1 before it
    var exponent = 0
    var exponent_negative = False
    var k = 0
    while k < len(src):  # small-loop(the characters of one numeric string)
        var b = src[k]
        if _is_digit(b):
            mantissa.append(b - 48)
            if after_point >= 0:
                after_point += 1
        elif b == 46:  # "."
            after_point = 0
        elif b == 101:  # "e"
            k += 1
            if k < len(src) and (src[k] == 43 or src[k] == 45):
                exponent_negative = src[k] == 45
                k += 1
            while k < len(src):  # small-loop(the exponent's digits)
                if exponent < 100000000:  # past this every value is 0 or inf (_exact_binary64's bounds); Int stays exact
                    exponent = exponent * 10 + Int(src[k]) - 48
                k += 1
            break
        k += 1
    # value = int(mantissa) * 10**(exponent - after_point); leading zeros carry no digit
    var exp10 = (-exponent if exponent_negative else exponent) - (after_point if after_point > 0 else 0)
    var first = 0
    while first < len(mantissa) and mantissa[first] == 0:  # small-loop(the leading zeros of one numeric string)
        first += 1
    var magnitude = _decimal_binary64(mantissa, first, len(mantissa) - first, exp10)
    parsed.number = -magnitude if negative else magnitude
    parsed.ok = True
    return parsed^


def schema_characters(text: String) -> List[String]:
    """The characters (UTF-8 code points) of a str, each its own String (C3)."""
    var bytes = text.as_bytes()
    var parts = List[String]()
    var at = 0
    while at < len(bytes):  # small-loop(the characters of one str value)
        var b = Int(bytes[at])
        var width = 1
        if b >= 0xF0:
            width = 4
        elif b >= 0xE0:
            width = 3
        elif b >= 0xC0:
            width = 2
        var one = List[UInt8](capacity=width)
        for k in range(at, at + width):  # small-loop(the bytes of one character)
            if k < len(bytes):
                one.append(bytes[k])
        parts.append(String(StringSlice(unsafe_from_utf8=Span(one))))
        _ = len(one)
        at += width
    return parts^


def schema_param_index(e: SchemaEstimator, name: String) -> Int:
    """The index of param `name` of `e`, -1 when it has none (a hook reading a sibling parameter's final value)."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per hook call)
        if e.params[j].name == name:
            return j
    return -1


def schema_word_put(mut words: List[Float64], at: Int, x: Float64):
    """words[at] = x, the words grown when a later word is named (a hook's tail)."""
    while len(words) <= at:  # small-loop(the words a hook's tail adds, once per pack)
        words.append(0.0)
    words[at] = x


def schema_number_of(value: SchemaValue, fallback: Float64) -> Float64:
    """A number's float64 view (an int, a float, a bool), `fallback` for any other kind."""
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        return value.number
    return fallback


def schema_hook_refuse(validate: Bool, text: String) raises -> Bool:
    """A hook's failed check (spec C16): raise its text when validating; when packing (`validate` False), report
    it so the hook packs nothing for it."""
    if validate:
        raise Error(text)
    return True
