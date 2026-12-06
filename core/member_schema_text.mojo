# SPDX-License-Identifier: Apache-2.0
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
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)


def schema_repr_text(text: String) -> String:
    """Python's repr of a str: single quotes, or double quotes when it holds a single quote and no double one; a
    backslash and the chosen quote escaped."""
    var quote = String("'")
    if text.find("'") >= 0 and text.find('"') < 0:
        quote = String('"')
    var body = text.replace("\\", "\\\\")
    if quote == "'":
        body = body.replace("'", "\\'")
    return quote + body + quote


def schema_float_repr(x: Float64) -> String:
    """PYTHON'S repr(float) (afam1-e2 A1; spec C38): the shortest digits that read back as `x`, laid out as CPython's
    `float_repr` lays them ('r' mode): exponent form when the decimal point position `decpt` (x = 0.DIGITS *
    10**decpt) is <= -4 or > 16 ("1e-05", "1e+16", "1.5e+300"), else fixed with at least one fraction digit ("0.0001",
    "100.0", "0.30000000000000004"); "inf", "-inf", "nan", "-0.0". The DIGITS are Mojo's own shortest round-trip
    digits (`String(Float64)`, the stdlib's Dragonbox writer); only their layout is rewritten here, so the text does
    not depend on how Mojo lays a float out. One body for every {repr} / {str} / {repr_float} of a float and every
    core text that prints a float the Python door prints (spec Q1 is decided by core/tests/schema_reader_suite.mojo
    `float_repr_case`). Once per refusal text; never per row."""
    if x != x:
        return String("nan")
    if x - x != x - x:
        return String("inf") if x > 0.0 else String("-inf")
    if x == 0.0:
        return String("-0.0") if (bitcast[DType.uint64](x) >> UInt64(63)) != 0 else String("0.0")
    var negative = x < 0.0
    var magnitude = -x if negative else x
    var shown = String(magnitude)
    var src = shown.as_bytes()
    # the digits (no point), how many came before the point, and the written exponent
    var digits = List[UInt8]()
    var before = -1
    var exponent = 0
    var k = 0
    while k < len(src):  # small-loop(the characters of one formatted float)
        var b = src[k]
        if _is_digit(b):
            digits.append(b)
        elif b == 46:  # "."
            before = len(digits)
        elif b == 101 or b == 69:  # e / E
            var sign = 1
            k += 1
            if k < len(src) and (src[k] == 43 or src[k] == 45):
                sign = -1 if src[k] == 45 else 1
                k += 1
            var value = 0
            while k < len(src) and _is_digit(src[k]):  # small-loop(the exponent's digits)
                value = value * 10 + Int(src[k]) - 48
                k += 1
            exponent = sign * value
            break
        k += 1
    if before < 0:
        before = len(digits)
    var decpt = before + exponent
    # leading zeros move the point; trailing zeros are no digits
    var first = 0
    while first < len(digits) and digits[first] == 48:  # small-loop(the leading zeros of one float)
        first += 1
        decpt -= 1
    var last = len(digits)
    while last > first and digits[last - 1] == 48:  # small-loop(the trailing zeros of one float)
        last -= 1
    var d = String("")
    for i in range(first, last):  # small-loop(the significant digits of one float)
        d += chr(Int(digits[i]))
    var n = last - first
    var text = String("-") if negative else String("")
    if decpt <= -4 or decpt > 16:
        var e10 = decpt - 1
        text += String(d[byte=0:1])
        if n > 1:
            text += "." + String(d[byte=1:])
        text += "e-" if e10 < 0 else "e+"
        var a = -e10 if e10 < 0 else e10
        if a < 10:
            text += "0"
        text += String(a)
        return text
    if decpt <= 0:
        text += "0."
        for _ in range(-decpt):  # small-loop(the zeros after the point of one float)
            text += "0"
        return text + d
    if decpt >= n:
        text += d
        for _ in range(decpt - n):  # small-loop(the zeros before the point of one float)
            text += "0"
        return text + ".0"
    return text + String(d[byte=0:decpt]) + "." + String(d[byte=decpt:])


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
        return "'" + value.text + "'"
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
    return String("NoneType")


def schema_text_fill(text: String, repr_text: String, str_text: String, type_name: String,
                     estimator: String) -> String:
    """A refusal text with {repr} {str} {type} {estimator} filled from displays the caller holds."""
    return (text.replace("{repr}", repr_text).replace("{str}", str_text).replace("{type}", type_name)
        .replace("{estimator}", estimator))


def schema_text_format(text: String, value: SchemaValue, estimator: String) -> String:
    """A refusal text with its four common placeholders filled from the value."""
    return schema_text_fill(text, schema_text_repr(value), schema_text_str(value), schema_text_type(value), estimator)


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


def schema_infinity() -> Float64:
    var big = Float64(1.0e308)
    return big * 10.0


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
        parsed.number = schema_infinity() - schema_infinity()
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
    try:
        parsed.number = atof(kept)
        parsed.ok = True
    except:
        parsed.ok = False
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
