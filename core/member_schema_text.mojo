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
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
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


# ---- C38: exact decimal <-> binary64 conversion, integer arithmetic only (lane CFIX-2, 2026-12-06)
#
# The first core-only run printed repr(0.1 + 0.2) as "0.3": the old formatter took its digits from Mojo's
# `String(Float64)`. Nothing here reads how Mojo prints or parses a float. A nonnegative exact integer is a
# List[UInt64] of 32-bit limbs, least significant first, with no high zero limb (zero is the empty list); every
# product limb * limb + carry stays below 2**64. Cost: once per refusal text or numeric string; never per row.


comptime _LIMB_MASK = UInt64(0xFFFFFFFF)
comptime _LIMB_BASE = UInt64(0x100000000)
comptime _HIDDEN_BIT = UInt64(0x10000000000000)  # 2**52
comptime _TWO_53 = UInt64(0x20000000000000)  # 2**53


def _big_trim(mut a: List[UInt64]):
    while len(a) > 0 and a[len(a) - 1] == UInt64(0):  # small-loop(the high zero limbs of one exact integer)
        _ = a.pop()


def _big_of(v: UInt64) -> List[UInt64]:
    var a = List[UInt64]()
    a.append(v & _LIMB_MASK)
    a.append(v >> UInt64(32))
    _big_trim(a)
    return a^


def _big_mul_small(mut a: List[UInt64], f: UInt64):
    """a *= f, for f < 2**32."""
    var carry = UInt64(0)
    for i in range(len(a)):  # small-loop(the limbs of one exact integer)
        var t = a[i] * f + carry
        a[i] = t & _LIMB_MASK
        carry = t >> UInt64(32)
    if carry != UInt64(0):
        a.append(carry)
    _big_trim(a)


def _big_add_small(mut a: List[UInt64], v: UInt64):
    """a += v, for v < 2**32."""
    var carry = v
    var i = 0
    while carry != UInt64(0):  # small-loop(the limbs one carry runs through)
        if i == len(a):
            a.append(carry)
            return
        var t = a[i] + carry
        a[i] = t & _LIMB_MASK
        carry = t >> UInt64(32)
        i += 1


def _big_mul_pow10(mut a: List[UInt64], n: Int):
    """a *= 10**n, n >= 0."""
    var left = n
    while left >= 9:  # small-loop(the nine-digit steps of one power of ten)
        _big_mul_small(a, UInt64(1000000000))
        left -= 9
    var f = UInt64(1)
    for _ in range(left):  # small-loop(at most eight digits)
        f = f * UInt64(10)
    if f != UInt64(1):
        _big_mul_small(a, f)


def _big_mul_pow5(mut a: List[UInt64], n: Int):
    """a *= 5**n, n >= 0 (5**13 = 1220703125 < 2**32)."""
    var left = n
    while left >= 13:  # small-loop(the steps of one power of five)
        _big_mul_small(a, UInt64(1220703125))
        left -= 13
    var f = UInt64(1)
    for _ in range(left):  # small-loop(at most twelve factors)
        f = f * UInt64(5)
    if f != UInt64(1):
        _big_mul_small(a, f)


def _big_shl(a: List[UInt64], bits: Int) -> List[UInt64]:
    """a * 2**bits, bits >= 0."""
    var limbs = bits // 32
    var rest = bits % 32
    var r = List[UInt64](capacity=len(a) + limbs + 1)
    for _ in range(limbs):  # small-loop(the whole zero limbs of one shift)
        r.append(UInt64(0))
    if rest == 0:
        for i in range(len(a)):  # small-loop(the limbs of one exact integer)
            r.append(a[i])
    else:
        var carry = UInt64(0)
        for i in range(len(a)):  # small-loop(the limbs of one exact integer)
            var t = (a[i] << UInt64(rest)) | carry
            r.append(t & _LIMB_MASK)
            carry = t >> UInt64(32)
        if carry != UInt64(0):
            r.append(carry)
    _big_trim(r)
    return r^


def _big_cmp(a: List[UInt64], b: List[UInt64]) -> Int:
    """-1, 0 or 1 as a <, ==, > b (both trimmed)."""
    if len(a) != len(b):
        return 1 if len(a) > len(b) else -1
    var i = len(a) - 1
    while i >= 0:  # small-loop(the limbs of one exact integer)
        if a[i] != b[i]:
            return 1 if a[i] > b[i] else -1
        i -= 1
    return 0


def _big_sub(mut a: List[UInt64], b: List[UInt64]):
    """a -= b, for a >= b."""
    var borrow = UInt64(0)
    for i in range(len(a)):  # small-loop(the limbs of one exact integer)
        var take = borrow
        if i < len(b):
            take = take + b[i]
        if a[i] >= take:
            a[i] = a[i] - take
            borrow = UInt64(0)
        else:
            a[i] = a[i] + _LIMB_BASE - take
            borrow = UInt64(1)
    _big_trim(a)


def _big_bitlen(a: List[UInt64]) -> Int:
    if len(a) == 0:
        return 0
    var top = a[len(a) - 1]
    var n = 0
    while top != UInt64(0):  # small-loop(the bits of one limb)
        top = top >> UInt64(1)
        n += 1
    return (len(a) - 1) * 32 + n


def _big_div_small(mut a: List[UInt64], d: UInt64) -> UInt64:
    """a //= d in place, for 0 < d <= 2**30; returns a % d."""
    var rem = UInt64(0)
    var i = len(a) - 1
    while i >= 0:  # small-loop(the limbs of one exact integer)
        var cur = (rem << UInt64(32)) | a[i]
        a[i] = cur // d
        rem = cur % d
        i -= 1
    _big_trim(a)
    return rem


def _big_digits(var a: List[UInt64]) -> List[UInt8]:
    """The decimal digits of a (values 0..9), most significant first, no leading zero; empty for 0."""
    var chunks = List[UInt64]()
    while len(a) > 0:  # small-loop(the nine-digit chunks of one exact integer)
        chunks.append(_big_div_small(a, UInt64(1000000000)))
    var digits = List[UInt8]()
    var leading = True
    var j = len(chunks) - 1
    while j >= 0:  # small-loop(the chunks, most significant first)
        var c = chunks[j]
        var nine = List[UInt8](length=9, fill=UInt8(0))
        var p = 8
        while p >= 0:  # small-loop(the nine digits of one chunk)
            nine[p] = UInt8(Int(c % UInt64(10)))
            c = c // UInt64(10)
            p -= 1
        for q in range(9):  # small-loop(the nine digits of one chunk)
            if leading and nine[q] == UInt8(0):
                continue
            leading = False
            digits.append(nine[q])
        j -= 1
    return digits^


def _big_quotient(var a: List[UInt64], b: List[UInt64], mut rem: List[UInt64]) -> UInt64:
    """floor(a / b) and rem = a mod b, for a quotient below 2**55 (binary long division)."""
    var q = UInt64(0)
    var bit = 54
    while bit >= 0:  # small-loop(the 55 quotient bits)
        var t = _big_shl(b, bit)
        if _big_cmp(a, t) >= 0:
            _big_sub(a, t)
            q = q | (UInt64(1) << UInt64(bit))
        bit -= 1
    rem = a^
    return q


def _scaled_quotient(num: List[UInt64], den: List[UInt64], s: Int, mut rem: List[UInt64],
                     mut divisor: List[UInt64]) -> UInt64:
    """floor(num * 2**s / den), with the remainder and the divisor it is a remainder of."""
    if s >= 0:
        divisor = den.copy()
        return _big_quotient(_big_shl(num, s), den, rem)
    divisor = _big_shl(den, -s)
    return _big_quotient(num.copy(), divisor, rem)


def _exact_binary64(var d: List[UInt64], ndigits: Int, exp10: Int) -> Float64:
    """The binary64 nearest to d * 10**exp10, ties to even (IEEE round-to-nearest, as Python's float() reads a
    decimal); d >= 0 with `ndigits` decimal digits. Exact: d * 10**exp10 is held as num / den and the 53-bit
    significand is an integer quotient whose remainder decides the rounding; no float operation is used."""
    if len(d) == 0:
        return Float64(0.0)
    if exp10 + ndigits > 310:  # the value is at least 10**309: beyond the largest double
        return schema_infinity()
    if exp10 + ndigits < -330:  # the value is below 10**-330: under half the smallest subnormal
        return Float64(0.0)
    var num = d^
    var den = _big_of(UInt64(1))
    if exp10 >= 0:
        _big_mul_pow10(num, exp10)
    else:
        _big_mul_pow10(den, -exp10)
    # num / den lies in (2**(t-1), 2**(t+1)); scaled by 2**(53-t) its floor lies in [2**52, 2**54)
    var t = _big_bitlen(num) - _big_bitlen(den)
    var s = 53 - t
    var rem = List[UInt64]()
    var divisor = List[UInt64]()
    var q = _scaled_quotient(num, den, s, rem, divisor)
    if q >= _TWO_53:
        s -= 1
    if s > 1074:  # a subnormal: the significand's unit is 2**-1074
        s = 1074
    q = _scaled_quotient(num, den, s, rem, divisor)
    var twice = _big_shl(rem, 1)
    var c = _big_cmp(twice, divisor)
    if c > 0 or (c == 0 and (q & UInt64(1)) == UInt64(1)):
        q += UInt64(1)
        if q == _TWO_53:
            q = _HIDDEN_BIT
            s -= 1
    var bits = q
    if q >= _HIDDEN_BIT:
        var biased = 1075 - s
        if biased >= 2047:
            return schema_infinity()
        bits = (UInt64(biased) << UInt64(52)) | (q - _HIDDEN_BIT)
    return bitcast[DType.float64](bits)


def _decimal_binary64(digits: List[UInt8], first: Int, count: Int, exp10: Int) -> Float64:
    """The binary64 nearest to the integer of digits[first:first+count] (values 0..9) times 10**exp10."""
    var d = List[UInt64]()
    var k = first
    var end = first + count
    while k < end:  # small-loop(the nine-digit chunks of one decimal)
        var take = end - k if end - k < 9 else 9
        var chunk = UInt64(0)
        var f = UInt64(1)
        for i in range(k, k + take):  # small-loop(at most nine digits)
            chunk = chunk * UInt64(10) + UInt64(Int(digits[i]))
            f = f * UInt64(10)
        _big_mul_small(d, f)
        _big_add_small(d, chunk)
        k += take
    return _exact_binary64(d^, count, exp10)


def _same_bits(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


def _float_exact_digits(magnitude: Float64, mut decpt: Int) -> List[UInt8]:
    """All decimal digits of a finite positive double's exact value (at most 767), with `decpt` set so that the
    value is 0.DIGITS * 10**decpt. x = m * 2**e2 exactly; for e2 < 0 that is m * 5**-e2 * 10**e2."""
    var bits = bitcast[DType.uint64](magnitude)
    var biased = Int((bits >> UInt64(52)) & UInt64(0x7FF))
    var m = bits & (_HIDDEN_BIT - UInt64(1))
    var e2 = -1074
    if biased != 0:
        m = m | _HIDDEN_BIT
        e2 = biased - 1075
    var exact = _big_of(m)
    var exp10 = 0
    if e2 >= 0:
        exact = _big_shl(exact, e2)
    else:
        _big_mul_pow5(exact, -e2)
        exp10 = e2
    var digits = _big_digits(exact^)
    decpt = len(digits) + exp10
    return digits^


def _rest_against_half(digits: List[UInt8], k: Int) -> Int:
    """-1, 0 or 1 as the digits after the first k, read as a fraction, are below, at or above one half."""
    if k >= len(digits):
        return -1
    if digits[k] != UInt8(5):
        return 1 if digits[k] > UInt8(5) else -1
    for i in range(k + 1, len(digits)):  # small-loop(the digits of one exact float value)
        if digits[i] != UInt8(0):
            return 1
    return 0


def _small_digits(v: UInt64) -> List[UInt8]:
    return _big_digits(_big_of(v))


def _shortest_digits(magnitude: Float64, mut decpt: Int) -> List[UInt8]:
    """The shortest decimal digits that read back (correctly rounded) as `magnitude`, and of those the nearest to it
    (CPython's repr, David Gay's mode 0), no trailing zero; value 0.DIGITS * 10**decpt. For k = 1 .. 17 significant
    digits the two candidates are the k-digit truncation of the exact value and the next k-digit number above it;
    each is converted back exactly. The first k with a candidate that converts back wins; when both do, the nearer
    (a tie: the even one). Seventeen digits always read back, so the loop always ends with a result."""
    var exact = _float_exact_digits(magnitude, decpt)
    var chosen = List[UInt8]()
    for k in range(1, 18):  # small-loop(at most 17 digit counts of one float)
        if k >= len(exact):
            chosen = exact.copy()
            break
        if _rest_against_half(exact, k) == -1:
            var nonzero = False
            for i in range(k, len(exact)):  # small-loop(the digits of one exact float value)
                if exact[i] != UInt8(0):
                    nonzero = True
                    break
            if not nonzero:  # the value has only k significant digits: it is its own shortest form
                chosen = List[UInt8](capacity=k)
                for i in range(k):  # small-loop(at most 17 digits)
                    chosen.append(exact[i])
                break
        var low = UInt64(0)
        for i in range(k):  # small-loop(at most 17 digits)
            low = low * UInt64(10) + UInt64(Int(exact[i]))
        var high = low + UInt64(1)
        var unit = decpt - k  # a candidate P stands for P * 10**unit
        var low_digits = _small_digits(low)
        var high_digits = _small_digits(high)
        var low_ok = _same_bits(_decimal_binary64(low_digits, 0, len(low_digits), unit), magnitude)
        var high_ok = _same_bits(_decimal_binary64(high_digits, 0, len(high_digits), unit), magnitude)
        if not low_ok and not high_ok:
            continue
        var take_high = high_ok
        if low_ok and high_ok:
            var half = _rest_against_half(exact, k)
            take_high = half > 0 or (half == 0 and (low & UInt64(1)) == UInt64(1))
        if take_high:
            if len(high_digits) > k:  # 99..9 + 1: one more digit before the point
                decpt += 1
            chosen = high_digits^
        else:
            chosen = low_digits^
        break
    if len(chosen) == 0:  # unreachable (17 digits always read back); the 17-digit truncation keeps a result
        for i in range(17 if len(exact) > 17 else len(exact)):  # small-loop(at most 17 digits)
            chosen.append(exact[i])
    while len(chosen) > 1 and chosen[len(chosen) - 1] == UInt8(0):  # small-loop(the trailing zeros of one float)
        _ = chosen.pop()
    return chosen^


def _digit_text(digits: List[UInt8], first: Int, end: Int) -> String:
    var text = String("")
    for i in range(first, end):  # small-loop(the digits of one float)
        text += chr(Int(digits[i]) + 48)
    return text


def schema_float_repr(x: Float64) -> String:
    """PYTHON'S repr(float) (afam1-e2 A1; spec C38): the shortest digits that read back as `x` (and of those the
    nearest), laid out as CPython's `float_repr` lays them ('r' mode): exponent form when the decimal point
    position `decpt` (x = 0.DIGITS * 10**decpt) is <= -4 or > 16 ("1e-05", "1e+16", "1.5e+300", at least two
    exponent digits), else fixed with at least one fraction digit ("0.0001", "100.0", "0.30000000000000004");
    "inf", "-inf", "nan", "-0.0". The digits come from the exact binary value by integer arithmetic and are checked
    by an exact conversion back (`_shortest_digits`): nothing depends on how Mojo prints or parses a float. One body
    for every {repr} / {str} / {repr_float} of a float and every core text that prints a float the Python door
    prints (core/tests/schema_reader_suite.mojo `float_repr_case`). Once per refusal text; never per row."""
    if x != x:
        return String("nan")
    if x - x != x - x:
        return String("inf") if x > 0.0 else String("-inf")
    var negative = (bitcast[DType.uint64](x) >> UInt64(63)) != UInt64(0)
    if x == 0.0:
        return String("-0.0") if negative else String("0.0")
    var magnitude = -x if negative else x
    var decpt = 0
    var digits = _shortest_digits(magnitude, decpt)
    var n = len(digits)
    var text = String("-") if negative else String("")
    if decpt <= -4 or decpt > 16:
        var e10 = decpt - 1
        text += _digit_text(digits, 0, 1)
        if n > 1:
            text += "." + _digit_text(digits, 1, n)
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
        return text + _digit_text(digits, 0, n)
    if decpt >= n:
        text += _digit_text(digits, 0, n)
        for _ in range(decpt - n):  # small-loop(the zeros before the point of one float)
            text += "0"
        return text + ".0"
    return text + _digit_text(digits, 0, decpt) + "." + _digit_text(digits, decpt, n)


def schema_float32_repr(x: Float32) -> String:
    """Python's repr(float(np.float32(x))): the float64 repr of the float32's exact value (widening is exact), e.g.
    float32 0.1 -> "0.10000000149011612"."""
    return schema_float_repr(x.cast[DType.float64]())


def schema_float_fixed(x: Float64, places: Int) -> String:
    """Python's format(x, '.<places>f') ('%.<places>f'): the exact binary value rounded to `places` decimals, half
    to even on an exact tie (CPython's correctly rounded dtoa mode 3); "nan", "inf", "-inf"; the sign is kept when
    the rounded value is zero ("-0.000"), as Python keeps it. Integer arithmetic only."""
    if x != x:
        return String("nan")
    if x - x != x - x:
        return String("inf") if x > 0.0 else String("-inf")
    var negative = (bitcast[DType.uint64](x) >> UInt64(63)) != UInt64(0)
    var magnitude = -x if negative else x
    var keep = List[UInt8]()  # the digits of round(|x| * 10**places), most significant first
    if magnitude != 0.0:
        var decpt = 0
        var exact = _float_exact_digits(magnitude, decpt)
        var k = decpt + places  # how many exact digits stand before the rounding position
        if k >= 0:
            var low = List[UInt64]()
            for i in range(k):  # small-loop(the kept digits of one float)
                _big_mul_small(low, UInt64(10))
                _big_add_small(low, UInt64(Int(exact[i])) if i < len(exact) else UInt64(0))
            var half = _rest_against_half(exact, k) if k < len(exact) else -1
            var last_odd = k > 0 and k <= len(exact) and (Int(exact[k - 1]) % 2) == 1
            if half > 0 or (half == 0 and last_odd):
                _big_add_small(low, UInt64(1))
            keep = _big_digits(low^)
        # k < 0: |x| < 0.5 * 10**-places (its first digit lies past the rounding position): it rounds to zero
    var text = String("-") if negative else String("")
    if len(keep) <= places:
        text += "0"
        if places > 0:
            text += "."
            for _ in range(places - len(keep)):  # small-loop(the leading fraction zeros of one float)
                text += "0"
            text += _digit_text(keep, 0, len(keep))
        return text
    text += _digit_text(keep, 0, len(keep) - places)
    if places > 0:
        text += "." + _digit_text(keep, len(keep) - places, len(keep))
    return text


def schema_float_g(x: Float64) -> String:
    """PYTHON'S format(x, 'g') (precision 6; lane RECONCILE: the GaussianProcessRegressor ridge notice's words,
    core/member_notice_text.mojo): the exact binary value rounded half to even to 6 significant digits, laid out in
    exponent form "d.ddddde+XX" (at least two exponent digits) when the decimal exponent is below -4 or at least 6,
    else in fixed form, with trailing zeros and a bare point removed ("0.001", "1e-05", "100", "1.23457e+08");
    "nan", "inf", "-inf", "0", "-0". Integer arithmetic only, as `schema_float_fixed`. Once per notice text."""
    if x != x:
        return String("nan")
    if x - x != x - x:
        return String("inf") if x > 0.0 else String("-inf")
    var negative = (bitcast[DType.uint64](x) >> UInt64(63)) != UInt64(0)
    var text = String("-") if negative else String("")
    if x == 0.0:
        return text + "0"
    var magnitude = -x if negative else x
    var decpt = 0
    var exact = _float_exact_digits(magnitude, decpt)
    var precision = 6
    var kept = List[UInt8]()
    for i in range(precision):  # small-loop(six significant digits)
        kept.append(exact[i] if i < len(exact) else UInt8(0))
    var half = _rest_against_half(exact, precision)
    if half > 0 or (half == 0 and (Int(kept[precision - 1]) % 2) == 1):
        var i = precision - 1
        while i >= 0:  # small-loop(the carry over six digits)
            if kept[i] == UInt8(9):
                kept[i] = UInt8(0)
                i -= 1
            else:
                kept[i] = kept[i] + UInt8(1)
                break
        if i < 0:
            kept[0] = UInt8(1)  # 999999.5 rounds to 1000000: one more digit before the point
            decpt += 1
    var e10 = decpt - 1
    var n = precision
    while n > 1 and kept[n - 1] == UInt8(0):  # small-loop(the trailing zeros of six digits)
        n -= 1
    if e10 < -4 or e10 >= precision:
        text += _digit_text(kept, 0, 1)
        if n > 1:
            text += "." + _digit_text(kept, 1, n)
        text += "e-" if e10 < 0 else "e+"
        var a = -e10 if e10 < 0 else e10
        if a < 10:
            text += "0"
        return text + String(a)
    if e10 < 0:
        text += "0."
        for _ in range(-e10 - 1):  # small-loop(the zeros after the point: at most three)
            text += "0"
        return text + _digit_text(kept, 0, n)
    var whole = e10 + 1
    if n <= whole:
        return text + _digit_text(kept, 0, whole)
    return text + _digit_text(kept, 0, whole) + "." + _digit_text(kept, whole, n)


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
