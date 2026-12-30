# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FLOAT AS TEXT AND A DECIMAL AS A FLOAT, EXACTLY, WITH NO IMPORT BUT THE STANDARD LIBRARY (moved unchanged out of
core/member_schema_text.mojo, 2026-12-14): Python's repr(float) (the shortest digits that read back as the same
binary64), repr(float32), format(x, '.<n>f'), format(x, 'g'), and the exact decimal -> binary64 reading those use.
A module that writes or reads a number this way (core/member_schema_text.mojo, which imports every name back so its
importers find them where they were; the forms test's stand-in library's record of a call) imports this leaf and
compiles none of the schema's types. Pure functions, no state.

THE ONE READER of a float64's text is here too (`decimal_read`, `decimal_float64`; lane w1182): a text that feeds a
computation, a saved file or a digest is read by it, never by the runtime's `atof` or the C library's `strtod`, and
written by the writers here, never by `String(x)`: the same bits and the same digits on every machine.

Cost: a value of a middle size is a few 128-bit integer steps each way; one with more than 19 digits, or beyond some
1e-9 .. 1e41, is exact arithmetic on lists of limbs. Serial by nature.
"""
from std.bit import bit_width
from std.memory import bitcast


def schema_infinity() -> Float64:
    var big = Float64(1.0e308)
    return big * 10.0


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


# ---- THE SHORT WAY (lane w1182): the same exact conversions in one 128-bit integer, for a decimal of at most 19 digits
# whose power of ten is within 10**-27 .. 10**27 (5**27 < 2**63). Nothing is estimated, so nothing is asked again: the
# value is held whole, w 5**e 2**e or w / 5**e / 2**e with its remainder, and rounded once, half to even (W. D. Clinger,
# "How to Read Floating Point Numbers Accurately", PLDI 1990: the exact integer algorithm; the shortest digits are the
# free-format printing of G. L. Steele and J. L. White, "How to Print Floating-Point Numbers Accurately", PLDI 1990).
# Every other decimal goes the long way above. No table, no float operation, no allocation.
comptime _FIVE_MOST = 27


def _pow5(n: Int) -> UInt64:
    var p = UInt64(1)
    for _ in range(n):  # small-loop(at most 27 factors)
        p = p * UInt64(5)
    return p


def _width128(p: UInt128) -> Int:
    """The bits of p (0 for 0)."""
    var high = (p >> UInt128(64)).cast[DType.uint64]()
    if high != UInt64(0):
        return 64 + Int(bit_width(high))
    return Int(bit_width(p.cast[DType.uint64]()))


def _rounded_binary64(p: UInt128, exp2: Int, more: Bool) -> Float64:
    """The binary64 nearest to (p + a rest) * 2**exp2, ties to even, p > 0; `more`: the rest is above 0 (and below 1), for
    a p of 64 bits or more. The value is a normal one (the caller's range)."""
    var width = _width128(p)
    var e = exp2
    var q: UInt64
    if width <= 53:
        q = p.cast[DType.uint64]() << UInt64(53 - width)
        e -= 53 - width
    else:
        var shift = width - 53
        var kept = p >> UInt128(shift)
        var rest = p - (kept << UInt128(shift))
        var half = UInt128(1) << UInt128(shift - 1)
        q = kept.cast[DType.uint64]()
        e += shift
        if rest > half or (rest == half and (more or (q & UInt64(1)) == UInt64(1))):
            q += UInt64(1)
            if q == _TWO_53:
                q = _HIDDEN_BIT
                e += 1
    return bitcast[DType.float64]((UInt64(e + 1075) << UInt64(52)) | (q - _HIDDEN_BIT))


def _short_binary64(w: UInt64, exp10: Int) -> Float64:
    """The binary64 nearest to w * 10**exp10, ties to even: w > 0, exp10 within -27 .. 27."""
    var wide = w.cast[DType.uint128]()
    if exp10 >= 0:
        return _rounded_binary64(wide * _pow5(exp10).cast[DType.uint128](), exp10, False)
    # w shifted to 127 bits over 5**k < 2**63: a quotient of at least 64 bits, so its rest decides ties alone
    var up = 127 - Int(bit_width(w))
    var num = wide << UInt128(up)
    var den = _pow5(-exp10).cast[DType.uint128]()
    var q = num // den
    return _rounded_binary64(q, exp10 - up, q * den != num)


def _decimal_binary64(digits: List[UInt8], first: Int, count: Int, exp10: Int) -> Float64:
    """The binary64 nearest to the integer of digits[first:first+count] (values 0..9) times 10**exp10."""
    if count <= 19 and exp10 >= -_FIVE_MOST and exp10 <= _FIVE_MOST:
        var w = UInt64(0)
        for i in range(first, first + count):  # small-loop(at most nineteen digits)
            w = w * UInt64(10) + UInt64(Int(digits[i]))
        return _short_binary64(w, exp10) if w != UInt64(0) else Float64(0.0)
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


def _is_number_digit(b: UInt8) -> Bool:
    return b >= 48 and b <= 57


def _spells(src: Span[UInt8, _], first: Int, last: Int, word: String) -> Bool:
    """Whether bytes first .. last are `word` (lower case letters), in any case."""
    var want = word.as_bytes()
    if last - first != len(want):
        return False
    for i in range(len(want)):  # small-loop(the letters of one word)
        if (src[first + i] | UInt8(32)) != want[i]:
            return False
    return True


def decimal_read(src: Span[UInt8, _], mut number: Float64, underscores: Bool = False) -> Bool:
    """The float64 the bytes `src` spell, into `number`, correctly rounded (nearest, ties to even; `_decimal_binary64`):
    spaces around it, a sign, then inf, infinity or nan in any case, or digits with an optional point and an optional
    exponent, at least one digit before the exponent. `underscores`: single ones between two digits too, as Python's
    float() takes them. False, and `number` as it was, for anything else."""
    var first = 0
    var last = len(src)
    while first < last and (src[first] == 32 or (src[first] >= 9 and src[first] <= 13)):  # small-loop(the leading spaces)
        first += 1
    while last > first and (src[last - 1] == 32 or (src[last - 1] >= 9 and src[last - 1] <= 13)):  # small-loop(the trailing)
        last -= 1
    var negative = False
    if first < last and (src[first] == 43 or src[first] == 45):
        negative = src[first] == 45
        first += 1
    if first == last:
        return False
    if _spells(src, first, last, String("inf")) or _spells(src, first, last, String("infinity")):
        number = -schema_infinity() if negative else schema_infinity()
        return True
    if _spells(src, first, last, String("nan")):
        # the one float64 NaN word, a bitcast constant: a computed one is the hardware's (x86-64: the sign bit set)
        number = bitcast[DType.float64](UInt64(0x7FF8000000000000))
        return True
    var seen = 0  # the mantissa's digits, and those from the first that is not 0
    var count = 0
    var w = UInt64(0)  # the first nineteen of the latter
    var after = 0  # the digits behind the point
    var point = False
    var at = first
    while at < last:  # small-loop(the characters of one number)
        var b = src[at]
        if _is_number_digit(b):
            seen += 1
            after += 1 if point else 0
            if count > 0 or b != 48:
                count += 1
                if count <= 19:
                    w = w * UInt64(10) + UInt64(Int(b) - 48)
        elif b == 46 and not point:
            point = True
        elif b == 95 and underscores:
            if at == first or not _is_number_digit(src[at - 1]) or at + 1 >= last or not _is_number_digit(src[at + 1]):
                return False
        else:
            break
        at += 1
    if seen == 0:
        return False
    var end = at
    var exponent = 0
    if at < last:
        if (src[at] | UInt8(32)) != 101:  # "e"
            return False
        at += 1
        var below = False
        if at < last and (src[at] == 43 or src[at] == 45):
            below = src[at] == 45
            at += 1
        if at >= last:
            return False
        var start = at
        while at < last:  # small-loop(the exponent's digits)
            var b = src[at]
            if _is_number_digit(b):
                if exponent < 100000000:  # past this every value is 0 or an infinity; the Int stays exact
                    exponent = exponent * 10 + Int(b) - 48
            elif not (b == 95 and underscores and at > start and _is_number_digit(src[at - 1]) and at + 1 < last
                      and _is_number_digit(src[at + 1])):
                return False
            at += 1
        if below:
            exponent = -exponent
    var exp10 = exponent - after
    var magnitude = Float64(0.0)
    if count > 0 and count <= 19 and exp10 >= -_FIVE_MOST and exp10 <= _FIVE_MOST:
        magnitude = _short_binary64(w, exp10)
    elif count > 0:
        var digits = List[UInt8](capacity=count)
        for i in range(first, end):  # small-loop(the characters of one number)
            if _is_number_digit(src[i]) and (len(digits) > 0 or src[i] != 48):
                digits.append(src[i] - 48)
        magnitude = _decimal_binary64(digits, 0, len(digits), exp10)
    number = -magnitude if negative else magnitude
    return True


def decimal_float64(text: String) raises -> Float64:
    """The float64 `text` spells (`decimal_read`); refused in Python's words when it spells none."""
    var number = Float64(0.0)
    if not decimal_read(text.as_bytes(), number):
        raise Error("ValueError: could not convert string to float: '" + text + "'")
    return number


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


def _reads_back[SINGLE: Bool, HALF: Bool = False](digits: List[UInt8], unit: Int, magnitude: Float64) -> Bool:
    """Whether digits * 10**unit is read as `magnitude`: as a float64, or (SINGLE) as the float32, (HALF) as the float16 it
    holds. The float32 is the nearest to the float64 the digits are read as; the two roundings differ from one only for a
    decimal within half a float64 ulp of the middle of two float32s and not on it."""
    var back = _decimal_binary64(digits, 0, len(digits), unit)
    comptime if HALF:
        return back.cast[DType.float16]() == magnitude.cast[DType.float16]()
    elif SINGLE:
        return back.cast[DType.float32]() == magnitude.cast[DType.float32]()
    else:
        return _same_bits(back, magnitude)


def _scaled_floor(m: UInt64, exp2: Int, p: Int, mut rest: Int) -> UInt64:
    """floor(m * 2**exp2 * 10**p), below 10**18, and what is left of it: -2 nothing, else -1, 0 or 1 as it is below, at or
    above one half. p within -27 .. 27, m below 2**53."""
    var num = m.cast[DType.uint128]()
    var den = UInt128(1)
    if p >= 0:
        num = num * _pow5(p).cast[DType.uint128]()
    else:
        den = _pow5(-p).cast[DType.uint128]()
    var shift = exp2 + p
    if shift >= 0:
        num = num << UInt128(shift)
    elif p >= 0:  # (a power of two alone: no division)
        var whole = num >> UInt128(-shift)
        var left = num - (whole << UInt128(-shift))
        var half = UInt128(1) << UInt128(-shift - 1)
        rest = -2 if left == UInt128(0) else (-1 if left < half else (0 if left == half else 1))
        return whole.cast[DType.uint64]()
    else:
        den = den << UInt128(-shift)
    var floor = num // den
    var left = num - floor * den
    var twice = left << UInt128(1)
    rest = -2 if left == UInt128(0) else (-1 if twice < den else (0 if twice == den else 1))
    return floor.cast[DType.uint64]()


def _short_names[SINGLE: Bool](w: UInt64, exp10: Int, magnitude: Float64) -> Bool:
    """`_reads_back` of the decimal w * 10**exp10."""
    var back = _short_binary64(w, exp10)
    comptime if SINGLE:
        return back.cast[DType.float32]() == magnitude.cast[DType.float32]()
    else:
        return _same_bits(back, magnitude)


def _short_digits[SINGLE: Bool](magnitude: Float64, mut decpt: Int, mut digits: List[UInt8]) -> Bool:
    """`_shortest_digits` the short way, for a normal value of a middle size (some 1e-9 to 1e41); False, and nothing
    written, for any other. The first digit count tried is 15 (a float32: 6), at which two decimals never name one value:
    a shorter decimal that names it is this one with its trailing zeros, so it is found here too."""
    var bits = bitcast[DType.uint64](magnitude)
    var biased = Int((bits >> UInt64(52)) & UInt64(0x7FF))
    if biased == 0:
        return False
    var m = (bits & (_HIDDEN_BIT - UInt64(1))) | _HIDDEN_BIT
    var exp2 = biased - 1075
    var fewest = 6 if SINGLE else 15
    var most = 9 if SINGLE else 17
    # 10**(point - 1) <= magnitude < 10**point: from the exponent (1233 / 4096 is log10(2)), at most one off
    var point = (((exp2 + 52) * 1233) >> 12) + 1
    if point < most - _FIVE_MOST + 1 or point > fewest + _FIVE_MOST - 1:
        return False
    var end = UInt64(1)
    for _ in range(fewest):  # small-loop(at most fifteen factors)
        end = end * UInt64(10)
    var rest = 0
    var low = _scaled_floor(m, exp2, fewest - point, rest)
    if low >= end:
        point += 1
    elif low < end // UInt64(10):
        point -= 1
    for k in range(fewest, most + 1):  # small-loop(at most four digit counts of one float)
        low = _scaled_floor(m, exp2, k - point, rest)
        var chosen = low
        if rest != -2:  # (else the value has only k digits: it is its own shortest form)
            var low_ok = _short_names[SINGLE](low, point - k, magnitude)
            var high_ok = _short_names[SINGLE](low + UInt64(1), point - k, magnitude)
            if not low_ok and not high_ok:
                end = end * UInt64(10)
                continue
            if high_ok and (not low_ok or rest > 0 or (rest == 0 and (low & UInt64(1)) == UInt64(1))):
                chosen = low + UInt64(1)
        decpt = point + 1 if chosen == end else point  # (99..9 + 1: one more digit before the point)
        while chosen % UInt64(10) == UInt64(0):  # small-loop(the trailing zeros of one float)
            chosen = chosen // UInt64(10)
        var turned = List[UInt8](capacity=18)
        while chosen != UInt64(0):  # small-loop(at most 17 digits)
            turned.append(UInt8(Int(chosen % UInt64(10))))
            chosen = chosen // UInt64(10)
        digits = List[UInt8](capacity=18)
        for i in range(len(turned) - 1, -1, -1):  # small-loop(at most 17 digits)
            digits.append(turned[i])
        return True
    return False


def _shortest_digits[SINGLE: Bool = False, HALF: Bool = False](magnitude: Float64, mut decpt: Int) -> List[UInt8]:
    """The shortest decimal digits that read back (correctly rounded) as `magnitude`, and of those the nearest to it
    (CPython's repr, David Gay's mode 0), no trailing zero; value 0.DIGITS * 10**decpt. For k = 1 .. 17 significant
    digits the two candidates are the k-digit truncation of the exact value and the next k-digit number above it;
    each is converted back exactly. The first k with a candidate that converts back wins; when both do, the nearer
    (a tie: the even one). Seventeen digits always read back, so the loop always ends with a result. A value of a middle
    size takes the short way to the same digits (`_short_digits`); a float16 (HALF: at most five digits) does not, whose
    small numbers have fewer bits than that way counts on."""
    comptime if not HALF:
        var short = List[UInt8]()
        if _short_digits[SINGLE](magnitude, decpt, short):
            return short^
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
        var low_ok = _reads_back[SINGLE, HALF](low_digits, unit, magnitude)
        var high_ok = _reads_back[SINGLE, HALF](high_digits, unit, magnitude)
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
    return _float_text[False](x)


def numpy_float32_str(x: Float32) -> String:
    """NumPy's str of a float32 (and its cast of a float32 array to text): `schema_float_repr`'s form with the shortest
    digits that read back as the float32, e.g. float32 0.1 -> "0.1"; exponent form below 1e-4 by the float32's own value."""
    return _float_text[True](x.cast[DType.float64]())


def _float_text[SINGLE: Bool](x: Float64) -> String:
    if x != x:
        return String("nan")
    if x - x != x - x:
        return String("inf") if x > 0.0 else String("-inf")
    var negative = (bitcast[DType.uint64](x) >> UInt64(63)) != UInt64(0)
    if x == 0.0:
        return String("-0.0") if negative else String("0.0")
    var magnitude = -x if negative else x
    var decpt = 0
    var digits = _shortest_digits[SINGLE](magnitude, decpt)
    var exponent = decpt <= -4 or decpt > 16
    comptime if SINGLE:
        # NumPy compares the float32 itself with 1e-4, and the one written 0.0001 lies below it: "1e-04"
        exponent = exponent or magnitude < 1e-4
    return _laid_out(digits, decpt, negative, exponent)


def numpy_scalar_text(x: Float64, width: Int, most_fixed: Float64) -> String:
    """NumPy's scalar notation of a float of `width` bytes (2, 4 or 8), `x` its value widened: the shortest digits that read
    back as it, d.ddde+XX when the value itself is below 1e-4 or at least `most_fixed` (which NumPy's versions and widths
    set apart: core/sequence_array_format.mojo, core/native_archive_scalar_text.mojo), else with a point and at least one
    digit behind it. "nan", "inf", "-inf", "0.0", "-0.0"."""
    if x != x:
        return String("nan")
    if x - x != x - x:
        return String("inf") if x > 0.0 else String("-inf")
    var negative = (bitcast[DType.uint64](x) >> UInt64(63)) != UInt64(0)
    if x == 0.0:
        return String("-0.0") if negative else String("0.0")
    var magnitude = -x if negative else x
    var decpt = 0
    var digits: List[UInt8]
    if width == 2:
        digits = _shortest_digits[False, True](magnitude, decpt)
    elif width == 4:
        digits = _shortest_digits[True](magnitude, decpt)
    else:
        digits = _shortest_digits[False](magnitude, decpt)
    return _laid_out(digits, decpt, negative, magnitude < 1e-4 or magnitude >= most_fixed)


def _laid_out(digits: List[UInt8], decpt: Int, negative: Bool, exponent: Bool) -> String:
    """0.DIGITS * 10**decpt with its sign: "d.ddde+XX" (`exponent`), else with a point and a digit or more behind it."""
    var n = len(digits)
    var text = String("-") if negative else String("")
    if exponent:
        return text + _exponent_text(digits, n, decpt - 1)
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


def _rounded_digits(magnitude: Float64, precision: Int, mut decpt: Int) -> List[UInt8]:
    """The exact value of a finite positive double rounded half to even to `precision` significant digits: that many
    digits, with `decpt` set so that the value is 0.DIGITS * 10**decpt."""
    var exact = _float_exact_digits(magnitude, decpt)
    var kept = List[UInt8]()
    for i in range(precision):  # small-loop(the significant digits of one float)
        kept.append(exact[i] if i < len(exact) else UInt8(0))
    var half = _rest_against_half(exact, precision)
    if half > 0 or (half == 0 and (Int(kept[precision - 1]) % 2) == 1):
        var i = precision - 1
        while i >= 0:  # small-loop(the carry over those digits)
            if kept[i] == UInt8(9):
                kept[i] = UInt8(0)
                i -= 1
            else:
                kept[i] = kept[i] + UInt8(1)
                break
        if i < 0:
            kept[0] = UInt8(1)  # 999999.5 rounds to 1000000: one more digit before the point
            decpt += 1
    return kept^


def _exponent_text(digits: List[UInt8], n: Int, e10: Int) -> String:
    """The first n digits as "d.ddde+XX", the exponent of at least two digits."""
    var text = _digit_text(digits, 0, 1)
    if n > 1:
        text += "." + _digit_text(digits, 1, n)
    text += "e-" if e10 < 0 else "e+"
    var a = -e10 if e10 < 0 else e10
    if a < 10:
        text += "0"
    return text + String(a)


def schema_float_e(x: Float64, places: Int) -> String:
    """Python's '%.<places>e' (lane w734a: scikit-learn's graphical_lasso warning, '%.3e'): the exact binary value
    rounded half to even to places + 1 significant digits, "1.049e-01"; "nan", "inf", "-inf", "0.000e+00". Integer
    arithmetic only. Once per notice text."""
    if x != x:
        return String("nan")
    if x - x != x - x:
        return String("inf") if x > 0.0 else String("-inf")
    var negative = (bitcast[DType.uint64](x) >> UInt64(63)) != UInt64(0)
    var text = String("-") if negative else String("")
    if x == 0.0:
        return text + _exponent_text(List[UInt8](length=places + 1, fill=UInt8(0)), places + 1, 0)
    var decpt = 0
    var kept = _rounded_digits(-x if negative else x, places + 1, decpt)
    return text + _exponent_text(kept, places + 1, decpt - 1)


def schema_float_g(x: Float64, precision: Int = 6) -> String:
    """PYTHON'S format(x, '.<precision>g') (lane RECONCILE: the GaussianProcessRegressor ridge notice's words,
    core/member_notice_text.mojo): the exact binary value rounded half to even to `precision` significant digits, laid out
    in exponent form "d.ddddde+XX" (at least two exponent digits) when the decimal exponent is below -4 or at least it,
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
    var kept = _rounded_digits(magnitude, precision, decpt)
    var e10 = decpt - 1
    var n = precision
    while n > 1 and kept[n - 1] == UInt8(0):  # small-loop(the trailing zeros of those digits)
        n -= 1
    if e10 < -4 or e10 >= precision:
        return text + _exponent_text(kept, n, e10)
    if e10 < 0:
        text += "0."
        for _ in range(-e10 - 1):  # small-loop(the zeros after the point: at most three)
            text += "0"
        return text + _digit_text(kept, 0, n)
    var whole = e10 + 1
    if n <= whole:
        return text + _digit_text(kept, 0, whole)
    return text + _digit_text(kept, 0, whole) + "." + _digit_text(kept, whole, n)
