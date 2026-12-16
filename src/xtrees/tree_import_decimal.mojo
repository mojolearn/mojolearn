# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Correctly rounded decimal to binary conversion for the imported tree models
(lane shap-interact-1, 2026-11-29; xtrees/tree_import.mojo). Replaces the
standard library's `atof` on the import path: the rule is written here, in
Mojo, with no C library call and no locale, so every host reads the same bits.

THE RULE. `imp_decimal_to_f64` returns the float64 nearest to the decimal
number written in bytes [a, b), ties to even; `imp_decimal_to_f32` returns
the float32 nearest to it DIRECTLY (one rounding, never decimal -> float64 ->
float32, whose second rounding can move a value that lies near a float32
midpoint). Hence a shortest round-trip decimal of a float32 (what XGBoost
writes) reads back as that float32, and one of a float64 (LightGBM's `%.17g`)
as that float64, on every host. Subnormals round correctly; a magnitude
beyond the format's largest finite value rounds to infinity as IEEE 754
requires; `nan`, `inf` and `infinity` (any case, signed) are read as such.

THE METHOD. The digits D (an integer) and the decimal exponent E give
value = D * 10^E.
  * Fast path (Clinger 1990): D < 2^53 and |E| <= 22 make D and 10^|E| exact
    float64s, so one IEEE multiply or divide is the correctly rounded float64.
    For float32 that float64 is rounded once more ONLY when the second
    rounding cannot err: the float64 is exact (E >= 0 and D * 10^E < 2^53),
    or it does not lie exactly on a float32 rounding boundary (its low 29
    mantissa bits are not 1 followed by 28 zeros) and is a normal float32
    magnitude. Every other case takes the exact path.
  * Exact path: big integers N = D * 10^max(E, 0) and M = 10^max(-E, 0);
    q = floor(N * 2^s / M) with s chosen so that q holds p + 2 bits (p = 53
    or 24), the remainder's nonzero-ness the sticky bit; one round to nearest
    even of q's top p bits (fewer for a subnormal, with every shifted-out bit
    kept in the sticky bit). At most 800 significant digits are kept; a
    nonzero tail beyond them is kept as one more nonzero digit, which decides
    every rounding the full tail decides (a float64 midpoint has at most 767
    significant digits).
SERIAL BY NATURE: one number is one left-to-right scan; the loaders call this
once per number of a model, never per prediction."""
from std.math import nan, inf
from std.memory import bitcast

comptime _MAX_DIGITS = 800
comptime _P64 = 53
comptime _P32 = 24


# ---------------------------------------------------------- big integers --
# Little-endian base-2^32 limbs, no high zero limb (zero is the empty list).

def _norm(mut a: List[UInt32]):
    while len(a) > 0 and a[len(a) - 1] == 0:
        _ = a.pop()


def _mul_small(mut a: List[UInt32], m: UInt32):
    var carry = UInt64(0)
    for i in range(len(a)):  # driver-loop: over one number's limbs (parse, once per number)
        var t = UInt64(a[i]) * UInt64(m) + carry
        a[i] = UInt32(t & 0xFFFFFFFF)
        carry = t >> 32
    if carry != 0:
        a.append(UInt32(carry))


def _add_small(mut a: List[UInt32], v: UInt32):
    var carry = UInt64(v)
    var i = 0
    while carry != 0:  # driver-loop: over one number's limbs (parse, once per number)
        if i == len(a):
            a.append(UInt32(carry))
            return
        var t = UInt64(a[i]) + carry
        a[i] = UInt32(t & 0xFFFFFFFF)
        carry = t >> 32
        i += 1


def _mul_pow10(mut a: List[UInt32], e: Int):
    var left = e
    while left >= 9:  # driver-loop: over one number's decimal exponent (parse)
        _mul_small(a, 1000000000)
        left -= 9
    var m = UInt32(1)
    for _ in range(left):  # small-loop(at most 8 decimal places)
        m *= 10
    if m != 1:
        _mul_small(a, m)


def _bitlen(a: List[UInt32]) -> Int:
    if len(a) == 0:
        return 0
    var top = a[len(a) - 1]
    var b = 0
    while top != 0:  # small-loop(at most 32 bits)
        top >>= 1
        b += 1
    return (len(a) - 1) * 32 + b


def _shl(a: List[UInt32], s: Int) -> List[UInt32]:
    var out = List[UInt32]()
    if len(a) == 0:
        return out^
    var words = s // 32
    var bits = s % 32
    for _ in range(words):  # driver-loop: over one number's limbs (parse)
        out.append(0)
    var carry = UInt32(0)
    for i in range(len(a)):  # driver-loop: over one number's limbs (parse)
        if bits == 0:
            out.append(a[i])
        else:
            out.append((a[i] << UInt32(bits)) | carry)
            carry = a[i] >> UInt32(32 - bits)
    if carry != 0:
        out.append(carry)
    return out^


def _shr1(mut a: List[UInt32]):
    for i in range(len(a)):  # driver-loop: over one number's limbs (parse)
        var hi = a[i + 1] & 1 if i + 1 < len(a) else UInt32(0)
        a[i] = (a[i] >> 1) | (hi << 31)
    _norm(a)


def _cmp(a: List[UInt32], b: List[UInt32]) -> Int:
    if len(a) != len(b):
        return 1 if len(a) > len(b) else -1
    var i = len(a) - 1
    while i >= 0:  # driver-loop: over one number's limbs (parse)
        if a[i] != b[i]:
            return 1 if a[i] > b[i] else -1
        i -= 1
    return 0


def _sub(mut a: List[UInt32], b: List[UInt32]):
    """a -= b (a >= b)."""
    var borrow = Int64(0)
    for i in range(len(a)):  # driver-loop: over one number's limbs (parse)
        var t = Int64(a[i]) - borrow - (Int64(b[i]) if i < len(b) else Int64(0))
        if t < 0:
            t += Int64(1) << 32
            borrow = 1
        else:
            borrow = 0
        a[i] = UInt32(t)
    _norm(a)


# --------------------------------------------------------------- the scan --

struct _Decimal(Movable):
    """The scanned number: sign, kind (0 finite, 1 nan, 2 inf), significant
    digits (no leading zeros; empty for zero) and the exponent E of
    value = digits * 10^E."""
    var neg: Bool
    var kind: Int
    var digits: List[UInt8]
    var exp10: Int

    def __init__(out self):
        self.neg = False
        self.kind = 0
        self.digits = List[UInt8]()
        self.exp10 = 0


def _lower(c: UInt8) -> UInt8:
    return c + 32 if c >= 65 and c <= 90 else c


def _word_is(text: String, i: Int, b: Int, word: String) -> Bool:
    var bs = text.as_bytes()
    var w = word.as_bytes()
    if b - i != len(w):
        return False
    for j in range(len(w)):  # small-loop(a short word)
        if _lower(bs[i + j]) != w[j]:
            return False
    return True


def _scan(text: String, a: Int, b: Int) raises -> _Decimal:
    var bs = text.as_bytes()
    var r = _Decimal()
    var i = a
    if i < b and (bs[i] == 45 or bs[i] == 43):
        r.neg = bs[i] == 45
        i += 1
    if i < b and not (bs[i] >= 48 and bs[i] <= 57) and bs[i] != 46:
        if _word_is(text, i, b, "nan"):
            r.kind = 1
            return r^
        if _word_is(text, i, b, "inf") or _word_is(text, i, b, "infinity"):
            r.kind = 2
            return r^
        raise Error("ValueError: imported model: not a number: " + String(StringSlice(unsafe_from_utf8=bs[a:b])))
    var seen = False
    var point = False
    var dropped_nonzero = False
    var after_point = 0
    var dropped = 0
    while i < b:  # driver-loop: over one number's characters (parse)
        var c = bs[i]
        if c == 46:
            if point:
                break
            point = True
            i += 1
            continue
        if c < 48 or c > 57:
            break
        seen = True
        if point:
            after_point += 1
        if c != 48 or len(r.digits) > 0:
            if len(r.digits) < _MAX_DIGITS:
                r.digits.append(c - 48)
            else:
                dropped += 1
                if c != 48:
                    dropped_nonzero = True
        i += 1
    if not seen:
        raise Error("ValueError: imported model: not a number: " + String(StringSlice(unsafe_from_utf8=bs[a:b])))
    var e = 0
    if i < b and (bs[i] == 101 or bs[i] == 69):
        i += 1
        var eneg = False
        if i < b and (bs[i] == 45 or bs[i] == 43):
            eneg = bs[i] == 45
            i += 1
        var any = False
        while i < b and bs[i] >= 48 and bs[i] <= 57:  # driver-loop: over one exponent's digits (parse)
            any = True
            if e < 1000000:
                e = e * 10 + Int(bs[i] - 48)
            i += 1
        if not any:
            raise Error("ValueError: imported model: bad exponent in " + String(StringSlice(unsafe_from_utf8=bs[a:b])))
        if eneg:
            e = -e
    if i != b:
        raise Error("ValueError: imported model: not a number: " + String(StringSlice(unsafe_from_utf8=bs[a:b])))
    # value = 0.digits-with-point... : digits D times 10^(e - after_point),
    # the dropped digits (beyond _MAX_DIGITS) counted as integer places
    r.exp10 = e - after_point + dropped
    if dropped_nonzero:
        # the nonzero tail as one more nonzero digit (one decimal place deeper)
        r.digits.append(1)
        r.exp10 -= 1
    # trailing zeros of the digit string move into the exponent
    while len(r.digits) > 0 and r.digits[len(r.digits) - 1] == 0:  # driver-loop: over one number's digits (parse)
        _ = r.digits.pop()
        r.exp10 += 1
    return r^


# ------------------------------------------------------------ the rounding --

def _pow10_f64(e: Int) -> Float64:
    """10^e exactly, 0 <= e <= 22."""
    var p = Float64(1.0)
    for _ in range(e):  # small-loop(at most 22 decimal places)
        p *= 10.0
    return p


def _exact_bits(r: _Decimal, p: Int, emin: Int, emax: Int) -> UInt64:
    """The IEEE bits (sign excluded) of the value of r rounded to nearest
    even in the binary format of precision p, minimum exponent emin, maximum
    exponent emax (normal numbers 2^emin .. < 2^(emax+1))."""
    var nd = len(r.digits)
    var exp_field_inf = UInt64(emax - emin + 2) << UInt64(p - 1)
    # magnitude bounds: below half the smallest subnormal, or above the largest finite
    if nd + r.exp10 > emax // 3 + 2:
        return exp_field_inf
    if nd + r.exp10 < (emin - p) // 3 - 2:
        return 0
    var num = List[UInt32]()
    var q9 = 0
    var chunk = UInt32(0)
    var chunk_scale = UInt32(1)
    for i in range(nd):  # driver-loop: over one number's digits (parse)
        chunk = chunk * 10 + UInt32(r.digits[i])
        chunk_scale *= 10
        q9 += 1
        if q9 == 9 or i == nd - 1:
            _mul_small(num, chunk_scale)
            if len(num) == 0:
                num.append(0)
            _add_small(num, chunk)
            _norm(num)
            chunk = 0
            chunk_scale = 1
            q9 = 0
    var den = List[UInt32]()
    den.append(1)
    if r.exp10 >= 0:
        _mul_pow10(num, r.exp10)
    else:
        _mul_pow10(den, -r.exp10)
    var bn = _bitlen(num)
    var bd = _bitlen(den)
    var s = (p + 2) - (bn - bd)
    var n2 = _shl(num, s) if s > 0 else num.copy()
    var d2 = _shl(den, -s) if s < 0 else den.copy()
    # q = floor(n2 / d2) < 2^(p+3): restoring division over p + 3 bits
    var top = p + 2
    var t = _shl(d2, top)
    var q = UInt64(0)
    var rem = n2^
    var bit = top
    while bit >= 0:  # driver-loop: over the quotient's p + 3 bits (parse)
        if _cmp(rem, t) >= 0:
            _sub(rem, t)
            q |= UInt64(1) << UInt64(bit)
        _shr1(t)
        bit -= 1
    var sticky = len(rem) != 0
    if q >= (UInt64(1) << UInt64(p + 2)):
        sticky = sticky or (q & 1) != 0
        q >>= 1
        s -= 1
    # q in [2^(p+1), 2^(p+2)): its leading bit is 2^e2
    var e2 = (p + 1) - s
    if e2 > emax:
        return exp_field_inf
    var subnormal = e2 < emin
    if subnormal:
        var sh = emin - e2
        if sh > p + 2:
            sticky = sticky or q != 0
            q = 0
        else:
            sticky = sticky or (q & ((UInt64(1) << UInt64(sh)) - 1)) != 0
            q >>= UInt64(sh)
    var mant = q >> 2
    var round_bit = (q >> 1) & 1
    sticky = sticky or (q & 1) != 0
    if round_bit != 0 and (sticky or (mant & 1) != 0):
        mant += 1
    if subnormal:
        # exponent field 0; a carry into 2^(p-1) is the smallest normal's bits
        return mant
    if mant == (UInt64(1) << UInt64(p)):
        mant >>= 1
        e2 += 1
        if e2 > emax:
            return exp_field_inf
    return (UInt64(e2 - emin + 1) << UInt64(p - 1)) | (mant - (UInt64(1) << UInt64(p - 1)))


def _small_int(r: _Decimal) -> UInt64:
    """The digits as an integer (len(r.digits) <= 19)."""
    var v = UInt64(0)
    for i in range(len(r.digits)):  # small-loop(at most 19 digits)
        v = v * 10 + UInt64(r.digits[i])
    return v


def _fast_f64(r: _Decimal, mut exact: Bool) -> Optional[Float64]:
    """Clinger's fast path: the correctly rounded float64, or None. exact:
    whether that float64 is the value itself."""
    exact = False
    if len(r.digits) > 19:
        return None
    var dv = _small_int(r)
    if dv >= (UInt64(1) << 53) or r.exp10 > 22 or r.exp10 < -22:
        return None
    var df = Float64(dv)
    if r.exp10 >= 0:
        # D * 10^E is exact in float64 when it is below 2^53 (a sufficient
        # test; a missed exact case only takes the float32 boundary test)
        if r.exp10 <= 15:
            var p = UInt64(1)
            for _ in range(r.exp10):  # small-loop(at most 15 decimal places)
                p *= 10
            if p <= ((UInt64(1) << 53) - 1) // dv:
                exact = True
        return df * _pow10_f64(r.exp10)
    return df / _pow10_f64(-r.exp10)


def imp_decimal_to_f64(text: String, a: Int, b: Int) raises -> Float64:
    """The float64 nearest to the decimal number in bytes [a, b) of text
    (ties to even; see the module docstring)."""
    var r = _scan(text, a, b)
    if r.kind == 1:
        return nan[DType.float64]()
    if r.kind == 2:
        return -inf[DType.float64]() if r.neg else inf[DType.float64]()
    if len(r.digits) == 0:
        return bitcast[DType.float64](UInt64(1) << 63) if r.neg else Float64(0.0)
    var exact = False
    var fast = _fast_f64(r, exact)
    var v = Float64(0.0)
    if fast:
        v = fast.value()
    else:
        v = bitcast[DType.float64](_exact_bits(r, _P64, -1022, 1023))
    return -v if r.neg else v


def imp_decimal_to_f32(text: String, a: Int, b: Int) raises -> Float32:
    """The float32 nearest to the decimal number in bytes [a, b) of text, by
    ONE rounding (ties to even; see the module docstring)."""
    var r = _scan(text, a, b)
    if r.kind == 1:
        return nan[DType.float32]()
    if r.kind == 2:
        return -inf[DType.float32]() if r.neg else inf[DType.float32]()
    if len(r.digits) == 0:
        return bitcast[DType.float32](UInt32(1) << 31) if r.neg else Float32(0.0)
    var exact = False
    var fast = _fast_f64(r, exact)
    var v = Float32(0.0)
    var done = False
    if fast:
        var d = fast.value()
        var bits = bitcast[DType.uint64](d)
        var low29 = bits & ((UInt64(1) << 29) - 1)
        # a normal float32 magnitude: 2^-126 <= d (the biased float64 exponent >= 1023 - 126)
        var normal32 = ((bits >> 52) & 0x7FF) >= UInt64(1023 - 126)
        if exact or (normal32 and low29 != (UInt64(1) << 28)):
            v = Float32(d)
            done = True
    if not done:
        v = bitcast[DType.float32](UInt32(_exact_bits(r, _P32, -126, 127)))
    return -v if r.neg else v
