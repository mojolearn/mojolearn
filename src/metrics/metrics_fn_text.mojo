# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PYTHON'S NUMBER TEXT FOR THE METRICS' TYPED FUNCTION ENTRY (audit-p3-f1b, 2026-12-06): classification_report's text
form (Python's default, output_dict=False) built in core exactly as bindings/metrics_exp_cls_door.mojo `_report` formats
it with str.format, and the number words of the warnings and refusals.

  fn_py_repr(x)         repr(float) / str(float) / format(float, ''): the shortest round-trip digits (Mojo's own
                        shortest text, read as digits and an exponent, as core/msel_scorer_run.mojo `_np_digits`
                        reads it), positional for -4 <= exponent < 16, else d.ddde+XX (two exponent digits at least)
  fn_py_fixed(x, d)     format(float, '.{d}f'): the EXACT binary value rounded half-even at d decimals (CPython's
                        dtoa mode 3: correctly rounded), from the value's exact decimal expansion (m * 5^s or m * 2^e
                        in base-10^9 limbs); 'nan', 'inf', '-inf', and '-0.00' for a negative zero
  fn_py_len(s)          len(str): code points (UTF-8 lead bytes)
  fn_rjust(s, width)    format(s, '>{width}'): spaces on the left up to `width` code points, never cut

Refusal / warning / report text only: nothing here runs per row of a metric. No state.
"""
from std.memory import bitcast

comptime _LIMB = 1000000000


def fn_py_len(s: String) -> Int:
    """`len(s)`: the code points of UTF-8 text (every byte that is not a continuation byte)."""
    var bytes = s.as_bytes()
    var n = 0
    for k in range(len(bytes)):  # small-loop(the bytes of one report cell)
        if (bytes[k] & UInt8(0xC0)) != UInt8(0x80):
            n += 1
    return n


def fn_rjust(s: String, width: Int) -> String:
    """`format(s, '>{width}')`."""
    var pad = width - fn_py_len(s)
    var res = String("")
    for _ in range(pad):  # small-loop(the padding of one report cell)
        res +=" "
    return res + s


def _digits_of(x: Float64, mut digits: List[Int]) -> Int:
    """The shortest round-trip decimal digits of finite, positive `x` (Mojo's shortest text read back, as
    core/msel_scorer_run.mojo `_np_digits`): `digits` d0 d1 ... (no leading or trailing zero) and the exponent e of
    x = d0.d1d2... x 10^e."""
    var bytes = String(x).as_bytes()
    var raw = List[Int]()
    var point = -1
    var exp = 0
    var i = 0
    var n = len(bytes)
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
    digits = List[Int]()
    for k in range(lead, len(raw)):  # small-loop(the significant digits)
        digits.append(raw[k])
    while len(digits) > 1 and digits[len(digits) - 1] == 0:  # small-loop(the trailing zeros)
        _ = digits.pop()
    if len(digits) == 0:
        digits.append(0)
        return 0
    return point - 1 - lead + exp


def fn_py_repr(x: Float64) -> String:
    """`repr(x)` of a Python float (module note)."""
    if x != x:
        return String("nan")
    if x - x != 0.0:
        return String("inf") if x > 0 else String("-inf")
    var negative = bitcast[DType.uint64](x) >> 63 != 0
    var sign = String("-") if negative else String("")
    if x == 0.0:
        return sign + "0.0"
    var digits = List[Int]()
    var e = _digits_of(-x if negative else x, digits)
    var n = len(digits)
    var body = String("")
    if e >= -4 and e < 16:
        if e >= 0:
            for k in range(e + 1):  # small-loop(the integer digits)
                body += String(digits[k]) if k < n else String("0")
            body += "."
            if n > e + 1:
                for k in range(e + 1, n):  # small-loop(the fraction digits)
                    body += String(digits[k])
            else:
                body += "0"
        else:
            body = "0."
            for _ in range(-e - 1):  # small-loop(the zeros after the point)
                body += "0"
            for k in range(n):  # small-loop(the digits)
                body += String(digits[k])
        return sign + body
    body = String(digits[0])
    if n > 1:
        body += "."
        for k in range(1, n):  # small-loop(the digits)
            body += String(digits[k])
    var mag = -e if e < 0 else e
    return sign + body + ("e-" if e < 0 else "e+") + ("0" if mag < 10 else "") + String(mag)


def _limbs_mul(mut limbs: List[UInt64], factor: UInt64):
    """limbs (base 10^9, little-endian) *= factor (factor < 2^31). Refusal / report text only."""
    var carry = UInt64(0)
    for i in range(len(limbs)):  # small-loop(the limbs of one exact decimal expansion)
        var v = limbs[i] * factor + carry
        limbs[i] = v % UInt64(_LIMB)
        carry = v // UInt64(_LIMB)
    while carry > 0:  # small-loop(the carry's limbs)
        limbs.append(carry % UInt64(_LIMB))
        carry = carry // UInt64(_LIMB)


def _limbs_text(limbs: List[UInt64]) -> String:
    """The decimal digits of the limbs (no leading zeros; "0" for zero)."""
    var top = len(limbs) - 1
    while top > 0 and limbs[top] == 0:  # small-loop(the zero top limbs)
        top -= 1
    var res = String(Int(limbs[top]))
    var k = top - 1
    while k >= 0:  # small-loop(the lower limbs, nine digits each)
        var part = String(Int(limbs[k]))
        for _ in range(9 - part.byte_length()):  # small-loop(a limb's leading zeros)
            res +="0"
        res +=part
        k -= 1
    return res


def fn_py_fixed(x: Float64, d: Int) -> String:
    """`format(x, '.{d}f')` (module note): the exact value rounded half-even at `d` >= 0 decimals."""
    if x != x:
        return String("nan")
    if x - x != 0.0:
        return String("inf") if x > 0 else String("-inf")
    var bits = bitcast[DType.uint64](x)
    var negative = (bits >> 63) != 0
    var biased = Int((bits >> 52) & UInt64(0x7FF))
    var mantissa = bits & UInt64(0xFFFFFFFFFFFFF)
    var e: Int
    if biased == 0:
        e = -1074
    else:
        mantissa |= UInt64(1) << 52
        e = biased - 1075
    # the exact value is mantissa * 2^e = D / 10^s: D = mantissa * 5^-e, s = -e (e < 0); D = mantissa * 2^e, s = 0
    var limbs = List[UInt64]()
    limbs.append(mantissa % UInt64(_LIMB))
    limbs.append(mantissa // UInt64(_LIMB))
    var s = 0
    if e < 0:
        s = -e
        var left = s
        while left >= 13:  # small-loop(5^13 per step: the exponent over 13)
            _limbs_mul(limbs, UInt64(1220703125))
            left -= 13
        var tail = UInt64(1)
        for _ in range(left):  # small-loop(the last powers of five)
            tail *= 5
        _limbs_mul(limbs, tail)
    else:
        var left = e
        while left >= 30:  # small-loop(2^30 per step)
            _limbs_mul(limbs, UInt64(1073741824))
            left -= 30
        _limbs_mul(limbs, UInt64(1) << UInt64(left))
    var all = _limbs_text(limbs)
    # pad so the integer part has at least one digit
    var digits = all.as_bytes()
    var total = len(digits)
    var lead = String("")
    if total <= s:
        for _ in range(s - total + 1):  # small-loop(the zeros before the first digit)
            lead += "0"
    var text = lead + all
    var tb = text.as_bytes()
    var length = len(tb)
    var int_len = length - s
    # kept digits: the integer part and d fraction digits (or every fraction digit, then zeros)
    var kept = List[Int]()
    for k in range(min(length, int_len + d)):  # small-loop(the kept digits)
        kept.append(Int(tb[k]) - 48)
    var zeros = int_len + d - length if int_len + d > length else 0
    if int_len + d < length:
        var nxt = Int(tb[int_len + d]) - 48
        var rest = False
        for k in range(int_len + d + 1, length):  # small-loop(the digits after the rounding one)
            if tb[k] != UInt8(48):
                rest = True
                break
        var last_odd = len(kept) > 0 and kept[len(kept) - 1] % 2 == 1
        if nxt > 5 or (nxt == 5 and (rest or last_odd)):
            var at = len(kept) - 1
            var carry = True
            while carry and at >= 0:  # small-loop(the carry)
                kept[at] += 1
                carry = kept[at] == 10
                if carry:
                    kept[at] = 0
                at -= 1
            if carry:
                kept.insert(0, 1)
                int_len += 1
    var res = String("-") if negative else String("")
    for k in range(int_len):  # small-loop(the integer digits)
        res +=String(kept[k])
    if d > 0:
        res +="."
        for k in range(int_len, len(kept)):  # small-loop(the fraction digits)
            res +=String(kept[k])
        for _ in range(zeros):  # small-loop(the fraction's trailing zeros)
            res +="0"
    return res
