# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Software binary64 over UInt64 bit patterns (lane hr2-gbdt-host, 2026-10-02).

WHY. The GBDT probability links (sigmoid, softmax, the Logloss pair) and the
GreedyLogSum border scores are double-precision arithmetic, and the Apple
GPU has no float64 (`mojolearn-hardware-limits`). To run them on the device
on EVERY vendor with the same bits, they are spelled here as integer
arithmetic on the IEEE-754 binary64 encoding: correctly rounded
(round-to-nearest-even) add, sub, mul, div and fused multiply-add, plus
floor, comparisons and the conversions they need. The construction is
Berkeley SoftFloat 3's (`s_addMagsF64.c`, `s_subMagsF64.c`, `f64_mul.c`,
`f64_div.c` by restoring division, `s_roundPackToF64.c`,
`s_normRoundPackToF64.c`, `f64_to_f32.c`), so every result is the IEEE
result a hardware double unit returns in round-to-nearest with subnormals
honored. No product is ever contracted (there is no float product to
contract), so the NVIDIA, AMD, Apple and host columns compute the same word
by construction: one code path, integer instructions only.

NaN: every NaN result is the canonical quiet NaN `SF64_NAN` (payloads are
refused by the identity contract, IDENTITY_PATHS row 39).

`sf64_exp` and `sf64_log` are `checks/numerics.mojo`'s `portable_exp64` and
`portable_log64`, statement for statement, over these operations.

lane w524 (2026-12-20, float64 Sequential models on the Apple GPU): `sf64_tanh`, `sf64_log1p`, `sf64_expm1` are
core/tails64.mojo's `tanh64`, `log1p64`, `expm1_64` and `sf64_erfc` is core/normal_dist_helpers_run.mojo's `erfc64`,
statement for statement over these operations (the `identical` forms the host, NVIDIA and AMD columns run);
`sf64_from_i64` / `sf64_from_u64` are SoftFloat's `i64_to_f64` / `ui64_to_f64`, the correctly rounded conversion a
hardware `cvt.rn.f64.s64` / `.u64` makes for every 64-bit integer (`sf64_from_int` is exact only below 2^53).
"""

from std.memory import bitcast

comptime SF64_SIGN = UInt64(0x8000000000000000)
comptime SF64_FRAC = UInt64(0x000FFFFFFFFFFFFF)
comptime SF64_HIDDEN = UInt64(0x0010000000000000)
comptime SF64_NAN = UInt64(0x7FF8000000000000)
comptime SF64_INF = UInt64(0x7FF0000000000000)
comptime SF64_ZERO = UInt64(0)
comptime SF64_ONE = UInt64(0x3FF0000000000000)

comptime _LOG2E = UInt64(0x3FF71547652B82FE)  # 1.4426950408889634
comptime _HALF = UInt64(0x3FE0000000000000)  # 0.5
comptime _TWO = UInt64(0x4000000000000000)  # 2.0
comptime _NC1 = UInt64(0xBFE62E4000000000)  # -0.693145751953125
comptime _NC2 = UInt64(0xBEB7F7D1CF79ABCA)  # -1.4286068203094173e-06
comptime _P0 = UInt64(0x3F2089CDD5E44BE8)
comptime _P1 = UInt64(0x3F9F06D10CCA2C7E)
comptime _P2 = UInt64(0x3FF0000000000000)
comptime _Q0 = UInt64(0x3EC92EB6BC365FA0)
comptime _Q1 = UInt64(0x3F64AE39B508B6C0)
comptime _Q2 = UInt64(0x3FCD17099887E074)
comptime _Q3 = UInt64(0x4000000000000000)
comptime _EXP_HI = UInt64(0x40862E42FEFA39EF)  # 709.782712893384
comptime _EXP_LO = UInt64(0xC086232BDD7ABCD2)  # -708.3964185322641
comptime _SQRTH = UInt64(0x3FE6A09E667F3BCD)
comptime _L_R0 = UInt64(0xBFE9443DDC6C0E84)
comptime _L_R1 = UInt64(0x403062FC73027B6B)
comptime _L_R2 = UInt64(0xC050090611222A20)
comptime _L_S0 = UInt64(0xC041D60D43EC6D0A)
comptime _L_S1 = UInt64(0x40738180112AE40E)
comptime _L_S2 = UInt64(0xC0880D8919B33F3B)
comptime _L_C2 = UInt64(0xBF2BD0105C610CA8)  # -2.121944400546905827679e-4
comptime _L_C1 = UInt64(0x3FE6300000000000)  # 0.693359375
comptime _L_P0 = UInt64(0x3F1AB4C293C31BB0)
comptime _L_P1 = UInt64(0x3FDFD6F53F5652F2)
comptime _L_P2 = UInt64(0x4012D2BAED926911)
comptime _L_P3 = UInt64(0x402CFF72C63EEB2E)
comptime _L_P4 = UInt64(0x4031EFD6924BC84D)
comptime _L_P5 = UInt64(0x401ED5637D7EDCF8)
comptime _L_Q0 = UInt64(0x40269320AE97EF8E)
comptime _L_Q1 = UInt64(0x40469D2C4E19C033)
comptime _L_Q2 = UInt64(0x4054BF33A326BDBD)
comptime _L_Q3 = UInt64(0x4051C9E2EB5EAE21)
comptime _L_Q4 = UInt64(0x4037200A9E1F25B2)
comptime _NHALF = UInt64(0xBFE0000000000000)
comptime _NONE = UInt64(0xBFF0000000000000)
comptime _TWO54 = UInt64(0x4350000000000000)


@always_inline
def _clz64(x: UInt64) -> Int:
    """Leading zeros, by shifts only (no ctlz intrinsic, so every backend
    takes the same instructions)."""
    if x == 0:
        return 64
    var n = 0
    var v = x
    if (v & UInt64(0xFFFFFFFF00000000)) == 0:
        n += 32
        v <<= 32
    if (v & UInt64(0xFFFF000000000000)) == 0:
        n += 16
        v <<= 16
    if (v & UInt64(0xFF00000000000000)) == 0:
        n += 8
        v <<= 8
    if (v & UInt64(0xF000000000000000)) == 0:
        n += 4
        v <<= 4
    if (v & UInt64(0xC000000000000000)) == 0:
        n += 2
        v <<= 2
    if (v & UInt64(0x8000000000000000)) == 0:
        n += 1
    return n


@always_inline
def _exp_of(a: UInt64) -> Int:
    return Int((a >> 52) & UInt64(0x7FF))


@always_inline
def _pack(sign: UInt64, exp: Int, sig: UInt64) -> UInt64:
    """`packToF64UI`: an ADDITION, so a significand carry bumps the exponent."""
    return (sign << 63) + (UInt64(exp) << 52) + sig


@always_inline
def _jam(a: UInt64, dist: Int) -> UInt64:
    """`softfloat_shiftRightJam64`."""
    if dist <= 0:
        return a
    if dist < 63:
        var lost = a << UInt64(64 - dist)
        return (a >> UInt64(dist)) | (UInt64(1) if lost != 0 else UInt64(0))
    return UInt64(1) if a != 0 else UInt64(0)


def _round_pack(sign: UInt64, exp_in: Int, sig_in: UInt64) -> UInt64:
    """`softfloat_roundPackToF64`, near-even. `sig_in` has its leading bit
    at 62 and ten rounding bits below the 53-bit result."""
    var exp = exp_in
    var sig = sig_in
    var round_bits = sig & UInt64(0x3FF)
    if exp < 0:
        sig = _jam(sig, -exp)
        exp = 0
        round_bits = sig & UInt64(0x3FF)
    elif exp > 0x7FD or (
        exp == 0x7FD and sig + UInt64(0x200) >= UInt64(0x8000000000000000)
    ):
        return _pack(sign, 0x7FF, 0)
    sig = (sig + UInt64(0x200)) >> 10
    if round_bits == UInt64(0x200):
        sig &= ~UInt64(1)
    if sig == 0:
        exp = 0
    return _pack(sign, exp, sig)


def _norm_round_pack(sign: UInt64, exp_in: Int, sig: UInt64) -> UInt64:
    """`softfloat_normRoundPackToF64`."""
    var sd = _clz64(sig) - 1
    var exp = exp_in - sd
    if sd >= 10 and exp >= 0 and exp < 0x7FD:
        return _pack(sign, exp if sig != 0 else 0, sig << UInt64(sd - 10))
    return _round_pack(sign, exp, sig << UInt64(sd))


@always_inline
def sf64_is_nan(a: UInt64) -> Bool:
    return (a & ~SF64_SIGN) > SF64_INF


@always_inline
def sf64_neg(a: UInt64) -> UInt64:
    return a ^ SF64_SIGN


def _add_mags(a: UInt64, b: UInt64, sign: UInt64) -> UInt64:
    var ea = _exp_of(a)
    var sa = a & SF64_FRAC
    var eb = _exp_of(b)
    var sb = b & SF64_FRAC
    var d = ea - eb
    var ez: Int
    var sz: UInt64
    if d == 0:
        if ea == 0:
            return a + sb
        if ea == 0x7FF:
            if (sa | sb) != 0:
                return SF64_NAN
            return a
        ez = ea
        sz = (UInt64(0x0020000000000000) + sa + sb) << 9
        return _round_pack(sign, ez, sz)
    sa <<= 9
    sb <<= 9
    if d < 0:
        if eb == 0x7FF:
            if sb != 0:
                return SF64_NAN
            return _pack(sign, 0x7FF, 0)
        ez = eb
        if ea != 0:
            sa += UInt64(0x2000000000000000)
        else:
            sa <<= 1
        sa = _jam(sa, -d)
    else:
        if ea == 0x7FF:
            if sa != 0:
                return SF64_NAN
            return a
        ez = ea
        if eb != 0:
            sb += UInt64(0x2000000000000000)
        else:
            sb <<= 1
        sb = _jam(sb, d)
    sz = UInt64(0x2000000000000000) + sa + sb
    if sz < UInt64(0x4000000000000000):
        ez -= 1
        sz <<= 1
    return _round_pack(sign, ez, sz)


def _sub_mags(a: UInt64, b: UInt64, sign_in: UInt64) -> UInt64:
    var sign = sign_in
    var ea = _exp_of(a)
    var sa = a & SF64_FRAC
    var eb = _exp_of(b)
    var sb = b & SF64_FRAC
    var d = ea - eb
    if d == 0:
        if ea == 0x7FF:
            return SF64_NAN
        if sa == sb:
            return SF64_ZERO
        var e = ea
        if e != 0:
            e -= 1
        var u: UInt64
        if sa < sb:
            sign ^= 1
            u = sb - sa
        else:
            u = sa - sb
        var sd = _clz64(u) - 11
        var ez = e - sd
        if ez < 0:
            sd = e
            ez = 0
        return _pack(sign, ez, u << UInt64(sd))
    sa <<= 10
    sb <<= 10
    var ez: Int
    var sz: UInt64
    if d < 0:
        sign ^= 1
        if eb == 0x7FF:
            if sb != 0:
                return SF64_NAN
            return _pack(sign, 0x7FF, 0)
        if ea != 0:
            sa += UInt64(0x4000000000000000)
        else:
            sa += sa
        sa = _jam(sa, -d)
        sb |= UInt64(0x4000000000000000)
        ez = eb
        sz = sb - sa
    else:
        if ea == 0x7FF:
            if sa != 0:
                return SF64_NAN
            return a
        if eb != 0:
            sb += UInt64(0x4000000000000000)
        else:
            sb += sb
        sb = _jam(sb, d)
        sa |= UInt64(0x4000000000000000)
        ez = ea
        sz = sa - sb
    return _norm_round_pack(sign, ez - 1, sz)


def sf64_add(a: UInt64, b: UInt64) -> UInt64:
    """`a + b`, correctly rounded."""
    var sa = a >> 63
    if sa == (b >> 63):
        return _add_mags(a, b, sa)
    return _sub_mags(a, b, sa)


def sf64_sub(a: UInt64, b: UInt64) -> UInt64:
    """`a - b`, correctly rounded."""
    var sa = a >> 63
    if sa == (b >> 63):
        return _sub_mags(a, b, sa)
    return _add_mags(a, b, sa)


@always_inline
def _mul64to128(a: UInt64, b: UInt64) -> Tuple[UInt64, UInt64]:
    """(high, low) of the exact 128-bit product, by 32-bit limbs."""
    comptime M32 = UInt64(0xFFFFFFFF)
    var a0 = a & M32
    var a1 = a >> 32
    var b0 = b & M32
    var b1 = b >> 32
    var p00 = a0 * b0
    var p01 = a0 * b1
    var p10 = a1 * b0
    var p11 = a1 * b1
    var mid = (p00 >> 32) + (p01 & M32) + (p10 & M32)
    var lo = (p00 & M32) | (mid << 32)
    var hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32)
    return (hi, lo)


@always_inline
def _norm_sub_exp(sig: UInt64) -> Int:
    return 1 - (_clz64(sig) - 11)


@always_inline
def _norm_sub_sig(sig: UInt64) -> UInt64:
    return sig << UInt64(_clz64(sig) - 11)


def sf64_mul(a: UInt64, b: UInt64) -> UInt64:
    """`a * b`, correctly rounded (`f64_mul.c`)."""
    var sign = (a ^ b) >> 63
    var ea = _exp_of(a)
    var sa = a & SF64_FRAC
    var eb = _exp_of(b)
    var sb = b & SF64_FRAC
    if ea == 0x7FF:
        if sa != 0 or (eb == 0x7FF and sb != 0):
            return SF64_NAN
        if eb == 0 and sb == 0:
            return SF64_NAN
        return _pack(sign, 0x7FF, 0)
    if eb == 0x7FF:
        if sb != 0:
            return SF64_NAN
        if ea == 0 and sa == 0:
            return SF64_NAN
        return _pack(sign, 0x7FF, 0)
    if ea == 0:
        if sa == 0:
            return sign << 63
        ea = _norm_sub_exp(sa)
        sa = _norm_sub_sig(sa)
    if eb == 0:
        if sb == 0:
            return sign << 63
        eb = _norm_sub_exp(sb)
        sb = _norm_sub_sig(sb)
    var ez = ea + eb - 0x3FF
    sa = (sa | SF64_HIDDEN) << 10
    sb = (sb | SF64_HIDDEN) << 11
    var p = _mul64to128(sa, sb)
    var sz = p[0] | (UInt64(1) if p[1] != 0 else UInt64(0))
    if sz < UInt64(0x4000000000000000):
        ez -= 1
        sz <<= 1
    return _round_pack(sign, ez, sz)


def sf64_div(a: UInt64, b: UInt64) -> UInt64:
    """`a / b`, correctly rounded (restoring division, 63 quotient bits plus
    a sticky bit)."""
    var sign = (a ^ b) >> 63
    var ea = _exp_of(a)
    var sa = a & SF64_FRAC
    var eb = _exp_of(b)
    var sb = b & SF64_FRAC
    if ea == 0x7FF:
        if sa != 0 or eb == 0x7FF:
            return SF64_NAN
        return _pack(sign, 0x7FF, 0)
    if eb == 0x7FF:
        if sb != 0:
            return SF64_NAN
        return sign << 63
    if eb == 0:
        if sb == 0:
            if ea == 0 and sa == 0:
                return SF64_NAN
            return _pack(sign, 0x7FF, 0)
        eb = _norm_sub_exp(sb)
        sb = _norm_sub_sig(sb)
    if ea == 0:
        if sa == 0:
            return sign << 63
        ea = _norm_sub_exp(sa)
        sa = _norm_sub_sig(sa)
    var ez = ea - eb + 0x3FE
    sa |= SF64_HIDDEN
    sb |= SF64_HIDDEN
    if sa < sb:
        ez -= 1
        sa <<= 1
    var rem = sa
    var q = UInt64(0)
    for _ in range(63):
        q <<= 1
        if rem >= sb:
            rem -= sb
            q |= 1
        rem <<= 1
    if rem != 0:
        q |= 1
    return _round_pack(sign, ez, q)


@always_inline
def _shr128_jam(h: UInt64, l: UInt64, d: Int) -> Tuple[UInt64, UInt64]:
    if d <= 0:
        return (h, l)
    if d < 64:
        var sticky = (l << UInt64(64 - d)) != 0
        var nl = (l >> UInt64(d)) | (h << UInt64(64 - d))
        if sticky:
            nl |= 1
        return (h >> UInt64(d), nl)
    if d < 128:
        var nl = h >> UInt64(d - 64) if d > 64 else h
        var sticky = l != 0
        if d > 64 and (h << UInt64(128 - d)) != 0:
            sticky = True
        if sticky:
            nl |= 1
        return (UInt64(0), nl)
    return (UInt64(0), UInt64(1) if (h | l) != 0 else UInt64(0))


def sf64_fma(a: UInt64, b: UInt64, c: UInt64) -> UInt64:
    """`a * b + c` with ONE rounding: the exact product (106 bits) and `c`
    aligned in 128 bits with a sticky bit, summed, rounded once."""
    var ea = _exp_of(a)
    var sa = a & SF64_FRAC
    var eb = _exp_of(b)
    var sb = b & SF64_FRAC
    var ec = _exp_of(c)
    var sc = c & SF64_FRAC
    var sign_p = (a ^ b) >> 63
    var sign_c = c >> 63
    if sf64_is_nan(a) or sf64_is_nan(b) or sf64_is_nan(c):
        return SF64_NAN
    var a_zero = ea == 0 and sa == 0
    var b_zero = eb == 0 and sb == 0
    if ea == 0x7FF or eb == 0x7FF:
        if a_zero or b_zero:
            return SF64_NAN
        if ec == 0x7FF and sign_c != sign_p:
            return SF64_NAN
        return _pack(sign_p, 0x7FF, 0)
    if ec == 0x7FF:
        return c
    if a_zero or b_zero:
        return sf64_add(sign_p << 63, c)
    if ea == 0:
        ea = _norm_sub_exp(sa)
        sa = _norm_sub_sig(sa)
    if eb == 0:
        eb = _norm_sub_exp(sb)
        sb = _norm_sub_sig(sb)
    var p = _mul64to128(sa | SF64_HIDDEN, sb | SF64_HIDDEN)
    # product in [2^104, 2^106): lift by 20 so its leading bit is at 124/125
    var ph = (p[0] << 20) | (p[1] >> 44)
    var pl = p[1] << 20
    var ep = ea + eb - 2150 - 20  # exponent of bit 0
    var h: UInt64
    var l: UInt64
    var e: Int
    var sign: UInt64
    if ec == 0 and sc == 0:
        h = ph
        l = pl
        e = ep
        sign = sign_p
    else:
        if ec == 0:
            ec = _norm_sub_exp(sc)
            sc = _norm_sub_sig(sc)
        var ch = (sc | SF64_HIDDEN) << 8  # mc * 2^72
        var cl = UInt64(0)
        var ecl = ec - 1075 - 72
        if ep >= ecl:
            var t = _shr128_jam(ch, cl, ep - ecl)
            ch = t[0]
            cl = t[1]
            e = ep
        else:
            var t2 = _shr128_jam(ph, pl, ecl - ep)
            ph = t2[0]
            pl = t2[1]
            e = ecl
        if sign_p == sign_c:
            l = pl + cl
            h = ph + ch + (UInt64(1) if l < pl else UInt64(0))
            sign = sign_p
        else:
            var p_big = ph > ch or (ph == ch and pl >= cl)
            if ph == ch and pl == cl:
                return SF64_ZERO
            if p_big:
                l = pl - cl
                h = ph - ch - (UInt64(1) if pl < cl else UInt64(0))
                sign = sign_p
            else:
                l = cl - pl
                h = ch - ph - (UInt64(1) if cl < pl else UInt64(0))
                sign = sign_c
    var lead: Int
    if h != 0:
        lead = 127 - _clz64(h)
    else:
        lead = 63 - _clz64(l)
    var sig: UInt64
    if lead >= 62:
        sig = _shr128_jam(h, l, lead - 62)[1]
    else:
        sig = l << UInt64(62 - lead)
    return _round_pack(sign, e + lead + 1022, sig)


def sf64_lt(a: UInt64, b: UInt64) -> Bool:
    """`a < b` for non-NaN operands (+0 == -0)."""
    if ((a | b) & ~SF64_SIGN) == 0:
        return False
    var sa = a >> 63
    var sb = b >> 63
    if sa != sb:
        return sa == 1
    if sa == 0:
        return a < b
    return a > b


@always_inline
def sf64_gt(a: UInt64, b: UInt64) -> Bool:
    return sf64_lt(b, a)


def sf64_floor(a: UInt64) -> UInt64:
    var ea = _exp_of(a)
    if ea == 0x7FF:
        return SF64_NAN if sf64_is_nan(a) else a
    var e = ea - 1023
    if e < 0:
        if (a & ~SF64_SIGN) == 0:
            return a
        return _NONE if (a >> 63) != 0 else SF64_ZERO
    if e >= 52:
        return a
    var mask = SF64_FRAC >> UInt64(e)
    if (a & mask) == 0:
        return a
    var r = a
    if (a >> 63) != 0:
        r = a + mask
    return r & ~mask


def sf64_to_int(a: UInt64) -> Int:
    """Truncation toward zero of a finite value with |a| < 2^62."""
    var e = _exp_of(a) - 1023
    if e < 0:
        return 0
    var m = (a & SF64_FRAC) | SF64_HIDDEN
    var v: UInt64
    if e >= 52:
        v = m << UInt64(e - 52)
    else:
        v = m >> UInt64(52 - e)
    if (a >> 63) != 0:
        return -Int(v)
    return Int(v)


def sf64_from_int(i: Int) -> UInt64:
    """Exact for |i| < 2^53."""
    if i == 0:
        return SF64_ZERO
    var s = UInt64(1) if i < 0 else UInt64(0)
    var u = UInt64(-i) if i < 0 else UInt64(i)
    var sd = _clz64(u) - 11
    return _pack(s, 1074 - sd, u << UInt64(sd))


def sf64_from_f32(x: Float32) -> UInt64:
    """The exact widening."""
    var b = UInt64(bitcast[DType.uint32](x))
    var s = b >> 31
    var e = Int((b >> 23) & UInt64(0xFF))
    var f = b & UInt64(0x7FFFFF)
    if e == 0xFF:
        if f != 0:
            return SF64_NAN
        return _pack(s, 0x7FF, 0)
    if e == 0:
        if f == 0:
            return s << 63
        var lead = 63 - _clz64(f)  # 0..22
        var frac = (f << UInt64(52 - lead)) & SF64_FRAC
        return (s << 63) | (UInt64(lead - 149 + 1023) << 52) | frac
    return (s << 63) | (UInt64(e + 896) << 52) | (f << 29)


def sf64_to_f32(a: UInt64) -> Float32:
    """Round-to-nearest-even narrowing (`f64_to_f32.c`)."""
    var s = a >> 63
    var e = _exp_of(a)
    var f = a & SF64_FRAC
    if e == 0x7FF:
        if f != 0:
            return bitcast[DType.float32](UInt32(0x7FC00000))
        return bitcast[DType.float32](UInt32((s << 31) | UInt64(0x7F800000)))
    var f30 = _jam(f, 22)
    if e == 0 and f30 == 0:
        return bitcast[DType.float32](UInt32(s << 31))
    var exp = e - 0x381
    var sig = f30 | UInt64(0x40000000)
    var round_bits = sig & UInt64(0x7F)
    if exp < 0:
        sig = _jam(sig, -exp)
        exp = 0
        round_bits = sig & UInt64(0x7F)
    elif exp > 0xFD or (exp == 0xFD and sig + UInt64(0x40) >= UInt64(0x80000000)):
        return bitcast[DType.float32](UInt32((s << 31) | UInt64(0x7F800000)))
    sig = (sig + UInt64(0x40)) >> 7
    if round_bits == UInt64(0x40):
        sig &= ~UInt64(1)
    if sig == 0:
        exp = 0
    return bitcast[DType.float32](UInt32((s << 31) + (UInt64(exp) << 23) + sig))


def sf64_sqrt(a: UInt64) -> UInt64:
    """`sqrt(a)`, correctly rounded (round-to-nearest-even), as IEEE-754
    requires of a hardware double `sqrt` (lane fix-g1-gbdt, 2026-10-04; NEW,
    no existing function changed). Special cases: NaN -> `SF64_NAN`;
    `+-0` -> itself; a negative nonzero -> `SF64_NAN`; `+inf` -> `+inf`.

    Digit-by-digit (restoring) square root. The finite positive input is
    `m * 2^(E-52)` with `m` normalized to 53 bits; an odd `E` moves one bit
    into `m` so `E'` is even. The radicand `R = m' << 56` (110 bits) gives a
    55-bit root `r = floor(sqrt(R))` in `[2^54, 2^55)`: 53 result bits, one
    round bit, one more, plus the remainder as the sticky bit, so
    `_round_pack` rounds once and correctly (a square root is never exactly
    halfway). `R`'s low 56 bits are zero, so the two radicand bits taken at
    step `i` are `m'` bits `53-2i` and `52-2i` while `i <= 26`, else 0. The
    remainder stays under `2^59`, inside one word."""
    var ea = _exp_of(a)
    var sa = a & SF64_FRAC
    if ea == 0x7FF:
        if sa != 0:
            return SF64_NAN
        if (a >> 63) != 0:
            return SF64_NAN
        return a
    if (a & ~SF64_SIGN) == 0:
        return a
    if (a >> 63) != 0:
        return SF64_NAN
    if ea == 0:
        ea = _norm_sub_exp(sa)
        sa = _norm_sub_sig(sa)
    var m = sa | SF64_HIDDEN
    var e_unb = ea - 1023
    if (e_unb & 1) != 0:
        m <<= 1
        e_unb -= 1
    var root = UInt64(0)
    var rem = UInt64(0)
    for i in range(55):
        var pair = UInt64(0)
        if i <= 26:
            pair = (m >> UInt64(52 - 2 * i)) & UInt64(3)
        rem = (rem << 2) | pair
        var trial = (root << 2) | UInt64(1)
        if rem >= trial:
            rem -= trial
            root = (root << 1) | UInt64(1)
        else:
            root = root << 1
    var sig = root << 8
    if rem != 0:
        sig |= UInt64(1)
    # value = sig * 2^(exp - 1084) and sqrt = r * 2^(E'/2 - 54), so
    # exp = 1022 + E'/2 (E' even; `//` is exact here)
    return _round_pack(UInt64(0), 1022 + e_unb // 2, sig)


@always_inline
def sf64_ftz(a: UInt64) -> UInt64:
    """A subnormal becomes its signed zero (the FTZ+DAZ host pool's
    behavior on a result, applied explicitly so every column agrees)."""
    if _exp_of(a) == 0:
        return a & SF64_SIGN
    return a


def sf64_exp(x: UInt64) -> UInt64:
    """`portable_exp64`, statement for statement."""
    if sf64_is_nan(x):
        return SF64_NAN
    if sf64_gt(x, _EXP_HI):
        return SF64_INF
    if sf64_lt(x, _EXP_LO):
        return SF64_ZERO
    var k = sf64_floor(sf64_fma(x, _LOG2E, _HALF))
    var r = sf64_fma(k, _NC1, x)
    r = sf64_fma(k, _NC2, r)
    var xx = sf64_mul(r, r)
    var px = sf64_fma(_P0, xx, _P1)
    px = sf64_fma(px, xx, _P2)
    px = sf64_mul(px, r)
    var qx = sf64_fma(_Q0, xx, _Q1)
    qx = sf64_fma(qx, xx, _Q2)
    qx = sf64_fma(qx, xx, _Q3)
    var y = sf64_div(px, sf64_sub(qx, px))
    y = sf64_fma(_TWO, y, SF64_ONE)
    var ki = sf64_to_int(k)
    var k1 = ki >> 1
    var k2 = ki - k1
    y = sf64_mul(y, UInt64(k1 + 1023) << 52)
    y = sf64_mul(y, UInt64(k2 + 1023) << 52)
    return y


def sf64_log(x_in: UInt64) -> UInt64:
    """`portable_log64`, statement for statement."""
    var x = x_in
    if sf64_is_nan(x):
        return SF64_NAN
    if (x & ~SF64_SIGN) == 0:
        return SF64_INF | SF64_SIGN
    if (x >> 63) != 0:
        return SF64_NAN
    if x == SF64_INF:
        return x
    var e = 0
    if _exp_of(x) == 0:
        x = sf64_mul(x, _TWO54)
        e = -54
    e += _exp_of(x) - 1022
    var m = (x & SF64_FRAC) | UInt64(0x3FE0000000000000)
    var z: UInt64
    var y: UInt64
    var xm: UInt64
    if e > 2 or e < -2:
        if sf64_lt(m, _SQRTH):
            e -= 1
            z = sf64_sub(m, _HALF)
            y = sf64_fma(_HALF, z, _HALF)
        else:
            z = sf64_sub(m, _HALF)
            z = sf64_sub(z, _HALF)
            y = sf64_fma(_HALF, m, _HALF)
        xm = sf64_div(z, y)
        z = sf64_mul(xm, xm)
        var r = sf64_fma(_L_R0, z, _L_R1)
        r = sf64_fma(r, z, _L_R2)
        var sq = sf64_add(z, _L_S0)
        sq = sf64_fma(sq, z, _L_S1)
        sq = sf64_fma(sq, z, _L_S2)
        z = sf64_mul(xm, sf64_div(sf64_mul(z, r), sq))
        var ye = sf64_from_int(e)
        z = sf64_fma(ye, _L_C2, z)
        z = sf64_add(z, xm)
        z = sf64_fma(ye, _L_C1, z)
        return z
    if sf64_lt(m, _SQRTH):
        e -= 1
        xm = sf64_fma(_TWO, m, _NONE)
    else:
        xm = sf64_sub(m, SF64_ONE)
    z = sf64_mul(xm, xm)
    var pp = sf64_fma(_L_P0, xm, _L_P1)
    pp = sf64_fma(pp, xm, _L_P2)
    pp = sf64_fma(pp, xm, _L_P3)
    pp = sf64_fma(pp, xm, _L_P4)
    pp = sf64_fma(pp, xm, _L_P5)
    var qq = sf64_add(xm, _L_Q0)
    qq = sf64_fma(qq, xm, _L_Q1)
    qq = sf64_fma(qq, xm, _L_Q2)
    qq = sf64_fma(qq, xm, _L_Q3)
    qq = sf64_fma(qq, xm, _L_Q4)
    y = sf64_mul(xm, sf64_div(sf64_mul(z, pp), qq))
    var ye2 = sf64_from_int(e)
    y = sf64_fma(ye2, _L_C2, y)
    y = sf64_fma(z, _NHALF, y)
    z = sf64_add(xm, y)
    z = sf64_fma(ye2, _L_C1, z)
    return z


def sf64_pow(x: UInt64, p: UInt64) -> UInt64:
    """`checks/numerics.mojo::portable_pow64`, statement for statement, over
    these operations (lane cpu4-umap, 2026-10-04): the UMAP transform's
    attraction term and supervised UMAP's set intersection run it on the
    device on every vendor, the host column runs this same function."""
    comptime ABS = UInt64(0x7FFFFFFFFFFFFFFF)
    var axb = x & ABS
    var apb = p & ABS
    if apb == 0 or x == SF64_ONE:
        return SF64_ONE
    if axb > SF64_INF or apb > SF64_INF:
        return SF64_NAN
    if apb == SF64_INF:
        if axb == SF64_ONE:
            return SF64_ONE
        if (axb > SF64_ONE) == sf64_gt(p, SF64_ZERO):
            return SF64_INF
        return SF64_ZERO

    # Finite exponent classification, including |p| >= 2**53 (all even).
    var integral = False
    var odd = False
    var pe = Int((apb >> 52) & UInt64(0x7FF)) - 1023
    if pe >= 0:
        if pe > 52:
            integral = True
        else:
            var fraction = 52 - pe
            var significand = (apb & SF64_FRAC) | SF64_HIDDEN
            integral = (significand & ((UInt64(1) << UInt64(fraction)) - UInt64(1))) == 0
            odd = integral and ((significand >> UInt64(fraction)) & UInt64(1)) != 0
    var sign = SF64_SIGN if (x & SF64_SIGN) != 0 and odd else UInt64(0)
    if axb == 0:
        return sign | (SF64_INF if sf64_lt(p, SF64_ZERO) else UInt64(0))
    if axb == SF64_INF:
        return sign | (SF64_INF if sf64_gt(p, SF64_ZERO) else UInt64(0))
    if (x & SF64_SIGN) != 0 and not integral:
        return SF64_NAN
    if p == SF64_ONE:
        return x
    if p == _NONE:
        return sf64_div(SF64_ONE, x)
    if p == _TWO:
        return sf64_mul(x, x)

    # Integer powers of binary powers are exact, including overflow and
    # subnormal ties.
    var binary_power = (axb & SF64_FRAC) == 0
    var xe = Int(axb >> 52) - 1023
    if axb < (UInt64(1) << 52) and (axb & (axb - UInt64(1))) == 0:
        binary_power = True
        var shifted_bits = axb
        xe = -1074
        while shifted_bits > 1:
            shifted_bits >>= 1
            xe += 1
    if integral and binary_power:
        var exponent = sf64_mul(p, sf64_from_int(xe))
        if sf64_gt(exponent, sf64_from_int(1023)):
            return sign | SF64_INF
        if sf64_lt(exponent, sf64_from_int(-1074)):
            return sign
        var e = sf64_to_int(exponent)
        var result_bits = UInt64(e + 1023) << 52 if e >= -1022 else UInt64(1) << UInt64(e + 1074)
        return sign | result_bits

    var power = sf64_mul(p, sf64_log(axb))
    var magnitude: UInt64
    if sf64_lt(power, sf64_from_int(-708)):
        if sf64_lt(power, sf64_from_int(-746)):
            magnitude = SF64_ZERO
        else:
            # exp(power + 512*ln(2)) * 2**-512, the split ln(2) of the exp
            # reduction (`_NC1`, `_NC2` negated).
            var five12 = sf64_from_int(512)
            var shifted = sf64_fma(five12, sf64_neg(_NC1), power)
            shifted = sf64_fma(five12, sf64_neg(_NC2), shifted)
            magnitude = sf64_mul(sf64_exp(shifted), UInt64(511) << 52)
    else:
        magnitude = sf64_exp(power)
    return magnitude | sign


# ---- the GBDT probability links, one row-element each -------------------


def sf64_sigmoid_f64(raw: UInt64) -> UInt64:
    """`1 / (1 + exp(-raw))` in double."""
    var e = sf64_exp(sf64_neg(raw))
    return sf64_div(SF64_ONE, sf64_add(SF64_ONE, e))


def sf64_sigmoid_f32(raw: Float32) -> UInt64:
    """`sf64_sigmoid_f64` over the exact widening of `raw`."""
    return sf64_sigmoid_f64(sf64_from_f32(raw))


# ---- lane w524 (2026-12-20): the conversions and transcendentals a float64 Sequential model reaches on the Apple GPU
# (sequence/seq_wide.mojo, its UInt64-word instantiation). Each constant is the binary64 word of the twin's literal,
# formed at compile time (a comptime bitcast, as portfolio/cvar_body.mojo's PF_VAR_RANK_TOL_BITS): no float64 value
# ever reaches a Metal kernel.


def sf64_from_i64(i: Int) -> UInt64:
    """`i64_to_f64.c`: the binary64 nearest (ties to even) to any 64-bit signed integer, the word a hardware
    `cvt.rn.f64.s64` gives (`sf64_from_int` agrees below 2^53, where both are exact)."""
    if i == 0:
        return SF64_ZERO
    var s = UInt64(1) if i < 0 else UInt64(0)
    var u = UInt64(i)
    if i < 0:
        u = ~u + UInt64(1)  # the magnitude (two's complement); the most negative Int is 2^63
    if (u >> 63) != 0:
        return UInt64(0xC3E0000000000000)  # -2^63, exact (only the most negative Int has the top bit)
    return _norm_round_pack(s, 0x43C, u)


def sf64_from_u64(u: UInt64) -> UInt64:
    """`ui64_to_f64.c`: the binary64 nearest (ties to even) to any 64-bit unsigned integer (a hardware
    `cvt.rn.f64.u64`); above 2^63 the low bit is kept as a sticky bit (`softfloat_shortShiftRightJam64`)."""
    if u == 0:
        return SF64_ZERO
    if (u >> 63) != 0:
        return _round_pack(UInt64(0), 0x43D, (u >> 1) | (u & UInt64(1)))
    return _norm_round_pack(UInt64(0), 0x43C, u)


@always_inline
def _sge(a: UInt64, b: UInt64) -> Bool:
    """`a >= b` for non-NaN operands (+0 == -0)."""
    return not sf64_lt(a, b)


comptime _T_MAX = bitcast[DType.uint64](Float64(354.891356446692))
comptime _T_SPLIT = bitcast[DType.uint64](Float64(0.625))
comptime _T_P0 = bitcast[DType.uint64](Float64(-9.64399179425052238628e-1))
comptime _T_P1 = bitcast[DType.uint64](Float64(-9.92877231001918586564e1))
comptime _T_P2 = bitcast[DType.uint64](Float64(-1.61468768441708447952e3))
comptime _T_Q0 = bitcast[DType.uint64](Float64(1.12811678491632931402e2))
comptime _T_Q1 = bitcast[DType.uint64](Float64(2.23548839060100448583e3))
comptime _T_Q2 = bitcast[DType.uint64](Float64(4.84406305325125486048e3))


def sf64_tanh(x: UInt64) -> UInt64:
    """core/tails64.mojo `tanh64` (cephes `tanh.c`, its `identical` form), statement for statement: |x| < 0.625 the
    rational form x + x z P(z) / Q(z), z = x^2; else 1 - 2 / (exp(2|x|) + 1) with the sign of x; +-1 past
    MAXLOG / 2. A NaN is returned as it came (tanh64's `return x`)."""
    if sf64_is_nan(x):
        return x
    var z = x if _sge(x, SF64_ZERO) else sf64_neg(x)
    if sf64_gt(z, _T_MAX):
        return SF64_ONE if sf64_gt(x, SF64_ZERO) else _NONE
    if _sge(z, _T_SPLIT):
        var s = sf64_exp(sf64_add(z, z))
        var y = sf64_sub(SF64_ONE, sf64_div(_TWO, sf64_add(s, SF64_ONE)))
        return y if sf64_gt(x, SF64_ZERO) else sf64_neg(y)
    if (x & ~SF64_SIGN) == 0:
        return x
    var zz = sf64_mul(x, x)
    var p = sf64_fma(sf64_fma(_T_P0, zz, _T_P1), zz, _T_P2)
    var q = sf64_fma(sf64_fma(sf64_add(zz, _T_Q0), zz, _T_Q1), zz, _T_Q2)
    return sf64_fma(x, sf64_mul(zz, sf64_div(p, q)), x)


def sf64_log1p(x: UInt64) -> UInt64:
    """core/tails64.mojo `log1p64` (Goldberg: log(u) x / (u - 1), u = 1 + x rounded, exact where u == 1), statement
    for statement (`u == 1.0` is one word: 1 has no second encoding, and a NaN u is not it)."""
    var u = sf64_add(SF64_ONE, x)
    if u == SF64_ONE:
        return x
    return sf64_mul(sf64_log(u), sf64_div(x, sf64_sub(u, SF64_ONE)))


def sf64_expm1(x: UInt64) -> UInt64:
    """core/tails64.mojo `expm1_64` (Kahan: (u - 1) x / log(u), u = exp(x), exact where u == 1), statement for
    statement."""
    var u = sf64_exp(x)
    if u == SF64_ONE:
        return x
    var um = sf64_sub(u, SF64_ONE)
    if um == _NONE:
        return _NONE
    return sf64_mul(um, sf64_div(x, sf64_log(u)))


comptime _E_ERX = bitcast[DType.uint64](Float64(8.45062911510467529297e-01))
comptime _E_X5625 = bitcast[DType.uint64](Float64(0.5625))
comptime _E_PP0 = bitcast[DType.uint64](Float64(1.28379167095512558561e-01))
comptime _E_PP1 = bitcast[DType.uint64](Float64(-3.25042107247001499370e-01))
comptime _E_PP2 = bitcast[DType.uint64](Float64(-2.84817495755985104766e-02))
comptime _E_PP3 = bitcast[DType.uint64](Float64(-5.77027029648944159157e-03))
comptime _E_PP4 = bitcast[DType.uint64](Float64(-2.37630166566501626084e-05))
comptime _E_QQ1 = bitcast[DType.uint64](Float64(3.97917223959155352819e-01))
comptime _E_QQ2 = bitcast[DType.uint64](Float64(6.50222499887672944485e-02))
comptime _E_QQ3 = bitcast[DType.uint64](Float64(5.08130628187576562776e-03))
comptime _E_QQ4 = bitcast[DType.uint64](Float64(1.32494738004321644526e-04))
comptime _E_QQ5 = bitcast[DType.uint64](Float64(-3.96022827877536812320e-06))
comptime _E_PA0 = bitcast[DType.uint64](Float64(-2.36211856075265944077e-03))
comptime _E_PA1 = bitcast[DType.uint64](Float64(4.14856118683748331666e-01))
comptime _E_PA2 = bitcast[DType.uint64](Float64(-3.72207876035701323847e-01))
comptime _E_PA3 = bitcast[DType.uint64](Float64(3.18346619901161753674e-01))
comptime _E_PA4 = bitcast[DType.uint64](Float64(-1.10894694282396677476e-01))
comptime _E_PA5 = bitcast[DType.uint64](Float64(3.54783043256182359371e-02))
comptime _E_PA6 = bitcast[DType.uint64](Float64(-2.16637559486879084300e-03))
comptime _E_QA1 = bitcast[DType.uint64](Float64(1.06420880400844228286e-01))
comptime _E_QA2 = bitcast[DType.uint64](Float64(5.40397917702171048937e-01))
comptime _E_QA3 = bitcast[DType.uint64](Float64(7.18286544141962662868e-02))
comptime _E_QA4 = bitcast[DType.uint64](Float64(1.26171219808761642112e-01))
comptime _E_QA5 = bitcast[DType.uint64](Float64(1.36370839120290507362e-02))
comptime _E_QA6 = bitcast[DType.uint64](Float64(1.19844998467991074170e-02))
comptime _E_RA0 = bitcast[DType.uint64](Float64(-9.86494403484714822705e-03))
comptime _E_RA1 = bitcast[DType.uint64](Float64(-6.93858572707181764372e-01))
comptime _E_RA2 = bitcast[DType.uint64](Float64(-1.05586262253232909814e+01))
comptime _E_RA3 = bitcast[DType.uint64](Float64(-6.23753324503260060396e+01))
comptime _E_RA4 = bitcast[DType.uint64](Float64(-1.62396669462573470355e+02))
comptime _E_RA5 = bitcast[DType.uint64](Float64(-1.84605092906711035994e+02))
comptime _E_RA6 = bitcast[DType.uint64](Float64(-8.12874355063065934246e+01))
comptime _E_RA7 = bitcast[DType.uint64](Float64(-9.81432934416914548592e+00))
comptime _E_SA1 = bitcast[DType.uint64](Float64(1.96512716674392571292e+01))
comptime _E_SA2 = bitcast[DType.uint64](Float64(1.37657754143519042600e+02))
comptime _E_SA3 = bitcast[DType.uint64](Float64(4.34565877475229228821e+02))
comptime _E_SA4 = bitcast[DType.uint64](Float64(6.45387271733267880336e+02))
comptime _E_SA5 = bitcast[DType.uint64](Float64(4.29008140027567833386e+02))
comptime _E_SA6 = bitcast[DType.uint64](Float64(1.08635005541779435134e+02))
comptime _E_SA7 = bitcast[DType.uint64](Float64(6.57024977031928170135e+00))
comptime _E_SA8 = bitcast[DType.uint64](Float64(-6.04244152148580987438e-02))
comptime _E_RB0 = bitcast[DType.uint64](Float64(-9.86494292470009928597e-03))
comptime _E_RB1 = bitcast[DType.uint64](Float64(-7.99283237680523006574e-01))
comptime _E_RB2 = bitcast[DType.uint64](Float64(-1.77579549177547519889e+01))
comptime _E_RB3 = bitcast[DType.uint64](Float64(-1.60636384855821916062e+02))
comptime _E_RB4 = bitcast[DType.uint64](Float64(-6.37566443368389627722e+02))
comptime _E_RB5 = bitcast[DType.uint64](Float64(-1.02509513161107724954e+03))
comptime _E_RB6 = bitcast[DType.uint64](Float64(-4.83519191608651397019e+02))
comptime _E_SB1 = bitcast[DType.uint64](Float64(3.03380607434824582924e+01))
comptime _E_SB2 = bitcast[DType.uint64](Float64(3.25792512996573918826e+02))
comptime _E_SB3 = bitcast[DType.uint64](Float64(1.53672958608443695994e+03))
comptime _E_SB4 = bitcast[DType.uint64](Float64(3.19985821950859553908e+03))
comptime _E_SB5 = bitcast[DType.uint64](Float64(2.55305040643316442583e+03))
comptime _E_SB6 = bitcast[DType.uint64](Float64(4.74528541206955367215e+02))
comptime _E_SB7 = bitcast[DType.uint64](Float64(-2.24409524465858183362e+01))


@always_inline
def _sh(c: UInt64, z: UInt64, r: UInt64) -> UInt64:
    """One Horner step of erfc64's `_h*`: c + z r (the product pinned: its own rounding)."""
    return sf64_add(c, sf64_mul(z, r))


def sf64_erfc(x: UInt64) -> UInt64:
    """core/normal_dist_helpers_run.mojo `erfc64` (fdlibm's erfc on the pinned exp), statement for statement; its
    `_h5` .. `_h9` are the `_sh` chains below, innermost coefficient first. A NaN is returned as it came."""
    if sf64_is_nan(x):
        return x
    var hx = Int((x >> 32) & UInt64(0xFFFFFFFF))
    var negative = (hx >> 31) != 0
    var ix = hx & 0x7FFFFFFF
    if ix >= 0x7FF00000:
        return _TWO if negative else SF64_ZERO
    if ix < 0x3FEB0000:
        if ix < 0x3C700000:
            return sf64_sub(SF64_ONE, x)
        var z = sf64_mul(x, x)
        var num = _sh(_E_PP0, z, _sh(_E_PP1, z, _sh(_E_PP2, z, _sh(_E_PP3, z, _E_PP4))))
        var den = _sh(SF64_ONE, z, _sh(_E_QQ1, z, _sh(_E_QQ2, z, _sh(_E_QQ3, z, _sh(_E_QQ4, z, _E_QQ5)))))
        var y = sf64_div(num, den)
        if negative or ix < 0x3FD00000:
            return sf64_sub(SF64_ONE, sf64_add(x, sf64_mul(x, y)))
        var r = sf64_mul(x, y)
        r = sf64_add(r, sf64_sub(x, _HALF))
        return sf64_sub(_HALF, r)
    if ix < 0x3FF40000:
        var s = sf64_sub(x & ~SF64_SIGN, SF64_ONE)
        var p = _sh(_E_PA0, s, _sh(_E_PA1, s, _sh(_E_PA2, s, _sh(_E_PA3, s, _sh(_E_PA4, s, _sh(_E_PA5, s, _E_PA6))))))
        var q = _sh(SF64_ONE, s, _sh(_E_QA1, s, _sh(_E_QA2, s, _sh(_E_QA3, s, _sh(_E_QA4, s, _sh(_E_QA5, s,
                                                                                               _E_QA6))))))
        if not negative:
            return sf64_sub(sf64_sub(SF64_ONE, _E_ERX), sf64_div(p, q))
        return sf64_add(SF64_ONE, sf64_add(_E_ERX, sf64_div(p, q)))
    if ix >= 0x403C0000:
        return _TWO if negative else SF64_ZERO
    var ax = x & ~SF64_SIGN
    var s = sf64_div(SF64_ONE, sf64_mul(ax, ax))
    var r: UInt64
    var q: UInt64
    if ix < 0x4006DB6D:
        r = _sh(_E_RA0, s, _sh(_E_RA1, s, _sh(_E_RA2, s, _sh(_E_RA3, s, _sh(_E_RA4, s, _sh(_E_RA5, s, _sh(_E_RA6, s,
                                                                                                         _E_RA7)))))))
        q = _sh(SF64_ONE, s, _sh(_E_SA1, s, _sh(_E_SA2, s, _sh(_E_SA3, s, _sh(_E_SA4, s, _sh(_E_SA5, s, _sh(_E_SA6, s,
                                                                                                  _sh(_E_SA7, s,
                                                                                                      _E_SA8))))))))
    else:
        if negative and ix >= 0x40180000:
            return _TWO
        r = _sh(_E_RB0, s, _sh(_E_RB1, s, _sh(_E_RB2, s, _sh(_E_RB3, s, _sh(_E_RB4, s, _sh(_E_RB5, s, _E_RB6))))))
        q = _sh(SF64_ONE, s, _sh(_E_SB1, s, _sh(_E_SB2, s, _sh(_E_SB3, s, _sh(_E_SB4, s, _sh(_E_SB5, s, _sh(_E_SB6, s,
                                                                                                         _E_SB7)))))))
    var z = ax & UInt64(0xFFFFFFFF00000000)
    var t = sf64_mul(sf64_exp(sf64_sub(sf64_mul(sf64_neg(z), z), _E_X5625)),
                     sf64_exp(sf64_add(sf64_mul(sf64_sub(z, ax), sf64_add(z, ax)), sf64_div(r, q))))
    return sf64_sub(_TWO, sf64_div(t, ax)) if negative else sf64_div(t, ax)
