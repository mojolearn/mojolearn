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

lane w524 (2026-12-20, float64 Sequential models on the Apple GPU): `sf64_tanh` is core/tails64.mojo's `tanh64`,
statement for statement over these operations (the `identical` form the host, NVIDIA and AMD columns run). Lane
w530-t1a (2026-12-20): w524's `sf64_log1p`, `sf64_expm1` and `sf64_erfc` (soft twins of log1p64, expm1_64 and erfc64)
are deleted: those three are ONE body each now, core/special_d64.mojo `sd_log1p` / `sd_expm1` / `sd_erfc`, written
over core/d64_words.mojo's words, so the Apple column runs the same statements through these operations (the twins
had already drifted: an overflowing expm1 was NaN here and +inf on the host). Code recoverable at b430bd5652.
`sf64_from_i64` / `sf64_from_u64` are SoftFloat's `i64_to_f64` / `ui64_to_f64`, the correctly rounded conversion a
hardware `cvt.rn.f64.s64` / `.u64` makes for every 64-bit integer (`sf64_from_int` is exact only below 2^53).
"""

from std.memory import bitcast
from std.sys.info import is_apple_gpu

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
comptime _EXP_LO = UInt64(0xC0874910D52D3051)  # -745.13321910194110842: below it e^x rounds to 0 (`portable_exp64`)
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
    else:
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
    # ONE rounding tail for both cases (lane w953, 2026-12-27: Apple's Metal path inlines every call, so a second site of
    # `_round_pack` was a second copy of it in every sum of every kernel; the same statements, no compare added)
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
        # (+-0) + c for a finite c, which `sf64_add(sign_p << 63, c)` formed here until lane w953 (2026-12-27): c itself,
        # and +0 where c is the zero of the other sign (IEEE: x + (-x) is +0 in round-to-nearest). The same word for
        # every c (a subnormal, a normal number and either zero were read through `_add_mags` / `_sub_mags`), without
        # the whole addition, which Apple's Metal path inlined into every fused multiply-add of every kernel.
        if (c & ~SF64_SIGN) != 0 or sign_c == sign_p:
            return c
        return SF64_ZERO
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


# ---- exp and log as STEPS (lane w953, 2026-12-27) ---------------------------------------------------------------
# The Mojo compiler's Metal path marks every function of a kernel `alwaysinline`, so Apple's linker copies a function into
# every site that calls it: the 9 fused multiply-adds of the exponential and the 22 of the logarithm (two arms) stood, with
# their sums and products, once for every `dexp` and `dlog` of a kernel (11,800 and 31,500 instructions a site; a Student
# CDF kernel held some 570 and 400 of them and Apple's linker passed 4 GiB on it). Each function is therefore written as ONE
# STEP FUNCTION, whose step s selects the operands of the step's operation and runs it at the one site of its kind:
#   the straight form (`sf64_exp`, `sf64_log`: every caller but the Apple float64 words) runs the steps with s a
#     compile-time number, and for the logarithm with its two decisions (far from 1, below sqrt 1/2) taken once outside as
#     before: every select folds and what is left is `portable_exp64` / `portable_log64` statement for statement, the same
#     calls in the same order as until now (no compare, select or call added);
#   the looped form (`sf64_exp_looped`, `sf64_log_looped`: core/d64_words.mojo `dexp` / `dlog` in an Apple kernel only) runs
#     the same steps in a run-time loop: one fused multiply-add, one sum, one product and one quotient inlined a function.
# ONE BODY: both forms are the same step function, so the operations, their operands and their order are the same by
# construction (the same word on every column). A difference `a - c` with a constant c is written `a + (-c)`, which is the
# same computation in this file (`sf64_sub(a, b)` and `sf64_add(a, b ^ SF64_SIGN)` enter `_add_mags` / `_sub_mags` with the
# same arguments: those read b's exponent and fraction only).

comptime _EXP_STEPS = 11
comptime _LOG_STEPS = 22


@always_inline
def _exp_step(s: Int, x: UInt64, mut k: UInt64, mut r: UInt64, mut xx: UInt64, mut px: UInt64, mut qx: UInt64,
              mut y: UInt64, mut ki: Int):
    """Step s (0 .. 10) of `portable_exp64`: steps 0 .. 8 its nine fused multiply-adds in order (k; r twice; px twice; qx
    three times; 2 y + 1), with r * r after step 2, px * r after step 4 and px / (qx - px) after step 7; steps 9 and 10 the
    two scalings by a power of two."""
    if s <= 8:
        var a = x
        var b = _LOG2E
        var c = _HALF
        if s == 1:
            a = k
            b = _NC1
            c = x
        elif s == 2:
            a = k
            b = _NC2
            c = r
        elif s == 3:
            a = _P0
            b = xx
            c = _P1
        elif s == 4:
            a = px
            b = xx
            c = _P2
        elif s == 5:
            a = _Q0
            b = xx
            c = _Q1
        elif s == 6:
            a = qx
            b = xx
            c = _Q2
        elif s == 7:
            a = qx
            b = xx
            c = _Q3
        elif s == 8:
            a = _TWO
            b = y
            c = SF64_ONE
        var v = sf64_fma(a, b, c)
        if s == 0:
            k = sf64_floor(v)
        elif s <= 2:
            r = v
        elif s <= 4:
            px = v
        elif s <= 7:
            qx = v
        else:
            y = v
    if s == 7:
        y = sf64_div(px, sf64_sub(qx, px))
    if s == 8:
        ki = sf64_to_int(k)
    if s == 2 or s == 4 or s >= 9:
        var ma = r
        var mb = r
        if s == 4:
            ma = px
        elif s == 9:
            ma = y
            mb = UInt64((ki >> 1) + 1023) << 52
        elif s == 10:
            ma = y
            mb = UInt64(ki - (ki >> 1) + 1023) << 52
        var m = sf64_mul(ma, mb)
        if s == 2:
            xx = m
        elif s == 4:
            px = m
        else:
            y = m


@always_inline
def _exp_body[LOOPED: Bool](x: UInt64) -> UInt64:
    if sf64_is_nan(x):
        return SF64_NAN
    if sf64_gt(x, _EXP_HI):
        return SF64_INF
    if sf64_lt(x, _EXP_LO):
        return SF64_ZERO
    var k = SF64_ZERO
    var r = SF64_ZERO
    var xx = SF64_ZERO
    var px = SF64_ZERO
    var qx = SF64_ZERO
    var y = SF64_ZERO
    var ki = 0
    comptime if LOOPED:
        for s in range(_EXP_STEPS):  # small-loop(the eleven steps of one exponential)
            _exp_step(s, x, k, r, xx, px, qx, y, ki)
    else:
        comptime for s in range(_EXP_STEPS):
            _exp_step(s, x, k, r, xx, px, qx, y, ki)
    return y


def sf64_exp(x: UInt64) -> UInt64:
    """`portable_exp64`, statement for statement (the steps of `_exp_step`, each a compile-time one)."""
    return _exp_body[False](x)


def sf64_exp_looped(x: UInt64) -> UInt64:
    """`sf64_exp` with its steps in a run-time loop: the same operations on the same operands in the same order, each kind
    inlined once. For the float64 words of an Apple kernel (core/d64_words.mojo `dexp`)."""
    return _exp_body[True](x)


@always_inline
def _log_step(s: Int, far: Bool, low: Bool, m: UInt64, ye: UInt64, mut xm: UInt64, mut z: UInt64, mut num: UInt64,
              mut den: UInt64, mut w: UInt64):
    """Step s (0 .. 21) of `portable_log64` for a mantissa m in [1/2, 1), `far` its arm for an exponent beyond +-2 and `low`
    m below sqrt(1/2); ye the exponent as a double. The registers: xm the reduced argument, z first m - 1/2 or m - 1 and from
    step 4 on xm^2, num and den the two polynomials (in z for `far`, in xm else), w the running value; the answer is z.
      0, 1   far: z = m - 1/2, and - 1/2 again unless low; near and not low: xm = m - 1
      2      far: w = 1/2 (z if low else m) + 1/2; near and low: xm = 2 m - 1
      3      far: xm = z / w                               4   z = xm xm
      5 .. 9 num = c0 v + c1, then num v + c (two more steps for far, four for near)
      10     den = v + d0;  11 .. 14 den = den v + d (two steps for far, four for near)
      15 .. 17 w = xm ((z num) / den)                      18  w = ye C2 + w
      19     near: w = z (-1/2) + w                        20  z = w + xm (far), xm + w (near)     21  z = ye C1 + z"""
    var v = z if far else xm
    # the step's fused multiply-add, if it has one
    var fused = False
    var fa = SF64_ZERO
    var fb = SF64_ZERO
    var fc = SF64_ZERO
    if s == 2:
        if far:
            fused = True
            fa = _HALF
            fb = z if low else m
            fc = _HALF
        elif low:
            fused = True
            fa = _TWO
            fb = m
            fc = _NONE
    elif s == 5:
        fused = True
        fa = _L_R0 if far else _L_P0
        fb = v
        fc = _L_R1 if far else _L_P1
    elif s == 6:
        fused = True
        fa = num
        fb = v
        fc = _L_R2 if far else _L_P2
    elif s >= 7 and s <= 9:
        if not far:
            fused = True
            fa = num
            fb = v
            fc = _L_P3
            if s == 8:
                fc = _L_P4
            elif s == 9:
                fc = _L_P5
    elif s == 11:
        fused = True
        fa = den
        fb = v
        fc = _L_S1 if far else _L_Q1
    elif s == 12:
        fused = True
        fa = den
        fb = v
        fc = _L_S2 if far else _L_Q2
    elif s == 13 or s == 14:
        if not far:
            fused = True
            fa = den
            fb = v
            fc = _L_Q3 if s == 13 else _L_Q4
    elif s == 18:
        fused = True
        fa = ye
        fb = _L_C2
        fc = w
    elif s == 19:
        if not far:
            fused = True
            fa = z
            fb = _NHALF
            fc = w
    elif s == 21:
        fused = True
        fa = ye
        fb = _L_C1
        fc = z
    if fused:
        var got = sf64_fma(fa, fb, fc)
        if s == 2:
            if far:
                w = got
            else:
                xm = got
        elif s <= 9:
            num = got
        elif s <= 14:
            den = got
        elif s <= 19:
            w = got
        else:
            z = got
    # the step's sum, if it has one
    var added = False
    var aa = SF64_ZERO
    var ab = SF64_ZERO
    if s == 0:
        if far or not low:
            added = True
            aa = m
            ab = _NHALF if far else _NONE
    elif s == 1:
        if far and not low:
            added = True
            aa = z
            ab = _NHALF
    elif s == 10:
        added = True
        aa = v
        ab = _L_S0 if far else _L_Q0
    elif s == 20:
        added = True
        aa = w if far else xm
        ab = xm if far else w
    if added:
        var total = sf64_add(aa, ab)
        if s == 0 and not far:
            xm = total
        elif s == 10:
            den = total
        else:
            z = total
    # the step's product
    if s == 4 or s == 15 or s == 17:
        var ma = xm
        var mb = xm
        if s == 15:
            ma = z
            mb = num
        elif s == 17:
            mb = num
        var product = sf64_mul(ma, mb)
        if s == 4:
            z = product
        elif s == 15:
            num = product
        else:
            w = product
    # the step's quotient
    if (s == 3 and far) or s == 16:
        var quotient = sf64_div(z if s == 3 else num, w if s == 3 else den)
        if s == 3:
            xm = quotient
        else:
            num = quotient


@always_inline
def _log_body[LOOPED: Bool](x_in: UInt64) -> UInt64:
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
    var far = e > 2 or e < -2
    var low = sf64_lt(m, _SQRTH)
    var xm = SF64_ZERO
    var z = SF64_ZERO
    var num = SF64_ZERO
    var den = SF64_ZERO
    var w = SF64_ZERO
    comptime if LOOPED:
        var ye = sf64_from_int(e - 1 if low else e)
        for s in range(_LOG_STEPS):  # small-loop(the twenty-two steps of one logarithm)
            _log_step(s, far, low, m, ye, xm, z, num, den, w)
    else:
        # the two decisions once, as before, with the exponent's step down in the arm that takes it; under each the steps are
        # compile-time ones
        if far:
            if low:
                var ye = sf64_from_int(e - 1)
                comptime for s in range(_LOG_STEPS):
                    _log_step(s, True, True, m, ye, xm, z, num, den, w)
            else:
                var ye = sf64_from_int(e)
                comptime for s in range(_LOG_STEPS):
                    _log_step(s, True, False, m, ye, xm, z, num, den, w)
        elif low:
            var ye = sf64_from_int(e - 1)
            comptime for s in range(_LOG_STEPS):
                _log_step(s, False, True, m, ye, xm, z, num, den, w)
        else:
            var ye = sf64_from_int(e)
            comptime for s in range(_LOG_STEPS):
                _log_step(s, False, False, m, ye, xm, z, num, den, w)
    return z


def sf64_log(x_in: UInt64) -> UInt64:
    """`portable_log64`, statement for statement (the steps of `_log_step`, each a compile-time one)."""
    return _log_body[False](x_in)


def sf64_log_looped(x_in: UInt64) -> UInt64:
    """`sf64_log` with its steps in a run-time loop: the same operations on the same operands in the same order, each kind
    inlined once. For the float64 words of an Apple kernel (core/d64_words.mojo `dlog`)."""
    return _log_body[True](x_in)


def sf64_pow(x: UInt64, p: UInt64) -> UInt64:
    """`checks/numerics.mojo::portable_pow64`, statement for statement, over
    these operations (lane cpu4-umap, 2026-10-04): the UMAP transform's
    attraction term and supervised UMAP's set intersection run it on the
    device on every vendor, the host column runs this same function."""
    return sf64_pow_inlined(x, p)


@always_inline
def sf64_pow_inlined(x: UInt64, p: UInt64) -> UInt64:
    """`sf64_pow`'s body, for a loop's turns in an Apple kernel (lane w953 round 5: core/special_bessel_d64.mojo holds the
    power at one site, and a short loop keeps one site only where its body is the inlined function, AGENTS.md part 6)."""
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

    var power = sf64_mul(p, _pow_log(axb))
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
            magnitude = sf64_mul(_pow_exp(shifted), UInt64(511) << 52)
    else:
        magnitude = _pow_exp(power)
    return magnitude | sign


@always_inline
def _pow_log(x: UInt64) -> UInt64:
    """`sf64_pow`'s logarithm: `sf64_log`, in an Apple kernel with its steps in a loop (`sf64_log_looped`, the same word; lane
    w953 round 5: every site of the power held the 22 steps written out, some 31,000 instructions)."""
    comptime if is_apple_gpu():
        return sf64_log_looped(x)
    else:
        return sf64_log(x)


@always_inline
def _pow_exp(x: UInt64) -> UInt64:
    """`sf64_pow`'s exponential: `sf64_exp`, in an Apple kernel `sf64_exp_looped` (the same word)."""
    comptime if is_apple_gpu():
        return sf64_exp_looped(x)
    else:
        return sf64_exp(x)


# ---- the GBDT probability links, one row-element each -------------------


# (both inlined: a row of a predict_proba or Platt kernel held these statements in its own loop and takes no call for them)
@always_inline
def sf64_sigmoid_f64(raw: UInt64) -> UInt64:
    """`1 / (1 + exp(-raw))` in double."""
    var e = sf64_exp(sf64_neg(raw))
    return sf64_div(SF64_ONE, sf64_add(SF64_ONE, e))


@always_inline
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
