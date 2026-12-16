# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The standard normal quantile over float64 words (lane cov-nf-c-gpu-bayesbe, 2026-12-01, the GPU-gap round): the
rank normalization of the convergence diagnostics (bayes/diagnostics.mojo `z_scale`) on the host loop and in the
device kernel, one body.

It is `bindings/normal_dist_helpers_run.mojo` `normal_inv_cdf64` (Wichura's AS241, PPND16) statement for statement
over core/d64_words.mojo: the same coefficients (as their IEEE words, so no float64 value exists in a kernel), the
same Horner order innermost first, products through `dmul` (never fused), the logarithm through `dlog` (the portable
float64 logarithm on the host, its soft twin on the device), sqrt and division IEEE. On the host every operation is the
host double operation of the original, so the host words are unchanged; the device words equal them by IEEE.
No module state.
"""
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dsub, dmul, ddiv, dsqrt, dlog, dle, dlt, dabs, dneg

comptime _Q425 = UInt64(0x3FDB333333333333)    # 0.425
comptime _R0 = UInt64(0x3FC71EB851EB851F)      # 0.180625
comptime _FIVE = UInt64(0x4014000000000000)    # 5.0
comptime _C16 = UInt64(0x3FF999999999999A)     # 1.6


@always_inline
def _h8(c0: D64, c1: D64, c2: D64, c3: D64, c4: D64, c5: D64, c6: D64, c7: D64, z: D64) -> D64:
    """c0 + z (c1 + z (... + z c7)), innermost first (the original's `_h8`)."""
    var r = c7
    r = dadd(c6, dmul(z, r))
    r = dadd(c5, dmul(z, r))
    r = dadd(c4, dmul(z, r))
    r = dadd(c3, dmul(z, r))
    r = dadd(c2, dmul(z, r))
    r = dadd(c1, dmul(z, r))
    return dadd(c0, dmul(z, r))


@always_inline
def d64_normal_inv_cdf(p: D64) -> D64:
    """The standard normal quantile (AS241) of a word 0 < p < 1."""
    var q = dsub(p, D64_HALF)
    if dle(dabs(q), _Q425):
        var r = dsub(_R0, dmul(q, q))
        var num = dmul(_h8(UInt64(0x400B18D91E9EEF75), UInt64(0x4060A4888B1A436E), UInt64(0x409ECE5D2213C0CC),
                           UInt64(0x40CAD1D8CD4EE71D), UInt64(0x40E66C3E869B752A), UInt64(0x40F06C1C55B78F20),
                           UInt64(0x40E052D26B2E45E4), UInt64(0x40A39A296F7D925E), r), q)
        var den = _h8(D64_ONE, UInt64(0x4045281B386E1AB5), UInt64(0x4085797EFDC8B3F7), UInt64(0x40B512322E75C89F),
                      UInt64(0x40D4B772D5D65266), UInt64(0x40E3317CAA64F4BE), UInt64(0x40DC0E457CB1AE76),
                      UInt64(0x40B46A7ECA984B69), r)
        return dadd(D64_ZERO, dmul(ddiv(num, den), D64_ONE))
    var r = p if dle(q, D64_ZERO) else dsub(D64_ONE, p)
    r = dsqrt(dneg(dlog(r)))
    var num: D64
    var den: D64
    if dle(r, _FIVE):
        r = dsub(r, _C16)
        num = _h8(UInt64(0x3FF6C665FDE9526A), UInt64(0x4012857748CAB19B), UInt64(0x401713F71462256A),
                  UInt64(0x400D2ECB1A3D02C4), UInt64(0x3FF453CC085375B2), UInt64(0x3FCEF2ABB9B85C37),
                  UInt64(0x3F9744EB6C45EC67), UInt64(0x3F49615AC0B7ACE9), r)
        den = _h8(D64_ONE, UInt64(0x40006CEFBB46A449), UInt64(0x3FFAD278E6526633), UInt64(0x3FE61292F23385C9),
                  UInt64(0x3FC2F5123394F040), UInt64(0x3F8F207A7EAB17BF), UInt64(0x3F41F18CBFDF2728),
                  UInt64(0x3E120D3F686439E4), r)
    else:
        r = dsub(r, _FIVE)
        num = _h8(UInt64(0x401AA1B1C13EE526), UInt64(0x4015DAEA6E875003), UInt64(0x3FFC8EA6461FA445),
                  UInt64(0x3FD2FAD9315255CF), UInt64(0x3F9B2B41193B4EE7), UInt64(0x3F545C1908425345),
                  UInt64(0x3EFC6EC6CC59E02A), UInt64(0x3E8AFB74D693BF93), r)
        den = _h8(D64_ONE, UInt64(0x3FE331D34FC7D77F), UInt64(0x3FC186EB183443FB), UInt64(0x3F8E76F93215462A),
                  UInt64(0x3F49C8BC979DC5D7), UInt64(0x3EF35C2C496374BF), UInt64(0x3E831446F740B9E0),
                  UInt64(0x3CE269BFF1F8C190), r)
    var x = ddiv(num, den)
    if dlt(q, D64_ZERO):
        x = dneg(x)
    return dadd(D64_ZERO, dmul(x, D64_ONE))
