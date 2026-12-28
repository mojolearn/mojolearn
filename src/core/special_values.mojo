# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ELEMENT WORD OF EVERY PUBLIC SPECIAL FUNCTION OF THIS TABLE (lane w530-t1, 2026-12-20): `sp_value_d64[OP]` and
`sp_value_f32[OP]`, the one element of `special.<name>` that the host loop and the device kernel of
core/special_fn_entry.mojo both call (AGENTS.md "One body per operation"). OP is a compile-time parameter, chosen once
per call: a kernel never chooses among the formulas by a run-time code (AGENTS.md part 6).

WHICH BODY. A float64 element is the float64 body of core/special_d64.mojo. A float32 element is the product's float32
body where the product has one (the bodies its float32 algorithms already run, so `special.erf` of a float32 array is
the erf every float32 kernel computes):

  erf      checks/numerics.mojo `identical_erf` (Cephes erff)       ndtri    `identical_ndtri` (AS 241 PPND7)
  erfc     `identical_erfc` (Cephes erfcf)                          expit    `identical_sigmoid`
  ndtr     `identical_ndtr` (0.5 erfc(-x / sqrt 2))                 log1p    `identical_log1p`
  gammaln  core/special_scalar.mojo `special_lgamma`                softplus `identical_softplus`
  digamma  core/special_scalar.mojo `special_digamma`
  zeta, polygamma  core/special_scalar.mojo `special_zeta_f32`, `special_riemann_zeta_f32`, `special_polygamma_f32`
           (lane w530-t19: the float32 zeta body; its order-2 instance is the tape's trigamma)

and otherwise the float64 body on the exactly widened arguments, rounded once to float32 and flushed (logit,
log_expit, expm1, xlogy, xlog1py, entr, rel_entr, i0): SciPy's float32 loops compute these in float64 and round too.
Every NaN result is the canonical quiet word.

WHAT IS NOT HERE (lane w530-t1a, 2026-12-20). The incomplete gamma and beta functions and their inverses (`gammainc`,
`gammaincc`, `betainc`, `betaincinv`) are the distribution-tail table's (lane w530-t2, core/special_tails_eval.mojo,
mojolearn.special.tails.v1), on its one body; this table defined them a second time and no longer does. `sinpi` /
`cospi` are not public: no reference AGENTS.md names has them (SciPy's `_sinpi` / `_cospi` are private, NumPy and
PyTorch have none); core/d64_math.mojo `dsinpi` / `dcospi` stay internal bodies.

The operation codes are the entry's (core/special_fn_entry.mojo SPECIAL_FN_OPERATIONS) and `sp_arity` their argument
counts. No state.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_erf, identical_erfc, identical_ndtr, identical_ndtri, identical_sigmoid, identical_log1p,
    identical_softplus,
)
from core.special_scalar import (
    special_lgamma, special_digamma, special_zeta_f32, special_polygamma_f32, special_riemann_zeta_f32,
)
from core.d64_words import D64, dfrom_f32
from core.special_d64 import (
    sd_erf, sd_erfc, sd_ndtr_held, sd_ndtri, sd_gammaln_pub, sd_digamma_pub, sd_expit, sd_logit, sd_log_expit, sd_log1p,
    sd_expm1, sd_xlogy, sd_xlog1py, sd_entr, sd_rel_entr, sd_softplus, sd_i0, sd_round_f32, sd_zeta, sd_polygamma,
    sd_zeta_riemann,
)

comptime SP_ERF = 1
comptime SP_ERFC = 2
comptime SP_NDTR = 3
comptime SP_NDTRI = 4
comptime SP_GAMMALN = 5
comptime SP_DIGAMMA = 6
comptime SP_EXPIT = 7
comptime SP_LOGIT = 8
comptime SP_LOG_EXPIT = 9
comptime SP_LOG1P = 10
comptime SP_EXPM1 = 11
comptime SP_XLOGY = 12
comptime SP_XLOG1PY = 13
comptime SP_ENTR = 14
comptime SP_REL_ENTR = 15
comptime SP_SOFTPLUS = 16
comptime SP_I0 = 17
#: lane w530-t19: the Hurwitz zeta zeta(x, q) (the row `special.zeta` with q given) and polygamma(n, x)
comptime SP_ZETA = 18
comptime SP_POLYGAMMA = 19
#: the Riemann zeta zeta(x): the row `special.zeta` with q absent (the entry turns code 18 into 20 at admission when
#: the second argument is not lent; SciPy's own `zeta` calls its private `_riemann_zeta` the same way)
comptime SP_ZETA_RIEMANN = 20
#: the first code and one past the last (the entry's compile-time dispatch runs over [SP_FIRST, SP_END))
comptime SP_FIRST = 1
comptime SP_END = 21
#: the most arguments an operation of this table takes (the entry's request carries this many argument slots)
comptime SP_ARITY_MAX = 2

#: the canonical quiet float32 NaN
comptime _NAN32_BITS = UInt32(0x7FC00000)


@always_inline
def sp_arity(op: Int) -> Int:
    """The argument count of operation `op` (0: not an operation). Evaluated at compile time by the entry's element
    (`comptime arity = sp_arity(OP)`, the form statespace/device.mojo uses for `ss_local_words`) and once per call at
    admission."""
    if op == SP_XLOGY or op == SP_XLOG1PY or op == SP_REL_ENTR or op == SP_ZETA or op == SP_POLYGAMMA:
        return 2
    if op >= SP_FIRST and op < SP_END:
        return 1
    return 0


@always_inline
def sp_value_d64[OP: Int](a: D64, b: D64) -> D64:
    """The float64 element of operation OP at (a, b) (b is not read by a one-argument operation)."""
    comptime if OP == SP_ERF:
        return sd_erf(a)
    elif OP == SP_ERFC:
        return sd_erfc(a)
    elif OP == SP_NDTR:
        return sd_ndtr_held(a)
    elif OP == SP_NDTRI:
        return sd_ndtri(a)
    elif OP == SP_GAMMALN:
        return sd_gammaln_pub(a)
    elif OP == SP_DIGAMMA:
        return sd_digamma_pub(a)
    elif OP == SP_EXPIT:
        return sd_expit(a)
    elif OP == SP_LOGIT:
        return sd_logit(a)
    elif OP == SP_LOG_EXPIT:
        return sd_log_expit(a)
    elif OP == SP_LOG1P:
        return sd_log1p(a)
    elif OP == SP_EXPM1:
        return sd_expm1(a)
    elif OP == SP_XLOGY:
        return sd_xlogy(a, b)
    elif OP == SP_XLOG1PY:
        return sd_xlog1py(a, b)
    elif OP == SP_ENTR:
        return sd_entr(a)
    elif OP == SP_REL_ENTR:
        return sd_rel_entr(a, b)
    elif OP == SP_SOFTPLUS:
        return sd_softplus(a)
    elif OP == SP_ZETA:
        return sd_zeta(a, b)
    elif OP == SP_POLYGAMMA:
        return sd_polygamma(a, b)
    elif OP == SP_ZETA_RIEMANN:
        return sd_zeta_riemann(a)
    else:
        comptime assert OP == SP_I0, "core/special_values.mojo: unknown special-function operation"
        return sd_i0(a)


@always_inline
def _canon32(x: Float32) -> Float32:
    """The canonical quiet NaN for every NaN, the word itself otherwise."""
    if x != x:
        return bitcast[DType.float32](_NAN32_BITS)
    return x


@always_inline
def sp_value_f32[OP: Int](a: Float32, b: Float32) -> Float32:
    """The float32 element of operation OP at (a, b) (module note: the product's float32 body, else the float64 body
    rounded once)."""
    comptime if OP == SP_ERF:
        return _canon32(ftz(identical_erf(a)))
    elif OP == SP_ERFC:
        return _canon32(identical_erfc(a))
    elif OP == SP_NDTR:
        return _canon32(identical_ndtr(a))
    elif OP == SP_NDTRI:
        return _canon32(identical_ndtri(a))
    elif OP == SP_GAMMALN:
        return _canon32(special_lgamma(a))
    elif OP == SP_DIGAMMA:
        return _canon32(special_digamma(a))
    elif OP == SP_EXPIT:
        return _canon32(ftz(identical_sigmoid(ftz(a))))
    elif OP == SP_LOG1P:
        return _canon32(ftz(identical_log1p(ftz(a))))
    elif OP == SP_SOFTPLUS:
        return _canon32(ftz(identical_softplus(ftz(a))))
    elif OP == SP_ZETA:
        return _canon32(special_zeta_f32(a, b))
    elif OP == SP_POLYGAMMA:
        return _canon32(special_polygamma_f32(a, b))
    elif OP == SP_ZETA_RIEMANN:
        return _canon32(special_riemann_zeta_f32(a))
    else:
        return sd_round_f32(sp_value_d64[OP](dfrom_f32(a), dfrom_f32(b)))
