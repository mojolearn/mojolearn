# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RESULT TABLE OF A MIXED-MODELS FIT (lane N-MIXBAYES, pass 3, 2026-12-06): the arithmetic the Python doors did
in their PACK, moved into core so the C member (mixedmodels/mixedmodels_member.mojo) and, in the Python pass, the
doors reach ONE body:

  * `mm_coef_table`: statsmodels' coefficient table from the coefficients and their covariance: `bse` (the square
    roots of the covariance's diagonal), `tvalues` (params / bse, canonical NaN) and `pvalues` (two-sided normal).
    The body of bindings/mixedmodels_unpack.mojo `mm_publish_coefs` (:194-210), word for word.
  * `mm_lmm_criteria`: MixedLM's llf / aic / bic from the profiled objective (bindings/mixedmodels_lmm_door.mojo
    :196-205: llf = -0.5 objective; ML: aic = -2 llf + 2 k, bic = -2 llf + k log n with k = p + q (q + 1) / 2 + 1;
    REML: NaN for both, as statsmodels).
  * `mm_glmm_criteria`: MixedGLM's llf / aic / bic / deviance (bindings/mixedmodels_lmm_door.mojo :290-296:
    llf = -0.5 objective - sum log y!, k = p + q (q + 1) / 2, deviance = the objective).

Every product goes through `mul` (checks/numerics `identical_mul64`) and every log through `logd`, as the doors
wrote them, so the words are the doors' words. The doors still hold their own copy until the Python pass switches
them to these functions (owed, listed in the lane's RESULT). Python-free, no module state; once per fit, p- or
1-sized: serial by nature (a handful of coefficients).
"""
from mixedmodels.common import mul, logd, sqrtd, mm_nan, mm_canon_nan, mm_two_sided, mm_theta_count


struct MmCoefTable(Movable):
    """The coefficient table of p coefficients: standard errors, z statistics, two-sided normal p-values."""
    var bse: List[Float64]
    var tvalues: List[Float64]
    var pvalues: List[Float64]

    def __init__(out self, var bse: List[Float64], var tvalues: List[Float64], var pvalues: List[Float64]):
        self.bse = bse^
        self.tvalues = tvalues^
        self.pvalues = pvalues^


def mm_coef_table(params: List[Float64], cov: List[Float64], p: Int) -> MmCoefTable:
    """bse, tvalues and pvalues of `params` (p words) under the p x p covariance `cov` (row-major): the doors' PACK
    (bindings/mixedmodels_unpack.mojo `mm_publish_coefs`)."""
    var width = p if p > 0 else 1
    var bse = List[Float64](length=width, fill=0.0)
    var tv = List[Float64](length=width, fill=0.0)
    var pv = List[Float64](length=width, fill=0.0)
    for k in range(p):  # small-loop(coefficients)
        bse[k] = sqrtd(cov[k * p + k])
        tv[k] = mm_canon_nan(params[k] / bse[k])
        pv[k] = mm_two_sided(tv[k])
    return MmCoefTable(bse^, tv^, pv^)


def mm_lmm_criteria(objective: Float64, reml: Bool, p: Int, q: Int, n: Int, more: Int = 0) -> Tuple[Float64, Float64, Float64]:
    """(llf, aic, bic) of a MixedLM fit (module note); `more`: its variance components less the parameters held fixed."""
    var llf = mul(-0.5, objective)
    if reml:
        return (llf, mm_nan(), mm_nan())
    var k = p + mm_theta_count(q) + 1 + more
    var aic = mul(-2.0, llf) + mul(2.0, Float64(k))
    var bic = mul(-2.0, llf) + mul(Float64(k), logd(Float64(n)))
    return (llf, aic, bic)


def mm_glmm_criteria(objective: Float64, log_factorials: Float64, p: Int, q: Int,
                     n: Int) -> Tuple[Float64, Float64, Float64]:
    """(llf, aic, bic) of a MixedGLM fit (module note); its deviance is `objective` itself."""
    var llf = mul(-0.5, objective) - log_factorials
    var k = p + mm_theta_count(q)
    var aic = mul(-2.0, llf) + mul(2.0, Float64(k))
    var bic = mul(-2.0, llf) + mul(Float64(k), logd(Float64(n)))
    return (llf, aic, bic)
