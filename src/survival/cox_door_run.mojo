# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CoxPHFitter's statistics and row remap on typed values (lane typed-core-L9, wave 6; the form of
survival/door_run.mojo): what bindings/survival_cox_door.mojo computed inline between RUN and PACK, MOVED UNCHANGED
here (the same expressions, in the same order, the same loops). Python-free: typed lists and addresses only.

    cox_fit_summary(beta, std, variance, p, alpha)   the per-coefficient summary (survival_cox_fit's PACK loop)
    cox_naive_variance_units(hess, std, p)           the robust fit's naive variance in the covariates' units
    cox_aic_partial(ll, p)                           AIC_partial_
    cox_lr_test(ll, ll0, dof)                        the likelihood-ratio read's statistic and p-value
    cox_remap_strata(codes, mapped, dst, m)          every row's given stratum code to the fitted one (parallel)

CauseSpecificCoxFitter reads each cause's params / se from `cox_fit_summary`'s result (bindings/survx_cr_door.mojo).
"""
from std.math import inf, sqrt
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import I32P, mul, expd, logd, tasks_for, normal_quantile
from core.tails64 import chi2_sf, normal_sf2  # the one tail body (survival/common.mojo's aliases removed)
from survival.run import naive_variance


struct CoxSummary(Movable):
    """The fitted coefficients' summary: params (log hazard ratios in the covariates' units), hazard ratios,
    standard errors, z, two-sided p, the interval (lo, hi, interleaved in ci), the exponentiated interval, -log2(p)
    and the comparison zeros."""
    var params: List[Float64]
    var hr: List[Float64]
    var se: List[Float64]
    var z: List[Float64]
    var pv: List[Float64]
    var ci: List[Float64]
    var lo: List[Float64]
    var hi: List[Float64]
    var elo: List[Float64]
    var ehi: List[Float64]
    var nlp: List[Float64]
    var zero: List[Float64]

    def __init__(out self, p: Int):
        self.params = List[Float64](length=p, fill=0.0)
        self.hr = List[Float64](length=p, fill=0.0)
        self.se = List[Float64](length=p, fill=0.0)
        self.z = List[Float64](length=p, fill=0.0)
        self.pv = List[Float64](length=p, fill=0.0)
        self.ci = List[Float64](length=2 * p, fill=0.0)
        self.lo = List[Float64](length=p, fill=0.0)
        self.hi = List[Float64](length=p, fill=0.0)
        self.elo = List[Float64](length=p, fill=0.0)
        self.ehi = List[Float64](length=p, fill=0.0)
        self.nlp = List[Float64](length=p, fill=0.0)
        self.zero = List[Float64](length=p, fill=0.0)


def cox_fit_summary(out_beta: List[Float64], out_std: List[Float64], out_variance: List[Float64], p: Int,
                    alpha: Float64) -> CoxSummary:
    """bindings/survival_cox_door.mojo `survival_cox_fit` PACK loop, moved unchanged."""
    var s = CoxSummary(p)
    var q = normal_quantile(1.0 - alpha / 2.0)
    for j in range(p):  # small-loop(p: coefficients)
        s.params[j] = out_beta[j] / out_std[j]
        s.hr[j] = expd(s.params[j])
        s.se[j] = sqrt(out_variance[j * p + j])
        s.z[j] = s.params[j] / s.se[j]
        s.pv[j] = normal_sf2(s.z[j])
        s.lo[j] = s.params[j] - mul(q, s.se[j])
        s.hi[j] = s.params[j] + mul(q, s.se[j])
        s.ci[2 * j] = s.lo[j]
        s.ci[2 * j + 1] = s.hi[j]
        s.elo[j] = expd(s.lo[j])
        s.ehi[j] = expd(s.hi[j])
        s.nlp[j] = -logd(s.pv[j]) / logd(2.0) if s.pv[j] > 0.0 else inf[DType.float64]()
    return s^


def cox_naive_variance_units(out_hess: List[Float64], out_std: List[Float64], p: Int) raises -> List[Float64]:
    """lifelines 0.30.3 coxph_fitter.py:1265, 2148-2153: the sandwich feeds only the standard errors (and from them
    the intervals, z and p); variance_matrix_ stays the naive -H^-1 / (std std^T). Robust fits only: the p x p inverse
    of the last (penalized) Hessian, once per fit. Moved unchanged from the door."""
    var naive = naive_variance(out_hess, p)
    for a in range(p):  # small-loop(p x p: back to the covariates' units)
        for c in range(p):
            naive[a * p + c] = naive[a * p + c] / mul(out_std[a], out_std[c])
    return naive^


def cox_aic_partial(ll: Float64, p: Int) -> Float64:
    """AIC_partial_ (the door's expression)."""
    # w95-census-c (2026-12-14): the products pinned (exact powers of two either way; pinned so no build fuses
    # them: census sites cox_tv_finish, surv_cox_pack, _survival_run 1/0)
    return mul(-2.0, ll) + mul(2.0, Float64(p))


def cox_lr_test(ll: Float64, ll0: Float64, dof: Int) -> Tuple[Float64, Float64]:
    """The likelihood-ratio read: (statistic, chi-squared p-value with `dof` degrees of freedom)."""
    var stat = 2.0 * (ll - ll0)
    return (stat, chi2_sf(stat, dof))


def cox_remap_strata(codes_address: Int, mapped_address: Int, dst_address: Int, m: Int):
    """Every row's given stratum code (int32 at `codes_address`) mapped through `mapped` (int32, one per given label)
    into the m int32 words at `dst_address`, parallel over chunks of rows. The door's `_strata_codes` remap."""
    var cp = I32P(unsafe_from_address=codes_address)
    var mp = I32P(unsafe_from_address=mapped_address)
    var dst = I32P(unsafe_from_address=dst_address)
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def remap(unit: Int) {imm m, imm chunk, imm cp, imm mp, imm dst}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            dst[unsafe_offset=i] = mp[unsafe_offset=Int(cp[unsafe_offset=i])]

    host_parallelize(remap, units)
