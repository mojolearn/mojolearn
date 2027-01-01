# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of a conformal request (lane cov-nf-c-gpu-conformal, 2026-12-01): `run_host(address, count)` runs
conformal/request.mojo's ops on the host cores with the family's host functions (each row-independent loop split
across the cores; every body is conformal/words.mojo, the device column's too). The doors call it with the GIL
released for a call whose admitted device is the host; conformal/device.mojo `run_device` is the device column of
the same request. Typed Mojo only; no module state.
"""
from conformal.common import F64P, U8P, I32P, assign_folds
from conformal.request import (
    ConfReq, CR_SPLIT, CR_SORTED_IV, CR_CLASS, CR_CLASS_SETS, CR_REG_COVERAGE, CR_REG_WIDTH, CR_CLASS_COVERAGE,
    CR_CLASS_WIDTH, CR_FOLDS, CR_CROSS, CR_CROSS_IV, CR_AGGREGATE, CR_CQR, CR_CQR_IV, CR_ACI,
    CR_LOG,
)
from conformal.split import split_calibrate_into, split_intervals, level_ranks, level_quantiles, residual_logs
from conformal.classify import class_calibrate, class_sets, class_sets_words
from conformal.metrics import regression_coverage_into, regression_width_into, class_coverage_into, class_width_into
from conformal.cross import cross_run, cross_intervals, aggregate_folds
from conformal.cqr import cqr_calibrate_into, cqr_intervals
from conformal.aci import aci_run
from core.d64_words import dv


@always_inline
def _f(address: Int) -> F64P:
    return F64P(unsafe_from_address=address)


def _sorted_intervals(sorted: F64P, m: Int, levels: F64P, nl: Int, clip: Bool, yhat: F64P, sigma: F64P, n: Int,
                      normalized: Bool, dst: F64P):
    var ranks = level_ranks(m, levels, nl)
    var q = level_quantiles(sorted, m, ranks, clip)
    split_intervals(yhat, sigma, n, normalized, q, dst)


def _host_split(q: ConfReq):
    var m = q.m
    var normalized = q.flag != 0
    var scores = List[Float64](length=max(m, 1) if q.out1 == 0 else 1, fill=0.0)
    var sorted = List[Float64](length=max(m, 1) if q.out2 == 0 else 1, fill=0.0)
    var sp = _f(Int(scores.unsafe_ptr()))
    if q.out1 != 0:
        sp = _f(q.out1)
    var op = _f(Int(sorted.unsafe_ptr()))
    if q.out2 != 0:
        op = _f(q.out2)
    # sigma is read only when normalized: the score inputs stand in for it otherwise (never read)
    var sigma_c = _f(q.in1)
    if normalized:
        sigma_c = _f(q.in2)
    split_calibrate_into(_f(q.in0), _f(q.in1), sigma_c, m, normalized, sp, op)
    if q.n > 0:
        var sigma = _f(q.in3)
        if normalized:
            sigma = _f(q.in4)
        _sorted_intervals(op, m, _f(q.levels), q.nl, q.clip != 0, _f(q.in3), sigma, q.n, normalized, _f(q.out0))
    _ = len(scores)
    _ = len(sorted)


def _host_class(q: ConfReq):
    var cal = class_calibrate(_f(q.in0), _f(q.in1), q.m, q.k, q.kind, q.kreg, dv(q.w0), q.last, q.seed,
                              _f(q.levels), q.nl)
    var qp = _f(q.out1)
    var kp = _f(q.out2)
    for l in range(q.nl):  # small-loop(confidence levels: the door's q and k_reg words)
        if q.out1 != 0:
            qp[unsafe_offset=l] = cal.q[l]
        if q.out2 != 0:
            kp[unsafe_offset=l] = Float64(cal.k_reg[l])
    if q.out3 != 0:
        var dst = _f(q.out3)
        for i in range(len(cal.scores)):  # small-loop(the scores the door keeps: one copy into its buffer)
            dst[unsafe_offset=i] = cal.scores[i]
    if q.n > 0:
        class_sets(_f(q.in3), q.n, q.k, q.kind, q.last, dv(q.w0), q.seed, cal, U8P(unsafe_from_address=q.out0))


def _host_cqr(q: ConfReq):
    var m = q.m
    var scores = List[Float64](length=max(2 * m, 1) if q.out1 == 0 else 1, fill=0.0)
    var sl = List[Float64](length=max(m, 1) if q.out2 == 0 else 1, fill=0.0)
    var sh = List[Float64](length=max(m, 1) if q.out3 == 0 else 1, fill=0.0)
    var ss = List[Float64](length=max(m, 1) if q.out4 == 0 else 1, fill=0.0)
    var scp = _f(Int(scores.unsafe_ptr()))
    if q.out1 != 0:
        scp = _f(q.out1)
    var slp = _f(Int(sl.unsafe_ptr()))
    if q.out2 != 0:
        slp = _f(q.out2)
    var shp = _f(Int(sh.unsafe_ptr()))
    if q.out3 != 0:
        shp = _f(q.out3)
    var ssp = _f(Int(ss.unsafe_ptr()))
    if q.out4 != 0:
        ssp = _f(q.out4)
    cqr_calibrate_into(_f(q.in0), _f(q.in1), _f(q.in2), m, scp, slp, shp, ssp)
    if q.n > 0:
        cqr_intervals(_f(q.in3), _f(q.in4), q.n, slp, shp, ssp, m, dv(q.w0), q.flag != 0, q.clip != 0, _f(q.out0))
    _ = len(scores)
    _ = len(sl)
    _ = len(sh)
    _ = len(ss)


def run_request_host(q: ConfReq) raises:
    """RUN of one request on the host column."""
    var op = q.op
    if op == CR_SPLIT:
        _host_split(q)
    elif op == CR_SORTED_IV:
        var normalized = q.flag != 0
        var sigma = _f(q.in3)
        if normalized:
            sigma = _f(q.in4)
        _sorted_intervals(_f(q.in0), q.m, _f(q.levels), q.nl, q.clip != 0, _f(q.in3), sigma, q.n, normalized,
                          _f(q.out0))
    elif op == CR_LOG:
        residual_logs(_f(q.in0), q.n, q.flag != 0, _f(q.out0))
    elif op == CR_CLASS:
        _host_class(q)
    elif op == CR_CLASS_SETS:
        class_sets_words(_f(q.in3), q.n, q.k, q.kind, q.last, dv(q.w0), q.seed, _f(q.in0), _f(q.in1), q.nl,
                         U8P(unsafe_from_address=q.out0))
    elif op == CR_REG_COVERAGE:
        regression_coverage_into(_f(q.in0), q.n, _f(q.in1), q.nl, _f(q.out0))
    elif op == CR_REG_WIDTH:
        regression_width_into(_f(q.in1), q.n, q.nl, _f(q.out0))
    elif op == CR_CLASS_COVERAGE:
        class_coverage_into(_f(q.in0), q.n, U8P(unsafe_from_address=q.in2), q.k, q.nl, _f(q.out0))
    elif op == CR_CLASS_WIDTH:
        class_width_into(U8P(unsafe_from_address=q.in2), q.n, q.k, q.nl, _f(q.out0))
    elif op == CR_FOLDS:
        assign_folds(q.n, q.k, q.seed, I32P(unsafe_from_address=q.out0))
    elif op == CR_CROSS:
        # yhat is read only by method "base": the fold predictions stand in for it otherwise (never read)
        var yhat = _f(q.in3)
        if q.in4 != 0:
            yhat = _f(q.in4)
        cross_run(_f(q.in0), _f(q.in1), _f(q.in2), q.n, _f(q.in3), q.k, q.m, yhat, q.kind, _f(q.levels), q.nl,
                  q.clip != 0, _f(q.out0))
    elif op == CR_CROSS_IV:
        var yhat = _f(q.in3)
        if q.in4 != 0:
            yhat = _f(q.in4)
        cross_intervals(_f(q.in0), _f(q.in5), _f(q.in2), q.n, _f(q.in3), q.k, q.m, yhat, q.kind, _f(q.levels),
                        q.nl, q.clip != 0, _f(q.out0))
    elif op == CR_AGGREGATE:
        aggregate_folds(_f(q.in3), q.m, q.k, q.kind, _f(q.out0))
    elif op == CR_CQR:
        _host_cqr(q)
    elif op == CR_CQR_IV:
        cqr_intervals(_f(q.in3), _f(q.in4), q.n, _f(q.in0), _f(q.in1), _f(q.in2), q.m, dv(q.w0), q.flag != 0,
                      q.clip != 0, _f(q.out0))
    elif op == CR_ACI:
        aci_run(_f(q.in0), _f(q.in1), q.n, dv(q.w0), dv(q.w1), q.kreg, _f(q.out0), _f(q.out1))
    else:
        raise Error("RuntimeError: unknown conformal request " + String(op))


def run_host(address: Int, count: Int) raises:
    """RUN of the request of `count` words at `address` on the host column."""
    run_request_host(ConfReq.read(address, count))
