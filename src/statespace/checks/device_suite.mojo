# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The state-space family's device check (lane nf-kalman, 2026-12-01): every operation and form on the device
(statespace/device.mojo) writes the host column's words (statespace/host.mojo), word for word: the filter, the
smoother, the log-likelihood and the information filter of a batch of constant-velocity tracks (bucket 4), the same
with a larger state (bucket 8 and 16: the tracks padded with independent random-walk states), the extended and
unscented filters in both forms on the constant-turn model with range-bearing observations, and (task T10) every
intermediate result of the linear filter (a missing step included), the nonlinear filters and the structural fit,
asked on both columns. Serial by nature: the
cases share the one device context.
"""
from checks.native_tests.testsuite_cases import require, assert_same_words
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_KIND_LINEAR, SS_KIND_EKF,
    SS_KIND_UKF, SS_TM_CT, SS_OM_RB, f32_bits,
)
from statespace.host import ss_run_host
from statespace.device import ss_run_device
from statespace.checks.fixtures import (
    Case, tracking, u01, uc_posdef, SS_UC_LEVEL, SS_UC_STOCH_LEVEL, SS_UC_IRREGULAR, SS_UC_STOCH_SEASONAL, SS_UC_TREND,
)
from statespace.checks.kalman_suite import _uc_case, uc_request, uc_whole_case, uc_whole_request


def _padded(nf: Int, nt: Int, n: Int) -> Case:
    """`tracking` with the state padded to n (extra random-walk states, observed through the first two)."""
    var base = tracking(nf, nt, Float32(0.5))
    var c = Case(nf, nt, n, 2)
    for i in range(len(base.x)):
        c.x[i] = base.x[i]
    for i in range(4):
        for j in range(4):
            c.f[i * n + j] = base.f[i * 4 + j]
            c.q[i * n + j] = base.q[i * 4 + j]
            c.p0[i * n + j] = base.p0[i * 4 + j]
    for i in range(4, n):
        c.q[i * n + i] = Float32(0.01)
        c.h[0 * n + i] = Float32(0.125)
        c.h[1 * n + i] = Float32(-0.0625)
    c.r[0] = Float32(0.25)
    c.r[3] = Float32(0.25)
    return c^


def _same(mut a: Case, mut b: Case, what: String) raises:
    assert_same_words[DType.float32](a.mean, b.mean, what + ": means")
    assert_same_words[DType.float32](a.cov, b.cov, what + ": covariances")
    assert_same_words[DType.float32](a.ll, b.ll, what + ": log-likelihoods")


def _case(n: Int) -> Case:
    if n > 4:
        return _padded(5, 9, n)
    return tracking(5, 9, Float32(0.5))


def _linear(n: Int, op: Int) raises:
    var host = _case(n)
    var dev = _case(n)
    ss_run_host(host.request(op))
    ss_run_device(dev.request(op))
    _same(host, dev, "linear n=" + String(n) + " op=" + String(op))


def _turn(kind: Int, sqrt_form: Int, op: Int, extras: Bool) raises:
    var host = Case(4, 8, 5, 2)
    var dev = Case(4, 8, 5, 2)
    for i in range(len(host.x)):
        var t = (i // 2) % 8
        var v = 0.1 * Float64(t) + 0.01 * u01(i, 29)
        if i % 2 == 0:
            v = 20.0 + 0.4 * Float64(t) + 0.05 * u01(i, 23)
        host.x[i] = Float32(v)
        dev.x[i] = Float32(v)
    host.r[0] = Float32(0.04)
    host.r[3] = Float32(0.0004)
    dev.r[0] = Float32(0.04)
    dev.r[3] = Float32(0.0004)
    host.x0[0] = Float32(20.0)
    dev.x0[0] = Float32(20.0)
    var rh = host.request(op, kind)
    var rd = dev.request(op, kind)
    rh.tmodel = SS_TM_CT
    rd.tmodel = SS_TM_CT
    rh.omodel = SS_OM_RB
    rd.omodel = SS_OM_RB
    rh.sqrt_form = sqrt_form
    rd.sqrt_form = sqrt_form
    rh.p_dt = f32_bits(Float32(0.5))
    rd.p_dt = f32_bits(Float32(0.5))
    rh.p_sx = f32_bits(Float32(-1.0))
    rd.p_sx = f32_bits(Float32(-1.0))
    if extras:
        host.ask_extras(rh, 0)
        dev.ask_extras(rd, 0)
    ss_run_host(rh)
    ss_run_device(rd)
    _same(host, dev, "turn kind=" + String(kind) + " sqrt=" + String(sqrt_form) + " op=" + String(op))
    if extras:
        _same_extras(host, dev, "turn kind=" + String(kind) + " sqrt=" + String(sqrt_form))


def _same_extras(mut a: Case, mut b: Case, what: String) raises:
    """Task T10: every intermediate result the two columns wrote, word for word."""
    assert_same_words[DType.float32](a.x_innov, b.x_innov, what + ": forecasts_error")
    assert_same_words[DType.float32](a.x_scov, b.x_scov, what + ": forecasts_error_cov")
    assert_same_words[DType.float32](a.x_gain, b.x_gain, what + ": kalman_gain")
    assert_same_words[DType.float32](a.x_pmean, b.x_pmean, what + ": predicted_state")
    assert_same_words[DType.float32](a.x_pcov, b.x_pcov, what + ": predicted_state_cov")
    assert_same_words[DType.float32](a.x_llt, b.x_llt, what + ": llf_obs")
    assert_same_words[DType.float32](a.x_sdist, b.x_sdist, what + ": smoothed_state_disturbance")


def _linear_extras(n: Int) raises:
    """The linear filter with every intermediate result asked (task T10), one step of every track missing."""
    var host = _case(n)
    var dev = _case(n)
    host.x[3 * 2] = Float32(0.0) / Float32(0.0)  # filter 0's step 3: missing
    dev.x[3 * 2] = Float32(0.0) / Float32(0.0)
    var rh = host.request(SS_OP_FILTER)
    var rd = dev.request(SS_OP_FILTER)
    host.ask_extras(rh, 0)
    dev.ask_extras(rd, 0)
    ss_run_host(rh)
    ss_run_device(rd)
    _same(host, dev, "linear n=" + String(n) + " with its intermediate results")
    _same_extras(host, dev, "linear n=" + String(n))


def _uc_extras() raises:
    """The structural fit with every intermediate result asked (task T10)."""
    var flags = SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_IRREGULAR | SS_UC_STOCH_SEASONAL
    var host = _uc_case(4, 30, flags, 3, 53)
    var dev = _uc_case(4, 30, flags, 3, 53)
    var rh = uc_request(host, flags, 3, 60)
    var rd = uc_request(dev, flags, 3, 60)
    host.ask_extras(rh, uc_posdef(flags, 3))
    dev.ask_extras(rd, uc_posdef(flags, 3))
    ss_run_host(rh)
    ss_run_device(rd)
    _same(host, dev, "structural fit with its intermediate results")
    _same_extras(host, dev, "structural fit")


def _uc() raises:
    var flags = SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_IRREGULAR | SS_UC_STOCH_SEASONAL
    var host = _uc_case(4, 30, flags, 3, 53)
    var dev = _uc_case(4, 30, flags, 3, 53)
    ss_run_host(uc_request(host, flags, 3, 60))
    ss_run_device(uc_request(dev, flags, 3, 60))
    _same(host, dev, "structural fit")


def _uc_whole() raises:
    """The structural fit of every component at once, with its regressors and every intermediate result."""
    var host = uc_whole_case()
    var dev = uc_whole_case()
    var rh = uc_whole_request(host)
    var rd = uc_whole_request(dev)
    ss_run_host(rh)
    ss_run_device(rd)
    _same(host, dev, "structural fit of every component")
    _same_extras(host, dev, "structural fit of every component")


def run_checks() raises:
    _linear(4, SS_OP_FILTER)
    _linear(4, SS_OP_SMOOTH)
    _linear(4, SS_OP_LOGLIK)
    _linear(4, SS_OP_INFO)
    _linear(6, SS_OP_SMOOTH)
    _linear(12, SS_OP_LOGLIK)
    for kind in range(SS_KIND_EKF, SS_KIND_UKF + 1):
        for sq in range(2):
            _turn(kind, sq, SS_OP_FILTER, False)
            _turn(kind, sq, SS_OP_FILTER, True)
            _turn(kind, sq, SS_OP_LOGLIK, False)
    _uc()
    _linear_extras(4)
    _linear_extras(6)
    _uc_extras()
    _uc_whole()
