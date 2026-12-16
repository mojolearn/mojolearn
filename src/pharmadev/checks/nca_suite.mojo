# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the non-compartmental analysis and bioequivalence bodies on the host column (lane nf-pharmadev,
2026-12-01): the same unit body the device kernel runs one thread per subject (pharmadev/units.mojo). A suite module
(no `main`): pharmadev/checks/pharmadev_check.mojo runs `run_checks` under TestSuite.

    the tree sum adds 1 .. 8 to 36 exactly and an empty span to 0
    a triangle: linear AUC to Tlast equals the closed form (the last zero is not part of AUClast)
    a mono-exponential c = 10 exp(-0.2 t): the log-down AUC is exact for an exponential, lambda_z = 0.2 with every
        point chosen (adjusted R^2 = 1 for every count: the most points win), AUCinf_obs = 10 exp(-0.2) / 0.2, half
        life ln 2 / 0.2, AUMC by the log trapezoid against its closed form
    a biexponential: the selection leaves the distribution phase out (lambda_z within 2 % of the terminal 0.1)
    the Tmax tie rule: first and last occurrence
    a NaN sample is skipped: every output word equals that of the profile without the row
    a decreasing time is refused with its row; a negative concentration likewise
    too few terminal points: lambda_z NaN, AUClast still defined, lambda_z_n_points 0
    bioequivalence, paired: symmetric log differences give the point estimate 1 and the interval exp(+-t se) with
        Student's t_{0.95, 3} = 2.3533634348018264 written out
    bioequivalence, 2x2: a period effect on every second-period value leaves the estimate unchanged
    bioequivalence, parallel: the pooled-variance estimate and degrees of freedom by hand
"""
from std.math import exp, log, sqrt
from checks.native_tests.testsuite_cases import require
from pkpd.bodies import FPtr, IPtr
from pharmadev.codes import (
    PD_AUC_LINEAR, PD_AUC_LINUP_LOGDOWN, PD_ROUTE_EXTRAVASCULAR, PD_NCA_WORDS, PD_NCA_INTS, PD_NCA_CMAX,
    PD_NCA_TMAX, PD_NCA_TLAST, PD_NCA_AUCLAST, PD_NCA_AUMCLAST, PD_NCA_LAMBDA_Z, PD_NCA_HALF_LIFE,
    PD_NCA_AUCINF_OBS, PD_NCA_ADJ_R_SQUARED, PD_ERR_TIME, PD_ERR_CONC, PD_OK,
)
from pharmadev.nca_bodies import pd_nca_subject, pd_tree_sum, pd_nan, pd_is_nan
from core.d64_words import dw
from pharmadev.be_bodies import (
    PD_BE_2X2, PD_BE_PAIRED, PD_BE_PARALLEL, PD_BE_WORDS, PD_BE_POINT, PD_BE_CI_UPPER, PD_BE_LOG_DIFF, PD_BE_DF,
    PD_BE_SE, pd_be_run,
)


def _fp(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _ip(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


struct _Nca(Movable):
    """One subject's outputs and int words."""
    var words: List[Float32]
    var ints: List[Int32]

    def __init__(out self):
        self.words = List[Float32](length=PD_NCA_WORDS, fill=Float32(0))
        self.ints = List[Int32](length=PD_NCA_INTS, fill=Int32(0))


def _run(mut t: List[Float32], mut c: List[Float32], method: Int, first_tmax: Bool) -> _Nca:
    var r = _Nca()
    var n = len(t)
    var ws = List[Float32](length=2 * n, fill=Float32(0))
    pd_nca_subject(method, PD_ROUTE_EXTRAVASCULAR, 3, False, first_tmax, Float32(1.0e-4), _fp(t), _fp(c), 0, n, n,
                   Float32(100.0), Float32(0), _fp(ws), _fp(r.words), _ip(r.ints), 0, 1)
    return r^


def _rel(got: Float32, want: Float64) -> Float64:
    var d = abs(Float64(got) - want)
    var s = abs(want)
    return d / s if s > 1e-30 else d


def check_tree_sum() raises:
    var v: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    require(pd_tree_sum(_fp(v), 0, 8) == Float32(36.0), "tree sum of 1 .. 8")
    var e: List[Float32] = [7.0]
    require(pd_tree_sum(_fp(e), 0, 0) == Float32(0), "empty span")
    var odd: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
    require(pd_tree_sum(_fp(odd), 0, 5) == Float32(15.0), "tree sum of 1 .. 5")


def check_triangle() raises:
    var t: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var c: List[Float32] = [0.0, 2.0, 1.0, 0.0]
    var r = _run(t, c, PD_AUC_LINEAR, True)
    require(r.ints[0] == Int32(PD_OK), "triangle status")
    require(r.words[PD_NCA_CMAX] == Float32(2.0) and r.words[PD_NCA_TMAX] == Float32(1.0), "triangle Cmax / Tmax")
    require(r.words[PD_NCA_TLAST] == Float32(2.0), "triangle Tlast")
    require(r.words[PD_NCA_AUCLAST] == Float32(2.5), "triangle AUClast 1 + 1.5")
    require(pd_is_nan(r.words[PD_NCA_LAMBDA_Z]) and r.ints[1] == Int32(0), "too few terminal points")


def check_monoexponential() raises:
    var n = 8
    var t = List[Float32](length=n, fill=Float32(0))
    var c = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        t[i] = Float32(i + 1)
        c[i] = Float32(10.0 * exp(-0.2 * Float64(i + 1)))
    # a zero at time 0 before the profile: Tmax is the first sample (t = 1), the decline starts there
    var r = _run(t, c, PD_AUC_LINUP_LOGDOWN, True)
    require(r.ints[0] == Int32(PD_OK), "mono status")
    var k = 0.2
    var auc = 10.0 / k * (exp(-k * 1.0) - exp(-k * 8.0))
    require(_rel(r.words[PD_NCA_AUCLAST], auc) < 2e-5, "log-down AUC " + String(r.words[PD_NCA_AUCLAST]) + " vs "
            + String(auc))
    require(_rel(r.words[PD_NCA_LAMBDA_Z], k) < 1e-4, "lambda_z " + String(r.words[PD_NCA_LAMBDA_Z]))
    require(r.ints[1] == Int32(n - 1), "every point after Tmax chosen: " + String(r.ints[1]))
    require(_rel(r.words[PD_NCA_HALF_LIFE], log(2.0) / k) < 1e-4, "half life")
    require(_rel(r.words[PD_NCA_AUCINF_OBS], 10.0 * exp(-k) / k) < 5e-5, "AUCinf_obs " + String(r.words[PD_NCA_AUCINF_OBS]))
    # AUMC from 1 to 8 of t c(t) = 10 [(t / k + 1 / k^2) e^{-k t}] from 8 to 1
    var aumc = 10.0 * ((1.0 / k + 1.0 / (k * k)) * exp(-k) - (8.0 / k + 1.0 / (k * k)) * exp(-8.0 * k))
    require(_rel(r.words[PD_NCA_AUMCLAST], aumc) < 5e-5, "AUMClast " + String(r.words[PD_NCA_AUMCLAST]) + " vs "
            + String(aumc))
    var again = _run(t, c, PD_AUC_LINUP_LOGDOWN, True)
    for w in range(PD_NCA_WORDS):
        var a = r.words[w]
        var b = again.words[w]
        require((pd_is_nan(a) and pd_is_nan(b)) or a == b, "a second run gives the same words")


def check_biexponential_selection() raises:
    var times: List[Float32] = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0]
    var n = len(times)
    var c = List[Float32](length=n, fill=Float32(0))
    for i in range(n):
        var tt = Float64(times[i])
        c[i] = Float32(20.0 * exp(-1.5 * tt) + 2.0 * exp(-0.1 * tt))
    var r = _run(times, c, PD_AUC_LINUP_LOGDOWN, True)
    require(r.ints[0] == Int32(PD_OK), "biexponential status")
    require(_rel(r.words[PD_NCA_LAMBDA_Z], 0.1) < 0.02, "terminal lambda_z " + String(r.words[PD_NCA_LAMBDA_Z]))
    require(r.ints[1] >= Int32(3) and r.ints[1] < Int32(n - 1), "the distribution phase left out: "
            + String(r.ints[1]) + " points")
    require(r.words[PD_NCA_ADJ_R_SQUARED] > Float32(0.999), "adjusted R^2")


def check_tmax_ties() raises:
    var t: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var c: List[Float32] = [0.0, 3.0, 3.0, 2.0, 1.0, 0.5, 0.25]
    var first = _run(t, c, PD_AUC_LINUP_LOGDOWN, True)
    var last = _run(t, c, PD_AUC_LINUP_LOGDOWN, False)
    require(first.words[PD_NCA_TMAX] == Float32(1.0), "first Tmax")
    require(last.words[PD_NCA_TMAX] == Float32(2.0), "last Tmax")


def check_missing_sample_skipped() raises:
    var t1: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
    var c1: List[Float32] = [0.0, 4.0, 5.0, pd_nan(), 3.0, 2.0, 1.2, 0.5]
    var t2: List[Float32] = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0]
    var c2: List[Float32] = [0.0, 4.0, 5.0, 3.0, 2.0, 1.2, 0.5]
    var a = _run(t1, c1, PD_AUC_LINUP_LOGDOWN, True)
    var b = _run(t2, c2, PD_AUC_LINUP_LOGDOWN, True)
    require(a.ints[1] == b.ints[1], "the same terminal points")
    for w in range(PD_NCA_WORDS):
        var x = a.words[w]
        var y = b.words[w]
        require((pd_is_nan(x) and pd_is_nan(y)) or x == y, "word " + String(w) + " with and without the NaN row")


def check_refusals() raises:
    var t: List[Float32] = [0.0, 2.0, 1.0, 3.0]
    var c: List[Float32] = [0.0, 1.0, 2.0, 1.0]
    var r = _run(t, c, PD_AUC_LINEAR, True)
    require(r.ints[0] == Int32(PD_ERR_TIME) and r.ints[1] == Int32(2), "decreasing time refused at row 2")
    var t2: List[Float32] = [0.0, 1.0, 2.0]
    var c2: List[Float32] = [0.0, -1.0, 2.0]
    var r2 = _run(t2, c2, PD_AUC_LINEAR, True)
    require(r2.ints[0] == Int32(PD_ERR_CONC) and r2.ints[1] == Int32(1), "negative concentration refused at row 1")


def _be(design: Int, mut test: List[Float64], n_t: Int, mut refv: List[Float64], n_r: Int,
        mut seq: List[Int32]) raises -> List[Float64]:
    var dst = List[Float64](length=PD_BE_WORDS, fill=0.0)
    var err = List[Int32](length=2, fill=Int32(0))
    pd_be_run(design, Int(test.unsafe_ptr()), n_t, Int(refv.unsafe_ptr()), n_r, Int(seq.unsafe_ptr()), 1, dw(0.05),
              dw(0.8), dw(1.25), Int(dst.unsafe_ptr()), Int(err.unsafe_ptr()))  # float64 values are their words
    require(err[0] == Int32(0), "bioequivalence refusal " + String(err[0]))
    return dst^


def check_bioequivalence_paired() raises:
    var deltas: List[Float64] = [0.1, -0.1, 0.2, -0.2]
    var test = List[Float64](length=4, fill=0.0)
    var refv = List[Float64](length=4, fill=1.0)
    for i in range(4):
        test[i] = exp(deltas[i])
    var seq = List[Int32](length=4, fill=Int32(0))
    var r = _be(PD_BE_PAIRED, test, 4, refv, 4, seq)
    require(abs(r[PD_BE_POINT] - 1.0) < 1e-12, "paired point estimate " + String(r[PD_BE_POINT]))
    require(r[PD_BE_DF] == 3.0, "paired df")
    var se = sqrt(0.1 / 3.0 / 4.0)
    require(abs(r[PD_BE_SE] - se) < 1e-12, "paired se")
    var hi = exp(2.3533634348018264 * se)
    require(abs(r[PD_BE_CI_UPPER] - hi) < 1e-9, "paired upper bound " + String(r[PD_BE_CI_UPPER]) + " vs "
            + String(hi))


def check_bioequivalence_period_effect() raises:
    var t: List[Float64] = [95.0, 110.0, 102.0, 88.0, 120.0, 99.0]
    var rr: List[Float64] = [100.0, 105.0, 98.0, 92.0, 115.0, 104.0]
    var seq: List[Int32] = [0, 0, 0, 1, 1, 1]
    var base = _be(PD_BE_2X2, t, 6, rr, 6, seq)
    # a period effect: every second-period value times 1.3 (TR: the reference; RT: the test)
    var t2 = t.copy()
    var r2 = rr.copy()
    for i in range(6):
        if seq[i] == Int32(0):
            r2[i] = rr[i] * 1.3
        else:
            t2[i] = t[i] * 1.3
    var moved = _be(PD_BE_2X2, t2, 6, r2, 6, seq)
    require(abs(base[PD_BE_LOG_DIFF] - moved[PD_BE_LOG_DIFF]) < 1e-12, "the period effect cancels")
    require(abs(base[PD_BE_SE] - moved[PD_BE_SE]) < 1e-12, "and leaves the standard error")
    require(base[PD_BE_DF] == 4.0, "2x2 df n1 + n2 - 2")


def check_bioequivalence_parallel() raises:
    var t: List[Float64] = [1.0, exp(0.2), exp(0.4)]
    var rr: List[Float64] = [1.0, exp(-0.2)]
    var seq = List[Int32](length=3, fill=Int32(0))
    var r = _be(PD_BE_PARALLEL, t, 3, rr, 2, seq)
    # means 0.2 and -0.1: difference 0.3; SS 0.08 + 0.02 over 3 df; se^2 = s^2 (1/3 + 1/2)
    require(abs(r[PD_BE_LOG_DIFF] - 0.3) < 1e-12, "parallel estimate " + String(r[PD_BE_LOG_DIFF]))
    require(r[PD_BE_DF] == 3.0, "parallel df")
    var se = sqrt(0.1 / 3.0 * (1.0 / 3.0 + 0.5))
    require(abs(r[PD_BE_SE] - se) < 1e-12, "parallel se")


def run_checks() raises:
    check_tree_sum()
    check_triangle()
    check_monoexponential()
    check_biexponential_selection()
    check_tmax_ties()
    check_missing_sample_skipped()
    check_refusals()
    check_bioequivalence_paired()
    check_bioequivalence_period_effect()
    check_bioequivalence_parallel()
