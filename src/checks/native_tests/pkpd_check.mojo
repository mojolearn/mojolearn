# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The pharmacometrics numerics (lane pk-ode-1, 2026-11-29) on the host column: the same unit bodies the device
kernels run one thread per unit (pkpd/units.mojo).

    expm: the rotation generator [[0, 1], [-1, 0]] gives [[cos 1, sin 1], [-sin 1, cos 1]]; a nilpotent block gives
        I + N exactly; a 4 x 4 matrix of norm ~6 (the scaled degree-13 branch) and one of norm ~0.01 (degree 3) match
        this check's own float64 Taylor series with scaling and squaring to 2e-5 relative
    expm_affine: exp(t A) x0 + int_0^t exp(s A) ds u for a scalar system equals the closed form
        x0 e^{a t} + u (e^{a t} - 1) / a
    closed-form three compartments: an IV bolus matches the float64 exponential of the system matrix; the
        closed-form steady state (SS 1) equals the state reached after 60
        repeated doses (ADDL), bolus and an infusion longer than II
    the engine: a lag time delays a dose and an observation at the arrival time sees the trough; EVID 3 resets
    the ODE solvers: RK45 and BDF on a linear system match the exact (expm) method at tight
        tolerances (2e-3); on Michaelis-Menten elimination RK45 and BDF agree to 2e-3; the iterated steady state of the
        linear system equals the closed form's; a second run gives the same words
"""
from std.math import exp, cos, sin
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import (
    PK_MMAX, PK_EXPM_OK, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS,
    PK_ROUTE_IV, PK_TERM_MM, PK_TERM_WORDS, PK_TERMS_MAX,
)
from pkpd.expm_bodies import pk_expm, pk_expm_affine, pk_expm_ws_words
from pkpd.engine import PkOptions, pk_engine_words, pk_subject_run


def _fp(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _ip(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _expm32(a_in: List[Float32], n: Int) raises -> List[Float32]:
    var a = a_in.copy()
    var dst = List[Float32](length=n * n, fill=Float32(0))
    var ws = List[Float32](length=pk_expm_ws_words(n), fill=Float32(0))
    var piv = List[Int32](length=PK_MMAX, fill=Int32(0))
    var status = pk_expm(_fp(ws), 0, _ip(piv), 0, n, _fp(a), 0, _fp(dst), 0)
    require(status == PK_EXPM_OK, "pk_expm status " + String(status))
    # (lane cxc-checks, 2026-12-11) _fp / _ip hand out addresses: the lists are named after the call reads them, or
    # they are freed at their last named use, the argument list (AGENTS.md part 6)
    _ = ws^
    _ = piv^
    _ = a^
    return dst^


def _expm64(a: List[Float32], n: Int) -> List[Float64]:
    """The check's own reference: scale by 2^-12, 30 Taylor terms, 12 squarings, in float64 (column-major)."""
    var m = List[Float64](length=n * n, fill=0.0)
    for i in range(n * n):
        m[i] = Float64(a[i]) / 4096.0
    var acc = List[Float64](length=n * n, fill=0.0)
    var term = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        acc[i + i * n] = 1.0
        term[i + i * n] = 1.0
    for k in range(1, 31):
        var nxt = List[Float64](length=n * n, fill=0.0)
        for j in range(n):
            for i in range(n):
                var s = 0.0
                for q in range(n):
                    s += term[i + q * n] * m[q + j * n]
                nxt[i + j * n] = s / Float64(k)
        term = nxt^
        for i in range(n * n):
            acc[i] += term[i]
    for _ in range(12):
        var sq = List[Float64](length=n * n, fill=0.0)
        for j in range(n):
            for i in range(n):
                var s = 0.0
                for q in range(n):
                    s += acc[i + q * n] * acc[q + j * n]
                sq[i + j * n] = s
        acc = sq^
    return acc^


def _rel(got: Float32, want: Float64) -> Float64:
    var d = abs(Float64(got) - want)
    var s = abs(want)
    return d / s if s > 1e-30 else d


def test_expm_rotation_and_nilpotent() raises:
    var rot: List[Float32] = [0.0, -1.0, 1.0, 0.0]  # column-major [[0, 1], [-1, 0]]
    var e = _expm32(rot, 2)
    require(abs(Float64(e[0]) - cos(1.0)) < 1e-6 and abs(Float64(e[3]) - cos(1.0)) < 1e-6, "cos 1")
    require(abs(Float64(e[2]) - sin(1.0)) < 1e-6 and abs(Float64(e[1]) + sin(1.0)) < 1e-6, "sin 1")
    var nil: List[Float32] = [0.0, 0.0, 3.0, 0.0]  # [[0, 3], [0, 0]]
    var en = _expm32(nil, 2)
    require(en[0] == 1.0 and en[1] == 0.0 and en[2] == 3.0 and en[3] == 1.0, "exp of a nilpotent block is I + N, got " + String(en[0]) + ", " + String(en[1]) + ", " + String(en[2]) + ", " + String(en[3]))


def test_expm_against_float64_taylor() raises:
    var base: List[Float32] = [0.3, -1.2, 0.5, 0.9, 1.1, 0.2, -0.7, 0.4, -0.6, 0.8, 0.1, -1.0, 0.9, -0.3, 1.3, 0.2]
    var scales: List[Float32] = [0.005, 2.5]
    for si in range(2):
        var a = List[Float32](length=16, fill=Float32(0))
        for i in range(16):
            a[i] = base[i] * scales[si]
        var got = _expm32(a, 4)
        var want = _expm64(a, 4)
        var big = 0.0
        for i in range(16):
            big = max(big, abs(want[i]))
        for i in range(16):
            require(abs(Float64(got[i]) - want[i]) <= 2e-5 * big,
                    "expm word " + String(i) + " scale " + String(scales[si]) + ": " + String(got[i]) + " vs "
                    + String(want[i]))


def test_expm_affine_scalar() raises:
    var a: List[Float32] = [-0.4]
    var u: List[Float32] = [3.0]
    var x0: List[Float32] = [10.0]
    var dst: List[Float32] = [0.0]
    var mat = List[Float32](length=4, fill=Float32(0))
    var ws = List[Float32](length=pk_expm_ws_words(2), fill=Float32(0))
    var piv = List[Int32](length=PK_MMAX, fill=Int32(0))
    var t = Float32(2.5)
    var st = pk_expm_affine(_fp(ws), 0, _ip(piv), 0, 1, _fp(a), 0, _fp(u), 0, t, _fp(x0), 0, _fp(dst), 0, _fp(mat), 0)
    require(st == PK_EXPM_OK, "affine status")
    _ = ws^  # (lane cxc-checks, 2026-12-11) read and written through the addresses _fp / _ip took
    _ = piv^
    _ = a^
    _ = u^
    _ = x0^
    _ = mat^
    var e = exp(-0.4 * 2.5)
    var want = 10.0 * e + 3.0 * (e - 1.0) / -0.4
    require(_rel(dst[0], want) < 2e-6, "affine " + String(dst[0]) + " vs " + String(want))


# ---------------------------------------------------------------- the engine
struct _Sim(Movable):
    var rf: List[Float32]
    var ri: List[Int32]
    var rows: Int

    def __init__(out self):
        self.rf = List[Float32]()
        self.ri = List[Int32]()
        self.rows = 0

    def row(mut self, t: Float32, amt: Float32, rate: Float32, ii: Float32, evid: Int, cmt: Int, ss: Int, addl: Int):
        self.rf.append(t)
        self.rf.append(amt)
        self.rf.append(rate)
        self.rf.append(ii)
        self.ri.append(Int32(evid))
        self.ri.append(Int32(cmt))
        self.ri.append(Int32(ss))
        self.ri.append(Int32(addl))
        self.rows += 1


def _run[M: Int](mut sim: _Sim, n: Int, prm_in: List[Float32], spec_in: List[Int32], dmod_in: List[Float32],
                 x0_in: List[Float32], dense: Bool, rtol: Float32, atol: Float32) raises -> List[Float32]:
    var opt = PkOptions(PK_ROUTE_IV, n, dense, rtol, atol, Float32(1e30), Float32(0), 200000, Float32(1e-6),
                        Float32(1e-9), 2000)
    var words = pk_engine_words(M, PK_ROUTE_IV, n)
    var ws = List[Float32](length=words, fill=Float32(0))
    var piv = List[Int32](length=PK_MMAX, fill=Int32(0))
    var prm = prm_in.copy()
    var spec = spec_in.copy()
    var dmod = dmod_in.copy()
    var x0 = x0_in.copy()
    var out = List[Float32](length=sim.rows * n, fill=Float32(0))
    var stat = List[Int32](length=PK_STAT_WORDS, fill=Int32(0))
    pk_subject_run[M](opt, _fp(ws), 0, _ip(piv), 0, _fp(prm), 0, _ip(spec), _fp(dmod), 0, _fp(x0), 0, _fp(sim.rf),
                      _ip(sim.ri), 0, sim.rows, _fp(out), _ip(stat), 0)
    require(stat[0] == Int32(0), "engine status " + String(stat[0]) + " at row " + String(stat[1]))
    _ = ws^  # (lane cxc-checks, 2026-12-11) read and written through the addresses _fp / _ip took
    _ = piv^
    _ = prm^
    _ = spec^
    _ = dmod^
    _ = x0^
    return out^


def _dmod(n: Int) -> List[Float32]:
    var d = List[Float32](length=4 * n, fill=Float32(0))
    for i in range(n):
        d[i] = Float32(1.0)
    return d^


def _no_terms() -> List[Int32]:
    return List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))


def _three_cmt_a(cl: Float32, v1: Float32, q2: Float32, v2: Float32, q3: Float32, v3: Float32) -> List[Float32]:
    var k10 = cl / v1
    var k12 = q2 / v1
    var k21 = q2 / v2
    var k13 = q3 / v1
    var k31 = q3 / v3
    var a = List[Float32](length=9, fill=Float32(0))
    a[0] = -(k10 + k12 + k13)
    a[0 + 1 * 3] = k21
    a[0 + 2 * 3] = k31
    a[1] = k12
    a[1 + 1 * 3] = -k21
    a[2] = k13
    a[2 + 2 * 3] = -k31
    return a^


def test_three_compartment_bolus_matches_exponential() raises:
    var prm: List[Float32] = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]
    var sim = _Sim()
    sim.row(0.0, 100.0, 0.0, 0.0, 1, 1, 0, 0)
    var times: List[Float32] = [0.5, 2.0, 8.0, 24.0]
    for k in range(4):
        sim.row(times[k], 0.0, 0.0, 0.0, 0, 1, 0, 0)
    var out = _run[PK_METHOD_ANALYTIC3](sim, 3, prm, _no_terms(), _dmod(3), List[Float32](length=3, fill=0), False,
                                        Float32(1e-3), Float32(1e-6))
    var a = _three_cmt_a(2.0, 10.0, 3.0, 20.0, 1.0, 40.0)
    for k in range(4):
        var at = List[Float32](length=9, fill=Float32(0))
        for i in range(9):
            at[i] = a[i] * times[k]
        var e = _expm64(at, 3)
        for c in range(3):
            var want = 100.0 * e[c]  # column 0: the bolus into the central compartment
            require(abs(Float64(out[(k + 1) * 3 + c]) - want) <= 2e-5 * 100.0,
                    "3-cmt amount " + String(c) + " at " + String(times[k]) + ": " + String(out[(k + 1) * 3 + c])
                    + " vs " + String(want))


def test_three_compartment_steady_state_equals_repeated_doses() raises:
    var prm: List[Float32] = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]
    # bolus every 12 h and an infusion of 20 h every 12 h (longer than II)
    var rates: List[Float32] = [0.0, 5.0]
    for which in range(2):
        var ss = _Sim()
        ss.row(0.0, 100.0, rates[which], 12.0, 1, 1, 1, 0)
        ss.row(6.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
        var rep = _Sim()
        rep.row(0.0, 100.0, rates[which], 12.0, 1, 1, 0, 400)
        rep.row(4806.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)  # 400 intervals later, 6 h after a dose
        var a = _run[PK_METHOD_ANALYTIC3](ss, 3, prm, _no_terms(), _dmod(3), List[Float32](length=3, fill=0), False,
                                          Float32(1e-3), Float32(1e-6))
        var b = _run[PK_METHOD_ANALYTIC3](rep, 3, prm, _no_terms(), _dmod(3), List[Float32](length=3, fill=0),
                                          False, Float32(1e-3), Float32(1e-6))
        for c in range(3):
            require(abs(a[3 + c] - b[3 + c]) <= Float32(2e-3) * max(abs(b[3 + c]), Float32(1.0)),
                    "steady state " + String(which) + " compartment " + String(c) + ": " + String(a[3 + c])
                    + " vs repeated " + String(b[3 + c]))


def test_lag_and_reset() raises:
    var prm: List[Float32] = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]
    var d = _dmod(3)
    d[3 + 0] = Float32(2.0)  # ALAG of compartment 1
    var sim = _Sim()
    sim.row(0.0, 100.0, 0.0, 0.0, 1, 1, 0, 0)
    sim.row(1.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(2.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)  # the arrival time: the trough (before the dose)
    sim.row(3.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(4.0, 0.0, 0.0, 0.0, 3, 1, 0, 0)  # reset
    sim.row(5.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    var out = _run[PK_METHOD_ANALYTIC3](sim, 3, prm, _no_terms(), d, List[Float32](length=3, fill=0), False,
                                        Float32(1e-3), Float32(1e-6))
    require(out[1 * 3] == 0.0 and out[2 * 3] == 0.0, "a lagged dose has not arrived")
    require(out[3 * 3] > 50.0, "the lagged dose arrived at 2")
    require(out[5 * 3] == 0.0 and out[5 * 3 + 1] == 0.0 and out[5 * 3 + 2] == 0.0, "EVID 3 resets every amount")


def _linear_k() -> List[Float32]:
    # depot -> central -> peripheral, elimination from central; column-major
    var k = List[Float32](length=9, fill=Float32(0))
    k[0] = -1.0
    k[1] = 1.0
    k[1 + 1 * 3] = -0.45
    k[2 + 1 * 3] = 0.25
    k[1 + 2 * 3] = 0.05
    k[2 + 2 * 3] = -0.05
    return k^


def _linear_records() -> _Sim:
    var sim = _Sim()
    sim.row(0.0, 100.0, 0.0, 12.0, 1, 1, 0, 2)
    sim.row(0.5, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(3.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(14.0, 50.0, 10.0, 0.0, 1, 2, 0, 0)
    sim.row(16.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(30.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    return sim^


def test_ode_solvers_match_exact_linear() raises:
    var k = _linear_k()
    var x0 = List[Float32](length=3, fill=0)
    var s1 = _linear_records()
    var exact = _run[PK_METHOD_EXPM](s1, 3, k, _no_terms(), _dmod(3), x0, False, Float32(1e-3), Float32(1e-6))
    var s2 = _linear_records()
    var rk = _run[PK_METHOD_RK45](s2, 3, k, _no_terms(), _dmod(3), x0, True, Float32(1e-6), Float32(1e-7))
    var s3 = _linear_records()
    var bdf = _run[PK_METHOD_BDF](s3, 3, k, _no_terms(), _dmod(3), x0, True, Float32(1e-5), Float32(1e-7))
    for i in range(len(exact)):
        var scale = max(abs(exact[i]), Float32(1.0))
        require(abs(rk[i] - exact[i]) <= Float32(2e-3) * scale, "RK45 word " + String(i) + ": " + String(rk[i])
                + " vs " + String(exact[i]))
        require(abs(bdf[i] - exact[i]) <= Float32(2e-3) * scale, "BDF word " + String(i) + ": " + String(bdf[i])
                + " vs " + String(exact[i]))
    var s4 = _linear_records()
    var again = _run[PK_METHOD_RK45](s4, 3, k, _no_terms(), _dmod(3), x0, True, Float32(1e-6), Float32(1e-7))
    for i in range(len(rk)):
        require(again[i] == rk[i], "a second run gives the same words")


def test_michaelis_menten_rk45_and_bdf_agree() raises:
    var n = 2
    var prm = List[Float32](length=n * n + 3, fill=Float32(0))
    prm[0] = -1.0   # depot out
    prm[1] = 1.0    # into central
    prm[4] = 5.0    # Vmax
    prm[5] = 2.0    # Km
    prm[6] = 10.0   # V
    var spec = _no_terms()
    spec[0] = 1
    spec[1] = Int32(PK_TERM_MM)
    spec[2] = 1
    spec[5] = 0
    var x0 = List[Float32](length=n, fill=0)
    var s1 = _Sim()
    s1.row(0.0, 200.0, 0.0, 0.0, 1, 1, 0, 0)
    var times: List[Float32] = [1.0, 4.0, 10.0, 20.0, 40.0]
    for t in range(5):
        s1.row(times[t], 0.0, 0.0, 0.0, 0, 1, 0, 0)
    var s2 = _Sim()
    s2.rf = s1.rf.copy()
    s2.ri = s1.ri.copy()
    s2.rows = s1.rows
    var rk = _run[PK_METHOD_RK45](s1, n, prm, spec, _dmod(n), x0, True, Float32(1e-6), Float32(1e-7))
    var bdf = _run[PK_METHOD_BDF](s2, n, prm, spec, _dmod(n), x0, True, Float32(1e-5), Float32(1e-7))
    for i in range(len(rk)):
        require(abs(rk[i] - bdf[i]) <= Float32(2e-3) * max(abs(rk[i]), Float32(1.0)),
                "MM word " + String(i) + ": RK45 " + String(rk[i]) + " vs BDF " + String(bdf[i]))


def test_iterated_steady_state_matches_closed_form() raises:
    var prm3: List[Float32] = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]
    var a = _three_cmt_a(2.0, 10.0, 3.0, 20.0, 1.0, 40.0)
    var s1 = _Sim()
    s1.row(0.0, 100.0, 0.0, 12.0, 1, 1, 1, 0)
    s1.row(6.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    var s2 = _Sim()
    s2.rf = s1.rf.copy()
    s2.ri = s1.ri.copy()
    s2.rows = s1.rows
    var closed = _run[PK_METHOD_ANALYTIC3](s1, 3, prm3, _no_terms(), _dmod(3), List[Float32](length=3, fill=0),
                                          False, Float32(1e-3), Float32(1e-6))
    var iterated = _run[PK_METHOD_EXPM](s2, 3, a, _no_terms(), _dmod(3), List[Float32](length=3, fill=0), False,
                                        Float32(1e-3), Float32(1e-6))
    for i in range(len(closed)):
        require(abs(closed[i] - iterated[i]) <= Float32(1e-3) * max(abs(closed[i]), Float32(1.0)),
                "steady state word " + String(i) + ": " + String(closed[i]) + " vs " + String(iterated[i]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
