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
    lane w802, each against its closed form in float64: the steady-state infusion record (SS, AMT 0, RATE, II 0) in
        every propagator (one compartment R / k and its fall after the record; three compartments at R / CL in
        every compartment; two compartments by the two exponentials), with a bioavailability, by the modelled rate,
        added to a state (SS 2); its refusals (a closed system, a system that grows, another II, an ADDL, RATE -2);
        RATE -2 and RATE -1 doses with a bioavailability during and after the infusion, and with ADDL; overlapping
        steady-state infusions against the geometric series of the past doses
"""
from std.math import exp, cos, sin, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import (
    PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS,
    PK_ROUTE_IV, PK_TERM_MM, PK_TERM_WORDS, PK_TERMS_MAX, PK_ERR_RECORD, PK_ERR_RATE, PK_ERR_SS, PK_ERR_SINGULAR,
    PK_ERR_QUEUE,
)
from pkpd.expm_call import PK_EXPM_OK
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
    var status = 0
    var out = _run_status[M](sim, n, prm_in, spec_in, dmod_in, x0_in, dense, rtol, atol, status)
    require(status == 0, "engine status " + String(status))
    return out^


def _run_status[M: Int](mut sim: _Sim, n: Int, prm_in: List[Float32], spec_in: List[Int32], dmod_in: List[Float32],
                        x0_in: List[Float32], dense: Bool, rtol: Float32, atol: Float32,
                        mut status: Int) raises -> List[Float32]:
    """`_run`'s one subject, its status word handed back in `status` (lane w802: the refusals are tested by it)."""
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
    status = Int(stat[0])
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


# ---------------------------------------------------------------- lane w802: the steady-state infusion record,
# modelled rates and durations. Every expected number is a closed form worked in float64 here, never the engine's.
def _one_cmt_k() -> List[Float32]:
    """One compartment, elimination 0.25 per hour (CL 2.5, V 10)."""
    return List[Float32](length=1, fill=Float32(-0.25))


def _two_cmt_k() -> List[Float32]:
    """Two compartments, k10 0.2, k12 0.3, k21 0.1; column-major."""
    var k = List[Float32](length=4, fill=Float32(0))
    k[0] = -0.5
    k[1] = 0.3
    k[0 + 1 * 2] = 0.1
    k[1 + 1 * 2] = -0.1
    return k^


def _steady_records(rate: Float32) -> _Sim:
    """SS 1, AMT 0, RATE, II 0 at time 0, then observations at 0, 4 and 8."""
    var sim = _Sim()
    sim.row(0.0, 0.0, rate, 0.0, 1, 1, 1, 0)
    sim.row(0.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(4.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(8.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    return sim^


def _near(got: Float32, want: Float64, rel: Float64, what: String) raises:
    require(abs(Float64(got) - want) <= rel * max(abs(want), 1.0), what + ": " + String(got) + " vs " + String(want))


def test_steady_state_infusion_one_compartment_every_propagator() raises:
    # the amount under an infusion R that has gone on for ever is R / k = 5 / 0.25 = 20 (the concentration R / CL);
    # the infusion ends at the record, so the amount is 20 e^(-k t) after it: 20 e^-1 at 4, 20 e^-2 at 8
    var x0 = List[Float32](length=1, fill=0)
    var want: List[Float64] = [0.0, 20.0, 20.0 * exp(-1.0), 20.0 * exp(-2.0)]
    var s1 = _steady_records(5.0)
    var ex = _run[PK_METHOD_EXPM](s1, 1, _one_cmt_k(), _no_terms(), _dmod(1), x0, False, Float32(1e-3),
                                  Float32(1e-6))
    var s2 = _steady_records(5.0)
    var rk = _run[PK_METHOD_RK45](s2, 1, _one_cmt_k(), _no_terms(), _dmod(1), x0, True, Float32(1e-6),
                                  Float32(1e-7))
    var s3 = _steady_records(5.0)
    var bdf = _run[PK_METHOD_BDF](s3, 1, _one_cmt_k(), _no_terms(), _dmod(1), x0, True, Float32(1e-5),
                                  Float32(1e-7))
    for i in range(4):
        _near(ex[i], want[i], 2e-6, "expm, row " + String(i))
        _near(rk[i], want[i], 2e-3, "RK45, row " + String(i))
        _near(bdf[i], want[i], 2e-3, "BDF, row " + String(i))
    # bioavailability multiplies the rate of this record: F 0.5 halves every amount
    var half = _dmod(1)
    half[0] = Float32(0.5)
    var s4 = _steady_records(5.0)
    var hx = _run[PK_METHOD_EXPM](s4, 1, _one_cmt_k(), _no_terms(), half, x0, False, Float32(1e-3), Float32(1e-6))
    _near(hx[1], 10.0, 2e-6, "F 0.5")
    # RATE -1: the compartment's modelled rate R = 5 gives the same state
    var modelled = _dmod(1)
    modelled[2] = Float32(5.0)
    var s5 = _steady_records(-1.0)
    var mx = _run[PK_METHOD_EXPM](s5, 1, _one_cmt_k(), _no_terms(), modelled, x0, False, Float32(1e-3),
                                  Float32(1e-6))
    _near(mx[1], 20.0, 2e-6, "RATE -1")


def test_steady_state_infusion_three_compartments_closed_form() raises:
    # CL 2, V1 10, Q2 3, V2 20, Q3 1, V3 40, RATE 4 into the central compartment: at the steady state nothing flows
    # between the compartments on balance, so every concentration is R / CL = 2: amounts 20, 40, 80
    var prm: List[Float32] = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]
    var x0 = List[Float32](length=3, fill=0)
    var s1 = _steady_records(4.0)
    var a = _run[PK_METHOD_ANALYTIC3](s1, 3, prm, _no_terms(), _dmod(3), x0, False, Float32(1e-3), Float32(1e-6))
    var want: List[Float64] = [20.0, 40.0, 80.0]
    for c in range(3):
        _near(a[3 + c], want[c], 2e-5, "closed form, compartment " + String(c))
    # the same system by its matrix: the LU solve, and the integrators, agree at every record
    var k3 = _three_cmt_a(2.0, 10.0, 3.0, 20.0, 1.0, 40.0)
    var s2 = _steady_records(4.0)
    var ex = _run[PK_METHOD_EXPM](s2, 3, k3, _no_terms(), _dmod(3), x0, False, Float32(1e-3), Float32(1e-6))
    var s3 = _steady_records(4.0)
    var bdf = _run[PK_METHOD_BDF](s3, 3, k3, _no_terms(), _dmod(3), x0, True, Float32(1e-5), Float32(1e-7))
    for i in range(len(a)):
        _near(ex[i], Float64(a[i]), 1e-4, "expm word " + String(i))
        _near(bdf[i], Float64(a[i]), 2e-3, "BDF word " + String(i))


def test_steady_state_infusion_two_compartments_by_the_modal_form() raises:
    # k10 0.2, k12 0.3, k21 0.1, RATE 4: A1 = R / k10 = 20, A2 = k12 A1 / k21 = 60. After the record the amounts
    # fall as two exponentials: the rates are the roots of l^2 - 0.6 l + 0.02, A1 = C1 e^(-a t) + C2 e^(-b t) with
    # C1 + C2 = 20 and A1'(0) = -0.5 * 20 + 0.1 * 60 = -4; A2's coefficients are 0.3 C_i / (0.1 - l_i)
    var al = (0.6 + sqrt(0.36 - 0.08)) / 2.0
    var be = (0.6 - sqrt(0.36 - 0.08)) / 2.0
    var c1 = (4.0 - 20.0 * be) / (al - be)
    var c2 = 20.0 - c1
    var d1 = 0.3 * c1 / (0.1 - al)
    var d2 = 0.3 * c2 / (0.1 - be)
    var x0 = List[Float32](length=2, fill=0)
    var sim = _steady_records(4.0)
    var ex = _run[PK_METHOD_EXPM](sim, 2, _two_cmt_k(), _no_terms(), _dmod(2), x0, False, Float32(1e-3),
                                  Float32(1e-6))
    _near(ex[2], 20.0, 1e-5, "A1 at the record")
    _near(ex[3], 60.0, 1e-5, "A2 at the record")
    var times: List[Float64] = [4.0, 8.0]
    for j in range(2):
        var t = times[j]
        _near(ex[(2 + j) * 2], c1 * exp(-al * t) + c2 * exp(-be * t), 1e-4, "A1 at " + String(t))
        _near(ex[(2 + j) * 2 + 1], d1 * exp(-al * t) + d2 * exp(-be * t), 1e-4, "A2 at " + String(t))
    var s2 = _steady_records(4.0)
    var rk = _run[PK_METHOD_RK45](s2, 2, _two_cmt_k(), _no_terms(), _dmod(2), x0, True, Float32(1e-6),
                                  Float32(1e-7))
    for i in range(len(ex)):
        _near(rk[i], Float64(ex[i]), 2e-3, "RK45 word " + String(i))


def test_steady_state_infusion_added_to_the_state() raises:
    # SS 2: a bolus of 100 at 0 has fallen to 100 e^(-0.5) at 2, and the steady state 20 is added to it
    var sim = _Sim()
    sim.row(0.0, 100.0, 0.0, 0.0, 1, 1, 0, 0)
    sim.row(2.0, 0.0, 5.0, 0.0, 1, 1, 2, 0)
    sim.row(2.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(6.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    var ex = _run[PK_METHOD_EXPM](sim, 1, _one_cmt_k(), _no_terms(), _dmod(1), List[Float32](length=1, fill=0),
                                  False, Float32(1e-3), Float32(1e-6))
    var at2 = 100.0 * exp(-0.5) + 20.0
    _near(ex[2], at2, 2e-6, "the sum at the record")
    _near(ex[3], at2 * exp(-1.0), 2e-6, "four hours on")


def test_steady_state_infusion_refusals() raises:
    var x0 = List[Float32](length=2, fill=0)
    var status = 0
    # a closed system (every column of K sums to 0: nothing leaves) has no steady state under an infusion
    var closed = _two_cmt_k()
    closed[0] = -0.3
    var s1 = _steady_records(4.0)
    _ = _run_status[PK_METHOD_EXPM](s1, 2, closed, _no_terms(), _dmod(2), x0, False, Float32(1e-3), Float32(1e-6),
                                    status)
    require(status == PK_ERR_SINGULAR, "a closed system: status " + String(status))
    # a system that grows (a positive rate) solves K x = -r but never settles there
    var grows = List[Float32](length=1, fill=Float32(0.1))
    var s2 = _steady_records(4.0)
    _ = _run_status[PK_METHOD_EXPM](s2, 1, grows, _no_terms(), _dmod(1), x0, False, Float32(1e-3), Float32(1e-6),
                                    status)
    require(status == PK_ERR_SS, "a growing system: status " + String(status))
    # the record's own form: II 0 and no ADDL, RATE > 0 or -1
    var with_ii = _Sim()
    with_ii.row(0.0, 0.0, 5.0, 12.0, 1, 1, 1, 0)
    _ = _run_status[PK_METHOD_EXPM](with_ii, 1, _one_cmt_k(), _no_terms(), _dmod(1), x0, False, Float32(1e-3),
                                    Float32(1e-6), status)
    require(status == PK_ERR_RECORD, "II 12 on a steady-state infusion: status " + String(status))
    var with_addl = _Sim()
    with_addl.row(0.0, 0.0, 5.0, 0.0, 1, 1, 1, 2)
    _ = _run_status[PK_METHOD_EXPM](with_addl, 1, _one_cmt_k(), _no_terms(), _dmod(1), x0, False, Float32(1e-3),
                                    Float32(1e-6), status)
    require(status == PK_ERR_RECORD, "ADDL on a steady-state infusion: status " + String(status))
    var duration = _dmod(1)
    duration[3] = Float32(4.0)
    var s3 = _steady_records(-2.0)
    _ = _run_status[PK_METHOD_EXPM](s3, 1, _one_cmt_k(), _no_terms(), duration, x0, False, Float32(1e-3),
                                    Float32(1e-6), status)
    require(status == PK_ERR_RATE, "RATE -2 on a steady-state infusion: status " + String(status))


def test_modelled_duration_and_rate_with_bioavailability() raises:
    # AMT 40, F 0.5, k 0.25. RATE -2 with D = 4: the rate is F AMT / D = 5 for 4 hours. RATE -1 with R = 5: the
    # duration is F AMT / R = 4. Both: 20 (1 - e^(-k t)) while it runs, 20 (1 - e^-1) e^(-k (t - 4)) after
    var want: List[Float64] = [0.0, 20.0 * (1.0 - exp(-0.5)), 20.0 * (1.0 - exp(-1.0)),
                               20.0 * (1.0 - exp(-1.0)) * exp(-1.0)]
    var x0 = List[Float32](length=1, fill=0)
    for which in range(2):
        var d = _dmod(1)
        d[0] = Float32(0.5)
        d[2] = Float32(5.0)   # R
        d[3] = Float32(4.0)   # D
        var sim = _Sim()
        sim.row(0.0, 40.0, Float32(-2.0) if which == 0 else Float32(-1.0), 0.0, 1, 1, 0, 0)
        sim.row(2.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
        sim.row(4.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
        sim.row(8.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
        var ex = _run[PK_METHOD_EXPM](sim, 1, _one_cmt_k(), _no_terms(), d, x0, False, Float32(1e-3), Float32(1e-6))
        for i in range(4):
            _near(ex[i], want[i], 5e-6, "RATE " + String(-2 + which) + ", row " + String(i))
    # ADDL with a modelled duration: the second dose, 6 hours on, lasts D too. At 8 the first has fallen for 4
    # hours since its end and the second has run for 2
    var twice = _dmod(1)
    twice[0] = Float32(0.5)
    twice[3] = Float32(4.0)
    var again = _Sim()
    again.row(0.0, 40.0, -2.0, 6.0, 1, 1, 0, 1)
    again.row(8.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    var both = _run[PK_METHOD_EXPM](again, 1, _one_cmt_k(), _no_terms(), twice, x0, False, Float32(1e-3),
                                    Float32(1e-6))
    _near(both[1], want[3] + want[1], 5e-6, "ADDL with RATE -2")


def test_overlapping_steady_state_infusions_are_the_geometric_sum() raises:
    # SS 1, AMT 60 at RATE 5 (12 hours) every 8 hours, k 0.25. Just before a dose, the infusion begun 8 hours ago
    # still runs and has given 5 (1 - e^-2) / k; the one begun 16 hours ago ended 4 hours ago and has left
    # 5 (1 - e^-3) / k e^-1, and each earlier one e^-2 times the one after it: a geometric series
    var k = 0.25
    var running = 5.0 * (1.0 - exp(-2.0)) / k
    var ended = 5.0 * (1.0 - exp(-3.0)) / k * exp(-1.0) / (1.0 - exp(-2.0))
    var pre = running + ended
    # after the record two infusions run until 4 (10 per hour), then one until 12
    var at4 = pre * exp(-1.0) + 10.0 / k * (1.0 - exp(-1.0))
    var at8 = at4 * exp(-1.0) + 5.0 / k * (1.0 - exp(-1.0))
    var sim = _Sim()
    sim.row(0.0, 60.0, 5.0, 8.0, 1, 1, 1, 0)
    sim.row(0.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(4.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(8.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    var ex = _run[PK_METHOD_EXPM](sim, 1, _one_cmt_k(), _no_terms(), _dmod(1), List[Float32](length=1, fill=0),
                                  False, Float32(1e-3), Float32(1e-6))
    _near(ex[1], pre, 2e-5, "before the dose")
    _near(ex[2], at4, 2e-5, "at 4")
    _near(ex[3], at8, 2e-5, "at 8")
    # the regimen is periodic: 8 hours on, just before the next dose would come, the state is the same
    _near(ex[3], pre, 2e-5, "one interval on")


def _regimen(amt: Float32) -> _Sim:
    """SS 1, `amt` at RATE 0.125 every hour into the central compartment, observed at 0, 0.25, 0.75 and 1."""
    var sim = _Sim()
    sim.row(0.0, amt, 0.125, 1.0, 1, 1, 1, 0)
    sim.row(0.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(0.25, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(0.75, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    sim.row(1.0, 0.0, 0.0, 0.0, 0, 1, 0, 0)
    return sim^


def test_steady_state_infusions_longer_than_the_queue_are_the_closed_form() raises:
    # lane w802 follow-up: each infusion lasts 40.5 dosing intervals (AMT 5.0625 at RATE 0.125 every hour), so 40
    # or 41 run at any time, more than the 32 slots of the queue: the closed form holds them as one train and sums
    # their part of the state as a geometric series (pk3_overlap_sum, past its 32 summed terms). Judged by
    # superposition in time, which needs no overlap: cut each infusion into 40 pieces of one interval and a last
    # piece of half an interval. A regimen is periodic, so each one-interval piece repeated every interval is an
    # infusion that never stops, 0.125 each, 5 in all, whose steady state is the concentration 5 / CL = 2.5 in
    # every compartment (amounts 25, 50, 100: CL 2, V 10, 20, 40); the last piece is the regimen AMT 0.0625 at RATE
    # 0.125 every hour, half an hour on and half off, which the same engine serves with no overlap at all.
    var prm: List[Float32] = [2.0, 10.0, 3.0, 20.0, 1.0, 40.0, 0.0]
    var x0 = List[Float32](length=3, fill=0)
    var long = _regimen(5.0625)
    var a = _run[PK_METHOD_ANALYTIC3](long, 3, prm, _no_terms(), _dmod(3), x0, False, Float32(1e-3), Float32(1e-6))
    var piece = _regimen(0.0625)
    var b = _run[PK_METHOD_ANALYTIC3](piece, 3, prm, _no_terms(), _dmod(3), x0, False, Float32(1e-3), Float32(1e-6))
    var steady: List[Float64] = [25.0, 50.0, 100.0]
    for row in range(1, 5):
        for c in range(3):
            _near(a[row * 3 + c], steady[c] + Float64(b[row * 3 + c]), 5e-5,
                  "row " + String(row) + ", compartment " + String(c))
    # the last piece is not nothing: while it runs it raises the central amount from 0 to 0.25 by more than the
    # tolerance. Its mean concentration is 0.0625 / CL = 0.03125 everywhere, so at the mean amounts (0.3125, 0.625,
    # 1.25) 0.125 enters an hour, 0.125 returns from the peripheral compartments (3 and 1 times 0.03125) and 0.1875
    # leaves (6 times 0.03125): +0.0625 an hour, and the amount is lowest at the start, so at least 0.0156 in a
    # quarter hour. (0.25 and 0.75 do not show it: the rise and the fall are mirror images about 0.5 but for the
    # curvature, so the two amounts nearly agree.)
    require(Float64(b[2 * 3]) - Float64(b[1 * 3]) > 0.01, "the half-interval piece is seen")
    # the matrix and ODE propagators hold each running infusion in a slot of its own: the same regimen is refused
    # by name there, never served wrongly
    var k3 = _three_cmt_a(2.0, 10.0, 3.0, 20.0, 1.0, 40.0)
    var status = 0
    var again = _regimen(5.0625)
    _ = _run_status[PK_METHOD_EXPM](again, 3, k3, _no_terms(), _dmod(3), x0, False, Float32(1e-3), Float32(1e-6),
                                    status)
    require(status == PK_ERR_QUEUE, "41 running infusions by the matrix propagator: status " + String(status))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
