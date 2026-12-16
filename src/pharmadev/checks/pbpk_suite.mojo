# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the PBPK body on the host column (lane nf-pharmadev, 2026-12-01): the same subject body the
device kernel runs one thread per subject, integrated by the pkpd family's engine. A suite module (no `main`).

    the rate matrix without elimination: every column sums to 0 (each outflow is some compartment's inflow), to float32
        resolution of the column's largest entry
    mass balance: an intravenous bolus of 100 with no elimination keeps 100 in the body at every record (expm and BDF)
    equilibrium: long after the dose, every tissue's outgoing blood concentration C_T BP / Kp_T equals the venous
        blood concentration (expm, distinct Kp per tissue)
    BDF against the exact exponential with hepatic and renal clearance and an oral dose: agree to 2e-3
    the saturable term with Km far above the unbound concentration equals the linear clearance Vmax / Km (BDF both)
    an invalid physiology (a zero volume) is refused with PK_ERR_PARAMS
"""
from checks.native_tests.testsuite_cases import require
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import (
    PK_MMAX, PK_METHOD_EXPM, PK_METHOD_BDF, PK_STAT_WORDS, PK_REC_F, PK_REC_I, PK_TERM_MM, PK_TERM_WORDS,
    PK_TERMS_MAX, PK_OK, PK_ERR_PARAMS, PK_ROUTE_IV,
)
from pkpd.engine import PkOptions, pk_engine_words
from pharmadev.codes import (
    PB_N, PB_PRM, PB_PHYS, PB_CONC, PB_V0, PB_Q0, PB_KP0, PB_BP, PB_FU, PB_CLINT, PB_CLR, PB_KA, PB_VMAX, PB_KM,
    PB_VEN, PB_LIVER, PB_LUMEN,
)
from pharmadev.pbpk_defaults import pb_default_volume, pb_default_flow
from pharmadev.pbpk_bodies import pb_subject, pb_rate_matrix


def _fp(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _ip(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _phys(clint: Float32, clr: Float32, ka: Float32) -> List[Float32]:
    var p = List[Float32](length=PB_PHYS, fill=Float32(0))
    for i in range(14):
        p[PB_V0 + i] = pb_default_volume(i)
    for i in range(11):
        p[PB_Q0 + i] = pb_default_flow(i)
    for i in range(12):
        p[PB_KP0 + i] = Float32(0.5) + Float32(0.25) * Float32(i)   # distinct Kp per tissue
    p[PB_BP] = Float32(0.8)
    p[PB_FU] = Float32(0.4)
    p[PB_CLINT] = clint
    p[PB_CLR] = clr
    p[PB_KA] = ka
    p[PB_KM] = Float32(1.0)
    return p^


struct _Run(Movable):
    var amounts: List[Float32]
    var conc: List[Float32]
    var stat: List[Int32]

    def __init__(out self, rows: Int):
        self.amounts = List[Float32](length=rows * PB_N, fill=Float32(0))
        self.conc = List[Float32](length=rows * PB_CONC, fill=Float32(0))
        self.stat = List[Int32](length=PK_STAT_WORDS, fill=Int32(0))


def _simulate[METHOD: Int](mut phys: List[Float32], mm: Bool, cmt: Int, mut times: List[Float32]) -> _Run:
    """One dose of 100 at time 0 into `cmt` (1-based), then an observation at every time."""
    var rows = 1 + len(times)
    var rf = List[Float32](length=rows * PK_REC_F, fill=Float32(0))
    var ri = List[Int32](length=rows * PK_REC_I, fill=Int32(0))
    rf[1] = Float32(100.0)
    ri[0] = Int32(1)
    ri[1] = Int32(cmt)
    for k in range(len(times)):
        rf[(k + 1) * PK_REC_F] = times[k]
        ri[(k + 1) * PK_REC_I + 1] = Int32(cmt)
    var off: List[Int32] = [0, Int32(rows)]
    var dmod = List[Float32](length=4 * PB_N, fill=Float32(0))
    for c in range(PB_N):
        dmod[c] = Float32(1.0)
    var x0 = List[Float32](length=PB_N, fill=Float32(0))
    var spec = List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))
    if mm:
        spec[0] = Int32(1)
        spec[1] = Int32(PK_TERM_MM)
        spec[2] = Int32(PB_LIVER)
    var words = PB_PRM + pk_engine_words(METHOD, PK_ROUTE_IV, PB_N)
    var ws = List[Float32](length=words, fill=Float32(0))
    var piv = List[Int32](length=PK_MMAX, fill=Int32(0))
    var opt = PkOptions(PK_ROUTE_IV, PB_N, True, Float32(1.0e-6), Float32(1.0e-8), Float32(1.0e30), Float32(0),
                        100000, Float32(1.0e-6), Float32(1.0e-9), 1000)
    var r = _Run(rows)
    pb_subject[METHOD](opt, _fp(phys), mm, _ip(spec), _fp(rf), _ip(ri), _ip(off), _fp(dmod), _fp(x0),
                       _fp(r.amounts), _fp(r.conc), _ip(r.stat), _fp(ws), _ip(piv), words, rows, 0)
    return r^


def check_columns_balance() raises:
    var phys = _phys(Float32(0), Float32(0), Float32(1.2))
    var k = List[Float32](length=PB_PRM, fill=Float32(0))
    pb_rate_matrix(_fp(phys), 0, False, _fp(k), 0)
    for j in range(PB_N):
        var s = Float64(0)
        var big = Float64(0)
        for i in range(PB_N):
            var v = Float64(k[i + j * PB_N])
            s += v
            big = max(big, abs(v))
        require(abs(s) <= 1e-5 * max(big, 1e-30), "column " + String(j) + " sums to " + String(s))


def check_mass_balance() raises:
    var times: List[Float32] = [0.1, 0.5, 2.0, 8.0, 24.0]
    var phys = _phys(Float32(0), Float32(0), Float32(1.0))
    var e = _simulate[PK_METHOD_EXPM](phys, False, 2, times)
    var b = _simulate[PK_METHOD_BDF](phys, False, 2, times)
    require(Int(e.stat[0]) == PK_OK and Int(b.stat[0]) == PK_OK, "status " + String(e.stat[0]) + " " + String(b.stat[0]))
    for r in range(1, 1 + len(times)):
        var te = Float64(0)
        var tb = Float64(0)
        for i in range(PB_N):
            te += Float64(e.amounts[r * PB_N + i])
            tb += Float64(b.amounts[r * PB_N + i])
        require(abs(te - 100.0) < 1e-2, "expm total at record " + String(r) + ": " + String(te))
        require(abs(tb - 100.0) < 1e-2, "BDF total at record " + String(r) + ": " + String(tb))


def check_equilibrium() raises:
    var times: List[Float32] = [400.0]
    var phys = _phys(Float32(0), Float32(0), Float32(1.0))
    var e = _simulate[PK_METHOD_EXPM](phys, False, 2, times)
    require(Int(e.stat[0]) == PK_OK, "equilibrium status")
    var c_ven = Float64(e.conc[PB_CONC + PB_VEN])
    var bp = Float64(phys[PB_BP])
    # tissue states 3 .. 14 against Kp in PB_KP0 order: lung, adipose, bone, brain, heart, kidney, muscle, skin, liver,
    # gut, spleen, rest
    var kp_of: List[Int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    var state_of: List[Int] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    for t in range(12):
        var ct = Float64(e.conc[PB_CONC + state_of[t]])
        var leaving = ct * bp / Float64(phys[PB_KP0 + kp_of[t]])
        require(abs(leaving - c_ven) <= 1e-3 * c_ven, "tissue state " + String(state_of[t]) + ": " + String(leaving)
                + " vs venous " + String(c_ven))
    require(abs(Float64(e.conc[PB_CONC + PB_N]) - c_ven / bp) <= 1e-5 * c_ven / bp, "venous plasma column")


def check_bdf_against_expm() raises:
    var times: List[Float32] = [0.25, 1.0, 3.0, 6.0, 12.0, 24.0]
    var phys = _phys(Float32(30.0), Float32(5.0), Float32(1.5))
    var e = _simulate[PK_METHOD_EXPM](phys, False, 1, times)
    var b = _simulate[PK_METHOD_BDF](phys, False, 1, times)
    require(Int(e.stat[0]) == PK_OK and Int(b.stat[0]) == PK_OK, "oral status")
    for w in range(PB_N, (1 + len(times)) * PB_N):
        var x = Float64(e.amounts[w])
        var y = Float64(b.amounts[w])
        require(abs(x - y) <= 2e-3 * max(abs(x), 1e-2), "amount word " + String(w) + ": expm " + String(x) + " BDF "
                + String(y))


def check_saturable_limit() raises:
    var times: List[Float32] = [1.0, 4.0, 12.0]
    var lin = _phys(Float32(0.05), Float32(0), Float32(1.0))
    var sat = _phys(Float32(0), Float32(0), Float32(1.0))
    sat[PB_VMAX] = Float32(50.0)
    sat[PB_KM] = Float32(1000.0)
    var a = _simulate[PK_METHOD_BDF](lin, False, 2, times)
    var b = _simulate[PK_METHOD_BDF](sat, True, 2, times)
    require(Int(a.stat[0]) == PK_OK and Int(b.stat[0]) == PK_OK, "saturable status")
    for w in range(PB_N, (1 + len(times)) * PB_N):
        var x = Float64(a.amounts[w])
        var y = Float64(b.amounts[w])
        require(abs(x - y) <= 5e-3 * max(abs(x), 1e-2), "linear limit word " + String(w) + ": " + String(x) + " vs "
                + String(y))


def check_invalid_physiology() raises:
    var times: List[Float32] = [1.0]
    var phys = _phys(Float32(0), Float32(0), Float32(1.0))
    phys[PB_V0 + 3] = Float32(0)
    var r = _simulate[PK_METHOD_BDF](phys, False, 2, times)
    require(Int(r.stat[0]) == PK_ERR_PARAMS, "a zero volume refused")


def run_checks() raises:
    check_columns_balance()
    check_mass_balance()
    check_equilibrium()
    check_bdf_against_expm()
    check_saturable_limit()
    check_invalid_physiology()
