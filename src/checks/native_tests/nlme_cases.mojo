# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Shared cases of the nonlinear mixed-effects native checks (lane nlme-1):
nlme_check.mojo (the host column) and nlme_device_check.mojo (the device
column) run them over their own backend. No main(): imported as a module.

The fixture is a small synthetic population whose records are written here
and whose observations are simulated by the family itself from a fixed seed
(nlme/diagnostics.mojo nlme_subject_simulate): no published data set."""
from checks.native_tests.testsuite_cases import require
from nlme.layout import (
    MQ, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, METHOD_FO, METHOD_FOCE,
    METHOD_FOCEI, ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED, ETA_EXPONENTIAL, COV_POWER,
)
from nlme.records import NlmeRecordInput, NlmeRecords, nlme_records
from nlme.settings import NlmeSettings, nlme_request
from nlme.fit import NlmeRequest
from nlme.driver import NlmeBackend, _phi32, nlme_sum_ofv

#: The observation times after the dose at time 0.
comptime OBS_TIMES = 6


struct Population(Movable):
    """Records in sorted order: per subject one dose at 0 then OBS_TIMES observations."""
    var n_sub: Int
    var id: List[Float32]
    var time: List[Float32]
    var dv: List[Float32]
    var amt: List[Float32]
    var evid: List[Float32]
    var rate: List[Float32]
    var cmt: List[Float32]
    var cov: List[Float32]

    def __init__(out self, n_sub: Int, dose: Float32, rate: Float32, cmt: Float32):
        self.n_sub = n_sub
        self.id = List[Float32]()
        self.time = List[Float32]()
        self.dv = List[Float32]()
        self.amt = List[Float32]()
        self.evid = List[Float32]()
        self.rate = List[Float32]()
        self.cmt = List[Float32]()
        self.cov = List[Float32]()
        var times: List[Float32] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
        for s in range(n_sub):
            var wt = Float32(50.0) + Float32(5.0) * Float32(s % 7)
            self.id.append(Float32(s + 1))
            self.time.append(Float32(0.0))
            self.dv.append(Float32(0.0))
            self.amt.append(dose)
            self.evid.append(Float32(1.0))
            self.rate.append(rate)
            self.cmt.append(cmt)
            self.cov.append(wt)
            for j in range(OBS_TIMES):
                self.id.append(Float32(s + 1))
                self.time.append(times[j])
                self.dv.append(Float32(0.0))
                self.amt.append(Float32(0.0))
                self.evid.append(Float32(0.0))
                self.rate.append(Float32(0.0))
                self.cmt.append(Float32(0.0))
                self.cov.append(wt)

    def n(self) -> Int:
        return len(self.id)

    def records(mut self, model: Int, need_dv: Bool) raises -> NlmeRecords:
        var inp = NlmeRecordInput(
            self.n(), 1, model, need_dv, Int(self.id.unsafe_ptr()), Int(self.time.unsafe_ptr()),
            Int(self.dv.unsafe_ptr()), Int(self.amt.unsafe_ptr()), Int(self.evid.unsafe_ptr()), 0,
            Int(self.rate.unsafe_ptr()), Int(self.cmt.unsafe_ptr()), 0, 0, 0, Int(self.cov.unsafe_ptr()),
        )
        return nlme_records(inp)


def f64s(*values: Float64) -> List[Float64]:
    var out = List[Float64]()
    for i in range(len(values)):
        out.append(values[i])
    return out^


def one_cmt_settings(method: Int, error: Int) -> NlmeSettings:
    """CL 2, V 20 with exponential etas on both (OMEGA 0.09, 0.04), a power
    weight effect on CL (reference 70, exponent 0.75); SIGMA by error model."""
    var st = NlmeSettings(MODEL_ONE_CMT, method, error)
    st.theta = f64s(2.0, 20.0)
    st.eta_of[0] = 0
    st.eta_of[1] = 1
    st.q = 2
    st.omega = f64s(0.09, 0.04)
    if error == ERROR_ADDITIVE:
        st.sigma = f64s(0.04)
    elif error == ERROR_PROPORTIONAL:
        st.sigma = f64s(0.01)
    else:
        st.sigma = f64s(0.01, 0.01)
    st.c = 1
    st.cov_param[0] = 0
    st.cov_col[0] = 0
    st.cov_kind[0] = COV_POWER
    st.cov_ref[0] = 70.0
    st.cov_init[0] = 0.75
    st.max_iter = 200
    st.tol = 1e-7
    st.covariance = True
    return st^


def simulate_into[B: NlmeBackend](mut be: B, mut pop: Population, req: NlmeRequest, seed: UInt64) raises:
    """The family's own simulation at req.phi into pop.dv (sorted order is the
    population's order)."""
    var sim = be.simulate(_phi32(req.phi), seed, 1)
    for i in range(pop.n()):
        pop.dv[i] = sim[i] if pop.evid[i] == Float32(0.0) else Float32(0.0)


def gradient_case[B: NlmeBackend](mut be: B, req: NlmeRequest, step: Float64, tol: Float64, what: String) raises:
    """The exact gradient against central differences of the OFV (a test's
    oracle, never a runtime path): |fd - g| <= tol max(1, |g|) per parameter."""
    var p = req.sh.p
    var phi = req.phi.copy()
    var base = be.evaluate(_phi32(phi), True)
    var f0 = nlme_sum_ofv(base)
    require((f0 - f0) == Float64(0.0), what + ": the objective is not finite")
    for i in range(p):
        var up = phi.copy()
        var dn = phi.copy()
        up[i] = up[i] + step
        dn[i] = dn[i] - step
        var fu = nlme_sum_ofv(be.evaluate(_phi32(up), False))
        var fd = nlme_sum_ofv(be.evaluate(_phi32(dn), False))
        var diff = (fu - fd) / (Float64(2.0) * step)
        var g = Float64(base[1 + i])
        require(abs(diff - g) <= tol * max(Float64(1.0), abs(g)),
                what + ": dOFV/dphi[" + String(i) + "] exact " + String(g) + ", differences " + String(diff))
