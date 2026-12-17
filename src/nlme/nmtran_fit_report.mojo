# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NONMEM-ORDER OUTPUTS OF A FIT IN CORE (lane lack-b3, 2026-12-07): the door's `nmtran_pack_fit`
(bindings/nlme_nmtran_door.mojo:335-386) and `nmtran_to` (:389-413) as typed Mojo, read by the NLME member
(nlme/nlme_member.mojo: the nm_* attributes and to_nmtran of a state made by `NonlinearMixedEffects.from_nmtran`) and
by the Python door, which keeps only its PACK into Python objects.

  NmFitReport                          nm_theta_, nm_theta_se_, nm_omega_, nm_omega_se_, nm_sigma_, nm_sigma_se_
                                       (n_eta x n_eta, n_eps x n_eps row-major), nm_parameter_names_,
                                       nm_bounds_message_, and the values to_nmtran writes back (THETA, OMEGA, SIGMA)
  nmtran_fit_report(m, sh, rep, se, cov, phi)
                                       once per fit of such a state: `matched` False (only the message) when the
                                       estimator's model no longer matches its control stream, as the door
  nmtran_write_values(m, values)       to_nmtran: the control stream with the final estimates (nlme/nmtran.mojo
                                       `nmtran_write`), from the values a report kept

Cost: once per fit (the door's, unchanged: model-size loops, nothing per record) and once per to_nmtran call.
"""
from nlme.nmtran import NmModel, NmReport, nmtran_report, nmtran_write
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from nlme.driver import NlmeShape, nlme_omega


struct NmFitReport(Copyable, Movable):
    var matched: Bool
    var theta: List[Float64]
    var theta_se: List[Float64]
    var omega: List[Float64]
    var omega_se: List[Float64]
    var sigma: List[Float64]
    var sigma_se: List[Float64]
    var n_eta: Int
    var n_eps: Int
    var names: List[String]
    var message: String
    var values: List[Float64]

    def __init__(out self):
        self.matched = False
        self.theta = List[Float64]()
        self.theta_se = List[Float64]()
        self.omega = List[Float64]()
        self.omega_se = List[Float64]()
        self.sigma = List[Float64]()
        self.sigma_se = List[Float64]()
        self.n_eta = 0
        self.n_eps = 0
        self.names = List[String]()
        self.message = String("")
        self.values = List[Float64]()


def nmtran_fit_report(m: NmModel, sh: NlmeShape, rep: List[Float64], se: List[Float64], cov: List[Float64],
                      phi: List[Float64]) -> NmFitReport:
    """The fitted values in NONMEM's order and scale (`nmtran_pack_fit`, the same expressions): `rep` / `se` the
    estimator's reported vector and standard errors (THETA, covariate THETAs, OMEGA's parameters, SIGMA), `cov` their
    covariance (p x p), `phi` the fitted outer parameters (OMEGA = L L')."""
    var out = NmFitReport()
    var q = sh.q
    if sh.k != len(m.theta) or sh.c != len(m.cv_param) or q != len(m.eta_names) or sh.nsig != len(m.sigma):
        out.message = String("the estimator's model no longer matches its control stream: no NONMEM-order outputs")
        return out^
    var om = nlme_omega(sh, phi)
    var nan = nan_f64()
    var om_se = List[Float64](length=q * q, fill=nan)
    var at = sh.k + sh.c
    if len(se) >= sh.p:
        for a in range(q):  # driver-loop: over the etas
            om_se[a * q + a] = se[at + a]
        if sh.full:
            var idx = at + q
            for a in range(1, q):  # driver-loop: over OMEGA's rows
                for b in range(a):  # driver-loop: over OMEGA's columns
                    om_se[a * q + b] = se[idx]
                    om_se[b * q + a] = se[idx]
                    idx += 1
    var rp = nmtran_report(m, rep, se, cov, om, om_se, sh.p)
    out.matched = True
    out.n_eta = m.n_eta
    out.n_eps = m.n_eps
    for i in range(len(m.th_init)):  # driver-loop: over the THETAs
        out.names.append("THETA(" + String(i + 1) + ")")
    for i in range(m.n_eta):  # driver-loop: over OMEGA's rows
        for j in range(i + 1):  # driver-loop: over OMEGA's columns
            out.names.append("OMEGA(" + String(i + 1) + "," + String(j + 1) + ")")
    for i in range(m.n_eps):  # driver-loop: over SIGMA's rows
        for j in range(i + 1):  # driver-loop: over SIGMA's columns
            out.names.append("SIGMA(" + String(i + 1) + "," + String(j + 1) + ")")
    # the values to_nmtran writes back, exactly (float64): THETA, then OMEGA's and SIGMA's entries
    out.values = List[Float64](capacity=len(rp.theta) + len(rp.omega) + len(rp.sigma))
    for i in range(len(rp.theta)):  # driver-loop: over the THETAs
        out.values.append(rp.theta[i])
    for i in range(len(rp.omega)):  # driver-loop: over OMEGA's entries
        out.values.append(rp.omega[i])
    for i in range(len(rp.sigma)):  # driver-loop: over SIGMA's entries
        out.values.append(rp.sigma[i])
    swap(out.theta, rp.theta)
    swap(out.theta_se, rp.theta_se)
    swap(out.omega, rp.omega)
    swap(out.omega_se, rp.omega_se)
    swap(out.sigma, rp.sigma)
    swap(out.sigma_se, rp.sigma_se)
    swap(out.message, rp.message)
    return out^


def nmtran_write_values(m: NmModel, values: List[Float64]) raises -> String:
    """`to_nmtran` (the door's `nmtran_to` :397-413): the kept values split as THETA, OMEGA, SIGMA, then
    `nmtran_write`."""
    var nt = len(m.th_init)
    var no = m.n_eta * m.n_eta
    var ns = m.n_eps * m.n_eps
    if len(values) != nt + no + ns:
        raise Error("ValueError: the fitted values do not match the control stream")
    var rp = NmReport()
    for i in range(nt):  # driver-loop: over the THETAs
        rp.theta.append(values[i])
    for i in range(no):  # driver-loop: over OMEGA's entries
        rp.omega.append(values[nt + i])
    for i in range(ns):  # driver-loop: over SIGMA's entries
        rp.sigma.append(values[nt + no + i])
    return nmtran_write(m, rp)
