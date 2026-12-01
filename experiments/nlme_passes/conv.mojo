# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Convergence of the outer optimiser on the recovery fixtures (lane nlme-passes-1): the 40-subject one-compartment
population of the native checks from its perturbed start, every method, host column: status, iterations,
evaluations, OFV, estimates; and the spread of the OFV at one phi over inner-search starts."""
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, f64s
from checks.native_tests.nlme_saem_cases import saem_population, saem_start
from nlme.layout import MODEL_ONE_CMT, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE, MK, MQ
from nlme.settings import nlme_request
from nlme.host_backend import NlmeHost
from nlme.driver import _phi32, nlme_sum_ofv
from nlme.fit import nlme_fit_on


def main() raises:
    for seed in range(7, 10):
        var pop = saem_population(40, UInt64(seed))
        for method in range(4):
            var req = nlme_request(saem_start(method))
            var be = NlmeHost[MK](req.spec.copy(), req.fs.copy(), pop.records(MODEL_ONE_CMT, True), req.sh.q, req.sh.p)
            var res = nlme_fit_on(be, req, 40)
            print("CONV seed", seed, "method", method, "status", res.status, "iterations", res.n_iter, "evaluations",
                  res.n_eval, "OFV", res.ofv, "CL", res.rep[0], "V", res.rep[1], "se0", res.se[0])
            # the OFV at the estimate from three inner-search starts: the accepted etas, zero, a shifted table
            var phi = _phi32(res.phi)
            var a = nlme_sum_ofv(be.evaluate(phi.copy(), False))
            be.set_etas(List[Float32](length=40 * MQ, fill=Float32(0.0)))
            var b = nlme_sum_ofv(be.evaluate(phi.copy(), False))
            be.set_etas(List[Float32](length=40 * MQ, fill=Float32(0.3)))
            var c = nlme_sum_ofv(be.evaluate(phi.copy(), False))
            print("  NOISE method", method, "OFV from accepted", a, "from 0", b - a, "from 0.3", c - a)
