# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Shared cases of the SAEM native checks (lane saem-1, 2026-11-29):
nlme_saem_check.mojo (the host column) and nlme_saem_device_check.mojo (the
device column). No main(): imported as a module. The fixture is nlme-1's
synthetic population (checks/native_tests/nlme_cases.mojo), its observations
simulated by the family itself from a fixed seed."""
from checks.native_tests.nlme_cases import Population, one_cmt_settings, simulate_into, f64s
from nlme.layout import MODEL_ONE_CMT, METHOD_FOCEI, ERROR_PROPORTIONAL
from nlme.settings import NlmeSettings, nlme_request
from nlme.saem_types import SaemSettings
from nlme.host_backend import NlmeHost


def saem_population(n_sub: Int, seed: UInt64) raises -> Population:
    """n_sub subjects (one IV bolus of 100, six observations) simulated at the
    truth of one_cmt_settings: CL 2, V 20, OMEGA 0.09 / 0.04, a power weight
    effect 0.75 on CL, proportional SIGMA 0.01."""
    return saem_population_at(one_cmt_settings(METHOD_FOCEI, ERROR_PROPORTIONAL), n_sub, seed)


def saem_population_at(st: NlmeSettings, n_sub: Int, seed: UInt64) raises -> Population:
    """n_sub subjects simulated at the settings' initial estimates."""
    var truth = nlme_request(st)
    var pop = Population(n_sub, Float32(100.0), Float32(0.0), Float32(0.0))
    var sim = NlmeHost(truth.spec.copy(), truth.fs.copy(), pop.records(MODEL_ONE_CMT, False), truth.sh.q,
                       truth.sh.p)
    simulate_into(sim, pop, truth, seed)
    return pop^


def saem_start(method: Int) -> NlmeSettings:
    """The perturbed start of nlme_check's recovery case."""
    var st = one_cmt_settings(method, ERROR_PROPORTIONAL)
    st.theta = f64s(3.0, 14.0)
    st.omega = f64s(0.2, 0.2)
    st.sigma = f64s(0.04)
    st.cov_init[0] = 0.3
    return st^


def saem_light() -> SaemSettings:
    """A short schedule for the identity-style cases (not for recovery)."""
    var st = SaemSettings()
    st.n_burn = 3
    st.n_exploratory = 30
    st.n_smoothing = 20
    st.n_annealing = 15
    st.n_fim_iter = 10
    st.n_is_samples = 200
    st.optimization_iter = 5
    return st^
