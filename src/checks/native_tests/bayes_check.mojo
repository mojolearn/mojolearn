# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Bayesian sampling family's native checks (lane nf-mcmc, 2026-12-01): the TestSuite entry of the suites in
bayes/checks/sampler_checks.mojo (the stream, the models, the schedule, the samplers' moments, and on a GPU build the
device column against the host column word for word) and bayes/checks/diagnostics_checks.mojo (R-hat, ESS, MCSE
against hand-worked values). bayes/REGISTRATION.md names where the integrator registers it.
"""
from std.testing import TestSuite
from bayes.checks.sampler_checks import run_checks as sampler_checks
from bayes.checks.diagnostics_checks import run_checks as diagnostics_checks


def test_bayes_samplers() raises:
    sampler_checks()


def test_bayes_diagnostics() raises:
    diagnostics_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
