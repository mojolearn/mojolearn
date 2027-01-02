# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The user-model checks (lane nf-usermodels, 2026-12-01): the TestSuite entry of usermodel/checks/usermodel_suite.mojo
(the language against closed forms) and elementary_suite.mojo (a comparison, a choice and five functions in both words),
bayes/checks/usermodel_checks.mojo (a user model sampled by NUTS, HMC and random-walk Metropolis gives the built-in multivariate normal's draws word for word, and on a GPU build the device
column equals the host column) and optimize/checks/usermodel_checks.mojo (a user objective minimized as the built-in
families are). usermodel/REGISTRATION.md names where the integrator registers it.
"""
from std.testing import TestSuite
from usermodel.checks.elementary_suite import run_elementary_checks
from usermodel.checks.usermodel_suite import run_checks as language_checks
from bayes.checks.usermodel_checks import run_checks as bayes_user_checks
from optimize.checks.usermodel_checks import run_checks as optimize_user_checks


def test_usermodel_language() raises:
    language_checks()


def test_usermodel_elementary() raises:
    run_elementary_checks()


def test_usermodel_bayes() raises:
    bayes_user_checks()


def test_usermodel_optimize() raises:
    optimize_user_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
