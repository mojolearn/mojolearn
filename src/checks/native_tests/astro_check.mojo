# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family's native checks (lane nf-orbit, 2026-12-01): the three suites' `run_checks()` as three tests.

Host column (`# native-check: cpu`): the suites run the bodies and the host table path, which do not branch on the
target. REGISTRATION: the integrator copies this file to checks/native_tests/astro_check.mojo (the runner's
directory; the lane may not create files there).

    pixi run mojo run -I . astro/checks/astro_checks_main.mojo
"""
from std.testing import TestSuite
from astro.checks.attitude_suite import run_checks as attitude_checks
from astro.checks.geodesy_suite import run_checks as geodesy_checks
from astro.checks.orbit_suite import run_checks as orbit_checks


def test_attitude() raises:
    attitude_checks()


def test_geodesy() raises:
    geodesy_checks()


def test_orbits() raises:
    orbit_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
