# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The signal family's native checks through RUN on this binary's column (lane nf-signal, 2026-12-01): the host
column on the CPU build; on the GPU build the device column, whose words must equal the host column's bit for bit.
The checks themselves are signal/checks/signal_suite.mojo (its module note lists them); one test each here. Placed
at checks/native_tests/signal_check.mojo by the integrator (signal/REGISTRATION.md), where
tools/ops/native_testsuite.sh finds it by its second line."""
from std.testing import TestSuite
from signal.checks.signal_suite import (
    check_sinpi_cospi, check_bessel_i0, check_windows, check_firwin, check_butter, check_cheby, check_lfilter,
    check_filtfilt, check_upfirdn, check_resample_poly_dc, check_welch, check_stft_istft, check_wavelets, check_changepoints,
    check_design_programs, check_window_request,
)
# lane w48-finish: check_design_programs (the seven designs as SIG_OP_DESIGN programs against the float64-list forms,
# and the device column against the host column on the GPU build) was in the suite's run_checks() and in no test here.


def test_design_programs() raises:
    check_design_programs()


def test_sinpi_cospi() raises:
    check_sinpi_cospi()


def test_bessel_i0() raises:
    check_bessel_i0()


def test_windows() raises:
    check_windows()


def test_firwin() raises:
    check_firwin()


def test_butter() raises:
    check_butter()


def test_cheby() raises:
    check_cheby()


def test_lfilter() raises:
    check_lfilter()


def test_filtfilt() raises:
    check_filtfilt()


def test_upfirdn() raises:
    check_upfirdn()


def test_resample_poly_dc() raises:
    check_resample_poly_dc()


def test_welch() raises:
    check_welch()


def test_window_request() raises:
    check_window_request()


def test_stft_istft() raises:
    check_stft_istft()


def test_wavelets() raises:
    check_wavelets()


def test_changepoints() raises:
    check_changepoints()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
