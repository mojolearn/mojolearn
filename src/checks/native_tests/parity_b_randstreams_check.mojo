# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Random streams, Sobol and Halton at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_randstreams_suite.mojo (its module note names each check, its reference and the old
tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_randstreams_suite import (
    check_shapes_and_types, check_same_seed_and_advance, check_state_round_trip, check_load_partial_state,
    check_ranges, check_refusals, check_sobol_positions, check_sobol_scramble_seed, check_halton_fast_forward,
    check_device_cpu,
)


def test_shapes_and_types() raises:
    check_shapes_and_types()


def test_same_seed_and_advance() raises:
    check_same_seed_and_advance()


def test_state_round_trip() raises:
    check_state_round_trip()


def test_load_partial_state() raises:
    check_load_partial_state()


def test_ranges() raises:
    check_ranges()


def test_refusals() raises:
    check_refusals()


def test_sobol_positions() raises:
    check_sobol_positions()


def test_sobol_scramble_seed() raises:
    check_sobol_scramble_seed()


def test_halton_fast_forward() raises:
    check_halton_fast_forward()


def test_device_cpu() raises:
    check_device_cpu()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
