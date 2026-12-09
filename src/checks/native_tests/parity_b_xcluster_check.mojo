# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Self-organizing map, FlowSOM and Harmony at the core's boundary (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_xcluster_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_xcluster_suite import (
    check_som_defaults, check_som_attributes, check_som_options, check_som_seed, check_som_refusals,
    check_flowsom_planted, check_flowsom_options, check_harmony_defaults, check_harmony_attributes,
    check_harmony_correction, check_harmony_covariates, check_harmony_seed, check_harmony_refusals,
    check_harmony_input_refusals, check_harmony_reference,
)


def test_som_defaults() raises:
    check_som_defaults()


def test_som_attributes() raises:
    check_som_attributes()


def test_som_options() raises:
    check_som_options()


def test_som_seed() raises:
    check_som_seed()


def test_som_refusals() raises:
    check_som_refusals()


def test_flowsom_planted() raises:
    check_flowsom_planted()


def test_flowsom_options() raises:
    check_flowsom_options()


def test_harmony_defaults() raises:
    check_harmony_defaults()


def test_harmony_attributes() raises:
    check_harmony_attributes()


def test_harmony_correction() raises:
    check_harmony_correction()


def test_harmony_covariates() raises:
    check_harmony_covariates()


def test_harmony_seed() raises:
    check_harmony_seed()


def test_harmony_refusals() raises:
    check_harmony_refusals()


def test_harmony_input_refusals() raises:
    check_harmony_input_refusals()


def test_harmony_reference() raises:
    check_harmony_reference()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
