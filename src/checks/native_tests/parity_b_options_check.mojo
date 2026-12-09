# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Options accepted and refused, probabilities and output shapes (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_options_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_options_suite import (
    check_scrublet_refusals, check_umap_options, check_svc_probability, check_mlp_shapes,
)


def test_scrublet_refusals() raises:
    check_scrublet_refusals()


def test_umap_options() raises:
    check_umap_options()


def test_svc_probability() raises:
    check_svc_probability()


def test_mlp_shapes() raises:
    check_mlp_shapes()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
