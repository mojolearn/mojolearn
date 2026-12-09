# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""get_feature_names_out, second part (lane checks-b): the standalone wrapper of
checks/native_tests/parity_b_names2_suite.mojo (its module note names each check, its reference and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_names2_suite import (
    check_one_name_per_output_column, check_one_hot_names, check_target_encoder_names, check_voting_names,
    check_trees_embedding_names,
)


def test_one_name_per_output_column() raises:
    check_one_name_per_output_column()


def test_one_hot_names() raises:
    check_one_hot_names()


def test_target_encoder_names() raises:
    check_target_encoder_names()


def test_voting_names() raises:
    check_voting_names()


def test_trees_embedding_names() raises:
    check_trees_embedding_names()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
