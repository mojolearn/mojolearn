# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Repeated runs, the sequence estimators' device rows and a UMAP option at the core's boundary (lane checks-b): the
standalone wrapper of checks/native_tests/parity_b_repeat_suite.mojo (its module note names each check, its reference
and the old tests)."""
from std.testing import TestSuite
from checks.native_tests.parity_b_repeat_suite import (
    check_prep_twice, check_seq_cpu_device, check_seq_default_device, check_mlp_multi_output,
    check_seq_save_and_clone, check_umap_target_metric,
)


def test_prep_twice() raises:
    check_prep_twice()


def test_seq_cpu_device() raises:
    check_seq_cpu_device()


def test_seq_default_device() raises:
    check_seq_default_device()


def test_mlp_multi_output() raises:
    check_mlp_multi_output()


def test_seq_save_and_clone() raises:
    check_seq_save_and_clone()


def test_umap_target_metric() raises:
    check_umap_target_metric()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
