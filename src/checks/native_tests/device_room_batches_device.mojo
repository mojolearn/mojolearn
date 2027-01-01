# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operations whose batches are a GPU's alone (CV+ intervals, one-vs-rest Gaussian processes, t-SNE's neighbours, the
responses of a linear system, the boosting borders, the groups of extra trees, a linear model's explanations, the spatial
statistics) give the same bytes with every item in one batch and with one item a batch (lane w1383): cases 8 to 15 of
checks/native_tests/device_room_batches_suite.mojo, whose note says what each is.
Fault arms: tools/identity_lanes/native_faults.checks, the rows of this check."""
from std.testing import TestSuite
from checks.native_tests.device_room_batches_suite import run_device_cases


def test_no_answer_depends_on_the_batch() raises:
    run_device_cases()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
