# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""K-means' row-block accumulator (cluster/checks/reduce_by_key.mojo) against the direct kernels, cell for cell:
`cluster.checks.kmeans_check.check_blocked_accumulate()`."""
from std.testing import TestSuite
from cluster.checks.kmeans_check import check_blocked_accumulate


def test_blocked_accumulate() raises:
    """Four row blocks with a ragged last one; the sums and the weights are the direct kernels', word for word."""
    check_blocked_accumulate()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
