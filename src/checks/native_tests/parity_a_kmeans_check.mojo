# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KMeans refuses a distance metric code it does not implement (audit parity-tests E, chunk 1, 2026-12-09; from
e8b04101e1^ bindings/mojolearn/tests/test_cpu_training_misc.py `test_an_unsupported_metric_refuses_on_the_host_when_built`,
its second half: `KMeans(metric=2)`, the code the deleted cosine metric used, must be refused by name, never accepted
and ignored). The first half (an unknown metric NAME) is src/capi/tests/capi_smoke.c:409.

The entry is cluster/impl/kmeans_params.mojo `kmeans_validate_params`, THE one KMeans parameter check both the
device `KMeansParams.validate` and the host fit's `host_validate_params` call. Code 2 and code -1 are refused in its
words; codes 0 (L2Expanded) and 1 (L2SqrtExpanded) are admitted with the same other parameters (the controls).

Each case is an independent unit across the host cores (`check_cases`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from cluster.impl.kmeans_params import kmeans_validate_params, METRIC_L2_EXPANDED, METRIC_L2_SQRT_EXPANDED

comptime PARITY_KMEANS_CASES = 4
comptime _REFUSAL = "kmeans supports only the L2Expanded (0) and L2SqrtExpanded (1) distance metrics; got metric="


def metric_case(unit: Int) raises:
    if unit <= 1:
        var code = 2 if unit == 0 else -1
        try:
            kmeans_validate_params(code, 4, 1e-4, 2.0)
            raise Error("metric code " + String(code) + " was admitted")
        except problem:
            require(String(problem) == String(_REFUSAL) + String(code),
                    "metric code " + String(code) + ": unexpected refusal: " + String(problem))
    elif unit == 2:
        kmeans_validate_params(METRIC_L2_EXPANDED, 4, 1e-4, 2.0)
    else:
        kmeans_validate_params(METRIC_L2_SQRT_EXPANDED, 4, 1e-4, 2.0)


def test_kmeans_metric_code_refusal() raises:
    check_cases("parity_kmeans metric", PARITY_KMEANS_CASES, metric_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
