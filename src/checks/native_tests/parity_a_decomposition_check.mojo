# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host PCA fit's component bound (audit parity-tests E, chunk 1, 2026-12-09; from e8b04101e1^
bindings/mojolearn/tests/test_cpu_training_e.py `test_host_fits_run_and_repeat_on_a_cpu_only_install`, its last
assertion: `pca_fit` with n_components = n_cols + 1 is refused with "n_components cannot exceed n_cols").

The entry is decomposition/decomp_host_impl.mojo `host_pca_validate_first`, the check `pca_fit_host_run` (the host
PCA fit the C interface runs on the CPU column) makes before it reads X. The old test's draw was 512 x 5 with k = 2;
here the bound itself: 6 > 5 is refused in its words, 5 (equal) and 2 are admitted (so the refusal is not simply
always firing). The repeat-to-the-same-bytes half of the old test is the conformance digest replay
(python_capi/tests/test_conformance.py `test_digest_device_and_numeric_mode`: two fits, one digest).

Each case is an independent unit across the host cores (`check_cases`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from decomposition.decomp_host_impl import host_pca_validate_first

comptime PARITY_DECOMPOSITION_HOST_CASES = 3


def _refused_with(problem: Error, text: String, what: String) raises:
    require(text in String(problem), what + ": unexpected refusal: " + String(problem))


def bound_case(unit: Int) raises:
    if unit == 0:
        try:
            host_pca_validate_first(512, 5, 6)
            raise Error("n_components 6 > n_cols 5 was admitted")
        except problem:
            _refused_with(problem, "n_components cannot exceed n_cols", "component bound")
    elif unit == 1:
        host_pca_validate_first(512, 5, 5)  # equal: admitted
    else:
        host_pca_validate_first(512, 5, 2)  # the old test's k


def test_pca_host_component_bound() raises:
    check_cases("parity_decomposition_host bound", PARITY_DECOMPOSITION_HOST_CASES, bound_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
