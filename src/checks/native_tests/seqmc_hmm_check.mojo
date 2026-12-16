# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`seqmc/checks/hmm_suite.mojo` as one TestSuite test: the hidden Markov models' host column against enumeration,
closed forms, Baum-Welch monotonicity, the pinned tie rule, the tree order and the counter-based stream."""
from std.testing import TestSuite
from seqmc.checks.hmm_suite import run_checks


def test_seqmc_hmm() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
