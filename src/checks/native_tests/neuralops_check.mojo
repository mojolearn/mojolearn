# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neural-operator family's native check (lane nf-neural-ops, 2026-12-01): the suite
neuralops/checks/no_suite.mojo on this binary's column. Lands as checks/native_tests/neuralops_check.mojo
(neuralops/REGISTRATION.md); the suite stays importable because this file alone holds `main()`.

mpnn and mpnn_backward have no library in the oracle environment (PyG's NNConv / GRU / Set2Set stack); their oracle
is the suite's float64 evaluation of zero rounds and one Set2Set step and the last layer's identity
(`test_mpnn_set2set_readout`); the other functions also have pinned fixtures (checks/native_tests/oracle_neuralops.mojo).
"""
# oracle-invariant: mojolearn.neuralops.mpnn
# oracle-invariant: mojolearn.neuralops.mpnn_backward
from std.testing import TestSuite
from neuralops.checks.no_suite import run_checks


def test_neuralops() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
