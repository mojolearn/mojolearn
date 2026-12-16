# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The transformer block OPTIONS gate (transformer/checks/transformer_options_check.mojo): the default record through
the options path against the frozen path, then every option axis.

Registered by lane w48-finish (2026-12-12): the family file was a main() that only the pixi task
check-transformer-options ran. Its main() is now `run_checks()` there; this file is its one TestSuite entry. Device
column: the gate opens a DeviceContext.
"""
from std.testing import TestSuite
from transformer.checks.transformer_options_check import run_checks


def test_transformer_options() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
