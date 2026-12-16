# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The coordinate-descent driver's Lasso fit on the planted fixture and the oracle's verdict (solver/cd_main.mojo; every
MOJOLEARN_CD_* setting is optional with its default, so the default fixture is the check).

Registered by lane w50-core (2026-12-12; wave50-cross.md T2, w48-finish open doubt 1): the driver was a main() that
only the pixi task cd-main ran and no plan did. Its main() is now `run_checks()` there; this file is its one TestSuite
entry. Device column: it opens a DeviceContext.
"""
from std.testing import TestSuite
from solver.cd_main import run_checks


def test_cd_main() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
