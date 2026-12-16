# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""`compute_quantiles_fast` against `compute_quantiles` on the same device (ensemble/checks/quantiles_fast_check.mojo).

Registered by lane w47-orphans (2026-12-12): the family file was a standalone main() that no plan ran (its own
`# native-check: gpu` line sits outside the scanned directories). Its main() is now `run_checks()` there; this file is
its one TestSuite entry. Device column only: the suite needs a GPU.

A fast build's check. The suite and the route it checks (ensemble/decisiontree/batched_levelalgo/quantiles_fast.mojo)
are fast-only files, so the suite is imported inside the fast branch below, the same condition under which the forest
fits call `compute_quantiles_fast`. An identical build of this driver compiles the other arm only and reads neither
file.
"""
from std.testing import TestSuite
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL


def test_quantiles_fast() raises:
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        print("quantiles_fast_check: a fast build's check; an identical build compiles no fast quantile route")
    else:
        from ensemble.checks.quantiles_fast_check import run_checks
        run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
