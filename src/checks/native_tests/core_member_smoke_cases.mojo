# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The core member smoke's cases (core/tests/member_smoke_suite.mojo): StandardScaler and KMeans through their member
entries on the host column against oracles computed by hand, then the schema reader's cases, its ABI 9 cases, the
core's sparse admission and the presented labels (each suite's run_checks()).

Registered by lane w48-finish (2026-12-12): these ran only in core/tests/core_member_smoke.mojo's main(), which no
plan runs (tools/ops/core_only_build.sh runs it in full only by hand; the merge checks stage it without a compile; the
release fault arms use it as a driver). One test per case. Host column: the cases route to DEVICE_CPU.
"""
from std.testing import TestSuite
from core.tests.member_smoke_suite import scaler_case, kmeans_case
from core.tests.schema_reader_suite import run_checks as schema_reader_checks
from core.tests.schema_reader3_suite import run_checks as schema_reader3_checks
from core.tests.sparse_admit_suite import run_checks as sparse_admit_checks
from core.tests.labels_out_suite import run_checks as labels_out_checks


def test_scaler_member() raises:
    scaler_case()


def test_kmeans_member() raises:
    kmeans_case()


def test_schema_reader() raises:
    schema_reader_checks()


def test_schema_reader_abi9() raises:
    schema_reader3_checks()


def test_sparse_admission() raises:
    sparse_admit_checks()


def test_labels_out() raises:
    labels_out_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
