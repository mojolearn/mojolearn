# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`umap/checks/text_slices_check.mojo`: UMAP(target_metric='string') whose edit distances take several device launches, word
for word the CPU column's."""
from std.testing import TestSuite
from umap.checks.text_slices_check import run_checks


def test_texts_over_several_launches() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
