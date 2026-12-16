# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The fused attention path against the eager stage kernels, bit for bit (transformer/checks/transformer_fused_check
.mojo), and the attention-v1 memory profile routing gate (transformer/checks/attention_v1_memory_profile_check.mojo).

Registered by lane w47-orphans (2026-12-12): both family files were standalone main()s that no plan, pixi task,
workflow or tools script ran. Their main()s are now `run_checks()` there; this file is their TestSuite entry. Device
column only: both read the GPU column's attention kernels.
"""
from std.testing import TestSuite
from transformer.checks.transformer_fused_check import run_checks as run_fused_checks
from transformer.checks.attention_v1_memory_profile_check import run_checks as run_memory_profile_checks


def test_fused_attention_vs_eager() raises:
    run_fused_checks()


def test_attention_v1_memory_profile() raises:
    run_memory_profile_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
