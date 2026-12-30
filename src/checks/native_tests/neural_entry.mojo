# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's block entries refuse an inadmissible descriptor in their own words.

One case per operation the neural block callers make through each entry (the
Transformer block's, the fixed15_v1 layer's, the Mamba block's), each checked
against the entry's refusal text, which proves the entry reached is that
dispatch and that the words arrive unchanged. No case computes: the numbers are
checked by transformer_host_block.mojo, oracle_blocks.mojo and the verify tests.

The cases are independent units: on the host column they run across the
native host worker pool; on a device column one after another.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN
from core.entry_table import EntryRef, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorCall
from transformer.neural_entry_table import (
    NEURAL_BLOCK_FORWARD_FRESH, NEURAL_BLOCK_SESSION_FORWARD_FRESH, NEURAL_BLOCK_BACKWARD, NEURAL_MAMBA1_BACKWARD,
    NEURAL_MAMBA2_BACKWARD, NEURAL_MAMBA3_BACKWARD,
)
from training.neural_host_dispatch import neural_host_dispatch
from transformer.host.native_block_dispatch import transformer_host_block_v1
from mamba.host.native_block_dispatch import mamba_host_block_v1

comptime NEURAL_ENTRY_CASES = 7


def _expect_refusal(entry: NativeDescriptorCall, operation: Int, addresses: List[Int], ints: List[Int],
    floats: List[Float64], text: String) raises:
    try:
        _ = entry_ref_call(EntryRef(entry, 0), operation, addresses, ints, floats)
    except problem:
        require(text in String(problem), "unexpected refusal: " + String(problem))
        return
    raise Error("an inadmissible descriptor was accepted: " + text)


def run_case(unit: Int) raises:
    var none = List[Int]()
    var no_floats = List[Float64]()
    if unit == 0:
        # the fixed15_v1 layer entry serves no fp32_v1 forward (op 4 is the block entry's)
        _expect_refusal(neural_host_dispatch[2], NEURAL_BLOCK_FORWARD_FRESH, none, none, no_floats,
            "CPU Transformer inference: unavailable operation")
    elif unit == 1:
        # the CPU column serves no session forward
        _expect_refusal(transformer_host_block_v1, NEURAL_BLOCK_SESSION_FORWARD_FRESH, none, none, no_floats,
            "Transformer host training provider: unavailable operation")
    elif unit == 2:
        # the Transformer block, op 5: the backward's arity admission
        _expect_refusal(transformer_host_block_v1, NEURAL_BLOCK_BACKWARD, none, [1, 1, 1, 1, 1, 1, 1, 1], no_floats,
            "transformer backward: expected 21 addresses, or those and the block options' 22, got 0")
    elif unit == 3:
        # the Transformer block, op 4: the fresh forward's arity admission
        _expect_refusal(transformer_host_block_v1, NEURAL_BLOCK_FORWARD_FRESH, none, none, no_floats,
            "transformer_forward_fresh: invalid descriptor arity")
    elif unit == 4:
        # the Mamba block, op 2 (Mamba1 backward)
        _expect_refusal(mamba_host_block_v1, NEURAL_MAMBA1_BACKWARD, none, [1, 1, 1], no_floats,
            "Mamba host backward: invalid descriptor arity")
    elif unit == 5:
        # the Mamba block, op 3 (Mamba2 backward): 21 null addresses pass the arity admission (with the two dt_limit
        # floats) and reach the address admission
        var zeros = List[Int](length=21, fill=0)
        var limit: List[Float64] = [0.0, 1.0]
        _expect_refusal(mamba_host_block_v1, NEURAL_MAMBA2_BACKWARD, zeros, [1, 1, 1], limit,
            "Mamba host backward: null buffer address")
    elif unit == 6:
        # the Mamba block, op 4 (Mamba3 backward): floats are refused
        var limit: List[Float64] = [0.0, 1.0]
        _expect_refusal(mamba_host_block_v1, NEURAL_MAMBA3_BACKWARD, List[Int](length=21, fill=0),
            [1, 1, 1], limit, "Mamba host backward: invalid descriptor arity")
    else:
        raise Error("unknown neural entry case")


def test_block_entry_refusals() raises:
    comptime if TARGET_COLUMN == COLUMN_CPU:
        check_cases("neural_entry", NEURAL_ENTRY_CASES, run_case)
    else:
        var failed = String("")
        for unit in range(NEURAL_ENTRY_CASES):  # driver-loop: device cases share one device context
            try:
                run_case(unit)
            except problem:
                failed += "\n      neural_entry row " + String(unit) + ": " + String(problem)
        if failed.byte_length() > 0:
            raise Error("neural_entry: device cases failed" + failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
