# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neural-blocks entry table's families, reached natively (lane
calltable-neural-blocks, 2026-11-11; core/neural_entry_table.mojo; the sixth,
SmallMLPTrainer's program, left with it on 2026-12-01).

Ordered preconditions first (they share the one process table): a caller
refuses before publication; then the CPU publications the three core host
images make at module init (`_mojolearn_neural_host`,
`_mojolearn_transformer_host`, `_mojolearn_mamba_host`), repeated as a second
module init repeats them; a mismatched tier or an invalid vendor key refuses.
The two Embedding images' cases (this file's units 7 to 9 until lane SPLIT,
2026-12-05) are tests/native/neural_entry_embedding.mojo: those images publish
from their PUBLISH modules (Python), and checks/ imports no bindings/ module.
Then one case per operation the neural block callers
make through each published entry, each checked against the entry's own
refusal text for an inadmissible descriptor (which proves the published
pointer is that image's dispatch and that the words reach it unchanged). No
Python participates.

The cases are independent units: on the host column they run across the
native host worker pool; on a device column one after another.
Run in a fresh process (the first check needs an unpublished table).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import entry_ref_same
from transformer.neural_entry_table import (
    NeuralEntryKey, neural_entry_call, neural_ref, NEURAL_TABLE_BLOCK_FORWARD, NEURAL_TABLE_BLOCK_TRAIN,
    NEURAL_TABLE_MAMBA_TRAIN, NEURAL_BLOCK_FORWARD_FRESH,
    NEURAL_BLOCK_SESSION_FORWARD_FRESH, NEURAL_BLOCK_BACKWARD, NEURAL_MAMBA1_BACKWARD,
    NEURAL_MAMBA2_BACKWARD, NEURAL_MAMBA3_BACKWARD,
)
from training.neural_entry_neural_host import publish_neural_block_neural_host
from transformer.host.neural_entry_host import publish_neural_transformer_host
from mamba.host.neural_entry_host import publish_neural_mamba_host

comptime NEURAL_ENTRY_CASES = 7


def _key() -> NeuralEntryKey:
    return NeuralEntryKey(Int(GLOBAL_NUMERIC_MODE), 0)


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def _expect_refusal[family: Int](operation: Int, addresses: List[Int], ints: List[Int],
    floats: List[Float64], text: String) raises:
    try:
        _ = neural_entry_call(neural_ref[family](_key()), operation, addresses, ints, floats)
    except problem:
        _refuses(problem, text)
        return
    raise Error("an inadmissible descriptor was accepted: " + text)


def precondition_unpublished() raises:
    var none = List[Int]()
    try:
        _ = neural_entry_call(neural_ref[NEURAL_TABLE_BLOCK_TRAIN](_key()), NEURAL_BLOCK_BACKWARD, none, none, List[Float64]())
    except problem:
        _refuses(problem, "provider is not published")
        return
    raise Error("an unpublished neural table did not refuse")


def ref_resolution() raises:
    """Lane entry-table-zero-alloc: each family resolves once into a ref that
    a connection owner reuses (the same pointer and layout word every time),
    and a mismatched key refuses at resolution, never at a call."""
    require(entry_ref_same(neural_ref[NEURAL_TABLE_BLOCK_TRAIN](_key()), neural_ref[NEURAL_TABLE_BLOCK_TRAIN](_key())),
            "neural block train: a second resolution returned another entry")
    require(entry_ref_same(neural_ref[NEURAL_TABLE_MAMBA_TRAIN](_key()), neural_ref[NEURAL_TABLE_MAMBA_TRAIN](_key())),
            "neural mamba train: a second resolution returned another entry")
    try:
        _ = neural_ref[NEURAL_TABLE_BLOCK_TRAIN](NeuralEntryKey(1 - Int(GLOBAL_NUMERIC_MODE), 0))
        raise Error("neural: a mismatched key did not refuse at resolution")
    except problem:
        require("did not refuse" not in String(problem), String(problem))


def preconditions_published() raises:
    ref_resolution()
    var none = List[Int]()
    try:
        _ = neural_entry_call(neural_ref[NEURAL_TABLE_MAMBA_TRAIN](NeuralEntryKey(Int(GLOBAL_NUMERIC_MODE), 2)),
            NEURAL_MAMBA1_BACKWARD, none, none, List[Float64]())
        raise Error("an unpublished vendor key did not refuse")
    except problem:
        _refuses(problem, "provider is not published")
    try:
        _ = neural_entry_call(neural_ref[NEURAL_TABLE_BLOCK_FORWARD](NeuralEntryKey(1 - Int(GLOBAL_NUMERIC_MODE), 0)),
            NEURAL_BLOCK_FORWARD_FRESH, none, none, List[Float64]())
        raise Error("a mismatched tier key did not refuse")
    except problem:
        require("did not refuse" not in String(problem), String(problem))
    try:
        _ = neural_entry_call(neural_ref[NEURAL_TABLE_BLOCK_FORWARD](NeuralEntryKey(Int(GLOBAL_NUMERIC_MODE), 4)),
            NEURAL_BLOCK_FORWARD_FRESH, none, none, List[Float64]())
        raise Error("an invalid vendor key did not refuse")
    except problem:
        _refuses(problem, "invalid tier/vendor key")


def run_case(unit: Int) raises:
    var none = List[Int]()
    var no_floats = List[Float64]()
    if unit == 0:
        # forward image (neural host), op 4: the fresh forward's arity admission
        _expect_refusal[NEURAL_TABLE_BLOCK_FORWARD](NEURAL_BLOCK_FORWARD_FRESH, none, none, no_floats,
            "CPU Transformer inference: invalid descriptor arity")
    elif unit == 1:
        # forward image (neural host): the CPU image serves no session forward
        _expect_refusal[NEURAL_TABLE_BLOCK_FORWARD](NEURAL_BLOCK_SESSION_FORWARD_FRESH, none, none, no_floats,
            "CPU Transformer inference: unavailable operation")
    elif unit == 2:
        # training image (transformer host), op 5: the backward's arity admission
        _expect_refusal[NEURAL_TABLE_BLOCK_TRAIN](NEURAL_BLOCK_BACKWARD, none, [1, 1, 1, 1, 1, 1, 1, 1], no_floats,
            "transformer backward: expected 21 addresses, or those and the block options' 22, got 0")
    elif unit == 3:
        # training image (transformer host), op 4: the fresh forward's arity admission
        _expect_refusal[NEURAL_TABLE_BLOCK_TRAIN](NEURAL_BLOCK_FORWARD_FRESH, none, none, no_floats,
            "transformer_forward_fresh: invalid descriptor arity")
    elif unit == 4:
        # Mamba training image, op 2 (Mamba1 backward)
        _expect_refusal[NEURAL_TABLE_MAMBA_TRAIN](NEURAL_MAMBA1_BACKWARD, none, [1, 1, 1], no_floats,
            "Mamba host backward: invalid descriptor arity")
    elif unit == 5:
        # Mamba training image, op 3 (Mamba2 backward): 21 null addresses
        # pass the arity admission (with the two dt_limit floats) and reach
        # the address admission
        var zeros = List[Int](length=21, fill=0)
        var limit: List[Float64] = [0.0, 1.0]
        _expect_refusal[NEURAL_TABLE_MAMBA_TRAIN](NEURAL_MAMBA2_BACKWARD, zeros, [1, 1, 1], limit,
            "Mamba host backward: null buffer address")
    elif unit == 6:
        # Mamba training image, op 4 (Mamba3 backward): floats are refused
        var limit: List[Float64] = [0.0, 1.0]
        _expect_refusal[NEURAL_TABLE_MAMBA_TRAIN](NEURAL_MAMBA3_BACKWARD, List[Int](length=21, fill=0),
            [1, 1, 1], limit, "Mamba host backward: invalid descriptor arity")
    else:
        raise Error("unknown neural entry case")


# Process-global order (the tables must read unpublished first): one test.
def test_unpublished_then_published_cases() raises:
    precondition_unpublished()
    # The publications the three core CPU images make at module init; a
    # second init publishes the same pointers.
    publish_neural_block_neural_host()
    publish_neural_transformer_host()
    publish_neural_mamba_host()
    publish_neural_block_neural_host()
    publish_neural_transformer_host()
    publish_neural_mamba_host()
    preconditions_published()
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
