# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Transformer block session as a registry handle, reached natively on a
GPU column.

One case per session rule of the block entry
(transformer/native_block_dispatch.mojo `transformer_block_v1`): CREATE returns
distinct handles; RESERVE/RELEASE keep the busy protocol and a busy session
refuses CLOSE and a second RESERVE; an unreserved session refuses execution;
CLOSE releases the handle and every later use refuses with the registry's text;
create with arguments and a null handle word refuse. No numerical body runs:
creation, reservation and the refusals perform no device work.
"""
from core.entry_table import EntryRef, entry_ref_call
from transformer.neural_entry_table import (
    NEURAL_BLOCK_RESERVE,
    NEURAL_BLOCK_RELEASE,
    NEURAL_BLOCK_SESSION_FORWARD,
    NEURAL_BLOCK_SESSION_CLOSE,
    NEURAL_BLOCK_SESSION_CREATE,
)
from transformer.transformer_block_session import transformer_block_session_of
from transformer.native_block_dispatch import transformer_block_v1
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


# ---- The device column (was transformer_block_session_gpu_suite.mojo) ----
comptime BLOCK_SESSION_CASES = 6


def _call(op: Int, a: List[Int], words: List[Int]) raises -> Int:
    return entry_ref_call(EntryRef(transformer_block_v1, 0), op, a, words, List[Float64]())


def _expect(op: Int, a: List[Int], words: List[Int], text: String) raises:
    try:
        _ = _call(op, a, words)
    except problem:
        require(text in String(problem), "unexpected refusal: " + String(problem))
        return
    raise Error("block session operation " + String(op) + " did not refuse")


def _create() raises -> Int:
    var handle = _call(NEURAL_BLOCK_SESSION_CREATE, List[Int](), List[Int]())
    require(handle > 0 and transformer_block_session_of(handle).generation >= 1, "create returned no handle")
    return handle


def run_case(unit: Int) raises:
    var none = List[Int]()
    if unit == 0:
        # CREATE: distinct handles; CLOSE releases both.
        var first = _create()
        var second = _create()
        require(first != second, "two creates returned one handle")
        _ = _call(NEURAL_BLOCK_SESSION_CLOSE, none, [first])
        _ = _call(NEURAL_BLOCK_SESSION_CLOSE, none, [second])
    elif unit == 1:
        # A reserved (busy) session refuses CLOSE and keeps its handle.
        var h = _create()
        _ = _call(NEURAL_BLOCK_RESERVE, none, [h])
        _expect(NEURAL_BLOCK_SESSION_CLOSE, none, [h], "transformer: session is busy or closed")
        _ = _call(NEURAL_BLOCK_RELEASE, none, [h])
        _ = _call(NEURAL_BLOCK_SESSION_CLOSE, none, [h])
    elif unit == 2:
        # A second RESERVE of a busy session refuses.
        var h = _create()
        _ = _call(NEURAL_BLOCK_RESERVE, none, [h])
        _expect(NEURAL_BLOCK_RESERVE, none, [h], "transformer: session is busy or closed")
        _ = _call(NEURAL_BLOCK_RELEASE, none, [h])
        _ = _call(NEURAL_BLOCK_SESSION_CLOSE, none, [h])
    elif unit == 3:
        # An unreserved session refuses execution before any numerical body.
        var h = _create()
        _expect(NEURAL_BLOCK_SESSION_FORWARD, none, [h], "execution requires a reserved open session")
        _ = _call(NEURAL_BLOCK_SESSION_CLOSE, none, [h])
    elif unit == 4:
        # CLOSE releases the handle: every later use refuses.
        var h = _create()
        _ = _call(NEURAL_BLOCK_SESSION_CLOSE, none, [h])
        _expect(NEURAL_BLOCK_RESERVE, none, [h], "state is not fitted or was released")
        _expect(NEURAL_BLOCK_SESSION_CLOSE, none, [h], "state is not fitted or was released")
    elif unit == 5:
        # Malformed requests refuse: create with more than the one optional
        # device word, create with an address, create on a negative device, a
        # null handle word. (One word is the session's device since 526b9d61f4,
        # lane P1c2: the retired layer-placed causal LM class's layer owners; it is admitted.)
        _expect(NEURAL_BLOCK_SESSION_CREATE, none, [0, 0], "create takes no arguments")
        _expect(NEURAL_BLOCK_SESSION_CREATE, [1], none, "create takes no arguments")
        _expect(NEURAL_BLOCK_SESSION_CREATE, none, [-1], "device must be a nonnegative index")
        _expect(NEURAL_BLOCK_RESERVE, none, [0], "null session")
    else:
        raise Error("unknown block session case")


def test_cases() raises:
    var failed = String("")
    var count = 0
    for unit in range(BLOCK_SESSION_CASES):  # driver-loop: cases share the image's registry, one after another
        try:
            run_case(unit)
        except error:
            count += 1
            failed += "\n      transformer_block_session row " + String(unit) + ": " + String(error)
    if count > 0:
        raise Error("transformer_block_session: " + String(count) + " of " + String(BLOCK_SESSION_CASES) + " cases failed" + failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
