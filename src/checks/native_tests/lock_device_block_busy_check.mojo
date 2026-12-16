# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BUSY LOCK of the Transformer block sessions, enforced (lane lock-fix2, 2026-12-10;
transformer/native_block_dispatch.mojo BLOCK_BUSY). Before, RESERVE (op 0) was an unlocked test-and-set "with the
caller's GIL / lock held"; the nn_block kinds are MEMBER_GIL_FREE, so two threads naming one session could both
reserve it. Here 8 units run across the host cores at once (`check_cases` -> host_parallelize), every unit RESERVEs
the SAME session once: exactly one is let in, every other is refused in words ("transformer: session is busy or
closed"). Then a CLOSE racing RESERVEs on a fresh session: either the close wins (every reserve after it is refused)
or a reserve wins (the close is refused and the session stays open); never both. No numerical body runs: creation,
reservation and the refusals perform no device work (as checks/native_tests/transformer_block_session.mojo).

Run risk (nothing here was compiled or run): `check_cases`' closure captures by `imm` as lock_device_threads.mojo does.
"""
from std.atomic import Atomic, Ordering
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.entry_table import EntryRef, entry_ref_call
from transformer.neural_entry_table import (
    NeuralEntryKey,
    neural_entry_vendor,
    neural_ref,
    NEURAL_TABLE_BLOCK_FORWARD,
    NEURAL_BLOCK_RESERVE,
    NEURAL_BLOCK_RELEASE,
    NEURAL_BLOCK_SESSION_CLOSE,
    NEURAL_BLOCK_SESSION_CREATE,
)
from transformer.neural_entry_device import publish_neural_transformer_device
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require

comptime _UNITS = 8
comptime _BUSY_TEXT = "transformer: session is busy or closed"


def _entry() raises -> EntryRef:
    var vendor = neural_entry_vendor(String(COMPILED_VENDOR))
    require(vendor > 0, "the block busy check runs on a GPU column")
    return neural_ref[NEURAL_TABLE_BLOCK_FORWARD](NeuralEntryKey(Int(GLOBAL_NUMERIC_MODE), vendor))


def _call(op: Int, handle: Int) raises -> Int:
    var words: List[Int] = [handle]
    return entry_ref_call(_entry(), op, List[Int](), words, List[Float64]())


def _create() raises -> Int:
    var handle = entry_ref_call(_entry(), NEURAL_BLOCK_SESSION_CREATE, List[Int](), List[Int](), List[Float64]())
    require(handle > 0, "create returned no handle")
    return handle


def test_reserve_once_across_threads() raises:
    publish_neural_transformer_device()
    var h = _create()
    var won = List[Int64](length=1, fill=Int64(0))
    var won_at = Int(won.unsafe_ptr())

    def body(unit: Int) raises {imm h, imm won_at}:
        try:
            _ = _call(NEURAL_BLOCK_RESERVE, h)
            _ = Atomic[Int64].fetch_add(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=won_at), Int64(1))
        except problem:
            if _BUSY_TEXT not in String(problem):
                raise Error("unit " + String(unit) + ": unexpected refusal: " + String(problem))

    check_cases(String("block session reserve"), _UNITS, body)
    var winners = Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=won_at))
    require(winners == 1, "exactly one of " + String(_UNITS) + " concurrent reserves is let in, got " + String(winners))
    _ = _call(NEURAL_BLOCK_RELEASE, h)
    _ = _call(NEURAL_BLOCK_SESSION_CLOSE, h)
    _ = won^


def test_close_races_reserve() raises:
    publish_neural_transformer_device()
    var h = _create()
    # word 0: reserves let in; word 1: closes that succeeded
    var counts = List[Int64](length=2, fill=Int64(0))
    var counts_at = Int(counts.unsafe_ptr())

    def body(unit: Int) raises {imm h, imm counts_at}:
        var op = NEURAL_BLOCK_SESSION_CLOSE if unit == 0 else NEURAL_BLOCK_RESERVE
        try:
            _ = _call(op, h)
            var at = counts_at + (8 if unit == 0 else 0)
            _ = Atomic[Int64].fetch_add(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at), Int64(1))
        except problem:
            # a refused reserve or close, or a reserve after the close released the handle: refused in words
            var text = String(problem)
            if _BUSY_TEXT not in text and "state is not fitted or was released" not in text:
                raise Error("unit " + String(unit) + ": unexpected refusal: " + text)

    check_cases(String("block session close against reserve"), _UNITS, body)
    var reserves = Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=counts_at))
    var closes = Atomic.load[ordering=Ordering.ACQUIRE](MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=counts_at + 8))
    require(reserves <= 1, "at most one reserve is let in, got " + String(reserves))
    require(reserves + closes == 1, "a close and a reserve never both succeed (reserves " + String(reserves)
            + ", closes " + String(closes) + ")")
    if reserves == 1:
        _ = _call(NEURAL_BLOCK_RELEASE, h)
        _ = _call(NEURAL_BLOCK_SESSION_CLOSE, h)
    _ = counts^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
