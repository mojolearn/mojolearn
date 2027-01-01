# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Parity of the old Python block tests (audit parity-tests E, chunk 5, 2026-12-09) on the NN_BLOCK member
(mamba/nn_block_member.mojo), host column, called through its member entry as checks/native_tests/
nn_block_member_check_suite.mojo does: a Mamba1Block (d_model 8) made by NEW, its weights given by IMPORT.

Old tests carried here (bindings/mojolearn/tests at e8b04101e1^):
  test_neural_block_device_boundary.py::test_mamba_forward_rows_prefix_ragged_and_refusals and
  ::test_cpu_device_runs_the_host_kernels (the ragged `lengths=` part)
    0  ragged forward, lengths [6, 3, 1]: row i's first n words are the forward of x[i, :n] alone, bit for bit
       (identical), and every padding word is exactly +0.0
    1  rows alone: the forward of each batch row alone (B = 1) is that row of the batch forward (identical), and the forward of the batch's first 4 tokens is the first 4 tokens of the whole
       forward (causality; the old test's 7-token prefix of L 16)
  test_neural_repeat_calls.py::test_repeated_forward_keeps_each_output_and_the_input
    2  two forwards of the same x give the same bytes, the input is never written, a scaled input gives other bytes
  test_neural_coverage.py::test_mamba2_step_refuses_poisoned_arguments_by_name and the refusals of
  test_neural_block_device_boundary.py (the core's words, mamba/nn_block_member.mojo `_forward`, `_sequence`)
    3  step without a state, a step of L = 2, a lengths count that is not B, a length outside [1, L], lengths with a
       state: each refused in the member's words

The cases are independent (each makes and frees its own block; the member's store mints under its lock), so they
run across the host cores (`check_cases`). Weights and x are integer ramps (no random generator). Light: B 3, L 6.
Build with -D MOJOLEARN_COLUMN_CPU (the member names the host images' entries there).
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.native_tests.testsuite_cases import check_cases, require
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import EntryRef
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberRef, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_IMPORT, MEMBER_OP_EXPORT,
    MEMBER_OP_TRANSFORM, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS,
)
from core.member_dtypes import MEMBER_I64
from mamba.nn_block_member import (
    nn_block_member_v2, NNB_Q_FORWARD, NNB_Q_STEP, NNB_Q_ALLOCATE_STATE, NNB_BLOCK_MADE,
)

comptime _B = 3
comptime _L = 6
comptime _D = 8
comptime PARITY_NEURAL_CASES = 4


def _member() -> MemberRef:
    return MemberRef(EntryRef(nn_block_member_v2, 0), 0)


def _route() -> DeviceRoute:
    return DeviceRoute(DEVICE_CPU)


def _ramp(n: Int, salt: Int, offset: Float32) -> List[Float32]:
    var values = List[Float32](capacity=n)
    for k in range(n):  # small-loop(a light fixture's elements)
        values.append(Float32((k * 37 + salt * 11) % 17 - 8) / 256.0 + offset)
    return values^


def _new_block() raises -> Int:
    """NEW a Mamba1Block (word 0 = kind 0), then IMPORT its ten weights in state_dict order (d_inner 16, dt_rank 1)."""
    var words: List[Float64] = [0.0]
    var made = MemberCall(_route())
    made.params = Int(words.unsafe_ptr())
    made.param_count = 1
    _ = member_call(_member(), MEMBER_OP_NEW, made)
    _ = len(words)
    var block = made.state
    var counts: List[Int] = [_D, 32 * _D, 16 * 4, 16, 33 * 16, 16, 16, 16 * 16, 16, _D * 16]
    var weights = List[List[Float32]]()
    for i in range(10):  # small-loop(the block's tensors)
        weights.append(_ramp(counts[i], i, Float32(1.0) if i == 0 else Float32(0.0)))
    for i in range(10):  # small-loop(the block's tensors)
        var call = MemberCall(_route(), block)
        call.block = MEMBER_BLOCK_FAMILY + i
        call.x = MemberMatrix(Int(weights[i].unsafe_ptr()), 1, counts[i])
        call.flags = MEMBER_IMPORT_DONE if i == 9 else 0
        _ = member_call(_member(), MEMBER_OP_IMPORT, call)
    _ = len(weights)
    return block


def _free(state: Int) raises:
    var call = MemberCall(_route(), state)
    _ = member_call(_member(), MEMBER_OP_FREE, call)


def _query(state: Int, query: Int, options: List[Float64], x: List[Float32], b: Int, l: Int) raises -> List[Float32]:
    """One method call (op TRANSFORM, the query, the option words) on x as (b, l, d_model); y as (b, l, d_model)."""
    var y = List[Float32](length=b * l * _D, fill=Float32(-7.0))
    var call = MemberCall(_route(), state)
    call.flags = MEMBER_FAMILY_QUERY | (MEMBER_FIT_OPTIONS if len(options) > 0 else 0)
    call.block = query
    call.params = Int(options.unsafe_ptr()) if len(options) > 0 else 0
    call.param_count = len(options)
    if len(x) > 0:
        call.x = MemberMatrix(Int(x.unsafe_ptr()), b, l * _D)
        call.x.steps = l
        call.dst = MemberMatrix(Int(y.unsafe_ptr()), b, l * _D)
    _ = member_call(_member(), MEMBER_OP_TRANSFORM, call)
    _ = len(options)  # read through the address above
    _ = len(x)
    return y^


def _made(state: Int) raises -> Int:
    """The member word of a state output (export block NNB_MADE: [kind, word])."""
    var call = MemberCall(_route(), state)
    call.block = MEMBER_BLOCK_FAMILY + NNB_BLOCK_MADE
    _ = member_call(_member(), MEMBER_OP_EXPORT, call)
    require(call.dst.dtype == MEMBER_I64 and call.dst.cols == 2, "NNB_MADE is two int64 words")
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[1])


def _held(word: Int) -> List[Float64]:
    """A state argument's option words: given, its member word split32, its C handle split32 (none here)."""
    return [1.0, Float64(word & 0xFFFFFFFF), Float64(word >> 32), 0.0, 0.0]


def _lengths(sizes: List[Int]) -> List[Float64]:
    """forward's option words with no state and `lengths` given: [0] .. [4] no state, [5] given, [6] count, [7 ..]."""
    var words: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, Float64(len(sizes))]
    for s in sizes:  # small-loop(one length per batch row)
        words.append(Float64(s))
    return words^


def _rows(x: List[Float32], b0: Int, b1: Int, t1: Int) -> List[Float32]:
    """x[b0:b1, :t1] of a (B, L, d) buffer, contiguous."""
    var part = List[Float32](capacity=(b1 - b0) * t1 * _D)
    for r in range(b0, b1):  # small-loop(the batch rows)
        for k in range(r * _L * _D, (r * _L + t1) * _D):  # small-loop(a row's tokens)
            part.append(x[k])
    return part^


def _same(a: List[Float32], a0: Int, b: List[Float32], b0: Int, n: Int) -> Bool:
    for k in range(n):  # small-loop(a light row's words)
        if bitcast[DType.uint32](a[a0 + k]) != bitcast[DType.uint32](b[b0 + k]):
            return False
    return True


def _refused(block: Int, query: Int, options: List[Float64], x: List[Float32], b: Int, l: Int,
             needle: String) raises:
    var text = String("")
    try:
        _ = _query(block, query, options, x, b, l)
    except problem:
        text = String(problem)
    require(text.byte_length() > 0, "not refused (want the words '" + needle + "')")
    require(text.find(needle) >= 0,"refused in other words: " + text + " (want '" + needle + "')")


def _case(which: Int) raises:
    var block = _new_block()
    var x = _ramp(_B * _L * _D, 5, Float32(0.0))
    try:
        if which == 0:
            var sizes: List[Int] = [6, 3, 1]
            var y = _query(block, NNB_Q_FORWARD, _lengths(sizes), x, _B, _L)
            for r in range(_B):  # small-loop(the batch rows)
                var n = sizes[r]
                var alone = _query(block, NNB_Q_FORWARD, List[Float64](), _rows(x, r, r + 1, n), 1, n)
                comptime if GLOBAL_NUMERIC_MODE == 1:
                    require(_same(y, r * _L * _D, alone, 0, n * _D), "ragged row " + String(r) + " (length "
                            + String(n) + ") differs from the row alone")
                for k in range((r * _L + n) * _D, (r + 1) * _L * _D):  # small-loop(the row's padding words)
                    require(bitcast[DType.uint32](y[k]) == 0, "ragged padding word " + String(k) + " is "
                            + String(y[k]) + ", want exactly +0.0")
        elif which == 1:
            var y = _query(block, NNB_Q_FORWARD, List[Float64](), x, _B, _L)
            for r in range(_B):  # small-loop(the batch rows)
                var alone = _query(block, NNB_Q_FORWARD, List[Float64](), _rows(x, r, r + 1, _L), 1, _L)
                comptime if GLOBAL_NUMERIC_MODE == 1:
                    require(_same(y, r * _L * _D, alone, 0, _L * _D), "row " + String(r) + " alone differs")
            var head = _query(block, NNB_Q_FORWARD, List[Float64](), _rows(x, 0, _B, 4), _B, 4)
            for r in range(_B):  # small-loop(the batch rows)
                comptime if GLOBAL_NUMERIC_MODE == 1:
                    require(_same(y, r * _L * _D, head, r * 4 * _D, 4 * _D), "the 4-token prefix of row " + String(r)
                            + " differs from the whole forward's first 4 tokens")
        elif which == 2:
            var before = x.copy()
            var first = _query(block, NNB_Q_FORWARD, List[Float64](), x, _B, _L)
            var second = _query(block, NNB_Q_FORWARD, List[Float64](), x, _B, _L)
            require(_same(first, 0, second, 0, _B * _L * _D), "a repeated forward gave other bytes")
            require(_same(x, 0, before, 0, _B * _L * _D), "the forward wrote its input")
            var half = List[Float32](capacity=len(x))
            for v in x:  # small-loop(a light fixture's elements)
                half.append(v * 0.5)
            var third = _query(block, NNB_Q_FORWARD, List[Float64](), half, _B, _L)
            require(not _same(first, 0, third, 0, _B * _L * _D), "a scaled input gave the first call's bytes")
            require(_same(first, 0, second, 0, _B * _L * _D), "a later call overwrote an earlier output")
        else:
            var token = _rows(x, 0, _B, 1)
            _refused(block, NNB_Q_STEP, List[Float64](), token, _B, 1, "state is required for step")
            _ = _query(block, NNB_Q_ALLOCATE_STATE, [Float64(_B)], List[Float32](), 0, 0)
            var state = _made(block)
            try:
                _refused(block, NNB_Q_STEP, _held(state), _rows(x, 0, _B, 2), _B, 2,
                         "a decode step takes exactly one token per row, got L = 2")
                var held_lengths = _held(state)
                held_lengths.append(1.0)
                held_lengths.append(Float64(_B))
                for _ in range(_B):  # small-loop(one length per batch row)
                    held_lengths.append(Float64(_L))
                _refused(block, NNB_Q_FORWARD, held_lengths, x, _B, _L, "cannot carry a state")
            finally:
                _free(state)
            var two: List[Int] = [6, 3]
            _refused(block, NNB_Q_FORWARD, _lengths(two), x, _B, _L, "one length is required per batch row")
            var wide: List[Int] = [7, 3, 1]
            _refused(block, NNB_Q_FORWARD, _lengths(wide), x, _B, _L, "lengths must be in [1, L]")
            var empty: List[Int] = [6, 0, 1]
            _refused(block, NNB_Q_FORWARD, _lengths(empty), x, _B, _L, "lengths must be in [1, L]")
    finally:
        _free(block)
    _ = len(x)


def test_parity_neural_blocks() raises:
    check_cases("parity_neural", PARITY_NEURAL_CASES, _case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
