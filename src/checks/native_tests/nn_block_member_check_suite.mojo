# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The NN_BLOCK member (mamba/nn_block_member.mojo, lane NN3, 2026-12-07) on the host column, called directly through
its member entry: a Mamba1Block (d_model 8) made by NEW, its weights given by IMPORT (the model-file path; no array
block needed), a zero state by allocate_state, then

  1. forward(x) with no state (the fresh route),
  2. forward(x[:, :4], state) and two steps on the same state (the carried route),
  3. decode(x) on a decode session of a second zero state (the session's step words, B = 2: the row-copy branch),

and, on an identical build, the three outputs equal bit for bit: the docstring's "decoding token by token gives the
same bits as prefilling the whole sequence" (bindings/mojolearn/_mamba_impl.py:508-511) and "decode(x) is byte for
byte what N calls to step give" (:622-626). The weights and x are integer ramps (no random generator). A fast build
checks only that every output is finite. Light: B 2, L 6, d_model 8 (milliseconds).

THE FAULT ARM: mamba/sabotage/nn3_decode_row_shift.patch moves the session's per-token row copy one token on
(`_session_decode`); decode(x) then differs from the prefill and this check fails (tools/identity_lanes/
native_faults.checks). Build with -D MOJOLEARN_COLUMN_CPU (the member names the host images' entries there).
"""
from std.math import isfinite
from std.testing import assert_true
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.device_route import DeviceRoute, DEVICE_CPU
from core.entry_table import EntryRef
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberRef, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_IMPORT, MEMBER_OP_EXPORT,
    MEMBER_OP_TRANSFORM, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS,
)
from core.member_dtypes import MEMBER_I64
from mamba.nn_block_member import (
    nn_block_member_v2, NNB_Q_FORWARD, NNB_Q_STEP, NNB_Q_ALLOCATE_STATE, NNB_Q_DECODE_SESSION, NNB_S_DECODE,
    NNB_S_CLOSE, NNB_BLOCK_MADE,
)

comptime _B = 2
comptime _L = 6
comptime _D = 8


def _member() -> MemberRef:
    return MemberRef(EntryRef(nn_block_member_v2, 0), 0)


def _route() -> DeviceRoute:
    return DeviceRoute(DEVICE_CPU)


def _ramp(n: Int, salt: Int, offset: Float32) -> List[Float32]:
    var values = List[Float32](capacity=n)
    for k in range(n):  # small-loop(a light fixture's elements)
        values.append(Float32((k * 37 + salt * 11) % 17 - 8) / 256.0 + offset)
    return values^


def _query(state: Int, query: Int, var options: List[Float64], x: Int, l: Int, dst: Int) raises -> Int:
    """One method call (op TRANSFORM, the query, the option words), x and y as (B, l, d_model)."""
    var call = MemberCall(_route(), state)
    call.flags = MEMBER_FAMILY_QUERY | (MEMBER_FIT_OPTIONS if len(options) > 0 else 0)
    call.block = query
    call.params = Int(options.unsafe_ptr()) if len(options) > 0 else 0
    call.param_count = len(options)
    if x != 0:
        call.x = MemberMatrix(x, _B, l * _D)
        call.x.steps = l
    if dst != 0:
        call.dst = MemberMatrix(dst, _B, l * _D)
    var word = member_call(_member(), MEMBER_OP_TRANSFORM, call)
    _ = len(options)  # read through the address above
    return word


def _made(state: Int) raises -> Int:
    """The member word of a state output (export block NNB_MADE: [kind, word])."""
    var call = MemberCall(_route(), state)
    call.block = MEMBER_BLOCK_FAMILY + NNB_BLOCK_MADE
    _ = member_call(_member(), MEMBER_OP_EXPORT, call)
    assert_true(call.dst.dtype == MEMBER_I64 and call.dst.cols == 2, "NNB_MADE is two int64 words")
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[1])


def _held(word: Int) -> List[Float64]:
    """A state argument's option words: given, its member word split32, its C handle split32 (none here)."""
    return [1.0, Float64(word & 0xFFFFFFFF), Float64(word >> 32), 0.0, 0.0]


def _free(state: Int) raises:
    var call = MemberCall(_route(), state)
    _ = member_call(_member(), MEMBER_OP_FREE, call)


def _row_slice(x: List[Float32], t0: Int, t1: Int) -> List[Float32]:
    var part = List[Float32](capacity=_B * (t1 - t0) * _D)
    for r in range(_B):  # small-loop(the batch rows)
        for k in range((r * _L + t0) * _D, (r * _L + t1) * _D):  # small-loop(a row's tokens)
            part.append(x[k])
    return part^


def run_checks() raises:
    # NEW: a Mamba1Block (word 0 = kind 0)
    var words: List[Float64] = [0.0]
    var made = MemberCall(_route())
    made.params = Int(words.unsafe_ptr())
    made.param_count = 1
    _ = member_call(_member(), MEMBER_OP_NEW, made)
    _ = len(words)
    var block = made.state
    # IMPORT: the ten weights in state_dict order (d_inner 16, dt_rank 1), the norm near one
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
    var x = _ramp(_B * _L * _D, 5, Float32(0.0))
    # 1. the fresh forward
    var fresh = List[Float32](length=_B * _L * _D, fill=Float32(0.0))
    _ = _query(block, NNB_Q_FORWARD, List[Float64](), Int(x.unsafe_ptr()), _L, Int(fresh.unsafe_ptr()))
    # 2. the carried state: forward of the first four tokens, then two steps
    _ = _query(block, NNB_Q_ALLOCATE_STATE, [Float64(_B)], 0, 0, 0)
    var state = _made(block)
    var carried = List[Float32](length=_B * _L * _D, fill=Float32(0.0))
    var head = _row_slice(x, 0, 4)
    var head_y = List[Float32](length=_B * 4 * _D, fill=Float32(0.0))
    _ = _query(block, NNB_Q_FORWARD, _held(state), Int(head.unsafe_ptr()), 4, Int(head_y.unsafe_ptr()))
    # lane native-fix (2026-12-08): the inputs named after the member reads them by address (`head` and `token`
    # were freed at `Int(...unsafe_ptr())`, their last named use: the carried route read freed words, so it
    # differed from the prefill at 0 at de88929710)
    _ = len(head)
    for r in range(_B):  # small-loop(the batch rows)
        for k in range(4 * _D):  # small-loop(a row's first tokens)
            carried[(r * _L) * _D + k] = head_y[r * 4 * _D + k]
    for t in range(4, _L):  # small-loop(the two steps)
        var token = _row_slice(x, t, t + 1)
        var token_y = List[Float32](length=_B * _D, fill=Float32(0.0))
        _ = _query(block, NNB_Q_STEP, _held(state), Int(token.unsafe_ptr()), 1, Int(token_y.unsafe_ptr()))
        _ = len(token)
        for r in range(_B):  # small-loop(the batch rows)
            for k in range(_D):  # small-loop(a token's features)
                carried[(r * _L + t) * _D + k] = token_y[r * _D + k]
    # 3. a decode session on a second zero state
    _ = _query(block, NNB_Q_ALLOCATE_STATE, [Float64(_B)], 0, 0, 0)
    var state2 = _made(block)
    _ = _query(block, NNB_Q_DECODE_SESSION, _held(state2), 0, 0, 0)
    var session = _made(block)
    var decoded = List[Float32](length=_B * _L * _D, fill=Float32(0.0))
    _ = _query(session, NNB_S_DECODE, List[Float64](), Int(x.unsafe_ptr()), _L, Int(decoded.unsafe_ptr()))
    _ = _query(session, NNB_S_CLOSE, List[Float64](), 0, 0, 0)
    for k in range(_B * _L * _D):  # small-loop(the light fixture's outputs)
        assert_true(isfinite(fresh[k]) and isfinite(carried[k]) and isfinite(decoded[k]),
                    "NN_BLOCK member: a non-finite output at " + String(k))
        comptime if GLOBAL_NUMERIC_MODE == 1:
            assert_true(fresh[k] == carried[k], "NN_BLOCK member: forward + steps differ from the prefill at "
                        + String(k) + " (identical: the same bits)")
            assert_true(fresh[k] == decoded[k], "NN_BLOCK member: a session's decode differs from the prefill at "
                        + String(k) + " (identical: the same bits)")
    _ = len(x)
    _free(session)
    _free(state2)
    _free(state)
    _free(block)
