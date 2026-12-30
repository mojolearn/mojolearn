# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CausalLM session entries on a GPU column.

One case per session operation (CREATE, OPEN, OPEN15, EXPORT, LOAD,
CLOSE of the layer decode session; CREATE, OPEN, OPEN15, FORWARD, CLOSE
of the model session, and the retired operation 9 refused as unknown;
PROGRAM_READ and PROGRAM_RELEASE) and the Mamba entry's program-only
refusal. Each case proves the entry's session dispatch on a registry handle: a
returned handle, the dispatch's own refusal text for a closed or malformed
session, and the registry's refusal of a released handle. The numerical
session bodies are the hand-tuned kernels the public generation tests cover;
these cases add no numerics.

Device cases share one device context and run one after another.
"""
from std.testing import TestSuite
from transformer.causal_lm_entry_table_sessions import (
    causal_session_handle_of,
    CAUSAL_SESSION_DECODE_CREATE,
    CAUSAL_SESSION_DECODE_OPEN,
    CAUSAL_SESSION_DECODE_OPEN15,
    CAUSAL_SESSION_DECODE_EXPORT,
    CAUSAL_SESSION_DECODE_LOAD,
    CAUSAL_SESSION_DECODE_CLOSE,
    CAUSAL_SESSION_LM_CREATE,
    CAUSAL_SESSION_LM_OPEN,
    CAUSAL_SESSION_LM_OPEN15,
    CAUSAL_SESSION_LM_FORWARD,
    CAUSAL_SESSION_LM_CLOSE,
    CAUSAL_SESSION_PROGRAM_READ,
    CAUSAL_SESSION_PROGRAM_RELEASE,
)
from core.entry_table import EntryRef, entry_ref_call
from transformer.causal_session_entry import causal_sessions_transformer_v1
from mamba.causal_session_entry import causal_sessions_mamba_v1
from checks.native_tests.testsuite_cases import require


# ---- The device column (was causal_lm_session_gpu_suite.mojo) ----
comptime CAUSAL_SESSION_CASES = 15


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def _mamba(op: Int, a: List[Int], words: List[Int], f: List[Float64]) raises -> Int:
    return entry_ref_call(EntryRef(causal_sessions_mamba_v1, 0), op, a, words, f)


def _t(op: Int, a: List[Int], words: List[Int], f: List[Float64]) raises -> Int:
    return entry_ref_call(EntryRef(causal_sessions_transformer_v1, 0), op, a, words, f)


def _expect(op: Int, a: List[Int], words: List[Int], f: List[Float64], text: String) raises:
    try:
        _ = _t(op, a, words, f)
    except problem:
        _refuses(problem, text)
        return
    raise Error("session operation " + String(op) + " did not refuse")


def _decode() raises -> Int:
    var handle = _t(CAUSAL_SESSION_DECODE_CREATE, List[Int](), List[Int](), List[Float64]())
    require(handle > 0 and causal_session_handle_of(handle).generation >= 1, "decode create returned no handle")
    return handle


def _lm() raises -> Int:
    var handle = _t(CAUSAL_SESSION_LM_CREATE, List[Int](), List[Int](), List[Float64]())
    require(handle > 0, "lm create returned no handle")
    return handle


def _released(op: Int, handle: Int) raises:
    _expect(op, List[Int](), [handle], List[Float64](), "state is not fitted or was released")


def run_case(unit: Int) raises:
    var none = List[Int]()
    var nof = List[Float64]()
    if unit == 0:
        # DECODE_CREATE: a closed session behind a fresh handle.
        var first = _decode()
        var second = _decode()
        require(first != second, "two creates returned one handle")
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [first], nof)
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [second], nof)
    elif unit == 1:
        # DECODE_OPEN: the open dispatch's span refusal; the session stays closed.
        var h = _decode()
        _expect(CAUSAL_SESSION_DECODE_OPEN, none, [h], nof, "transformer decode open: invalid address or scalar span")
        _expect(CAUSAL_SESSION_DECODE_EXPORT, [1, 1], [h], nof, "transformer decode session: not open")
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [h], nof)
    elif unit == 2:
        # DECODE_OPEN15: the packed open's span refusal.
        var h = _decode()
        _expect(CAUSAL_SESSION_DECODE_OPEN15, [1, 2, 3], [h, 1], nof, "transformer decode open: invalid address or scalar span")
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [h], nof)
    elif unit == 3:
        # DECODE_EXPORT on a closed session refuses as the Python entry did.
        var h = _decode()
        _expect(CAUSAL_SESSION_DECODE_EXPORT, [1, 1], [h], nof, "transformer decode session: not open")
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [h], nof)
    elif unit == 4:
        # DECODE_LOAD on a closed session refuses; not left busy (close succeeds).
        var h = _decode()
        _expect(CAUSAL_SESSION_DECODE_LOAD, [1, 1], [h, 0], nof, "transformer decode session: not open")
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [h], nof)
    elif unit == 5:
        # DECODE_CLOSE releases the handle: every later use refuses.
        var h = _decode()
        require(_t(CAUSAL_SESSION_DECODE_CLOSE, none, [h], nof) == 0, "decode close result")
        _released(CAUSAL_SESSION_DECODE_CLOSE, h)
        _expect(CAUSAL_SESSION_DECODE_EXPORT, [1, 1], [h], nof, "state is not fitted or was released")
    elif unit == 6:
        # LM_CREATE: a closed model session behind a fresh handle.
        var h = _lm()
        _ = _t(CAUSAL_SESSION_LM_CLOSE, none, [h], nof)
    elif unit == 7:
        # LM_OPEN: B, V, D and eps are required.
        var h = _lm()
        _expect(CAUSAL_SESSION_LM_OPEN, [1, 1, 0], [h, 1, 1], [1e-5], "causal lm session open: expected B, V, D and eps")
        _ = _t(CAUSAL_SESSION_LM_CLOSE, none, [h], nof)
    elif unit == 8:
        # LM_OPEN15: five addresses; three refuse with the open dispatch's text.
        var h = _lm()
        _expect(CAUSAL_SESSION_LM_OPEN15, [1, 1, 1], [h, 1, 1, 1], [1e-5], "causal lm session open: invalid descriptor")
        _ = _t(CAUSAL_SESSION_LM_CLOSE, none, [h], nof)
    elif unit == 9:
        # Operation 9 (LM_RUN, the fixed-length greedy resident run) is retired: refused as unknown, the session
        # untouched (it still closes).
        var h = _lm()
        var layer = _decode()
        _expect(9, [1, 1, 0], [h, 1, layer, 1, 1, 0], nof, "causal lm sessions: unknown operation")
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [layer], nof)
        _ = _t(CAUSAL_SESSION_LM_CLOSE, none, [h], nof)
    elif unit == 10:
        # LM_FORWARD on a closed model session refuses the same way.
        var h = _lm()
        var layer = _decode()
        _expect(CAUSAL_SESSION_LM_FORWARD, [1, 1], [h, 1, layer, 1], nof,
            "causal lm session: busy, not open or lost after a failed call")
        _ = _t(CAUSAL_SESSION_DECODE_CLOSE, none, [layer], nof)
        _ = _t(CAUSAL_SESSION_LM_CLOSE, none, [h], nof)
    elif unit == 11:
        # LM_CLOSE releases the handle.
        var h = _lm()
        require(_t(CAUSAL_SESSION_LM_CLOSE, none, [h], nof) == 0, "lm close result")
        _released(CAUSAL_SESSION_LM_CLOSE, h)
    elif unit == 12:
        # PROGRAM_READ: the read descriptor is admitted before any program opens.
        _expect(CAUSAL_SESSION_PROGRAM_READ, none, [0], nof, "causal lm program: invalid read descriptor")
        var out = List[Int](length=8, fill=0)
        _expect(CAUSAL_SESSION_PROGRAM_READ, none, [0, Int(out.unsafe_ptr()), 2], nof, "causal lm program: invalid read descriptor")
        _ = out
    elif unit == 13:
        # PROGRAM_RELEASE of a handle no program holds.
        _released(CAUSAL_SESSION_PROGRAM_RELEASE, (1 << 32) | 4095)
    elif unit == 14:
        # The Mamba image's entry serves only the decode program.
        try:
            _ = _mamba(CAUSAL_SESSION_DECODE_CREATE, none, none, nof)
            raise Error("the Mamba session entry accepted a Transformer session operation")
        except problem:
            _refuses(problem, "a Mamba image serves only the decode program")
        try:
            _ = _mamba(CAUSAL_SESSION_PROGRAM_RELEASE, none, [(1 << 32) | 4095], nof)
            raise Error("the Mamba program registry released an unknown handle")
        except problem:
            _refuses(problem, "state is not fitted or was released")
    else:
        raise Error("unknown session case")


# The cases in order on the one device context.
def test_session_entries() raises:
    var failed = String("")
    for unit in range(CAUSAL_SESSION_CASES):  # driver-loop: device cases share one device context
        try:
            run_case(unit)
        except problem:
            failed += "\n      causal_lm_session row " + String(unit) + ": " + String(problem)
    if failed.byte_length() > 0:
        raise Error("causal_lm_session: cases failed" + failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
