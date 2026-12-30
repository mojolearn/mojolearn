# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The byte LM entries of the CPU column: the glue operations, the trainer
dispatch and the resident sessions.

An unknown glue operation refuses through the entry's sink. One case per glue
operation, each through `training/byte_lm_glue_abi.mojo`, plus the trainer
dispatch on a native call-scoped session and the three session operations.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from training.byte_lm_config import ByteConfig, byte_lm_arithmetic_suffix
from training.byte_lm_glue_abi import (
    BG_OP_COUNT, BG_ABSENT, BG_NUMERIC_MODE, BG_VENDOR, BG_PROFILE, BG_SUFFIX,
    BG_CONFIG_PROFILE, BG_ATTENTION_ARM, BG_MEMORY_PROFILE, BG_STEP_GLUE_ARM, BG_SESSION_NEW, BG_SESSION_FREE,
    byte_lm_glue_call, byte_lm_glue_read_text, byte_lm_glue_read_int, byte_lm_session_new, byte_lm_session_free,
    byte_lm_trainer_call,
)
from training.byte_lm_host_glue_entry import byte_lm_host_glue_v1
from training.byte_lm_host_session_entry import byte_lm_host_sessions_v1
from training.byte_lm_host_trainer_dispatch import host_trainer_native_v1
from core.native_descriptor_call import native_descriptor_call
from core.state_registry import StateHandle
from core.entry_table import EntryRef
from training.byte_lm_entry_table_sessions import (
    BS_CREATE, BS_RUN, BS_CLOSE,
    byte_lm_resident_open, byte_lm_resident_run, byte_lm_resident_close,
)

# Units 0-10: the glue operations and the trainer dispatch; units 11-13 the
# resident session entry (lane byte-lm-sessions-native): 11 + BS_CREATE,
# 11 + BS_RUN, 11 + BS_CLOSE.
comptime BYTE_LM_SESSION_CASE_FIRST = 11
comptime BYTE_LM_ENTRY_CASES = 14


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def _shape() -> List[Int]:
    # (batch, length, d_model, n_heads, n_kv, head_dim, intermediate, n_layers, vocab, chunked)
    return [2, 16, 32, 4, 4, 8, 64, 2, 256, 0]


def _text(gl: EntryRef, op: Int, var words: List[Int]) raises -> String:
    var text = byte_lm_glue_read_text(gl, op, words^)
    require(Bool(text), "a text answer was absent")
    return text.value().copy()


def test_unknown_operation() raises:
    try:
        _ = byte_lm_glue_call(EntryRef(byte_lm_host_glue_v1, 0), BG_OP_COUNT, List[Int](), List[Int]())
    except problem:
        _refuses(problem, "unknown operation")
        return
    raise Error("an unknown operation did not refuse")


def _session_status(k: EntryRef, handle: StateHandle) raises -> List[Int]:
    """Trainer operation 5 (status) on a resident session through BS_RUN."""
    var info = List[Int](length=4, fill=7)
    var a: List[Int] = [Int(info.unsafe_ptr())]
    var words = List[Int]()
    require(byte_lm_resident_run(k, handle, 5, a, List[Int](), List[Float64](), words) == 4, "session status count")
    # The held request buffer is refilled in place on the next step.
    require(byte_lm_resident_run(k, handle, 5, a, List[Int](), List[Float64](), words) == 4 and len(words) == 3,
            "reused step words")
    return info^  # the status output outlives the synchronous call


def _stale_refuses(k: EntryRef, handle: StateHandle) raises:
    try:
        _ = _session_status(k, handle)
        raise Error("a released handle ran")
    except problem:
        _refuses(problem, "state is not fitted or was released")


def session_case(op: Int) raises:
    var k = EntryRef(byte_lm_host_sessions_v1, 0)
    if op == BS_CREATE:
        # A new resident session is a live, closed handle; two creations
        # give two distinct handles.
        var first = byte_lm_resident_open(k)
        var second = byte_lm_resident_open(k)
        require(first.index != second.index or first.generation != second.generation, "two creations shared a handle")
        var info = _session_status(k, first)
        require(info[3] == 0 and info[0] == -1 and info[2] == 1, "a new resident session is not closed and usable")
        byte_lm_resident_close(k, first)
        byte_lm_resident_close(k, second)
        try:
            # create takes exactly one handle output
            _ = native_descriptor_call(k.call, BS_CREATE, List[Int](), List[Int](), List[Float64]())
            raise Error("a create without an output did not refuse")
        except problem:
            _refuses(problem, "create takes one handle output")
    elif op == BS_RUN:
        # The trainer dispatch runs on the leased session: status, close
        # (operation 4), status again; the handle stays live until BS_CLOSE.
        var handle = byte_lm_resident_open(k)
        try:
            require(_session_status(k, handle)[3] == 0, "status on a new session")
            var close_words = List[Int]()
            _ = byte_lm_resident_run(k, handle, 4, List[Int](), List[Int](), List[Float64](), close_words)
            require(_session_status(k, handle)[3] == 0, "status after a trainer close")
            try:
                var short: List[Int] = [handle.index, Int(handle.generation)]
                _ = native_descriptor_call(k.call, BS_RUN, List[Int](), short, List[Float64]())
                raise Error("a run without a trainer operation did not refuse")
            except problem:
                _refuses(problem, "invalid run request")
        finally:
            byte_lm_resident_close(k, handle)
    elif op == BS_CLOSE:
        # Release retires the generation: the stale handle refuses to run
        # and to close again; a reused slot gets a new generation.
        var handle = byte_lm_resident_open(k)
        byte_lm_resident_close(k, handle)
        _stale_refuses(k, handle)
        try:
            byte_lm_resident_close(k, handle)
            raise Error("a double close did not refuse")
        except problem:
            _refuses(problem, "state is not fitted or was released")
        var forged = StateHandle(handle.index, handle.generation + 1000000)
        _stale_refuses(k, forged)
    else:
        raise Error("unknown byte LM session case")


def run_case(unit: Int) raises:
    var k = EntryRef(byte_lm_host_glue_v1, 0)
    var trainer = EntryRef(host_trainer_native_v1, 0)
    if unit == BG_NUMERIC_MODE:  # host_compat_mode
        require(byte_lm_glue_read_int(k, BG_NUMERIC_MODE, List[Int]()) == 1, "numeric mode")
    elif unit == BG_VENDOR:  # host_compat_vendor
        require(_text(k, BG_VENDOR, List[Int]()) == "cpu", "vendor")
    elif unit == BG_PROFILE:  # host_compat_profile
        require(_text(k, BG_PROFILE, List[Int]()) == ByteConfig(chunked_lm_head_v2=False).profile(), "profile")
    elif unit == BG_SUFFIX:  # host_compat_suffix
        require(_text(k, BG_SUFFIX, List[Int]()) == byte_lm_arithmetic_suffix(), "arithmetic suffix")
    elif unit == BG_CONFIG_PROFILE:  # host_compat_shape_profile
        var s = _shape()
        var cfg = ByteConfig(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], False)
        cfg.validate()
        require(_text(k, BG_CONFIG_PROFILE, _shape()) == cfg.profile(), "config profile")
        var bad = _shape()
        bad[9] = 2
        try:
            _ = byte_lm_glue_read_text(k, BG_CONFIG_PROFILE, bad^)
            raise Error("an invalid chunked selector did not refuse")
        except problem:
            _refuses(problem, "chunked head selector must be 0 or 1")
    elif unit == BG_ATTENTION_ARM or unit == BG_STEP_GLUE_ARM:  # absent on the host image
        require(not byte_lm_glue_read_text(k, unit, [0]), "an absent arm answered")
        require(byte_lm_glue_read_int(k, unit, [1]) == BG_ABSENT, "an absent arm field answered")
    elif unit == BG_MEMORY_PROFILE:  # absent on the host image
        var words: List[Int] = [0]
        words.extend(_shape())
        require(not byte_lm_glue_read_text(k, BG_MEMORY_PROFILE, words^), "an absent memory profile answered")
    elif unit == BG_SESSION_NEW or unit == BG_SESSION_FREE:
        # A call-scoped native session: created closed, its status read
        # through the trainer dispatch (entry 0, operation 5), then freed.
        var session = byte_lm_session_new(k)
        try:
            var info = List[Int](length=4, fill=7)
            var a: List[Int] = [session, Int(info.unsafe_ptr())]
            require(byte_lm_trainer_call(trainer, 5, a, List[Int](), List[Float64]()) == 4, "session status count")
            require(info[3] == 0 and info[0] == -1, "a new session is not open")
            _ = info^
        finally:
            byte_lm_session_free(k, session)
        try:
            byte_lm_session_free(k, 0)
            raise Error("a null session free did not refuse")
        except problem:
            _refuses(problem, "free takes one native session")
    elif unit == 10:
        # Trainer dispatch operation 0: the image's compiled tier answer.
        require(byte_lm_trainer_call(trainer, 0, List[Int](), List[Int](), List[Float64]()) == 1, "trainer metadata")
    elif unit >= BYTE_LM_SESSION_CASE_FIRST and unit < BYTE_LM_ENTRY_CASES:
        session_case(unit - BYTE_LM_SESSION_CASE_FIRST)
    else:
        raise Error("unknown byte LM entry case")


def test_entry_cases() raises:
    check_cases("byte_lm_entry", BYTE_LM_ENTRY_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
