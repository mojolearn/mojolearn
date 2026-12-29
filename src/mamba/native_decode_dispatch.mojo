# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT MAMBA DECODE SESSIONS OF A GPU COLUMN, BEHIND HELD ENTRIES (lane w1083, 2026-12-28).

A Mamba{1,2,3}DecodeSession of the NN_BLOCK member (mamba/nn_block_member.mojo) is a session of
mamba/impl/mamba_shell_impl.mojo that stays on the device between tokens. The member called those bodies by name, so every
unit that compiles the member compiled the Mamba executor too. They stand here, in the unit of the block tables
(capi/split/unit_nnblocks.mojo, which compiles the same executor for the block table).

TWO KINDS OF ENTRY (audit w1083a).
- `mamba{1,2,3}_decode_step_v1` and `_run_v1`: one token, or N tokens, of an open session of that kind. A session takes
  its two at its open and holds them (`resident_step`, `resident_decode` of its record), so the kind and the verb are in
  the pointer: a step is one indirect call and the body, with no compare of a kind or a code, no lookup, lock, list or
  allocation. The operation word is not read.
- `mamba_decode_sessions_v1`: open, close, export and load, by code. The member holds it in its block's record
  (mamba/nn_block_entries.mojo `decode`) from the block's construction.

The guards (a session busy, closed or lost refuses; a failed run marks it lost) are the member's, moved unchanged. The
words: mamba/mamba_decode_words.mojo. The one caller is the member, which builds each envelope at its fixed length.

DELETED HERE: `mamba_decode_operation`, operations 20 to 43 of `mamba_block_v1` (reserve, run and release as three
table calls over a session the caller had allocated, without the N-token decode). Their one caller was the old Python
package's door; the codes stay unused and are refused."""
from std.memory.alloc import unsafe_alloc
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from mamba.mamba_decode_words import (
    MAMBA_DECODE_OPEN, MAMBA_DECODE_CLOSE, MAMBA_DECODE_EXPORT, MAMBA_DECODE_LOAD, MAMBA_DECODE_SPAN,
)
from mamba.impl.mamba_shell_impl import (
    Mamba1DecodeSession, Mamba2DecodeSession, Mamba3DecodeSession,
    _m1_require_session_open, _m1_session_open_run, _m1_session_step_run, _m1_session_decode_run,
    _m1_session_export_run, _m1_session_load_run,
    _m2_require_session_open, _m2_session_open_run, _m2_session_step_run, _m2_session_decode_run,
    _m2_session_export_run, _m2_session_load_run,
    _m3_require_session_open, _m3_session_open_run, _m3_session_step_run, _m3_session_decode_run,
    _m3_session_export_run, _m3_session_copy_in,
)

comptime _Words = MutPointer[Int, MutUntrackedOrigin]
comptime _M1P = MutPointer[Mamba1DecodeSession, MutUntrackedOrigin]
comptime _M2P = MutPointer[Mamba2DecodeSession, MutUntrackedOrigin]
comptime _M3P = MutPointer[Mamba3DecodeSession, MutUntrackedOrigin]


# ---------------------------------------------------------------- the tokens of an open session, an entry a kind and verb


@always_inline
def _mamba1_tokens[many: Bool](aa: Int, pp: Int) raises:
    """One token (`many` False) or the N of integers [2]: x and y of addresses [0, 1] on the session of integers [0]."""
    var a = _Words(unsafe_from_address=aa)
    var p = _Words(unsafe_from_address=pp)
    var o = _M1P(unsafe_from_address=p[unsafe_offset=0])
    _m1_require_session_open(o[])
    o[].busy = True
    try:
        comptime if many:
            _m1_session_decode_run(o[], a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=2])
        else:
            _m1_session_step_run(o[], a[unsafe_offset=0], a[unsafe_offset=1])
    except problem:
        o[].busy = False
        o[].usable = False
        raise problem^
    o[].busy = False


@always_inline
def _mamba2_tokens[many: Bool](aa: Int, pp: Int) raises:
    """`_mamba1_tokens` of a Mamba2 session."""
    var a = _Words(unsafe_from_address=aa)
    var p = _Words(unsafe_from_address=pp)
    var o = _M2P(unsafe_from_address=p[unsafe_offset=0])
    _m2_require_session_open(o[])
    o[].busy = True
    try:
        comptime if many:
            _m2_session_decode_run(o[], a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=2])
        else:
            _m2_session_step_run(o[], a[unsafe_offset=0], a[unsafe_offset=1])
    except problem:
        o[].busy = False
        o[].usable = False
        raise problem^
    o[].busy = False


@always_inline
def _mamba3_tokens[many: Bool](aa: Int, pp: Int) raises:
    """`_mamba1_tokens` of a Mamba3 session."""
    var a = _Words(unsafe_from_address=aa)
    var p = _Words(unsafe_from_address=pp)
    var o = _M3P(unsafe_from_address=p[unsafe_offset=0])
    _m3_require_session_open(o[])
    o[].busy = True
    try:
        comptime if many:
            _m3_session_decode_run(o[], a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=2])
        else:
            _m3_session_step_run(o[], a[unsafe_offset=0], a[unsafe_offset=1])
    except problem:
        o[].busy = False
        o[].usable = False
        raise problem^
    o[].busy = False


# The six entries. The answer is 0: a Mamba session keeps its counters itself, and EXPORT answers them.


def mamba1_decode_step_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _mamba1_tokens[False](aa, pp)
        _Words(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def mamba1_decode_run_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _mamba1_tokens[True](aa, pp)
        _Words(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def mamba2_decode_step_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _mamba2_tokens[False](aa, pp)
        _Words(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def mamba2_decode_run_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _mamba2_tokens[True](aa, pp)
        _Words(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def mamba3_decode_step_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _mamba3_tokens[False](aa, pp)
        _Words(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def mamba3_decode_run_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _mamba3_tokens[True](aa, pp)
        _Words(unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


# ---------------------------------------------------------------- open, close, export, load: once a session or a sync


def _unknown() -> Error:
    return Error("Mamba decode sessions: unknown operation")


def _mamba1_open(a: _Words, na: Int, p: _Words) raises -> Int:
    # the addresses after a leading zero: `mamba1_forward`'s order, whose first word is the input's
    var words = List[Int](capacity=na + 1)
    words.append(0)
    for i in range(na):  # small-loop(the ten weights and the two pieces)
        words.append(a[unsafe_offset=i])
    var box = unsafe_alloc[Mamba1DecodeSession](1)
    box.unsafe_write(Mamba1DecodeSession())
    box[].usable = False
    try:
        _m1_session_open_run(box[], words, p[unsafe_offset=0], p[unsafe_offset=1], 0)
    except problem:
        box.unsafe_deinit_pointee()
        box.unsafe_free()
        raise problem^
    box[].usable = True
    return Int(box)


def _mamba1(code: Int, a: _Words, na: Int, p: _Words) raises -> Int:
    if code == MAMBA_DECODE_OPEN:
        return _mamba1_open(a, na, p)
    if code < 0 or code > MAMBA_DECODE_CLOSE:
        raise _unknown()
    var o = _M1P(unsafe_from_address=p[unsafe_offset=0])
    if code == MAMBA_DECODE_CLOSE:
        try:
            o[].close()
        except:
            pass
        o.unsafe_deinit_pointee()
        o.unsafe_free()
        return 0
    _m1_require_session_open(o[])
    o[].busy = True
    try:
        if code == MAMBA_DECODE_EXPORT:
            _m1_session_export_run(o[], a[unsafe_offset=0], a[unsafe_offset=1])
        else:
            _m1_session_load_run(o[], a[unsafe_offset=0], a[unsafe_offset=1])
    except problem:
        o[].busy = False
        o[].usable = False
        raise problem^
    o[].busy = False
    return 0


def _mamba2_open(a: Int, na: Int, p: _Words, f: Int, nf: Int) raises -> Int:
    if nf != 2 or f == 0:
        raise Error("Mamba decode sessions: a Mamba2 session opens with its two dt limits")
    var limits = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f)
    var words = native_descriptor_words(a, na)
    var box = unsafe_alloc[Mamba2DecodeSession](1)
    box.unsafe_write(Mamba2DecodeSession())
    box[].usable = False
    try:
        _m2_session_open_run(box[], words, p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2],
                             Float32(limits[unsafe_offset=0]), Float32(limits[unsafe_offset=1]))
    except problem:
        box.unsafe_deinit_pointee()
        box.unsafe_free()
        raise problem^
    box[].usable = True
    return Int(box)


def _mamba2(code: Int, a: Int, na: Int, p: _Words, f: Int, nf: Int) raises -> Int:
    if code == MAMBA_DECODE_OPEN:
        return _mamba2_open(a, na, p, f, nf)
    if code < 0 or code > MAMBA_DECODE_CLOSE:
        raise _unknown()
    var o = _M2P(unsafe_from_address=p[unsafe_offset=0])
    if code == MAMBA_DECODE_CLOSE:
        try:
            o[].close()
        except:
            pass
        o.unsafe_deinit_pointee()
        o.unsafe_free()
        return 0
    _m2_require_session_open(o[])
    o[].busy = True
    var q = 0
    try:
        if code == MAMBA_DECODE_EXPORT:
            q = _m2_session_export_run(o[], native_descriptor_words(a, na))
        else:
            _m2_session_load_run(o[], native_descriptor_words(a, na), p[unsafe_offset=1])
    except problem:
        o[].busy = False
        o[].usable = False
        raise problem^
    o[].busy = False
    return 2 * q


def _mamba3_open(a: Int, na: Int, p: _Words) raises -> Int:
    var words = native_descriptor_words(a, na)
    var box = unsafe_alloc[Mamba3DecodeSession](1)
    box.unsafe_write(Mamba3DecodeSession())
    box[].usable = False
    try:
        _m3_session_open_run(box[], words, p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2],
                             p[unsafe_offset=3])
    except problem:
        box.unsafe_deinit_pointee()
        box.unsafe_free()
        raise problem^
    box[].usable = True
    return Int(box)


def _mamba3(code: Int, a: Int, na: Int, p: _Words) raises -> Int:
    if code == MAMBA_DECODE_OPEN:
        return _mamba3_open(a, na, p)
    if code < 0 or code > MAMBA_DECODE_CLOSE:
        raise _unknown()
    var o = _M3P(unsafe_from_address=p[unsafe_offset=0])
    if code == MAMBA_DECODE_CLOSE:
        try:
            o[].close()
        except:
            pass
        o.unsafe_deinit_pointee()
        o.unsafe_free()
        return 0
    _m3_require_session_open(o[])
    o[].busy = True
    var counters = 0
    try:
        if code == MAMBA_DECODE_EXPORT:
            counters = 2 * _m3_session_export_run(o[], native_descriptor_words(a, na))
            if o[].pending:  # the export's own answer (`_m3_session_export_run`)
                counters += 1
        else:
            _m3_session_copy_in(o[], native_descriptor_words(a, na), p[unsafe_offset=1], p[unsafe_offset=2])
    except problem:
        o[].busy = False
        o[].usable = False
        raise problem^
    o[].busy = False
    return counters


def mamba_decode_sessions_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                             result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """Open, close, export and load (module note): `op` = kind * MAMBA_DECODE_SPAN + code, the answer into `result`."""
    try:
        var p = _Words(unsafe_from_address=pp)
        var answer = 0
        if op < MAMBA_DECODE_SPAN:
            answer = _mamba1(op, _Words(unsafe_from_address=aa), na, p)
        elif op < 2 * MAMBA_DECODE_SPAN:
            answer = _mamba2(op - MAMBA_DECODE_SPAN, aa, na, p, ff, nf)
        else:
            # a word past the Mamba3 codes is refused there
            answer = _mamba3(op - 2 * MAMBA_DECODE_SPAN, aa, na, p)
        _Words(unsafe_from_address=result)[] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
