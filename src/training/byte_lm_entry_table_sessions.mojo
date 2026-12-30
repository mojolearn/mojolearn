# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Resident byte LM trainer sessions as native registry handles (lane
byte-lm-sessions-native, 2026-11-11).

The session entry of the column (training/byte_lm_session_entry.mojo
`byte_lm_sessions_v1` on a GPU column, training/byte_lm_host_session_entry.mojo
`byte_lm_host_sessions_v1` on the CPU column) owns the resident sessions in a
`core/state_registry.mojo` registry (generation-checked handles, Arc leases);
the trainer holds a `StateHandle` only.

Operations (the descriptor shape of `core/native_descriptor_abi.mojo`):
- `BS_CREATE`: a = [out], writes out[0] = handle index, out[1] = handle
  generation. A new session is closed and owns no device memory (creation is
  lazy).
- `BS_RUN`: one trainer operation on the session: p = [index, generation,
  trainer operation, trainer words...], a = the trainer descriptors after
  the session, f = the trainer scalars. The entry holds the session's lease
  for the call, so a concurrent release cannot free it under the call.
- `BS_CLOSE`: p = [index, generation]; releases the handle. The session's
  native destructor (device teardown) runs when the last lease drops.
A stale or foreign handle refuses ("state is not fitted or was released").

The trainer resolves the entry once (training/member_route_rows_lm2.mojo) and
passes the `EntryRef`: every step is one indirect call. (The slots per tier and
vendor the entries were published in went with the separate images:
docs/TOMBSTONES.md NEURAL_ENTRY_TABLES.)
"""
from core.entry_table import EntryRef, entry_ref_call
from std.sys.info import size_of
from core.native_call_output import NativeCallOutput
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call_spans
from core.state_registry import StateHandle

comptime BS_CREATE = 0
comptime BS_RUN = 1
comptime BS_CLOSE = 2
comptime BS_OP_COUNT = 3


# ---------------------------------------------------------------- caller side

def byte_lm_resident_open(entry: EntryRef) raises -> StateHandle:
    """A new closed resident session of the resolved entry."""
    var out = List[Int](length=2, fill=0)
    var a: Array[Int, 1] = [Int(out.unsafe_ptr())]
    var p: Array[Int, 0] = []
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, BS_CREATE, a, p, f)
    var index = out[0]
    var generation = out[1]
    _ = out^  # keep the handle output alive past the synchronous call
    if index < 0 or generation <= 0:
        raise Error("native byte LM sessions: creation returned an invalid handle")
    return StateHandle(index, UInt64(generation))


def byte_lm_resident_run(entry: EntryRef, handle: StateHandle, operation: Int, addresses: List[Int],
                         ints: List[Int], floats: List[Float64], mut words: List[Int]) raises -> Int:
    """One trainer operation (the trainer dispatch's numbering) on the
    resident session `handle`. `addresses` are the descriptors after the
    session word. `words` is the request buffer the session owner holds
    across steps: it is refilled in place (its capacity survives, so a
    training step allocates no request words after the first; only argument
    values are rewritten, never reused)."""
    words.resize(3 + len(ints), 0)
    words[0] = handle.index
    words[1] = Int(handle.generation)
    words[2] = operation
    for i in range(len(ints)):  # small-loop(the trainer plan words)
        words[3 + i] = ints[i]
    return entry_ref_call(entry, BS_RUN, addresses, words, floats)


def byte_lm_resident_close(entry: EntryRef, handle: StateHandle) raises:
    """Release the handle; a stale handle refuses."""
    var a: Array[Int, 0] = []
    var p: Array[Int, 2] = [handle.index, Int(handle.generation)]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, BS_CLOSE, a, p, f)


# ---------------------------------------------------------------- the entries' side

def byte_lm_sessions_handle(p: List[Int]) raises -> StateHandle:
    """The handle words p[0:2] of a run or close request."""
    if len(p) < 2 or p[0] < 0 or p[1] <= 0:
        raise Error("native byte LM sessions: invalid session handle")
    return StateHandle(p[0], UInt64(p[1]))


def byte_lm_sessions_check_create(a: List[Int]) raises:
    """Checked before the session is inserted, so a refused create leaves
    nothing in the registry."""
    if len(a) != 1 or a[0] == 0:
        raise Error("native byte LM sessions: create takes one handle output")


def byte_lm_sessions_write_handle(a: List[Int], handle: StateHandle) raises -> Int:
    byte_lm_sessions_check_create(a)
    var out = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[0])
    out[unsafe_offset=0] = handle.index
    out[unsafe_offset=1] = Int(handle.generation)
    return 0


def byte_lm_sessions_run(entry: NativeDescriptorCall, session: Int, a: List[Int], p: List[Int],
                         f: List[Float64]) raises -> Int:
    """One run request on the column's trainer entry: the session address
    first, then the caller's descriptors; the trainer words p[3:] and the
    scalars pass as spans of the admitted request, not copied into new Lists
    (perf-audit-3: the former `ByteLmSessionRequest` copied p[3:] per step)."""
    if len(p) < 3 or session == 0:
        raise Error("native byte LM sessions: invalid run request")
    var addresses = List[Int](capacity=len(a) + 1)
    addresses.append(session)
    for i in range(len(a)):  # small-loop(the trainer descriptors of one call)
        addresses.append(a[i])
    var ints = Int(p.unsafe_ptr()) + 3 * size_of[Int]()
    var result = 0
    # TOMBSTONE: MOJOLEARN_ENTRY_TABLE_HEAP_OUTPUT (opt-in former heap-held NativeCallOutput; no A/B recorded) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at d5699d97e3.
    # Restore: git apply experiments/removed/MOJOLEARN_ENTRY_TABLE_HEAP_OUTPUT.patch; record in docs/TOMBSTONES.md.
    var output = NativeCallOutput()
    result = native_descriptor_call_spans(entry, p[2], Int(addresses.unsafe_ptr()), len(addresses),
        ints, len(p) - 3, Int(f.unsafe_ptr()), len(f), output)
    _ = output
    # Raw span addresses do not themselves retain their List owners.
    _ = addresses
    _ = p
    _ = f
    return result


def byte_lm_sessions_floats(ff: Int, nf: Int) raises -> List[Float64]:
    if nf < 0 or (nf > 0 and ff == 0):
        raise Error("native byte LM sessions: null scalar span")
    var f = List[Float64]()
    var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
    for i in range(nf):  # small-loop(the eight optimizer scalars)
        f.append(fp[unsafe_offset=i])
    return f^
