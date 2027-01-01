# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A REFUSAL'S IDENTITY AS A CALLER READS IT, for the verify (lane w1212, 2026-12-31): the fields "error", "operation",
"argument", "supported", "given", "nearest" and "instead" (core/error_identifiers.mojo) of the calling thread's last refusal, read from the RESULT of the
exported mojolearn_core_last_error_result, on one line:

    @error: UNSUPPORTED_GRADIENT @operation: special.gammainc @supported: x

A field the refusal states nothing for is left out. A test's stated refusal that begins with "@error: " is this whole line,
instead of a part of the words (core/verify_run.mojo `_refusal_judged`).

The C root publishes its entry's address here with the verify's other entries (capi/mojolearn_core_capi.mojo
`verify_publish_c_entries`), one word per (vendor, mode) library. A table of its own, not a word of core/verify_c.mojo's:
every unit that holds a function node compiles that one, and only the front, which runs the verify, compiles this.

Cost: one release store per publication; a read only for a refusal a test states by its identity. Unsafe memory operations:
the entry called by its address and the RESULT word it writes, as core/verify_c.mojo calls its own."""
from std.atomic import Atomic, Ordering
from core.member_route_rule import MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE
from core.result_store import result_at
from core.shared_slot import SharedSlot
from core.verify_c import VerifyC1, VERIFY_C_OK, verify_c_result_free, _text_of

comptime _READERS = 8  # (vendor 0 .. 3, mode 0 or 1)
comptime _READER = MEMBER_ROUTE_VENDOR * 2 + MEMBER_ROUTE_MODE


struct VerifyErrorReaders(Defaultable, Movable):
    """The published readers: `words[vendor * 2 + mode]` the address of that library's entry, 0 until published."""
    var words: List[Int64]

    def __init__(out self):
        # side-effect free (core/shared_slot.mojo FIRST CREATION)
        self.words = List[Int64](length=_READERS, fill=Int64(0))


comptime _SLOT = SharedSlot[VerifyErrorReaders, "MojolearnVerifyErrorReadersV1", 1]


def verify_error_publish(address: Int) raises:
    """Publish this library's mojolearn_core_last_error_result (a repeat writes the same word)."""
    var slot = _SLOT.get_or_create_ptr()
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    Atomic.store[ordering=Ordering.RELEASE](words.unsafe_offset(_READER), Int64(address))


def verify_error_line() raises -> String:
    """The identity line of the calling thread's last refusal (module note)."""
    var slot = _SLOT.get_or_create_ptr()
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](words.unsafe_offset(_READER)))
    if address == 0:
        raise Error("RuntimeError: mojolearn core verify: this process's C library published no reader of a refusal")
    var reader = Pointer(to=address).unsafe_bitcast[VerifyC1]()[]
    _ = address  # read through its address above (AGENTS.md part 6)
    var handle = List[Int64](length=1, fill=Int64(0))
    var rc = reader(Int(handle.unsafe_ptr()))
    var result = Int(handle[0])
    _ = len(handle)  # written through its address above
    if rc != VERIFY_C_OK or result == 0:
        raise Error("RuntimeError: mojolearn core verify: the refusal could not be read (code " + String(rc) + ")")
    var line = String("")
    var names: List[String] = ["error", "operation", "argument", "supported", "given", "nearest", "instead"]
    for k in range(len(names)):  # small-loop(seven fields of one refusal)
        ref name = names[k]
        var held = result_at(result)
        for i in range(len(held[].arrays)):  # small-loop(the refusal's few fields)
            ref f = held[].arrays[i]
            if f.name == name and len(f.data) > 1:  # (more than its NUL)
                line += (String(" @") if line.byte_length() > 0 else String("@")) + name + ": " + _text_of(
                    f.data, len(f.data) - 1)
                break
    verify_c_result_free(result)
    return line^
