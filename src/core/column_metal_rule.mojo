# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METAL RULE (audit w704a, 2026-12-22; moved word for word out of core/column_forward.mojo by lane w713): whether
the Metal library a program is linked with can run on this Mac (core/column_forward.mojo's module note, A METAL LIBRARY
ON A MAC THAT CANNOT RUN IT), with the process slot the answer is kept in and the two or three helpers that find the
library beside this one.

Why a leaf. Every unit that resolves a member's route asks the rule (core/member_route_resolve.mojo) and forwards
nothing: only the C root calls the forwarders. Importing them compiled 1,400 lines (the forwarders, the package version's
reader, the last refusal's slot) into each such unit for one question that is "" at compile time in every library but a
Metal one. core/column_forward.mojo imports the slot and the helpers back from here.

DIRECT CALLS, as before: the same functions, one slot (`MojolearnColumnForwardV3`, declared here once), the same name,
version and layout. SECOND BINARY: as core/column_forward.mojo's note says of that slot.
"""
from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle, c_int, external_call
from std.sys import stderr
from std.sys.info import CompilationTarget
from core.shared_slot import SharedSlot, shared_slot_wait_lock, shared_slot_unlock
from core.device_route import DEVICE_CPU, DEVICE_GPU, VENDOR_METAL
from core.member_route_rule import (
    MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, MEMBER_ROUTE_CPU_FORWARD_TEXT, member_route_column_name,
)

#: The forward targets: the CPU column's library, and (in a fast GPU library only) this column's identical library.
comptime COLUMN_FORWARD_CPU = 0
comptime COLUMN_FORWARD_IDENTICAL = 1
comptime _TARGETS = 2
#: The question after the targets in `state` and `refusals`: whether Metal can run this Metal library here
#: (`_metal_refusal`: _OPEN it can, _REFUSED it cannot, `refusals` the reason). No C entry is forwarded through it.
comptime _METAL = _TARGETS
comptime _STATES = _TARGETS + 1
#: Room for the forwarded C entries per target (the C root numbers its forwarded entries 0 .. COLUMN_FORWARD_SLOTS - 1).
comptime COLUMN_FORWARD_SLOTS = 64

comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _AnchorCall = def(Int) thin abi("C") -> Int
comptime _C3 = def(Int, Int, Int) thin abi("C") -> Int
comptime _NOT_TRIED = 0
comptime _OPEN = 1
comptime _REFUSED = 2


struct ColumnForward(Defaultable, Movable):
    """The forward targets of this process, as GPU libraries opened them (per target t, COLUMN_FORWARD_CPU /
    COLUMN_FORWARD_IDENTICAL): `state[t]` _NOT_TRIED / _OPEN / _REFUSED (written under `lock`), `entries[t *
    COLUMN_FORWARD_SLOTS + which]` the forwarded C entries' addresses (0 until resolved; read with an acquire load),
    `opened[t]` the index of its dlopen handle in `libraries` (never closed; -1 none), `refusals[t]` the kept words
    of a refused open. `state[_METAL]` and `refusals[_METAL]`: the Metal question's answer (published with a release)."""
    var lock: List[Int64]
    var state: List[Int64]
    var entries: List[Int64]
    var libraries: List[OwnedDLHandle]
    var opened: List[Int]
    var refusals: List[String]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.state = List[Int64](length=_STATES, fill=Int64(_NOT_TRIED))
        self.entries = List[Int64](length=_TARGETS * COLUMN_FORWARD_SLOTS, fill=Int64(0))
        self.libraries = List[OwnedDLHandle]()
        self.opened = List[Int](length=_TARGETS, fill=-1)
        self.refusals = List[String](length=_STATES, fill=String(""))


# V2 (lane dev-cpu-audit, 2026-12-09): a second target (this column's identical library beside a fast one); V3 (audit
# w704a, 2026-12-22): the Metal question after the targets; name and version move together
comptime _SLOT = SharedSlot[ColumnForward, "MojolearnColumnForwardV3", 3]
comptime _ColumnPtr = Pointer[ColumnForward, MutUntrackedOrigin]


def _column_forward_anchor(word: Int) abi("C") -> Int:
    """A function of THIS image: dladdr of its address names the file this code was loaded from."""
    return word


def _c_text(address: Int) -> String:
    """A NUL-ended C text at `address` (a path), at most 4096 bytes. Once per open."""
    var bytes = List[UInt8]()
    if address == 0:
        return String("")
    var p = _U8P(unsafe_from_address=address)
    var i = 0
    while i < 4096 and p[unsafe_offset=i] != 0:  # small-loop(bytes of one path, once per process)
        bytes.append(p[unsafe_offset=i])
        i += 1
    var text = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return text^


def _own_path() raises -> String:
    """The file this library was loaded from (dladdr of `_column_forward_anchor`)."""
    var anchor: _AnchorCall = _column_forward_anchor
    var code = Pointer(to=anchor).unsafe_bitcast[Int]()[]
    _ = anchor
    var info = Array[Int, 4](uninitialized=True)  # Dl_info: dli_fname, dli_fbase, dli_sname, dli_saddr
    var found = external_call["dladdr", c_int](_U8P(unsafe_from_address=code), info.unsafe_ptr())
    if found == 0 or info[0] == 0:
        raise Error("RuntimeError: mojolearn core: device='cpu' runs in the CPU column's library beside this "
            + member_route_column_name() + " library, and this library's own file could not be located (dladdr)")
    return _c_text(info[0])


def _directory_of(path: String) -> String:
    var slash = path.rfind("/")
    if slash < 0:
        return String(".")
    return String(path[byte=0:slash])


def _cpu_file_name() -> String:
    comptime if CompilationTarget.is_macos():
        return String("libmojolearn_core.dylib")
    else:
        return String("libmojolearn_core.so")


def column_call3(address: Int, a0: Int, a1: Int, a2: Int) -> Int:
    var word = address
    var callee = Pointer(to=word).unsafe_bitcast[_C3]()[]
    _ = word
    return callee(a0, a1, a2)


def _metal_ask(slot: _ColumnPtr) -> String:
    """Why Metal cannot run this Metal library on this Mac, "" when it can: `mojolearn_select_metal` of the library
    choice beside this library (its answer kept there too, so a process whose adapter asked it already starts Metal no
    second time). "" also when no library choice is beside it (a directory made by hand: nothing to ask, as before).
    Under the slot's lock, once per process."""
    try:
        var directory = _directory_of(_own_path())
        var library = OwnedDLHandle(directory + "/libmojolearn_select.dylib", flags=2 | 4)  # RTLD_NOW | RTLD_LOCAL
        var found = library.get_symbol[UInt8]("mojolearn_select_metal")
        if not found:
            return String("")
        var address = Int(found.value())
        slot[].libraries.append(library^)  # kept open, as every library here
        var place = List[UInt8](capacity=directory.byte_length() + 1)
        for b in directory.as_bytes():  # small-loop(the bytes of one path, once per process)
            place.append(b)
        place.append(UInt8(0))
        var words = List[UInt8](length=4096, fill=UInt8(0))
        var rc = column_call3(address, Int(place.unsafe_ptr()), Int(words.unsafe_ptr()), len(words))
        var why = _c_text(Int(words.unsafe_ptr()))
        _ = len(place)  # read through its address above
        _ = len(words)  # written through its address above
        if rc == 1:
            return why^
    except:
        pass
    return String("")


def _metal_refusal() -> String:
    """`_metal_ask`'s answer, asked once per process: one slot fetch and one acquire load after that. The first
    question of an identical library that Metal cannot run says so once, on standard error (a linked program has no
    adapter to say it; the languages that open the core at run time never load such a library)."""
    try:
        var slot = _SLOT.get_or_create_ptr()
        var word = rebind[_WordPtr](slot[].state.unsafe_ptr()).unsafe_offset(_METAL)
        var state = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
        if state == _OPEN:
            return String("")
        if state == _NOT_TRIED:
            var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
            shared_slot_wait_lock(lock)  # (the holder may be starting Metal: a waiter yields)
            if Int(Atomic.load[ordering=Ordering.ACQUIRE](word)) == _NOT_TRIED:
                var why = _metal_ask(slot)
                if why.byte_length() == 0:
                    Atomic.store[ordering=Ordering.RELEASE](word, Int64(_OPEN))
                else:
                    comptime if MEMBER_ROUTE_MODE == 1:
                        print("mojolearn: the Metal library this program is linked with cannot run here: " + why
                            + ". It runs on the CPU library " + _cpu_file_name() + " beside it.", file=stderr)
                    slot[].refusals[_METAL] = why^
                    Atomic.store[ordering=Ordering.RELEASE](word, Int64(_REFUSED))
            shared_slot_unlock(lock)
        # (written once, before the word was published: read with no lock)
        return slot[].refusals[_METAL].copy()
    except:
        return String("")  # no slot (the runtime's table refused): Metal is tried, as before


def column_metal_device_refusal(device: Int, mode: Int) -> String:
    """THE METAL RULE at a construction's route and a function's plan (core/column_forward.mojo's module note A METAL
    LIBRARY ON A MAC THAT CANNOT RUN IT): "" in every library but a Metal one, and there when Metal can run it.
    Otherwise no device named (MEMBER_ROUTE_DEVICE_DEFAULT) answers the device='cpu' words, on which the C entries
    forward the call to the CPU library, and device='gpu', or a fast library, the reason. device='cpu' and, in a fast
    library, `mode` identical are "" here: the request rule's own words forward them. Once per construction, load or
    function plan."""
    comptime if MEMBER_ROUTE_VENDOR != VENDOR_METAL:
        return String("")
    else:
        if device == DEVICE_CPU or (MEMBER_ROUTE_MODE == 0 and mode == 1):
            return String("")
        var why = _metal_refusal()
        if why.byte_length() == 0:
            return String("")
        comptime if MEMBER_ROUTE_MODE == 1:
            if device != DEVICE_GPU:
                return String(MEMBER_ROUTE_CPU_FORWARD_TEXT)
            return ("RuntimeError: mojolearn core: device='gpu' cannot run here: " + why + ". Leave device=None, or "
                + "use device='cpu', to run on the CPU library beside this Metal library")
        else:
            return ("RuntimeError: mojolearn core: this fast Metal library cannot run here: " + why + ". The CPU "
                + "library runs numeric_mode='identical' only: use device='cpu', or link mojolearn_core or "
                + "mojolearn_core_metal_identical")


def column_metal_cpu_only() -> Bool:
    """Whether this identical Metal library cannot run on this Mac, so what it serves is the CPU library's: the devices
    a capability question answers. False at compile time in every other library."""
    comptime if MEMBER_ROUTE_VENDOR != VENDOR_METAL or MEMBER_ROUTE_MODE != 1:
        return False
    else:
        return _metal_refusal().byte_length() > 0
