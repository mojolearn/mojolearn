# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CPU COLUMN BESIDE A GPU LIBRARY (lane dev-cpu, 2026-12-09; AGENTS.md "No release without CPU and GPU working",
decided item 8: a device request the old package served is served). The old package served `device='cpu'` on a GPU
installation: it loaded the CPU identical images beside the device images and routed such an estimator to them
(core/device_route.mojo `device_route_plan`, `cpu_table`). The C library does the same, in the core, so no adapter
decides it: a GPU column's library (libmojolearn_core_<target>_<mode>) that is asked for `device='cpu'` (a
construction, a function call, a load of a saved model) FORWARDS the whole C call to the CPU column's library
`libmojolearn_core` found BESIDE ITSELF (the directory of its own image, dladdr; never a path from the environment),
and every later call of the state that call made goes there too.

WHY THE WHOLE C CALL, NOT THE ROUTE. A plan made by the CPU library (its member and kernel entries) could be called
from the GPU library's root, but the root also calls member code directly (the seams, the META admissions, the
archive writers, column-dependent members such as mamba/nn_block_member.mojo, whose state layout is chosen by
`comptime if MEMBER_ROUTE_COLUMN_HOST`): GPU-compiled code would then read a CPU-compiled state. Forwarding the C call
runs every line of it in the library that made the state.

THE OWNER OF A STATE. The state table is one process-wide named slot shared by every Mojolearn library of the process
(core/member_state_table.mojo; both libraries load the one Mojo runtime beside them), and each entry keeps the word
of the library that minted it (`library`, MEMBER_STATE_LIBRARY). A GPU library's C entry reads the entry once, as
before, and compares that word with COLUMN_FORWARD_CPU_LIBRARY (`column_forward_owned`): ONE compare per call on the
success path; nothing is looked up, allocated or built per call for a state of its own. A CPU state's call is then
handed to the CPU library's entry of the same name, resolved once per entry per process (`column_forward_entry`).
The CPU library never forwards (`column_forward_owned` is False there at compile time): device='gpu' asked of it
stays core/device_route.mojo DEVICE_GPU_ABSENT_TEXT.

OPENING. Once per process, under the slot's lock: dladdr of a function of this image names its file; the CPU
library's file is `libmojolearn_core.dylib` (macOS) or `libmojolearn_core.so` in the same directory; it is opened
RTLD_NOW | RTLD_LOCAL (its mojolearn_* symbols never interpose this library's), and its column (device CPU), its C
interface version and its schema hash are checked against this library's: a library of another column or another
build is refused in words naming the file. A refusal is kept (the open is not retried per call) and names exactly
which file is missing and where it was looked for. The handle is never closed (states and plans point into it).

THE IDENTICAL LIBRARY BESIDE A FAST ONE (lane dev-cpu-audit, 2026-12-09; the same mechanism for a MODE request): the
old package served `numeric_mode='identical'` on an estimator beside a fast default, from the identical set. A GPU
column's FAST library (libmojolearn_core_<target>_fast) asked for `identical` (a construction, a load, a function
whose kernels exist in identical only) forwards the C call the same way to its column's identical library
`libmojolearn_core_<target>_identical` beside it (target COLUMN_FORWARD_IDENTICAL; the file is its own file's name
with `_fast` changed to `_identical`; checked: device and vendor this library's, mode identical, the same C interface
and schema). A state that library made carries its library word (COLUMN_FORWARD_IDENTICAL_LIBRARY), and every later
call of it is forwarded there. `column_forward_owned` stays ONE compare for a state of this library
(`library != MEMBER_STATE_LIBRARY` first).

A METAL LIBRARY ON A MAC THAT CANNOT RUN IT (audit w704a, 2026-12-22). The languages that open the core at run time ask
the library choice first and never load such a library. A program LINKED with the Metal library when it was built (Rust,
Go, C++, C, Mojo) does, on whatever Mac it is started: the first construction, load or function then failed inside
Metal. The Metal library now asks THE METAL RULE itself, of the same library choice beside it
(adapters/select/mojolearn_select.c `mojolearn_select_metal`: the macOS against the set's minimum, the start check), at
its first construction or function plan (`column_metal_device_refusal`): when it cannot run, a request with no device
gets the device='cpu' words above, so the C entries forward it to the CPU library beside this one, with one message
on standard error; device='gpu' and a fast library (the CPU library is identical only) are refused with the reason.
The answer is kept in this module's slot for the process: a construction pays one slot fetch and one acquire load in a
Metal library, a call of a state or of a planned function nothing, and every other library compiles it to nothing.

SECOND BINARY: this module is compiled into every C library (CPU and GPU columns, the single library and the front of a
split build). Its one piece of state is the named slot `MojolearnColumnForwardV3`; only a GPU library writes it (the
CPU library never opens anything), each target's part only by the libraries that forward to it, under the slot's
lock, so two copies in one process agree (a fast and an identical GPU library of one column, both loaded, share it:
the identical one never forwards to itself, and the CPU target's part is the same file for both).

Cost: once per process (the open), once per forwarded entry per process (the symbol), one compare per call of a GPU
library's state, nothing in a CPU library. Serial by nature: the open and the symbol lookups are metadata steps of
one call each, with no independent units to split.
"""
from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle, c_int, external_call
from std.sys import stderr
from std.sys.info import CompilationTarget
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_wait_lock, shared_slot_unlock
from core.device_route import DEVICE_CPU, DEVICE_GPU, VENDOR_CPU, VENDOR_METAL
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE, member_route_column_name,
    MEMBER_ROUTE_SABOTAGE_CPU_SELF, MEMBER_ROUTE_CPU_FORWARD_TEXT,
)
from core.package_version_read import schema_hash  # this library's schema word, read at run time (no generated module)
# lane meta-cross (wave 6): the process-wide last-refusal slot, read by `column_forward_clone` / `column_forward_free`
# below (a nested META of the other library, ensemble/meta_admit.mojo). Lane final-core: core imports nothing from the
# C layer: the slot moved to core/last_error.mojo, and the C interface's version is COLUMN_FORWARD_ABI_VERSION below
from core.last_error import last_error_get, last_error_store

#: The library word (core/member_state_table.mojo MEMBER_STATE_LIBRARY) of the CPU column's library: device CPU,
#: vendor CPU, identical (the host column is identical only).
comptime COLUMN_FORWARD_CPU_LIBRARY = (DEVICE_CPU * 4 + VENDOR_CPU) * 2 + 1
#: The library word of THIS column's identical library (device and vendor this library's, mode identical): the
#: forward target of a fast GPU library's `identical` requests (module note THE IDENTICAL LIBRARY BESIDE A FAST ONE).
comptime COLUMN_FORWARD_IDENTICAL_LIBRARY = (MEMBER_ROUTE_DEVICE * 4 + MEMBER_ROUTE_VENDOR) * 2 + 1
#: This library's own word (the formula of core/member_state_table.mojo MEMBER_STATE_LIBRARY, kept here so this module
#: stays a leaf): a state with it is never forwarded.
comptime _OWN_LIBRARY = (MEMBER_ROUTE_DEVICE * 4 + MEMBER_ROUTE_VENDOR) * 2 + MEMBER_ROUTE_MODE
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
# The C entries' types by arity (every word an int64; the form of core/native_descriptor_abi.mojo NativeDescriptorCall)
comptime _C0 = def() thin abi("C") -> Int
comptime _C2 = def(Int, Int) thin abi("C") -> Int
comptime _C3 = def(Int, Int, Int) thin abi("C") -> Int
comptime _C4 = def(Int, Int, Int, Int) thin abi("C") -> Int
comptime _C5 = def(Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C6 = def(Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C7 = def(Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C8 = def(Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C9 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C10 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C11 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C13 = def(Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int) thin abi("C") -> Int
comptime _C16 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
) thin abi("C") -> Int
comptime _C21 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
) thin abi("C") -> Int
comptime _C23 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int,
) thin abi("C") -> Int
comptime _C27 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int, Int, Int, Int, Int,
) thin abi("C") -> Int
comptime _C36 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
) thin abi("C") -> Int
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
comptime _ColumnPtr = UnsafePointer[ColumnForward, MutUntrackedOrigin]


@always_inline
def column_forward_owned(library: Int) -> Bool:
    """Whether a state whose entry names `library` (its MEMBER_STATE_LIBRARY) belongs to a library this GPU library
    forwards to (the CPU column's, or, in a fast library, this column's identical one): the call is then forwarded.
    ONE compare for a state of this library; False at compile time in the CPU library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        if library == _OWN_LIBRARY:
            return False
        comptime if MEMBER_ROUTE_MODE == 0:
            return library == COLUMN_FORWARD_CPU_LIBRARY or library == COLUMN_FORWARD_IDENTICAL_LIBRARY
        else:
            return library == COLUMN_FORWARD_CPU_LIBRARY


@always_inline
def column_forward_target(library: Int) -> Int:
    """The forward target of a state `column_forward_owned` answered True for: COLUMN_FORWARD_IDENTICAL for this
    column's identical library's state (a fast library only), else COLUMN_FORWARD_CPU. Forwarded calls only."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_MODE == 0:
        if library == COLUMN_FORWARD_IDENTICAL_LIBRARY:
            return COLUMN_FORWARD_IDENTICAL
    return COLUMN_FORWARD_CPU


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
    while i < 4096 and p[i] != 0:  # small-loop(bytes of one path, once per process)
        bytes.append(p[i])
        i += 1
    var text = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return text^


def _own_path() raises -> String:
    """The file this library was loaded from (dladdr of `_column_forward_anchor`)."""
    var anchor: _AnchorCall = _column_forward_anchor
    var code = UnsafePointer(to=anchor).bitcast[Int]()[]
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


def _identical_file_name(own: String) raises -> String:
    """This column's identical library's file name: this (fast) library's own file name with its mode word `_fast`
    changed to `_identical` (libmojolearn_core_<target>_fast.<ext> -> libmojolearn_core_<target>_identical.<ext>)."""
    var slash = own.rfind("/")
    var name = String(own[byte=slash + 1:]) if slash >= 0 else own.copy()
    var at = name.rfind("_fast")
    if at < 0:
        raise Error("RuntimeError: mojolearn core: numeric_mode='identical' runs in this column's identical library, "
            + "and this fast library's file name (" + name + ") has no '_fast' word to name it by")
    return String(name[byte=0:at]) + "_identical" + String(name[byte=at + 5:])


def _what(target: Int) -> String:
    """The request a target serves, for the refusal words."""
    if target == COLUMN_FORWARD_IDENTICAL:
        return String("numeric_mode='identical' runs in this column's identical library")
    return String("device='cpu' runs in the CPU column's library")


def _open_library(path: String, directory: String, target: Int) raises -> OwnedDLHandle:
    """dlopen of a target library at `path`, RTLD_NOW | RTLD_LOCAL; a failure names the file and the directory it
    was looked for in."""
    var flags = 2  # RTLD_NOW | RTLD_LOCAL (Linux RTLD_LOCAL is 0)
    comptime if CompilationTarget.is_macos():
        flags = 2 | 4
    try:
        return OwnedDLHandle(path, flags=flags)
    except problem:
        if target == COLUMN_FORWARD_IDENTICAL:
            raise Error("RuntimeError: mojolearn core: " + _what(target) + ", which this fast "
                + member_route_column_name() + " library loads from its own directory: " + path + " could not be "
                + "loaded (" + String(problem) + "). Install the identical-mode library of the same Mojolearn "
                + "version for this device in " + directory + ", or leave numeric_mode=None")
        raise Error("RuntimeError: mojolearn core: device='cpu' runs in the CPU library " + _cpu_file_name()
            + ", which this " + member_route_column_name() + " library loads from its own directory: " + path
            + " could not be loaded (" + String(problem) + "). Install the CPU library " + _cpu_file_name()
            + " of the same Mojolearn version in " + directory + ", or leave device=None to "
            + "run on this library's device")


def _symbol(library: OwnedDLHandle, name: String, path: String) raises -> Int:
    var found = library.get_symbol[UInt8](name)
    if not found:
        raise Error("RuntimeError: mojolearn core: " + path + " has no entry " + name + ": it is not a Mojolearn core "
            + "library of this version")
    return Int(found.value())


def _call0(address: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C0]()[]
    _ = word
    return callee()


def _open(slot: _ColumnPtr, abi_version: Int, target: Int) raises:
    """Open and check a target's library (module note OPENING). Under the slot's lock, once per process per target.
    Its handle is appended to `libraries` (never closed) and `opened[target]` names it."""
    var own = _own_path()
    var directory = _directory_of(own)
    var path = directory + "/" + (_identical_file_name(own) if target == COLUMN_FORWARD_IDENTICAL else _cpu_file_name())
    var library = _open_library(path, directory, target)
    var words = List[Int](length=3, fill=-1)
    _ = column_call3(_symbol(library, String("mojolearn_core_column"), path), Int(words.unsafe_ptr()),
                     Int(words.unsafe_ptr()) + 8, Int(words.unsafe_ptr()) + 16)
    var device = words[0]
    var vendor = words[1]
    var mode = words[2]
    _ = words
    var right = device == DEVICE_CPU and vendor == VENDOR_CPU
    if target == COLUMN_FORWARD_IDENTICAL:
        right = device == MEMBER_ROUTE_DEVICE and vendor == MEMBER_ROUTE_VENDOR and mode == 1
    if not right:
        raise Error("RuntimeError: mojolearn core: " + _what(target) + ", and " + path + " is not it (it reports "
            + "device " + String(device) + ", vendor " + String(vendor) + ", mode " + String(mode) + "); install the "
            + "library built with this one there")
    var abi = _call0(_symbol(library, String("mojolearn_core_abi_version"), path))
    var schema = _call0(_symbol(library, String("mojolearn_core_schema_hash"), path))
    var own_schema = schema_hash()  # THIS library's front's word (never the other library's), once per opening
    if abi != abi_version or schema != own_schema:
        raise Error("RuntimeError: mojolearn core: " + _what(target) + ", and " + path
            + " was built from another version of Mojolearn (C interface " + String(abi) + ", schema " + String(schema)
            + "; this " + member_route_column_name() + " library: " + String(abi_version) + ", " + String(own_schema)
            + "); install the library built with this one there")
    slot[].opened[target] = len(slot[].libraries)
    slot[].libraries.append(library^)


def _ensure_open(slot: _ColumnPtr, abi_version: Int, target: Int) raises:
    """A target's library open (under the slot's lock, held by the caller), or its kept refusal raised."""
    var state = Int(slot[].state[target])
    if state == _OPEN:
        return
    if state == _REFUSED:
        raise Error(slot[].refusals[target])
    try:
        _open(slot, abi_version, target)
        slot[].state[target] = Int64(_OPEN)
    except problem:
        slot[].refusals[target] = String(problem)
        slot[].state[target] = Int64(_REFUSED)
        raise problem^


def column_forward_entry(which: Int, name: StaticString, abi_version: Int,
                         target: Int = COLUMN_FORWARD_CPU) raises -> Int:
    """The address of a target library's C entry `name` (forwarded entry number `which`, 0 .. COLUMN_FORWARD_SLOTS
    - 1, the C root's; `target` COLUMN_FORWARD_CPU or, in a fast GPU library, COLUMN_FORWARD_IDENTICAL): the library
    opened at the first forwarded call of the process, the symbol at the first call of that entry (under the slot's
    lock); afterwards one acquire load. Refused in words when the library is not beside this one, or is of another
    column, mode or build (module note OPENING)."""
    if which < 0 or which >= COLUMN_FORWARD_SLOTS or target < 0 or target >= _TARGETS:
        raise Error("RuntimeError: mojolearn core: no forwarded entry " + String(which) + " of target "
            + String(target))
    comptime if MEMBER_ROUTE_MODE != 0:
        if target == COLUMN_FORWARD_IDENTICAL:
            raise Error("RuntimeError: mojolearn core: only a fast library forwards to its column's identical library")
    var slot = _SLOT.get_or_create_ptr()
    var word = rebind[_WordPtr](slot[].entries.unsafe_ptr()) + (target * COLUMN_FORWARD_SLOTS + which)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if address != 0:
        return address
    var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
        if address == 0:
            _ensure_open(slot, abi_version, target)
            address = _symbol(slot[].libraries[slot[].opened[target]], String(name), _what(target))
            Atomic.store[ordering=Ordering.RELEASE](word, Int64(address))
    finally:
        shared_slot_unlock(lock)
    return address


def column_forward_available(abi_version: Int) -> Bool:
    """Whether the CPU column's library is beside this GPU library and opens (a capability question: the devices a
    library serves). False in the CPU library. Once per question; the open is kept. (The slot's first creation may
    raise: the question then answers False, with `column_forward_cpu_refusal`'s words; compile round 2026-12-10.)"""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    return column_forward_cpu_refusal(abi_version).byte_length() == 0


def column_forward_cpu_refusal(abi_version: Int) -> String:
    """Empty when the CPU column's library is beside this GPU library and opens, else the words of its refusal (which
    file was looked for, and where; the open's kept refusal). Empty in the CPU library (it forwards nothing). Asked by
    `column_forward_available` and by the verify before a lane of the CPU route (core/verify_run.mojo `_outcome_run`);
    once per question, the open kept."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return String("")
    try:
        var slot = _SLOT.get_or_create_ptr()
        var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        var words = String("")
        try:
            _ensure_open(slot, abi_version, COLUMN_FORWARD_CPU)
        except problem:
            words = String(problem)
        shared_slot_unlock(lock)
        return words^
    except problem:
        return String(problem)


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
        var word = rebind[_WordPtr](slot[].state.unsafe_ptr()) + _METAL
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
    """THE METAL RULE at a construction's route and a function's plan (module note A METAL LIBRARY ON A MAC THAT CANNOT
    RUN IT): "" in every library but a Metal one, and there when Metal can run it. Otherwise no device named
    (MEMBER_ROUTE_DEVICE_DEFAULT) answers the device='cpu' words, on which the C entries forward the call to the CPU
    library, and device='gpu', or a fast library, the reason. device='cpu' and, in a fast library, `mode` identical
    are "" here: the request rule's own words forward them. Once per construction, load or function plan."""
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


def column_forward_identical_available(abi_version: Int) -> Bool:
    """Whether this column's identical library is beside this FAST GPU library and opens (the modes a library serves:
    `identical` too, forwarded). False in the CPU library and in an identical library. Once per question."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_MODE != 0:
        return False
    try:  # (the slot's first creation may raise: a capability question then answers False; compile round 2026-12-10)
        var slot = _SLOT.get_or_create_ptr()
        var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
        shared_slot_lock(lock)
        var ok = True
        try:
            _ensure_open(slot, abi_version, COLUMN_FORWARD_IDENTICAL)
        except:
            ok = False
        shared_slot_unlock(lock)
        return ok
    except:
        return False


def column_forward_named_cpu(n: Int, keys: Int, kinds: Int, texts: Int) -> Bool:
    """Whether a call's named values ask `device='cpu'` (a TEXT value "cpu" under the key "device"): read only on a
    refused call of a GPU library (the C root's construction and function entries), never on the success path. A
    scan of the call's few keys; False in the CPU library and for positional values (keys NULL)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST or MEMBER_ROUTE_SABOTAGE_CPU_SELF:
        return False  # (MEMBER_ROUTE_SABOTAGE_CPU_SELF: the planted fault ignores the forward; off in every build)
    return column_forward_named_device(n, keys, kinds, texts) == "cpu"


def column_forward_named_device(n: Int, keys: Int, kinds: Int, texts: Int) -> String:
    """The TEXT value a call's named values give under the key "device" ("" when absent, not TEXT, or keys NULL): the
    one reader of it from the caller's words (`column_forward_named_cpu`; lane final-core: the C root's META
    construction and set_params read it for the old package's member device rule,
    core/meta_nested_device.mojo `meta_nested_device_check`). A scan of the call's few keys, once per such call."""
    if n <= 0 or keys == 0 or kinds == 0 or texts == 0:
        return String("")
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    var text_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)
    for i in range(n):  # small-loop(the call's named values)
        if (Int(kind_words[i]) & 63) != 3 or key_words[i] == 0 or text_words[i] == 0:  # 3: MOJOLEARN_VALUE_TEXT
            continue
        if _c_text(key_words[i]) == "device":
            return _c_text(text_words[i])
    return String("")


# ---- THE NESTED META OF THE OTHER LIBRARY (lane meta-cross, wave 6; AGENTS.md part 4 "No release without CPU and GPU
# working"): a meta-estimator of THIS library holding a meta-estimator the other library made (a GPU Pipeline holding a
# Pipeline made with device='cpu') keeps its own unfitted copy of it IN THAT LIBRARY, made and freed only through that
# library's C entries (ensemble/meta_admit.mojo `meta_nested_of_state`, ensemble/ensemble_member.mojo
# `meta_plan_clone` / `meta_plan_release`): no plan store entry crosses libraries and each library frees only what it
# made. The entry numbers are the C root's own (capi/mojolearn_core_capi.mojo `_FW_FREE` = 2, `_FW_CLONE` = 34): one
# number, one name, so the address cache is shared with the C root's forwards. What crosses: handles and int64 words.

#: The C root's forwarded entry numbers of mojolearn_member_free and mojolearn_estimator_clone (`_FW_FREE`, `_FW_CLONE`
#: are these names: capi/mojolearn_core_capi.mojo, lane final-core).
comptime COLUMN_FORWARD_FREE_ENTRY = 2
comptime COLUMN_FORWARD_CLONE_ENTRY = 34
#: The C interface's version the forwarded clone / free open the other library with (lane final-core: core imports
#: nothing from capi/). It mirrors capi/capi_abi.mojo CAPI_ABI_VERSION; the C root asserts the two equal at compile
#: time (`_fwd`), so an ABI bump that misses this line fails the build in words.
comptime COLUMN_FORWARD_ABI_VERSION = 17
#: A C entry's success answer (capi/capi_abi.mojo CAPI_OK; asserted beside the version).
comptime COLUMN_FORWARD_OK = 0


def _last_refusal() -> String:
    """The calling thread's last refusal (the one process-wide slot every library writes, core/last_error.mojo), as
    the forwarded call left it. Refusal path only."""
    var length = last_error_get(0, 0)
    var bytes = List[UInt8](length=length + 1, fill=UInt8(0))
    _ = last_error_get(Int(bytes.unsafe_ptr()), len(bytes))
    var text = _c_text(Int(bytes.unsafe_ptr()))
    _ = len(bytes)  # read through its address above
    return text^


def column_forward_clone(library: Int, state: Int) raises -> Int:
    """scikit-learn's clone of C state `state`, made BY THE LIBRARY THAT MADE IT (`library`, its MEMBER_STATE_LIBRARY
    word: the CPU column's library, or in a fast GPU library this column's identical one): that library's
    mojolearn_estimator_clone (a META: its settings hand-over, core/member_meta_archive.mojo `meta_clone`, run there).
    Answers the new state's handle, a state of that library: free it with `column_forward_free`. Refused in words for a
    state of a library this one does not forward to, and in the clone's own words. Once per nested foreign META per
    construction or clone of the META holding it."""
    if not column_forward_owned(library):
        raise Error("RuntimeError: mojolearn core: state " + String(state) + " was made by a library this "
            + member_route_column_name() + " library does not forward to (library word " + String(library) + ")")
    var address = column_forward_entry(COLUMN_FORWARD_CLONE_ENTRY, "mojolearn_estimator_clone",
                                       COLUMN_FORWARD_ABI_VERSION, column_forward_target(library))
    var words = List[Int64](length=2, fill=Int64(0))  # *family, *clone
    var rc = column_call3(address, state, Int(words.unsafe_ptr()), Int(words.unsafe_ptr()) + 8)
    var made = Int(words[1])
    _ = len(words)  # written through its address above
    if rc != COLUMN_FORWARD_OK:
        raise Error(_last_refusal())
    return made


#: The C root's forwarded entry number of mojolearn_member_fit (capi/mojolearn_core_capi.mojo `_FW_FIT`).
comptime COLUMN_FORWARD_FIT_ENTRY = 7


def column_forward_fit(library: Int, family: Int, state: Int, x: Int, rows: Int, cols: Int, x_dtype: Int, y: Int,
                       y_dtype: Int, classes: Int) raises:
    """A plain FIT of C state `state` (member `family`) BY THE LIBRARY THAT MADE IT (`library`), through its
    mojolearn_member_fit: X a dense rows x cols host buffer of `x_dtype`, y `rows` values of `y_dtype` (`classes` the
    fit's y role word: 0 targets, a code count, or MOJOLEARN_CLASSES_LABELS for labels it encodes itself), no weights,
    keywords or fit output. That library's own fit runs whole (its fit-time admission included), as its user's fit of
    a clone would. Refused in words for a library this one does not forward to, and in the fit's own words (lane
    w37-audit: an IterativeImputer step over a search or a carrier of a search another library made,
    x_prep/iterimp_run.mojo `iterimp_foreign_step`). Once per such imputation step."""
    if not column_forward_owned(library):
        raise Error("RuntimeError: mojolearn core: state " + String(state) + " was made by a library this "
            + member_route_column_name() + " library does not forward to (library word " + String(library) + ")")
    var address = column_forward_entry(COLUMN_FORWARD_FIT_ENTRY, "mojolearn_member_fit", COLUMN_FORWARD_ABI_VERSION,
                                       column_forward_target(library))
    var rc = column_call27(address, family, state, x, rows, cols, x_dtype, y, rows, 1, y_dtype, 0, 0, 0, classes, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    if rc != COLUMN_FORWARD_OK:
        raise Error(_last_refusal())


#: The C root's forwarded entry number of mojolearn_estimator_set_params (capi/mojolearn_core_capi.mojo `_FW_SET_PARAMS`).
comptime COLUMN_FORWARD_SET_PARAMS_ENTRY = 36


def column_forward_set_seeds(library: Int, state: Int, names: List[String], seeds: List[Int64]) raises:
    """set_params(name=seed, ...) of C state `state` BY THE LIBRARY THAT MADE IT (`library`), through its
    mojolearn_estimator_set_params, each value an INT: the seeds a meta-estimator of this library drew for a nested
    estimator of the other one (core/member_state_ops.mojo `_seed_into`). Refused in words for a library this one does
    not forward to, and in that set_params' own words. Once per such nested estimator per fit."""
    if not column_forward_owned(library):
        raise Error("RuntimeError: mojolearn core: state " + String(state) + " was made by a library this "
            + member_route_column_name() + " library does not forward to (library word " + String(library) + ")")
    var address = column_forward_entry(COLUMN_FORWARD_SET_PARAMS_ENTRY, "mojolearn_estimator_set_params",
                                       COLUMN_FORWARD_ABI_VERSION, column_forward_target(library))
    var n = len(names)
    var texts = List[List[UInt8]](capacity=n)
    var keys = List[Int](capacity=n)
    for k in range(n):  # small-loop(the seed parameters of one estimator: one to a few)
        var held = List[UInt8](capacity=names[k].byte_length() + 1)
        for b in names[k].as_bytes():  # small-loop(one parameter name's bytes)
            held.append(b)
        held.append(UInt8(0))
        texts.append(held^)
    for k in range(n):  # small-loop(the same: the addresses, read once every text is in its place)
        keys.append(Int(texts[k].unsafe_ptr()))
    var kinds = List[Int64](length=n, fill=Int64(0))  # MOJOLEARN_VALUE_INT
    var numbers = List[Float64](length=n, fill=0.0)
    var rc = column_call9(address, state, n, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()),
                          Int(numbers.unsafe_ptr()), Int(seeds.unsafe_ptr()), 0, 0, 0)
    _ = len(texts)  # read through the addresses above, as the lists below
    _ = len(keys)
    _ = len(kinds)
    _ = len(numbers)
    _ = len(seeds)
    if rc != COLUMN_FORWARD_OK:
        raise Error(_last_refusal())


def column_forward_free(library: Int, family: Int, state: Int):
    """Free C state `state` (member `family`) in the library that made it (`library`: a word `column_forward_owned`
    answers True for), through its mojolearn_member_free; the calling thread's last refusal is kept as it was. Never
    raises (a release path). Once per nested foreign META per release."""
    if state == 0 or not column_forward_owned(library):
        return
    var kept = _last_refusal()
    try:
        var address = column_forward_entry(COLUMN_FORWARD_FREE_ENTRY, "mojolearn_member_free",
                                           COLUMN_FORWARD_ABI_VERSION, column_forward_target(library))
        _ = column_call2(address, family, state)
    except:
        pass
    if kept.byte_length() > 0:
        last_error_store(kept^)  # (already classed when it was first stored)


# ---- THE NESTED META OF THE OTHER LIBRARY, SAVED AND LOADED BY ITS LIBRARY (lane meta-rest, wave 6; the design of lane
# meta-cross's "FOR orchestrator 2"): a meta-estimator of THIS library whose nested meta-estimator the other library
# made is cloned, pickled, saved and loaded with that nested estimator's bytes written and read BY THAT LIBRARY
# (core/member_meta_archive.mojo THE FOREIGN CHILD): its model file (mojolearn_model_save / _load) for a fitted nested
# state, its state blob (mojolearn_state_save / _load) for the nested estimator's settings. The entry numbers are the C
# root's (capi/mojolearn_core_capi.mojo `_FW_MODEL_SAVE` .. `_FW_STATE_LOAD` are these names), so the address cache
# keeps one number per name. What crosses: handles, int64 words and a byte buffer the caller owns.

#: The C root's forwarded entry numbers of mojolearn_model_save, mojolearn_model_load, mojolearn_state_save and
#: mojolearn_state_load.
comptime COLUMN_FORWARD_MODEL_SAVE_ENTRY = 17
comptime COLUMN_FORWARD_MODEL_LOAD_ENTRY = 18
comptime COLUMN_FORWARD_STATE_SAVE_ENTRY = 19
comptime COLUMN_FORWARD_STATE_LOAD_ENTRY = 20
#: MOJOLEARN_DEVICE_DEFAULT (core/device_route.mojo's words; restated so this module stays a leaf): a forwarded load
#: makes the state on the device its own saved `device` setting names.
comptime _DEVICE_DEFAULT = 2


def column_forward_bytes(library: Int, which: Int, family: Int, state: Int) raises -> List[UInt8]:
    """The bytes of C state `state` (member `family`) written BY THE LIBRARY THAT MADE IT (`library`: a word
    `column_forward_owned` answers True for): `which` COLUMN_FORWARD_MODEL_SAVE_ENTRY (its model file, a fitted state)
    or COLUMN_FORWARD_STATE_SAVE_ENTRY (its state blob: settings, and the fit when it holds one), by that entry's
    two-call protocol (the sizing call keeps the bytes on the state's record, the copy call writes them). Refused in
    the forwarded call's words. Once per nested foreign META per save or clone."""
    if not column_forward_owned(library):
        raise Error("RuntimeError: mojolearn core: state " + String(state) + " was made by a library this "
            + member_route_column_name() + " library does not forward to (library word " + String(library) + ")")
    if which != COLUMN_FORWARD_STATE_SAVE_ENTRY and which != COLUMN_FORWARD_MODEL_SAVE_ENTRY:
        raise Error("RuntimeError: mojolearn core: no forwarded save entry " + String(which))
    var address = 0
    if which == COLUMN_FORWARD_STATE_SAVE_ENTRY:
        address = column_forward_entry(which, "mojolearn_state_save", COLUMN_FORWARD_ABI_VERSION,
                                       column_forward_target(library))
    else:
        address = column_forward_entry(which, "mojolearn_model_save", COLUMN_FORWARD_ABI_VERSION,
                                       column_forward_target(library))
    var length = List[Int64](length=1, fill=Int64(0))
    var rc = column_call5(address, family, state, 0, 0, Int(length.unsafe_ptr()))
    if rc != COLUMN_FORWARD_OK:
        raise Error(_last_refusal())
    var n = Int(length[0])
    var bytes = List[UInt8](length=n if n > 0 else 0, fill=UInt8(0))
    rc = column_call5(address, family, state, Int(bytes.unsafe_ptr()), len(bytes), Int(length.unsafe_ptr()))
    _ = len(length)  # written through its address above
    if rc != COLUMN_FORWARD_OK:
        raise Error(_last_refusal())
    return bytes^


def column_forward_load(library: Int, which: Int, bytes: Int, length: Int) raises -> Int:
    """A C state made BY LIBRARY `library` (a word `column_forward_owned` answers True for) from `length` bytes at
    `bytes` (borrowed for the call): `which` COLUMN_FORWARD_MODEL_LOAD_ENTRY (a model file) or
    COLUMN_FORWARD_STATE_LOAD_ENTRY (a state blob, any class), on the device its own saved setting names. Answers the
    handle, a state of that library: free it with `column_forward_free`. Refused in the forwarded call's words. Once
    per nested foreign META per load or clone."""
    if not column_forward_owned(library):
        raise Error("RuntimeError: mojolearn core: the bytes name library word " + String(library) + ", which this "
            + member_route_column_name() + " library does not forward to")
    var words = List[Int64](length=2, fill=Int64(0))  # *family, *state
    var rc = 0
    if which == COLUMN_FORWARD_STATE_LOAD_ENTRY:
        var address = column_forward_entry(which, "mojolearn_state_load", COLUMN_FORWARD_ABI_VERSION,
                                           column_forward_target(library))
        rc = column_call6(address, bytes, length, _DEVICE_DEFAULT, 0, Int(words.unsafe_ptr()),
                          Int(words.unsafe_ptr()) + 8)
    elif which == COLUMN_FORWARD_MODEL_LOAD_ENTRY:
        var address = column_forward_entry(which, "mojolearn_model_load", COLUMN_FORWARD_ABI_VERSION,
                                           column_forward_target(library))
        rc = column_call5(address, bytes, length, _DEVICE_DEFAULT, Int(words.unsafe_ptr()),
                          Int(words.unsafe_ptr()) + 8)
    else:
        raise Error("RuntimeError: mojolearn core: no forwarded load entry " + String(which))
    var made = Int(words[1])
    _ = len(words)  # written through its address above
    if rc != COLUMN_FORWARD_OK:
        raise Error(_last_refusal())
    return made


def column_forward_library_words(library: Int) -> String:
    """What library word `library` names, for a refusal's words (a saved file's nested estimator of a library this one
    cannot reach): the CPU column's, this column's identical one, or the word itself. Refusal path only."""
    if library == COLUMN_FORWARD_CPU_LIBRARY:
        return String("the CPU column's library (") + _cpu_file_name() + ")"
    if library == COLUMN_FORWARD_IDENTICAL_LIBRARY:
        return String("this column's identical library")
    return String("a Mojolearn library this one does not know (library word ") + String(library) + ")"


# ---- the calls through a forwarded entry's address, one per arity of the C entries forwarded (every word an int64)


def column_call2(address: Int, a0: Int, a1: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C2]()[]
    _ = word
    return callee(a0, a1)


def column_call3(address: Int, a0: Int, a1: Int, a2: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C3]()[]
    _ = word
    return callee(a0, a1, a2)


def column_call4(address: Int, a0: Int, a1: Int, a2: Int, a3: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C4]()[]
    _ = word
    return callee(a0, a1, a2, a3)


def column_call5(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C5]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4)


def column_call6(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C6]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5)


def column_call7(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C7]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6)


def column_call8(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C8]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7)


def column_call9(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int,
                 a8: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C9]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8)


def column_call10(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C10]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9)


def column_call11(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C11]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10)


def column_call13(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int, a11: Int, a12: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C13]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12)


# (Deleted by the audit of lane behind-c-a: column_call20 and its _C20, the 20-argument forward of
# mojolearn_member_call; that entry forwards to the named call's body, whose CPU forward is column_call36.)
def column_call16(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int, a11: Int, a12: Int, a13: Int, a14: Int, a15: Int) -> Int:
    # audit r8-cpp-rust: mojolearn_function_outputs (the sizing question) forwarded as the call is
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C16]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15)


def column_call21(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int, a11: Int, a12: Int, a13: Int, a14: Int, a15: Int, a16: Int, a17: Int, a18: Int,
                  a19: Int, a20: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C21]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20)


def column_call23(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int, a11: Int, a12: Int, a13: Int, a14: Int, a15: Int, a16: Int, a17: Int, a18: Int,
                  a19: Int, a20: Int, a21: Int, a22: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C23]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20,
                  a21, a22)


def column_call27(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int, a11: Int, a12: Int, a13: Int, a14: Int, a15: Int, a16: Int, a17: Int, a18: Int,
                  a19: Int, a20: Int, a21: Int, a22: Int, a23: Int, a24: Int, a25: Int, a26: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C27]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20,
                  a21, a22, a23, a24, a25, a26)


def column_call36(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int, a11: Int, a12: Int, a13: Int, a14: Int, a15: Int, a16: Int, a17: Int, a18: Int,
                  a19: Int, a20: Int, a21: Int, a22: Int, a23: Int, a24: Int, a25: Int, a26: Int, a27: Int, a28: Int,
                  a29: Int, a30: Int, a31: Int, a32: Int, a33: Int, a34: Int, a35: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C36]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20,
                  a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31, a32, a33, a34, a35)
