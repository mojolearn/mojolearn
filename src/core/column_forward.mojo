# SPDX-License-Identifier: Apache-2.0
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

SECOND BINARY: this module is compiled into every C library (CPU and GPU columns, the single library and the front of a
split build). Its one piece of state is the named slot `MojolearnColumnForwardV1`; only a GPU library writes it (the
CPU library never opens itself), so two copies in one process agree.

Cost: once per process (the open), once per forwarded entry per process (the symbol), one compare per call of a GPU
library's state, nothing in a CPU library. Serial by nature: the open and the symbol lookups are metadata steps of
one call each, with no independent units to split.
"""
from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle, c_int, external_call
from std.sys.info import CompilationTarget
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.device_route import DEVICE_CPU, VENDOR_CPU
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, member_route_column_name
from core.member_schema_table import SCHEMA_HASH

#: The library word (core/member_state_table.mojo MEMBER_STATE_LIBRARY) of the CPU column's library: device CPU,
#: vendor CPU, identical (the host column is identical only).
comptime COLUMN_FORWARD_CPU_LIBRARY = (DEVICE_CPU * 4 + VENDOR_CPU) * 2 + 1
#: Room for the forwarded C entries (the C root numbers its forwarded entries 0 .. COLUMN_FORWARD_SLOTS - 1).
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
comptime _C20 = def(
    Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int,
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
    """The CPU column's library of this process, as a GPU library opened it: `state` _NOT_TRIED / _OPEN / _REFUSED
    (written under `lock`, read with an acquire load), `entries` the forwarded C entries' addresses (0 until resolved),
    `libraries` the dlopen handle (never closed), `refusal` the kept words of a refused open."""
    var lock: List[Int64]
    var state: List[Int64]
    var entries: List[Int64]
    var libraries: List[OwnedDLHandle]
    var refusal: String

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.state = List[Int64](length=1, fill=Int64(_NOT_TRIED))
        self.entries = List[Int64](length=COLUMN_FORWARD_SLOTS, fill=Int64(0))
        self.libraries = List[OwnedDLHandle]()
        self.refusal = String("")


comptime _SLOT = SharedSlot[ColumnForward, "MojolearnColumnForwardV1", 1]
comptime _ColumnPtr = UnsafePointer[ColumnForward, MutUntrackedOrigin]


@always_inline
def column_forward_owned(library: Int) -> Bool:
    """Whether a state whose entry names `library` (its MEMBER_STATE_LIBRARY) is the CPU column's and this is a GPU
    library: the call is then forwarded. One compare in a GPU library; False at compile time in the CPU library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        return library == COLUMN_FORWARD_CPU_LIBRARY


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


def _own_directory() raises -> String:
    """The directory this library was loaded from (dladdr of `_column_forward_anchor`)."""
    var anchor: _AnchorCall = _column_forward_anchor
    var code = UnsafePointer(to=anchor).bitcast[Int]()[]
    _ = anchor
    var info = Array[Int, 4](uninitialized=True)  # Dl_info: dli_fname, dli_fbase, dli_sname, dli_saddr
    var found = external_call["dladdr", c_int](_U8P(unsafe_from_address=code), info.unsafe_ptr())
    if found == 0 or info[0] == 0:
        raise Error("RuntimeError: mojolearn core: device='cpu' runs in the CPU column's library beside this "
            + member_route_column_name() + " library, and this library's own file could not be located (dladdr)")
    var path = _c_text(info[0])
    var slash = path.rfind("/")
    if slash < 0:
        return String(".")
    return String(path[byte=0:slash])


def _cpu_file_name() -> String:
    comptime if CompilationTarget.is_macos():
        return String("libmojolearn_core.dylib")
    else:
        return String("libmojolearn_core.so")


def _open_library(path: String, directory: String) raises -> OwnedDLHandle:
    """dlopen of the CPU column's library at `path`, RTLD_NOW | RTLD_LOCAL; a failure names the file and the
    directory it was looked for in."""
    var flags = 2  # RTLD_NOW | RTLD_LOCAL (Linux RTLD_LOCAL is 0)
    comptime if CompilationTarget.is_macos():
        flags = 2 | 4
    try:
        return OwnedDLHandle(path, flags=flags)
    except problem:
        raise Error("RuntimeError: mojolearn core: device='cpu' runs in the CPU column's library " + _cpu_file_name()
            + ", which this " + member_route_column_name() + " library loads from its own directory: " + path
            + " could not be loaded (" + String(problem) + "). Install the CPU column's library " + _cpu_file_name()
            + " in " + directory + " (the build's tools/ops/capi_build.sh --target host), or leave device=None to "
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


def _open(slot: _ColumnPtr, abi_version: Int) raises:
    """Open and check the CPU column's library (module note OPENING). Under the slot's lock, once per process."""
    var directory = _own_directory()
    var path = directory + "/" + _cpu_file_name()
    var library = _open_library(path, directory)
    var words = List[Int](length=3, fill=-1)
    _ = column_call3(_symbol(library, String("mojolearn_core_column"), path), Int(words.unsafe_ptr()),
                     Int(words.unsafe_ptr()) + 8, Int(words.unsafe_ptr()) + 16)
    var device = words[0]
    var vendor = words[1]
    _ = words
    if device != DEVICE_CPU or vendor != VENDOR_CPU:
        raise Error("RuntimeError: mojolearn core: device='cpu' runs in the CPU column's library, and " + path
            + " is not it (it reports device " + String(device) + ", vendor " + String(vendor) + "); install the CPU "
            + "column's library built with this one there")
    var abi = _call0(_symbol(library, String("mojolearn_core_abi_version"), path))
    var schema = _call0(_symbol(library, String("mojolearn_core_schema_hash"), path))
    if abi != abi_version or schema != SCHEMA_HASH:
        raise Error("RuntimeError: mojolearn core: device='cpu' runs in the CPU column's library, and " + path
            + " was built from another version of Mojolearn (C interface " + String(abi) + ", schema " + String(schema)
            + "; this " + member_route_column_name() + " library: " + String(abi_version) + ", " + String(SCHEMA_HASH)
            + "); install the CPU column's library built with this one there")
    slot[].libraries.append(library^)


def _ensure_open(slot: _ColumnPtr, abi_version: Int) raises:
    """The CPU column's library open (under the slot's lock, held by the caller), or its kept refusal raised."""
    var state = Int(slot[].state[0])
    if state == _OPEN:
        return
    if state == _REFUSED:
        raise Error(slot[].refusal)
    try:
        _open(slot, abi_version)
        slot[].state[0] = Int64(_OPEN)
    except problem:
        slot[].refusal = String(problem)
        slot[].state[0] = Int64(_REFUSED)
        raise problem^


def column_forward_entry(which: Int, name: StaticString, abi_version: Int) raises -> Int:
    """The address of the CPU column's library's C entry `name` (forwarded entry number `which`, 0 ..
    COLUMN_FORWARD_SLOTS - 1, the C root's): the library opened at the first forwarded call of the process, the
    symbol at the first call of that entry (under the slot's lock); afterwards one acquire load. Refused in words when
    the library is not beside this one, or is of another column or build (module note OPENING)."""
    if which < 0 or which >= COLUMN_FORWARD_SLOTS:
        raise Error("RuntimeError: mojolearn core: no forwarded entry " + String(which))
    var slot = _SLOT.get_or_create_ptr()
    var word = rebind[_WordPtr](slot[].entries.unsafe_ptr()) + which
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if address != 0:
        return address
    var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
        if address == 0:
            _ensure_open(slot, abi_version)
            address = _symbol(slot[].libraries[0], String(name), String("the CPU column's library"))
            Atomic.store[ordering=Ordering.RELEASE](word, Int64(address))
    finally:
        shared_slot_unlock(lock)
    return address


def column_forward_available(abi_version: Int) -> Bool:
    """Whether the CPU column's library is beside this GPU library and opens (a capability question: the devices a
    library serves). False in the CPU library. Once per question; the open is kept."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    var slot = _SLOT.get_or_create_ptr()
    var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    var ok = True
    try:
        _ensure_open(slot, abi_version)
    except:
        ok = False
    shared_slot_unlock(lock)
    return ok


def column_forward_named_cpu(n: Int, keys: Int, kinds: Int, texts: Int) -> Bool:
    """Whether a call's named values ask `device='cpu'` (a TEXT value "cpu" under the key "device"): read only on a
    refused call of a GPU library (the C root's construction and function entries), never on the success path. A
    scan of the call's few keys; False in the CPU library and for positional values (keys NULL)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    if n <= 0 or keys == 0 or kinds == 0 or texts == 0:
        return False
    var key_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=keys)
    var kind_words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=kinds)
    var text_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=texts)
    for i in range(n):  # small-loop(the call's named values, refusal path only)
        if Int(kind_words[i]) != 3 or key_words[i] == 0 or text_words[i] == 0:  # 3: MOJOLEARN_VALUE_TEXT
            continue
        if _c_text(key_words[i]) == "device" and _c_text(text_words[i]) == "cpu":
            return True
    return False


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


def column_call20(address: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int, a6: Int, a7: Int, a8: Int,
                  a9: Int, a10: Int, a11: Int, a12: Int, a13: Int, a14: Int, a15: Int, a16: Int, a17: Int, a18: Int,
                  a19: Int) -> Int:
    var word = address
    var callee = UnsafePointer(to=word).bitcast[_C20]()[]
    _ = word
    return callee(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19)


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
