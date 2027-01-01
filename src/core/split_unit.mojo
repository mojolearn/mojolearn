# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPLIT C LIBRARY (lane split-build, 2026-12-08): the core's C library built as ONE FRONT library and FAMILY
UNITS, behind the unchanged C interface (capi/mojolearn_core.h, the same exported mojolearn_* symbols, the same library
name the adapters load). Built only by `tools/ops/capi_build.sh --split` (tools/ops/capi_split.py); the single-unit
build (capi_build.sh without --split) never imports this module and is unchanged.

WHY. One compile of the whole closure (about 3,430 modules) peaks near 93 GiB on one compiler thread; the 16 GB laptop
that builds the Apple (Metal) library was killed at 73 GB. A unit is a separate `mojo build --emit shared-lib -j 1` of
a part of the closure; the Linux box builds the units side by side on its cores.

THE BOUNDARY IS THE ROUTE. Every member call already goes through function pointers resolved ONCE per state (the
`MemberPlan` of core/member_route_resolve.mojo: the member entry and its kernel entries) and every function call
through a `FunctionRoute` resolved once per function per process (core/function_route.mojo `function_plan_at`). The
split moves the route ROWS (core/member_route_rows_*.mojo, core/function_rows_*.mojo and what they import: the members
and kernels) into the units, and gives the front a resolver that asks the unit instead of a compiled-in row
(capi/split/front/core/member_route_resolve.mojo and capi/split/front/core/function_route_rows.mojo, staged over the
originals in a split build only). What a route answers is the same plan, built by the same row statements, so every
later call is the same indirect call through the same kind of pointer: no cost per call is added (Care).

THE UNIT ENTRY. A unit exports ONE symbol, `mjunit_<unit>_v1`, a NativeDescriptorCall (core/native_descriptor_abi.mojo)
answering the SPLIT_OP_* operations below; it exports no mojolearn_* symbol (the build checks both). The front opens a
unit at its first use (dlopen of `libmojolearn_unit_<unit><suffix>` from the directory the front itself was loaded from,
`suffix` being the front's own file name after `libmojolearn_core`: "" + ext for the CPU column, "_sm_89_identical.so"
for a GPU one; never a path from the environment), checks its HELLO words (layout, device, vendor, mode, unit index:
a unit of another column or build is refused in words), and keeps the entry for the process (never closed: plans and
states hold pointers into it). Opening is once per unit per process under the slot's lock, then one acquire load.

ONE PROCESS-WIDE STATE. Every unit compiles in the support code it imports (admission, schema types, stores, host
parallel, device context getters), but every piece of process state lives in a named `SharedSlot`
(core/shared_slot.mojo): one value per NAME in the process-wide table of the one Mojo runtime library
(libKGENCompilerRTShared, a shared library beside the front and the units, loaded once), so the front's code and a
unit's code reading `MojolearnStateTableV..` or a device context slot read the same value. No module of the closure
holds a hand-written `_Global` or exports a symbol (checked 2026-12-08: only capi/mojolearn_core_capi.mojo has
`@export`; only core/shared_slot.mojo names `_Global`). The slot layout word (size and version) stops a process that
mixes units of another build.
"""
from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle, c_int, external_call
from std.sys.info import CompilationTarget
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from core.abi.abi_core import MemberPlan
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_wait_lock, shared_slot_unlock
from core.member_route_rule import (
    MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE,
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal,
)
# GENERATED into the split build's staging directory by tools/ops/capi_split.py from tools/ops/capi_units.json (never
# committed): the unit count, indexes and names ONLY (lane w55-layers, 2026-12-13: this module is in every unit, and
# core/split_unit_map.mojo, which it imported, also holds which unit serves each family and table, so moving one
# family between units re-keyed all 26 libraries; the routing is core/split_unit_map_families.mojo and
# core/split_unit_map_tables.mojo, imported only by the split forms that route)
from core.split_unit_names import SPLIT_UNIT_COUNT, split_unit_name

#: The unit entry's layout (bump with any change of the operations or their words; the structs an address of theirs names are
#: words too: a MemberPlan, a FunctionRoute, autograd/rule_door.mojo's RuleAsk and RuleMade). 2: SPLIT_OP_RULE (lane w1110).
comptime SPLIT_UNIT_LAYOUT = 2
#: HELLO: addresses[0] an Int[5] the unit fills: layout, device, vendor, mode, its unit index. The unit also publishes
#: its late-bound member entries here (core/member_late_entry.mojo), before any route of it is asked.
comptime SPLIT_OP_HELLO = 1
#: REFUSAL: ints family, kind, device, mode, vendor; addresses[0] a String the unit sets to the family's refusal ("").
comptime SPLIT_OP_REFUSAL = 2
#: ROUTE: ints family, kind, device, mode, vendor; addresses[0] a MemberPlan the unit sets to the family's plan.
comptime SPLIT_OP_ROUTE = 3
#: NEW_KIND: ints family, params (address of count Float64 words), count; result the kind (MEMBER_ROUTE_KIND_NONE -1).
comptime SPLIT_OP_NEW_KIND = 4
#: WORDS: ints family, kind; addresses[0] the MemberPlan, [1] the List[Float64] of packed NEW words the unit extends.
comptime SPLIT_OP_WORDS = 5
#: FN_ROUTE: addresses[0] the table name (String), [1] a FunctionRoute the unit sets; result 1 (this unit's table).
comptime SPLIT_OP_FN_ROUTE = 6
#: SEAM (round 2): one of the front's family calls (core/seam_<unit>.mojo: a save, a load, a construction's settings,
#: a schema hook), ints[0] the seam id below, addresses its arguments' and its answer's addresses in the seam's order;
#: result the seam's Int answer when it has one. Each seam is called once per construction, load, save, digest or
#: schema admission (the seam module's note says which), never per call of a fitted model.
comptime SPLIT_OP_SEAM = 7
#: (8 was VERIFY, a verify lane's packed row asked of the unit compiling its table: deleted by lane w591, 2026-12-21;
#: the verify's tables are run-time data the front reads, core/verify_data.mojo, so no unit compiles one)
#: RULE (lane w1110, 2026-12-30; autograd/rule_door.mojo THE RULE INTERFACE): one question about a derivative rule of an
#: operation this unit holds, ints[0] the question (RULE_OP_*), addresses[0] the asker's RuleAsk, [1] its RuleMade, which
#: the unit's rule rows fill (`<family>/rule_rows_<unit>.mojo`). Asked by a unit that holds a session or a deriver
#: (capi/split/front/autograd/rule_rows.mojo), of the units that file names: once per function path per session, once
#: per binding, or on a refusal's path; never per call of a function that records no gradient. A unit that holds no
#: rule is not asked.
comptime SPLIT_OP_RULE = 9
comptime SPLIT_UNIT_OPERATIONS = 10

# the seams (core/seam_neural.mojo, core/seam_language.mojo; their split forms in capi/split/front/core/)
comptime SEAM_SCVI_SETTINGS = 1
comptime SEAM_SCVI_DEVICE_SET = 2
comptime SEAM_SCVI_FILE_BYTES = 3
comptime SEAM_SCVI_ARCHIVE_LOAD = 4
comptime SEAM_SEQUENTIAL_MODEL_BYTES = 5
# (6, SEAM_OPTIM_DEVICE_SET, and 8, SEAM_SCHEDULE_CONFIG_DEVICE: core/seam_nn_optim.mojo's two seams, removed by lane
# w662 with the optimizers' lr_schedule and the schedules' from_config; the numbers stay unused)
comptime SEAM_SCHEMA_HOOK = 7
comptime SEAM_TOK_STATE_MINT = 11
comptime SEAM_BYTE_LM_MODEL_SAVE = 12
comptime SEAM_BYTE_LM_FORMAT_IS = 13
comptime SEAM_BYTE_LM_FROM_CHECKPOINT = 14
comptime SEAM_BYTE_LM_DIGEST = 15
comptime SEAM_VERIFY_GENERATION = 16
comptime SEAM_VERIFY_CAUSAL_LM = 17
#: LanguageModelConfig's schema finish (core/seam_language.mojo; once per construction; lane split-build round 3)
comptime SEAM_BYTE_LM_CONFIG_FINISH = 18

#: Room for the units of one column (tools/ops/capi_split.py refuses a map with more): 192 since 2027-01-01 (130 units are
#: in the map and more are coming). It is the length of the lists of a process-wide slot and nothing else: 16 bytes a unit and
#: section, once a process. A new value moves that slot's name and version (`_UNITS`: V6 with this one).
comptime SPLIT_UNIT_SLOTS = 192
#: One section per library kind, as core/function_route.mojo's plan table: (device * 4 + vendor) * 2 + mode.
comptime SPLIT_SECTIONS = 16
comptime SPLIT_SECTION = (MEMBER_ROUTE_DEVICE * 4 + MEMBER_ROUTE_VENDOR) * 2 + MEMBER_ROUTE_MODE

comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]
comptime _IntPtr = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct SplitUnits(Defaultable, Movable):
    """The opened units of every library of the process: `entries[section * SPLIT_UNIT_SLOTS + unit]` the unit entry's
    address (0 until opened; written once under `lock`, read with an acquire load), `handles` the dlopen handles (never
    closed), `directory` / `suffix` per section: where the front of that section was loaded from and its file suffix."""
    var lock: List[Int64]
    var entries: List[Int64]
    var handles: List[Int]
    var libraries: List[OwnedDLHandle]
    var directory: List[String]
    var suffix: List[String]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.entries = List[Int64](length=SPLIT_SECTIONS * SPLIT_UNIT_SLOTS, fill=Int64(0))
        self.handles = List[Int](length=SPLIT_SECTIONS * SPLIT_UNIT_SLOTS, fill=0)
        self.libraries = List[OwnedDLHandle]()
        self.directory = List[String](length=SPLIT_SECTIONS, fill=String(""))
        self.suffix = List[String](length=SPLIT_SECTIONS, fill=String(""))


comptime _UNITS = SharedSlot[SplitUnits, "MojolearnSplitUnitsV6", 6]
comptime _UnitsPtr = Pointer[SplitUnits, MutUntrackedOrigin]


def _split_anchor(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                  sink: NativeDescriptorError) abi("C") -> Int:
    """A function of THIS image: dladdr of its address names the file this code was loaded from."""
    return 1


@always_inline
def _entry_of(address: Int) -> NativeDescriptorCall:
    """The thin C function at `address` (a dlsym answer) as a NativeDescriptorCall."""
    var word = address
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


@always_inline
def split_code_of(entry: NativeDescriptorCall) -> Int:
    """The code address of a thin C entry (`_entry_of` reversed): what a unit answers when the front asks for one of
    its tables (lane w8-core folded the six copies of capi/split/unit_nbr / unit_prob / unit_trees.mojo,
    pkpd/seam_pkpd_answer.mojo, decomposition/pca_ops_unit.mojo and kernel_methods/seam_km_answer.mojo into this)."""
    var held = entry
    var code = Pointer(to=held).unsafe_bitcast[Int]()[]
    _ = held
    return code


def _c_text(address: Int) -> String:
    """A NUL-ended C text at `address` (a path, a dlerror text), at most 4096 bytes."""
    var out = List[UInt8]()
    if address == 0:
        return String("")
    var p = _U8P(unsafe_from_address=address)
    var i = 0
    while i < 4096 and p[unsafe_offset=i] != 0:  # small-loop(bytes of one path, once per unit per process)
        out.append(p[unsafe_offset=i])
        i += 1
    var text = String(StringSlice(unsafe_from_utf8=Span(out)))  # training/byte_lm_member.mojo `_text_of_bytes`'s form
    _ = len(out)
    return text^


def _split_locate(slot: _UnitsPtr) raises:
    """Where this image was loaded from (dladdr), kept for its section: the directory, and the suffix its units carry
    (the file name after `libmojolearn_core`, or after `libmojolearn_unit_<unit>` when a unit is the first image of
    its section to open one). Once per section per process, under the slot's lock."""
    var anchor: NativeDescriptorCall = _split_anchor
    var code = Pointer(to=anchor).unsafe_bitcast[Int]()[]
    _ = anchor
    var info = Array[Int, 4](uninitialized=True)  # Dl_info: dli_fname, dli_fbase, dli_sname, dli_saddr
    var found = external_call["dladdr", c_int](_U8P(unsafe_from_address=code), info.unsafe_ptr())
    if found == 0 or info[0] == 0:
        raise Error("RuntimeError: mojolearn core: the C library's own file could not be located (dladdr): its family "
            + "units are loaded from its directory")
    var path = _c_text(info[0])
    var slash = path.rfind("/")
    var directory = String(".")
    var name = path
    if slash >= 0:
        directory = String(path[byte=0:slash])
        name = String(path[byte=slash + 1 : path.byte_length()])
    var suffix = String("")
    if name.startswith("libmojolearn_core"):
        suffix = String(name[byte=17 : name.byte_length()])
    elif name.startswith("libmojolearn_unit_"):
        # a unit's own name has no '_' (tools/ops/capi_split.py refuses one that has): the suffix starts at the next
        # '_' or '.' after the prefix
        var at = 18
        var bytes = name.as_bytes()
        while at < len(bytes) and bytes[at] != UInt8(ord("_")) and bytes[at] != UInt8(ord(".")):  # small-loop(bytes of one name)
            at += 1
        suffix = String(name[byte=at : name.byte_length()])
    else:
        raise Error("RuntimeError: mojolearn core: the split C library's file '" + name + "' is not named "
            + "libmojolearn_core*: its family units cannot be named")
    slot[].directory[SPLIT_SECTION] = directory^
    slot[].suffix[SPLIT_SECTION] = suffix^


def _split_unit_open(slot: _UnitsPtr, unit: Int) raises -> Int:
    """Open unit `unit` of this section: dlopen, dlsym `mjunit_<unit>_v1`, HELLO and its words checked. Under the
    slot's lock, once per unit per process; returns the entry's address."""
    if slot[].directory[SPLIT_SECTION].byte_length() == 0:
        _split_locate(slot)
    var name = String(split_unit_name(unit))
    var path = slot[].directory[SPLIT_SECTION] + "/libmojolearn_unit_" + name + slot[].suffix[SPLIT_SECTION]
    var flags = 2  # RTLD_NOW | RTLD_LOCAL (Linux RTLD_LOCAL is 0): a unit's own symbols never interpose another's
    comptime if CompilationTarget.is_macos():
        flags = 2 | 4
    # The standard library's handle (its own dlopen declaration: a second external_call["dlopen"] with other types is
    # refused as a conflicting signature). The handle is kept in the slot for the life of the process: never closed.
    var address = 0
    try:
        var library = OwnedDLHandle(path, flags=flags)
        var symbol = "mjunit_" + name + "_v1"
        var found = library.get_symbol[UInt8](symbol)
        if found:
            address = Int(found.value())
        slot[].libraries.append(library^)
    except problem:
        raise Error("RuntimeError: mojolearn core: the family unit '" + name + "' of this library could not be loaded ("
            + path + "): " + String(problem) + "; it is installed beside the library")
    if address == 0:
        raise Error("RuntimeError: mojolearn core: " + path + " has no entry mjunit_" + name + "_v1")
    var words = List[Int](length=5, fill=-1)
    var addresses: List[Int] = [Int(words.unsafe_ptr())]
    var ints = List[Int]()
    var floats = List[Float64]()
    _ = entry_ref_call(EntryRef(_entry_of(address), 0), SPLIT_OP_HELLO, addresses, ints, floats)
    if (words[0] != SPLIT_UNIT_LAYOUT or words[1] != MEMBER_ROUTE_DEVICE or words[2] != MEMBER_ROUTE_VENDOR
            or words[3] != MEMBER_ROUTE_MODE or words[4] != unit):
        raise Error("RuntimeError: mojolearn core: " + path + " was built for another library (its words: layout "
            + String(words[0]) + ", device " + String(words[1]) + ", vendor " + String(words[2]) + ", mode "
            + String(words[3]) + ", unit " + String(words[4]) + "; this library: layout " + String(SPLIT_UNIT_LAYOUT)
            + ", device " + String(MEMBER_ROUTE_DEVICE) + ", vendor " + String(MEMBER_ROUTE_VENDOR) + ", mode "
            + String(MEMBER_ROUTE_MODE) + ", unit " + String(unit) + "); install the units built with this library")
    _ = words
    slot[].handles[SPLIT_SECTION * SPLIT_UNIT_SLOTS + unit] = 1
    return address


def split_unit_entry(unit: Int) raises -> EntryRef:
    """Unit `unit`'s entry on this library's column: opened at its first use (`_split_unit_open`, under the slot's
    lock) and kept for the process; afterwards one acquire load. Called once per state's construction or route
    question and once per function's plan, never per call."""
    if unit < 0 or unit >= SPLIT_UNIT_COUNT:
        raise Error("RuntimeError: mojolearn core: no family unit " + String(unit) + " in this library")
    var slot = _UNITS.get_or_create_ptr()
    var word = rebind[_WordPtr](slot[].entries.unsafe_ptr()).unsafe_offset(SPLIT_SECTION * SPLIT_UNIT_SLOTS + unit)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if address == 0:
        var lock = rebind[_WordPtr](slot[].lock.unsafe_ptr())
        # lane fix-locks audit: the holder keeps this word across a dlopen and the unit's HELLO (milliseconds, once
        # per unit per process; neither calls back here: HELLO only writes its words), so a second thread's wait is
        # bounded by that open; it now YIELDS between attempts (was a pure spin, which on a host with more callers
        # than cores could keep the holder's dlopen off a core). Nothing changes after the first open: the published
        # word above is one acquire load.
        shared_slot_wait_lock(lock)
        try:
            address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
            if address == 0:
                address = _split_unit_open(slot, unit)  # a refusal here publishes nothing
                Atomic.store[ordering=Ordering.RELEASE](word, Int64(address))
        finally:
            shared_slot_unlock(lock)
    return EntryRef(_entry_of(address), entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, SPLIT_UNIT_OPERATIONS))


# ---- the front's questions to a unit (each once per state's construction, route question or function plan)


def split_unit_refusal(unit: Int, family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> String:
    """The family's refusal of this request in its unit's words ("" when it routes)."""
    var text = String("")
    var addresses: List[Int] = [Int(Pointer(to=text))]
    var ints: List[Int] = [family, kind, device, mode, vendor]
    var floats = List[Float64]()
    _ = entry_ref_call(split_unit_entry(unit), SPLIT_OP_REFUSAL, addresses, ints, floats)
    return text^


def split_unit_route(unit: Int, family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The family's plan from its unit's row (the same statements as the single library's resolver)."""
    var plan = MemberPlan()
    var addresses: List[Int] = [Int(Pointer(to=plan))]
    var ints: List[Int] = [family, kind, device, mode, vendor]
    var floats = List[Float64]()
    _ = entry_ref_call(split_unit_entry(unit), SPLIT_OP_ROUTE, addresses, ints, floats)
    return plan^


def split_unit_new_kind(unit: Int, family: Int, params: Int, count: Int) raises -> Int:
    """The kind a raw construction's NEW word 0 names for a kind-dependent family of the unit."""
    var addresses = List[Int]()
    var ints: List[Int] = [family, params, count]
    var floats = List[Float64]()
    return entry_ref_call(split_unit_entry(unit), SPLIT_OP_NEW_KIND, addresses, ints, floats)


def split_unit_words(unit: Int, family: Int, kind: Int, plan: MemberPlan, mut words: List[Float64]) raises:
    """The family's route words written into a construction's packed NEW words (`words` may grow)."""
    var addresses: List[Int] = [Int(Pointer(to=plan)), Int(Pointer(to=words))]
    var ints: List[Int] = [family, kind]
    var floats = List[Float64]()
    _ = entry_ref_call(split_unit_entry(unit), SPLIT_OP_WORDS, addresses, ints, floats)
    _ = plan


# (the FunctionRoute forms, `split_unit_function_route` and `split_put_function_route`, are core/split_unit_fn.mojo:
# core/function_call.mojo's closure reaches the host door, and this module is imported by every unit)


def split_unit_seam(unit: Int, seam: Int, addresses: List[Int], var ints: List[Int]) raises -> Int:
    """One family call of the front through unit `unit` (SPLIT_OP_SEAM): `seam` first in the ints, the arguments'
    addresses as the seam module lays them out. The callers name each address again after this returns."""
    ints.insert(0, seam)
    var floats = List[Float64]()
    return entry_ref_call(split_unit_entry(unit), SPLIT_OP_SEAM, addresses, ints, floats)


# (`split_unit_hook`, a param hook of a family unit, is core/split_unit_hook.mojo: it alone reads the schema's types,
# and this module is imported by every unit)


# ---- the unit side: reading a request and writing its answer (capi/split/unit_<unit>.mojo)


@always_inline
def split_int(span: Int, count: Int, at: Int) raises -> Int:
    """Request word `at` of an Int span (`count` words)."""
    if at < 0 or at >= count:
        raise Error("RuntimeError: mojolearn core: a split unit request has " + String(count) + " words; word "
            + String(at) + " was read")
    return _IntPtr(unsafe_from_address=span)[unsafe_offset=at]


def split_unit_hello(unit: Int, aa: Int, na: Int) raises:
    """HELLO's answer: the unit's layout, column and index into the caller's Int[5]."""
    var out = _IntPtr(unsafe_from_address=split_int(aa, na, 0))
    out[unsafe_offset=0] = SPLIT_UNIT_LAYOUT
    out[unsafe_offset=1] = MEMBER_ROUTE_DEVICE
    out[unsafe_offset=2] = MEMBER_ROUTE_VENDOR
    out[unsafe_offset=3] = MEMBER_ROUTE_MODE
    out[unsafe_offset=4] = unit


def split_put_text(address: Int, var text: String):
    """Set the caller's String at `address` (REFUSAL)."""
    MutPointer[String, MutUntrackedOrigin](unsafe_from_address=address)[] = text^


def split_put_plan(address: Int, var plan: MemberPlan):
    """Set the caller's MemberPlan at `address` (ROUTE)."""
    MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=address)[] = plan^




def split_put_result(result: Int, value: Int):
    """The entry's result word (NEW_KIND, FN_ROUTE)."""
    _IntPtr(unsafe_from_address=result)[] = value


@always_inline
def split_with_kind(var plan: MemberPlan, kind: Int) -> MemberPlan:
    """core/member_route_resolve.mojo `_with_kind`: the named kind on a row's plan."""
    if kind >= 0:
        plan.kind = kind
    return plan^


def split_library_refusal(device: Int, mode: Int, vendor: Int) -> String:
    """The library's own request rules (core/member_route_rule.mojo), in core/member_route_resolve.mojo's order: what
    `_own_route`'s refusal answers for one of its own families. "" when the request is this library's."""
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    return member_route_mode_refusal(mode)


def split_table_at(address: Int) -> MutPointer[String, MutUntrackedOrigin]:
    """FN_ROUTE's table name (addresses[0])."""
    return MutPointer[String, MutUntrackedOrigin](unsafe_from_address=address)


def split_not_here(unit: StaticString, what: String) -> Error:
    """A request the map sent to the wrong unit (tools/ops/capi_units.json and the rows differ)."""
    return Error("RuntimeError: mojolearn core: " + what + " is not in the " + String(unit) + " unit "
        + "(an internal error: the tables of this build disagree; please report it)")


def split_unit_fail(problem: Error, context: Int, sink: NativeDescriptorError) -> Int:
    """A unit operation's refusal, reported through the caller's sink (raised by the front in the same words)."""
    native_descriptor_report(problem, context, sink)
    return 1
