# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the arena program runner (bindings/arena_prog_native.mojo): the
switch read and the typed input/output range descriptors. No Python import
(tools/python_free_dirs.sh). Lane rs-shared-infra-b (2026-11-12): moved word
for word; descriptor lists of one program, nothing to split across cores."""
from std.memory import unsafe_memcpy, bitcast
from core.metrics_program_plan import MetricProgramPlan
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.xmetrics_descriptor_schema import MP_CAPABILITIES, MP_HAS_RANGES, MP_RUN, MP_RUN_OUT, MP_RUN_RANGES
from core.metrics_program_plan import metric_merge_pairs as _merge_pairs  # the one body (was a copy here)
from core.resident_scope import resident_metric_slots  # doors-device-audit (B): the caller-held scope's metric inputs

comptime _RUN_F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _STAGE_WORDS = 16


def _add_input(mut ins: List[Int32], lo: Int, hi: Int, src: Int) raises:
    # `_arena_io.input_ranges`: ascending disjoint spans, adjacent host spans
    # (src -1) merged; an overlap is a layout bug.
    var count = len(ins) // 3
    if count > 0:
        var last_hi = Int(ins[3 * count - 2])
        if lo < last_hi:
            raise Error("AssertionError: arena ranges: inputs overlap at [" + String(lo) + ", " + String(hi) + ")")
        if src < 0 and Int(ins[3 * count - 1]) < 0 and lo == last_hi:
            ins[3 * count - 2] = Int32(hi)
            return
    ins.append(Int32(lo))
    ins.append(Int32(hi))
    ins.append(Int32(src))


def _pad(var words: List[Int32], fill: List[Int32]) -> List[Int32]:
    # A packed descriptor list is never empty (the entry reads a pointer).
    if len(words) == 0:
        return fill.copy()
    return words^


# ---------------------------------------------------------------- x_metrics, typed
# Lane entangled-programs (2026-11-12): the RUN of a native metric program
# (`_metrics_run_plan`'s execution). The door (bindings/arena_prog_native.mojo)
# admits the inputs to (offset, address, words) records, keeps their Python
# owners alive and releases the GIL around this call; the program runs through
# the image's `metrics_program_native_api_v1` dispatch (x_metrics/
# descriptor_schema.mojo) instead of the Python `x_metrics_run*` entries: the
# same executors (descriptor_host / descriptor_device call the bodies the Python
# entries called), the same words, the same route choice. The arena is a native
# store owned by the result (was a Python `array.array`).


# TOMBSTONE: METRIC_INPUT_TEMP (the -2 slot word a door wrote into a per-call List for a never-kept
# temporary; lane vdf-xm-wire) deleted 2026-11-24 by lane vdf-xm-wire2: replaced by the no-heap
# temporaries mask (bindings/metrics_program_door.mojo `MetricDoorProg.temps`, read by
# bindings/arena_prog_native_door.mojo `metrics_run_plan_slots`); code recoverable at 82e076645c.

#: Buffer inputs a temporaries mask can name (`metric_input_temp`): bit i of the
#: UInt64 is input i. An input past it is a host input the run may keep resident, as before.
comptime METRIC_TEMP_BITS = 64


@always_inline
def metric_input_temp(temps: UInt64, i: Int) -> Bool:
    """Whether buffer input `i` is a door's per-call temporary (encoded codes,
    a mapped or converted copy, admitted weights): the runner copies it like
    any host input and NEVER keeps it resident in a `resident()` scope (a
    fresh temporary at the scope floor was put every call and pinned until
    the block ended; lanes vdf-xm-wire and vdf-xm-wire2)."""
    return i < METRIC_TEMP_BITS and ((temps >> UInt64(i)) & 1) != 0


#: Buffer inputs a sources word can name (`metric_input_source`): 4 bits per
#: input, so inputs 0..15, each naming argument 0..14 of the door's call.
comptime METRIC_SOURCE_INPUTS = 16


@always_inline
def metric_source_word(input: Int, argument: Int) -> UInt64:
    """The sources-word bits saying buffer input `input` was admitted from
    the door call's argument `argument` (0 when either is past the word:
    the input stays unmarked)."""
    if input < 0 or input >= METRIC_SOURCE_INPUTS or argument < 0 or argument > 14:
        return 0
    return UInt64(argument + 1) << UInt64(4 * input)


@always_inline
def metric_input_source(src: UInt64, i: Int) -> Int:
    """The door call's argument buffer input `i` was admitted from, or -1
    (unmarked: a buffer the door holds as the caller's own, as before). An
    admitted input that does not read that argument's buffer (a converted
    copy) is a per-call temporary: never kept resident (lane vdf-xm-wire2).
    The address compare runs only inside a `resident()` scope at the floor."""
    if i >= METRIC_SOURCE_INPUTS:
        return -1
    return Int((src >> UInt64(4 * i)) & 15) - 1


struct MetricProgramInput(ImplicitlyCopyable, Movable):
    """One admitted input of a metric program: its arena offset, the address
    of its words (the door keeps the owner alive) and its word count; or,
    with `slot` >= 0, a slot of the one resident store (the x_prep image's,
    x_prep/store_slot.mojo; put with `XP_DEV_PUT`, gathered with
    `XP_DEV_TAKE_ROWS`) whose first `words` words the range route copies device to device
    (core/arena_io.mojo `upload_ranges`; lane vdf-xm-transport,
    2026-11-24). A slot input has no host address."""
    var offset: Int
    var address: Int
    var words: Int
    var slot: Int

    def __init__(out self, offset: Int, address: Int, words: Int):
        self.offset = offset
        self.address = address
        self.words = words
        self.slot = -1

    def __init__(out self, offset: Int, address: Int, words: Int, slot: Int):
        self.offset = offset
        self.address = address
        self.words = words
        self.slot = slot


struct MetricArenaOwner(Copyable, Movable):
    """A completed metric program's arena: zeroed float32 words (at least one,
    as the Python store was), private to the operation. The base address is
    read from the store itself, so a copy reads its own words."""
    var words: List[Float32]

    def __init__(out self, size: Int):
        self.words = List[Float32](length=max(size, 1), fill=0.0)

    def base(self) -> Int:
        return Int(self.words.unsafe_ptr())

    # Typed reads of the completed arena (lane metric-programs-2, 2026-11-12:
    # one reader set for every metric owner; were MxArena's methods and the
    # mc_arena_* / _arena_* copies in bindings/mcls_common.mojo and
    # bindings/metrics_reg_door.mojo). Each read takes the base from the
    # store this value owns.
    def i32(self, off: Int) -> Int:
        """`prog.ints(off, 1)[0]`: the Int32 word at arena[off]."""
        return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=self.base() + 4 * off)[0])

    def i64(self, off: Int) -> Int:
        """`prog.words(off, 2, "q")[0]`: the Int64 at arena[off], arena[off + 1], low first."""
        var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=self.base() + 4 * off)
        return Int(bitcast[DType.int64](UInt64(words[0]) | (UInt64(words[1]) << 32)))

    def f32(self, off: Int) -> Float64:
        """`prog.floats(off, 1)[0]`: the Float32 word at arena[off], widened exactly."""
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=self.base() + 4 * off)[0])

    def f64(self, off: Int) -> Float64:
        """`prog.words(off, 2, "d")[0]`: the binary64 at arena[off], arena[off + 1], low first."""
        var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=self.base() + 4 * off)
        return bitcast[DType.float64](UInt64(words[0]) | (UInt64(words[1]) << 32))

    def i32_words(self, off: Int, count: Int) -> List[Int32]:
        """A copy of `count` arena words as Int32 bits (a later program's
        program-owned input; was an Array PACK read back as a caller buffer)."""
        var copied = List[Int32](length=count, fill=0)
        if count > 0:
            unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(copied.unsafe_ptr())),
                          src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=self.base() + 4 * off),
                          count=count)
        return copied^


def metrics_plan_execute(entry: NativeDescriptorCall, plan: MetricProgramPlan, inputs: List[MetricProgramInput],
                         ranges_on: Bool, output_ranges: Bool) raises -> MetricArenaOwner:
    """RUN: copy the inputs into a fresh arena and run the plan's stages.
    `ranges_on`: the image has the range route (device images;
    MP_CAPABILITIES is read here as well); `output_ranges`: the image has the
    output-range route. An input with a store `slot` is not copied: its range
    names the slot, and the range route copies it device to device (it never
    reaches the host arena); only the range route reads a slot. No Python
    object is read."""
    var ranges = ranges_on and (native_descriptor_call(entry, MP_CAPABILITIES, [], [], []) & MP_HAS_RANGES) != 0
    var arena = MetricArenaOwner(plan.size)
    var base = arena.base()
    var ins = List[Int32]()
    var any_slot = False
    for k in range(len(inputs)):  # driver-loop: over the program's input buffers
        var record = inputs[k]
        if record.words == 0:
            continue
        if record.slot >= 0:
            # a resident input: the range entry reads a store slot
            any_slot = True
            _add_input(ins, record.offset, record.offset + record.words, record.slot)
            continue
        unsafe_memcpy(dest=_RUN_F32P(unsafe_from_address=base + 4 * record.offset),
                      src=_RUN_F32P(unsafe_from_address=record.address), count=record.words)
        _add_input(ins, record.offset, record.offset + record.words, -1)
    var known = True
    var merged = plan.download(known)
    var nst = len(plan.stages) // _STAGE_WORDS
    var pa = Int(plan.stages.unsafe_ptr())
    var size = plan.size
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    # (the whole-arena slot form, which served only the switch's off arm, went with it)
    if any_slot and not ranges:
        raise Error("RuntimeError: x_metrics: a device-resident input needs the image's range route")
    if ranges:
        # the shared ranges runner (x_prep/arena_io.mojo): only the inputs go
        # up, only the outputs come back
        var outs = merged.copy() if known else [Int32(0), Int32(size), Int32(-1), Int32(1)]
        var n_in = len(ins) // 3
        var n_out = len(outs) // 4
        var ia = _pad(ins.copy(), [Int32(0), Int32(0), Int32(-1)])
        var oa = _pad(outs^, [Int32(0), Int32(0), Int32(-1), Int32(1)])
        _ = native_descriptor_call(entry, MP_RUN_RANGES, [base, pa, Int(ia.unsafe_ptr()), Int(oa.unsafe_ptr())],
                                   [size, nst, n_in, n_out], [])
        # The address words are not owners: keep both lists live past the call.
        _ = ia^
        _ = oa^
    elif known and output_ranges:
        var n_out = len(merged) // 4
        var oa = _pad(merged.copy(), [Int32(0), Int32(0), Int32(-1), Int32(1)])
        _ = native_descriptor_call(entry, MP_RUN_OUT, [base, pa, Int(oa.unsafe_ptr())], [size, nst, n_out], [])
        _ = oa^
    else:
        _ = native_descriptor_call(entry, MP_RUN, [base, pa], [size, nst], [])
    _ = ins^
    return arena^


struct MetricRoute(ImplicitlyCopyable, Movable):
    """The x_metrics program runner one operation calls, resolved once by its
    UNPACK (bindings/metrics_program_door.mojo `metric_route_open`): the
    image's program entry and its two range switches (lane bm-meta-3,
    2026-11-23). Typed: a RUN holds it with no Python owner; the pin that
    keeps the entry's connection alive stays with the UNPACK.

    `store` (lane vdf-xm-transport, 2026-11-24): the image has the range
    entry and a resident input store (`MP_HAS_STORE`), so a program input may
    be a store slot (`metric_slots_run`). False for the host column, a
    CPU-only install and every route built with the three-word form."""

    var program: NativeDescriptorCall
    var ranges: Bool
    var output_ranges: Bool
    var store: Bool
    # (2026-12-17) the address of the calling function entry's MetricKeptInputs (0: none), which it keeps alive
    # through every run it hands this route to (`with_kept`)
    var kept: Int

    def __init__(out self, program: NativeDescriptorCall, ranges: Bool, output_ranges: Bool):
        self.program = program
        self.ranges = ranges
        self.output_ranges = output_ranges
        self.store = False
        self.kept = 0

    def __init__(out self, program: NativeDescriptorCall, ranges: Bool, output_ranges: Bool, store: Bool):
        self.program = program
        self.ranges = ranges
        self.output_ranges = output_ranges
        self.store = store
        self.kept = 0

    def with_kept(self, kept: MetricKeptInputs) -> MetricRoute:
        """This route with `kept`'s inputs (`metric_slots_run_words`); a `kept` with no slot leaves it as it is. The
        caller names `kept` again after the last run it hands the answer to."""
        var route = self
        if kept.active():
            route.kept = Int(UnsafePointer(to=kept))
        return route


struct MetricKeptInputs(Movable):
    """THE KEPT METRIC INPUTS OF ONE FUNCTION CALL (2026-12-17). Inside the calling thread's caller-held resident scope
    (core/resident_scope.mojo), on an image with the resident store, a metric function entry keeps the inputs it hands
    a program by rule: the caller's buffers and the scope's kept conversions in the scope's x_prep cache
    (`resident_input_slot`), and the inputs it derives from a caller's buffer (a label vector's codes over its own
    classes, int64 labels narrowed to int32) under that buffer (`resident_kept_slot`). Each entry names the buffer
    input it stands for by its ADDRESS (the address the entry hands the program), the slot holding its words (-1: the
    host words, uploaded by the run as before), and an optional class table: the input is a vector of codes the
    program maps through the table FIRST, in place (`MetricProgramPlan.with_maps`), so the slot can hold the codes over
    the side's own classes (a fixed function of the caller's words) while the stages read the codes the host map would
    have handed. A program run whose route carries it (`MetricRoute.with_kept`) looks each buffer input up by its
    address (`metric_slots_run_words`); the table metrics read the same entries (metrics/metrics_cluster_table.mojo
    `cluster_slots_run`). Empty (inactive) outside a scope: the entry builds nothing else and every run is as
    before. A handful of entries per call."""
    var addresses: List[Int]
    var slots: List[Int]
    var tables: List[List[Int32]]
    var slotted: Bool

    def __init__(out self):
        self.addresses = List[Int]()
        self.slots = List[Int]()
        self.tables = List[List[Int32]]()
        self.slotted = False

    def add(mut self, address: Int, slot: Int, var table: List[Int32]):
        """The input at `address`: its words in `slot` (-1: the host words), mapped through `table` (empty: as
        given)."""
        self.addresses.append(address)
        self.slots.append(slot)
        self.tables.append(table^)
        if slot >= 0:
            self.slotted = True

    def active(self) -> Bool:
        """Some input is held in a slot (else the run keeps nothing: the route is left as it is)."""
        return self.slotted

    def find(self, address: Int) -> Int:
        """The entry of the input at `address`, -1 for none."""
        if address == 0:
            return -1
        for i in range(len(self.addresses)):  # small-loop(the call's kept inputs: a handful)
            if self.addresses[i] == address:
                return i
        return -1

    def slot_of(self, address: Int) -> Int:
        """The slot of the input at `address`, -1 for none (its host words)."""
        var i = self.find(address)
        return self.slots[i] if i >= 0 else -1

    def table_of(self, address: Int) -> Int:
        """The address of the class table of the input at `address` (0: none: the input is read as given)."""
        var i = self.find(address)
        if i < 0 or len(self.tables[i]) == 0:
            return 0
        return Int(self.tables[i].unsafe_ptr())

    def table_count(self, address: Int) -> Int:
        """The entries of the class table of the input at `address` (0: none)."""
        var i = self.find(address)
        return len(self.tables[i]) if i >= 0 else 0


def metric_inputs_run(route: MetricRoute, plan: MetricProgramPlan, addresses: List[Int],
                      sizes: List[Int]) raises -> MetricArenaOwner:
    """THE typed run of one x_metrics program (lane bm-meta-3, 2026-11-23:
    the one body every runner calls; it was written twice, in
    bindings/arena_prog_native_door.mojo `metrics_run_plan_entries` and
    bindings/msel_split_plan_run.mojo `msel_prog_run`). `addresses[i]` /
    `sizes[i]`: the words of the plan's i-th buffer input (float32, or int32
    as its bits; the caller keeps them alive through the call). The input
    records are the program-owned constants and the buffer inputs in input
    order (an empty buffer has no record), then `metrics_plan_execute`. No
    Python object is read. Every input is a host buffer (`metric_slots_run`
    with no slots: an empty List, no allocation)."""
    return metric_slots_run(route, plan, addresses, sizes, List[Int]())


def metric_slots_run(route: MetricRoute, plan: MetricProgramPlan, addresses: List[Int],
                     sizes: List[Int], slots: List[Int]) raises -> MetricArenaOwner:
    """`metric_inputs_run` where buffer input i may be DEVICE-RESIDENT (lane
    vdf-xm-transport, 2026-11-24): `slots[i]` >= 0 names a slot of the one
    resident store (x_prep/store_slot.mojo) holding at least `sizes[i]` words
    (put with `XP_DEV_PUT`, gathered with `XP_DEV_TAKE_ROWS`, or found in a
    `resident()` cache); the range route copies it device to device and its
    `addresses[i]` is not read. `slots` empty: every input is a host buffer.
    A slot needs `route.store` (refused otherwise: the host column has no
    store, and a slot is never downloaded to stand in for it). The caller
    owns the slots and frees them after the call."""
    if len(sizes) != len(addresses):
        raise Error("ValueError: x_metrics: the program's inputs do not match its layout")
    var arena = metric_slots_run_words(route, plan, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()),
                                       len(addresses), slots)
    # Raw span addresses do not themselves retain their List owners.
    _ = addresses
    _ = sizes
    return arena^


def metric_slots_run_words(route: MetricRoute, plan: MetricProgramPlan, addresses_at: Int, sizes_at: Int,
                           count: Int, slots: List[Int]) raises -> MetricArenaOwner:
    """`metric_slots_run` over `count` address and size words the caller
    holds (lane R1-FUN, wave 7: the function entries' runs pass their few
    input words from the stack, `Array[Int, 3]`, instead of building two
    Lists per call that the old door's run never built: it handed the
    UNPACK's own Lists over). The one body of both forms; same checks,
    same records, same order."""
    if count != plan.buffer_inputs():
        raise Error("ValueError: x_metrics: the program's inputs do not match its layout")
    var any_slots = len(slots) > 0
    if any_slots and len(slots) != count:
        raise Error("ValueError: x_metrics: the program's resident inputs do not match its layout")
    var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=addresses_at)
    var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sizes_at)
    # doors-device-audit (part B, the old door's metric slots: bindings/arena_prog_native_door.mojo
    # `metric_inputs_unpack` at e8b04101e1^): inside the calling thread's caller-held resident scope, a run whose
    # caller named no slot keeps its big inputs in the scope's x_prep cache (core/resident_scope.mojo
    # `resident_metric_slots`: found, or put once). Outside every such scope: one named-slot probe and one atomic load
    # per run, on an image with a store only; empty otherwise (no allocation)
    var resident = List[Int]()
    if not any_slots and route.kept != 0:
        # (2026-12-17) THE KEPT METRIC INPUTS of the calling function entry (MetricKeptInputs): each buffer input
        # looked up by its address (its slot, or its host words), and the code inputs it names a class table for
        # mapped FIRST in the program (`MetricProgramPlan.with_maps`). Only a function entry inside a caller-held
        # scope sets it; every other run pays the one compare
        ref kept = MutPointer[MetricKeptInputs, MutUntrackedOrigin](unsafe_from_address=route.kept)[]
        resident = List[Int](length=count, fill=-1)
        var ats = List[Int]()
        var ns = List[Int]()
        var tables = List[List[Int32]]()
        var buffer = 0
        for k in range(len(plan.input_offsets)):  # driver-loop: over the program's input records
            if plan.input_consts[k] >= 0:
                continue
            var j = kept.find(addresses[buffer])
            if j >= 0:
                resident[buffer] = kept.slots[j]
                if len(kept.tables[j]) > 0 and sizes[buffer] > 0:
                    ats.append(plan.input_offsets[k])
                    ns.append(sizes[buffer])
                    tables.append(kept.tables[j].copy())
            buffer += 1
        if len(ats) > 0:
            var mapped = plan.with_maps(ats, ns, tables)
            return _slots_run_records(route, mapped, addresses_at, sizes_at, resident, True)
        return _slots_run_records(route, plan, addresses_at, sizes_at, resident, True)
    if any_slots:
        return _slots_run_records(route, plan, addresses_at, sizes_at, slots, True)
    if route.store:
        resident = resident_metric_slots(route.program, addresses_at, sizes_at, count)
    return _slots_run_records(route, plan, addresses_at, sizes_at, resident, len(resident) > 0)


def _slots_run_records(route: MetricRoute, plan: MetricProgramPlan, addresses_at: Int, sizes_at: Int,
                       slots: List[Int], use_slots: Bool) raises -> MetricArenaOwner:
    """`metric_slots_run_words`' records and run: buffer input i read from `slots[i]` when `use_slots` and it is a
    slot, else from its host words."""
    var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=addresses_at)
    var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sizes_at)
    var records = List[MetricProgramInput](capacity=len(plan.input_offsets))
    var next_buffer = 0
    for k in range(len(plan.input_offsets)):  # driver-loop: over the program's input records
        if plan.input_consts[k] >= 0:
            # a program-owned constant (native words, no Python owner)
            records.append(MetricProgramInput(plan.input_offsets[k], plan.const_address(k),
                                              len(plan.consts[plan.input_consts[k]])))
            continue
        var at = next_buffer
        next_buffer += 1
        if sizes[at] == 0:
            continue
        var slot = slots[at] if use_slots else -1
        if slot >= 0 and not route.store:
            raise Error("RuntimeError: x_metrics: a device-resident input needs an image with a resident store")
        records.append(MetricProgramInput(plan.input_offsets[k], addresses[at], sizes[at], slot))
    var arena = metrics_plan_execute(route.program, plan, records, route.ranges, route.output_ranges)
    _ = records^
    return arena^
