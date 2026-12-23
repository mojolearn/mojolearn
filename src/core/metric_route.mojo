# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a caller of a metric's program holds: the program entry it runs on (MetricRoute) and the call's kept inputs
(MetricKeptInputs). Types only, so a unit that hands a route to another unit's metric (the linear unit's `scoring`,
core/seam_scorer.mojo) compiles no program plan and no runner; the runs over them are core/arena_prog_run.mojo's, which
imports both back (lane w718: moved unchanged from there)."""
from core.native_descriptor_abi import NativeDescriptorCall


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
