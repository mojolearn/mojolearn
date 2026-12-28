# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a caller of a metric's program holds: the program entry it runs on (MetricRoute) and the call's kept inputs
(MetricKeptInputs). Types only, so a unit that hands a route to another unit's metric (the linear unit's `scoring`,
core/seam_scorer.mojo) compiles no program plan and no runner; the runs over them are core/arena_prog_run.mojo's, which
imports both back (lane w718: moved unchanged from there)."""
from core.fold_x_word import fold_x_slot
from core.native_descriptor_abi import NativeDescriptorCall

#: What an input with a table holds, and what the program reads in its place (`MetricProgramPlan.with_maps`).
comptime MAP_CODES = 0    # int32 codes; the table's entry of each
comptime MAP_VALUES = 1   # float32 labels; the table: the distinct labels ascending (their bits), then the code of each
comptime MAP_IDS = 2      # int32 numbers, read as MAP_VALUES reads labels
comptime MAP_NUMBERS = 3  # int32 numbers; each as a float32 (no table)
comptime MAP_COLUMNS = 4  # int32 codes, a matrix by rows, each column's own; the table: the number of columns, each one's
#                           first entry, then the entries of their codes
comptime MAP_PICK = 5     # float32, a block by rows wider than the input, which is chosen columns of it; the table
#                           (`metric_pick`): the block's width, 1 for the negative of each word, then the columns' places
comptime MAP_LARGEST = 6  # float32, a block by rows of a classifier's scores, the input being the class its predict reads off
#                           each row (x_metrics/split.mojo largest_code_unit); the table: the block's width
comptime MAP_LOG = 7      # float32; the natural logarithm of each; the table: one word, unread


def metric_pick(width: Int, columns: List[Int], negative: Bool = False) -> List[Int32]:
    """MAP_PICK's table: the `columns` of a block `width` words wide, side by side; `negative`: each word's negative."""
    var table = List[Int32](capacity=2 + len(columns))
    table.append(Int32(width))
    table.append(Int32(1) if negative else Int32(0))
    for j in range(len(columns)):  # small-loop(the chosen columns)
        table.append(Int32(columns[j]))
    return table^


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
            route.kept = Int(Pointer(to=kept))
        return route

    def maps(self, address: Int) -> Bool:
        """Whether a program of this route reads other words for the ones at `address` (`MetricKeptInputs.map`). One compare
        for a route that keeps nothing."""
        if self.kept == 0:
            return False
        return MutPointer[MetricKeptInputs, MutUntrackedOrigin](unsafe_from_address=self.kept)[].maps(address, False)

    def slot(self, address: Int) -> Int:
        """The slot that holds the words at `address`, a fold X word's own or the one the route keeps them in; -1: none, they
        are read from the host."""
        if address < 0 or self.kept == 0:
            return fold_x_slot(address)
        return MutPointer[MetricKeptInputs, MutUntrackedOrigin](unsafe_from_address=self.kept)[].slot_of(address)

    def codes(self, address: Int) -> Bool:
        """`maps`, and what is read is codes, or labels or ids as numbers: finite whatever the words hold (chosen columns of
        an answer, or their logarithms, may not be)."""
        if self.kept == 0:
            return False
        return MutPointer[MetricKeptInputs, MutUntrackedOrigin](unsafe_from_address=self.kept)[].maps(address, True)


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
    before. A handful of entries per call.

    TWO MAPS OF ONE INPUT COMPOSE: a caller whose route carries an entry for an address maps the same address again over what
    that entry reads (`beside`): a class code read as its label's number, then that number as its code among the side's. The
    program runs the steps in that order (`steps`), so each caller states its own reading and none asks what the words were."""
    var addresses: List[Int]
    var slots: List[Int]
    var tables: List[List[Int32]]
    var forms: List[Int]  # MAP_* an entry
    var before: List[Int]  # the entry whose reading this one maps (-1: the words themselves)
    var slotted: Bool     # (or mapped by `map`: the route carries the entries)

    def __init__(out self):
        self.addresses = List[Int]()
        self.slots = List[Int]()
        self.tables = List[List[Int32]]()
        self.forms = List[Int]()
        self.before = List[Int]()
        self.slotted = False

    def map(mut self, address: Int, form: Int, var table: List[Int32]):
        """The input at `address`, host words or the fold X word of a slot, read by every program of the route as `form`
        and `table` say (MAP_*). On every column: the program maps it in its first stage."""
        self.addresses.append(address)
        self.slots.append(fold_x_slot(address))
        self.tables.append(table^)
        self.forms.append(form)
        self.before.append(-1)
        self.slotted = True

    def beside(mut self, route: MetricRoute):
        """The entries `route` carries already, after this one's own, which are found first and read, where the route has an
        entry of the same address, what that entry reads (`before`), from the slot it names."""
        if route.kept == 0:
            return
        ref held = MutPointer[Self, MutUntrackedOrigin](unsafe_from_address=route.kept)[]
        var own = len(self.addresses)
        for i in range(len(held.addresses)):  # small-loop(the call's kept inputs: a handful)
            self.addresses.append(held.addresses[i])
            self.slots.append(held.slots[i])
            self.tables.append(held.tables[i].copy())
            self.forms.append(held.forms[i])
            self.before.append(held.before[i] + own if held.before[i] >= 0 else -1)
        for j in range(own):  # small-loop(this call's own entries: one or two)
            var i = held.find(self.addresses[j])
            if i >= 0:
                self.before[j] = own + i
                if self.slots[j] < 0:
                    self.slots[j] = held.slots[i]
        self.slotted = self.slotted or held.slotted

    def steps(self, entry: Int) -> List[Int]:
        """The entries whose maps read input `entry`, the first applied first; none for an input read as it is."""
        var order = List[Int]()
        var at = entry
        while at >= 0:  # small-loop(the maps of one input: at most four)
            if len(self.tables[at]) > 0 or self.forms[at] == MAP_NUMBERS:
                order.append(at)
            at = self.before[at]
        order.reverse()
        return order^

    def maps(self, address: Int, codes: Bool) -> Bool:
        """Whether the words at `address` are read as other ones (`map`); `codes`: as codes, labels or ids, not only as chosen
        columns of the words or their logarithms."""
        var at = self.find(address)
        while at >= 0:  # small-loop(the maps of one input: at most four)
            var numbers = self.forms[at] == MAP_PICK or self.forms[at] == MAP_LOG
            if (len(self.tables[at]) > 0 or self.forms[at] == MAP_NUMBERS) and not (codes and numbers):
                return True
            at = self.before[at]
        return False

    def add(mut self, address: Int, slot: Int, var table: List[Int32]):
        """The input at `address`: its words in `slot` (-1: the host words), mapped through `table` (empty: as
        given)."""
        self.addresses.append(address)
        self.slots.append(slot)
        self.tables.append(table^)
        self.forms.append(MAP_CODES)
        self.before.append(-1)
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
