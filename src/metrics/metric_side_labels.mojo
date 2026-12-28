# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORED SIDE WHOSE LABELS ARE NUMBERS (lane w1052a): a regressor's targets and answers, or a clusterer's ids, that a label
metric reads as labels. No row is read on the host: one program lists the distinct numbers of a vector, and the metric's own
programs code the vector by them in their first stage (core/metric_route.mojo MAP_*), on the CPU column and on a GPU alike,
over host words or over the answers a member left on the device.

COST: one program a vector (its sort) and one label table a side."""
from std.memory import bitcast
from core.arena_prog_run import metric_inputs_run
from core.metric_route import (
    MAP_CODES, MAP_COLUMNS, MAP_IDS, MAP_NUMBERS, MAP_VALUES, MetricKeptInputs, MetricRoute,
)
from core.metrics_program_plan import MetricProgramPlan
from metrics.mcls_common_run import MC_NONE
from metrics.metric_side_run import side_marks

#: x_metrics/tail.mojo flag_scan's tests of a number that is not whole and of a word outside [0, 1]
comptime _SCAN_FRACTION = 3
comptime _SCAN_SHARE = 4
#: pair_key's mode whose every key is 0 (the curve's flags: only its thresholds are read here)
comptime _KEY_ZERO = 2


struct SideLabels(Copyable, Movable):
    """The distinct numbers of one vector."""
    var values: List[Float64]  # ascending; of a vector with a number that is not whole, none unless they were asked for
    var count: Int
    var whole: Bool

    def __init__(out self):
        self.values = List[Float64]()
        self.count = 0
        self.whole = True

    def kind(self) -> Int:
        """scikit-learn's type_of_target: 0 'binary', 1 'multiclass', 2 'continuous'."""
        if not self.whole:
            return 2
        return 0 if self.count <= 2 else 1


def side_labels(route: MetricRoute, address: Int, n: Int, ids: Bool, fractions: Bool) raises -> SideLabels:
    """The distinct numbers among the `n` float32 words at `address`, or int32 with `ids`. `fractions`: list them also where
    one is not whole."""
    var found = SideLabels()
    if n < 1:
        return found^
    var kept = MetricKeptInputs()
    var own = address < 0 and route.kept == 0  # (a slot the caller's route does not name yet)
    if own:
        kept.map(address, MAP_CODES, List[Int32]())  # (no table: its words as they are)
    var plan = MetricProgramPlan()
    var given = plan.input(n)
    var numbers = given
    if ids:
        numbers = plan.scratch(n)
        plan.stage_op("as_float", n, [given, numbers])
    var broken = plan.want(plan.scan_flag(numbers, n, _SCAN_FRACTION), 1, -1, 1)
    var zero = plan.scratch(n)
    plan.stage_op("pair_key", n, [given, given, zero, 1, _KEY_ZERO])
    var order = plan.scratch(n)
    var fps = plan.scratch(2 * n)
    var tps = plan.scratch(2 * n)
    var falling = plan.alloc(n)
    var count = plan.want(plan.alloc(1), 1, -1, 1)
    plan.stage_op("bin_curve", 1, [numbers, 1, zero, MC_NONE, n, order, fps, tps, falling, count, MC_NONE, 0, 0, 0])
    _ = plan.want(falling, n, count, 1)
    var addresses: List[Int] = [address]
    var sizes: List[Int] = [n]
    var arena = metric_inputs_run(route.with_kept(kept) if own else route, plan, addresses, sizes)
    _ = len(kept.slots)  # read by the run through the route
    found.count = arena.i32(count)
    found.whole = arena.i32(broken) == 0
    for j in range(found.count if (found.whole or fractions) else 0):  # small-loop(the distinct labels)
        found.values.append(arena.f32(falling + found.count - 1 - j))
    return found^


struct ManySide(Copyable, Movable):
    """One side of several outputs, a matrix by rows at `address`: numbers (float32, or int32 with `ids`), or with `first`
    each output's own class codes, whose number `entries` lists, the outputs' classes one after another."""
    var address: Int
    var ids: Bool
    var first: List[Int32]     # the outputs' first entries
    var entries: List[Float64]
    var labels: SideLabels     # the numbers its cells hold
    var numeric: Bool          # no cell holds a text

    def __init__(out self, address: Int, ids: Bool):
        self.address = address
        self.ids = ids
        self.first = List[Int32]()
        self.entries = List[Float64]()
        self.labels = SideLabels()
        self.numeric = True

    def _columns(self, words: List[Int32]) -> List[Int32]:
        """MAP_COLUMNS' table: `words[e]` for entry e."""
        var table = List[Int32](capacity=1 + len(self.first) + len(words))
        table.append(Int32(len(self.first)))
        for j in range(len(self.first)):  # small-loop(the outputs)
            table.append(self.first[j])
        for e in range(len(words)):  # small-loop(the outputs' classes)
            table.append(words[e])
        return table^

    def marks(self, route: MetricRoute, cells: Int) raises -> List[Int32]:
        """0 for each entry that a cell of the codes holds, else -1."""
        var held = List[Int32](length=len(self.entries), fill=Int32(-1))
        var kept = MetricKeptInputs()
        kept.map(self.address, MAP_COLUMNS, self._columns(label_ranks(len(self.entries))))
        kept.beside(route)
        side_marks(route.with_kept(kept), [self.address], cells, len(self.entries), held)
        _ = len(kept.slots)  # read by the program above through the route
        return held^

    def list_numbers(mut self, route: MetricRoute, cells: Int, held: List[Int32]) raises:
        """`labels`: of codes, the numbers of the entries `held` marks."""
        if len(self.first) == 0:
            self.labels = side_labels(route, self.address, cells, self.ids, False)
            return
        var values = List[Float64]()
        for e in range(len(held)):  # small-loop(the outputs' classes: the numbers held, ascending)
            if held[e] != 0:
                continue
            var v = self.entries[e]
            if v - v != 0.0 or Float64(Int(v)) != v:
                self.labels.whole = False
            var place = 0
            while place < len(values) and values[place] < v:
                place += 1
            if place == len(values) or values[place] != v:
                values.insert(place, v)
        self.labels.count = len(values)
        self.labels.values = values^

    def map(self, mut kept: MetricKeptInputs, words: List[Int32]):
        """Every cell read as `words[j]`, j its number's place among `labels`."""
        if len(self.first) == 0:
            kept.map(self.address, MAP_IDS if self.ids else MAP_VALUES, label_table(self.labels.values, words))
            return
        var of = List[Int32](length=len(self.entries), fill=Int32(0))
        for e in range(len(self.entries)):  # small-loop(the outputs' classes)
            for j in range(len(words)):  # small-loop(the numbers held)
                if self.labels.values[j] == self.entries[e]:
                    of[e] = words[j]
        kept.map(self.address, MAP_COLUMNS, self._columns(of))

    def map_numbers(self, mut kept: MetricKeptInputs):
        """Every cell read as its number, a float32."""
        if len(self.first) > 0:
            var bits = List[Int32](capacity=len(self.entries))
            for e in range(len(self.entries)):  # small-loop(the outputs' classes)
                bits.append(bitcast[DType.int32](Float32(self.entries[e])))
            kept.map(self.address, MAP_COLUMNS, self._columns(bits))
        elif self.ids:
            kept.map(self.address, MAP_NUMBERS, List[Int32]())


def side_outside_shares(route: MetricRoute, address: Int, words: Int) raises -> Bool:
    """Whether a float32 word at `address` lies outside [0, 1]."""
    if words < 1:
        return False
    var plan = MetricProgramPlan()
    var given = plan.input(words)
    var flag = plan.want(plan.scan_flag(given, words, _SCAN_SHARE), 1, -1, 1)
    var addresses: List[Int] = [address]
    var sizes: List[Int] = [words]
    return metric_inputs_run(route, plan, addresses, sizes).i32(flag) != 0


def labels_union(a: List[Float64], b: List[Float64]) -> List[Float64]:
    """The numbers of two ascending lists, each once, ascending."""
    var both = List[Float64](capacity=len(a) + len(b))
    var i = 0
    var j = 0
    while i < len(a) or j < len(b):  # small-loop(the distinct labels)
        var v = a[i] if j >= len(b) or (i < len(a) and a[i] <= b[j]) else b[j]
        while i < len(a) and a[i] == v:
            i += 1
        while j < len(b) and b[j] == v:
            j += 1
        both.append(v)
    return both^


def label_table(labels: List[Float64], codes: List[Int32]) -> List[Int32]:
    """The table that codes a vector by its ascending `labels`, `codes[j]` the code of label j (MAP_VALUES, MAP_IDS)."""
    var table = List[Int32](capacity=2 * len(labels))
    for j in range(len(labels)):  # small-loop(the distinct labels)
        table.append(bitcast[DType.int32](Float32(labels[j])))
    for j in range(len(labels)):  # small-loop(the same)
        table.append(codes[j])
    return table^


def label_ranks(count: Int) -> List[Int32]:
    """0, 1, .. count - 1: each label's place among the ascending ones."""
    var ranks = List[Int32](capacity=count)
    for j in range(count):  # small-loop(the distinct labels)
        ranks.append(Int32(j))
    return ranks^
