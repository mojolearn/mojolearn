# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORED SIDE WHOSE LABELS ARE NUMBERS (lane w1052a): a regressor's targets and answers, or a clusterer's ids, that a label
metric reads as labels. No row is read on the host: one program lists the distinct numbers of a vector, and the metric's own
programs code the vector by them in their first stage (core/metric_route.mojo MAP_*), on the CPU column and on a GPU alike,
over host words or over the answers a member left on the device.

A metric of the cluster label-pair table reads vectors where they lie and no map: `sides_laid` puts what a route reads into
slots of the resident store (on an image without one, into words of the host column), and `sides_ranked` codes two sides of
any numbers among the distinct numbers of both, the codes left there.

COST: one program a vector (its sort) and one label table a side; `sides_ranked` one program of both sides."""
from std.memory import bitcast
from core.arena_prog_run import MetricArenaOwner, metric_inputs_run
from core.fold_x_word import fold_x_slot
from core.metric_route import (
    MAP_CODES, MAP_COLUMNS, MAP_IDS, MAP_NUMBERS, MAP_VALUES, MetricKeptInputs, MetricRoute,
)
from core.metrics_program_plan import MetricProgramPlan
from core.msel_scorer_words import MselScorer, SideLabels  # (the distinct numbers of a side, which a search keeps by side)
from metrics.mcls_common_run import MC_NONE
from metrics.metric_lent import MetricLent
from metrics.metric_side_run import SIDE_SCAN_FRACTION, SIDE_SCAN_NONFINITE, side_classes, side_marks

#: pair_key's mode whose every key is 0 (the curve's flags: only its thresholds are read here)
comptime _KEY_ZERO = 2


def distinct_stages(mut plan: MetricProgramPlan, numbers: Int, n: Int) raises -> Tuple[Int, Int]:
    """The distinct numbers of the `n` float32 words at `numbers`, falling: (their place, the place of their count, which comes
    home). A curve's sort with no positive row, of which only the thresholds are read."""
    var zero = plan.scratch(n)
    plan.stage_op("pair_key", n, [numbers, numbers, zero, 1, _KEY_ZERO])
    var order = plan.scratch(n)
    var fps = plan.scratch(2 * n)
    var tps = plan.scratch(2 * n)
    var falling = plan.alloc(n)
    var count = plan.want(plan.alloc(1), 1, -1, 1)
    plan.stage_op("bin_curve", 1, [numbers, 1, zero, MC_NONE, n, order, fps, tps, falling, count, MC_NONE, 0, 0, 0])
    return (falling, count)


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
    var broken = plan.want(plan.scan_flag(numbers, n, SIDE_SCAN_FRACTION), 1, -1, 1)
    var listed = distinct_stages(plan, numbers, n)
    var falling = listed[0]
    var count = listed[1]
    _ = plan.want(falling, n, count, 1)
    var addresses: List[Int] = [address]
    var sizes: List[Int] = [n]
    var arena = metric_inputs_run(route.with_kept(kept) if own else route, plan, addresses, sizes)
    _ = len(kept.slots)  # read by the run through the route
    found.count = arena.i32(count)
    found.whole = arena.i32(broken) == 0
    for j in range(found.count if (found.whole or fractions) else 0):  # small-loop(the distinct labels)
        found.values.append(arena.f32(falling + found.count - 1 - j))
    found.listed = True
    return found^


@always_inline
def _kept_side(known: Int) -> MutPointer[SideLabels, MutUntrackedOrigin]:
    """What a search keeps of a side's y (`MselScorer.truth_at`, not 0): its owner is the search, past every score."""
    return MutPointer[SideLabels, MutUntrackedOrigin](unsafe_from_address=known)


def truth_labels(route: MetricRoute, row: MselScorer, truth: Int, n: Int, fractions: Bool) raises -> SideLabels:
    """`side_labels` of y's `n` numbers. They are one side's whatever estimator is scored on it, so a search keeps them by side
    (`MselScorer.truth_at`): one program a side of a fit, not one a candidate and scorer. A y that the route reads as other
    words is listed each time."""
    if row.truth_at == 0 or route.maps(truth):
        return side_labels(route, truth, n, False, fractions)
    ref kept = _kept_side(row.truth_at)[]
    if not kept.listed or (fractions and not kept.whole and len(kept.values) == 0):
        kept = side_labels(route, truth, n, False, fractions)
    return kept.copy()


def truth_classes(route: MetricRoute, truth: Int, n: Int, k: Int, known: Int, mut held: Int) raises -> List[Int32]:
    """`side_classes` of y's codes alone. A side's y holds the same classes whatever estimator and metric it is scored for, so
    a search keeps them by side (`known`: `MselScorer.truth_at`, 0 none): one program a side of a fit, not one a candidate
    and scorer. Codes that the route reads as others are asked each time."""
    if known == 0 or route.maps(truth):
        return side_classes(route, [truth], n, k, held)
    ref kept = _kept_side(known)[]
    if not kept.listed:
        var ranks = side_classes(route, [truth], n, k, held)
        for c in range(k):  # small-loop(the class codes: those y holds, ascending)
            if ranks[c] >= 0:
                kept.values.append(Float64(c))
        kept.count = held
        kept.listed = True
        return ranks^
    # (read where they are kept: a score copies no list of them)
    held = kept.count
    var table = List[Int32](length=max(k, 1), fill=Int32(-1))
    for j in range(held):  # small-loop(the classes held: their ranks)
        table[Int(kept.values[j])] = Int32(j)
    return table^


def pair_classes(route: MetricRoute, truth: Int, pred: Int, n: Int, k: Int, known: Int, mut held: Int,
                 mut asked: Bool) raises -> List[Int32]:
    """`side_classes` of the codes that y or a prediction of the same classes holds. A side whose y holds every class needs no
    look at the prediction to know them: with `known` (`truth_classes`) no program a score, each class its own rank, and
    `asked` False: no one has refused a prediction code outside the classes yet, and the metric's own pass over the
    predictions does (`unasked_table`, metrics/metric_side_run.mojo `side_codes_held`; on the cluster table its gather)."""
    asked = False
    if known != 0 and not route.maps(truth):
        var ranks = truth_classes(route, truth, n, k, known, held)
        if held == k:
            return ranks^
    asked = True
    return side_classes(route, [truth, pred], n, k, held)


def unasked_table(ranks: List[Int32], k: Int) -> List[Int32]:
    """MAP_IDS' table of a side whose codes no one has tested: `ranks[c]` for a code c below `k`, -1 for any other one, which
    is then in no group of the metric's counting sorts."""
    var table = List[Int32](capacity=2 * k)
    for c in range(k):  # small-loop(the class codes)
        table.append(bitcast[DType.int32](Float32(c)))
    for c in range(k):  # small-loop(the same: their ranks)
        table.append(ranks[c])
    return table^


def _place_of(values: List[Float64], v: Float64) -> Int:
    """The first of the ascending `values` not below `v` (their count: none is)."""
    var low = 0
    var high = len(values)
    while low < high:  # small-loop(a halving search)
        var middle = (low + high) // 2
        if values[middle] < v:
            low = middle + 1
        else:
            high = middle
    return low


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

    def truth_marks(self, route: MetricRoute, known: Int, cells: Int) raises -> List[Int32]:
        """`marks` of y's codes. They are one side's whatever estimator and metric it is scored for, so a search keeps them by
        side (`known`: `MselScorer.truth_at`, 0 none; the entries held are its `values`): one program a side of a fit, not
        one a candidate and scorer."""
        if known == 0 or route.maps(self.address):
            return self.marks(route, cells)
        ref kept = _kept_side(known)[]
        if not kept.listed:
            var found = self.marks(route, cells)
            for e in range(len(found)):  # small-loop(the outputs' classes)
                if found[e] == 0:
                    kept.values.append(Float64(e))
            kept.count = len(kept.values)
            kept.listed = True
            return found^
        var held = List[Int32](length=len(self.entries), fill=Int32(-1))
        for j in range(len(kept.values)):  # small-loop(the entries held)
            held[Int(kept.values[j])] = 0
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
            var place = _place_of(values, v)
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
            var place = _place_of(self.labels.values, self.entries[e])
            if place < len(words) and self.labels.values[place] == self.entries[e]:
                of[e] = words[place]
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


struct SideWords(Movable):
    """The words of some inputs as a route reads them, laid where an entry of the cluster label-pair table takes a vector
    from: slots of the resident store on an image that has one, else this value's own host words. Named again after the last
    run that reads an address of `at`."""
    var lent: MetricLent
    var arena: MetricArenaOwner
    var at: List[Int]

    def __init__(out self):
        self.lent = MetricLent()
        self.arena = MetricArenaOwner(0)
        self.at = List[Int]()

    def leave(mut self, route: MetricRoute, mut plan: MetricProgramPlan, offs: List[Int], n: Int) raises:
        """The `n` words at each arena offset of `offs` are this value's, once `plan` has run (`take`)."""
        for i in range(len(offs)):  # small-loop(the vectors: one or two)
            if route.store:
                var word = self.lent.codes(n)
                self.lent.kept.add(word, fold_x_slot(word), List[Int32]())
                plan.keep(offs[i], n, fold_x_slot(word))
                self.at.append(word)
            else:
                self.at.append(plan.want(offs[i], n, -1, 1))

    def take(mut self, route: MetricRoute, var arena: MetricArenaOwner):
        """The arena of the run of `leave`'s plan."""
        self.arena = arena^
        if not route.store:
            for i in range(len(self.at)):  # small-loop(the vectors)
                self.at[i] = self.arena.base() + 4 * self.at[i]


def sides_laid(route: MetricRoute, addresses: List[Int], n: Int, mut laid: SideWords) raises:
    """The `n` words the route reads at each of `addresses`, into `laid`: one program of their maps."""
    var plan = MetricProgramPlan()
    var offs = List[Int](capacity=len(addresses))
    for _ in range(len(addresses)):  # small-loop(the vectors)
        offs.append(plan.input(n))
    laid.leave(route, plan, offs, n)
    laid.take(route, metric_inputs_run(route, plan, addresses, List[Int](length=len(addresses), fill=n)))


def side_read(route: MetricRoute, address: Int, words: Int) raises -> MetricArenaOwner:
    """The `words` words the route reads at `address`, home, the first at offset 0: what a refusal looks for its first bad
    row in, or prints. Never on the way of a score."""
    var plan = MetricProgramPlan()
    _ = plan.want(plan.input(words), words, -1, 1)  # (a program's first input lies at 0)
    var addresses: List[Int] = [address]
    var sizes: List[Int] = [words]
    return metric_inputs_run(route, plan, addresses, sizes)


struct RankedSides(Movable):
    """Two sides of numbers coded among the distinct numbers of both, ascending (`sides_ranked`)."""
    var codes: SideWords  # the first side's codes, then the second's
    var count: Int        # the distinct numbers
    var whole_first: Bool
    var whole_second: Bool
    var finite: Bool

    def __init__(out self):
        self.codes = SideWords()
        self.count = 0
        self.whole_first = True
        self.whole_second = True
        self.finite = True


def sides_ranked(route: MetricRoute, first: Int, second: Int, n: Int, ids: Bool, mut got: RankedSides) raises:
    """`n` float32 numbers at `first` and as many at `second` (int32 with `ids`), each read as its number's place among the
    distinct ones of the two sides, ascending: numpy.unique's codes of both together. One program: a sort of the 2 n numbers,
    then a search a row; the codes stay where the metric runs and the count and the tests come home."""
    var plan = MetricProgramPlan()
    var a = plan.input(n)
    var b = plan.input(n)  # (after the first side's: the two are one vector of 2 n)
    if ids:
        plan.stage_op("as_float", n, [b, b])
    var broken_a = plan.want(plan.scan_flag(a, n, SIDE_SCAN_FRACTION), 1, -1, 1)
    var broken_b = plan.want(plan.scan_flag(b, n, SIDE_SCAN_FRACTION), 1, -1, 1)
    var unheld = plan.want(plan.scan_flag(a, 2 * n, SIDE_SCAN_NONFINITE), 1, -1, 1)
    var listed = distinct_stages(plan, a, 2 * n)
    var codes = plan.alloc(2 * n)
    plan.stage_op("rank_code", 2 * n, [listed[0], listed[1], a, codes])
    got.codes.leave(route, plan, [codes, codes + n], n)
    var addresses: List[Int] = [first, second]
    var sizes: List[Int] = [n, n]
    var arena = metric_inputs_run(route, plan, addresses, sizes)
    got.count = arena.i32(listed[1])
    got.whole_first = arena.i32(broken_a) == 0
    got.whole_second = arena.i32(broken_b) == 0
    got.finite = arena.i32(unheld) == 0
    got.codes.take(route, arena^)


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
