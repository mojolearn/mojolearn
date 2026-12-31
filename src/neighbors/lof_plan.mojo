# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native LocalOutlierFactor scratch and staged execution plans.

Public fit arrays and requested results are borrowed output descriptors. All
private distances, indices, query densities and decision buffers are Mojo
values. Stages keep finite refusal and public field reads at their old boundary
positions. The existing fused/tiled/unfused operations do all data computation.
"""
from std.math import floor
from neighbors.neighbors_native_driver import XnDriver
from core.admitted_cast_elements import admitted_cast_elements
from core.native_array_layout import NativeArrayLayout
from checks.numerics import pinned_mul_f64
from core.d64_math import lerp64  # numpy's step between two order statistics (lane w886)
from core.device_route import DeviceRoute
from core.member_device_io import member_handoff_part
from neighbors.handed_slot import HandedSlot


def lof_f32_address(values: List[Float32]) -> Int:
    # Empty Array scratch used address zero. Preserve the descriptor's null
    # refusal instead of depending on an empty List's allocation policy.
    return Int(values.unsafe_ptr()) if len(values) else 0


def lof_i32_address(values: List[Int32]) -> Int:
    return Int(values.unsafe_ptr()) if len(values) else 0


def lof_power_steps(count: Int) -> Tuple[Int, Int]:
    var padded = 1
    var bits = 0
    while padded < count:  # metadata: at most 63 power-of-two doublings
        padded *= 2
        bits += 1
    return (padded, bits * (bits + 1) // 2)


def lof_matrix_count(rows: Int, columns: Int) raises -> Int:
    # Reuse Array's shape/overflow refusal before replacing its private
    # storage with List. Mutable fitted k still reaches these same checks.
    var layout = NativeArrayLayout([rows, columns], 4)
    return layout.count


struct LofPlan(Movable):
    var rows: Int
    var reference_rows: Int
    var features: Int
    var neighbors: Int
    var exclude_self: Bool
    var unfused: Bool
    var squared: List[Float32]
    var indices: List[Int32]
    var distances: List[Float32]
    var densities: List[Float32]
    var scores: List[Float32]
    var decisions: List[Float32]
    # lane w997 (OPEN_WORK E2 (1)): neighbours another search LEFT ON THE DEVICE, as THE FOLD X WORDS (negative;
    # core/fold_x_word.mojo) of the slots that hold them, 0 none: the row numbers (int32 bits) in place of
    # `indices`, a query's distances in place of `distances`. The caller owns the slots past the plan's last
    # stage; the stages hand the device ops these words where they handed the lists' addresses.
    var indices_word: Int
    var distances_word: Int
    # lane w1149: THE PLAN'S OWN SCRATCH ON THE DEVICE (`stay`): each stage's result is then a slot of the plan's own, made
    # where its list was, and the next stage is given the slot's word where it was given the list's address. Every stage
    # downloaded its result and the next uploaded it again. The lists stay empty; the unfused selection keeps them
    var there: Bool
    var route: DeviceRoute
    var squared_slot: HandedSlot
    var indices_slot: HandedSlot
    var distances_slot: HandedSlot
    var densities_slot: HandedSlot
    var scores_slot: HandedSlot
    var decisions_slot: HandedSlot

    def __init__(out self, rows: Int, reference_rows: Int, features: Int,
        neighbors: Int, exclude_self: Bool, unfused: Bool = False):
        self.indices_word = 0
        self.distances_word = 0
        self.there = False
        self.route = DeviceRoute(0)
        self.squared_slot = HandedSlot()
        self.indices_slot = HandedSlot()
        self.distances_slot = HandedSlot()
        self.densities_slot = HandedSlot()
        self.scores_slot = HandedSlot()
        self.decisions_slot = HandedSlot()
        self.rows = rows
        self.reference_rows = reference_rows
        self.features = features
        self.neighbors = neighbors
        self.exclude_self = exclude_self
        self.unfused = unfused
        self.squared = List[Float32]()
        self.indices = List[Int32]()
        self.distances = List[Float32]()
        self.densities = List[Float32]()
        self.scores = List[Float32]()
        self.decisions = List[Float32]()

    def stay(mut self, route: DeviceRoute):
        """The stages' results stay on `route`'s device (`there`). A caller on a GPU library with the hand-off store says so
        once, before the first stage; a plan of no word keeps its empty lists."""
        self.route = route
        self.there = not self.unfused and self.rows * self.neighbors > 0

    def ids_into(mut self, at: Int):
        """The row numbers `select` finds go to `at`, the caller's: a host address, or the word of a slot. Said once, before
        `select`, which then makes no list or slot for them."""
        self.indices_word = at

    def select(mut self, driver: XnDriver, query: Int, reference: Int) raises -> Int:
        var status = List[Int32](length=1, fill=0)
        var f: Array[Float64, 0] = []
        if self.unfused:
            var matrix = List[Float32](length=lof_matrix_count(self.rows, self.reference_rows), fill=0)
            var a: Array[Int, 3] = [query, reference, lof_f32_address(matrix)]
            var p: Array[Int, 4] = [self.rows, self.reference_rows, self.features, Int(status.unsafe_ptr())]
            _ = driver.run("sqdist", a, p, f)
            self.squared = List[Float32](length=lof_matrix_count(self.rows, self.neighbors), fill=0)
            if self.indices_word == 0:
                self.indices = List[Int32](length=self.rows * self.neighbors, fill=0)
            var aa: Array[Int, 3] = [lof_f32_address(matrix), lof_f32_address(self.squared), self.indices_at()]
            var pp: Array[Int, 4] = [self.rows, self.reference_rows, self.neighbors, Int(self.exclude_self)]
            _ = driver.run("knn_select", aa, pp, f)
            _ = matrix^
        else:
            var squared = 0
            if self.there:
                squared = self.squared_slot.make(self.route, self.rows, self.neighbors)
                if self.indices_word == 0:
                    self.indices_word = self.indices_slot.make(self.route, self.rows, self.neighbors)
            else:
                self.squared = List[Float32](length=lof_matrix_count(self.rows, self.neighbors), fill=0)
                if self.indices_word == 0:
                    self.indices = List[Int32](length=self.rows * self.neighbors, fill=0)
                squared = lof_f32_address(self.squared)
            var a: Array[Int, 4] = [query, reference, squared, self.indices_at()]
            var p: Array[Int, 6] = [self.rows, self.reference_rows, self.features,
                self.neighbors, Int(self.exclude_self), Int(status.unsafe_ptr())]
            # TOMBSTONE: MOJOLEARN_XN_OLD_ITEMS (unmeasured old-path arm; the tiled / resident / fused forms are the only forms) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3758b6481a.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XN_OLD_ITEMS.patch
            _ = driver.run("knn_sq_tiled", a, p, f)
        return Int(status[0])

    def roots(mut self, driver: XnDriver, dst: Int) raises:
        var a: Array[Int, 2] = [self.squared_slot.word() if self.there else lof_f32_address(self.squared), dst]
        var p: Array[Int, 2] = [self.rows * self.neighbors, 2]
        var f: Array[Float64, 2] = [1.0, 0.0]
        _ = driver.run("unary", a, p, f)
        self.squared = List[Float32]()
        self.squared_slot = HandedSlot()

    def query_neighbors(mut self, driver: XnDriver, query: Int, reference: Int) raises -> Int:
        var status = self.select(driver, query, reference)
        if self.there:
            var word = self.distances_slot.make(self.route, self.rows, self.neighbors)
            self.distances_word = word
            self.roots(driver, word)
            return status
        self.distances = List[Float32](length=self.rows * self.neighbors, fill=0)
        var distance_address = lof_f32_address(self.distances)
        self.roots(driver, distance_address)
        return status

    def indices_at(self) -> Int:
        """Where the stages read the neighbours' row numbers: the slot's word when a search left them on the device
        (lane w997), else the list's address. One compare a stage."""
        return self.indices_word if self.indices_word != 0 else lof_i32_address(self.indices)

    def density(self, driver: XnDriver, distances: Int, fit_distances: Int, dst: Int, fit_rows: Int) raises:
        var a: Array[Int, 4] = [distances, self.indices_at(), fit_distances, dst]
        var p: Array[Int, 3] = [self.neighbors, self.rows, fit_rows]
        var f: Array[Float64, 0] = []
        _ = driver.run("lof_lrd", a, p, f)

    def score(self, driver: XnDriver, fit_densities: Int, densities: Int, dst: Int, fit_rows: Int) raises:
        var a: Array[Int, 4] = [self.indices_at(), fit_densities, densities, dst]
        var p: Array[Int, 3] = [self.neighbors, self.rows, fit_rows]
        var f: Array[Float64, 0] = []
        _ = driver.run("lof_score", a, p, f)

    def query_density(mut self, driver: XnDriver, fit_distances: Int, fit_rows: Int) raises:
        if self.there:
            _ = self.densities_slot.make(self.route, self.rows, 1)
        else:
            self.densities = List[Float32](length=self.rows, fill=0)
        # (the query's distances: a slot's word when a search left them on the device, lane w997)
        var distances = self.distances_word if self.distances_word != 0 else lof_f32_address(self.distances)
        self.density(driver, distances, fit_distances, self.densities_at(), fit_rows)

    def densities_at(self) -> Int:
        """Where the score stage reads the query's densities (`indices_at`'s rule), as `scores_at` and `decisions_at` say it
        of the stages after it."""
        return self.densities_slot.word() if self.there else lof_f32_address(self.densities)

    def scores_at(self) -> Int:
        return self.scores_slot.word() if self.there else lof_f32_address(self.scores)

    def decisions_at(self) -> Int:
        return self.decisions_slot.word() if self.there else lof_f32_address(self.decisions)

    def query_score(mut self, driver: XnDriver, fit_densities: Int, fit_rows: Int) raises:
        if self.there:
            _ = self.scores_slot.make(self.route, self.rows, 1)
        else:
            self.scores = List[Float32](length=self.rows, fill=0)
        self.score(driver, fit_densities, self.densities_at(), self.scores_at(), fit_rows)

    def decision(self, driver: XnDriver, dst: Int, shift: Float64) raises:
        var a: Array[Int, 2] = [self.scores_at(), dst]
        var p: Array[Int, 2] = [self.rows, 6]
        var f: Array[Float64, 2] = [1.0, shift]
        _ = driver.run("unary", a, p, f)

    def query_decision(mut self, driver: XnDriver, shift: Float64) raises:
        if self.there:
            _ = self.decisions_slot.make(self.route, self.rows, 1)
        else:
            self.decisions = List[Float32](length=self.rows, fill=0)
        self.decision(driver, self.decisions_at(), shift)


def _lof_sort(driver: XnDriver, score: Int, count: Int, sorted_columns: Int, sorted_scores: Int) raises:
    """The `count` scores in order, by the family's row sort of one row."""
    var offsets: List[Int32] = [0, Int32(count)]
    var columns = List[Int32](length=count, fill=0)
    var network = lof_power_steps(count)
    var a: Array[Int, 5] = [Int(offsets.unsafe_ptr()), lof_i32_address(columns), score, sorted_columns, sorted_scores]
    var p: Array[Int, 4] = [1, count, network[0], network[1]]
    var f: Array[Float64, 0] = []
    _ = driver.run("p2m_row_sort", a, p, f)
    _ = offsets^
    _ = columns^


def lof_offset_there(driver: XnDriver, route: DeviceRoute, score: Int, count: Int, contamination: Float64) raises -> Float64:
    """`lof_offset` of scores in the slot `score` names (lane w1149): the same sort, its answer left in slots, of which the
    two order statistics come to the host, as a fitted number does."""
    var columns = HandedSlot()
    var ordered = HandedSlot()
    var columns_word = columns.make(route, count, 1)
    var ordered_word = ordered.make(route, count, 1)
    _lof_sort(driver, score, count, columns_word, ordered_word)
    var position = pinned_mul_f64(pinned_mul_f64(100.0, contamination) / 100.0, Float64(count - 1))
    var lo = Int(floor(position))
    var two = member_handoff_part(ordered.slot, lo, 1, min(lo + 1, count - 1))
    _ = columns.given()  # (written by the sort above)
    return Float64(Float32(lerp64(Float64(two[0]), Float64(two[1]), position - Float64(lo))))


def lof_percentile(driver: XnDriver, score: Int, count: Int, q: Float64) raises -> Float64:
    """Existing row-sort and linear two-order-statistic interpolation."""
    var sorted_columns = List[Int32](length=count, fill=0)
    var sorted_scores = List[Float32](length=count, fill=0)
    _lof_sort(driver, score, count, lof_i32_address(sorted_columns), lof_f32_address(sorted_scores))
    _ = sorted_columns^
    var position = pinned_mul_f64(q / 100.0, Float64(count - 1))
    var lo = Int(floor(position))
    var hi = min(lo + 1, count - 1)
    return lerp64(Float64(sorted_scores[lo]), Float64(sorted_scores[hi]), position - Float64(lo))


def lof_offset(driver: XnDriver, score: Int, count: Int, contamination: Float64) raises -> Float64:
    var q = pinned_mul_f64(100.0, contamination)
    return Float64(Float32(lof_percentile(driver, score, count, q)))


def lof_sign_into(driver: XnDriver, score: Int, dst: Int, count: Int, mode: Int, threshold: Float64) raises:
    """The labels -1 and 1 of `count` scores into the int32 words at `dst`: a host address, or the hand-off slot a negative
    word names (lane w1132b)."""
    var a: Array[Int, 2] = [score, dst]
    var p: Array[Int, 2] = [count, mode]
    var f: Array[Float64, 1] = [threshold]
    _ = driver.run("p2m_sign_label", a, p, f)


struct LofLabelsPlan(Movable):
    var labels: List[Int32]

    def __init__(out self, count: Int):
        self.labels = List[Int32](length=count, fill=0)

    def classify(mut self, driver: XnDriver, score: Int, mode: Int, threshold: Float64) raises:
        if len(self.labels) == 0:
            return
        lof_sign_into(driver, score, lof_i32_address(self.labels), len(self.labels), mode, threshold)

    def write_i64(self, dst: Int) raises:
        if admitted_cast_elements(lof_i32_address(self.labels), 2, dst, 3, len(self.labels)) != 0:
            raise Error("TypeError: mojolearn: an element does not fit <i8")
