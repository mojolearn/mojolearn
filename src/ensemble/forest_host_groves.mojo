# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `parallel_groves` forest prediction on the host, for a box with no GPU
(the CPU training lane, rf-clf-balanced-parallel and
et-reg-bootstrap-parallel, 2026-09-15).

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu` or a `DeviceContext`.
`core/forest_inference.mojo` holds the device kernels and imports `std.gpu`
at module level, so its arithmetic is RESTATED here, not imported, with the
line of each routine it MIRRORS; a disagreement between the two is a finding.

WHAT IS MIRRORED. `inference_engine="parallel_groves"` predicts through the
resident snapshot (`bindings/forest_inference_binding.mojo`,
`core/forest_inference_model.mojo`), whose one launch is
`launch_forest_inference[RF_INPUT, GROVE=True]`
(`core/forest_inference.mojo:203-250`):

  * `reached_leaf` (`:47-79`, the separate-arrays layout; the packed layout
    of `MOJOLEARN_FOREST_PACKED_NODES` walks the same nodes to the same
    leaf): the finite-key compare of `finite_key` (`:39-44`, signed zeros
    equal, a subnormal kept), the RandomForest input flushed first
    (`RF_INPUT`), right child = left + 1.
  * `forest_vector_grove32_kernel` (`:148-200`, 2 to 8 outputs) and
    `forest_grove32_kernel` (`:101-133`, 1 or more than 8): per row and
    output, lane `g` of 32 adds trees `g, g+32, ...` through `forest_add`
    (`:34-36`, both operands and the result flushed) into a zero, then the
    shuffle-down reduction for step 16, 8, 4, 2, 1 (lane `< step` adds lane
    `+ step`; every lane read in a step is one no lane writes in it), then
    lane 0's sum flushed, divided by `Float32(trees)` through
    `identical_div` and flushed again. The vector kernel runs the same
    arithmetic per output; only the traversal is shared.
  * the refusals the device path raises: non-finite thresholds, leaves or
    inputs (`require_finite`, `:252-255`, and `require_finite_pointer`), a
    non-finite result, and a malformed tree (`validate_flat_forest`,
    `:258-301`, restated as the walk checks below).

THREADS (DEVIATION 2960, lane/forest-groves-cpu-and-speed, 2026-09-17).
`predict_into` fans its rows out to host threads the way DEVIATION 2900
fans the sequential walk out (`core/forest_host_predict.mojo`): the same
`MOJOLEARN_CPU_THREADS` reading, contiguous row ranges, a task never
under `FOREST_HOST_MIN_ROWS_PER_TASK` rows. Each row's arithmetic is
`_predict_row` below, the per-row body of the pre-2960 loop moved into a
function and otherwise untouched: 32 lane sums, lane `g` adding trees `g,
g+32, ...` in increasing order, the 16/8/4/2/1 fold, one division. A
thread owns whole rows and its own 32-lane scratch, so no output bit
depends on the thread count. Since this lane the shipped forest host
binding (`bindings/_mojolearn_forest_host.mojo`) runs this engine for a
`-parallel-groves-1` archive, as the rf and trees host families already
did for a GPU class on a CPU-only install.

THE FAULT ARMS (ensemble/sabotage/): w1084e_groves_divisor_host divides the fold
by `trees + 1`; w1084ea_host_groves_left_fold adds the lanes in lane order.
"""
from core.host_parallel import host_parallelize
from std.memory import bitcast, ArcPointer
from core.shared_slot import shared_slot_lock, shared_slot_unlock

from checks.numerics import ftz, identical_div
from ensemble.missing_side import (  # lane w1101b
    MISSING_SIDE_LEFT, missing_column, missing_is, missing_side, missing_word_bound,
)
from ensemble.forest_host_predict import (
    host_task_count,
    host_worker_count,
)


comptime GROVE_LANES = 32


def _finite_key(value: Float32) -> UInt32:
    """`finite_key`, `core/forest_inference.mojo:39-44`."""
    var bits = bitcast[DType.uint32](value)
    if (bits & UInt32(0x7FFFFFFF)) == UInt32(0):
        bits = UInt32(0)
    if (bits & UInt32(0x80000000)) != UInt32(0):
        return ~bits
    return bits ^ UInt32(0x80000000)


def _forest_add(a: Float32, b: Float32) -> Float32:
    """`forest_add`, `core/forest_inference.mojo:34-36`."""
    return ftz(ftz(a) + ftz(b))


def _is_finite(value: Float32) -> Bool:
    return (bitcast[DType.uint32](value) & UInt32(0x7F800000)) != UInt32(0x7F800000)


def _is_infinite(value: Float32) -> Bool:
    """(lane w1101b) An infinity, by its bits: what a MISSING snapshot's rows are refused for (a NaN is a missing
    value)."""
    return (bitcast[DType.uint32](value) & UInt32(0x7FFFFFFF)) == UInt32(0x7F800000)


struct HostGroveForest(Movable):
    """The resident snapshot's five arrays and dimensions, validated once at
    prepare as `ResidentForest.__init__` validates them."""

    var offsets: List[Int32]
    var columns: List[Int32]
    var thresholds: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]
    var features: Int
    var outputs: Int
    var trees: Int
    #: (lane w1101b) A MISSING SNAPSHOT (ensemble/forest_inference_model.mojo `ResidentForest.missing`, the same model
    #: form): a split node's column word is `4 * column + side` (ensemble/missing_side.mojo), its rows may hold a NaN
    #: (an infinity is refused) and its walk is `reached_leaf`'s MISSING instantiation, chosen once per row task.
    var missing: Bool

    def __init__(
        out self,
        var offsets: List[Int32],
        var columns: List[Int32],
        var thresholds: List[Float32],
        var left: List[Int32],
        var leaves: List[Float32],
        features: Int,
        outputs: Int,
        missing: Bool = False,
    ) raises:
        # `validate_flat_forest`, `ensemble/forest_inference.mojo:258-301`.
        if features < 1 or outputs < 1 or len(offsets) < 2:
            raise Error("forest inference requires rows>=0, features/outputs/trees>=1")
        # (lane w1101b) the bound of a column WORD (ensemble/missing_side.mojo `missing_word_bound`)
        var column_bound = missing_word_bound(features) if missing else features
        self.missing = missing
        var nodes = len(columns)
        if nodes < 1 or nodes > 2147483647 // outputs:
            raise Error("forest inference leaf element count exceeds Int32 range")
        if len(thresholds) != nodes or len(left) != nodes or len(leaves) != nodes * outputs:
            raise Error("forest inference flat array shape mismatch")
        if offsets[0] != Int32(0) or Int(offsets[len(offsets) - 1]) != nodes:
            raise Error("forest inference offsets must cover all nodes")
        for i in range(nodes):
            if not _is_finite(thresholds[i]):
                raise Error("forest inference prototype requires finite Float32 values")
        for i in range(nodes * outputs):
            if not _is_finite(leaves[i]):
                raise Error("forest inference prototype requires finite Float32 values")
        for t in range(len(offsets) - 1):
            var base = Int(offsets[t])
            var end = Int(offsets[t + 1])
            if base < 0 or end <= base or end > nodes:
                raise Error("forest inference offsets must be strictly increasing")
            var seen = List[UInt8](length=end - base, fill=UInt8(0))
            var pending: List[Int] = [0]
            var visited = 0
            while len(pending) > 0:
                var local = pending.pop()
                if seen[local] != UInt8(0):
                    raise Error("forest inference requires acyclic trees without shared children")
                seen[local] = UInt8(1)
                visited += 1
                var node = base + local
                var child = Int(left[node])
                if child != -1:
                    if (
                        child < 0 or child + 1 >= end - base or columns[node] < Int32(0)
                        or Int(columns[node]) >= column_bound
                    ):
                        raise Error("forest inference feature/child index out of bounds")
                    pending.append(child)
                    pending.append(child + 1)
            if visited != end - base:
                raise Error("forest inference tree contains unreachable nodes")
        self.trees = len(offsets) - 1
        self.offsets = offsets^
        self.columns = columns^
        self.thresholds = thresholds^
        self.left = left^
        self.leaves = leaves^
        self.features = features
        self.outputs = outputs

    def reached_leaf[RF_INPUT: Bool, MISSING: Bool = False](
        self, x: MutPointer[Float32, MutUntrackedOrigin], tree: Int, row: Int
    ) -> Int:
        """`reached_leaf`, `core/forest_inference.mojo:47-79`. MISSING (lane w1101b, compile time; ensemble/
        forest_inference.mojo `reached_leaf`'s separate-array missing form, the same statements): the column word
        carries the node's side, which a NaN (told by its bits) takes; no load is added."""
        comptime if MISSING:
            var base_m = Int(self.offsets[tree])
            var node_m = base_m
            var child_m = Int(self.left[node_m])
            while child_m != -1:
                var word = self.columns[node_m]
                var value_m = x[unsafe_offset=row * self.features + Int(missing_column(word))]
                comptime if RF_INPUT:
                    value_m = ftz(value_m)
                var left_m = _finite_key(value_m) <= _finite_key(self.thresholds[node_m])
                if missing_is(value_m):
                    left_m = missing_side(word) == Int32(MISSING_SIDE_LEFT)
                node_m = base_m + child_m + (0 if left_m else 1)
                child_m = Int(self.left[node_m])
            return node_m
        var base = Int(self.offsets[tree])
        var node = base
        var child = Int(self.left[node])
        while child != -1:
            var value = x[unsafe_offset=row * self.features + Int(self.columns[node])]
            comptime if RF_INPUT:
                value = ftz(value)
            var go_left = _finite_key(value) <= _finite_key(self.thresholds[node])
            node = base + child + (0 if go_left else 1)
            child = Int(self.left[node])
        return node

    def _predict_row[RF_INPUT: Bool, MISSING: Bool = False](
        self,
        x: MutPointer[Float32, MutUntrackedOrigin],
        output: MutPointer[Float32, MutUntrackedOrigin],
        sums: MutPointer[Float32, MutUntrackedOrigin],
        row: Int,
        outputs: Int,
        divisor: Float32,
    ):
        """One row of the grove kernels: `sums` is this thread's
        `GROVE_LANES * outputs` scratch. The body is the pre-2960 loop."""
        # TOMBSTONE: MOJOLEARN_TREES_T34_CHUNK_FOLD (IDENTICAL opt-in 32-tree chunk fold version; no A/B recorded) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at cfad8788a0.
        # Restore: git apply experiments/removed/MOJOLEARN_TREES_T34_CHUNK_FOLD.patch; record in docs/TOMBSTONES.md.
        for lane in range(GROVE_LANES):
            for c in range(outputs):
                sums[unsafe_offset=lane * outputs + c] = Float32(0.0)
            var tree = lane
            while tree < self.trees:
                var node = self.reached_leaf[RF_INPUT, MISSING](x, tree, row)
                for c in range(outputs):
                    sums[unsafe_offset=lane * outputs + c] = _forest_add(
                        sums[unsafe_offset=lane * outputs + c], self.leaves[node * outputs + c]
                    )
                tree += GROVE_LANES
        var step = GROVE_LANES // 2
        while step > 0:
            for lane in range(step):
                for c in range(outputs):
                    sums[unsafe_offset=lane * outputs + c] = _forest_add(
                        sums[unsafe_offset=lane * outputs + c], sums[unsafe_offset=(lane + step) * outputs + c]
                    )
            step //= 2
        for c in range(outputs):
            output[unsafe_offset=row * outputs + c] = ftz(identical_div(ftz(sums[unsafe_offset=c]), divisor))

    def predict_into[RF_INPUT: Bool](
        self,
        x: MutPointer[Float32, MutUntrackedOrigin],
        output: MutPointer[Float32, MutUntrackedOrigin],
        rows: Int,
        features: Int,
        outputs: Int,
        workers: Int = 0,
    ) raises:
        """`ResidentForest.predict_into` (`core/forest_inference_model.mojo`)
        through the grove kernels, row by row and output by output; the rows
        fan out to host threads (DEVIATION 2960), `workers` as
        `host_worker_count` reads it."""
        if features != self.features or outputs != self.outputs:
            raise Error("resident forest dimensions differ from prepared snapshot")
        if rows < 0 or rows > 2147483647 // features or rows > 2147483647 // outputs:
            raise Error("resident forest prediction dimensions exceed Int32")
        if rows == 0:
            return
        var divisor = Float32(self.trees)
        var tasks = host_task_count(rows, host_worker_count(workers))
        var chunk = (rows + tasks - 1) // tasks
        # 1: a non-finite input in the task's rows (`require_finite_pointer`
        # on x, refused before any row of that task is walked); 2: a
        # non-finite result (`require_finite_pointer` on the output).
        var failed = List[Int](length=tasks, fill=0)
        var scratch = List[Float32](length=tasks * GROVE_LANES * outputs, fill=Float32(0.0))
        var sp = Pointer(to=self)
        var fp = failed.unsafe_ptr()
        var scp = scratch.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var missing = self.missing

        def _rows_task(c: Int) {imm sp, imm fp, imm scp, imm x, imm output, imm chunk,
                                imm rows, imm features, imm outputs, imm divisor, imm missing}:
            var lo = c * chunk
            var hi = lo + chunk
            if hi > rows:
                hi = rows
            var sums = scp.unsafe_offset(c * GROVE_LANES * outputs)
            if missing:
                # (lane w1101b) A MISSING SNAPSHOT's task, chosen once per task: a NaN is a missing value (an infinity
                # is refused) and the rows walk `_predict_row`'s MISSING instantiation
                for i in range(lo * features, hi * features):  # native data loop (the task's input words)
                    if _is_infinite(x[unsafe_offset=i]):
                        fp.unsafe_store(c, 1)
                        return
                for row in range(lo, hi):  # native data loop (the task's rows)
                    sp[]._predict_row[RF_INPUT, True](x, output, sums, row, outputs, divisor)
            else:
                for i in range(lo * features, hi * features):
                    if not _is_finite(x[unsafe_offset=i]):
                        fp.unsafe_store(c, 1)
                        return
                for row in range(lo, hi):
                    sp[]._predict_row[RF_INPUT](x, output, sums, row, outputs, divisor)
            for i in range(lo * outputs, hi * outputs):
                if not _is_finite(output[unsafe_offset=i]):
                    fp.unsafe_store(c, 2)
                    return

        if tasks == 1:
            _rows_task(0)
        else:
            host_parallelize(_rows_task, tasks, 16 * rows * self.trees)
        _ = len(scratch)
        for c in range(tasks):
            if failed[c] != 0:
                raise Error("forest inference prototype requires finite Float32 values")


struct _HostGroveTable(Movable):
    """The grove registry's shared state, in heap storage of its own
    (`HostGroveRegistry`, THE TABLE IS BEHIND A POINTER)."""

    var entries: Dict[Int, ArcPointer[HostGroveForest]]
    var next_id: Int

    def __init__(out self):
        self.entries = Dict[Int, ArcPointer[HostGroveForest]]()
        self.next_id = 1


struct HostGroveRegistry(Defaultable, Movable):
    """`ForestRegistry` (`core/forest_inference_model.mojo`): monotonically
    increasing handles, never pointers. `lock` guards the table for one
    dictionary step; a prediction holds its snapshot by a copy of the
    `ArcPointer` (`lease`) and walks with no lock, so nothing here relies on
    the GIL (lane fx-gil, 2026-11-21).

    THE TABLE IS BEHIND A POINTER (lane gd-dart-threads, 2026-11-25; the
    form of core/forest_export_run.mojo and core/msel_host.mojo). `entries`
    and `next_id` were fields read through the method's `self`, which the
    compiler may load before the lock's compare-and-swap and keep: two
    prepares could mint one handle, a lease could probe a Dict another
    thread was rehashing. They live in `_HostGroveTable`, the one element of
    the heap List `cell`, reached through `_table()` after the lock. Slots
    V3."""

    var lock: List[Int64]
    #: exactly one `_HostGroveTable`, never grown, so its address is stable
    var cell: List[_HostGroveTable]

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.cell = List[_HostGroveTable]()
        self.cell.append(_HostGroveTable())

    def _word(self) -> MutPointer[Int64, MutUntrackedOrigin]:
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self.lock.unsafe_ptr()))

    def _table(self) -> MutPointer[_HostGroveTable, MutUntrackedOrigin]:
        return MutPointer[_HostGroveTable, MutUntrackedOrigin](unsafe_from_address=Int(self.cell.unsafe_ptr()))

    def prepare(self, var model: HostGroveForest) raises -> Int:
        var kept = ArcPointer[HostGroveForest](model^)
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            if table[].next_id == 9223372036854775807:
                raise Error("resident forest handle space exhausted")
            var handle = table[].next_id
            table[].next_id += 1
            table[].entries[handle] = kept.copy()
            return handle
        finally:
            shared_slot_unlock(word)

    def lease(self, handle: Int) raises -> Optional[ArcPointer[HostGroveForest]]:
        """The snapshot of `handle`, held for the caller's prediction; empty
        for an unknown or released handle (the caller refuses in its words)."""
        var found = Optional[ArcPointer[HostGroveForest]]()
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            if handle in table[].entries:
                found = table[].entries[handle].copy()
        finally:
            shared_slot_unlock(word)
        return found^

    def release(self, handle: Int) raises:
        var retired = Optional[ArcPointer[HostGroveForest]]()
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            if handle not in table[].entries:
                raise Error("unknown or released resident forest handle")
            retired = table[].entries.pop(handle)
        finally:
            shared_slot_unlock(word)
        # freed here, or when the last prediction that holds it returns
        _ = retired^
