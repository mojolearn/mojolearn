# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Owned GPU inference snapshots, shared by RF/ET binding registries.

nvForest26.08 cef3a50d caches an owning inference model; cuML26.08
randomforest_common.pyx:675-693 retains that model across predictions.
FOREST-RESIDENT-1: explicit monotonically increasing registry IDs replace the
Cython owning-object boundary. No call here relies on the GIL (lane fx-gil,
2026-11-21): the registry and the workspace pool each have a lock word held
for one dictionary or list step, never across a launch; a prediction holds
its snapshot by an `ArcPointer` and a workspace of its own for the call.
Snapshots own model buffers and a context; release drops buffers before context.
Only input validation/upload and result readback recur per prediction.
"""
from std.sys.compile import is_defined
from std.memory import bitcast, ArcPointer
from std.time import perf_counter_ns
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_APPLE, COLUMN_NVIDIA, COLUMN_AMD
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from ensemble.forest_inference import (
    _forest_shape_checks, forest_pack_device, launch_forest_inference, launch_forest_argmax, forest_count_equal,
    forest_count_equal_groups, FOREST_PACKED_NODES,
    device_all_finite, enqueue_count_equal, enqueue_infinite_flag,
)
from core.device_room import device_room  # lane w1448 (`resident_answers`)
from ensemble.forest_members_types import FOREST_MEMBER_FITTED, ForestAnswers
from ensemble.forest_inference_pool import PooledForest, forest_device_count
from core.neural_context import process_ctx
from core.fold_x_device import fold_x_fill
from core.fold_x_device import fold_x_store_into  # lane w1027: a prediction's output left in a hand-off slot
from core.admitted_finite_status import enqueue_finite_status
# TOMBSTONE: MOJOLEARN_TREES_T34_CHUNK_FOLD (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 08081353e1.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T34_CHUNK_FOLD.expdel2-04-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TREES_T38_FUSED_LABELS (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 1caa34cfb3.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T38_FUSED_LABELS.expdel2-04-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TREES_T37_WORKSPACE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 9d8b51b0a6.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T37_WORKSPACE.expdel2-04-base.patch; record in docs/TOMBSTONES.md.
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_wait_lock, shared_slot_unlock


#: The resident path checks its input and output for non-finite values on
#: the device where they land (`device_all_finite`, core/forest_inference);
#: the host scans of DEVIATION 2962 are gone (cpu-gpu-cleanup); the upload
#: reads the caller's rows. `MOJOLEARN_FOREST_PROFILE=1` prints one
#: line per call with the nanoseconds of each stage, the stream drained
#: between stages so the numbers attribute; it is a diagnostic build, never
#: a timed arm.
# TOMBSTONE: MOJOLEARN_FOREST_PINNED_STAGE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 28a3c1be2b.
# Restore: git apply experiments/removed/MOJOLEARN_FOREST_PINNED_STAGE.patch; record in docs/TOMBSTONES.md.
comptime FOREST_PROFILE = is_defined["MOJOLEARN_FOREST_PROFILE"]()

#: gap-fails2 (2026-10-02): every resident snapshot of one registry (RF or
#: ET, per numeric tier) runs on ONE process-lifetime context
#: (`process_ctx`) and borrows ONE input/output workspace (`ForestIOWorkspace`,
#: exact size, released with the registry's last snapshot) instead of a
#: context and an X-sized device workspace per snapshot. AdaBoost keeps 50
#: one-tree members alive: on istella (1,000,000 x 220, 880 MB) the 0.8.34
#: NVIDIA board held 47 X-sized workspaces, 41 GB, and the next fit ran the
#: L40S out of memory. One workspace serves every snapshot while calls come
#: one at a time (the doors, which hold the GIL); same kernels, same
#: launches, no bit moves.
#: Lane fx-gil (2026-11-21): the registry keeps a POOL of such workspaces
#: (`ForestIOPool`). A prediction takes an idle one for the length of its
#: call and puts it back; a second prediction running at the same moment (a
#: member on another worker, no GIL) finds none idle and gets its own. Calls
#: one at a time therefore still share one workspace (the 41 GB case is
#: unchanged); W predictions at once hold W. The pool's lock word is held
#: for the list step only.
# TOMBSTONE: MOJOLEARN_FOREST_PER_MODEL_IO (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at c9c333f2d7.
# Restore: git apply experiments/removed/MOJOLEARN_FOREST_PER_MODEL_IO.patch; record in docs/TOMBSTONES.md.
def forest_ordered_resident_policy[
    column: Int, mode: Int, forced: Bool, disabled: Bool
]() -> Bool:
    """Strict ordered resident defaults on every supported GPU vendor."""
    return not disabled and (
        ((mode == NUMERIC_FAST or mode == NUMERIC_IDENTICAL) and (
            column == COLUMN_APPLE
            or column == COLUMN_NVIDIA
            or column == COLUMN_AMD
        ))
        or (mode == NUMERIC_IDENTICAL and forced)
    )


#: Retain the resident model/workspaces while launching the strict
#: increasing-tree kernel. H100 full-buffer qualification promotes this for
#: Apple, NVIDIA and AMD in FAST/IDENTICAL.
#: Since 2026-09-22 this is the DEFAULT of a per-snapshot choice
#: (`ResidentForest.ordered`, forest_prepare_gpu's optional 4th param): an
#: IDENTICAL caller names it, strict for `auto` (the sequential bits) and
#: the 32-grove graph for an explicit `parallel_groves` (the recorded fold,
#: which the CPU host groves engine also computes). As a bare compiled
#: default it moved recorded IDENTICAL parallel_groves cells on every GPU.
# TOMBSTONE: MOJOLEARN_FOREST_ORDERED_RESIDENT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 39d9cbb242.
# Restore: git apply experiments/removed/MOJOLEARN_FOREST_ORDERED_RESIDENT.patch; record in docs/TOMBSTONES.md.
comptime FOREST_ORDERED_RESIDENT = forest_ordered_resident_policy[
    TARGET_COLUMN,
    GLOBAL_NUMERIC_MODE,
    False,
    False,
]()
# TOMBSTONE: MOJOLEARN_FOREST_ORDERED_RESIDENT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 057d3cc56b.
# Restore: git apply experiments/removed/MOJOLEARN_FOREST_ORDERED_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.


struct ForestIOWorkspace(Defaultable, Movable):
    """The input/output workspace every shared-context resident snapshot of
    one registry borrows. Exact size:
    a call of another size releases and reallocates, as a snapshot's own
    workspace did (FOREST-IO-REUSE-1)."""
    var input: Optional[DeviceBuffer[DType.float32]]
    var output: Optional[DeviceBuffer[DType.float32]]
    var label: Optional[DeviceBuffer[DType.int32]]
    var input_len: Int
    var output_len: Int
    var label_len: Int
    #: The staged input (lane perf-sweep-trees, 2026-11-05): while
    #: `staged_len` > 0, the first `staged_len` values of `input` are the
    #: caller's host rows at `staged_addr`, uploaded and scanned finite once
    #: by `stage`. An ensemble's public call stages its X before its members
    #: predict and unstages after; each member's resident prediction on those
    #: same rows then skips its own upload and input scan. Before it every
    #: member copied X to the device again (AdaBoost's 50 one-tree members,
    #: 50 uploads of the same rows). Same kernels, same inputs: no bit moves.
    var staged_addr: Int
    var staged_len: Int
    #: The two-word finite status and its pinned host pair of the call that
    #: holds this workspace (lane fx-gil: they were the snapshot's, which two
    #: predictions of one snapshot at once would share). Created at the
    #: workspace's first prediction and kept across resizes.
    var status_dev: Optional[DeviceBuffer[DType.int32]]
    var status_host: Optional[HostBuffer[DType.int32]]

    def __init__(out self):
        self.status_dev = Optional[DeviceBuffer[DType.int32]]()
        self.status_host = Optional[HostBuffer[DType.int32]]()
        self.input = Optional[DeviceBuffer[DType.float32]]()
        self.output = Optional[DeviceBuffer[DType.float32]]()
        self.label = Optional[DeviceBuffer[DType.int32]]()
        self.input_len = 0
        self.output_len = 0
        self.label_len = 0
        self.staged_addr = 0
        self.staged_len = 0

    def release(mut self):
        self.input = None
        self.output = None
        self.label = None
        self.input_len = 0
        self.output_len = 0
        self.label_len = 0
        self.staged_addr = 0
        self.staged_len = 0

    def ensure_status(mut self, ctx: DeviceContext) raises:
        """The held status pair, created once per workspace."""
        if self.status_dev and self.status_host:
            return
        self.status_dev = ctx.enqueue_create_buffer[DType.int32](2)
        self.status_host = ctx.enqueue_create_host_buffer[DType.int32](2)

    def _input_fits(self, n_in: Int) -> Bool:
        return self.input_len == n_in

    def is_staged(self, addr: Int, n: Int) -> Bool:
        """True when the input buffer holds the staged rows `addr`, `n`."""
        return n > 0 and self.staged_len == n and self.staged_addr == addr and self.input_len >= n

    def unstage(mut self):
        self.staged_addr = 0
        self.staged_len = 0

    def stage_input(mut self, ctx: DeviceContext, x: MutPointer[Float32, MutAnyOrigin], n: Int) raises -> Bool:
        """Upload `n` host values at `x` into the input buffer and scan them
        on the device; True when they are staged. Non-finite rows are not
        staged: each member then uploads and refuses them itself, with its
        own words."""
        self.unstage()
        if n <= 0:
            return False
        if not self._input_fits(n):
            self.input = None
            self.input_len = 0
            try:
                self.input = ctx.enqueue_create_buffer[DType.float32](n)
            except e:
                ctx.synchronize()
                self.input = None
                raise e
            self.input_len = n
        try:
            # host rows, or a hand-off slot's (lane w833: a meta-estimator handed a slot stages it once for its members)
            fold_x_fill(ctx, self.input.value().create_sub_buffer[DType.float32](0, n), Int(x), n)
            if not device_all_finite(ctx, self.input.value(), n):
                ctx.synchronize()
                return False
            ctx.synchronize()
        except e:
            ctx.synchronize()
            raise e
        self.staged_addr = Int(x)
        self.staged_len = n
        return True

    def prepare(mut self, ctx: DeviceContext, n_in: Int, n_out: Int) raises:
        if self.input_len == n_in and self.output_len == n_out:
            return
        if self.staged_len > 0 and self.staged_len == n_in and self._input_fits(n_in):
            # Keep the staged rows: only the output buffer is resized.
            self.output = None
            self.output_len = 0
            try:
                self.output = ctx.enqueue_create_buffer[DType.float32](n_out)
            except e:
                ctx.synchronize()
                self.output = None
                raise e
            self.output_len = n_out
            return
        self.release()
        try:
            self.input = ctx.enqueue_create_buffer[DType.float32](n_in)
            self.output = ctx.enqueue_create_buffer[DType.float32](n_out)
        except e:
            ctx.synchronize()
            self.release()
            raise e
        self.input_len = n_in
        self.output_len = n_out

    def prepare_output(mut self, ctx: DeviceContext, n_out: Int) raises:
        """The output buffer at exactly `n_out` words, the input buffer
        (and a staged input) untouched: a prediction on device rows
        (`ResidentForest.predict_rows_into`) reads its own input buffer."""
        if self.output_len == n_out:
            return
        self.output = None
        self.output_len = 0
        try:
            self.output = ctx.enqueue_create_buffer[DType.float32](n_out)
        except e:
            ctx.synchronize()
            self.output = None
            raise e
        self.output_len = n_out

    def prepare_label(mut self, ctx: DeviceContext, rows: Int) raises:
        if self.label_len == rows:
            return
        self.label = None
        self.label_len = 0
        self.label = ctx.enqueue_create_buffer[DType.int32](rows)
        self.label_len = rows


struct _ForestIOIdle(Movable):
    """The pool's idle list, in heap storage of its own (`ForestIOPool`,
    THE TABLE IS BEHIND A POINTER)."""

    var idle: List[ArcPointer[ForestIOWorkspace]]

    def __init__(out self):
        self.idle = List[ArcPointer[ForestIOWorkspace]]()


struct ForestIOPool(Defaultable, Movable):
    """The idle workspaces of one registry. `take` hands the most recently
    returned one to a call (so calls one at a time reuse one workspace and
    find the rows an ensemble staged), or a new one when none is idle;
    `give` returns it. The lock word guards the list step only: no device
    call, no allocation of a buffer and no launch happens under it.

    THE TABLE IS BEHIND A POINTER (lane gd-dart-threads, 2026-11-25; the
    form of core/forest_export_run.mojo and core/msel_host.mojo). `idle` was
    a field read through the method's `self`, which the compiler may load
    before the lock's compare-and-swap and keep: two concurrent predictions
    could pop one workspace twice or append to a stale list header. It lives
    in `_ForestIOIdle`, the one element of the heap List `cell`, reached
    through `_table()` after the lock. Slots V3."""
    var lock: List[Int64]
    #: exactly one `_ForestIOIdle`, never grown, so its address is stable
    var cell: List[_ForestIOIdle]

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.cell = List[_ForestIOIdle]()
        self.cell.append(_ForestIOIdle())

    def _word(self) -> MutPointer[Int64, MutUntrackedOrigin]:
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self.lock.unsafe_ptr()))

    def _table(self) -> MutPointer[_ForestIOIdle, MutUntrackedOrigin]:
        return MutPointer[_ForestIOIdle, MutUntrackedOrigin](unsafe_from_address=Int(self.cell.unsafe_ptr()))

    def take(self) raises -> ArcPointer[ForestIOWorkspace]:
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            if len(table[].idle) > 0:
                return table[].idle.pop()
        finally:
            shared_slot_unlock(word)
        return ArcPointer[ForestIOWorkspace](ForestIOWorkspace())

    def give(self, io: ArcPointer[ForestIOWorkspace]) raises:
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            table[].idle.append(io.copy())
        finally:
            shared_slot_unlock(word)

    def unstage(self) raises:
        """Drop the staged mark of every idle workspace. One held by a
        running call drops its own mark when its rows differ."""
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            for i in range(len(table[].idle)):  # driver-loop: over the idle workspaces (at most one per concurrent call)
                table[].idle[i][].unstage()
        finally:
            shared_slot_unlock(word)

    def drop(self) raises:
        """Free every idle workspace (the registry's last snapshot left).
        The buffers are destroyed after the lock word is released."""
        var gone = List[ArcPointer[ForestIOWorkspace]]()
        var table = self._table()
        var word = self._word()
        shared_slot_lock(word)
        try:
            while len(table[].idle) > 0:  # driver-loop: over the idle workspaces
                gone.append(table[].idle.pop())
        finally:
            shared_slot_unlock(word)
        _ = len(gone)


# V2 (lane fx-gil): the slot holds a pool, not one workspace. V3 (lane
# gd-dart-threads): the pool's idle list behind its pointer.
comptime RF_IO = SharedSlot[ForestIOPool, ("MojolearnRFResidentIOIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnRFResidentIOFastV3"), 3]
comptime ET_IO = SharedSlot[ForestIOPool, ("MojolearnETResidentIOIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnETResidentIOFastV3"), 3]
comptime RF_CTX_SLOT = (
    "MojolearnRFResidentContextIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else
    "MojolearnRFResidentContextFastV3")
comptime ET_CTX_SLOT = (
    "MojolearnETResidentContextIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else
    "MojolearnETResidentContextFastV3")


def _registry_ctx[RF_INPUT: Bool]() raises -> DeviceContext:
    """The context every shared snapshot of the registry runs on (`resident_prepare` hands it)."""
    comptime if RF_INPUT:
        return process_ctx[RF_CTX_SLOT]()
    else:
        return process_ctx[ET_CTX_SLOT]()



struct ResidentForest(Movable):
    var pool: Optional[PooledForest]
    var ctx: Optional[DeviceContext]
    var offsets: Optional[DeviceBuffer[DType.int32]]
    var columns: Optional[DeviceBuffer[DType.int32]]
    var thresholds: Optional[DeviceBuffer[DType.float32]]
    var left: Optional[DeviceBuffer[DType.int32]]
    var leaves: Optional[DeviceBuffer[DType.float32]]
    var input_workspace: Optional[DeviceBuffer[DType.float32]]
    var output_workspace: Optional[DeviceBuffer[DType.float32]]
    var label_workspace: Optional[DeviceBuffer[DType.int32]]
    #: Lane flag-trees-infer-iforest (2026-11-15): the two-word finite status
    #: (word 0 the input, word 1 the output) and its pinned host word pair,
    #: held from the first predict. `_predict_into_buffers` created both on
    #: every call (25bb542958, 199f170c73): one device and one PINNED host
    #: allocation per predict, and the pinned free at the end of each call.
    var status_dev: Optional[DeviceBuffer[DType.int32]]
    var status_host: Optional[HostBuffer[DType.int32]]
    var workspace_rows: Int
    var features: Int
    var outputs: Int
    var trees: Int
    #: True launches the strict increasing-tree kernel (the sequential
    #: route's arithmetic); False the 32-grove graph. Chosen per snapshot so
    #: an IDENTICAL `parallel_groves` model keeps the grove fold it was
    #: recorded with (and that the CPU host groves engine reproduces) while
    #: IDENTICAL `auto` keeps the sequential bits on a resident snapshot.
    var ordered: Bool
    #: True: `ctx` is the registry's process context and the I/O workspace
    #: is one taken from the registry's `ForestIOPool` for the call.
    var shared: Bool
    #: The busy mark of the paths that still write this snapshot's own
    #: per-call state (the device pool of several GPUs, the snapshot's own
    #: workspace and status pair): one call at a time; a second call of the
    #: SAME snapshot from another thread waits its turn (it is never
    #: refused); a holder never changes its GIL state while it holds the
    #: mark. The shared path (one device, the product's
    #: route) writes nothing of the snapshot and does not take it.
    var busy: List[Int64]
    #: (lane w1101b) A MISSING SNAPSHOT: the model was handed with its column words carrying each split node's missing
    #: side (ensemble/forest_inference.mojo `reached_leaf`'s note; the forest member makes one for a state's first
    #: prediction whose rows hold a NaN). Its rows may hold a NaN (an infinity is refused, the input test's other
    #: kernel) and every traversal it launches is the kernel's MISSING instantiation. False for every other snapshot,
    #: whose calls test this word once a launch and run what they ran.
    var missing: Bool

    def __init__(out self, offsets: List[Int32], columns: List[Int32],
        thresholds: List[Float32], left: List[Int32], leaves: List[Float32],
        features: Int, outputs: Int, ordered: Bool = FOREST_ORDERED_RESIDENT,
        shared_ctx: Optional[DeviceContext] = None, missing: Bool = False) raises:
        var empty = List[Float32]()
        self.shared = False
        self.missing = missing
        self.busy = List[Int64](length=1, fill=Int64(0))
        # constant-time shape checks here; the per-node checks run on the
        # device with the upload (`forest_pack_device` / `forest_validate_device`)
        _forest_shape_checks(offsets, columns, thresholds, left, leaves, empty, 0, features, outputs)
        self.pool = Optional[PooledForest]()
        self.input_workspace = Optional[DeviceBuffer[DType.float32]]()
        self.output_workspace = Optional[DeviceBuffer[DType.float32]]()
        self.label_workspace = Optional[DeviceBuffer[DType.int32]]()
        self.status_dev = Optional[DeviceBuffer[DType.int32]]()
        self.status_host = Optional[HostBuffer[DType.int32]]()
        self.workspace_rows = 0
        self.features = features
        self.outputs = outputs
        self.trees = len(offsets) - 1
        self.ordered = ordered
        self.ctx = Optional[DeviceContext]()
        self.offsets = Optional[DeviceBuffer[DType.int32]]()
        self.columns = Optional[DeviceBuffer[DType.int32]]()
        self.thresholds = Optional[DeviceBuffer[DType.float32]]()
        self.left = Optional[DeviceBuffer[DType.int32]]()
        self.leaves = Optional[DeviceBuffer[DType.float32]]()
        var device_count = forest_device_count()
        if len(columns) > 2147483647 // 4:
            raise Error("packed forest node word count exceeds Int32")
        # A sharded pool combines per-device tree partitions and therefore
        # cannot express one global increasing-tree fold.  The experimental
        # ordered arm stays on one device so its arithmetic graph is exact.
        if device_count > 1 and not ordered:
            # the whole model is validated on owner 0's device before it is
            # partitioned by grove there (`PooledForest`, lane cpu4-misc)
            self.pool = PooledForest(offsets, columns, thresholds, left, leaves,
                features, outputs, device_count, missing)
            return
        # DEVIATION BLOCK FOREST-PACKED-1 (experimental, no speed claim):
        # nvForest cef3a50d detail/node.hpp:81-175 packs node fields; builder
        # detail/decision_forest_builder.hpp:135-149 stores only leaf vectors.
        # Keep our sibling node order/local child IDs and raw <= policy;
        # do not adopt depth-first offsets or converted thresholds here.
        # Archive arrays are unchanged. Packing runs once per resident snapshot.
        # Packing runs once per resident snapshot, on the device
        # (`forest_pack_device`, lane cpu3-core: no host loop over nodes).
        if shared_ctx:
            self.ctx = shared_ctx.value().copy()
            self.shared = True
        else:
            self.ctx = DeviceContext()
        try:
            self.offsets = self.ctx.value().enqueue_create_buffer[DType.int32](len(offsets))
            self.ctx.value().enqueue_copy(dst_buf=self.offsets.value(), src_ptr=offsets.unsafe_ptr())
            forest_pack_device(
                self.ctx.value(), offsets, columns, thresholds, left, leaves,
                features, outputs, self.columns, self.leaves, missing,
            )
            # Unused ABI operands; avoid retaining original SoA buffers.
            self.thresholds = self.ctx.value().enqueue_create_buffer[DType.float32](1)
            self.left = self.ctx.value().enqueue_create_buffer[DType.int32](1)
            self.ctx.value().synchronize()
            _ = len(offsets)
            _ = len(columns)
            _ = len(thresholds)
            _ = len(left)
            _ = len(leaves)
        except e:
            self.close()
            raise e

    def __deinit__(deinit self):
        # Predict/prepare are synchronous; destroy GPU operands before context
        # even when an upload/allocation exception bypasses explicit release.
        _ = self.pool^
        _ = self.status_host^
        _ = self.status_dev^
        _ = self.output_workspace^
        _ = self.label_workspace^
        _ = self.input_workspace^
        _ = self.leaves^
        _ = self.left^
        _ = self.thresholds^
        _ = self.columns^
        _ = self.offsets^
        # DEVIATION 2520's drain (see `close` below): the frees the releases
        # above enqueued must complete before the context is destroyed.
        if self.ctx:
            try:
                self.ctx.value().synchronize()
            except:
                pass
        _ = self.ctx^

    def close(mut self) raises:
        self.pool = None
        if self.ctx:
            self.ctx.value().synchronize()
        self.status_host = None
        self.status_dev = None
        self.output_workspace = None
        self.label_workspace = None
        self.input_workspace = None
        self.workspace_rows = 0
        self.leaves = None
        self.left = None
        self.thresholds = None
        self.columns = None
        self.offsets = None
        # DEVIATION 3010: the drain of DEVIATION 2520, which
        # `bindings/_mojolearn_byte_lm.mojo` has carried since 2026-09-11,
        # applied to the resident forest. The `synchronize()` above drains
        # the last PREDICTION; the ten releases between it and here enqueue
        # the snapshot's and the workspace pair's buffer FREES on the same
        # stream, and destroying the context with those frees in flight left
        # the MAX runtime allocator's lock held on an RTX 4090 (sm_89). The
        # next `DeviceContext()` in the process then blocked forever inside
        # its first `enqueue_create_buffer`, which is
        # `ResidentForest.__init__` for the second model: release then
        # prepare hung, two live snapshots did not. Host-side drain only; no
        # kernel, no arithmetic, no output bit.
        if self.ctx:
            self.ctx.value().synchronize()
        self.ctx = None

    def predict[RF_INPUT: Bool](mut self, x: List[Float32], rows: Int,
        features: Int, outputs: Int) raises -> List[Float32]:
        if features != self.features or outputs != self.outputs:
            raise Error("resident forest dimensions differ from prepared snapshot")
        if rows < 0 or rows > 2147483647 // features or rows > 2147483647 // outputs:
            raise Error("resident forest prediction dimensions exceed Int32")
        if len(x) != rows * features:
            raise Error("resident forest input shape mismatch")
        if rows == 0:
            return List[Float32]()
        if self.pool:
            var result = List[Float32](length=rows * outputs, fill=Float32(0.0))
            var word = self._enter()
            try:
                self.pool.value().predict_into[RF_INPUT](
                    rebind[MutPointer[Float32, MutAnyOrigin]](x.unsafe_ptr()),
                    result.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), rows)
            finally:
                shared_slot_unlock(word)
            _ = len(x)
            return result^
        var dx = self.ctx.value().enqueue_create_buffer[DType.float32](len(x))
        var dout = self.ctx.value().enqueue_create_buffer[DType.float32](rows * outputs)
        var out_ok = True
        # the answer lands straight in the result list (no host copy loop)
        var result = List[Float32](length=rows * outputs, fill=Float32(0.0))
        try:
            self.ctx.value().enqueue_copy(dst_buf=dx, src_ptr=x.unsafe_ptr())
            if not device_all_finite(self.ctx.value(), dx, rows * features, self.missing):
                raise Error("resident forest requires finite Float32 values")
            if self.ordered:
                launch_forest_inference[RF_INPUT, False, FOREST_PACKED_NODES](
                    self.ctx.value(), self.offsets.value(), self.columns.value(),
                    self.thresholds.value(), self.left.value(), self.leaves.value(),
                    dx, dout, rows, features, outputs, self.trees, self.missing,
                )
            else:
                launch_forest_inference[RF_INPUT, True, FOREST_PACKED_NODES](
                    self.ctx.value(), self.offsets.value(), self.columns.value(),
                    self.thresholds.value(), self.left.value(), self.leaves.value(),
                    dx, dout, rows, features, outputs, self.trees, self.missing,
                )
            out_ok = device_all_finite(self.ctx.value(), dout, rows * outputs)
            self.ctx.value().enqueue_copy(dst_ptr=result.unsafe_ptr(), src_buf=dout)
            self.ctx.value().synchronize()
        except e:
            # A launch may already reference the temporary buffers or X.
            self.ctx.value().synchronize()
            raise e
        if not out_ok:
            raise Error("resident forest requires finite Float32 values")
        _ = len(x)
        _ = dx^
        _ = dout^
        return result^

    def predict_into[RF_INPUT: Bool](mut self,
        x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Float32, MutAnyOrigin],
        rows: Int, features: Int, outputs: Int,
        reuse_io: Bool = False) raises:
        """Borrowed synchronous I/O; the caller retains its buffers until return.

        nvForest26.08 forest_model.hpp:284-308 wraps borrowed I/O pointers.
        Here host input still uploads, but no intermediate host Lists are made.
        Output may be written before a nonfinite-input or nonfinite-result
        error is raised: both tests read back with the output under one
        synchronize (`_predict_into_buffers`).
        """
        if features != self.features or outputs != self.outputs:
            raise Error("resident forest dimensions differ from prepared snapshot")
        if rows < 0 or rows > 2147483647 // features or rows > 2147483647 // outputs:
            raise Error("resident forest prediction dimensions exceed Int32")
        if rows == 0:
            return
        if self.pool and Int(x) < 0:
            # a hand-off slot on several devices (lane w830): its rows on the registry's context, then each owner's
            # slice device to device
            var ctx = _registry_ctx[RF_INPUT]()
            var handed = ctx.enqueue_create_buffer[DType.float32](rows * features)
            fold_x_fill(ctx, handed, Int(x), rows * features)
            self.predict_rows_into[RF_INPUT](ctx, handed, output, rows, features, outputs)
            _ = handed^  # read by the synchronous prediction above
            return
        if reuse_io and self.shared and not self.pool:
            # Nothing of the snapshot is written here: the workspace and the
            # status pair are the call's own (taken from the pool), so two
            # predictions of one snapshot may run at once.
            var slot = RF_IO.get_or_create_ptr()
            comptime if not RF_INPUT:
                slot = ET_IO.get_or_create_ptr()
            var io = slot[].take()
            try:
                io[].ensure_status(self.ctx.value())
                io[].prepare(self.ctx.value(), rows * features, rows * outputs)
                var uploaded = io[].is_staged(Int(x), rows * features)
                if not uploaded:
                    # Other rows overwrite the input buffer: nothing stays staged.
                    io[].unstage()
                _predict_into_buffers[RF_INPUT](self.ctx.value(), self.offsets.value(),
                    self.columns.value(), self.thresholds.value(), self.left.value(),
                    self.leaves.value(), x, output, rows, features, outputs, self.trees,
                    io[].input.value(), io[].output.value(), x, False,
                    self.ordered, uploaded, io[].status_dev.value(), io[].status_host.value(),
                    missing=self.missing)
            finally:
                slot[].give(io)
            return
        var word = self._enter()
        try:
            self._predict_into_own[RF_INPUT](x, output, rows, features, outputs, reuse_io)
        finally:
            shared_slot_unlock(word)

    def predict_rows_into[RF_INPUT: Bool](mut self, src_ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32],
        output: MutPointer[Float32, MutAnyOrigin], rows: Int, features: Int, outputs: Int) raises:
        """`predict_into` on `rows` ROW-major rows already on the device in
        `dx` on `src_ctx` (lane vdf-scope-trees2a: the rows an image's device
        store took on its context, which is this snapshot's): no upload; the
        same input scan, traversal, output scan and one read of the output.
        The caller keeps `dx` alive until return. The call's own workspace
        (the pool), as `predict_into`'s shared path: nothing of the snapshot
        is written. A snapshot on several devices (lane vdf-scope-trees3):
        each owner takes its rows device to device
        (`PooledForest.predict_rows_into`), no host read of the rows."""
        if features != self.features or outputs != self.outputs:
            raise Error("resident forest dimensions differ from prepared snapshot")
        if rows < 0 or rows > 2147483647 // features or rows > 2147483647 // outputs:
            raise Error("resident forest prediction dimensions exceed Int32")
        if rows == 0:
            return
        if self.pool:
            # THE DEVICE HAND-OFF's dst on several devices (lane w1027, audit w1027a; `_predict_into_buffers` for one
            # device): the owners' finished outputs are joined on the first owner's device, and cross from there to
            # the slot's device (`PooledForest.predict_rows_onto`): none visits the host (was: read back into host words and uploaded
            # once). One compare for a pooled prediction into host words, which runs the statements it ran
            var pooled = self._enter()
            try:
                var view = dx.create_sub_buffer[DType.float32](0, rows * features)
                if Int(output) < 0:
                    var reg = _registry_ctx[RF_INPUT]()
                    var joined = reg.enqueue_create_buffer[DType.float32](rows * outputs)
                    self.pool.value().predict_rows_onto[RF_INPUT](src_ctx, view^, output, reg, joined, rows)
                    fold_x_store_into(reg, Int(output), joined, rows * outputs)  # (waits: the slot holds the words)
                    _ = joined^
                else:
                    self.pool.value().predict_rows_into[RF_INPUT](src_ctx, view^, output, rows)
            finally:
                shared_slot_unlock(pooled)
            return
        if not self.shared:
            # Unreachable through the registry (`resident_prepare` always hands its process context).
            raise Error("resident forest: device rows need the registry's shared context")
        var slot = RF_IO.get_or_create_ptr()
        comptime if not RF_INPUT:
            slot = ET_IO.get_or_create_ptr()
        var io = slot[].take()
        try:
            io[].ensure_status(self.ctx.value())
            io[].prepare_output(self.ctx.value(), rows * outputs)
            _predict_into_buffers[RF_INPUT](self.ctx.value(), self.offsets.value(),
                self.columns.value(), self.thresholds.value(), self.left.value(),
                self.leaves.value(), output, output, rows, features, outputs, self.trees,
                dx, io[].output.value(), output, False,
                self.ordered, False, io[].status_dev.value(), io[].status_host.value(),
                device_input=True, missing=self.missing)
        finally:
            slot[].give(io)

    def labels_rows_into[RF_INPUT: Bool](mut self, src_ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32],
        output: MutPointer[Int32, MutAnyOrigin], rows: Int, features: Int, outputs: Int,
        score: Bool = False, groups: Int = 1) raises -> Int:
        """`predict_labels` on rows already on the device in `dx` (as
        `predict_rows_into`, the device pool included): the int32 codes, one
        read back; rows written. `score` (lane vdf-scope-trees3): `output`
        holds the rows' int32 true codes, read on the device against the
        codes; the matching row count (one word read back). `groups` (lane
        trees-multi2): a multi-output classifier's outputs, each a block of
        `outputs // groups` vote columns: one code per output (rows x groups),
        and the score counts a row when every output agrees."""
        if features != self.features or outputs != self.outputs or _labels_groups_bad(outputs, groups):
            raise Error("resident forest dimensions differ from prepared snapshot")
        if rows < 0 or rows > 2147483647 // features or rows > 2147483647 // outputs:
            raise Error("resident forest prediction dimensions exceed Int32")
        if rows == 0:
            return 0
        if self.pool:
            var pooled = self._enter()
            var answer = rows
            try:
                var view = dx.create_sub_buffer[DType.float32](0, rows * features)
                answer = self.pool.value().predict_labels_rows_into[RF_INPUT](src_ctx, view^, output, rows, score,
                                                                              groups)
            finally:
                shared_slot_unlock(pooled)
            return answer
        if not self.shared:
            # Unreachable through the registry (`resident_prepare` always hands its process context).
            raise Error("resident forest: device rows need the registry's shared context")
        var slot = RF_IO.get_or_create_ptr()
        comptime if not RF_INPUT:
            slot = ET_IO.get_or_create_ptr()
        var io = slot[].take()
        var hits = List[Int](length=1, fill=rows)
        try:
            io[].prepare_output(self.ctx.value(), rows * outputs)
            io[].prepare_label(self.ctx.value(), rows * groups)
            var unused = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(output))
            try:
                self._labels_on[RF_INPUT](dx, io[].output.value(), io[].label.value(), unused, output,
                                          rows, features, outputs, False, device_input=True,
                                          hits_out=Int(hits.unsafe_ptr()) if score else 0, groups=groups)
            except e:
                self.ctx.value().synchronize()
                raise e
        finally:
            slot[].give(io)
        return hits[0]

    def _enter(mut self) raises -> MutPointer[Int64, MutUntrackedOrigin]:
        """Take this snapshot's busy mark for a call that writes its own
        per-call state; the caller releases the returned word."""
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](self.busy.unsafe_ptr())
        # A second call of the SAME snapshot from another thread WAITS for
        # the first (round 4: two threads predicting one fitted forest both
        # work); different snapshots never wait for each other.
        shared_slot_wait_lock(word)
        return word

    def _predict_into_own[RF_INPUT: Bool](mut self,
        x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Float32, MutAnyOrigin],
        rows: Int, features: Int, outputs: Int, reuse_io: Bool) raises:
        """`predict_into` on the snapshot's own state (several devices, or a
        snapshot outside a registry); the caller holds the busy mark."""
        if self.pool:
            if Int(output) < 0:
                # THE DEVICE HAND-OFF's dst on several devices (lane w1027, audit w1027a): the finished outputs cross
                # from the first owner's device to the slot's (`predict_rows_into`'s form over a host X); one compare
                # for a pooled prediction otherwise
                var reg = _registry_ctx[RF_INPUT]()
                var joined = reg.enqueue_create_buffer[DType.float32](rows * outputs)
                self.pool.value().predict_onto[RF_INPUT](x, reg, joined, rows)
                fold_x_store_into(reg, Int(output), joined, rows * outputs)  # (waits: the slot holds the words)
                _ = joined^
                return
            self.pool.value().predict_into[RF_INPUT](x, output, rows)
            return
        self._ensure_status()
        if reuse_io:
            self.prepare_workspace(rows)
            _predict_into_buffers[RF_INPUT](self.ctx.value(), self.offsets.value(),
                self.columns.value(), self.thresholds.value(), self.left.value(),
                self.leaves.value(), x, output, rows, features, outputs, self.trees,
                self.input_workspace.value(), self.output_workspace.value(), x, False,
                self.ordered, False, self.status_dev.value(), self.status_host.value(), missing=self.missing)
        else:
            var dx = self.ctx.value().enqueue_create_buffer[DType.float32](rows * features)
            var dout = self.ctx.value().enqueue_create_buffer[DType.float32](rows * outputs)
            _predict_into_buffers[RF_INPUT](self.ctx.value(), self.offsets.value(),
                self.columns.value(), self.thresholds.value(), self.left.value(),
                self.leaves.value(), x, output, rows, features, outputs, self.trees, dx, dout, x, False,
                self.ordered, False, self.status_dev.value(), self.status_host.value(), missing=self.missing)
            _ = dx^
            _ = dout^

    def _ensure_status(mut self) raises:
        """The held two-word finite status pair (`status_dev`,
        `status_host`), created at the first predict of this snapshot; every
        later call reuses it (`_predict_into_buffers` fills word 0 and 1
        before it reads them back)."""
        if self.status_dev and self.status_host:
            return
        self.status_dev = self.ctx.value().enqueue_create_buffer[DType.int32](2)
        self.status_host = self.ctx.value().enqueue_create_host_buffer[DType.int32](2)

    def prepare_workspace(mut self, rows: Int) raises:
        # DEVIATION BLOCK FOREST-IO-REUSE-1:
        # nvForest cef3a50d forest_model.hpp:284-308 borrows caller-owned GPU
        # buffers; our host-buffer boundary requires host/device copies. Retain one
        # exact-size pair, avoiding two device allocations on equal-size calls.
        # No high-water cache: resizing releases the previous pair. Public
        # parallel_groves selects reuse after the September 10 large-data gate:
        # CUDA IDENTICAL RF/HIGGS throughput 21.485 -> 21.094 ms/call;
        # ET/HIGGS single calls 25.926 -> 24.510 ms. See forest_io_reuse results.
        # One call at a time per snapshot (the busy mark, `_enter`).
        if self.workspace_rows == rows:
            return
        self.input_workspace = None
        self.output_workspace = None
        self.label_workspace = None
        self.workspace_rows = 0
        try:
            self.input_workspace = self.ctx.value().enqueue_create_buffer[DType.float32](rows * self.features)
            self.output_workspace = self.ctx.value().enqueue_create_buffer[DType.float32](rows * self.outputs)
        except e:
            self.ctx.value().synchronize()
            self.input_workspace = None
            self.output_workspace = None
            self.label_workspace = None
            raise e
        self.workspace_rows = rows

    def _labels_on[RF_INPUT: Bool](mut self, mut dx: DeviceBuffer[DType.float32],
        mut dout: DeviceBuffer[DType.float32], mut dlab: DeviceBuffer[DType.int32],
        x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Int32, MutAnyOrigin],
        rows: Int, features: Int, outputs: Int, uploaded: Bool = False,
        device_input: Bool = False, hits_out: Int = 0, groups: Int = 1) raises:
        """`predict_labels`' device leg on a given workspace. `uploaded`:
        `dx` already holds these rows, scanned finite (the staged input).
        `device_input` (lane vdf-scope-trees2a): `dx` holds the rows (taken
        on the device out of the image's store), not yet scanned: no copy,
        the same finite scan; `x` is not read. `hits_out` (lane
        vdf-scope-trees3; 0: none): `output` holds the rows' int32 true
        codes, compared with the codes on the device (`forest_count_equal`),
        and the matching row count is written at `hits_out` (one Int)
        instead of the codes. `groups` (lane trees-multi2, audit
        trees-multioutput C): a multi-output classifier's vote is `groups`
        blocks of `outputs // groups` columns a row, so the argmax is the same
        kernel over `rows * groups` rows of `outputs // groups` columns (each
        output's first-max class: an output's padding planes hold 0 and its
        real classes share a positive total, so a padding plane never wins),
        `dlab` holds rows x groups codes and the score counts a row when every
        output agrees (`forest_count_equal_groups`). 1 (every single-output
        call): the launch, copy and count are the ones it made before."""
        if not uploaded:
            if not device_input:
                fold_x_fill(self.ctx.value(), dx.create_sub_buffer[DType.float32](0, rows * features), Int(x),
                            rows * features)  # host rows, or a hand-off slot's (lane w830)
            if not device_all_finite(self.ctx.value(), dx, rows * features, self.missing):
                raise Error("resident forest requires finite Float32 values")
        if self.ordered:
            launch_forest_inference[RF_INPUT, False, FOREST_PACKED_NODES](
                self.ctx.value(), self.offsets.value(), self.columns.value(),
                self.thresholds.value(), self.left.value(), self.leaves.value(),
                dx, dout, rows, features, outputs, self.trees, self.missing,
            )
        else:
            launch_forest_inference[RF_INPUT, True, FOREST_PACKED_NODES](
                self.ctx.value(), self.offsets.value(), self.columns.value(),
                self.thresholds.value(), self.left.value(), self.leaves.value(),
                dx, dout, rows, features, outputs, self.trees, self.missing,
            )
        if not device_all_finite(self.ctx.value(), dout, rows * outputs):
            raise Error("resident forest requires finite Float32 values")
        launch_forest_argmax(self.ctx.value(), dout, dlab, rows * groups, outputs // groups)
        if hits_out != 0:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=hits_out)[unsafe_offset=0] = forest_count_equal_groups(
                self.ctx.value(), dlab, Int(output), rows, groups)
            return
        self.ctx.value().enqueue_copy(dst_ptr=output, src_buf=dlab.create_sub_buffer[DType.int32](0, rows * groups))
        self.ctx.value().synchronize()

    def answer_queued[RF_INPUT: Bool](mut self, ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32],
        mut dout: DeviceBuffer[DType.float32], rows: Int) raises:
        """This snapshot's traversal of the rows in `dx` into `dout`, by `_labels_on`'s launch, ENQUEUED with no wait and no
        test (`resident_answers`). Writes nothing of the snapshot."""
        if self.ordered:
            launch_forest_inference[RF_INPUT, False, FOREST_PACKED_NODES](
                ctx, self.offsets.value(), self.columns.value(), self.thresholds.value(), self.left.value(),
                self.leaves.value(), dx, dout, rows, self.features, self.outputs, self.trees, self.missing,
            )
        else:
            launch_forest_inference[RF_INPUT, True, FOREST_PACKED_NODES](
                ctx, self.offsets.value(), self.columns.value(), self.thresholds.value(), self.left.value(),
                self.leaves.value(), dx, dout, rows, self.features, self.outputs, self.trees, self.missing,
            )

    def predict_labels[RF_INPUT: Bool](mut self,
        x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Int32, MutAnyOrigin],
        rows: Int, features: Int, outputs: Int, groups: Int = 1) raises:
        """FAST classifier boundary: keep vote rows on device and return codes.
        `groups` (lane trees-multi2): a multi-output classifier's outputs, one
        code per output (rows x groups int32 at `output`; `_labels_on`)."""
        if features != self.features or outputs != self.outputs or _labels_groups_bad(outputs, groups):
            raise Error("resident forest dimensions differ from prepared snapshot")
        if rows < 0 or rows > 2147483647 // features or rows > 2147483647 // outputs:
            raise Error("resident forest prediction dimensions exceed Int32")
        if self.pool and Int(x) < 0 and rows > 0:
            # a hand-off slot on several devices (lane w830; `predict_into`)
            var ctx = _registry_ctx[RF_INPUT]()
            var handed = ctx.enqueue_create_buffer[DType.float32](rows * features)
            fold_x_fill(ctx, handed, Int(x), rows * features)
            _ = self.labels_rows_into[RF_INPUT](ctx, handed, output, rows, features, outputs, False, groups)
            _ = handed^  # read by the synchronous prediction above
            return
        if self.pool:
            var pooled = self._enter()
            try:
                self.pool.value().predict_labels_into[RF_INPUT](x, output, rows, groups)
            finally:
                shared_slot_unlock(pooled)
            return
        if rows == 0:
            return
        if self.shared:
            # The call's own workspace (see `predict_into`); `_labels_on`
            # reads the snapshot and writes only what it is handed.
            var slot = RF_IO.get_or_create_ptr()
            comptime if not RF_INPUT:
                slot = ET_IO.get_or_create_ptr()
            var io = slot[].take()
            try:
                io[].prepare(self.ctx.value(), rows * features, rows * outputs)
                io[].prepare_label(self.ctx.value(), rows * groups)
                var uploaded = io[].is_staged(Int(x), rows * features)
                if not uploaded:
                    # Other rows overwrite the input buffer: nothing stays staged.
                    io[].unstage()
                try:
                    self._labels_on[RF_INPUT](io[].input.value(), io[].output.value(),
                                              io[].label.value(), x, output, rows, features, outputs, uploaded,
                                              groups=groups)
                except e:
                    self.ctx.value().synchronize()
                    raise e
            finally:
                slot[].give(io)
        else:
            var word = self._enter()
            try:
                self._labels_own[RF_INPUT](x, output, rows, features, outputs, groups)
            finally:
                shared_slot_unlock(word)

    def _labels_own[RF_INPUT: Bool](mut self,
        x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Int32, MutAnyOrigin],
        rows: Int, features: Int, outputs: Int, groups: Int = 1) raises:
        """`predict_labels` on the snapshot's own workspace; the caller
        holds the busy mark. `groups` > 1 (lane trees-multi2: a multi-output
        classifier) takes a label buffer of rows x groups for this call (the
        kept `label_workspace` is sized rows: it serves the one-output calls
        unchanged)."""
        self.prepare_workspace(rows)
        if groups > 1:
            var wide_lab = self.ctx.value().enqueue_create_buffer[DType.int32](rows * groups)
            var gx = self.input_workspace.take()
            var gout = self.output_workspace.take()
            try:
                self._labels_on[RF_INPUT](gx, gout, wide_lab, x, output, rows, features, outputs, groups=groups)
            except e:
                self.ctx.value().synchronize()
                self.input_workspace = gx^
                self.output_workspace = gout^
                _ = wide_lab^
                raise e
            self.input_workspace = gx^
            self.output_workspace = gout^
            _ = wide_lab^  # past the synchronous copy in `_labels_on`
            return
        if not self.label_workspace:
            self.label_workspace = self.ctx.value().enqueue_create_buffer[DType.int32](rows)
        # Move the three workspaces out while the model borrows its other
        # buffers. Restore ownership after the synchronous operation on both
        # paths; no second mutable borrow through self reaches _labels_on.
        var dx = self.input_workspace.take()
        var dout = self.output_workspace.take()
        var dlab = self.label_workspace.take()
        try:
            self._labels_on[RF_INPUT](dx, dout, dlab, x, output, rows, features, outputs)
        except e:
            self.ctx.value().synchronize()
            self.input_workspace = dx^
            self.output_workspace = dout^
            self.label_workspace = dlab^
            raise e
        self.input_workspace = dx^
        self.output_workspace = dout^
        self.label_workspace = dlab^


def _predict_into_buffers[RF_INPUT: Bool](ctx: DeviceContext,
    mut offsets: DeviceBuffer[DType.int32], mut columns: DeviceBuffer[DType.int32],
    mut thresholds: DeviceBuffer[DType.float32], mut left: DeviceBuffer[DType.int32],
    mut leaves: DeviceBuffer[DType.float32],
    x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Float32, MutAnyOrigin],
    rows: Int, features: Int, outputs: Int, trees: Int,
    mut dx: DeviceBuffer[DType.float32], mut dout: DeviceBuffer[DType.float32],
    stage: MutPointer[Float32, MutAnyOrigin], staged: Bool, ordered: Bool,
    uploaded: Bool, mut dstat: DeviceBuffer[DType.int32], mut hstat: HostBuffer[DType.int32],
    device_input: Bool = False, missing: Bool = False) raises:
    """`stage` is the pinned host stage the upload reads when `staged`
    (DEVIATION 2962), else `x` itself; the input scan is the same predicate
    either way. `uploaded`: `dx` already holds these rows, scanned finite
    (the registry's staged input, `ForestIOWorkspace.stage_input`).
    `device_input` (lane vdf-scope-trees2a): `dx` holds the rows, taken on
    the device out of the image's store, not yet scanned: no upload, the
    same input scan; `x` is not read. `missing` (lane w1101b; `ResidentForest.missing`, two compares a call): the
    input's status word is set by an infinity alone (ensemble/forest_inference.mojo `enqueue_infinite_flag`: a NaN is
    a missing value) and the traversal is the kernels' MISSING instantiation."""
    var t0 = 0
    var t1 = 0
    var t2 = 0
    var t3 = 0
    var t4 = 0
    comptime if FOREST_PROFILE:
        t0 = Int(perf_counter_ns())
    # the input goes up as it is and is scanned where it lands (the host
    # scan and the staging copy are gone; `stage` is unused)
    _ = staged
    _ = stage
    comptime if FOREST_PROFILE:
        t1 = Int(perf_counter_ns())
    # The input's finite test (lane a7c): the status word of the words just
    # uploaded (core/admitted_finite_status.mojo), copied back with the
    # output under the one synchronize below; the separate scan with its
    # own drain (`device_all_finite`) is gone. The public doors defer their
    # host scan of a borrowed X to this test (trees_public_forest
    # `_public_deferred`). Numerics: none (a predicate on bits).
    var scan_input = not uploaded
    # Lane forests-regression (2026-11-14): word 0 is the input's status,
    # word 1 the output's. The output test was `device_all_finite(ctx, dout,
    # ...)` after the synchronize below: its own flag buffer, pinned host
    # word, launch and a SECOND synchronize per predict. It is now the same
    # predicate (`|bits| >= 0x7F800000`, the exponent of all ones that
    # `forest_nonfinite_kernel` tested) enqueued after the traversal and
    # copied back with the output under the one synchronize. Numerics: none.
    # Lane flag-trees-infer-iforest: `dstat` / `hstat` are the snapshot's
    # held pair (`ResidentForest.status_dev` / `status_host`); this function
    # created both on every call (a device and a pinned host allocation, and
    # the pinned free, per predict). The fill below resets both words each
    # call, as the fresh pair's fill did. Numerics: none.
    try:
        dstat.enqueue_fill(Int32(0))
        if not uploaded and not device_input:
            # THE DEVICE HAND-OFF (lane w830): a negative X word is a slot of the hand-off store, copied device to
            # device; a host address is uploaded as before (core/fold_x_device.mojo)
            fold_x_fill(ctx, dx.create_sub_buffer[DType.float32](0, rows * features), Int(x), rows * features)
        if scan_input:
            if missing:
                enqueue_infinite_flag(ctx, dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), rows * features,
                                      dstat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
            else:
                enqueue_finite_status(ctx, dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), rows * features,
                                      dstat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 0)
        comptime if FOREST_PROFILE:
            ctx.synchronize()
            t2 = Int(perf_counter_ns())
        if ordered:
            launch_forest_inference[RF_INPUT, False, FOREST_PACKED_NODES](ctx, offsets, columns,
                thresholds, left, leaves, dx, dout, rows, features, outputs, trees, missing)
        else:
            launch_forest_inference[RF_INPUT, True, FOREST_PACKED_NODES](ctx, offsets, columns,
                thresholds, left, leaves, dx, dout, rows, features, outputs, trees, missing)
        comptime if FOREST_PROFILE:
            ctx.synchronize()
            t3 = Int(perf_counter_ns())
        enqueue_finite_status(ctx, dout.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), rows * outputs,
                              dstat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1)
        if Int(output) < 0:
            # THE DEVICE HAND-OFF's dst (lane w1027; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): a negative output
            # word is a slot of the hand-off store (core/fold_x_device.mojo, as `x` above): the votes go there device
            # to device and none comes home (the copy waits; the status pair is read under the synchronize below, as
            # before). One compare for a prediction into host words, which runs the statements it ran
            fold_x_store_into(ctx, Int(output), dout, rows * outputs)
        else:
            ctx.enqueue_copy(dst_ptr=output, src_buf=dout.create_sub_buffer[DType.float32](0, rows*outputs))
        ctx.enqueue_copy(dst_ptr=hstat.unsafe_ptr(), src_buf=dstat)
        ctx.synchronize()
        if scan_input and hstat.unsafe_ptr().unsafe_load(0) != 0:
            raise Error("resident forest requires finite Float32 values")
        if hstat.unsafe_ptr().unsafe_load(1) != 0:
            raise Error("resident forest requires finite Float32 values")
    except e:
        ctx.synchronize()
        raise e
    comptime if FOREST_PROFILE:
        t4 = Int(perf_counter_ns())
    comptime if FOREST_PROFILE:
        var t5 = Int(perf_counter_ns())
        print("FOREST_PROFILE rows", rows, "features", features, "outputs", outputs,
              "staged", staged, "input_scan_ns", t1 - t0, "upload_ns", t2 - t1,
              "kernel_ns", t3 - t2, "readback_ns", t4 - t3, "output_scan_ns", t5 - t4)



struct ForestRegistry(Defaultable, Movable):
    """The live snapshots of one family. `lock` guards `entries` and
    `next_id` for one dictionary step (insert, lookup, pop); a call holds
    its snapshot by a copy of the `ArcPointer`, so a release on another
    thread retires the handle at once and the snapshot's buffers go when
    the last running call returns. No launch, upload or allocation of a
    device buffer happens under the lock."""
    var lock: List[Int64]
    var entries: Dict[Int, ArcPointer[ResidentForest]]
    var next_id: Int

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.entries = Dict[Int, ArcPointer[ResidentForest]]()
        self.next_id = 1


# One registry per RF_INPUT specialization avoids RF/ET policy confusion.
# V2 (lane fx-gil): the lock word and the shared-ownership entries.
# V4 / 4 (lane w1101b): the held snapshot and its grove owners gained `missing` (`ResidentForest`, `ForestGroveOwner`).
comptime RF_REGISTRY = SharedSlot[ForestRegistry, ("MojolearnRFResidentForestIdenticalV4" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnRFResidentForestFastV4"), 4]  # V3: the pooled forest re-keys its context per caller device (lane driver-ctx2)
comptime ET_REGISTRY = SharedSlot[ForestRegistry, ("MojolearnETResidentForestIdenticalV4" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnETResidentForestFastV4"), 4]  # V3: the pooled forest re-keys its context per caller device (lane driver-ctx2)


def _resident_lease[RF_INPUT: Bool](handle: Int) raises -> ArcPointer[ResidentForest]:
    """The snapshot of `handle`, held for the caller's call (one lookup
    under the registry's lock word; the prediction runs with no lock)."""
    var state = RF_REGISTRY.get_or_create_ptr()
    comptime if not RF_INPUT:
        state = ET_REGISTRY.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_lock(word)
    try:
        if handle not in state[].entries:
            raise Error("unknown or released resident forest handle")
        return state[].entries[handle].copy()
    finally:
        shared_slot_unlock(word)


def resident_prepare[RF_INPUT: Bool](offsets: List[Int32], columns: List[Int32],
    thresholds: List[Float32], left: List[Int32], leaves: List[Float32],
    features: Int, outputs: Int, ordered: Bool = FOREST_ORDERED_RESIDENT, missing: Bool = False) raises -> Int:
    var state = RF_REGISTRY.get_or_create_ptr()
    comptime if not RF_INPUT:
        state = ET_REGISTRY.get_or_create_ptr()
    var shared = Optional[DeviceContext]()
    comptime if RF_INPUT:
        shared = process_ctx[RF_CTX_SLOT]()
    else:
        shared = process_ctx[ET_CTX_SLOT]()
    # The upload and the device checks run before the lock word is taken.
    var model = ArcPointer[ResidentForest](
        ResidentForest(offsets, columns, thresholds, left, leaves, features, outputs, ordered, shared, missing))
    var handle = 0
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_lock(word)
    try:
        if state[].next_id != 9223372036854775807:
            handle = state[].next_id
            state[].next_id += 1
            state[].entries[handle] = model.copy()
    finally:
        shared_slot_unlock(word)
    if handle == 0:
        model[].close()
        raise Error("resident forest handle space exhausted")
    return handle


def resident_predict[RF_INPUT: Bool](handle: Int, x: List[Float32], rows: Int,
    features: Int, outputs: Int) raises -> List[Float32]:
    var lease = _resident_lease[RF_INPUT](handle)
    return lease[].predict[RF_INPUT](x, rows, features, outputs)


def resident_release[RF_INPUT: Bool](handle: Int) raises:
    var state = RF_REGISTRY.get_or_create_ptr()
    comptime if not RF_INPUT:
        state = ET_REGISTRY.get_or_create_ptr()
    var retired = Optional[ArcPointer[ResidentForest]]()
    var last = False
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_lock(word)
    try:
        if handle not in state[].entries:
            raise Error("unknown or released resident forest handle")
        retired = state[].entries.pop(handle)
        last = len(state[].entries) == 0
    finally:
        shared_slot_unlock(word)
    # The snapshot's buffers go here, or when the last call that still holds
    # it returns (`ResidentForest.__deinit__`: operands, drain, context: the
    # order `close` keeps). Lane fx-gil: `close()` ran here under the GIL;
    # it cannot while another thread may be predicting on the snapshot.
    _ = retired^
    if last:
        # the registry's last snapshot: the idle workspaces go with it
        var io = RF_IO.get_or_create_ptr()
        comptime if not RF_INPUT:
            io = ET_IO.get_or_create_ptr()
        io[].drop()


def resident_predict_into[RF_INPUT: Bool](handle: Int,
    x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Float32, MutAnyOrigin],
    rows: Int, features: Int, outputs: Int, reuse_io: Bool = False) raises:
    var lease = _resident_lease[RF_INPUT](handle)
    lease[].predict_into[RF_INPUT](x, output, rows, features, outputs, reuse_io)


@always_inline
def _labels_groups_bad(outputs: Int, groups: Int) -> Bool:
    """A label request's vote width refused: fewer than two columns per output group, or a width that is not
    `groups` equal blocks (lane trees-multi2). `groups` 1 is the one-output rule `outputs < 2` it replaced."""
    if groups == 1:
        return outputs < 2
    return groups < 1 or outputs < 2 * groups or outputs % groups != 0


def resident_predict_labels[RF_INPUT: Bool](handle: Int,
    x: MutPointer[Float32, MutAnyOrigin], output: MutPointer[Int32, MutAnyOrigin],
    rows: Int, features: Int, outputs: Int, groups: Int = 1) raises:
    var lease = _resident_lease[RF_INPUT](handle)
    lease[].predict_labels[RF_INPUT](x, output, rows, features, outputs, groups)


def resident_predict_rows_into[RF_INPUT: Bool](handle: Int, src_ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32],
    output: MutPointer[Float32, MutAnyOrigin], rows: Int, features: Int, outputs: Int) raises:
    """`resident_predict_into` on rows already on the device in `dx` on
    `src_ctx` (lane vdf-scope-trees2a; `ResidentForest.predict_rows_into`)."""
    var lease = _resident_lease[RF_INPUT](handle)
    lease[].predict_rows_into[RF_INPUT](src_ctx, dx, output, rows, features, outputs)


def resident_labels_rows_into[RF_INPUT: Bool](handle: Int, src_ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32],
    output: MutPointer[Int32, MutAnyOrigin], rows: Int, features: Int, outputs: Int,
    score: Bool = False, groups: Int = 1) raises -> Int:
    """`resident_predict_labels` on rows already on the device in `dx` on
    `src_ctx` (lane vdf-scope-trees2a; `ResidentForest.labels_rows_into`):
    rows written, or with `score` the rows whose code equals the true code
    at `output` (lane vdf-scope-trees3). `groups`: the outputs of a
    multi-output classifier (lane trees-multi2)."""
    var lease = _resident_lease[RF_INPUT](handle)
    return lease[].labels_rows_into[RF_INPUT](src_ctx, dx, output, rows, features, outputs, score, groups)


def resident_answers[RF_INPUT: Bool](ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32],
    asked: MutPointer[ForestAnswers, MutUntrackedOrigin]) raises -> Int:
    """XF_ANSWER_MEMBERS (lane w1448; `ForestAnswers`) over the rows in `dx`: the input tested once, and every model's own
    launches (its lone request's: the traversal, the output's finite test, and a classifier's argmax and count) enqueued side
    by side with ONE wait a queue. 1, with nothing written, where a snapshot lies on several devices or is of another shape
    (each lone request then answers, or refuses in its words). A model whose input or output test fails is left
    FOREST_MEMBER_ALONE. THE ROOM (core/device_room.mojo): as many models a queue as the device's memory holds."""
    var rows = asked[].rows
    var count = len(asked[].handles)
    var scored = asked[].truth != 0
    var leases = List[ArcPointer[ResidentForest]](capacity=count)
    var widest = 1
    for m in range(count):  # driver-loop: over the models (their snapshots held for the call)
        var lease = _resident_lease[RF_INPUT](asked[].handles[m])
        var outputs = asked[].outputs[m]
        if (lease[].pool or not lease[].shared or lease[].features != asked[].features or lease[].outputs != outputs
                or rows > 2147483647 // outputs or (scored and outputs < 2)):
            return 1
        widest = max(widest, outputs)
        leases.append(lease^)
    var per = max(device_room(ctx, count, 4 * rows * (widest + 1)), 1)
    var truth = ctx.enqueue_create_buffer[DType.int32](rows if scored else 1)
    # the input's two words (not finite; infinite), then two a model: its output not finite; its matching rows
    var words = ctx.enqueue_create_buffer[DType.int32](2 + 2 * count)
    var home = List[Int32](length=2 + 2 * count, fill=Int32(0))
    var outs = List[DeviceBuffer[DType.float32]](capacity=count)
    var codes = List[DeviceBuffer[DType.int32]](capacity=count)
    try:
        ctx.enqueue_memset(words, Int32(0))
        var flags = words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var x = dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if scored:
            ctx.enqueue_copy(dst_buf=truth, src_ptr=MutPointer[Int32, MutAnyOrigin](unsafe_from_address=asked[].truth))
        enqueue_finite_status(ctx, x, rows * asked[].features, flags, 0)
        enqueue_infinite_flag(ctx, x, rows * asked[].features, flags.unsafe_offset(1))
        var first = 0
        while first < count:  # driver-loop: over the queues that the device's room holds
            var last = min(count, first + per)
            for m in range(first, last):  # driver-loop: over a queue's models (their launches)
                outs.append(ctx.enqueue_create_buffer[DType.float32](rows * asked[].outputs[m]))
                codes.append(ctx.enqueue_create_buffer[DType.int32](rows if scored else 1))
                var k = len(outs) - 1
                leases[m][].answer_queued[RF_INPUT](ctx, dx, outs[k], rows)
                enqueue_finite_status(ctx, outs[k].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), rows * asked[].outputs[m],
                                      flags, 2 + 2 * m)
                if scored:
                    launch_forest_argmax(ctx, outs[k], codes[k], rows, asked[].outputs[m])
                    enqueue_count_equal(ctx, codes[k], truth, rows, flags.unsafe_offset(3 + 2 * m))
                elif asked[].outs[m] >= 0:
                    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=asked[].outs[m]),
                                     src_buf=outs[k])
                else:
                    fold_x_store_into(ctx, asked[].outs[m], outs[k], rows * asked[].outputs[m])  # (into the slot; waits)
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=words)
            ctx.synchronize()
            asked[].waits += 1
            asked[].queued = max(asked[].queued, last - first)
            outs.clear()
            codes.clear()
            first = last
    except error:
        ctx.synchronize()  # (what is queued reads the buffers below)
        _ = len(outs)
        _ = len(codes)
        _ = len(leases)
        _ = truth^
        _ = words^
        _ = len(home)
        raise error^
    for m in range(count):  # driver-loop: over the models (their verdicts)
        var refused = home[1] if leases[m][].missing else home[0]  # (a missing snapshot's input may hold a NaN)
        if refused != Int32(0) or home[2 + 2 * m] != Int32(0):
            continue
        asked[].hits[m] = Int(home[3 + 2 * m])
        asked[].status[m] = FOREST_MEMBER_FITTED
    _ = len(leases)
    _ = truth^
    _ = words^
    return 0


def resident_stage_input[RF_INPUT: Bool](x: MutPointer[Float32, MutAnyOrigin], n: Int) raises -> Bool:
    """Stage `n` host values at `x` as the registry's shared input (see
    `ForestIOWorkspace.staged_len`); False where nothing is staged: several
    devices (pooled snapshots upload per device), no live snapshot yet, or
    rows that are not all finite. The caller unstages with
    `resident_unstage_input`."""
    if forest_device_count() != 1:
        return False
    var state = RF_REGISTRY.get_or_create_ptr()
    comptime if not RF_INPUT:
        state = ET_REGISTRY.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_lock(word)
    var live = len(state[].entries)
    shared_slot_unlock(word)
    if live == 0:
        return False
    var slot = RF_IO.get_or_create_ptr()
    comptime if not RF_INPUT:
        slot = ET_IO.get_or_create_ptr()
    # The rows are staged in one workspace, returned to the pool as its most
    # recent: the member predictions that follow on this thread take it.
    var io = slot[].take()
    var staged = False
    try:
        # The context every shared snapshot of this registry runs on.
        comptime if RF_INPUT:
            staged = io[].stage_input(process_ctx[RF_CTX_SLOT](), x, n)
        else:
            staged = io[].stage_input(process_ctx[ET_CTX_SLOT](), x, n)
    finally:
        slot[].give(io)
    return staged


def resident_unstage_input[RF_INPUT: Bool]() raises:
    """Drop the staged-input mark; the buffer stays for the next call."""
    var slot = RF_IO.get_or_create_ptr()
    comptime if not RF_INPUT:
        slot = ET_IO.get_or_create_ptr()
    slot[].unstage()
