# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GPU TreeSHAP (lane gap-treeshap, 2026-10-02): the units of
xtrees/shap.mojo, one thread per unit, every stage one launch on one stream.

  prepare   parent+mark (node), depth (node), cover (tree x background row),
            slot (tree), expected-value share (tree x output), expected-value
            fold (output); cover, ev and the meta words come back once.
  values    parent+mark, slot; then per row chunk: the tree unit (tree x row)
            and the fold unit (feature x output x row); phi comes back once.

A row chunk holds as many rows as fit BUF_BYTES of (row, tree, slot, output)
cells and at most UNITS_MAX (row, tree) units, so no single launch walks an
unbounded grid (Apple aborts long command buffers). The chunking moves no
bit: every unit's chain is independent of it (xtrees/shap.mojo)."""
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu import block_idx, block_dim, thread_idx
from std.memory import stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
# lane fast-2-trees (2026-12-02): `fast` default (fast-only gate; False in identical)
from xtrees.fast_pass_switches import FAST_SHAP_TABLE
from core.device_zero import enqueue_fill
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, SHAP_META_DEPTH, SHAP_META_SLOTS, SHAP_META_WORDS,
    shap_parent_unit, shap_depth_unit, shap_cover_unit, shap_slot_unit, shap_ev_part_unit, shap_ev_fold_unit,
    shap_tree_unit, shap_fold_unit, shap_table_unit, shap_table_row_unit,
    shap_inter_tree_unit, shap_inter_fold_unit, shap_inter_diag_unit,
)
from xtrees.shap_tab import U64P, shap_tab_rank_unit, shap_tab_need_unit, shap_tab_row_unit
from xtrees.common.apple_fast_tree_experiments import (
    AFT_P07, AFT_P08, AFT_P09, AFT_SHAP_FOLD_ITEMS,
)
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime TPB = 64 if AFT_P08 else 128
# TOMBSTONE: MOJOLEARN_AFCL_T11 (never-run Apple FAST programme card) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 40d673a2f6.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_T11.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/restore-apple-fast-trees: opt-in arm back as it was, default off, Apple fast only; default path unchanged.
# AFCL-T11: two SIMD groups per query/fold block reduce private TreeSHAP
# state per workgroup. This does not enable the rejected row-pair candidate.
# NEVER RUN — PENDING MEASUREMENT; uncompiled/unverified; default OFF.
comptime AFCL_T11 = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
    and is_defined["MOJOLEARN_AFCL_T11"]()
)
comptime QUERY_TPB = 64 if AFCL_T11 else TPB
comptime BUF_BYTES = (64 if AFT_P09 else 128) * 1024 * 1024
comptime UNITS_MAX = 1 << 20

# lane/idn-gates (2026-10-04): also the IDENTICAL default on every vendor
# (the table's terms are `shap_tree_unit`'s statements on the same operands,
# added in the same order).
# TOMBSTONE: MOJOLEARN_IDN_GATES_OFF (old-path switch, EXP:2479 DELETED (old path)) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at ec2c023e02.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GATES_OFF.expdel2-46-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path master switch; owner lane expdel2-37-series, EXP:2438 DELETED) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at ef6b727b53.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-46-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TREESHAP_FAST_TABLE_OFF (old path; SHAP_TABLE default kept, EXP:186 KEPT/DEFAULT) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 7d6b2a07e7.
# Restore: git apply experiments/removed/MOJOLEARN_TREESHAP_FAST_TABLE_OFF.patch; record in docs/TOMBSTONES.md.
comptime SHAP_TABLE = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU)
    or GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
) or FAST_SHAP_TABLE  # fast default on every vendor (xtrees/fast_pass_switches.mojo); False in identical
"""FAST + Apple and IDENTICAL (every vendor) DEFAULT (lane fix-treeshap; M3 A/B ab-tshap-table-taxi
21.4 -> 11.8 ms, ab-tshap-table-istella 71.6 -> 25.1 ms, additivity error
identical): the leaf table of
xtrees/shap.mojo (`shap_table_unit`, `shap_table_row_unit`). The per-row
work drops from a path rebuild plus `extend_path` and every unwound sum per
leaf (cubic in the path length) to one path walk and n table reads per
leaf. Taken when the compiled width is 8 (at most 7 merged features per
path, 128 patterns) and the table fits TABLE_BYTES; otherwise the
per-row units run. Same terms, same cells, same order: the same bits."""
comptime TABLE_BYTES = 256 * 1024 * 1024
#: SHAP_TREE_TAB (wherever SHAP_TABLE is on: FAST + Apple and IDENTICAL on
#: every vendor; the default since
#: 2026-10-04): the leaf table's row unit finds
#: each leaf's pattern from ONE decision word per (row, tree) (one x read
#: and compare per internal node) instead of walking every leaf's root path
#: (xtrees/shap_tab.mojo). Source lane/apple-fast-shap@13343dd51 (commit
#: 73ceaa451), recovered 2026-10-04. Prior: never compiled on M3 (the
#: branch failed to parse at providers/python/xtrees_api_pyapi.mojo:715, a parameter named `out`,
#: and :811); the "21.4 ms vs board 25.1" lead in LOST_CANDIDATES is the
#: pre-table taxi number of ab-tshap-table-taxi, not a measurement of this.
#: Fixed: the old branch tabulated per leaf and pattern itself; main's
#: SHAP_TABLE now does that, so only the decision-word row unit is kept,
#: reading main's table, dead flags and leaf features. A tree with more
#: than 64 internal nodes (the word's width) takes main's row unit inside
#: the same launch: no host wait, no shape window. Same adds, same cells,
#: same order as SHAP_TABLE's row unit: the same bits.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-04, tag
#: rab1d-shaptab): tree-shap istella 24.75 -> 19.57 ms (-21.0%), taxi 11.81 ->
#: 9.69 ms (-17.9%); max_additivity_error and output digest identical. KEEP:
#: the FAST + Apple default; the old -D name is harmless.
# TOMBSTONE: MOJOLEARN_SHAP_TREE_TAB_OFF (old path; SHAP_TREE_TAB default kept, EXP:1271 ACCEPT/DEFAULT on M3 (FAST+Apple); NVIDIA/AMD IDENTICAL measurement owed) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 24292c45c2.
# Restore: git apply experiments/removed/MOJOLEARN_SHAP_TREE_TAB_OFF.patch; record in docs/TOMBSTONES.md.
comptime SHAP_TREE_TAB = SHAP_TABLE
# Bounded adjacent rows in one thread reuse the same tree metadata; no new
# pipeline/state overlap or attribution fold. Full SHAP caller decides speed.
# F13 SHAP M3 2026-10-06 MEASURED; keep OFF. Actual x_trees public binding,
# depth3/c2,depth6/c3,depth9/c4skew; cold B/A1.0682/1.1598/1.7360,
# repeat1.0757/1.4591/1.6713. All quality equal, paired reach2 each; one warmup
# plus one score. Regression. ab-20261006/repairs-shap-3e19f734e/F13/shap.
# Original wrong-binding failure retained; affected artifacts built fe1864e2c.
# TOMBSTONE: MOJOLEARN_SHAP_FAST_ROW_PAIR (measured loser: F13 SHAP M3 2026-10-06 B/A 1.07-1.74, kept OFF) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at a57eda3a34.
# Restore: git apply experiments/removed/MOJOLEARN_SHAP_FAST_ROW_PAIR.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/restore-apple-fast-trees: opt-in arm back as it was, default off, Apple fast only; default path unchanged.
comptime SHAP_FAST_ROW_PAIR = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and is_defined["MOJOLEARN_SHAP_FAST_ROW_PAIR"]()
# P07 is a distinct quartet tile; the existing pair arm and audit stay separate.
comptime SHAP_ROW_TILE = 4 if AFT_P07 else (2 if SHAP_FAST_ROW_PAIR else 1)
struct ShapPairAudit(Defaultable, Movable):
    var calls: Int
    def __init__(out self):
        self.calls = 0
comptime SHAP_PAIR_STATE = SharedSlot[ShapPairAudit, "MojolearnShapPairAuditV1"]


comptime TABLE_ACC = 64
# TOMBSTONE: MOJOLEARN_TREESHAP_ACC_SHARED (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-46-trees; code recoverable at 70f8ff00b2.
# Restore: git apply experiments/removed/MOJOLEARN_TREESHAP_ACC_SHARED.patch; record in docs/TOMBSTONES.md.


struct _ShapContext(Defaultable, Movable):
    """ONE process-lifetime DeviceContext (the x_ann/x_metrics pattern: a
    context per call exhausts Metal's per-process command queues)."""
    var ctx: Optional[DeviceContext]
    #: Lane fx-gil (2026-11-21): the first creation was serialized by the
    #: GIL, which a door releases around its kernels and a member's worker
    #: never holds. Held for the test, the creation and the handle copy.
    var ctx_lock: List[Int64]

    def __init__(out self):
        self.ctx = Optional[DeviceContext]()
        self.ctx_lock = List[Int64](length=1, fill=Int64(0))


comptime _CTX_NAME = "MojolearnXTreesShapContextIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXTreesShapContextFastV4"
comptime X_TREES_SHAP_CONTEXT = SharedSlot[_ShapContext, _CTX_NAME, 2]


def _ctx() raises -> DeviceContext:
    var slot = X_TREES_SHAP_CONTEXT.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].ctx_lock.unsafe_ptr())
    shared_slot_lock(word)
    try:
        if not slot[].ctx:
            slot[].ctx = DeviceContext()
        return slot[].ctx.value().copy()
    finally:
        shared_slot_unlock(word)


@always_inline
def _uid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(units: Int) -> Int:
    return (units + TPB - 1) // TPB


def _query_grid(units: Int) -> Int:
    return (units + QUERY_TPB - 1) // QUERY_TPB


def parent_kernel(units: Int32, offsets: I32P, n_trees: Int32, colid: I32P, left: I32P, d: Int32, parent: I32P,
                  mark: I32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_parent_unit(u, offsets, Int(n_trees), colid, left, Int(d), parent, mark, meta)


def depth_kernel(units: Int32, offsets: I32P, n_trees: Int32, parent: I32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_depth_unit(u, offsets, Int(n_trees), parent, meta)


def cover_kernel(units: Int32, nb: Int32, offsets: I32P, colid: I32P, quesval: F32P, left: I32P, bg: F32P,
                 d: Int32, cover: I32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_cover_unit(u, Int(nb), offsets, colid, quesval, left, bg, Int(d), cover, meta)


def slot_kernel(units: Int32, d: Int32, slot: I32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_slot_unit(u, Int(d), slot, meta)


def ev_part_kernel(units: Int32, k: Int32, offsets: I32P, left: I32P, leaves: F32P, cover: I32P, tscale: F32P,
                   part: F32P):
    var u = _uid()
    if u < Int(units):
        shap_ev_part_unit(u, Int(k), offsets, left, leaves, cover, tscale, part)


def ev_fold_kernel(units: Int32, n_trees: Int32, k: Int32, part: F32P, ev: F32P):
    var u = _uid()
    if u < Int(units):
        shap_ev_fold_unit(u, Int(n_trees), Int(k), part, ev)


def tree_kernel[W: Int](units: Int32, rows: Int32, d: Int32, k: Int32, slots: Int32, offsets: I32P, colid: I32P,
                        quesval: F32P, left: I32P, leaves: F32P, parent: I32P, cover: I32P, tscale: F32P,
                        slot: I32P, x: F32P, r0: Int32, buf: F32P, meta: I32P):
    """x is the whole input; the chunk's rows start at r0 (offset here, on
    the typed pointer: a pointer rebuilt from an integer misses on Metal)."""
    var group = _uid()
    comptime if SHAP_ROW_TILE > 1:
        var pairs = (Int(rows) + SHAP_ROW_TILE - 1) // SHAP_ROW_TILE
        var tree = group // pairs
        var row = (group % pairs) * SHAP_ROW_TILE
        if tree < Int(units) // Int(rows):
            for offset in range(SHAP_ROW_TILE):
                if row + offset < Int(rows):
                    var u = tree * Int(rows) + row + offset
                    shap_tree_unit[W](u, Int(rows), Int(d), Int(k), Int(slots), offsets, colid, quesval, left, leaves, parent,
                                      cover, tscale, slot, x.unsafe_offset(Int(r0) * Int(d)), buf, meta)
    else:
        var u = _uid()
        if u < Int(units):
            shap_tree_unit[W](u, Int(rows), Int(d), Int(k), Int(slots), offsets, colid, quesval, left, leaves, parent,
                              cover, tscale, slot, x.unsafe_offset(Int(r0) * Int(d)), buf, meta)


def table_kernel[W: Int](units: Int32, m: Int32, nm: Int32, offsets: I32P, n_trees: Int32, colid: I32P, left: I32P,
                         parent: I32P, cover: I32P, tscale: F32P, leaf_mf: I32P, leaf_n: I32P, table: F32P,
                         dead: I32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_table_unit[W](u, Int(m), Int(nm), offsets, Int(n_trees), colid, left, parent, cover, tscale, leaf_mf,
                           leaf_n, table, dead, meta)


def table_row_kernel[ACC: Int](units: Int32, rows: Int32, d: Int32, k: Int32, slots: Int32, m: Int32, nm: Int32,
                               offsets: I32P, colid: I32P, quesval: F32P, left: I32P, leaves: F32P, parent: I32P,
                               slot: I32P, leaf_mf: I32P, leaf_n: I32P, table: F32P, dead: I32P, x: F32P,
                               r0: Int32, buf: F32P, meta: I32P):
    var group = _uid()
    comptime if SHAP_ROW_TILE > 1:
        var pairs = (Int(rows) + SHAP_ROW_TILE - 1) // SHAP_ROW_TILE
        var tree = group // pairs
        var row = (group % pairs) * SHAP_ROW_TILE
        if tree < Int(units) // Int(rows):
            for offset in range(SHAP_ROW_TILE):
                if row + offset < Int(rows):
                    var u = tree * Int(rows) + row + offset
                    shap_table_row_unit[ACC](u, Int(rows), Int(d), Int(k), Int(slots), Int(m), Int(nm), offsets, colid, quesval,
                                             left, leaves, parent, slot, leaf_mf, leaf_n, table, dead, x.unsafe_offset(Int(r0) * Int(d)), buf,
                                             meta)
    else:
        var u = _uid()
        if u < Int(units):
            shap_table_row_unit[ACC](u, Int(rows), Int(d), Int(k), Int(slots), Int(m), Int(nm), offsets, colid, quesval,
                                     left, leaves, parent, slot, leaf_mf, leaf_n, table, dead, x.unsafe_offset(Int(r0) * Int(d)), buf,
                                     meta)


def tab_rank_kernel(units: Int32, offsets: I32P, left: I32P, rank: I32P, nint: I32P):
    var u = _uid()
    if u < Int(units):
        shap_tab_rank_unit(u, offsets, left, rank, nint)


def tab_need_kernel(units: Int32, nm: Int32, offsets: I32P, n_trees: Int32, colid: I32P, left: I32P, parent: I32P,
                    rank: I32P, leaf_mf: I32P, leaf_n: I32P, nint: I32P, needl: U64P, needr: U64P):
    var u = _uid()
    if u < Int(units):
        shap_tab_need_unit(u, Int(nm), offsets, Int(n_trees), colid, left, parent, rank, leaf_mf, leaf_n, nint,
                           needl, needr)


def tab_row_kernel[ACC: Int](units: Int32, rows: Int32, d: Int32, k: Int32, slots: Int32, m: Int32, nm: Int32,
                             offsets: I32P, colid: I32P, quesval: F32P, left: I32P, leaves: F32P, parent: I32P,
                             slot: I32P, leaf_mf: I32P, leaf_n: I32P, table: F32P, dead: I32P, nint: I32P,
                             needl: U64P, needr: U64P, x: F32P, r0: Int32, buf: F32P, meta: I32P):
    var group = _uid()
    comptime if SHAP_ROW_TILE > 1:
        var pairs = (Int(rows) + SHAP_ROW_TILE - 1) // SHAP_ROW_TILE
        var tree = group // pairs
        var row = (group % pairs) * SHAP_ROW_TILE
        if tree < Int(units) // Int(rows):
            for offset in range(SHAP_ROW_TILE):
                if row + offset < Int(rows):
                    var u = tree * Int(rows) + row + offset
                    shap_tab_row_unit[ACC](u, Int(rows), Int(d), Int(k), Int(slots), Int(m), Int(nm), offsets, colid, quesval,
                                           left, leaves, parent, slot, leaf_mf, leaf_n, table, dead, nint, needl, needr,
                                           x.unsafe_offset(Int(r0) * Int(d)), buf, meta)
    else:
        var u = _uid()
        if u < Int(units):
            shap_tab_row_unit[ACC](u, Int(rows), Int(d), Int(k), Int(slots), Int(m), Int(nm), offsets, colid, quesval,
                                   left, leaves, parent, slot, leaf_mf, leaf_n, table, dead, nint, needl, needr,
                                   x.unsafe_offset(Int(r0) * Int(d)), buf, meta)


def fold_kernel(units: Int32, r0: Int32, rows: Int32, n_trees: Int32, d: Int32, k: Int32, slots: Int32, slot: I32P,
                buf: F32P, phi: F32P):
    # P10: independent output planes, no skipped contributions or changed fold.
    var first = Int(block_idx.x) * TPB * AFT_SHAP_FOLD_ITEMS + Int(thread_idx.x)
    comptime for tile in range(AFT_SHAP_FOLD_ITEMS):
        var u = first + tile * TPB
        if u < Int(units):
            shap_fold_unit(u, Int(r0), Int(rows), Int(n_trees), Int(d), Int(k), Int(slots), slot, buf, phi)


# Lane shap-interact-1 (2026-11-29): the interaction values' kernels, one
# thread per unit of xtrees/shap.mojo. New kernels only: the values kernels
# above are unchanged and `tree_shap_values` launches nothing new.
def inter_tree_kernel[W: Int](units: Int32, rows: Int32, d: Int32, k: Int32, slots: Int32, offsets: I32P,
                              colid: I32P, quesval: F32P, left: I32P, leaves: F32P, parent: I32P, cover: I32P,
                              tscale: F32P, slot: I32P, x: F32P, r0: Int32, vbuf: F32P, ibuf: F32P, meta: I32P):
    var u = _uid()
    if u < Int(units):
        shap_inter_tree_unit[W](u, Int(rows), Int(d), Int(k), Int(slots), offsets, colid, quesval, left, leaves,
                                parent, cover, tscale, slot, x.unsafe_offset(Int(r0) * Int(d)), vbuf, ibuf, meta)


def inter_fold_kernel(units: Int32, r0: Int32, rows: Int32, n_trees: Int32, d: Int32, k: Int32, slots: Int32,
                      slot: I32P, grouped: Int32, tgroup: I32P, ibuf: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_inter_fold_unit(u, Int(r0), Int(rows), Int(n_trees), Int(d), Int(k), Int(slots), slot, grouped != 0,
                             tgroup, ibuf, dst)


def inter_diag_kernel(units: Int32, d: Int32, k: Int32, phi: F32P, dst: F32P):
    var u = _uid()
    if u < Int(units):
        shap_inter_diag_unit(u, Int(d), Int(k), phi, dst)


def _up_i32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    var b = ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=I32P(unsafe_from_address=addr))
    return b^


def _up_f32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    var b = ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1)
    if n > 0:
        ctx.enqueue_copy(dst_buf=b, src_ptr=F32P(unsafe_from_address=addr))
    return b^


struct _Forest(Movable):
    var offsets: DeviceBuffer[DType.int32]
    var colid: DeviceBuffer[DType.int32]
    var quesval: DeviceBuffer[DType.float32]
    var left: DeviceBuffer[DType.int32]
    var leaves: DeviceBuffer[DType.float32]
    var tscale: DeviceBuffer[DType.float32]
    var parent: DeviceBuffer[DType.int32]
    var slot: DeviceBuffer[DType.int32]
    var meta: DeviceBuffer[DType.int32]

    var table_width: Int
    var cached_table: Optional[DeviceBuffer[DType.float32]]
    var cached_dead: Optional[DeviceBuffer[DType.int32]]
    var cached_leaf_mf: Optional[DeviceBuffer[DType.int32]]
    var cached_leaf_n: Optional[DeviceBuffer[DType.int32]]
    var cached_rank: Optional[DeviceBuffer[DType.int32]]
    var cached_nint: Optional[DeviceBuffer[DType.int32]]
    var cached_needl: Optional[DeviceBuffer[DType.uint64]]
    var cached_needr: Optional[DeviceBuffer[DType.uint64]]

    def __init__(out self, ctx: DeviceContext, forest: List[Int], tscale: Int, d: Int, n_trees: Int, k: Int,
                 n_nodes: Int) raises:
        """Uploads the forest and runs parent+mark and slot."""
        self.table_width = 0
        self.cached_table = Optional[DeviceBuffer[DType.float32]]()
        self.cached_dead = Optional[DeviceBuffer[DType.int32]]()
        self.cached_leaf_mf = Optional[DeviceBuffer[DType.int32]]()
        self.cached_leaf_n = Optional[DeviceBuffer[DType.int32]]()
        self.cached_rank = Optional[DeviceBuffer[DType.int32]]()
        self.cached_nint = Optional[DeviceBuffer[DType.int32]]()
        self.cached_needl = Optional[DeviceBuffer[DType.uint64]]()
        self.cached_needr = Optional[DeviceBuffer[DType.uint64]]()
        self.offsets = _up_i32(ctx, forest[0], n_trees + 1)
        self.colid = _up_i32(ctx, forest[1], n_nodes)
        self.quesval = _up_f32(ctx, forest[2], n_nodes)
        self.left = _up_i32(ctx, forest[3], n_nodes)
        self.leaves = _up_f32(ctx, forest[4], n_nodes * k)
        self.tscale = _up_f32(ctx, tscale, n_trees)
        self.parent = ctx.enqueue_create_buffer[DType.int32](n_nodes)
        self.slot = ctx.enqueue_create_buffer[DType.int32](n_trees * d)
        self.meta = ctx.enqueue_create_buffer[DType.int32](SHAP_META_WORDS)
        enqueue_fill(ctx, self.parent, Int32(-1))
        enqueue_fill(ctx, self.slot, Int32(0))
        enqueue_fill(ctx, self.meta, Int32(0))
        ctx.enqueue_function[parent_kernel](
            Int32(n_nodes), self.offsets.unsafe_ptr(), Int32(n_trees), self.colid.unsafe_ptr(),
            self.left.unsafe_ptr(), Int32(d), self.parent.unsafe_ptr(), self.slot.unsafe_ptr(), self.meta.unsafe_ptr(),
            grid_dim=_grid(n_nodes), block_dim=TPB)
        ctx.enqueue_function[slot_kernel](
            Int32(n_trees), Int32(d), self.slot.unsafe_ptr(), self.meta.unsafe_ptr(),
            grid_dim=_grid(n_trees), block_dim=TPB)


def _check_meta(ctx: DeviceContext, meta: DeviceBuffer[DType.int32], out_addr: Int) raises:
    """Downloads the meta words (into out_addr when nonzero) and refuses a
    malformed forest."""
    var h = ctx.enqueue_create_host_buffer[DType.int32](SHAP_META_WORDS)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=meta)
    ctx.synchronize()
    var bad = Int(h.unsafe_ptr()[unsafe_offset=SHAP_META_BAD])
    if bad != 0:
        raise Error("x_trees tree_shap: malformed tree (reason " + String(bad) + ", xtrees/shap.mojo meta words)")
    if out_addr != 0:
        var o = I32P(unsafe_from_address=out_addr)
        for i in range(SHAP_META_WORDS):
            o[unsafe_offset=i] = h.unsafe_ptr()[unsafe_offset=i]
    _ = h^


def _prepare_on(ctx: DeviceContext, mut fo: _Forest, mut cover: DeviceBuffer[DType.int32], bg: Int, cover_out: Int,
                ev: Int, meta_out: Int, nb: Int, d: Int, n_trees: Int, k: Int, n_nodes: Int) raises:
    """`shap_prepare`'s kernels on an uploaded forest: cover (device, Int32
    per node) = background counts, copied to cover_out; ev += the expected
    value; meta_out = the meta words (synchronizes, refuses a malformed
    forest)."""
    var dbg = _up_f32(ctx, bg, nb * d)
    var dev = _up_f32(ctx, ev, k)
    var part = ctx.enqueue_create_buffer[DType.float32](n_trees * k)
    enqueue_fill(ctx, cover, Int32(0))
    ctx.enqueue_function[depth_kernel](
        Int32(n_nodes), fo.offsets.unsafe_ptr(), Int32(n_trees), fo.parent.unsafe_ptr(), fo.meta.unsafe_ptr(),
        grid_dim=_grid(n_nodes), block_dim=TPB)
    var cu = n_trees * nb
    ctx.enqueue_function[cover_kernel](
        Int32(cu), Int32(nb), fo.offsets.unsafe_ptr(), fo.colid.unsafe_ptr(), fo.quesval.unsafe_ptr(),
        fo.left.unsafe_ptr(), dbg.unsafe_ptr(), Int32(d), cover.unsafe_ptr(), fo.meta.unsafe_ptr(),
        grid_dim=_grid(cu), block_dim=TPB)
    ctx.enqueue_function[ev_part_kernel](
        Int32(n_trees * k), Int32(k), fo.offsets.unsafe_ptr(), fo.left.unsafe_ptr(), fo.leaves.unsafe_ptr(),
        cover.unsafe_ptr(), fo.tscale.unsafe_ptr(), part.unsafe_ptr(),
        grid_dim=_grid(n_trees * k), block_dim=TPB)
    ctx.enqueue_function[ev_fold_kernel](
        Int32(k), Int32(n_trees), Int32(k), part.unsafe_ptr(), dev.unsafe_ptr(),
        grid_dim=_grid(k), block_dim=TPB)
    ctx.enqueue_copy(dst_ptr=I32P(unsafe_from_address=cover_out), src_buf=cover)
    ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=ev), src_buf=dev)
    _check_meta(ctx, fo.meta, meta_out)
    _ = dbg^
    _ = dev^
    _ = part^


def shap_prepare(forest: List[Int], tscale: Int, bg: Int, cover_out: Int, ev: Int, meta_out: Int, nb: Int, d: Int,
                 n_trees: Int, k: Int, n_nodes: Int) raises:
    """cover_out (Int32 per node) = background counts; ev (Float32 k, the
    caller's init) += the expected value; meta_out = [widest slot count,
    deepest leaf depth, 0]."""
    var ctx = _ctx()
    var fo = _Forest(ctx, forest, tscale, d, n_trees, k, n_nodes)
    var cover = ctx.enqueue_create_buffer[DType.int32](n_nodes)
    _prepare_on(ctx, fo, cover, bg, cover_out, ev, meta_out, nb, d, n_trees, k, n_nodes)
    _ = cover^
    _ = fo^


def shap_path_width(slots: Int, depth: Int) -> Int:
    """The path width of a forest from its meta words: the least power of two
    >= max(8, min(depth, slots) + 1) (`TreeExplainer`'s rule; above 256 the
    caller refuses the forest)."""
    var need = min(depth, slots) + 1
    var width = 8
    while width < need:
        width *= 2
    return width


def _rows_per_chunk(n: Int, n_trees: Int, slots: Int, k: Int) -> Int:
    var per_row = n_trees * max(slots, 1) * k * 4
    var r = max(1, min(n, BUF_BYTES // per_row))
    return max(1, min(r, UNITS_MAX // n_trees))


def tree_shap_values(forest: List[Int], tscale: Int, cover_in: Int, x: Int, phi: Int, n: Int, d: Int, n_trees: Int,
                     k: Int, n_nodes: Int, slots: Int, width: Int) raises:
    var ctx = _ctx()
    var fo = _Forest(ctx, forest, tscale, d, n_trees, k, n_nodes)
    var cover = _up_i32(ctx, cover_in, n_nodes)
    _tree_shap_values_on(ctx, fo, cover, x, phi, n, d, n_trees, k, n_nodes, slots, width)
    _ = cover^
    _ = fo^


def _use_table(n_nodes: Int, width: Int) -> Bool:
    """Whether the leaf table (SHAP_TABLE) serves this forest: NM = width - 1
    elements, M = 2^NM patterns per node, within TABLE_BYTES."""
    var use = False
    comptime if SHAP_TABLE:
        var nm = width - 1
        use = width == 8 and n_nodes * (1 << nm) * (nm + 1) * 4 <= TABLE_BYTES
    return use


def _ensure_tables(ctx: DeviceContext, mut fo: _Forest, mut cover: DeviceBuffer[DType.int32], n_nodes: Int,
                   n_trees: Int, width: Int) raises:
    """The leaf table and the rank/need words of `fo` for `width`, built once
    per (forest, width) and kept on `fo` (lane gap-shap-nb: the retained
    explainer builds them in prepare, so no `shap_values` call rebuilds
    them). Enqueued only; the caller's stream orders them before the row
    kernels."""
    if fo.table_width == width:
        return
    var nm = width - 1
    var tm = 1 << nm
    var use_table = _use_table(n_nodes, width)
    var tt = False
    comptime if SHAP_TREE_TAB:
        tt = use_table
    var tsz = n_nodes * tm * nm if use_table else 1
    fo.cached_table = ctx.enqueue_create_buffer[DType.float32](tsz)
    fo.cached_dead = ctx.enqueue_create_buffer[DType.int32](n_nodes * tm if use_table else 1)
    fo.cached_leaf_mf = ctx.enqueue_create_buffer[DType.int32](n_nodes * nm if use_table else 1)
    fo.cached_leaf_n = ctx.enqueue_create_buffer[DType.int32](n_nodes if use_table else 1)
    comptime if SHAP_TABLE:
        if use_table:
            var tu0 = n_nodes * tm
            ctx.enqueue_function[table_kernel[8]](
                Int32(tu0), Int32(tm), Int32(nm), fo.offsets.unsafe_ptr(), Int32(n_trees), fo.colid.unsafe_ptr(),
                fo.left.unsafe_ptr(), fo.parent.unsafe_ptr(), cover.unsafe_ptr(), fo.tscale.unsafe_ptr(),
                fo.cached_leaf_mf.value().unsafe_ptr(), fo.cached_leaf_n.value().unsafe_ptr(), fo.cached_table.value().unsafe_ptr(), fo.cached_dead.value().unsafe_ptr(),
                fo.meta.unsafe_ptr(), grid_dim=_grid(tu0), block_dim=TPB)
    fo.cached_rank = ctx.enqueue_create_buffer[DType.int32](n_nodes if tt else 1)
    fo.cached_nint = ctx.enqueue_create_buffer[DType.int32](n_trees if tt else 1)
    fo.cached_needl = ctx.enqueue_create_buffer[DType.uint64](n_nodes * nm if tt else 1)
    fo.cached_needr = ctx.enqueue_create_buffer[DType.uint64](n_nodes * nm if tt else 1)
    comptime if SHAP_TREE_TAB:
        if tt:
            ctx.enqueue_function[tab_rank_kernel](
                Int32(n_trees), fo.offsets.unsafe_ptr(), fo.left.unsafe_ptr(), fo.cached_rank.value().unsafe_ptr(), fo.cached_nint.value().unsafe_ptr(),
                grid_dim=_grid(n_trees), block_dim=TPB)
            ctx.enqueue_function[tab_need_kernel](
                Int32(n_nodes), Int32(nm), fo.offsets.unsafe_ptr(), Int32(n_trees), fo.colid.unsafe_ptr(),
                fo.left.unsafe_ptr(), fo.parent.unsafe_ptr(), fo.cached_rank.value().unsafe_ptr(), fo.cached_leaf_mf.value().unsafe_ptr(),
                fo.cached_leaf_n.value().unsafe_ptr(), fo.cached_nint.value().unsafe_ptr(), fo.cached_needl.value().unsafe_ptr(), fo.cached_needr.value().unsafe_ptr(),
                grid_dim=_grid(n_nodes), block_dim=TPB)
    fo.table_width = width


def _tree_shap_values_on(ctx: DeviceContext, mut fo: _Forest, mut cover: DeviceBuffer[DType.int32],
                         x: Int, phi: Int, n: Int, d: Int, n_trees: Int, k: Int, n_nodes: Int,
                         slots: Int, width: Int) raises:
    var dx = _up_f32(ctx, x, n * d)
    var dphi = ctx.enqueue_create_buffer[DType.float32](n * d * k)
    var rows = _rows_per_chunk(n, n_trees, slots, k)
    var sl = max(slots, 1)
    var buf = ctx.enqueue_create_buffer[DType.float32](rows * n_trees * sl * k)
    var nm = width - 1
    var tm = 1 << nm
    var use_table = _use_table(n_nodes, width)
    var tt = False
    comptime if SHAP_TREE_TAB:
        tt = use_table
    _ensure_tables(ctx, fo, cover, n_nodes, n_trees, width)
    var r0 = 0
    while r0 < n:
        var rc = min(rows, n - r0)
        var tu = n_trees * rc
        var row_units = n_trees * ((rc + SHAP_ROW_TILE - 1) // SHAP_ROW_TILE)
        comptime if SHAP_FAST_ROW_PAIR:
            SHAP_PAIR_STATE.get_or_create_ptr()[].calls += 1
        var ran = False
        comptime if SHAP_TABLE:
            if tt:
                ran = True
                comptime if SHAP_TREE_TAB:
                    if sl * k <= TABLE_ACC:
                        ctx.enqueue_function[tab_row_kernel[TABLE_ACC]](
                            Int32(tu), Int32(rc), Int32(d), Int32(k), Int32(sl), Int32(tm), Int32(nm),
                            fo.offsets.unsafe_ptr(), fo.colid.unsafe_ptr(), fo.quesval.unsafe_ptr(),
                            fo.left.unsafe_ptr(), fo.leaves.unsafe_ptr(), fo.parent.unsafe_ptr(), fo.slot.unsafe_ptr(),
                            fo.cached_leaf_mf.value().unsafe_ptr(), fo.cached_leaf_n.value().unsafe_ptr(), fo.cached_table.value().unsafe_ptr(), fo.cached_dead.value().unsafe_ptr(),
                            fo.cached_nint.value().unsafe_ptr(), fo.cached_needl.value().unsafe_ptr(), fo.cached_needr.value().unsafe_ptr(), dx.unsafe_ptr(), Int32(r0),
                            buf.unsafe_ptr(), fo.meta.unsafe_ptr(), grid_dim=_query_grid(row_units), block_dim=QUERY_TPB)
                    else:
                        ctx.enqueue_function[tab_row_kernel[0]](
                            Int32(tu), Int32(rc), Int32(d), Int32(k), Int32(sl), Int32(tm), Int32(nm),
                            fo.offsets.unsafe_ptr(), fo.colid.unsafe_ptr(), fo.quesval.unsafe_ptr(),
                            fo.left.unsafe_ptr(), fo.leaves.unsafe_ptr(), fo.parent.unsafe_ptr(), fo.slot.unsafe_ptr(),
                            fo.cached_leaf_mf.value().unsafe_ptr(), fo.cached_leaf_n.value().unsafe_ptr(), fo.cached_table.value().unsafe_ptr(), fo.cached_dead.value().unsafe_ptr(),
                            fo.cached_nint.value().unsafe_ptr(), fo.cached_needl.value().unsafe_ptr(), fo.cached_needr.value().unsafe_ptr(), dx.unsafe_ptr(), Int32(r0),
                            buf.unsafe_ptr(), fo.meta.unsafe_ptr(), grid_dim=_query_grid(row_units), block_dim=QUERY_TPB)
            elif use_table:
                ran = True
                if sl * k <= TABLE_ACC:
                    ctx.enqueue_function[table_row_kernel[TABLE_ACC]](
                        Int32(tu), Int32(rc), Int32(d), Int32(k), Int32(sl), Int32(tm), Int32(nm),
                        fo.offsets.unsafe_ptr(), fo.colid.unsafe_ptr(), fo.quesval.unsafe_ptr(), fo.left.unsafe_ptr(),
                        fo.leaves.unsafe_ptr(), fo.parent.unsafe_ptr(), fo.slot.unsafe_ptr(), fo.cached_leaf_mf.value().unsafe_ptr(),
                        fo.cached_leaf_n.value().unsafe_ptr(), fo.cached_table.value().unsafe_ptr(), fo.cached_dead.value().unsafe_ptr(), dx.unsafe_ptr(), Int32(r0),
                        buf.unsafe_ptr(), fo.meta.unsafe_ptr(), grid_dim=_query_grid(row_units), block_dim=QUERY_TPB)
                else:
                    ctx.enqueue_function[table_row_kernel[0]](
                        Int32(tu), Int32(rc), Int32(d), Int32(k), Int32(sl), Int32(tm), Int32(nm),
                        fo.offsets.unsafe_ptr(), fo.colid.unsafe_ptr(), fo.quesval.unsafe_ptr(), fo.left.unsafe_ptr(),
                        fo.leaves.unsafe_ptr(), fo.parent.unsafe_ptr(), fo.slot.unsafe_ptr(), fo.cached_leaf_mf.value().unsafe_ptr(),
                        fo.cached_leaf_n.value().unsafe_ptr(), fo.cached_table.value().unsafe_ptr(), fo.cached_dead.value().unsafe_ptr(), dx.unsafe_ptr(), Int32(r0),
                        buf.unsafe_ptr(), fo.meta.unsafe_ptr(), grid_dim=_query_grid(row_units), block_dim=QUERY_TPB)
        comptime for wi in range(6):
            comptime W = 8 << wi
            if not ran and width == W:
                ctx.enqueue_function[tree_kernel[W]](
                    Int32(tu), Int32(rc), Int32(d), Int32(k), Int32(sl), fo.offsets.unsafe_ptr(),
                    fo.colid.unsafe_ptr(), fo.quesval.unsafe_ptr(), fo.left.unsafe_ptr(), fo.leaves.unsafe_ptr(),
                    fo.parent.unsafe_ptr(), cover.unsafe_ptr(), fo.tscale.unsafe_ptr(), fo.slot.unsafe_ptr(),
                    dx.unsafe_ptr(), Int32(r0), buf.unsafe_ptr(), fo.meta.unsafe_ptr(), grid_dim=_query_grid(row_units),
                    block_dim=QUERY_TPB)
        var fu = d * k * rc
        ctx.enqueue_function[fold_kernel](
            Int32(fu), Int32(r0), Int32(rc), Int32(n_trees), Int32(d), Int32(k), Int32(sl), fo.slot.unsafe_ptr(),
            buf.unsafe_ptr(), dphi.unsafe_ptr(), grid_dim=_query_grid((fu + AFT_SHAP_FOLD_ITEMS - 1) // AFT_SHAP_FOLD_ITEMS), block_dim=QUERY_TPB)
        r0 += rc
    ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=phi), src_buf=dphi)
    _check_meta(ctx, fo.meta, 0)
    _ = buf^
    _ = dx^


#: the interaction fold's units per chunk at most (the diagonal's are n x d x k)
comptime INTER_FOLD_UNITS_MAX = 1 << 24


def inter_rows_per_chunk(n: Int, n_trees: Int, slots: Int, k: Int, d: Int) -> Int:
    """Rows per chunk of the interaction values: the (row, tree) values and
    interaction cells within BUF_BYTES, at most UNITS_MAX (row, tree) units
    and INTER_FOLD_UNITS_MAX fold units. The chunking moves no bit."""
    var sl = max(slots, 1)
    var per_row = n_trees * sl * k * (1 + sl) * 4
    var r = max(1, min(n, BUF_BYTES // per_row))
    r = min(r, max(1, UNITS_MAX // n_trees))
    return max(1, min(r, INTER_FOLD_UNITS_MAX // max(d * d * k, 1)))


def _tree_shap_inter_on(ctx: DeviceContext, mut fo: _Forest, mut cover: DeviceBuffer[DType.int32], x: Int,
                        dst: Int, n: Int, d: Int, n_trees: Int, k: Int, slots: Int, width: Int) raises:
    """The interaction values of x (n x d) into dst (n x d x d x k) on an
    uploaded forest and its device cover (lane shap-interact-1): per row
    chunk the interaction tree kernel, the values fold (`fold_kernel`, into
    a device phi) and the interaction fold; then the diagonal kernel; dst
    comes back once. Every launch on the one stream, no host step between."""
    var dx = _up_f32(ctx, x, n * d)
    var dphi = ctx.enqueue_create_buffer[DType.float32](n * d * k)
    var dout = ctx.enqueue_create_buffer[DType.float32](n * d * d * k)
    var sl = max(slots, 1)
    var rows = inter_rows_per_chunk(n, n_trees, slots, k, d)
    var vbuf = ctx.enqueue_create_buffer[DType.float32](rows * n_trees * sl * k)
    var ibuf = ctx.enqueue_create_buffer[DType.float32](rows * n_trees * sl * sl * k)
    var r0 = 0
    while r0 < n:  # driver-loop: over row chunks (buffer-bounded launches; no drain or read-back per chunk)
        var rc = min(rows, n - r0)
        var tu = n_trees * rc
        comptime for wi in range(6):
            comptime W = 8 << wi
            if width == W:
                ctx.enqueue_function[inter_tree_kernel[W]](
                    Int32(tu), Int32(rc), Int32(d), Int32(k), Int32(sl), fo.offsets.unsafe_ptr(),
                    fo.colid.unsafe_ptr(), fo.quesval.unsafe_ptr(), fo.left.unsafe_ptr(), fo.leaves.unsafe_ptr(),
                    fo.parent.unsafe_ptr(), cover.unsafe_ptr(), fo.tscale.unsafe_ptr(), fo.slot.unsafe_ptr(),
                    dx.unsafe_ptr(), Int32(r0), vbuf.unsafe_ptr(), ibuf.unsafe_ptr(), fo.meta.unsafe_ptr(),
                    grid_dim=_grid(tu), block_dim=TPB)
        var fu = d * k * rc
        ctx.enqueue_function[fold_kernel](
            Int32(fu), Int32(r0), Int32(rc), Int32(n_trees), Int32(d), Int32(k), Int32(sl), fo.slot.unsafe_ptr(),
            vbuf.unsafe_ptr(), dphi.unsafe_ptr(), grid_dim=_grid((fu + AFT_SHAP_FOLD_ITEMS - 1) // AFT_SHAP_FOLD_ITEMS),
            block_dim=TPB)
        var iu = d * d * k * rc
        ctx.enqueue_function[inter_fold_kernel](
            Int32(iu), Int32(r0), Int32(rc), Int32(n_trees), Int32(d), Int32(k), Int32(sl), fo.slot.unsafe_ptr(),
            Int32(0), fo.offsets.unsafe_ptr(), ibuf.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(iu),
            block_dim=TPB)
        r0 += rc
    var du = n * d * k
    ctx.enqueue_function[inter_diag_kernel](
        Int32(du), Int32(d), Int32(k), dphi.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(du), block_dim=TPB)
    ctx.enqueue_copy(dst_ptr=F32P(unsafe_from_address=dst), src_buf=dout)
    _check_meta(ctx, fo.meta, 0)
    _ = vbuf^
    _ = ibuf^
    _ = dphi^
    _ = dout^
    _ = dx^


def tree_shap_interactions(forest: List[Int], tscale: Int, cover_in: Int, x: Int, dst: Int, n: Int, d: Int,
                           n_trees: Int, k: Int, n_nodes: Int, slots: Int, width: Int) raises:
    """The SHAP interaction values of x into dst (Float32 n x d x d x k),
    the forest uploaded for this call (the per-call form of
    `shap_cache_interactions`)."""
    var ctx = _ctx()
    var fo = _Forest(ctx, forest, tscale, d, n_trees, k, n_nodes)
    var cover = _up_i32(ctx, cover_in, n_nodes)
    _tree_shap_inter_on(ctx, fo, cover, x, dst, n, d, n_trees, k, slots, width)
    _ = cover^
    _ = fo^


# The retained explainer (lane gap-shap-nb, 2026-10-08; it finishes and
# replaces the T44/C51 snapshot stub on the device binding): `TreeExplainer`'s
# prepare uploads the forest ONCE, runs the cover / expected-value kernels on
# it, keeps the device cover (no download-upload round trip), builds the leaf
# table and the rank/need words for the forest's path width, and keeps all of
# it under a handle; each `shap_values` call then uploads only X. The kernels,
# their orders and the fold (ascending tree index per (row, feature, output))
# are `tree_shap_values`' own: the same bits. The registry owns device copies,
# never a model or X address, so a refit cannot leave it pointing at freed
# arrays. Handles are monotonic; the bindings hold the GIL.
struct _CachedShap(Movable):
    var id: Int
    var forest: _Forest
    var cover: DeviceBuffer[DType.int32]
    var d: Int
    var trees: Int
    var k: Int
    var nodes: Int

    def __init__(out self, id: Int, var forest: _Forest, var cover: DeviceBuffer[DType.int32], d: Int, trees: Int,
                 k: Int, nodes: Int):
        self.id = id
        self.forest = forest^
        self.cover = cover^
        self.d = d
        self.trees = trees
        self.k = k
        self.nodes = nodes

    def values(mut self, x: Int, phi: Int, n: Int, slots: Int, width: Int) raises:
        _tree_shap_values_on(_ctx(), self.forest, self.cover, x, phi, n, self.d, self.trees, self.k, self.nodes,
                             slots, width)

    def interactions(mut self, x: Int, dst: Int, n: Int, slots: Int, width: Int) raises:
        """The interaction values on the retained forest (lane shap-interact-1)."""
        _tree_shap_inter_on(_ctx(), self.forest, self.cover, x, dst, n, self.d, self.trees, self.k, slots, width)


struct _ShapCache(Defaultable, Movable):
    var entries: List[_CachedShap]
    var next_id: Int

    def __init__(out self):
        self.entries = List[_CachedShap]()
        self.next_id = 1

    def find(self, handle: Int) raises -> Int:
        for i in range(len(self.entries)):  # small-loop(entries: live explainers): registry lookup, not data
            if self.entries[i].id == handle:
                return i
        raise Error("unknown or released TreeSHAP cache handle")


comptime _SHAP_CACHE = SharedSlot[_ShapCache, "MojolearnTreesShapRetainedV1"]


def shap_prepare_retain(forest: List[Int], tscale: Int, bg: Int, cover_out: Int, ev: Int, meta_out: Int, nb: Int,
                        d: Int, n_trees: Int, k: Int, n_nodes: Int) raises -> Int:
    """`shap_prepare` (the same outputs) that keeps the uploaded forest, the
    device cover and the leaf table for `shap_cache_values`; returns the
    handle (`shap_cache_release` frees it). meta_out must be a host address:
    the path width comes from its words (`shap_path_width`)."""
    if meta_out == 0:
        raise Error("x_trees tree_shap: the retained prepare needs the meta words")
    var ctx = _ctx()
    var fo = _Forest(ctx, forest, tscale, d, n_trees, k, n_nodes)
    var cover = ctx.enqueue_create_buffer[DType.int32](n_nodes)
    _prepare_on(ctx, fo, cover, bg, cover_out, ev, meta_out, nb, d, n_trees, k, n_nodes)
    var mw = I32P(unsafe_from_address=meta_out)
    var width = shap_path_width(Int(mw[unsafe_offset=SHAP_META_SLOTS]), Int(mw[unsafe_offset=SHAP_META_DEPTH]))
    if width <= 256:
        # wider forests are refused by the caller; nothing to build for them
        _ensure_tables(ctx, fo, cover, n_nodes, n_trees, width)
        _check_meta(ctx, fo.meta, 0)
    var state = _SHAP_CACHE.get_or_create_ptr()
    if state[].next_id == 9223372036854775807:
        raise Error("TreeSHAP cache handle space exhausted")
    var handle = state[].next_id
    state[].next_id += 1
    state[].entries.append(_CachedShap(handle, fo^, cover^, d, n_trees, k, n_nodes))
    return handle


def shap_cache_values(handle: Int, x: Int, phi: Int, n: Int, slots: Int, width: Int) raises:
    var state = _SHAP_CACHE.get_or_create_ptr()
    var i = state[].find(handle)
    state[].entries[i].values(x, phi, n, slots, width)


def shap_cache_release(handle: Int) raises:
    var state = _SHAP_CACHE.get_or_create_ptr()
    var i = state[].find(handle)
    _ctx().synchronize()
    var released = state[].entries.pop(i)
    _ = released^


def shap_cache_interactions(handle: Int, x: Int, dst: Int, n: Int, slots: Int, width: Int) raises:
    """`shap_cache_values`' interaction form (lane shap-interact-1): dst =
    the Float32 n x d x d x k interaction values of x."""
    var state = _SHAP_CACHE.get_or_create_ptr()
    var i = state[].find(handle)
    state[].entries[i].interactions(x, dst, n, slots, width)
