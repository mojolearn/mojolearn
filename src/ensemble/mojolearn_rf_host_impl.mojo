# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed loops of the RF host binding, moved word for word from
bindings/_mojolearn_rf_host.mojo. The shell unpacks the Python arguments and
calls these; the session structs are re-exported there under the same names."""
from std.memory import ArcPointer, unsafe_memcpy
from core.host_parallel import host_parallelize
from ensemble.forest_export_binding_impl import copy_forest_export_leaves, forest_export_target_moments
from ensemble.host.rf_oracle import RfHostForest, RfHostParams, n_sampled_rows_host


def rf_host_col_major(
    var flat: List[Float32], n_rows: Int, n_cols: Int, row_major: Bool
) -> List[Float32]:
    """The design COLUMN-major: a ROW-major X is transposed here."""
    if not row_major:
        return flat^
    var out = List[Float32](length=n_rows * n_cols, fill=Float32(0.0))
    for r in range(n_rows):
        for c in range(n_cols):
            out[c * n_rows + r] = flat[r * n_cols + c]
    return out^


def rf_host_forest_lists(
    forest: RfHostForest,
    mut offsets: List[Int64], mut colid: List[Int64], mut quesval: List[Float64],
    mut left_child: List[Int64], mut leaves: List[Float64],
):
    """The five model arrays `_forest_out` publishes, widened word for word."""
    for t in range(len(forest.offsets)):
        offsets.append(Int64(Int(forest.offsets[t])))
    for i in range(forest.n_nodes()):
        colid.append(Int64(Int(forest.colid[i])))
        quesval.append(Float64(forest.quesval[i]))
        left_child.append(Int64(Int(forest.left_child[i])))
    for i in range(len(forest.leaves)):
        leaves.append(Float64(forest.leaves[i]))


def _apply_min_weight_fraction(
    mut p: RfHostParams, frac: Float64, weights: List[Float32], n_rows: Int
) -> Float32:
    """`bindings/_mojolearn_rf.mojo::_rf_fold_min_weight_count` and
    `_rf_min_weight_leaf`: on the weighted objective (non-unit weights, no
    bootstrap) returns `frac * total weight` for `rf_host_fit`; on a count
    objective raises `p.min_samples_leaf` to ceil(frac * the tree's row
    count) and returns 0. frac == 0 changes nothing."""
    if not (frac > 0.0):
        return Float32(0)
    if len(weights) > 0 and not p.bootstrap:
        var total = Float64(0)
        for i in range(len(weights)):
            total += Float64(weights[i])
        return Float32(frac * total)
    var n_tree = n_sampled_rows_host(
        p.bootstrap, p.max_samples if p.bootstrap else Float32(1.0), n_rows
    )
    var bound = frac * Float64(n_tree)
    var need = Int(bound)
    if Float64(need) < bound:
        need += 1
    if need > p.min_samples_leaf:
        p.min_samples_leaf = need
    return Float32(0)


def rf_host_weights_from(
    wp: MutPointer[Float32, MutUntrackedOrigin], n_rows: Int, noun: String
) raises -> List[Float32]:
    """The weighted fit's checked Float32 row weights; all-unit weights
    return the empty list (the unweighted fit)."""
    var weights = List[Float32]()
    var total = Float64(0)
    var all_unit = True
    for i in range(n_rows):
        var w = wp[unsafe_offset=i]
        if not (w >= 0 and w <= Float32(3.4028234663852886e38)):
            raise Error(noun + " weights must be finite and nonnegative")
        weights.append(w)
        total += Float64(w)
        all_unit = all_unit and w == Float32(1)
    if total <= 0:
        raise Error(noun + " weights must have positive total")
    if all_unit:
        return List[Float32]()
    return weights^


struct RfHostSession(Movable):
    """One open host data session. `x` (the column-major X) is held by an
    `ArcPointer`: a fit leases it under the registry's lock and reads it with
    no lock (lane mf-ada2)."""
    var id: Int
    var x: ArcPointer[List[Float32]]
    var n_rows: Int
    var n_cols: Int

    def __init__(out self, id: Int, var x: List[Float32], n_rows: Int, n_cols: Int):
        self.id = id
        self.x = ArcPointer[List[Float32]](x^)
        self.n_rows = n_rows
        self.n_cols = n_cols


struct RfHostSessionLease(Movable):
    """A session's X (shared, read only) and shape, taken under the lock."""
    var x: ArcPointer[List[Float32]]
    var n_rows: Int
    var n_cols: Int

    def __init__(out self, x: ArcPointer[List[Float32]], n_rows: Int, n_cols: Int):
        self.x = x.copy()
        self.n_rows = n_rows
        self.n_cols = n_cols


struct RfHostSessionRegistry(Defaultable, Movable):
    """The open host data sessions. THE LOCK (lane mf-ada2, 2026-11-23): the
    registry was serialized by the GIL; `lock` (one heap word, a stable
    address) now guards `sessions` and `next_id` for one list step (keep,
    lease, retire), and a fit reads its leased X with no lock and no GIL.
    Reach it only through `rf_host_session_keep` / `_lease` / `_retire`,
    which read the fields through the slot pointer after the lock."""
    var lock: List[Int64]
    var sessions: List[RfHostSession]
    var next_id: Int

    def __init__(out self):
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.sessions = List[RfHostSession]()
        self.next_id = 1


def rf_host_session_rows_x(
    entry: String,
    src_x: ArcPointer[List[Float32]],
    src_rows: Int,
    rp: MutPointer[Int32, MutUntrackedOrigin],
    n_rows: Int,
    n_cols: Int,
) raises -> List[Float32]:
    """The column-major gather of the session rows `rp` (checked first)."""
    for i in range(n_rows):
        var r = Int(rp[unsafe_offset=i])
        if r < 0 or r >= src_rows:
            raise Error(entry + ": a row id is outside the session's X")
    var x = List[Float32](length=n_rows * n_cols, fill=Float32(0.0))
    var sp = src_x[].unsafe_ptr()  # the leased X, read with no lock (its ArcPointer keeps it alive)
    for c in range(n_cols):
        for i in range(n_rows):
            x[c * n_rows + i] = sp[unsafe_offset=c * src_rows + Int(rp[unsafe_offset=i])]
    _ = len(src_x[])  # `sp` read the leased X above
    return x^


def rf_host_dart_member_xy(
    entry: String,
    rows_a: Int,
    cols_a: Int,
    n_rows: Int,
    n_cols: Int,
    n: Int,
    d: Int,
    c: Int,
    x_addr: Int,
    target: List[Float32],
    mut x: List[Float32],
    mut y: List[Float32],
) raises:
    """The DART member's column-major X and class labels: the row and column
    ids checked against the session, then the device kernels' pure copies."""
    var rows = List[Int](length=n_rows, fill=0)
    for i in range(n_rows):
        rows[i] = i
    if rows_a != 0:
        var rp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=rows_a)
        for i in range(n_rows):
            var r = Int(rp[unsafe_offset=i])
            if r < 0 or r >= n:
                raise Error(entry + ": a row id is outside the DART session's X")
            rows[i] = r
    var cols = List[Int](length=n_cols, fill=0)
    for j in range(n_cols):
        cols[j] = j
    if cols_a != 0:
        var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cols_a)
        for j in range(n_cols):
            var q = Int(cp[unsafe_offset=j])
            if q < 0 or q >= d:
                raise Error(entry + ": a column id is outside the DART session's X")
            cols[j] = q
    # the device's two member gathers (ensemble/dart_member.mojo) on the host: pure
    # copies (no arithmetic), so the column-major X and the labels are the device's bytes
    if x_addr == 0:
        raise Error("mojolearn: null float32 buffer address")
    var xs = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_addr)
    x = List[Float32](length=n_rows * n_cols, fill=Float32(0.0))
    for j in range(n_cols):
        var col = cols[j]
        for i in range(n_rows):
            x[j * n_rows + i] = xs[unsafe_offset=rows[i] * d + col]
    y = List[Float32](length=n_rows, fill=Float32(0.0))
    var coff = c * n
    for i in range(n_rows):
        y[i] = target[coff + rows[i]]


def _rf_host_export_target_moments(model: RfHostForest, moments_addr: Int) raises:
    """(lane w702) A MULTI-OUTPUT regressor's node moments (`forest_export_target_moments`) into the export's eighth
    array, tree by tree across the host's cores. Once per export of such a fit; every other export never calls it."""
    var targets = len(model.target_scales)
    var nodes = model.n_nodes()
    if len(model.leaf_moments) != 2 * targets * nodes:
        raise Error("fitted RF node moments differ from export dimensions")
    var weighted = len(model.leaf_units) > 0

    def tree_task(t: Int) {imm model, imm moments_addr, imm targets, imm weighted}:
        var words = Int(model.leaf_moments.unsafe_ptr())
        var scales = Int(model.target_scales.unsafe_ptr())
        for i in range(Int(model.offsets[t]), Int(model.offsets[t + 1])):  # small-loop(the tree's nodes)
            forest_export_target_moments(moments_addr, i, Int(model.counts[i]), model.left_child[i] == -1,
                Int(model.leaf_units[i]) if weighted else -1, model.weight_scale, words + 16 * targets * i, scales,
                targets, False)

    host_parallelize(tree_task, len(model.offsets) - 1, nodes * targets)


def rf_host_export_into(
    model: RfHostForest,
    op: MutPointer[Int32, MutUntrackedOrigin],
    cp: MutPointer[Int32, MutUntrackedOrigin],
    tp: MutPointer[Float32, MutUntrackedOrigin],
    lp: MutPointer[Int32, MutUntrackedOrigin],
    leaves_addr: Int,
    counts_addr: Int = 0,
    gains_addr: Int = 0,
    moments_addr: Int = 0,
    missing_addr: Int = 0,
) raises:
    """`missing_addr` (lane w1101; nonzero: one byte a node, the export's ninth array): the nodes' missing sides of a
    fit whose X held a NaN (`model.missing_left`), one copy an export; every other fit leaves the array as the caller
    filled it (the caller reads "untouched" as "no missing side kept").

    The retained forest into the caller's five validated arrays; `counts_addr` (nonzero: int32 per node) each
    node's training row count, the fit's kept `counts` copied once (no pass over the data). A fit over the weighted
    objective (`model.leaf_units` held): each node's cover in the fit's fixed-point weight units in their place, the
    leaves' kept totals folded up each tree (`forest_export_tree_covers`); one length test for every other fit."""
    from ensemble.forest_export_binding_impl import forest_export_tree_covers
    from ensemble.forest_importance_body import forest_export_gain  # (lane w520-s4a) the split gains
    from ensemble.forest_export_binding_impl import forest_export_node_moments  # (lane w520-s4a) tree_
    # (audit w1101c) at the function's scope: an import nested under an `if` does not parse (AGENTS.md part 6)
    from ensemble.forest_export_binding_impl import forest_export_missing_sides
    # (lane w610) the node loop below reads `metrics` (the gains) and `counts` (gains and moments) by node. Every
    # RfHostForest is made by `rf_host_fit`, which keeps both a node (lane w610a: the only constructor outside the
    # checks), so these are the export's dimension checks, as the counts' below: once per export, never a crash
    if (gains_addr != 0 or moments_addr != 0) and len(model.counts) != model.n_nodes():
        raise Error("fitted RF node counts differ from export dimensions")
    if gains_addr != 0 and len(model.metrics) != model.n_nodes():
        raise Error("fitted RF split metrics differ from export dimensions")
    if missing_addr != 0 and len(model.missing_left) > 0:
        # (lane w1101) the forest's sides are already in node order, tree after tree
        if len(model.missing_left) != model.n_nodes():
            raise Error("fitted RF missing sides differ from export dimensions")
        forest_export_missing_sides(missing_addr, 0, model.missing_left)
    var held = len(model.leaf_moments) > 0  # (lane w610a) one length test per export, was one per node
    var units_held = len(model.leaf_units) > 0
    # (lane w702) a multi-output regressor's moments are per target, written after the node loop
    # (`_rf_host_export_target_moments`): one test an export, nothing more in the loop
    var targets = len(model.target_scales)
    var node_moments_addr = 0 if targets > 0 else moments_addr
    if moments_addr != 0 and ((held and len(model.leaf_moments) != 2 * max(targets, 1) * model.n_nodes())
            or (units_held and len(model.leaf_units) != model.n_nodes())):
        raise Error("fitted RF node moments differ from export dimensions")
    for t in range(len(model.offsets)):
        op[unsafe_offset=t] = model.offsets[t]
    for i in range(model.n_nodes()):
        cp[unsafe_offset=i] = model.colid[i]
        tp[unsafe_offset=i] = model.quesval[i]
        lp[unsafe_offset=i] = model.left_child[i]
        if gains_addr != 0:
            # (lane w520-s4a) the split gain the importances read at their first read, in this node loop
            MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=gains_addr)[unsafe_offset=i] = (
                UInt64(0) if model.left_child[i] == -1 else forest_export_gain(model.metrics[i], Int(model.counts[i])))
        if node_moments_addr != 0:
            # (lane w520-s4a) tree_'s node moments, in this node loop (no pass over the data)
            forest_export_node_moments(node_moments_addr, i, Int(model.counts[i]), model.left_child[i] == -1,
                Int(model.leaf_units[i]) if units_held else -1, model.weight_scale, held,
                model.leaf_moments[2 * i] if held else Int64(0), model.leaf_moments[2 * i + 1] if held else Int64(0),
                model.label_scale)
    if targets > 0 and moments_addr != 0:
        _rf_host_export_target_moments(model, moments_addr)
    copy_forest_export_leaves(model.leaves, leaves_addr, 0)
    if counts_addr != 0:
        if len(model.counts) != model.n_nodes():
            raise Error("fitted RF node counts differ from export dimensions")
        unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts_addr),
                      src=model.counts.unsafe_ptr(), count=model.n_nodes())
        if len(model.leaf_units) > 0:
            if len(model.leaf_units) != model.n_nodes():
                raise Error("fitted RF leaf weight units differ from export dimensions")
            var units_addr = Int(model.leaf_units.unsafe_ptr())
            for t in range(len(model.offsets) - 1):  # driver-loop: over the fitted trees
                var base = Int(model.offsets[t])
                forest_export_tree_covers(units_addr + 4 * base, Int(model.offsets[t + 1]) - base, lp, counts_addr,
                                          base)
