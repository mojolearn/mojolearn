# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CLUSTER_EXT family as MEMBERS (core/member_abi.mojo; lane w738, 2026-12-23): scikit-learn 1.9.1's
NeighborhoodComponentsAnalysis (kind 0), KDTree (1), BallTree (2), SpectralCoclustering (3) and SpectralBiclustering
(4), on the column the route names.

One entry, `clext_member_v1[DEVICE]`, routed by the C library (cluster/member_route_rows_clext.mojo): DEVICE False the
host column, True the device column. Every kind runs its numerical steps on the column: the trees' build and queries
(cluster/clext_trees.mojo; lane w748: a GPU library builds and searches the tree on the device, and a tree's
execution_ words say so), NCA (cluster/nca_run.mojo), the biclusterings (cluster/clext_biclusters.mojo). No Python.

MEMBER_OP_NEW parameters, the blocks and the queries: cluster/clext_words.mojo.

Views: X dense host float32 n x d, scanned for NaN and infinity here; y (NCA) the core's int32 class codes, one a row,
`call.classes` their count.

FIT option word 0 (MEMBER_FIT_OPTIONS; NCA only): warm_start. A fitted state's components_ start the next fit.

The operations: FIT, TRANSFORM (NCA: X components_', n x components float32), PREDICT with MEMBER_FAMILY_QUERY (the
trees' and the biclusterings' queries, their answers read from the RESULT blocks), OUTPUTS, EXPORT, IMPORT,
CAPABILITIES, FREE.

The fitted state is OWNED here, in a process-wide store of fixed chunks (core/member_store.mojo). A tree's import
builds the tree again from its rows: the build depends on nothing else."""
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_GIL_FREE, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FAMILY_QUERY, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_admit_words import member_value_error_finite
from core.member_history import history_asked
from core.member_store import MemberStore
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.cluster_member_words import member_words_take_f32
from core.host_finite_scan import host_all_finite_f32
from core.host_predict_threads import host_list_ptr
from cluster.clext_biclusters import (
    BiclusterState, bicluster_indicators, bicluster_labels_of, bicluster_positions, bicluster_state_fit,
    bicluster_submatrix, bicluster_take,
)
from cluster.clext_trees import (
    TREE_EXEC_WORDS, TreeState, tree_build, tree_kernel_density, tree_metric_names, tree_query, tree_query_radius,
    tree_release, tree_rows_of, tree_take, tree_two_point,
)
from cluster.clext_words import (
    CX_BLOCK_COLUMN_COUNT, CX_BLOCK_COLUMN_INDICES, CX_BLOCK_COLUMNS, CX_BLOCK_COUNTS, CX_BLOCK_DENSITY,
    CX_BLOCK_DISTANCES, CX_BLOCK_EXECUTION, CX_BLOCK_FIRST, CX_BLOCK_INDICES, CX_BLOCK_ORDER, CX_BLOCK_ROW_COUNT,
    CX_BLOCK_ROW_INDICES, CX_BLOCK_ROWS, CX_BLOCK_SECOND, CX_BLOCK_STARTS, CX_BLOCK_SUBMATRIX, CX_BLOCK_VALID_METRICS,
    CX_KIND_NCA, CX_KINDS, CX_NCA_WORDS, CX_QUERY_DENSITY, CX_QUERY_INDICES, CX_QUERY_KNN, CX_QUERY_RADIUS, CX_QUERY_SHAPE,
    CX_QUERY_SUBMATRIX, CX_QUERY_TWO_POINT, CX_SCALARS, cx_estimator_name, cx_is_tree, cx_param_words,
)
from cluster.nca_run import NCA_INIT_ARRAY, nca_fit, nca_start, nca_transform

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _FIT_OPTION_WARM = 0


struct CxMemberSlot(Copyable, Movable, Defaultable):
    var words: List[Float64]
    var fitted: Bool
    var scalars: List[Float64]
    # NCA: the init array given, and components_
    var start: List[Float32]
    var components: List[Float32]
    var tree: TreeState
    var biclusters: BiclusterState
    # valid_metrics' bytes, made at its first read
    var names: List[UInt8]

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.scalars = List[Float64](length=CX_SCALARS, fill=0.0)
        self.start = List[Float32]()
        self.components = List[Float32]()
        self.tree = TreeState()
        self.biclusters = BiclusterState()
        self.names = List[UInt8]()

    def kind(self) -> Int:
        return Int(self.words[0])


# V3 (2026-12-28): a struct the slot holds changed layout; name and version move together
# V4 (2026-12-29, the merge of lanes w1101 and w1103): a struct the slot holds changed layout; name and version move together
comptime _STORE = MemberStore[CxMemberSlot, "MojolearnClusterExtMemberStoreV4", 4,"CLUSTER_EXT", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[CxMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


from core.member_refusals import member_dense_f32 as _dense, member_not_fitted as _not_fitted


def _finite(m: MemberMatrix, what: String, estimator: String) raises:
    if not host_all_finite_f32(_F32P(unsafe_from_address=m.data), m.rows * m.cols):
        raise Error(member_value_error_finite(estimator, what))


# ---------------------------------------------------------------- NEW


def _new(call: _Call) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ClusterExt member takes its kind's parameter words")
    var source = _F64P(unsafe_from_address=call[].params)
    var kind = Int(source[unsafe_offset=0])
    if Float64(kind) != source[unsafe_offset=0] or kind < 0 or kind >= CX_KINDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: ClusterExt member kind " + String(source[unsafe_offset=0]) + " is not published")
    var fixed = cx_param_words(kind)
    var total = call[].param_count
    if total < fixed:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + cx_estimator_name(kind) + " member takes " + String(fixed) + " parameter words")
    var state = CxMemberSlot()
    state.words = List[Float64](length=fixed, fill=0.0)
    for k in range(fixed):  # small-loop(the kind's parameter words)
        state.words[k] = source[unsafe_offset=k]
    if cx_is_tree(kind):
        state.tree = tree_take(kind, source, total)
    elif kind != CX_KIND_NCA:
        state.biclusters = bicluster_take(kind, source, total)
    elif Int(source[unsafe_offset=1]) == NCA_INIT_ARRAY:
        var held = Int(source[unsafe_offset=3]) * Int(source[unsafe_offset=4])
        if source[unsafe_offset=2] != 1.0 or held < 1 or total < CX_NCA_WORDS + (held + 1) // 2:
            raise Error("ValueError: NeighborhoodComponentsAnalysis: init must be a matrix of n_components rows and "
                + "n_features columns")
        state.start = member_words_take_f32(Int(source), CX_NCA_WORDS, held)
    call[].state = _STORE.mint(state^)


# ---------------------------------------------------------------- FIT


def _nca_fit[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    """NeighborhoodComponentsAnalysis.fit: scikit-learn's checks in its order and words, the start, the L-BFGS."""
    var estimator = cx_estimator_name(CX_KIND_NCA)
    var x = call[].x
    _dense(x, "X", estimator)
    var n = x.rows
    var d = x.cols
    if n < 2 or d < 1:
        raise Error("ValueError: Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", " + String(d)
            + ")) while a minimum of 2 is required by " + estimator + ".")
    var y = call[].y
    if not y.given():
        raise Error("ValueError: " + estimator + " requires y to be passed, but the target y is None.")
    if y.rows != n:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(n) + ", "
            + String(y.rows) + "]")
    if not y.dense_host(MEMBER_I32) or y.cols != 1:
        raise Error("TypeError: a " + estimator + " member reads y as the core's int32 class codes, one a row")
    _finite(x, "X", estimator)
    var w = slot[].words.copy()
    var asked = Int(w[5])
    if asked > d:
        raise Error("ValueError: The preferred dimensionality of the projected space `n_components` (" + String(asked)
            + ") cannot be greater than the given data dimensionality (" + String(d) + ")!")
    var warm = history_asked(call, _FIT_OPTION_WARM) and slot[].fitted
    if warm and Int(slot[].scalars[0]) != d:
        raise Error("ValueError: The new inputs dimensionality (" + String(d) + ") does not match the input "
            + "dimensionality of the previously learned transformation (" + String(Int(slot[].scalars[0])) + ").")
    var init = Int(w[1])
    var nc = asked if asked > 0 else d
    if init == NCA_INIT_ARRAY:
        var rows = Int(w[3])
        var cols = Int(w[4])
        if not host_all_finite_f32(host_list_ptr(slot[].start), rows * cols):
            raise Error("ValueError: Input contains NaN or infinity.")
        if cols != d:
            raise Error("ValueError: The input dimensionality (" + String(cols) + ") of the given linear "
                + "transformation `init` must match the dimensionality of the given inputs `X` (" + String(d) + ").")
        if rows > cols:
            raise Error("ValueError: The output dimensionality (" + String(rows) + ") of the given linear "
                + "transformation `init` cannot be greater than its input dimensionality (" + String(cols) + ").")
        if asked > 0 and asked != rows:
            raise Error("ValueError: The preferred dimensionality of the projected space `n_components` ("
                + String(asked) + ") does not match the output dimensionality of the given linear transformation "
                + "`init` (" + String(rows) + ")!")
        nc = rows
    var codes = bicluster_labels_of(y.data, n)
    var theta: List[Float32]
    if warm:
        nc = Int(slot[].scalars[1])
        theta = slot[].components.copy()
    elif init == NCA_INIT_ARRAY:
        theta = slot[].start.copy()
    else:
        theta = nca_start(call[].route, x.data, codes, n, d, call[].classes, nc, init, UInt32(Int(w[8])))
    var steps = nca_fit[DEVICE](x.data, codes, n, d, nc, Int(w[6]), Float32(w[7]), theta)
    slot[].components = theta^
    # n_iter_ as scikit-learn counts it: its first evaluation sets it to 1, and every iteration adds one
    slot[].scalars = [Float64(d), Float64(nc), Float64(call[].classes), Float64(steps + 1)]
    slot[].fitted = True


def _tree_scalars(slot: _Slot):
    slot[].scalars = [Float64(slot[].tree.tree.n), Float64(slot[].tree.tree.d), Float64(slot[].tree.tree.nodes),
                      Float64(slot[].tree.tree.levels)]


def _bicluster_scalars(slot: _Slot):
    slot[].scalars = [Float64(slot[].biclusters.rows), Float64(slot[].biclusters.columns),
                      Float64(slot[].biclusters.row_clusters), Float64(slot[].biclusters.column_clusters)]


def _fit[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = cx_estimator_name(kind)
    if call[].row_index.rows > 0:
        raise Error("mojolearn: internal error (please report it): a " + estimator + " member takes no row index (the caller gathers the rows)")
    if call[].weights.rows > 0:
        raise Error("TypeError: " + estimator + ".fit() got an unexpected keyword argument 'sample_weight'")
    if call[].fit_output != 0 and (kind != CX_KIND_NCA or call[].fit_output != MEMBER_OP_TRANSFORM):
        member_unsupported(estimator, call[].fit_output)
    if kind == CX_KIND_NCA:
        _nca_fit[DEVICE](slot, call)
        if call[].fit_output == MEMBER_OP_TRANSFORM:
            _transform[DEVICE](slot, call)
        return
    if cx_is_tree(kind):
        var x = call[].x
        _dense(x, "X", estimator)
        tree_build[DEVICE](slot[].tree, kind, tree_rows_of(x.data, x.rows * x.cols), x.rows, x.cols)
        _tree_scalars(slot)
    else:
        bicluster_state_fit[DEVICE](slot[].biclusters, kind, call)
        _bicluster_scalars(slot)
    slot[].fitted = True


# ---------------------------------------------------------------- TRANSFORM and the queries


def _transform[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = cx_estimator_name(kind)
    if kind != CX_KIND_NCA:
        member_unsupported(estimator, MEMBER_OP_TRANSFORM)
    if not slot[].fitted:
        _not_fitted(estimator)
    var x = call[].x
    _dense(x, "X", estimator)
    var d = Int(slot[].scalars[0])
    var nc = Int(slot[].scalars[1])
    if x.cols != d:
        raise Error("ValueError: X has " + String(x.cols) + " features, but " + estimator + " is expecting "
            + String(d) + " features as input.")
    _finite(x, "X", estimator)
    var dst = call[].dst
    if (not dst.given() or dst.home != 0 or dst.stride != dst.cols or dst.offset != 0 or dst.rows != x.rows
            or dst.cols != nc or dst.dtype != MEMBER_F32):
        raise Error("ValueError: the " + estimator + " transform buffer is a dense host float32 view of "
            + String(x.rows) + " x " + String(nc))
    nca_transform[DEVICE](x.data, slot[].components, x.rows, d, nc, dst.data)


def _query[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = cx_estimator_name(kind)
    var asked = call[].block
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0 or kind == CX_KIND_NCA:
        member_unsupported(estimator, MEMBER_OP_PREDICT)
    if not slot[].fitted:
        _not_fitted(estimator)
    if cx_is_tree(kind):
        if asked == CX_QUERY_KNN:
            tree_query[DEVICE](slot[].tree, kind, call)
            return
        if asked == CX_QUERY_RADIUS:
            tree_query_radius[DEVICE](slot[].tree, kind, call)
            return
        if asked == CX_QUERY_TWO_POINT:
            tree_two_point[DEVICE](slot[].tree, kind, call)
            return
        if asked == CX_QUERY_DENSITY:
            tree_kernel_density[DEVICE](slot[].tree, kind, call)
            return
    elif asked == CX_QUERY_INDICES or asked == CX_QUERY_SHAPE:
        bicluster_positions(slot[].biclusters, kind, call)
        return
    elif asked == CX_QUERY_SUBMATRIX:
        bicluster_submatrix(slot[].biclusters, kind, call)
        return
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no query " + String(asked))


# ---------------------------------------------------------------- EXPORT / IMPORT / OUTPUTS


def _f32_view(words: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    return MemberMatrix(Int(words.unsafe_ptr()), rows, cols)


def _i64_view(words: List[Int64], cols: Int) -> MemberMatrix:
    return MemberMatrix(Int(words.unsafe_ptr()), 1, cols, MEMBER_I64)


def _tree_block(slot: _Slot, call: _Call, block: Int) -> Bool:
    ref t = slot[].tree
    if block == CX_BLOCK_FIRST:
        call[].dst = _f32_view(t.data, t.tree.n, t.tree.d)
    elif block == CX_BLOCK_DISTANCES:
        # query: queries x k; query_radius: one run of every query's rows
        call[].dst = _f32_view(t.distances, 1, t.width) if len(t.starts) > 0 else _f32_view(
            t.distances, t.queries, t.width)
    elif block == CX_BLOCK_INDICES:
        call[].dst = _i64_view(t.indices, t.width) if len(t.starts) > 0 else MemberMatrix(
            Int(t.indices.unsafe_ptr()), t.queries, t.width, MEMBER_I64)
    elif block == CX_BLOCK_STARTS:
        call[].dst = MemberMatrix(Int(t.starts.unsafe_ptr()), 1, len(t.starts), MEMBER_I32)
    elif block == CX_BLOCK_ORDER:
        # the first n words of the tree's int32 words (cluster/space_tree_cells.mojo THE TREE'S WORDS)
        call[].dst = MemberMatrix(Int(t.tree.ints.unsafe_ptr()), 1, t.tree.n, MEMBER_I32)
    elif block == CX_BLOCK_EXECUTION:
        call[].dst = MemberMatrix(Int(t.execution.unsafe_ptr()), 1, TREE_EXEC_WORDS, MEMBER_I32)
    elif block == CX_BLOCK_COUNTS:
        call[].dst = _i64_view(t.counts, t.queries)
    elif block == CX_BLOCK_DENSITY:
        call[].dst = _f32_view(t.density, 1, t.queries)
    else:
        return False
    return True


def _bicluster_block(slot: _Slot, call: _Call, block: Int) -> Bool:
    ref b = slot[].biclusters
    if block == CX_BLOCK_FIRST:
        call[].dst = MemberMatrix(Int(b.row_labels.unsafe_ptr()), 1, b.rows, MEMBER_I32)
    elif block == CX_BLOCK_SECOND:
        call[].dst = MemberMatrix(Int(b.column_labels.unsafe_ptr()), 1, b.columns, MEMBER_I32)
    elif block == CX_BLOCK_ROWS or block == CX_BLOCK_COLUMNS:
        var of_rows = block == CX_BLOCK_ROWS
        var count = bicluster_indicators(b, slot[].kind(), of_rows)
        call[].dst = _f32_view(b.shown, count, b.rows if of_rows else b.columns)
    elif block == CX_BLOCK_ROW_INDICES:
        call[].dst = _i64_view(b.row_indices, len(b.row_indices))
    elif block == CX_BLOCK_COLUMN_INDICES:
        call[].dst = _i64_view(b.column_indices, len(b.column_indices))
    elif block == CX_BLOCK_ROW_COUNT:
        call[].dst = _i64_view(b.extents, 1)
    elif block == CX_BLOCK_COLUMN_COUNT:
        call[].dst = MemberMatrix(Int(b.extents.unsafe_ptr()) + 8, 1, 1, MEMBER_I64)
    elif block == CX_BLOCK_SUBMATRIX:
        call[].dst = _f32_view(b.submatrix, len(b.row_indices), len(b.column_indices))
    else:
        return False
    return True


def _export(slot: _Slot, call: _Call) raises:
    var kind = slot[].kind()
    var estimator = cx_estimator_name(kind)
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    var block = call[].block
    var tree = cx_is_tree(kind)
    if tree and not by_index and block == CX_BLOCK_VALID_METRICS:
        if len(slot[].names) == 0:
            slot[].names = tree_metric_names(kind)
        call[].dst = MemberMatrix(Int(slot[].names.unsafe_ptr()), 1, len(slot[].names), MEMBER_U8)
        return
    if not slot[].fitted:
        _not_fitted(estimator)
    # by index: SCALARS, then the kind's fitted blocks
    var blocks = 2 if tree or kind == CX_KIND_NCA else 3
    if by_index:
        if block < 0 or block >= blocks:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block index " + String(block))
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, CX_SCALARS, MEMBER_F64)
    else:
        var held = False
        if tree:
            held = _tree_block(slot, call, block)
        elif kind != CX_KIND_NCA:
            held = _bicluster_block(slot, call, block)
        elif block == CX_BLOCK_FIRST:
            call[].dst = _f32_view(slot[].components, Int(slot[].scalars[1]), Int(slot[].scalars[0]))
            held = True
        if not held:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = blocks


def _import[DEVICE: Bool](slot: _Slot, call: _Call) raises:
    """The fitted state from its saved blocks; the last (MEMBER_IMPORT_DONE) checks them against each other, and
    builds a tree over its rows (on the column, as a fit does)."""
    var kind = slot[].kind()
    var estimator = cx_estimator_name(kind)
    var block = call[].block
    var x = call[].x
    var size = x.rows * x.cols
    slot[].fitted = False
    if block == MEMBER_BLOCK_SCALARS:
        if not x.dense_host(MEMBER_F64) or size != CX_SCALARS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + estimator + " scalars block is " + String(CX_SCALARS)
                + " host float64 words")
        var given = _F64P(unsafe_from_address=x.data)
        for i in range(CX_SCALARS):  # small-loop(the four scalars)
            slot[].scalars[i] = given[unsafe_offset=i]
    elif block == CX_BLOCK_FIRST or block == CX_BLOCK_SECOND:
        if kind == CX_KIND_NCA or cx_is_tree(kind):
            if block == CX_BLOCK_SECOND or not x.dense_host(MEMBER_F32):
                raise Error("TypeError: a " + estimator + " member reads one fitted block, a dense host float32 view")
            if kind == CX_KIND_NCA:
                slot[].components = tree_rows_of(x.data, size)
            else:
                slot[].tree.data = tree_rows_of(x.data, size)
        else:
            if not x.dense_host(MEMBER_I32):
                raise Error("TypeError: a " + estimator + " member reads its labels as a dense host int32 view")
            if block == CX_BLOCK_FIRST:
                slot[].biclusters.row_labels = bicluster_labels_of(x.data, size)
            else:
                slot[].biclusters.column_labels = bicluster_labels_of(x.data, size)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + estimator + " member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var a = Int(slot[].scalars[0])
    var b = Int(slot[].scalars[1])
    var whole = a >= 1 and b >= 1
    if whole and kind == CX_KIND_NCA:
        whole = len(slot[].components) == a * b
    elif whole and cx_is_tree(kind):
        whole = len(slot[].tree.data) == a * b
        if whole:
            var rows = List[Float32]()
            swap(rows, slot[].tree.data)
            tree_build[DEVICE](slot[].tree, kind, rows^, a, b)
            _tree_scalars(slot)
    elif whole:
        whole = (len(slot[].biclusters.row_labels) == a and len(slot[].biclusters.column_labels) == b
                 and Int(slot[].scalars[2]) == slot[].biclusters.row_clusters
                 and Int(slot[].scalars[3]) == slot[].biclusters.column_clusters)
        if whole:
            slot[].biclusters.forget()
            slot[].biclusters.rows = a
            slot[].biclusters.columns = b
    if not whole:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted " + estimator + " state needs its scalars and its fitted blocks, of the "
            + "fitted sizes")
    slot[].fitted = True


def _outputs(call: _Call) raises:
    """The width of transform: the fitted components, or before a fit the components that fit will have."""
    var kind = CX_KIND_NCA
    var width = call[].x.cols
    if call[].state != 0:
        var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        kind = slot[].kind()
        if kind == CX_KIND_NCA:
            if slot[].fitted:
                width = Int(slot[].scalars[1])
            elif Int(slot[].words[1]) == NCA_INIT_ARRAY:
                width = Int(slot[].words[3])
            elif slot[].words[5] > 0.0:
                width = Int(slot[].words[5])
    if kind != CX_KIND_NCA or call[].flags != MEMBER_OP_TRANSFORM:
        member_unsupported(cx_estimator_name(kind), call[].flags & 255)
    call[].out_cols = width
    call[].out_dtype = MEMBER_F32


def _capabilities() -> Int:
    # MEMBER_GIL_FREE: no member operation touches CPython; the store has its lock, the runs reach only per-call words
    # and the entries' own process contexts (used under the device-work lock the caller takes)
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
            | MEMBER_GIL_FREE)


def _clext_member[DEVICE: Bool](operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _capabilities()
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        var gone = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        # audit w748a: a tree's device words are an entry of the trees' registry, named by a handle: no destructor
        # drops them (cluster/clext_trees.mojo `tree_release`; nothing on the CPU column but one empty list)
        tree_release[DEVICE](gone.tree)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit[DEVICE](slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        _transform[DEVICE](slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _query[DEVICE](slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import[DEVICE](slot, call)
    else:
        member_unsupported(cx_estimator_name(slot[].kind()), operation)
    return 0


def clext_member_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the CLUSTER_EXT family (schema `MEMBER_ABI`) on the column DEVICE names."""
    try:
        var word = _clext_member[DEVICE](operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
