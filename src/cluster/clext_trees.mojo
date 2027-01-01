# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KDTREE AND BALLTREE, the member's part (lane w738, 2026-12-23; the device column: lane w748, the same day): a
tree's settings from its NEW words, its build and its four queries over cluster/space_tree.mojo (the host column) or
cluster/space_tree_device.mojo (a GPU column), their admission in scikit-learn's words (1.9.1
sklearn/neighbors/_binary_tree.pxi.tp).

THE COLUMN RUNS THE TREE (`[DEVICE]`, the member entry's own parameter): a GPU library builds the tree and answers
every query on the device, a CPU library on the host's cores; the two are the same words (one body:
cluster/space_tree_cells.mojo). Each build and query function answers where it ran; a build or a query that ran on
another column than the one asked for is REFUSED (`_served`: a GPU request served on the host raises, it does not
answer), and the state keeps the words for the caller (`execution`, the attribute execution_).

WHAT THE HOST DOES FOR A GPU LIBRARY, all of it admission of the call, none of it the tree's work: the scan of X and of
a query for NaN and infinity (the family's one scan, core/host_finite_scan.mojo), the check and the total of
sample_weight (a constructor parameter), the metric's map from metric_params (d x d words), one copy of the query's
words, and the answer's lists; for a pair count the order of the caller's few radii, and for an exact kernel density
with sample_weight one more float32 total of the weights (the estimator's own word for it).

THE ROUTE of a query (cluster/space_tree_cells.mojo `tree_route_scan`): the tree is walked when a walk can pay, else
every row is read, on the same column. One rule for every column, from n, d, k and the leaf size. THE SCAN IS THE
BRUTE-FORCE ROUTE ITSELF where one exists (audit w748a): `tree_query` under a metric of the k-NN search runs that
search (the neighbours' own kernels, over the rows in the caller's order), and `tree_kernel_density` runs
KernelDensity's own sum, which is also the answer whenever atol = rtol = 0; the other queries read the root as one
leaf with the walk's own loop.

ON A GPU COLUMN THE TREE'S WORDS STAY ON THE DEVICE (cluster/space_tree_device.mojo, the registry of the trees'
device words): the build leaves them there and every query reads them there. The tree holds their handle, a plain
word, so `tree_release` drops them when a fit replaces the tree and when the member is freed.

METRIC. minkowski at p = 2 / 1 / infinity is euclidean / manhattan / chebyshev, as scikit-learn makes it. Weighted
minkowski, seuclidean and mahalanobis are the unweighted distance of rows moved once by one map
(neighbors/metric_space.mojo), the neighbours estimators' own form: the tree holds the moved rows, a query moves its
rows by the same map (on the column). The boolean metrics read a row as its nonzero pattern.

A query's answer is kept in the state until the caller has copied it (THE RESULT blocks, cluster/clext_words.mojo)."""
from std.math import isfinite
from std.memory import unsafe_memcpy
from cluster.clext_words import CX_KIND_BALLTREE, CX_METRIC_PERIODIC, CX_TREE_WORDS, cx_estimator_name
from cluster.neighbor_search import tree_rows_moved
from cluster.space_tree import (
    SpaceTree, TREE_R_EACH, TREE_R_ONE, TREE_RAN_DEVICE, TREE_RAN_HOST, space_tree_build, space_tree_density,
    space_tree_knn, space_tree_pairs, space_tree_radius, space_tree_scan_density, space_tree_scan_knn,
    space_tree_truth, tree_estimator_metric,
)
from cluster.space_tree_cells import (
    TREE_ASKS_PERIODIC, TREE_FORM_SCAN, TREE_METRIC_PD, TREE_METRIC_PERIODIC, space_tree_boolean, tree_levels,
    tree_route_scan,
)
from cluster.space_tree_device import (
    space_tree_build_device, space_tree_density_device, space_tree_index_device, space_tree_index_held_device,
    space_tree_knn_device, space_tree_pairs_device, space_tree_radius_device, space_tree_release_device,
    space_tree_scan_density_device, space_tree_scan_knn_device,
)
# lane w1024: the tree asked once whose answer stays on the device (`tree_asked`)
from cluster.clext_words import CX_KIND_KDTREE
from cluster.space_tree_device import (
    space_tree_knn_device_into, space_tree_lengths_device_into, space_tree_scan_knn_device_into,
    space_tree_within_device_handed,
)
from cluster.tree_ask import TREE_ASK_LENGTHS, TREE_ASK_NEAREST, TREE_ASK_PAIRS, TREE_ASK_WITHIN, TreeAsk
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.cluster_member_words import member_words_take_f32
from core.host_finite_scan import host_all_finite_f32
from core.host_predict_threads import host_list_ptr
from core.abi.abi_core import MemberCall
from core.member_dtypes import MEMBER_F32
from core.member_admit_words import member_value_error_finite
from core.member_history import fit_option
from kde.impl.neighbors.kernel_density import KDE_KERNEL_COSINE, KDE_KERNEL_GAUSSIAN, KDE_MIN_BANDWIDTH
from neighbors.impl.distance.detail.distance_cells import PD_HAVERSINE
from neighbors.impl.distance.detail.distance_ops import (
    DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_LINF, DIST_LP_UNEXPANDED,
)
from neighbors.metric_space import (
    MSPACE_FORM_MISSING_V, MSPACE_FORM_MISSING_VI, MSPACE_FORM_NONE, MSPACE_FORM_W, MetricSpace, metric_space_build,
    metric_space_take,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
#: the schema's codes of the two metrics that take a matrix (core/schema/cluster_ext.json, the neighbours' codes)
comptime _CODE_SEUCLIDEAN = 16
comptime _CODE_MAHALANOBIS = 17
#: float32's smallest normal and largest value; a larger power is infinity's, the chebyshev distance
comptime _P_MIN = 1.1754943508222875e-38
comptime _P_MAX = 3.4028234663852886e38

#: `TreeState.execution`'s words (the attribute execution_)
comptime TREE_EXEC_BUILD = 0   # 1: the tree was built on the column asked for
comptime TREE_EXEC_QUERY = 1   # 1: the last query ran on the column asked for
comptime TREE_EXEC_ROUTE = 2   # the last query's route: 0 the tree was walked, 1 every row was read
comptime TREE_EXEC_WORDS = 3


struct TreeState(Copyable, Movable, Defaultable):
    """One tree: its settings, the caller's rows and the structure over them; the last query's answer."""
    var leaf_size: Int
    var metric: Int
    var p: Float64
    var space: MetricSpace
    var weights: List[Float32]
    # the rows as given (`data`), and the tree of them
    var data: List[Float32]
    var tree: SpaceTree
    # the last query's answer: rows x cols distances and indices, row starts, counts, densities
    var queries: Int
    var width: Int
    var distances: List[Float32]
    var indices: List[Int64]
    var starts: List[Int32]
    var counts: List[Int64]
    var density: List[Float32]
    # TREE_EXEC_*: where the build and the last query ran, against the column asked for
    var execution: List[Int32]
    # every weight is a positive normal float32 (or there are none): what KernelDensity admits (`_estimator_sums`)
    var weights_plain: Bool
    # THE BRUTE-FORCE ROUTES' ROWS, in the caller's order and in the metric's space (`data` itself without a map):
    # with a map the host column keeps them here from the first scan query on; a GPU column keeps the rows on the
    # device, beside the tree's words, from the first scan query or exact density on (`_index_resident`). Dropped
    # with the tree (`tree_release`)
    var moved: List[Float32]

    def __init__(out self):
        self.leaf_size = 40
        self.metric = DIST_L2_SQRT_EXPANDED
        self.p = 2.0
        self.space = MetricSpace()
        self.weights = List[Float32]()
        self.data = List[Float32]()
        self.tree = SpaceTree()
        self.queries = 0
        self.width = 0
        self.distances = List[Float32]()
        self.indices = List[Int64]()
        self.starts = List[Int32]()
        self.counts = List[Int64]()
        self.density = List[Float32]()
        self.execution = List[Int32](length=TREE_EXEC_WORDS, fill=Int32(0))
        self.weights_plain = True
        self.moved = List[Float32]()

    def forget(mut self):
        """The last answer dropped (a new fit, or the next query)."""
        self.queries = 0
        self.width = 0
        self.distances = List[Float32]()
        self.indices = List[Int64]()
        self.starts = List[Int32]()
        self.counts = List[Int64]()
        self.density = List[Float32]()


@always_inline
def _asked[DEVICE: Bool]() -> Int:
    """The column a member of this library was asked for."""
    comptime if DEVICE:
        return TREE_RAN_DEVICE
    else:
        return TREE_RAN_HOST


def _served[DEVICE: Bool](kind: Int, what: String, where: Int) raises:
    """A build or a query that ran on another column than the one asked for is refused, never answered (AGENTS.md "A
    GPU request is never silently served on the CPU"): `where` is the word the body that did the work answered. One
    compare per call."""
    if where != _asked[DEVICE]():
        comptime if DEVICE:
            raise Error("RuntimeError: " + cx_estimator_name(kind) + "." + what + " was asked to run on the GPU and "
                + "ran on the CPU: refused (a GPU request is never served on the CPU)")
        else:
            raise Error("RuntimeError: " + cx_estimator_name(kind) + "." + what + " was asked to run on the CPU and "
                + "ran on the GPU: refused")


def _route(state: TreeState, k: Int) -> Bool:
    """A query's route, once per call: True reads every row (cluster/space_tree_cells.mojo `tree_route_scan`). A
    metric without a bound (Bray-Curtis, Dice, minkowski below p = 1) is always read row by row: a walk of it would
    read every leaf and judge every node for nothing."""
    return _scans(state.tree, k)


@always_inline
def _scans(t: SpaceTree, k: Int) -> Bool:
    """`_route` of a tree."""
    if t.form == TREE_FORM_SCAN:
        return True
    return tree_route_scan(t.n, t.d, k, t.leaf_size, t.levels)


def _ran[DEVICE: Bool](mut state: TreeState, kind: Int, what: String, where: Int, scan: Bool) raises:
    """The last query's execution words, after `_served`."""
    _served[DEVICE](kind, what, where)
    state.execution[TREE_EXEC_QUERY] = Int32(1)
    state.execution[TREE_EXEC_ROUTE] = Int32(1) if scan else Int32(0)


# ---------------------------------------------------------------- the settings


def tree_take(kind: Int, words: _F64P, count: Int) raises -> TreeState:
    """The settings of a tree's NEW words (cluster/clext_words.mojo). Once per construction."""
    comptime assert CX_METRIC_PERIODIC == TREE_METRIC_PERIODIC, "a tree's periodic metric word moved"
    var state = TreeState()
    state.leaf_size = Int(words[unsafe_offset=1])
    if state.leaf_size < 1:
        raise Error("ValueError: leaf_size must be greater than or equal to 1")
    var tail = count
    if words[unsafe_offset=4] != 0.0:
        if words[unsafe_offset=4] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a tree's sample_weight travels as its values")
        var held = Int(words[unsafe_offset=5]) * Int(words[unsafe_offset=6])
        var packed = (held + 1) // 2
        tail = count - packed
        if held < 1 or tail < CX_TREE_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a tree's sample_weight words end early")
        state.weights = member_words_take_f32(Int(words), tail, held)
    var code = Int(words[unsafe_offset=2])
    var missing = MSPACE_FORM_NONE
    if code == _CODE_SEUCLIDEAN:
        missing = MSPACE_FORM_MISSING_V
    elif code == _CODE_MAHALANOBIS:
        missing = MSPACE_FORM_MISSING_VI
    state.space = metric_space_take(words, tail, missing)
    state.p = words[unsafe_offset=3]
    if code == _CODE_SEUCLIDEAN or code == _CODE_MAHALANOBIS:
        code = DIST_L2_SQRT_EXPANDED  # the euclidean distance of the moved rows
    elif code == DIST_LP_UNEXPANDED:
        if not (state.p >= _P_MIN):
            raise Error("ValueError: p must be greater than 0 (at least 1.1754943508222875e-38, float32's smallest)")
        if state.p > _P_MAX and state.space.form == MSPACE_FORM_W:
            raise Error("TypeError: metric 'chebyshev' takes no weights: give 'w' with a finite p")
        code = tree_minkowski_code(state.p)
    state.metric = code
    return state^


def tree_minkowski_code(p: Float64) -> Int:
    """The metric of minkowski's power `p` (above 0): chebyshev beyond float32's range, euclidean at 2, manhattan at 1."""
    if p > _P_MAX:
        return DIST_LINF
    if p == 2.0:
        return DIST_L2_SQRT_EXPANDED
    if p == 1.0:
        return DIST_L1
    return DIST_LP_UNEXPANDED


# ---------------------------------------------------------------- the build


def _moved[DEVICE: Bool](space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map), moved on the column: cluster/neighbor_search.mojo's one body
    (lane w997: the statements moved there, so HDBSCAN's metric_params reads them without this estimator)."""
    return tree_rows_moved[DEVICE](space, rows, n, d)


def tree_build[DEVICE: Bool](mut state: TreeState, kind: Int, var rows: List[Float32], n: Int, d: Int) raises:
    """The tree of the `n` x `d` rows, which the state keeps as `data`, built on the column. Refused in
    scikit-learn's words before anything changes."""
    var name = cx_estimator_name(kind)
    if n < 1 or d < 1:
        raise Error("ValueError: X is an empty array")
    if not host_all_finite_f32(host_list_ptr(rows), n * d):
        raise Error(member_value_error_finite(name, "X"))
    var total = 0.0
    var plain = True
    if len(state.weights) > 0:
        if len(state.weights) != n:
            raise Error("ValueError: sample_weight.shape == (" + String(len(state.weights)) + ",), expected ("
                + String(n) + ",)!")
        for i in range(n):  # native data loop (the weights' one check and their total, once per build)
            var w = state.weights[i]
            if not (w >= Float32(0.0)) or not isfinite(w):
                raise Error("ValueError: sample_weight must hold finite, non-negative numbers")
            plain = plain and Float64(w) >= _P_MIN
            total += Float64(w)
    if state.metric == TREE_METRIC_PD + PD_HAVERSINE and d != 2:
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")
    # the map is made aside: a refused fit leaves the tree it had, with its own map
    var space = state.space.copy()
    metric_space_build(space, state.p, d, Int(rows.unsafe_ptr()))
    var ball = kind == CX_KIND_BALLTREE
    var built: SpaceTree
    comptime if DEVICE:
        # `data` stays as given: the device build reads the rows and makes a boolean metric's truth values itself
        if space.on():
            var held = _moved[DEVICE](space, rows, n, d)
            built = space_tree_build_device(held, n, d, ball, state.leaf_size, state.metric, Float32(state.p),
                                            state.weights)
        else:
            built = space_tree_build_device(rows, n, d, ball, state.leaf_size, state.metric, Float32(state.p),
                                            state.weights)
    else:
        var held: List[Float32]
        if space.on():
            held = _moved[DEVICE](space, rows, n, d)
        else:
            held = rows.copy()  # `data` stays as given: the tree reorders its own rows
            if space_tree_boolean(state.metric):
                space_tree_truth(held)  # the splits and the balls' centres are those of the truth values
        built = space_tree_build(held^, n, d, ball, state.leaf_size, state.metric, Float32(state.p), state.weights)
    _served[DEVICE](kind, "fit", built.built_on)
    built.weight_total = total
    state.forget()
    tree_release[DEVICE](state)  # the tree this fit replaces: its device words and its brute-force rows
    state.weights_plain = plain
    state.execution[TREE_EXEC_BUILD] = Int32(1)
    state.execution[TREE_EXEC_QUERY] = Int32(0)
    state.execution[TREE_EXEC_ROUTE] = Int32(0)
    state.space = space^
    state.tree = built^
    state.data = rows^


def tree_release[DEVICE: Bool](mut state: TreeState) raises:
    """What a tree holds beside its lists, dropped: on a GPU column its words on the device, the rows in the
    caller's order among them (cluster/space_tree_device.mojo: an entry named by a handle, which no destructor
    frees), on every column the moved rows of the scan route. Called when a fit replaces the tree and when the
    member is freed (cluster/clext_member.mojo MEMBER_OP_FREE). Once per tree."""
    state.moved = List[Float32]()
    comptime if DEVICE:
        space_tree_release_device(state.tree)


def _index_resident(state: TreeState) raises:
    """(A GPU column.) The tree's rows in the caller's order and in the metric's space on the device, for the
    brute-force routes (`space_tree_scan_knn_device`, `space_tree_scan_density_device`): put once, at the first
    query that takes one, and kept beside the tree's device words."""
    if space_tree_index_held_device(state.tree):
        return
    if state.space.on():
        var held = _moved[True](state.space, state.data, state.tree.n, state.tree.d)
        space_tree_index_device(state.tree, held)
    else:
        space_tree_index_device(state.tree, state.data)


def _estimator_sums(state: TreeState, kde_metric: Int, h: Float32) -> Bool:
    """Whether KernelDensity serves this tree's density sum, so that the exact sum is the estimator's own
    (cluster/space_tree_cells.mojo KERNEL DENSITY): a metric it has with the tree's meaning (`tree_estimator_metric`),
    rows it holds as given (no map from metric_params), weights and a bandwidth it admits (kde/impl/neighbors/
    kernel_density.mojo `kde_fit_validate`: positive normal weights, h of at least 2 ** -63). A few compares, once
    per call."""
    return kde_metric >= 0 and not state.space.on() and state.weights_plain and h >= KDE_MIN_BANDWIDTH


def tree_rows_of(address: Int, count: Int) -> List[Float32]:
    """The caller's float32 words, copied (a tree outlives the call that made it)."""
    var words = List[Float32](length=count, fill=Float32(0.0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=count)
    return words^


# ---------------------------------------------------------------- the queries


def _query_rows[DEVICE: Bool](state: TreeState, kind: Int, call: _Call) raises -> List[Float32]:
    """The query's rows, admitted, in the space the tree holds its own in."""
    var x = call[].x
    var name = cx_estimator_name(kind)
    if not x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as a dense host float32 view")
    if x.cols != state.tree.d:
        raise Error("ValueError: query data dimension must match training data dimension")
    if not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
        raise Error(member_value_error_finite(name, "X"))
    var rows = tree_rows_of(x.data, x.rows * x.cols)
    if state.space.on() and x.rows > 0:
        return _moved[DEVICE](state.space, rows, x.rows, x.cols)
    return rows^  # a boolean metric's cell reads each word as nonzero or not


def tree_query[DEVICE: Bool](mut state: TreeState, kind: Int, call: _Call) raises:
    """query(X, k, return_distance, dualtree, breadth_first, sort_results): option word [0] k. dualtree, breadth_first
    and sort_results name another order of the same work and reach no word: the answer is exact and sorted either
    way."""
    var k = Int(fit_option(call, 0))
    if k > state.tree.n:
        raise Error("ValueError: k must be less than or equal to the number of training points")
    if k < 1:
        raise Error("ValueError: k must be at least 1")
    var q = _query_rows[DEVICE](state, kind, call)
    var nq = call[].x.rows
    state.forget()
    var dist = List[Float32](length=max(nq * k, 1), fill=Float32(0.0))
    var ids = List[Int64](length=max(nq * k, 1), fill=Int64(0))
    var scan = _route(state, k)
    # THE SCAN ROUTE under a metric of the k-NN search IS that search (cluster/space_tree_cells.mojo THE ROUTE): the
    # neighbours' own brute-force kernels over the rows in the caller's order; a metric only pairwise_distances has
    # is read by the walk's leaf loop (the root as one leaf)
    var brute = scan and state.tree.metric < TREE_METRIC_PD
    var where = _asked[DEVICE]()
    if nq > 0 and brute:
        comptime if DEVICE:
            _index_resident(state)
            where = space_tree_scan_knn_device(state.tree, state.tree.metric, state.tree.p, q, nq, k, dist, ids)
        else:
            if state.space.on():
                if len(state.moved) == 0:
                    state.moved = _moved[DEVICE](state.space, state.data, state.tree.n, state.tree.d)
                where = space_tree_scan_knn(state.moved, state.tree.n, state.tree.d, state.tree.metric, state.tree.p,
                                            q, nq, k, dist, ids)
            else:
                where = space_tree_scan_knn(state.data, state.tree.n, state.tree.d, state.tree.metric, state.tree.p,
                                            q, nq, k, dist, ids)
    elif nq > 0:
        comptime if DEVICE:
            where = space_tree_knn_device(state.tree, scan, q, nq, k, dist, ids)
        else:
            where = space_tree_knn(state.tree, scan, q, nq, k, dist, ids)
    _ran[DEVICE](state, kind, "query", where, scan)
    state.queries = nq
    state.width = k
    state.distances = dist^
    state.indices = ids^


def _option_values(call: _Call, count_word: Int, tail: Int) raises -> List[Float32]:
    """The values of an array keyword, as the float32 the distances are compared in: option word `count_word` holds
    its count, the values follow the method's `tail` option words. A NaN stays one."""
    var count = Int(fit_option(call, count_word))
    if count < 0 or call[].param_count < tail + count:
        raise Error("mojolearn: internal error (please report it): a tree query's r values end early")
    var words = _F64P(unsafe_from_address=call[].params)
    var values = List[Float32](capacity=max(count, 1))
    for j in range(count):  # small-loop(the caller's radii)
        values.append(Float32(words[unsafe_offset=tail + j]))
    return values^


def _radii_refuse(r: List[Float32]) raises:
    for j in range(len(r)):  # small-loop(one radius a query)
        if r[j] != r[j]:
            raise Error("ValueError: Input r contains NaN.")


def tree_query_radius[DEVICE: Bool](mut state: TreeState, kind: Int, call: _Call) raises:
    """query_radius(X, r, return_distance, count_only, sort_results): option words [0] r is a number (1) or an array
    (2), [1] the number, [2] the array's count, [3] return_distance, [4] count_only, [5] sort_results, [6 ..] the
    array. The answer is one list of rows after another, row i's at starts[i] .. starts[i + 1]. return_distance 2, which only
    scipy.spatial's weighted pair count asks and only of a CPU library (a GPU library's asks `tree_asked`): the words the
    radius was compared with, squared for the euclidean distance."""
    var want_distance = fit_option(call, 3) != 0.0
    var compared = fit_option(call, 3) == 2.0
    comptime if DEVICE:
        if compared:
            raise Error("mojolearn: internal error (please report it): the words a radius is compared with are left on the device by tree_asked")
    var count_only = fit_option(call, 4) != 0.0
    var by_distance = fit_option(call, 5) != 0.0
    if count_only and want_distance:
        raise Error("ValueError: count_only and return_distance cannot both be true")
    if by_distance and not want_distance:
        raise Error("ValueError: return_distance must be True if sort_results is True")
    var nq = call[].x.rows
    var r: List[Float32]
    if fit_option(call, 0) == 1.0:
        r = [Float32(fit_option(call, 1))]
    else:
        r = _option_values(call, 2, 6)
        if len(r) != nq and len(r) != 1:
            raise Error("ValueError: r must be broadcastable to X.shape")
    _radii_refuse(r)
    var q = _query_rows[DEVICE](state, kind, call)
    state.forget()
    var counts = List[Int64](length=1, fill=Int64(0))
    var starts = List[Int32](length=1, fill=Int32(0))
    var ids = List[Int64](length=1, fill=Int64(0))
    var dist = List[Float32](length=1, fill=Float32(0.0))
    var scan = _route(state, 1)
    var mode = TREE_R_ONE if len(r) == 1 else TREE_R_EACH
    var where = _asked[DEVICE]()
    if nq > 0:
        comptime if DEVICE:
            where = space_tree_radius_device[DType.int64](state.tree, scan, q, nq, r, mode, not count_only,
                                                          want_distance, by_distance, counts, starts, ids, dist)
        else:
            where = space_tree_radius[DType.int64](state.tree, scan, q, nq, r, mode, not count_only, want_distance,
                                                   by_distance, counts, starts, ids, dist, compared)
    _ran[DEVICE](state, kind, "query_radius", where, scan)
    state.queries = nq
    if count_only:
        state.counts = counts^
        return
    # int32 row starts: NearestNeighbors.radius_neighbors' form
    state.width = Int(starts[nq])
    state.starts = starts^
    state.indices = ids^
    state.distances = dist^


def tree_two_point[DEVICE: Bool](mut state: TreeState, kind: Int, call: _Call) raises:
    """two_point_correlation(X, r, dualtree): option words [0] r is a number (1) or an array (2), [1] the number, [2]
    the array's count, [3 ..] the array. dualtree names another order of the same counts and reaches no word."""
    var r: List[Float32]
    if fit_option(call, 0) == 1.0:
        r = [Float32(fit_option(call, 1))]
    else:
        r = _option_values(call, 2, 3)
    var q = _query_rows[DEVICE](state, kind, call)
    var nq = call[].x.rows
    state.forget()
    var totals = List[Int64](length=max(len(r), 1), fill=Int64(0))
    var scan = _route(state, 1)
    var where = _asked[DEVICE]()
    if nq > 0 and len(r) > 0:
        comptime if DEVICE:
            where = space_tree_pairs_device(state.tree, scan, q, nq, r, totals)
        else:
            where = space_tree_pairs(state.tree, scan, q, nq, r, totals)
    _ran[DEVICE](state, kind, "two_point_correlation", where, scan)
    state.counts = totals^
    state.queries = len(r)


def tree_kernel_density[DEVICE: Bool](mut state: TreeState, kind: Int, call: _Call) raises:
    """kernel_density(X, h, kernel, atol, rtol, breadth_first, return_log): option words [0] h, [1] the kernel's code
    (KDE_KERNEL_*), [2] atol, [3] rtol, [5] return_log. breadth_first names another order of the same walk and
    reaches no word: what is left out does not depend on the order (cluster/space_tree_cells.mojo KERNEL DENSITY)."""
    var h = Float32(fit_option(call, 0))
    if not (h > Float32(0.0)) or not isfinite(h):
        raise Error("ValueError: h must be a positive, finite number")
    var kernel = Int(fit_option(call, 1))
    if kernel < KDE_KERNEL_GAUSSIAN or kernel > KDE_KERNEL_COSINE:
        raise Error("mojolearn: internal error (please report it): kernel code " + String(kernel) + " is not published")
    var q = _query_rows[DEVICE](state, kind, call)
    var nq = call[].x.rows
    var answer = List[Float32](length=max(nq, 1), fill=Float32(0.0))
    var scan = _route(state, 1)
    var atol = fit_option(call, 2)
    var rtol = fit_option(call, 3)
    var return_log = fit_option(call, 5) != 0.0
    # THE EXACT SUM (cluster/space_tree_cells.mojo KERNEL DENSITY): with no tolerance, and on the scan route (which
    # cuts nothing), the answer is KernelDensity's own sum in the estimator's order, wherever the estimator serves
    # the request; with a tolerance on a tree that is walked, the walk's sum within that tolerance
    var kde_metric = tree_estimator_metric(state.tree.form)
    var exact = (scan or (atol == 0.0 and rtol == 0.0)) and _estimator_sums(state, kde_metric, h)
    var where = _asked[DEVICE]()
    if nq > 0 and exact:
        comptime if DEVICE:
            _index_resident(state)
            where = space_tree_scan_density_device(state.tree, state.weights, kde_metric, q, nq, h, kernel, return_log,
                                                   answer)
        else:
            where = space_tree_scan_density(state.data, state.weights, state.tree.n, state.tree.d, kde_metric, q, nq,
                                            h, kernel, return_log, answer)
    elif nq > 0:
        comptime if DEVICE:
            where = space_tree_density_device(state.tree, scan, q, nq, h, kernel, atol, rtol, return_log, answer)
        else:
            where = space_tree_density(state.tree, scan, q, nq, h, kernel, atol, rtol, return_log, answer)
    state.forget()
    _ran[DEVICE](state, kind, "kernel_density", where, scan or exact)
    state.density = answer^
    state.queries = nq


# ---------------------------------------------------------------- one question to a tree nobody keeps


def tree_asked(mut ask: TreeAsk) raises:
    """A K-D TREE OVER ROWS OF THE DEVICE, ASKED ONCE, ITS ANSWER LEFT THERE (lane w1024; cluster/tree_ask.mojo, the
    question's words and who owns the answer's slots): scipy.spatial's tree functions over an array lent on the device,
    through cluster/seam_tree_asked.mojo. The member's build, routes and walks (`tree_build`, `_route`, `tree_query`,
    `tree_query_radius`, `tree_two_point`) without its state: the tree's own words are not brought down, the queries are
    read where they are, and no part of the answer comes to host memory (a radius answer's total does, which sizes its
    slots). The caller admitted the rows, the queries, p >= 1 and the leaf size; a NaN radius is refused here in
    `tree_query_radius`' words. The tree is dropped whichever way the question ends.

    k nearest on the scan route IS the brute-force search, as `tree_query`'s is, its answer left on the device
    (`space_tree_scan_knn_device_into`), and no tree is built for it: it would not be read. The periodic distance, which that
    search has not, is read by the walk's own loop, the root as one leaf.

    A GPU library's alone: a CPU library is lent no array on a device."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        if ask.n < 1 or ask.nq < 1 or ask.d < 1:
            raise Error("mojolearn: internal error (please report it): a tree asked on the device needs rows and queries")
        if ask.what == TREE_ASK_WITHIN or ask.what == TREE_ASK_LENGTHS:
            _radii_refuse(ask.radii)
        var metric = TREE_METRIC_PERIODIC if ask.periodic else tree_minkowski_code(ask.p)
        var nearest = ask.what == TREE_ASK_NEAREST
        if nearest and not ask.periodic and tree_route_scan(ask.n, ask.d, ask.k, ask.leaf_size,
                                                            tree_levels(ask.n, ask.leaf_size)):
            _served[True](CX_KIND_KDTREE, "query", space_tree_scan_knn_device_into(
                ask.rows, ask.n, ask.d, metric, Float32(ask.p), ask.queries, ask.nq, ask.k, ask.distances, ask.ids))
            return
        var none = List[Float32]()
        var tree = space_tree_build_device(none, ask.n, ask.d, False, ask.leaf_size, metric, Float32(ask.p), none,
                                           ask.rows, False)
        try:
            _served[True](CX_KIND_KDTREE, "fit", tree.built_on)
            var scan = _scans(tree, ask.k if nearest else 1)
            var few = len(ask.radii) if ask.radii_word == 0 else ask.radii_count
            var mode = TREE_R_ONE if few == 1 else TREE_R_EACH
            if nearest:
                _served[True](CX_KIND_KDTREE, "query", space_tree_knn_device_into[
                    DType.int32, TREE_ASKS_PERIODIC, False](
                    tree, scan, ask.queries, ask.nq, ask.k, False, ask.distances, ask.ids))
            elif ask.what == TREE_ASK_WITHIN:
                var starts = 0
                var ids = 0
                var distances = 0
                ask.pairs = space_tree_within_device_handed(
                    tree, scan, ask.queries, ask.nq, ask.radii, mode, ask.want_distance, sequence_ctx(), starts, ids,
                    distances, ask.compared, ask.radii_word)
                ask.starts = starts
                ask.ids = ids
                ask.distances = distances
                ask.made = True
            elif ask.what == TREE_ASK_LENGTHS:
                _served[True](CX_KIND_KDTREE, "query_radius", space_tree_lengths_device_into(
                    tree, scan, ask.queries, ask.nq, ask.radii, mode, ask.counts, ask.radii_word))
            elif ask.what == TREE_ASK_PAIRS:
                var unread = List[Int64]()
                _served[True](CX_KIND_KDTREE, "two_point_correlation", space_tree_pairs_device(
                    tree, scan, none, ask.nq, ask.radii, unread, ask.queries, ask.counts, ask.radii_word, ask.ranks_word,
                    ask.radii_count))
            else:
                raise Error("mojolearn: internal error (please report it): a tree answers no question " + String(ask.what))
        finally:
            space_tree_release_device(tree)


# ---------------------------------------------------------------- the names


comptime _KD_METRICS: StaticString = "euclidean l2 minkowski p manhattan cityblock l1 chebyshev infinity"
comptime _BALL_MORE: StaticString = " seuclidean mahalanobis hamming canberra braycurtis jaccard dice rogerstanimoto russellrao sokalmichener sokalsneath haversine"


def tree_metric_names(kind: Int) -> List[UInt8]:
    """valid_metrics: the names, each NUL-ended (KDTree.valid_metrics, BallTree.valid_metrics; scikit-learn's own
    lists but 'pyfunc', a Python callable, which nothing here can run)."""
    var text = String(_KD_METRICS)
    if kind == CX_KIND_BALLTREE:
        text += String(_BALL_MORE)
    var bytes = List[UInt8](capacity=text.byte_length() + 1)
    var raw = text.as_bytes()
    for b in range(len(raw)):  # small-loop(a short text, once per read)
        bytes.append(UInt8(0) if raw[b] == UInt8(32) else raw[b])
    bytes.append(UInt8(0))
    return bytes^
