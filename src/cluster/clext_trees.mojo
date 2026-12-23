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
words, and the answer's lists.

THE ROUTE of a query (cluster/space_tree_cells.mojo `tree_route_scan`): the tree is walked when a walk can pay, else
every row is read in the tree's order with the same cells, on the same column. One rule for every column, from n, d,
k and the leaf size.

METRIC. minkowski at p = 2 / 1 / infinity is euclidean / manhattan / chebyshev, as scikit-learn makes it. Weighted
minkowski, seuclidean and mahalanobis are the unweighted distance of rows moved once by one map
(neighbors/metric_space.mojo), the neighbours estimators' own form: the tree holds the moved rows, a query moves its
rows by the same map (on the column). The boolean metrics read a row as its nonzero pattern.

A query's answer is kept in the state until the caller has copied it (THE RESULT blocks, cluster/clext_words.mojo)."""
from std.math import isfinite
from std.memory import unsafe_memcpy
from cluster.clext_words import CX_KIND_BALLTREE, CX_TREE_WORDS, cx_estimator_name
from cluster.space_tree import (
    SpaceTree, TREE_R_EACH, TREE_R_ONE, TREE_RAN_DEVICE, TREE_RAN_HOST, space_tree_build, space_tree_density,
    space_tree_knn, space_tree_pairs, space_tree_radius, space_tree_truth,
)
from cluster.space_tree_cells import TREE_FORM_SCAN, TREE_METRIC_PD, space_tree_boolean, tree_route_scan
from cluster.space_tree_device import (
    space_tree_build_device, space_tree_density_device, space_tree_knn_device, space_tree_pairs_device,
    space_tree_radius_device, tree_moved_device,
)
from core.cluster_member_words import member_words_take_f32
from core.host_finite_scan import host_all_finite_f32
from core.host_predict_threads import host_list_ptr
from core.member_abi import MemberCall, MEMBER_F32
from core.member_admit_words import member_value_error_finite
from core.member_history import fit_option
from kde.impl.neighbors.kernel_density import KDE_KERNEL_COSINE, KDE_KERNEL_GAUSSIAN
from neighbors.impl.distance.detail.distance_cells import PD_HAVERSINE
from neighbors.impl.distance.detail.distance_ops import (
    DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_LINF, DIST_LP_UNEXPANDED,
)
from neighbors.metric_space import (
    MSPACE_FORM_MISSING_V, MSPACE_FORM_MISSING_VI, MSPACE_FORM_NONE, MSPACE_FORM_W, MetricSpace, metric_space_build,
    metric_space_host, metric_space_overflow, metric_space_take,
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
    if state.tree.form == TREE_FORM_SCAN:
        return True
    return tree_route_scan(state.tree.n, state.tree.d, k, state.leaf_size, state.tree.levels)


def _ran[DEVICE: Bool](mut state: TreeState, kind: Int, what: String, where: Int, scan: Bool) raises:
    """The last query's execution words, after `_served`."""
    _served[DEVICE](kind, what, where)
    state.execution[TREE_EXEC_QUERY] = Int32(1)
    state.execution[TREE_EXEC_ROUTE] = Int32(1) if scan else Int32(0)


# ---------------------------------------------------------------- the settings


def tree_take(kind: Int, words: _F64P, count: Int) raises -> TreeState:
    """The settings of a tree's NEW words (cluster/clext_words.mojo). Once per construction."""
    var state = TreeState()
    state.leaf_size = Int(words[1])
    if state.leaf_size < 1:
        raise Error("ValueError: leaf_size must be greater than or equal to 1")
    var tail = count
    if words[4] != 0.0:
        if words[4] != 1.0:
            raise Error("member ABI: a tree's sample_weight travels as its values")
        var held = Int(words[5]) * Int(words[6])
        var packed = (held + 1) // 2
        tail = count - packed
        if held < 1 or tail < CX_TREE_WORDS:
            raise Error("member ABI: a tree's sample_weight words end early")
        state.weights = member_words_take_f32(Int(words), tail, held)
    var code = Int(words[2])
    var missing = MSPACE_FORM_NONE
    if code == _CODE_SEUCLIDEAN:
        missing = MSPACE_FORM_MISSING_V
    elif code == _CODE_MAHALANOBIS:
        missing = MSPACE_FORM_MISSING_VI
    state.space = metric_space_take(words, tail, missing)
    state.p = words[3]
    if code == _CODE_SEUCLIDEAN or code == _CODE_MAHALANOBIS:
        code = DIST_L2_SQRT_EXPANDED  # the euclidean distance of the moved rows
    elif code == DIST_LP_UNEXPANDED:
        if not (state.p >= _P_MIN):
            raise Error("ValueError: p must be greater than 0 (at least 1.1754943508222875e-38, float32's smallest)")
        if state.p > _P_MAX:
            if state.space.form == MSPACE_FORM_W:
                raise Error("TypeError: metric 'chebyshev' takes no weights: give 'w' with a finite p")
            code = DIST_LINF
        elif state.p == 2.0:
            code = DIST_L2_SQRT_EXPANDED
        elif state.p == 1.0:
            code = DIST_L1
    state.metric = code
    return state^


# ---------------------------------------------------------------- the build


def _moved[DEVICE: Bool](space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map), moved on the column."""
    comptime if DEVICE:
        return tree_moved_device(space, rows, n, d)
    else:
        var dst = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
        var status = metric_space_host(Int(rows.unsafe_ptr()), Int(space.centre.unsafe_ptr()),
                                       Int(space.words.unsafe_ptr()), Int(dst.unsafe_ptr()), n, d, space.kind)
        metric_space_overflow(status)
        _ = len(rows) + len(space.centre) + len(space.words)  # read through their addresses
        return dst^


def tree_build[DEVICE: Bool](mut state: TreeState, kind: Int, var rows: List[Float32], n: Int, d: Int) raises:
    """The tree of the `n` x `d` rows, which the state keeps as `data`, built on the column. Refused in
    scikit-learn's words before anything changes."""
    var name = cx_estimator_name(kind)
    if n < 1 or d < 1:
        raise Error("ValueError: X is an empty array")
    if not host_all_finite_f32(host_list_ptr(rows), n * d):
        raise Error(member_value_error_finite(name, "X"))
    var total = 0.0
    if len(state.weights) > 0:
        if len(state.weights) != n:
            raise Error("ValueError: sample_weight.shape == (" + String(len(state.weights)) + ",), expected ("
                + String(n) + ",)!")
        for i in range(n):  # native data loop (the weights' one check and their total, once per build)
            var w = state.weights[i]
            if not (w >= Float32(0.0)) or not isfinite(w):
                raise Error("ValueError: sample_weight must hold finite, non-negative numbers")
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
    state.execution[TREE_EXEC_BUILD] = Int32(1)
    state.execution[TREE_EXEC_QUERY] = Int32(0)
    state.execution[TREE_EXEC_ROUTE] = Int32(0)
    state.space = space^
    state.tree = built^
    state.data = rows^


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
    var where = _asked[DEVICE]()
    if nq > 0:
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
        raise Error("member ABI: a tree query's r values end early")
    var words = _F64P(unsafe_from_address=call[].params)
    var values = List[Float32](capacity=max(count, 1))
    for j in range(count):  # small-loop(the caller's radii)
        values.append(Float32(words[tail + j]))
    return values^


def tree_query_radius[DEVICE: Bool](mut state: TreeState, kind: Int, call: _Call) raises:
    """query_radius(X, r, return_distance, count_only, sort_results): option words [0] r is a number (1) or an array
    (2), [1] the number, [2] the array's count, [3] return_distance, [4] count_only, [5] sort_results, [6 ..] the
    array. The answer is one list of rows after another, row i's at starts[i] .. starts[i + 1]."""
    var want_distance = fit_option(call, 3) != 0.0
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
    for j in range(len(r)):  # small-loop(one radius a query)
        if r[j] != r[j]:
            raise Error("ValueError: Input r contains NaN.")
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
            where = space_tree_radius_device(state.tree, scan, q, nq, r, mode, not count_only, want_distance,
                                             by_distance, counts, starts, ids, dist)
        else:
            where = space_tree_radius(state.tree, scan, q, nq, r, mode, not count_only, want_distance, by_distance,
                                      counts, starts, ids, dist)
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
        raise Error("member ABI: kernel code " + String(kernel) + " is not published")
    var q = _query_rows[DEVICE](state, kind, call)
    var nq = call[].x.rows
    var answer = List[Float32](length=max(nq, 1), fill=Float32(0.0))
    var scan = _route(state, 1)
    var where = _asked[DEVICE]()
    if nq > 0:
        comptime if DEVICE:
            where = space_tree_density_device(state.tree, scan, q, nq, h, kernel, fit_option(call, 2),
                                              fit_option(call, 3), fit_option(call, 5) != 0.0, answer)
        else:
            where = space_tree_density(state.tree, scan, q, nq, h, kernel, fit_option(call, 2), fit_option(call, 3),
                                       fit_option(call, 5) != 0.0, answer)
    state.forget()
    _ran[DEVICE](state, kind, "kernel_density", where, scan)
    state.density = answer^
    state.queries = nq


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
