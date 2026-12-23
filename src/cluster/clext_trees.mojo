# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KDTREE AND BALLTREE, the member's part (lane w738, 2026-12-23): a tree's settings from its NEW words, its build and
its four queries over cluster/space_tree.mojo, their admission in scikit-learn's words (1.9.1
sklearn/neighbors/_binary_tree.pxi.tp).

A tree is a host structure by nature (cluster/space_tree.mojo): every library, the GPU ones included, builds and walks
it on the host's cores, so nothing here names a device.

METRIC. minkowski at p = 2 / 1 / infinity is euclidean / manhattan / chebyshev, as scikit-learn makes it. Weighted
minkowski, seuclidean and mahalanobis are the unweighted distance of rows moved once by one map
(neighbors/metric_space.mojo), the neighbours estimators' own form: the tree holds the moved rows, a query moves its
rows by the same map. The boolean metrics read a row as its nonzero pattern.

A query's answer is kept in the state until the caller has copied it (THE RESULT blocks, cluster/clext_words.mojo)."""
from std.math import isfinite
from std.memory import bitcast, unsafe_memcpy
from cluster.clext_words import CX_KIND_BALLTREE, CX_TREE_WORDS, cx_estimator_name
from cluster.space_tree import (
    SpaceTree, TREE_METRIC_PD, space_tree_boolean, space_tree_build, space_tree_density, space_tree_knn,
    space_tree_radius, space_tree_truth, space_tree_two_point,
)
from core.cluster_member_words import member_words_take_f32
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_task_count_work, host_predict_chunk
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
#: the entries int32 row starts can count
comptime _ROWS_MAX = 2147483647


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

    def forget(mut self):
        """The last answer dropped (a new fit, or the next query)."""
        self.queries = 0
        self.width = 0
        self.distances = List[Float32]()
        self.indices = List[Int64]()
        self.starts = List[Int32]()
        self.counts = List[Int64]()
        self.density = List[Float32]()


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


def _moved(space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map)."""
    var dst = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    var status = metric_space_host(Int(rows.unsafe_ptr()), Int(space.centre.unsafe_ptr()),
                                   Int(space.words.unsafe_ptr()), Int(dst.unsafe_ptr()), n, d, space.kind)
    metric_space_overflow(status)
    _ = len(rows) + len(space.centre) + len(space.words)  # read through their addresses
    return dst^


def tree_build(mut state: TreeState, kind: Int, var rows: List[Float32], n: Int, d: Int) raises:
    """The tree of the `n` x `d` rows, which the state keeps as `data`. Refused in scikit-learn's words before
    anything changes."""
    var name = cx_estimator_name(kind)
    if n < 1 or d < 1:
        raise Error("ValueError: X is an empty array")
    if not host_all_finite_f32(host_list_ptr(rows), n * d):
        raise Error(member_value_error_finite(name, "X"))
    if len(state.weights) > 0:
        if len(state.weights) != n:
            raise Error("ValueError: sample_weight.shape == (" + String(len(state.weights)) + ",), expected ("
                + String(n) + ",)!")
        for i in range(n):  # native data loop (the weights' one check, once per build)
            var w = state.weights[i]
            if not (w >= Float32(0.0)) or not isfinite(w):
                raise Error("ValueError: sample_weight must hold finite, non-negative numbers")
    if state.metric == TREE_METRIC_PD + PD_HAVERSINE and d != 2:
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")
    # the map is made aside: a refused fit leaves the tree it had, with its own map
    var space = state.space.copy()
    metric_space_build(space, state.p, d, Int(rows.unsafe_ptr()))
    var held: List[Float32]
    if space.on():
        held = _moved(space, rows, n, d)
    else:
        held = rows.copy()  # `data` stays as given: the tree reorders its own rows
        if space_tree_boolean(state.metric):
            space_tree_truth(held)  # the splits and the balls' centres are those of the truth values
    state.forget()
    state.space = space^
    state.tree = space_tree_build(held^, n, d, kind == CX_KIND_BALLTREE, state.leaf_size, state.metric,
                                  Float32(state.p))
    state.data = rows^


def tree_rows_of(address: Int, count: Int) -> List[Float32]:
    """The caller's float32 words, copied (a tree outlives the call that made it)."""
    var words = List[Float32](length=count, fill=Float32(0.0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=count)
    return words^


# ---------------------------------------------------------------- the queries


def _query_rows(state: TreeState, kind: Int, call: _Call) raises -> List[Float32]:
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
        return _moved(state.space, rows, x.rows, x.cols)
    return rows^  # a boolean metric's cell reads each word as nonzero or not


def tree_query(mut state: TreeState, kind: Int, call: _Call) raises:
    """query(X, k, return_distance, dualtree, breadth_first, sort_results): option words [0] k, [1] breadth_first.
    dualtree and sort_results name another order of the same work and reach no word: the answer is exact and sorted
    either way."""
    var k = Int(fit_option(call, 0))
    if k > state.tree.n:
        raise Error("ValueError: k must be less than or equal to the number of training points")
    if k < 1:
        raise Error("ValueError: k must be at least 1")
    var q = _query_rows(state, kind, call)
    var nq = call[].x.rows
    state.forget()
    var dist = List[Float32](length=max(nq * k, 1), fill=Float32(0.0))
    var ids = List[Int64](length=max(nq * k, 1), fill=Int64(0))
    if nq > 0:
        space_tree_knn(state.tree, q, nq, k, fit_option(call, 1) != 0.0, dist, ids)
    state.queries = nq
    state.width = k
    state.distances = dist^
    state.indices = ids^


def _option_values(call: _Call, count_word: Int, tail: Int) raises -> List[Float64]:
    """The values of an array keyword: option word `count_word` holds its count, the values follow the method's
    `tail` option words."""
    var count = Int(fit_option(call, count_word))
    if count < 0 or call[].param_count < tail + count:
        raise Error("member ABI: a tree query's r values end early")
    var words = _F64P(unsafe_from_address=call[].params)
    var values = List[Float64](capacity=max(count, 1))
    for j in range(count):  # small-loop(the caller's radii)
        values.append(words[tail + j])
    return values^


def tree_query_radius(mut state: TreeState, kind: Int, call: _Call) raises:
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
    var r: List[Float64]
    if fit_option(call, 0) == 1.0:
        r = [fit_option(call, 1)]
    else:
        r = _option_values(call, 2, 6)
        if len(r) != nq and len(r) != 1:
            raise Error("ValueError: r must be broadcastable to X.shape")
    for j in range(len(r)):  # small-loop(one radius a query)
        if r[j] != r[j]:
            raise Error("ValueError: Input r contains NaN.")
    var q = _query_rows(state, kind, call)
    state.forget()
    var counts = List[Int64](length=max(nq, 1), fill=Int64(0))
    var hits = List[List[UInt64]]()
    if not count_only:
        for _ in range(nq):  # native data loop (one empty list a query)
            hits.append(List[UInt64]())
    if nq > 0:
        space_tree_radius(state.tree, q, nq, r, not count_only, want_distance, by_distance, counts, hits)
    state.queries = nq
    if count_only:
        state.counts = counts^
        return
    # int32 row starts: NearestNeighbors.radius_neighbors' form
    var starts = List[Int32](length=nq + 1, fill=Int32(0))
    var total = 0
    for i in range(nq):  # native data loop (the running sum of the row counts)
        total += len(hits[i])
        starts[i + 1] = Int32(total)
    if total > _ROWS_MAX:
        raise Error("ValueError: more than 2147483647 rows lie within r of the queries: query fewer rows at a time")
    var ids = List[Int64](length=max(total, 1), fill=Int64(0))
    var dist = List[Float32](length=max(total, 1) if want_distance else 1, fill=Float32(0.0))
    var tasks = max(host_predict_task_count_work(nq, total), 1)
    var chunk = host_predict_chunk(nq, tasks)

    def _fill(t: Int) {imm hits, imm starts, mut ids, mut dist, imm nq, imm chunk, imm want_distance}:
        for i in range(t * chunk, min((t + 1) * chunk, nq)):  # native data loop (this task's queries)
            var at = Int(starts[i])
            for s in range(len(hits[i])):  # native data loop (one query's rows)
                var key = hits[i][s]
                ids[at + s] = Int64(key >> UInt64(32))
                if want_distance:
                    dist[at + s] = bitcast[DType.float32](UInt32(key & UInt64(4294967295)))

    if nq > 0:
        host_parallelize(_fill, tasks)
    state.width = total
    state.starts = starts^
    state.indices = ids^
    state.distances = dist^


def tree_two_point(mut state: TreeState, kind: Int, call: _Call) raises:
    """two_point_correlation(X, r, dualtree): option words [0] r is a number (1) or an array (2), [1] the number, [2]
    the array's count, [3 ..] the array. dualtree names another order of the same counts and reaches no word."""
    var r: List[Float64]
    if fit_option(call, 0) == 1.0:
        r = [fit_option(call, 1)]
    else:
        r = _option_values(call, 2, 3)
    var q = _query_rows(state, kind, call)
    state.forget()
    state.counts = space_tree_two_point(state.tree, q, call[].x.rows, r)
    state.queries = len(r)


def tree_kernel_density(mut state: TreeState, kind: Int, call: _Call) raises:
    """kernel_density(X, h, kernel, atol, rtol, breadth_first, return_log): option words [0] h, [1] the kernel's code
    (KDE_KERNEL_*), [2] atol, [3] rtol, [4] breadth_first, [5] return_log."""
    var h = Float32(fit_option(call, 0))
    if not (h > Float32(0.0)) or not isfinite(h):
        raise Error("ValueError: h must be a positive, finite number")
    var kernel = Int(fit_option(call, 1))
    if kernel < KDE_KERNEL_GAUSSIAN or kernel > KDE_KERNEL_COSINE:
        raise Error("member ABI: kernel code " + String(kernel) + " is not published")
    var q = _query_rows(state, kind, call)
    var nq = call[].x.rows
    var answer = space_tree_density(state.tree, state.tree.d, q, nq, h, kernel, fit_option(call, 2),
                                    fit_option(call, 3), state.weights, fit_option(call, 4) != 0.0,
                                    fit_option(call, 5) != 0.0)
    state.forget()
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
