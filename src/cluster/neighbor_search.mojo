# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE NEIGHBOUR-SEARCH ENTRY OF THE `algorithm` WORD (lane w749a, 2026-12-23; AGENTS.md part 2 "A name runs what
it names; a GPU request is never silently served on the CPU"): how scikit-learn's algorithm='kd_tree' / 'ball_tree' /
'brute' / 'auto' of the neighbour estimators reaches a search. Every estimator that takes the word asks here; no
estimator builds or walks a tree of its own.

  'brute'      the estimator's own brute-force search, exactly as before this lane: nothing here runs.
  'kd_tree'    the KD tree of cluster/space_tree.mojo (a GPU library: cluster/space_tree_device.mojo) is built over the
               fitted rows, once per fitted state, with the estimator's `leaf_size`, and every search of the state
               (the k nearest rows, the rows within a radius) is a query of that tree.
  'ball_tree'  the same with the ball tree.
  'auto'       `neighbor_auto_takes_tree`: the stated cost rule below.

THE TREE'S ANSWER IS THE BRUTE-FORCE ANSWER, BIT FOR BIT (cluster/space_tree_cells.mojo's module note: the k-NN
search's own distance cells, the radius search's own comparison, ties to the lower row number), so the word changes
what runs and what it costs, never a value an estimator returns. That is why the rest of each estimator (the vote, the
graph, the scores) is unchanged and reads the tree's neighbours as it read the brute-force ones.

WHERE IT RUNS: on this library's column (`MEMBER_ROUTE_COLUMN_HOST`, a compile-time word): a GPU library builds the
tree and answers the queries on the device, a CPU library on the host's cores. A build or a query that answers that
it ran on the other column is refused, never returned (`_ran`). A k-NN answer is written by the tree where the
estimator keeps it (lane w749b: `_tree_knn_into`): on a GPU library the queries go up from the caller's rows and the
float32 distances and int32 row numbers come down into the buffers the estimator's own search writes; nothing is
copied, cast or left out on the host. A radius answer comes to host lists (its sizes are known only after the count).

THE METRICS A TREE SERVES are the tree module's: a KD tree 'euclidean', 'manhattan', 'chebyshev' and 'minkowski'; a
ball tree those and 'canberra' and 'braycurtis' (the codes of neighbors/impl/distance/detail/distance_ops.mojo; an
estimator's seuclidean / mahalanobis rows are moved once by neighbors/metric_space.mojo and searched as euclidean, so
both trees serve them). Any other metric is refused by name with the metrics the tree serves
(`neighbor_algorithm_refuse`), as scikit-learn refuses a metric that is not in VALID_METRICS of the algorithm.

'auto', THE COST RULE (`neighbor_auto_takes_tree`). In distance cells: brute force reads n cells a query. A walk of
the tree reads the leaves the answer's ball overlaps and judges the nodes on the way (cluster/space_tree_cells.mojo
`tree_route_scan`, which already charges a walk twice its cells for its scattered reads). The build is about sixteen
passes over the rows a level (two stable radix sorts of four passes each way, the box folds), once per fitted state.
So a tree repays itself when its walk pays and the queries of the call number more than 32 times the tree's levels
(16 passes a level against walks that save at least half of n cells each). The rule reads n, d, k, the leaf size and
the number of queries, nothing else: no data set, no exact size. Both routes return the same bits, so the rule moves
time only. IT IS NOT MEASURED: until its A/B on the measurement machine (docs/apple-fast/EXPERIMENTS.md, the row of
MOJOLEARN_NEIGHBORS_FAST_AUTO_TREE) 'auto' takes the tree only in a build with that define, and without it 'auto' is
the brute-force search, the default route every caller had before this lane (AGENTS.md "No refactor adds cost on a
hot path": a default route does not change without its measurement).

COST: an estimator on 'brute' pays one compare a search call. A tree state's k-NN call pays the query and nothing
else on a GPU library; a CPU library copies its queries once (the walk's norm fold reads a list). A radius call
copies its queries once and answers in lists.

UNSAFE OPERATIONS: one here, the caller's rows as a float32 pointer for the copy into a list (`_rows_of`; the
members' own form: their buffers are addresses). The k-NN answer's addresses are passed on as numbers and become
pointers in the tree's own forms (two on the host column, three on the device column: the kernel argument form).
Gone with lane w749b: the four address casts of the host pass that left a row out, and the two of the copies
out."""
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined
from cluster.space_tree import (
    SpaceTree, TREE_R_ONE, TREE_RAN_DEVICE, TREE_RAN_HOST, space_tree_build, space_tree_knn_into, space_tree_radius,
    space_tree_density, tree_log_total, tree_weight_total,
)
from cluster.space_tree_cells import TREE_FORM_SCAN, tree_levels, tree_route_scan
from cluster.space_tree_device import (
    space_tree_build_device, space_tree_knn_device_into, space_tree_radius_device, space_tree_release_device,
    space_tree_density_device,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from neighbors.impl.distance.detail.distance_ops import (
    DIST_BRAY_CURTIS, DIST_CANBERRA, DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_L2_SQRT_UNEXPANDED, DIST_LINF,
    DIST_LP_UNEXPANDED,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The euclidean distance's code, for an estimator that holds no distance code of its own (LocalOutlierFactor is
#: euclidean only): what `neighbor_tree_build` and `neighbor_tree_serves` take as `code`.
comptime NEIGHBOR_CODE_EUCLIDEAN = DIST_L2_SQRT_EXPANDED

#: the algorithm word of a neighbour estimator's state (1 is the neighbours member's random ball cover, its own route)
comptime NEIGHBOR_ALGORITHM_BRUTE = 0
comptime NEIGHBOR_ALGORITHM_KD_TREE = 2
comptime NEIGHBOR_ALGORITHM_BALL_TREE = 3
comptime NEIGHBOR_ALGORITHM_AUTO = 4

#: 'auto' takes a tree only in a build with this define (module note: the rule is not measured yet)
comptime NEIGHBOR_AUTO_TREE = is_defined["MOJOLEARN_NEIGHBORS_FAST_AUTO_TREE"]()

#: `NeighborSearch.execution`'s words (the attribute execution_ of the neighbour estimators)
comptime NEIGHBOR_EXEC_COLUMN = 0     # 1: the last search ran on the device the estimator was asked to run on
comptime NEIGHBOR_EXEC_ALGORITHM = 1  # what answered it: 0 brute force, 1 the random ball cover, 2 KD tree, 3 ball tree
comptime NEIGHBOR_EXEC_ROUTE = 2      # a tree's route: 0 the tree was walked, 1 every row was read
comptime NEIGHBOR_EXEC_WORDS = 3


struct NeighborSearch(Copyable, Movable, Defaultable):
    """A fitted state's search: the algorithm word, the leaf size and, for a tree word, the tree over the fitted rows
    (built at the state's first tree search, dropped by `forget` at its next fit)."""
    var algorithm: Int
    var leaf_size: Int
    var tree: SpaceTree
    var built: Bool
    # NEIGHBOR_ALGORITHM_KD_TREE or _BALL_TREE: the tree `tree` is
    var built_kind: Int
    var execution: List[Int32]
    # the leaf size as the one int32 word a save walk's block views (`neighbor_leaf_export`; lane w749b)
    var saved: List[Int32]
    # the logarithm of the weights' total of a tree built with weights, in KernelDensity's own word
    # (cluster/space_tree.mojo `tree_log_total`; `neighbor_tree_density` reads it), 0 otherwise
    var log_total: Float32

    def __init__(out self):
        self.algorithm = NEIGHBOR_ALGORITHM_BRUTE
        self.leaf_size = 30
        self.tree = SpaceTree()
        self.built = False
        self.built_kind = NEIGHBOR_ALGORITHM_BRUTE
        self.execution = List[Int32](length=NEIGHBOR_EXEC_WORDS, fill=Int32(0))
        self.saved = List[Int32](length=1, fill=Int32(30))
        self.log_total = Float32(0.0)

    def forget(mut self):
        """The tree dropped (a new fit or an import: the rows changed)."""
        self.tree = SpaceTree()
        self.built = False
        self.built_kind = NEIGHBOR_ALGORITHM_BRUTE
        self.execution[NEIGHBOR_EXEC_COLUMN] = Int32(0)
        self.execution[NEIGHBOR_EXEC_ALGORITHM] = Int32(0)
        self.execution[NEIGHBOR_EXEC_ROUTE] = Int32(0)

    def ran_other(mut self, algorithm: Int):
        """The execution words of a search the estimator's own body answered (brute force 0, the ball cover 1): one
        store a call."""
        self.execution[NEIGHBOR_EXEC_COLUMN] = Int32(1)
        self.execution[NEIGHBOR_EXEC_ALGORITHM] = Int32(algorithm)
        self.execution[NEIGHBOR_EXEC_ROUTE] = Int32(0)


def neighbor_search_drop(mut search: NeighborSearch) raises:
    """The state's tree dropped: at a fit, an import and the state's free. A tree a GPU library built keeps its words
    on the device under a handle no destructor frees (cluster/space_tree_device.mojo `space_tree_release_device`,
    lane w748's audit), so whoever drops the tree releases them here first; then `forget`. A state with no tree pays
    one compare."""
    if search.built:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            space_tree_release_device(search.tree)
    search.forget()


def neighbor_leaf_export(mut search: NeighborSearch) -> Int:
    """THE LEAF SIZE IN A SAVED MODEL (lane w749b): the address of one int32 word holding the state's leaf size, for
    the member's save walk to view as a 1 x 1 block (the word is the search's own; valid until its next export).
    A leaf size taken at fit as a FIT option word is not among a state's construction words, so an import had none
    and built its tree with the default; the walk of a tree-word state now carries it. Once per export."""
    search.saved[0] = Int32(search.leaf_size)
    return Int(search.saved.unsafe_ptr())


def neighbor_leaf_import(mut search: NeighborSearch, estimator: String, address: Int, words: Int) raises:
    """The save walk's leaf-size block back into the state: one int32 word of at least 1. A model saved before the
    block existed has none and keeps the state's leaf size (the answer is the same; only the tree's shape differs)."""
    if words != 1 or address == 0:
        raise Error("ValueError: mojolearn: the model bytes hold " + estimator + "'s leaf_size as " + String(words)
            + " words; one int32 word expected")
    var leaf = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[0])
    if leaf < 1:
        raise Error("ValueError: mojolearn: the model bytes hold " + estimator + "'s leaf_size as " + String(leaf)
            + "; it is at least 1")
    search.leaf_size = leaf


def neighbor_tree_metric(code: Int) -> Int:
    """The tree's metric word of a search's distance code (a brute-force code or the radius search's), -1 when no
    tree serves it. The euclidean distance is one tree metric whichever cell the brute-force search sums it with:
    the tree's k-NN walk takes the k-NN search's expanded cell and its radius walk the radius search's direct sum
    (cluster/space_tree_cells.mojo `tree_cover_code`)."""
    if code == DIST_L2_SQRT_EXPANDED or code == DIST_L2_SQRT_UNEXPANDED:
        return DIST_L2_SQRT_EXPANDED
    if (code == DIST_L1 or code == DIST_LINF or code == DIST_LP_UNEXPANDED or code == DIST_CANBERRA
            or code == DIST_BRAY_CURTIS):
        return code
    return -1


def neighbor_tree_serves(algorithm: Int, code: Int) -> Bool:
    """Whether the tree of `algorithm` (NEIGHBOR_ALGORITHM_KD_TREE / _BALL_TREE) searches distance code `code`."""
    var metric = neighbor_tree_metric(code)
    if metric < 0:
        return False
    if algorithm == NEIGHBOR_ALGORITHM_KD_TREE:
        return metric != DIST_CANBERRA and metric != DIST_BRAY_CURTIS
    return True


def neighbor_algorithm_name(algorithm: Int) -> String:
    if algorithm == NEIGHBOR_ALGORITHM_KD_TREE:
        return String("kd_tree")
    if algorithm == NEIGHBOR_ALGORITHM_BALL_TREE:
        return String("ball_tree")
    if algorithm == NEIGHBOR_ALGORITHM_AUTO:
        return String("auto")
    return String("brute")


def neighbor_algorithm_refuse(estimator: String, algorithm: Int, metric_name: String) raises:
    """A tree word with a metric its tree does not search: refused by name, with the metrics the tree serves and the
    word that serves this metric (scikit-learn refuses the same pair: "Metric '...' not valid. Use
    sorted(sklearn.neighbors.VALID_METRICS['kd_tree']) to get valid options")."""
    var served = String("'euclidean', 'manhattan', 'chebyshev' and 'minkowski' (and 'seuclidean' and 'mahalanobis' "
        + "with metric_params)")
    if algorithm == NEIGHBOR_ALGORITHM_BALL_TREE:
        served = String("'euclidean', 'manhattan', 'chebyshev', 'minkowski', 'canberra' and 'braycurtis' (and "
            + "'seuclidean' and 'mahalanobis' with metric_params)")
    raise Error("ValueError: mojolearn " + estimator + ": Metric '" + metric_name + "' not valid for algorithm='"
        + neighbor_algorithm_name(algorithm) + "', which searches " + served
        + ". Pass algorithm='brute' (or 'auto') for this metric")


def neighbor_auto_takes_tree(n: Int, d: Int, k: Int, leaf_size: Int, queries: Int, code: Int) -> Bool:
    """'auto': whether this call's search takes a tree (module note, THE COST RULE). False in every build without
    MOJOLEARN_NEIGHBORS_FAST_AUTO_TREE: 'auto' is then the brute-force search."""
    comptime if NEIGHBOR_AUTO_TREE:
        if neighbor_tree_metric(code) < 0:
            return False
        var levels = tree_levels(n, leaf_size)
        if tree_route_scan(n, d, k, leaf_size, levels):
            return False  # a walk would not pay: brute force reads the rows in one launch
        return queries > 32 * levels
    else:
        return False


def neighbor_auto_kind(code: Int) -> Int:
    """The tree 'auto' takes for a metric: the KD tree where it serves it (boxes bound tighter than balls and cost
    nothing to make), else the ball tree."""
    if neighbor_tree_serves(NEIGHBOR_ALGORITHM_KD_TREE, code):
        return NEIGHBOR_ALGORITHM_KD_TREE
    return NEIGHBOR_ALGORITHM_BALL_TREE


def _ran(mut search: NeighborSearch, estimator: String, what: String, where: Int, scan: Bool) raises:
    """A tree build or query answered `where` it ran: another column than this library's is refused, never
    answered. Then the execution words. One compare a call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if where != TREE_RAN_HOST:
            raise Error("RuntimeError: mojolearn " + estimator + ": the " + neighbor_algorithm_name(search.built_kind)
                + " " + what + " was asked to run on the CPU and ran on the GPU: refused")
    else:
        if where != TREE_RAN_DEVICE:
            raise Error("RuntimeError: mojolearn " + estimator + ": the " + neighbor_algorithm_name(search.built_kind)
                + " " + what + " was asked to run on the GPU and ran on the CPU: refused (a GPU request is never "
                + "served on the CPU)")
    search.execution[NEIGHBOR_EXEC_COLUMN] = Int32(1)
    search.execution[NEIGHBOR_EXEC_ALGORITHM] = Int32(search.built_kind)
    search.execution[NEIGHBOR_EXEC_ROUTE] = Int32(1) if scan else Int32(0)


def _rows_of(address: Int, count: Int) -> List[Float32]:
    """`count` float32 words at `address`, copied (the tree module's functions take lists)."""
    var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=count)
    return words^


def neighbor_tree_build(mut search: NeighborSearch, estimator: String, kind: Int, rows_address: Int, n: Int, d: Int,
                        code: Int, p: Float64, weights_address: Int = 0) raises:
    """The tree `kind` (NEIGHBOR_ALGORITHM_KD_TREE / _BALL_TREE) over the `n` x `d` float32 fitted rows at
    `rows_address` (finite: the estimator's fit admitted them; already moved into the metric's space where the
    estimator holds a map), built on this library's column with the state's leaf size. The rows are copied once:
    the tree keeps its own, in its own order. The caller checked `neighbor_tree_serves`. Once per fitted state.

    `weights_address` (lane w749b; 0: none, the form every neighbour search takes): the rows' n float32 sample
    weights, which the tree keeps as logarithms for `neighbor_tree_density` (KernelDensity fitted with
    sample_weight); their total and its logarithm are the estimator's own words (cluster/space_tree.mojo
    `tree_weight_total`, `tree_log_total`). One compare for a search without weights."""
    var metric = neighbor_tree_metric(code)
    if metric < 0 or n < 1 or d < 1:
        raise Error("member ABI: a " + neighbor_algorithm_name(kind) + " search needs fitted rows and a metric the "
            + "tree serves (code " + String(code) + ", " + String(n) + " x " + String(d) + ")")
    # the state's last tree goes first, its device words with it: here, so no caller builds over one (audit w761)
    neighbor_search_drop(search)
    var rows = _rows_of(rows_address, n * d)
    var ball = kind == NEIGHBOR_ALGORITHM_BALL_TREE
    var weights = List[Float32]()
    var total = Float64(0.0)
    search.log_total = Float32(0.0)
    if weights_address != 0:
        weights = _rows_of(weights_address, n)
        total = Float64(tree_weight_total(weights, n))
        search.log_total = tree_log_total(weights, n)
    search.built_kind = kind
    var built: SpaceTree
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        built = space_tree_build(rows^, n, d, ball, search.leaf_size, metric, Float32(p), weights)
    else:
        built = space_tree_build_device(rows, n, d, ball, search.leaf_size, metric, Float32(p), weights)
    _ran(search, estimator, "build", built.built_on, False)
    built.weight_total = total
    search.tree = built^
    search.built = True


def _scan_route(search: NeighborSearch, k: Int) -> Bool:
    """A query's route, once a call (the tree module's rule): True reads every row in the tree's order."""
    if search.tree.form == TREE_FORM_SCAN:
        return True
    return tree_route_scan(search.tree.n, search.tree.d, k, search.leaf_size, search.tree.levels)


def neighbor_tree_knn(mut search: NeighborSearch, estimator: String, queries_address: Int, nq: Int, k: Int,
                      distances_address: Int, ids_address: Int) raises:
    """The k nearest fitted rows of each of the `nq` float32 query rows at `queries_address` (the tree's width;
    finite and in the tree's space: the caller's admission), nearest first, a tie the lower row number first: the
    brute-force search's answer. The nq x k float32 distances go to `distances_address` (0: not wanted) and the
    int32 row numbers to `ids_address`, the buffers the estimator's brute-force search writes. The caller checked
    1 <= k <= the fitted rows and built the tree."""
    _tree_knn_into(search, estimator, queries_address, nq, k, False, distances_address, ids_address)


def _tree_knn_into[IDS: DType = DType.int32](mut search: NeighborSearch, estimator: String, queries_address: Int,
                                             nq: Int, k: Int, others: Bool, distances_address: Int,
                                             ids_address: Int) raises:
    """The one k-NN query of the entry (lane w749b): the tree writes the float32 distances and the row numbers (IDS)
    where the estimator keeps them (cluster/space_tree.mojo `space_tree_knn_into`, cluster/space_tree_device.mojo
    `space_tree_knn_device_into`); `others` leaves each row out of its own neighbours in the walk. Before this lane
    the answer came to two lists here, the distances were copied out and the row numbers cast across the host's
    cores; a GPU library also copied the queries into a list before their upload. Now: a GPU library uploads the
    caller's queries from where they are and downloads the answer where it goes; a CPU library copies the queries
    once (the host walk's norm fold reads a list: neighbors/knn_host_predict.mojo `host_row_norm_fold`) and its
    tasks write the answer in place."""
    var scan = _scan_route(search, k)
    if nq > 0:
        var where: Int
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var q = _rows_of(queries_address, nq * search.tree.d)
            where = space_tree_knn_into[IDS](search.tree, scan, q, nq, k, others, distances_address, ids_address)
        else:
            where = space_tree_knn_device_into[IDS](search.tree, scan, queries_address, nq, k, others,
                                                    distances_address, ids_address)
        _ran(search, estimator, "query", where, scan)


def neighbor_tree_knn_once[IDS: DType = DType.int32](
    estimator: String, kind: Int, leaf_size: Int, rows_address: Int, n: Int, d: Int, code: Int, p: Float64,
    queries_address: Int, nq: Int, k: Int, others: Bool, distances_address: Int, ids_address: Int,
) raises:
    """ONE k-NN QUERY OF A TREE NOBODY KEEPS (audit w761: the fits that take their neighbours from a tree and drop it,
    HDBSCAN, OPTICS, Isomap and LocallyLinearEmbedding, each wrote these steps): the tree `kind` built over the n x d
    rows at `rows_address` (`neighbor_tree_build`), queried once (`neighbor_tree_knn`, or with `others`
    `neighbor_tree_knn_others`: `queries_address` holds the rows themselves), and dropped whichever way the query ends:
    a query that raises (no memory for its answer) used to leave the tree's words on the device under a handle nobody
    held. IDS: the word of the row numbers at `ids_address`, int32 or the manifold kit's float32 (n below 2^24: the
    caller's check)."""
    var search = NeighborSearch()
    search.algorithm = kind
    search.leaf_size = leaf_size
    try:
        neighbor_tree_build(search, estimator, kind, rows_address, n, d, code, p)
        _tree_knn_into[IDS](search, estimator, queries_address, nq, k, others, distances_address, ids_address)
    finally:
        neighbor_search_drop(search)


def neighbor_tree_radius[IDS: DType](mut search: NeighborSearch, estimator: String, queries_address: Int, nq: Int,
                                     r: Float64, want_distance: Bool, by_distance: Bool, mut starts: List[Int32],
                                     mut ids: List[Scalar[IDS]], mut dist: List[Float32]) raises -> Int:
    """The fitted rows within `r` of each of the `nq` query rows at `queries_address`, in the radius search's own
    layout: `starts` (nq + 1 int32 row starts), `ids` the row numbers query after query (ascending, or with
    `by_distance` by (distance, row number): sort_results) in the caller's word IDS and, with `want_distance`, `dist`
    their distances beside them (without: a node wholly within `r` is taken with no row of it read). The comparison is
    the radius search's (cluster/space_tree_cells.mojo), so the rows are the brute-force search's. Returns the number
    of (query, row) pairs. The caller admitted `r` and the queries and built the tree."""
    var d = search.tree.d
    var scan = _scan_route(search, 1)
    if nq < 1:
        starts = List[Int32](length=1, fill=Int32(0))
        ids = List[Scalar[IDS]](length=1, fill=Scalar[IDS](0))
        dist = List[Float32](length=1, fill=Float32(0.0))
        return 0
    var q = _rows_of(queries_address, nq * d)
    var radii: List[Float32] = [Float32(r)]
    var counts = List[Int64](length=1, fill=Int64(0))
    var where: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        where = space_tree_radius[IDS](search.tree, scan, q, nq, radii, TREE_R_ONE, True, want_distance, by_distance,
                                       counts, starts, ids, dist)
    else:
        where = space_tree_radius_device[IDS](search.tree, scan, q, nq, radii, TREE_R_ONE, True, want_distance,
                                              by_distance, counts, starts, ids, dist)
    _ran(search, estimator, "radius query", where, scan)
    _ = len(counts)
    return Int(starts[nq])


def neighbor_density_walks(n: Int, d: Int, leaf_size: Int, atol: Float64, rtol: Float64) -> Bool:
    """Whether KernelDensity's score under a tree word WALKS the tree (lane w749b): the tree module's own rule of its
    kernel_density (cluster/clext_trees.mojo `tree_kernel_density`, cluster/space_tree_cells.mojo KERNEL DENSITY).
    With atol = rtol = 0, and on the route that reads every row (`tree_route_scan`: a tree too small for a walk to
    pay), the tree's density IS the estimator's own sum over the rows in the caller's order, so the estimator's
    score body answers and no tree is read; under a tolerance on a tree that is walked, `neighbor_tree_density`.
    Arithmetic on the sizes, once per score call; the tree need not be built to ask."""
    if not (atol > 0.0 or rtol > 0.0):
        return False
    return not tree_route_scan(n, d, 1, leaf_size, tree_levels(n, leaf_size))


def neighbor_tree_density(mut search: NeighborSearch, estimator: String, queries_address: Int, nq: Int, h: Float64,
                          kernel: Int, atol: Float64, rtol: Float64, dst_address: Int) raises:
    """KernelDensity.score_samples THROUGH THE STATE'S TREE (lane w749b; scikit-learn's
    `tree_.kernel_density(X, h, kernel, atol * N, rtol, return_log=True) - log(N)`, N the weights' total or the
    rows): the nq float32 log densities at `dst_address`, each within the tolerance of the exact score (the walk
    leaves out a node beyond a compact kernel's support and a node whose largest possible term is at most the cut:
    cluster/space_tree_cells.mojo `tree_density`). `kernel` is KernelDensity's kernel code (0 'gaussian' .. 5
    'cosine', the tree's). The logarithm of N goes off inside the walk with the kernel's norm (`less`), so no pass
    is made over the answer. The caller asked `neighbor_density_walks` and built the tree (with the weights, when
    the fit had them); the queries are finite and of the tree's width. On this library's column."""
    if nq < 1:
        return
    var d = search.tree.d
    var scan = _scan_route(search, 1)
    var total = search.tree.weight_total if search.tree.weighted else Float64(search.tree.n)
    var log_total = search.log_total
    if not search.tree.weighted:
        var none = List[Float32]()
        log_total = tree_log_total(none, search.tree.n)
    var q = _rows_of(queries_address, nq * d)
    var answer = List[Float32](length=nq, fill=Float32(0.0))
    var where: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        where = space_tree_density(search.tree, scan, q, nq, Float32(h), kernel, atol * total, rtol, True, answer,
                                   log_total)
    else:
        where = space_tree_density_device(search.tree, scan, q, nq, Float32(h), kernel, atol * total, rtol, True,
                                          answer, log_total)
    _ran(search, estimator, "kernel density", where, scan)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=dst_address), src=answer.unsafe_ptr(), count=nq)


def neighbor_tree_knn_others(mut search: NeighborSearch, estimator: String, rows_address: Int, n: Int, k: Int,
                             distances_address: Int, ids_address: Int) raises:
    """Each fitted row's k nearest OTHER fitted rows (scikit-learn's KNeighborsMixin with X not given: a row is left
    out of its own neighbours), nearest first, a tie the lower row number first: n x k float32 distances at
    `distances_address` and int32 row numbers at `ids_address`. `rows_address` holds the n fitted rows the tree was
    built over, in the caller's order; the caller checked 1 <= k < n.

    ONE tree query of k neighbours whose walk leaves each row out of its own (lane w749b: `tree_knn_walk` OTHERS,
    on the library's column, written into the caller's buffers). The answer is the one a query of k + 1 with the
    row's own entry dropped gives, the form audit w749a wrote: that form's pass over n (k + 1) words on the host's
    cores, after a GPU query, is gone with its four address casts."""
    _tree_knn_into(search, estimator, rows_address, n, k, True, distances_address, ids_address)
