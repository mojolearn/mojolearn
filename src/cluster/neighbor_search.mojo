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

AN ANSWER ANOTHER STAGE READS STAYS ON THE DEVICE (lane w997, 2026-12-28; OPEN_WORK E2 (1)). The fits that take
their neighbours from a tree (DBSCAN, HDBSCAN, OPTICS, LocalOutlierFactor, Isomap, LocallyLinearEmbedding) read the
answer on the device again, so a GPU library hands it on there: a k-NN answer goes into slots the CALLER owns, named
by negative address words (`neighbor_tree_knn*`: `distances_address` / `ids_address` below 0 are THE FOLD X WORDS of
core/fold_x_word.mojo; a member makes the slots with core/member_device_io.mojo `member_handoff_new` and frees them
after the stage that reads them returned), and a radius answer, whose size only the search knows, into two slots
`NeighborHanded` owns (`neighbor_tree_radius_handed`). The reading stage is given the same words where it was
given host addresses. An answer that IS the caller's result (kneighbors, radius_neighbors, a fitted attribute) comes
to host memory as before. The fourth execution word, NEIGHBOR_EXEC_DOWNLOADS, counts the parts of the last tree
answer that came to host memory.

THE METRICS A TREE SERVES are the tree module's: a KD tree 'euclidean', 'manhattan', 'chebyshev' and 'minkowski'; a
ball tree those, 'canberra' and 'braycurtis' (the codes of neighbors/impl/distance/detail/distance_ops.mojo),
'haversine' and the metrics of truth values (cluster/neighbor_words.mojo `neighbor_tree_metric`) (an
estimator's seuclidean / mahalanobis rows are moved once by neighbors/metric_space.mojo and searched as euclidean, so
both trees serve them; OPTICS and Isomap follow scikit-learn's lists, the ball tree alone). Any other metric is
refused by name with the metrics the tree serves (`neighbor_algorithm_refuse`), as scikit-learn refuses a metric that is not in VALID_METRICS of the algorithm.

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

UNSAFE OPERATIONS: the caller's rows as a float32 pointer for the copy into a list (`_rows_of`; the members' own form:
their buffers are addresses; a GPU library's build no longer makes it), a density's answer the same way, the dense
radius answer's address on the CPU column. The k-NN answer's addresses are passed on as numbers and become
pointers in the tree's own forms (two on the host column, three on the device column: the kernel argument form).
Gone with lane w749b: the four address casts of the host pass that left a row out, and the two of the copies
out."""
from std.memory import bitcast, unsafe_memcpy
from std.sys.compile import is_defined
from cluster.space_tree import (
    SpaceTree, TREE_R_ONE, TREE_RAN_DEVICE, TREE_RAN_HOST, space_tree_build, space_tree_knn_into, space_tree_radius,
    space_tree_density, space_tree_truth, tree_log_of_total, tree_log_total, tree_weight_total,
)
from cluster.space_tree_cells import (
    TREE_ASKS_EVERY, TREE_ASKS_HAVERSINE, TREE_ASKS_NEIGHBORS, TREE_FORM_SCAN, space_tree_boolean, tree_levels, tree_route_scan,
)
from cluster.space_tree_device import (
    space_tree_build_device, space_tree_knn_device_into, space_tree_radius_device, space_tree_release_device,
    space_tree_density_device, space_tree_handed_release, space_tree_radius_dense_device,
    space_tree_radius_device_handed,
)
# the algorithm codes, the metrics each tree serves and the refusals: a leaf other families read too
from cluster.neighbor_words import (
    NEIGHBOR_ALGORITHM_BALL_TREE, NEIGHBOR_ALGORITHM_BRUTE, NEIGHBOR_ALGORITHM_KD_TREE, NEIGHBOR_CODE_MOVED,
    neighbor_algorithm_name, neighbor_tree_metric, neighbor_tree_serves,
)
# lane w1075: the rows moved into a metric's space (ROWS MOVED below)
from cluster.clext_context import NCA_DEVCTX_SLOT
from core.fold_x_device import fold_x_new, fold_x_release
from core.neural_context import process_ctx
from neighbors.metric_space import MetricSpace, metric_space_host, metric_space_overflow
from neighbors.metric_space_device import metric_space_device
# what a state holds of a search: a leaf too (audit w997a: the structs stood here and in cluster/space_tree.mojo)
from cluster.tree_state import (
    NEIGHBOR_EXEC_ALGORITHM, NEIGHBOR_EXEC_ALL, NEIGHBOR_EXEC_BUILDS, NEIGHBOR_EXEC_COLUMN, NEIGHBOR_EXEC_DOWNLOADS,
    NEIGHBOR_EXEC_ROUTE, NEIGHBOR_EXEC_WORDS, NeighborSearch, StateTree,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# lane w997: the CPU column's pass of the dense radius form, and the lock word of a state's tree
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.shared_slot import shared_slot_unlock, shared_slot_wait_lock

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: 'auto' takes a tree only in a build with this define (module note: the rule is not measured yet)
comptime NEIGHBOR_AUTO_TREE = is_defined["MOJOLEARN_NEIGHBORS_FAST_AUTO_TREE"]()


struct NeighborHanded(Movable):
    """A TREE'S RADIUS ANSWER LEFT ON THE DEVICE, and its owner (lane w997; OPEN_WORK E2 (1)): THE FOLD X WORDS of the
    two slots `neighbor_tree_radius_handed` made (`starts`: nq + 1 int32 row starts; `ids`: the int32 row numbers,
    query after query; both negative, 0 before an answer) and the number of (query, row) `pairs`. The value that
    holds this OWNS the slots: they are freed when it ends, returned or raised, so it must outlive every stage that
    reads them (a stage's own copy out of a slot is queued on that stage's context and done at the stage's wait,
    before the stage returns). Move-only: one owner, one free. On the CPU column it is never filled."""

    var starts: Int
    var ids: Int
    var pairs: Int

    def __init__(out self):
        self.starts = 0
        self.ids = 0
        self.pairs = 0

    def __deinit__(deinit self):
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            space_tree_handed_release(self.starts)
            space_tree_handed_release(self.ids)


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
    var leaf = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=0])
    if leaf < 1:
        raise Error("ValueError: mojolearn: the model bytes hold " + estimator + "'s leaf_size as " + String(leaf)
            + "; it is at least 1")
    search.leaf_size = leaf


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
                        code: Int, p: Float64, weights_address: Int = 0, home: Bool = True) raises:
    """The tree `kind` (NEIGHBOR_ALGORITHM_KD_TREE / _BALL_TREE) over the `n` x `d` float32 fitted rows at
    `rows_address` (finite: the estimator's fit admitted them; already moved into the metric's space where the
    estimator holds a map), built on this library's column with the state's leaf size: the tree keeps its own rows, in
    its own order. A CPU library copies the caller's rows once; a GPU library puts them on the device from where they
    are (audit w997a: a list was made of them first), and `rows_address` below 0 is there THE FOLD X WORD of a slot,
    whose rows never visit the host. `home` False (a GPU library; a tree asked and dropped within one fit): the tree's
    words are not brought down. The caller checked `neighbor_tree_serves`. Once per fitted state.

    `weights_address` (lane w749b; 0: none, the form every neighbour search takes): the rows' n float32 sample
    weights, which the tree keeps as logarithms for `neighbor_tree_density` (KernelDensity fitted with
    sample_weight); their total and its logarithm are the estimator's own words (cluster/space_tree.mojo
    `tree_weight_total`, `tree_log_total`). Below 0 (lane w1179; a GPU library) it is THE FOLD X WORD of a slot, whose
    weights never visit the host: the build adds and takes their logarithms there. Two compares for a search without
    weights."""
    var metric = neighbor_tree_metric(code)
    if metric < 0 or n < 1 or d < 1:
        raise Error("mojolearn: internal error (please report it): a " + neighbor_algorithm_name(kind) + " search needs fitted rows and a metric the "
            + "tree serves (code " + String(code) + ", " + String(n) + " x " + String(d) + ")")
    # the state's last tree goes first, its device words with it: here, so no caller builds over one (audit w761)
    neighbor_search_drop(search)
    var ball = kind == NEIGHBOR_ALGORITHM_BALL_TREE
    var weights = List[Float32]()
    var total = Float64(0.0)
    search.log_total = Float32(0.0)
    if weights_address > 0:
        weights = _rows_of(weights_address, n)
        total = Float64(tree_weight_total(weights, n))
        search.log_total = tree_log_total(weights, n)
    search.built_kind = kind
    var built: SpaceTree
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var held = _rows_of(rows_address, n * d)
        if space_tree_boolean(metric):
            space_tree_truth(held)  # the splits and the balls' centres are those of the truth values, as the device build's
        built = space_tree_build(held^, n, d, ball, search.leaf_size, metric, Float32(p), weights)
    else:
        built = space_tree_build_device(List[Float32](), n, d, ball, search.leaf_size, metric, Float32(p), weights,
                                        rows_address, home, min(weights_address, 0))
        if weights_address < 0:
            total = built.weight_total
            search.log_total = tree_log_of_total(Float32(total))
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
    _tree_knn_into[DType.int32, TREE_ASKS_NEIGHBORS, False](search, estimator, queries_address, nq, k, False,
                                                            distances_address, ids_address)


def _tree_knn_into[IDS: DType = DType.int32, ASKS: Int = TREE_ASKS_HAVERSINE, EITHER: Bool = True](
    mut search: NeighborSearch, estimator: String, queries_address: Int, nq: Int, k: Int, others: Bool,
    distances_address: Int, ids_address: Int,
) raises:
    """The one k-NN query of the entry (lane w749b). ASKS and EITHER: the walks the caller can ask and so compiles
    (cluster/space_tree_cells.mojo TREE_ASKS_*; audit w1099a), KNeighbors* and LocalOutlierFactor's where not given.
    The tree writes the float32 distances and the row numbers (IDS)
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
            where = space_tree_knn_into[IDS, ASKS, EITHER](search.tree, scan, q, nq, k, others, distances_address,
                                                           ids_address)
        else:
            where = space_tree_knn_device_into[IDS, ASKS, EITHER](search.tree, scan, queries_address, nq, k, others,
                                                                  distances_address, ids_address)
        _ran(search, estimator, "query", where, scan)
        _downloaded(search, (1 if distances_address > 0 else 0) + (1 if ids_address > 0 else 0))


def _downloaded(mut search: NeighborSearch, parts: Int):
    """The fourth execution word (NEIGHBOR_EXEC_DOWNLOADS), written by every tree query of the entry: `parts` parts
    of a device search's answer came to host memory (a part handed on in a slot, or not asked for, is not one). The
    CPU column's answer is host words where the next stage reads them: 0. One store a tree query."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        search.execution[NEIGHBOR_EXEC_DOWNLOADS] = Int32(0)
    else:
        search.execution[NEIGHBOR_EXEC_DOWNLOADS] = Int32(parts)


def neighbor_tree_knn_once[IDS: DType = DType.int32, ASKS: Int = TREE_ASKS_EVERY, EITHER: Bool = False](
    estimator: String, kind: Int, leaf_size: Int, rows_address: Int, n: Int, d: Int, code: Int, p: Float64,
    queries_address: Int, nq: Int, k: Int, others: Bool, distances_address: Int, ids_address: Int,
) raises:
    """ONE k-NN QUERY OF A TREE NOBODY KEEPS (audit w761: the fits that take their neighbours from a tree and drop it,
    HDBSCAN, OPTICS, Isomap and LocallyLinearEmbedding, each wrote these steps): the tree `kind` built over the n x d
    rows at `rows_address` (`neighbor_tree_build`), queried once (`neighbor_tree_knn`, or with `others`
    `neighbor_tree_knn_others`: `queries_address` holds the rows themselves), and dropped whichever way the query ends:
    a query that raises (no memory for its answer) used to leave the tree's words on the device under a handle nobody
    held. IDS: the word of the row numbers at `ids_address`, int32 or the manifold kit's float32 (n below 2^24: the
    caller's check). On a GPU library `rows_address` and `queries_address` may each be THE FOLD X WORD of a slot (rows
    another step left on the device), and the tree's own words are not brought down (nobody keeps them). ASKS and
    EITHER: `_tree_knn_into`'s; a caller that passes `others` gives EITHER True."""
    var search = NeighborSearch()
    search.algorithm = kind
    search.leaf_size = leaf_size
    try:
        neighbor_tree_build(search, estimator, kind, rows_address, n, d, code, p, home=False)
        _tree_knn_into[IDS, ASKS, EITHER](search, estimator, queries_address, nq, k, others, distances_address,
                                          ids_address)
    finally:
        neighbor_search_drop(search)


# ---------------------------------------------------------------- ROWS MOVED INTO A METRIC'S SPACE, ON THE COLUMN
#
# (Moved out of cluster/clext_trees.mojo `_moved`, lane w997, so that HDBSCAN's metric_params reads the one body KDTree
# and BallTree read without compiling their estimator; here since lane w1075: every unit that moves rows compiles this
# entry already, and a leaf imports leaves only.) A state's metric_params make a map M (neighbors/metric_space.mojo);
# the euclidean distance of rows moved by it IS the metric's distance, so a search or a fit over the moved rows is the
# metric's. The move is arithmetic on every row: it runs on the library's column (`DEVICE`:
# neighbors/metric_space_device.mojo through the trees' context; else the host's cores).
#
# `tree_rows_moved_at` is the body: the rows and the moved rows at address words, each a host address or, on a GPU
# library, THE FOLD X WORD of a slot (core/fold_x_device.mojo), so rows moved for a device fit never visit the host
# (audit w997a). `tree_rows_moved` is the lists' form; `MovedRows` owns the moved rows of one call of a state's kept
# tree. Unsafe operations: the lists as addresses (the form the two moves take).


def tree_rows_moved_at[DEVICE: Bool](space: MetricSpace, x: Int, dst: Int, n: Int, d: Int) raises:
    """The n x d float32 rows at `x` in the metric's space (`space` holds a map), written at `dst`; done on return."""
    var status: Int
    comptime if DEVICE:
        status = metric_space_device(process_ctx[NCA_DEVCTX_SLOT](), x, Int(space.centre.unsafe_ptr()),
                                     Int(space.words.unsafe_ptr()), dst, n, d, space.kind)
    else:
        status = metric_space_host(x, Int(space.centre.unsafe_ptr()), Int(space.words.unsafe_ptr()), dst, n, d,
                                   space.kind)
    metric_space_overflow(status)
    _ = len(space.centre) + len(space.words)  # read through their addresses


struct MovedRows[DEVICE: Bool](Movable):
    """ONE CALL'S ROWS IN THE METRIC'S SPACE, and their owner (audit w1050a): empty until `make`; on a GPU library a slot of
    the fold store, freed when the value ends, returned or raised, else a list. Whoever makes it names it again after the
    stage that reads its word returned."""
    var home: List[Float32]
    var word: Int

    def __init__(out self):
        self.home = List[Float32]()
        self.word = 0

    def make(mut self, space: MetricSpace, x: Int, n: Int, d: Int) raises -> Int:
        """The n x d rows at the word `x` moved (`tree_rows_moved_at`); the word they stand at. Once per value."""
        comptime if Self.DEVICE:
            self.word = fold_x_new(process_ctx[NCA_DEVCTX_SLOT](), n * d)
        else:
            self.home = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
            self.word = Int(self.home.unsafe_ptr())
        tree_rows_moved_at[Self.DEVICE](space, x, self.word, n, d)
        return self.word

    def __deinit__(deinit self):
        comptime if Self.DEVICE:
            if self.word < 0:
                try:
                    fold_x_release(process_ctx[NCA_DEVCTX_SLOT](), self.word)
                except:
                    pass  # (the call's own answer or refusal stands; the store keeps the slot)


def tree_rows_moved[DEVICE: Bool](space: MetricSpace, rows: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    """`rows` in the metric's space (`space` holds a map), moved on the column."""
    var dst = List[Float32](length=max(n * d, 1), fill=Float32(0.0))
    tree_rows_moved_at[DEVICE](space, Int(rows.unsafe_ptr()), Int(dst.unsafe_ptr()), n, d)
    _ = len(rows)  # read through its address
    return dst^


# ---------------------------------------------------------------- the tree a state of another unit keeps (lane w997)

#: the leaf size of such a tree: scikit-learn's default (Isomap and LocallyLinearEmbedding have no leaf_size)
comptime NEIGHBOR_KEPT_LEAF_SIZE = 30


def neighbor_state_tree(mut kept: StateTree, estimator: String, kind: Int, rows_address: Int, n: Int, d: Int, code: Int,
                        p: Float64, queries_address: Int, nq: Int, k: Int, radius: Float64, others: Bool,
                        distances_address: Int, ids_address: Int) raises:
    """ONE QUERY OF THE TREE A STATE KEEPS (lane w997, audit w997a; OPEN_WORK E2 "the tree words: left"): Isomap and
    LocallyLinearEmbedding, whose state holds `kept` (cluster/tree_state.mojo) and asks through
    cluster/seam_neighbor_tree.mojo, built their tree again at every transform. `kept` is a field of the caller's
    state: the state owns the tree, and nothing else names it.

      the k nearest, `radius` below 0: `neighbor_tree_knn_once`'s answer, float32 row numbers;
      the radius form, `radius` at least 0: THE DENSE FORM (`_tree_radius_dense`) at `distances_address`; no row numbers.

    A FIT (`others`: its rows are new and it leaves each out of its own neighbours; or a radius fit, which passes the
    rows as its queries) meets a state whose tree was dropped (`neighbor_state_drop`), so it builds; the state's tree
    then stands until the next fit, import or free. A query walks it. A state with none (a loaded model) builds it at
    its first query, under the state's own lock word. A query that asks for ANOTHER tree than the kept one (a
    set_params of the metric or the algorithm between two calls) builds its own and drops it: the kept tree is never
    replaced under a query of another thread. Every build is counted (`report`, NEIGHBOR_EXEC_BUILDS).
    `rows_address` is read by a build only: 0 where `kept.answers` says the tree stands. COST: a query pays the
    compares of `answers` and five stores beside its walk.

    `code` with NEIGHBOR_CODE_MOVED added (audit w1050a: a ball tree's seuclidean, mahalanobis and weighted minkowski):
    the state holds its metric's map (`kept.space`, made by the caller), and the rows of a build and the queries are
    moved by it here, on this library's column, once a call each; a fit's queries are its rows, moved once."""
    if code < NEIGHBOR_CODE_MOVED:
        _state_tree_over(kept, estimator, kind, rows_address, n, d, code, p, queries_address, nq, k, radius, others,
                         distances_address, ids_address)
        return
    if not kept.space.on():
        raise Error("mojolearn: internal error (please report it): " + estimator + "'s tree of moved rows has no map")
    var asked = MovedRows[not MEMBER_ROUTE_COLUMN_HOST]()
    var fitted = MovedRows[not MEMBER_ROUTE_COLUMN_HOST]()
    var queries_word = asked.make(kept.space, queries_address, nq, d)
    var rows_word = 0
    if rows_address != 0:
        rows_word = queries_word if rows_address == queries_address and n == nq else fitted.make(kept.space, rows_address,
                                                                                                n, d)
    _state_tree_over(kept, estimator, kind, rows_word, n, d, code, p, queries_word, nq, k, radius, others,
                     distances_address, ids_address)
    _ = asked^  # the build and the walk returned: their rows are read
    _ = fitted^


def _state_tree_over(mut kept: StateTree, estimator: String, kind: Int, rows_address: Int, n: Int, d: Int, code: Int,
                     p: Float64, queries_address: Int, nq: Int, k: Int, radius: Float64, others: Bool,
                     distances_address: Int, ids_address: Int) raises:
    """`neighbor_state_tree` over rows and queries already in the space the tree searches."""
    var moved = code >= NEIGHBOR_CODE_MOVED
    var base = code - NEIGHBOR_CODE_MOVED if moved else code
    if kept.answers(kind, n, d, code, p):
        _state_query(kept.search, estimator, queries_address, nq, k, radius, others, distances_address, ids_address)
        _state_report(kept.report, kept.search.execution, 0)
        return
    if rows_address == 0:
        raise Error("mojolearn: internal error (please report it): " + estimator + "'s tree does not stand and no fitted rows were given to build it")
    var lock = kept.lock_word()
    if not kept.search.built:
        shared_slot_wait_lock(lock)
        try:
            if not kept.search.built:
                kept.search.algorithm = kind
                kept.search.leaf_size = NEIGHBOR_KEPT_LEAF_SIZE
                kept.moved = moved  # (before the tree stands: a query of another thread reads both without the lock)
                neighbor_tree_build(kept.search, estimator, kind, rows_address, n, d, base, p)
                kept.report[NEIGHBOR_EXEC_BUILDS] += Int32(1)
        finally:
            shared_slot_unlock(lock)
        if kept.answers(kind, n, d, code, p):
            _state_query(kept.search, estimator, queries_address, nq, k, radius, others, distances_address, ids_address)
            _state_report(kept.report, kept.search.execution, 0)
            return
    var own = NeighborSearch()
    own.algorithm = kind
    own.leaf_size = NEIGHBOR_KEPT_LEAF_SIZE
    try:
        neighbor_tree_build(own, estimator, kind, rows_address, n, d, base, p, home=False)
        _state_query(own, estimator, queries_address, nq, k, radius, others, distances_address, ids_address)
        _state_report(kept.report, own.execution, 1)
    finally:
        neighbor_search_drop(own)


def neighbor_state_drop(mut kept: StateTree) raises:
    """The state's tree dropped, its device words with it: before the state's rows change (a fit, an import) and when
    the state is freed. A state with none pays one compare."""
    neighbor_search_drop(kept.search)


def _state_query(mut search: NeighborSearch, estimator: String, queries_address: Int, nq: Int, k: Int, radius: Float64,
                 others: Bool, distances_address: Int, ids_address: Int) raises:
    if radius >= 0.0:
        _tree_radius_dense(search, estimator, queries_address, nq, Float32(radius), distances_address)
    else:
        _tree_knn_into[DType.float32, TREE_ASKS_EVERY](search, estimator, queries_address, nq, k, others,
                                                       distances_address, ids_address)


def _state_report(mut report: List[Int32], execution: List[Int32], builds: Int):
    """The state's execution_ after a query: the search's four words, and the trees built for the state (its list is
    passed alone, not the state's tree: the words read are another field of it)."""
    for i in range(NEIGHBOR_EXEC_ALL):  # small-loop(four words, once a call)
        report[i] = execution[i]
    report[NEIGHBOR_EXEC_BUILDS] += Int32(builds)


def _tree_radius_dense(mut search: NeighborSearch, estimator: String, queries_address: Int, nq: Int, r: Float32,
                       distances_address: Int) raises:
    """A radius query's answer in THE DENSE FORM (lane w997; scikit-learn's Isomap(radius=...,
    neighbors_algorithm=<tree>): `radius_neighbors_graph(nbrs_, radius, mode='distance')`): the nq x n float32 matrix
    whose row i holds query i's distance to each fitted row within `r` (the radius search's own comparison,
    inclusive), a row among its own neighbours, and positive infinity to every other row. It is the matrix the
    manifold's radius stages read (x_decomp/graph_cells.mojo `radius_cell`, `radius_geo_cell`), so they run on it as they
    do on all the pairwise distances. Its size is known before the search: nq x n words at `distances_address`, a host
    address or, on a GPU library, the word of a slot the caller owns.

    On this library's column: one radius query of the tree, then on a GPU library one launch
    (cluster/space_tree_device.mojo `space_tree_radius_dense_device`), on a CPU library a pass over the queries on the
    host's cores. The caller checked `r` and the queries finite and built the tree.

    UNSAFE OPERATIONS (CPU column only): the answer's address as a float32 pointer, the form every answer of this
    entry has; the GPU column makes none."""
    var n = search.tree.n
    if nq < 1:
        raise Error("mojolearn: internal error (please report it): a tree's dense radius answer needs a query row")
    var scan = _scan_route(search, 1)
    var radii: List[Float32] = [r]
    var where: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var q = _rows_of(queries_address, nq * search.tree.d)
        var counts = List[Int64](length=1, fill=Int64(0))
        var starts = List[Int32]()
        var ids = List[Int32]()
        var dist = List[Float32]()
        where = space_tree_radius[DType.int32](search.tree, scan, q, nq, radii, TREE_R_ONE, True, True, False, counts,
                                               starts, ids, dist)
        var dst = _F32P(unsafe_from_address=distances_address)
        var beyond = bitcast[DType.float32](UInt32(0x7F800000))
        var tasks = max(host_predict_task_count_work(nq, nq * n), 1)
        var chunk = host_predict_chunk(nq, tasks)

        def _spread(c: Int) {imm starts, imm ids, imm dist, imm dst, imm beyond, imm nq, imm chunk, imm n}:
            for i in range(c * chunk, min((c + 1) * chunk, nq)):  # native data loop (this task's queries)
                for j in range(n):  # native data loop (one query's row of the matrix)
                    dst[unsafe_offset=i * n + j] = beyond
                for e in range(Int(starts[i]), Int(starts[i + 1])):  # native data loop (its rows within the radius)
                    dst[unsafe_offset=i * n + Int(ids[e])] = dist[e]

        host_parallelize(_spread, tasks)
        _ = len(starts) + len(ids) + len(dist) + len(counts)
    else:
        where = space_tree_radius_dense_device(search.tree, scan, queries_address, nq, radii, distances_address)
    _ = len(radii)  # read by the upload through its address
    _ran(search, estimator, "radius query", where, scan)
    _downloaded(search, 1 if distances_address > 0 else 0)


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
    var radii: List[Float32] = [Float32(r)]
    var counts = List[Int64](length=1, fill=Int64(0))
    var where: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var q = _rows_of(queries_address, nq * d)
        where = space_tree_radius[IDS](search.tree, scan, q, nq, radii, TREE_R_ONE, True, want_distance, by_distance,
                                       counts, starts, ids, dist)
    else:
        # the queries go up from where the caller keeps them (lane w833: they were copied to a list first)
        where = space_tree_radius_device[IDS](search.tree, scan, List[Float32](), nq, radii, TREE_R_ONE, True,
                                              want_distance, by_distance, counts, starts, ids, dist, queries_address)
    _ran(search, estimator, "radius query", where, scan)
    _downloaded(search, 3 if want_distance else 2)
    _ = len(counts)
    return Int(starts[nq])


def neighbor_tree_radius_handed(mut search: NeighborSearch, estimator: String, queries_address: Int, nq: Int,
                                r: Float64, mut handed: NeighborHanded) raises:
    """`neighbor_tree_radius` WITH THE ANSWER LEFT ON THE DEVICE (lane w997; OPEN_WORK E2 (1); a GPU library only: the
    CPU column's lists are already where the next stage reads them, and this refuses there). The rows within `r` of
    each of the `nq` >= 1 query rows at `queries_address` (host rows, or a slot's word), each query's ascending, no
    distance: the CSR `neighbor_tree_radius[DType.int32]` answers, the same comparison and so the same rows, left in
    two slots of the device that `handed` owns from here (its words and `handed.pairs`; `NeighborHanded` frees them
    when it ends). The stage that reads them takes the two words where it took two host addresses
    (dbscan/impl/given_neighbors.mojo). Nothing of the answer comes to host memory: the execution word
    NEIGHBOR_EXEC_DOWNLOADS reads 0. The caller admitted `r` and the queries and built the tree."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("mojolearn: internal error (please report it): a tree's answer is left on the device by a GPU library; the CPU column reads "
            + "neighbor_tree_radius' lists")
    else:
        if nq < 1:
            raise Error("mojolearn: internal error (please report it): a tree's radius answer left on the device needs at least one query row")
        var scan = _scan_route(search, 1)
        var radii: List[Float32] = [Float32(r)]
        # (a value that held an answer gives it up first: one owner, one free)
        space_tree_handed_release(handed.starts)
        space_tree_handed_release(handed.ids)
        handed.starts = 0
        handed.ids = 0
        handed.pairs = 0
        var starts_word = 0
        var ids_word = 0
        var pairs = space_tree_radius_device_handed(search.tree, scan, queries_address, nq, radii, TREE_R_ONE,
                                                    starts_word, ids_word)
        handed.starts = starts_word
        handed.ids = ids_word
        handed.pairs = pairs
        _ = len(radii)  # read by the upload through its address
        _ran(search, estimator, "radius query", TREE_RAN_DEVICE, scan)
        _downloaded(search, 0)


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
    var answer = List[Float32](length=nq if dst_address >= 0 else 0, fill=Float32(0.0))  # (none for a slot's answer)
    var where: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var q = _rows_of(queries_address, nq * d)
        where = space_tree_density(search.tree, scan, q, nq, Float32(h), kernel, atol * total, rtol, True, answer,
                                   log_total)
    else:
        # the queries go up from the caller's rows, or a hand-off slot named by a negative word (lane w833): no host copy
        where = space_tree_density_device(search.tree, scan, List[Float32](), nq, Float32(h), kernel, atol * total,
                                          rtol, True, answer, log_total, queries_address, min(dst_address, 0))
    _ran(search, estimator, "kernel density", where, scan)
    if dst_address < 0:  # (lane w1144: a hand-off slot's word on a GPU library: the walk left the answer there)
        return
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
