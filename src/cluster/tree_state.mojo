# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A STATE HOLDS OF A NEIGHBOUR SEARCH (the structs SpaceTree, out of cluster/space_tree.mojo, and NeighborSearch,
out of cluster/neighbor_search.mojo, their fields and statements unchanged; StateTree, new: audit w997a, 2026-12-28).

A LEAF: values and lists, no search. A member of ANOTHER unit whose state keeps its tree between calls (Isomap,
LocallyLinearEmbedding: decomposition/xdecomp_member.mojo) holds a `StateTree` as a field of its state with these
types, and asks for the build, the query and the drop through cluster/seam_neighbor_tree.mojo, which is handed the
field's address: the tree has ONE owner, the state, and no table of trees beside it. That unit compiles no tree: an
edit of a tree's build, walk or kernel does not reach this file.

Imports the distance codes (the leaf cluster/neighbor_words.mojo reads) and core/kept_tree.mojo's trait, by which the
split form of the seam takes a `StateTree` without naming this family; the map of a metric's space
(neighbors/metric_space.mojo) and the lock words' functions. Unsafe operations: the lock word's address (`lock_word`,
moved here from cluster/neighbor_search.mojo)."""
from cluster.neighbor_words import NEIGHBOR_ALGORITHM_BRUTE, NEIGHBOR_CODE_MOVED, neighbor_tree_metric
from core.kept_tree import KeptTree
from core.shared_slot import shared_slot_unlock, shared_slot_wait_lock
from neighbors.metric_space import MetricSpace
from neighbors.impl.distance.detail.distance_ops import DIST_L2_SQRT_EXPANDED

#: where a build or a query ran: the body that did the work answers its own word
comptime TREE_RAN_HOST = 0
comptime TREE_RAN_DEVICE = 1

#: `NeighborSearch.execution`'s words (the attribute execution_ of the neighbour estimators)
comptime NEIGHBOR_EXEC_COLUMN = 0     # 1: the last search ran on the device the estimator was asked to run on
comptime NEIGHBOR_EXEC_ALGORITHM = 1  # what answered it: 0 brute force, 1 the random ball cover, 2 KD tree, 3 ball tree
comptime NEIGHBOR_EXEC_ROUTE = 2      # a tree's route: 0 the tree was walked, 1 every row was read
comptime NEIGHBOR_EXEC_WORDS = 3
# lane w997 (OPEN_WORK E2 (1)): a fourth word the estimators whose FIT reads a tree's answer show (DBSCAN's
# execution_), after the three the neighbour estimators show (their attribute stays three words): how many parts of
# the last tree answer (distances, row numbers, row starts) came to host memory from the device the search ran on.
# 0 when the answer was handed on where it lay (a GPU library: slots of the device) and always on the CPU column,
# whose answer is host words where the next stage reads them, so the word reads the same on every device.
comptime NEIGHBOR_EXEC_DOWNLOADS = 3
comptime NEIGHBOR_EXEC_ALL = 4
# audit w997a: a fifth word of the states that KEEP their tree between calls (`StateTree.report`; execution_ of Isomap
# and LocallyLinearEmbedding): how many trees were built for the state since its fit began, the fit's own included
comptime NEIGHBOR_EXEC_BUILDS = 4
comptime NEIGHBOR_EXEC_KEPT = 5


struct SpaceTree(Copyable, Movable, Defaultable):
    """One fitted tree: cluster/space_tree_cells.mojo's words (module note there)."""
    var ball: Bool
    var leaf_size: Int
    var n: Int
    var d: Int
    var levels: Int
    var nodes: Int
    var metric: Int
    var form: Int
    var p: Float32
    var rows: List[Float32]
    var norms: List[Float32]
    var nodef: List[Float32]
    # [0, n): the caller's number of each row of `rows` (idx_array); then the nodes' starts and stops
    var ints: List[Int32]
    # the logarithms of the rows' weights in the tree's order (one word without weights), and the weights' total
    var logw: List[Float32]
    var weighted: Bool
    var weight_total: Float64
    # TREE_RAN_*: where the tree was built
    var built_on: Int
    # a tree built on a device: the handle of its words there (cluster/space_tree_device.mojo, the registry of the
    # trees' device words: the build's own buffers, read by every query); 0 for a tree built on the host. Whoever
    # drops such a tree releases them (`space_tree_release_device`): the handle is a plain word, not an owner
    var resident: Int

    def __init__(out self):
        self.ball = False
        self.leaf_size = 40
        self.n = 0
        self.d = 0
        self.levels = 0
        self.nodes = 0
        self.metric = DIST_L2_SQRT_EXPANDED
        self.form = 0  # cluster/space_tree_cells.mojo TREE_FORM_L2 (`tree_cells_checked` holds the two together)
        self.p = Float32(2.0)
        self.rows = List[Float32]()
        self.norms = List[Float32]()
        self.nodef = List[Float32]()
        self.ints = List[Int32]()
        self.logw = List[Float32]()
        self.weighted = False
        self.weight_total = 0.0
        self.built_on = TREE_RAN_HOST
        self.resident = 0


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
        self.execution = List[Int32](length=NEIGHBOR_EXEC_ALL, fill=Int32(0))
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
        self.execution[NEIGHBOR_EXEC_DOWNLOADS] = Int32(0)

    def ran_other(mut self, algorithm: Int):
        """The execution words of a search the estimator's own body answered (brute force 0, the ball cover 1): three
        stores a call, as before lane w997 (the fourth word is a tree answer's: `forget` clears it at every fit and
        only a tree's entry writes it)."""
        self.execution[NEIGHBOR_EXEC_COLUMN] = Int32(1)
        self.execution[NEIGHBOR_EXEC_ALGORITHM] = Int32(algorithm)
        self.execution[NEIGHBOR_EXEC_ROUTE] = Int32(0)


struct StateTree(Movable, Defaultable, KeptTree):
    """THE TREE A STATE KEEPS BETWEEN ITS CALLS, as one field of the state (audit w997a): the fit builds it, every later
    query of the state walks it. MOVE-ONLY: a tree's device words are named by a plain handle (`SpaceTree.resident`),
    so two copies would release them twice. Whoever holds the state drops the tree before its rows change and when the
    state is freed (cluster/neighbor_search.mojo `neighbor_state_drop`, through the seam).

    `lock` (one word, 0 free) is held while the tree is BUILT for a state that has none (a loaded model's first
    queries on two threads build once). A tree that stands is never replaced while its state is fitted, so queries
    read it without the lock. `report` is the state's execution_ (NEIGHBOR_EXEC_KEPT words).

    `space` (audit w1050a): the map of a metric whose metric_params' values move the rows (a ball tree's seuclidean,
    mahalanobis and weighted minkowski: neighbors/metric_space.mojo), made once per fit, or at a loaded model's first
    query, and read by every query after it; `moved`: the kept tree stands over rows moved by it."""
    var search: NeighborSearch
    var lock: Int64
    var report: List[Int32]
    var space: MetricSpace
    var moved: Bool

    def __init__(out self):
        self.search = NeighborSearch()
        self.space = MetricSpace()
        self.moved = False
        self.lock = Int64(0)
        self.report = List[Int32](length=NEIGHBOR_EXEC_KEPT, fill=Int32(0))

    @always_inline
    def stands(self) -> Bool:
        """Whether a tree was built and not dropped since."""
        return self.search.built

    def answers(self, kind: Int, n: Int, d: Int, code: Int, p: Float64) -> Bool:
        """Whether the kept tree is the one a query asks for: a tree stands, of this kind, over n x d rows, under this
        distance (a set_params between two queries may name another)."""
        var over_moved = code >= NEIGHBOR_CODE_MOVED
        var base = code - NEIGHBOR_CODE_MOVED if over_moved else code
        return (self.search.built and self.search.built_kind == kind and self.search.tree.n == n
                and self.search.tree.d == d and self.search.tree.metric == neighbor_tree_metric(base)
                and self.search.tree.p == Float32(p) and self.moved == over_moved)

    def lock_word(mut self) -> MutPointer[Int64, MutUntrackedOrigin]:
        """`lock` as core/shared_slot.mojo's functions take it: the one place its address is taken. The state is held by the
        caller for the call."""
        return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=self.lock)))

    def space_stands(mut self) -> Bool:
        """Whether the map was made; under the lock, since a loaded model's first queries may race to make it. Once a query
        of a moved tree, none otherwise."""
        var word = self.lock_word()
        shared_slot_wait_lock(word)
        var stands = self.space.on()
        shared_slot_unlock(word)
        return stands

    def space_keep(mut self, var made: MetricSpace):
        """`made` kept as the state's map, unless another query kept one first: a map that stands is not replaced while the
        state is fitted."""
        var word = self.lock_word()
        shared_slot_wait_lock(word)
        if not self.space.on():
            swap(self.space, made)
        shared_slot_unlock(word)

    def started(mut self):
        """A fit begins: no tree and no map was made for it yet, and no search has run."""
        self.space = MetricSpace()
        self.moved = False
        for i in range(NEIGHBOR_EXEC_KEPT):  # small-loop(five words, once a fit)
            self.report[i] = Int32(0)

    def ran_brute(mut self):
        """The report of a search the estimator's own brute-force stage made: four stores a call."""
        self.report[NEIGHBOR_EXEC_COLUMN] = Int32(1)
        self.report[NEIGHBOR_EXEC_ALGORITHM] = Int32(NEIGHBOR_ALGORITHM_BRUTE)
        self.report[NEIGHBOR_EXEC_ROUTE] = Int32(0)
        self.report[NEIGHBOR_EXEC_DOWNLOADS] = Int32(0)
