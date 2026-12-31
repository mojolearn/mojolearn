# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE QUESTION TO A K-D TREE NOBODY KEEPS, ITS ROWS READ AND ITS ANSWER LEFT ON THE DEVICE (lane w1024, 2026-12-28):
what scipy.spatial's tree functions (x_neighbors/kdtree_lent.mojo, the graph functions' unit) ask of the cluster unit's
tree (cluster/clext_trees.mojo `tree_asked`) through cluster/seam_tree_asked.mojo, once a call.

A LEAF: words and one list, no search. Every address word is a host address or THE FOLD X WORD of a slot of the device
(core/fold_x_word.mojo).

  TREE_ASK_NEAREST   the k nearest rows of each query: nq x k float32 `distances` and int32 `ids`, slots the CALLER placed.
  TREE_ASK_WITHIN    the rows within a radius of each query, ascending: slots the TREE makes, their size being known only
                     after its count: `starts` (nq + 1 int32), `ids` (int32) and, with `want_distance`, `distances`
                     (float32), `pairs` of them.
  TREE_ASK_LENGTHS   how many they are: nq int32 `counts`, a slot the caller placed.
  TREE_ASK_PAIRS     the pairs of a query and a row within each radius: int64 `counts`, one a radius, a slot the caller
                     placed.

WHO OWNS WHAT. The slots the tree makes belong to this value from the moment they are written here, and are freed when it
ends, on the error path too: the asker names it after its last launch that reads one has been waited for. A slot the caller
placed is the caller's. The slots are made on the session's context, on which the asker's launches read them (a Metal
kernel reads only a buffer of its own context).

A GPU library's alone: a CPU library is lent nothing on a device. No unsafe operation; no state."""
from core.asked_tree import AskedTree
from core.fold_x_device import fold_x_release
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx

comptime TREE_ASK_NEAREST = 1
comptime TREE_ASK_WITHIN = 2
comptime TREE_ASK_LENGTHS = 3
comptime TREE_ASK_PAIRS = 4


struct TreeAsk(AskedTree, Movable):
    """The question and its answer's words (module note)."""
    var what: Int
    #: the tree: n >= 1 rows of d words (in a periodic box the coordinates, then the box's lengths), minkowski's p >= 1
    var rows: Int
    var n: Int
    var d: Int
    var leaf_size: Int
    var p: Float64
    var periodic: Bool
    #: nq >= 1 rows of d words
    var queries: Int
    var nq: Int
    var k: Int
    #: one radius, or one a query (WITHIN, LENGTHS); the radii of the counts (PAIRS)
    var radii: List[Float32]
    #: the radii where they lie on the device, in the place of `radii`: the slot of `radii_count` float32, no NaN among them
    #: (0: `radii`). For PAIRS they are the ascending words the distances are compared with (cluster/space_tree.mojo
    #: `tree_radii_order`, its `bounds`), and `ranks_word` is the slot of its `rank`, as many int32
    var radii_word: Int
    var radii_count: Int
    var ranks_word: Int
    var want_distance: Bool
    #: WITHIN: `distances` are the words the radius was compared with (squared for the euclidean distance), which an asker
    #: compares with radii of its own (cluster/space_tree_cells.mojo `tree_bound`)
    var compared: Bool
    var distances: Int
    var ids: Int
    var starts: Int
    var counts: Int
    var pairs: Int
    #: the tree made `starts`, `ids` and `distances`: they are freed with this value
    var made: Bool

    def __init__(out self, what: Int, rows: Int, n: Int, d: Int, leaf_size: Int, p: Float64, periodic: Bool,
                 queries: Int, nq: Int):
        self.what = what
        self.rows = rows
        self.n = n
        self.d = d
        self.leaf_size = leaf_size
        self.p = p
        self.periodic = periodic
        self.queries = queries
        self.nq = nq
        self.k = 1
        self.radii = List[Float32]()
        self.radii_word = 0
        self.radii_count = 0
        self.ranks_word = 0
        self.want_distance = False
        self.compared = False
        self.distances = 0
        self.ids = 0
        self.starts = 0
        self.counts = 0
        self.pairs = 0
        self.made = False

    def question(self) -> Int:
        """core/asked_tree.mojo `AskedTree`."""
        return self.what

    def __deinit__(deinit self):
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if self.made:
                tree_ask_release(self.starts)
                tree_ask_release(self.ids)
                tree_ask_release(self.distances)


def tree_ask_release(word: Int):
    """A slot the tree made for an answer, freed (0: none). Never raises: an owner frees on its error path too, and a slot
    the store no longer knows is already gone."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if word >= 0:
            return
        try:
            fold_x_release(sequence_ctx(), word)
        except:
            pass
