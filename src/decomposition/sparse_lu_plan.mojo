# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SYMBOLIC STEP OF A SPARSE LU (lanes w786 and w791, 2026-12-23): from the structure of a square A and a column
ordering, the elimination tree of the columns (`column_tree`, which decomposition/sparse_column_lu_run.mojo reads too) and
the fronts decomposition/sparse_lu_cells.mojo eliminates, their places and the order they are taken in (`lu_plan`).

  1. The column elimination tree: the elimination tree of A^T A (Liu's algorithm with the rows of A as cliques, so the
     product is never formed), then a postorder of it, so that a subtree's columns are neighbours, and so are the rows
     whose first column is among them. Whatever rows the pivoting takes, columns of different subtrees never meet
     (Gilbert and Ng 1993).
  2. The fronts: consecutive columns of one structure in the Cholesky factor of A^T A, a bound of U's under any pivoting,
     are one front; a subtree of at most `relax` columns is one front too, its structures joined (SuperLU's relaxed
     supernodes).
  3. The levels: a front comes after its children. The fronts of one level are independent: they are eliminated, and
     solved with, side by side.

WHICH TREE, AND WHY IT HOLDS FOR EVERY PIVOT (lane w798's second reading, 2026-12-23). The tree is the COLUMN elimination
tree, that of A^T A in the chosen column order, never that of A + A^T: with partial pivoting the tree of A + A^T is wrong
as soon as a pivot leaves the diagonal (the 4 x 4 of the verify test `identity.fn-sparse-linalg-splu-sibling-pivot` has
columns 0 and 1 as siblings in it, and column 1's pivot is a row that column 0's elimination filled). The argument, for any
rows the pivoting takes:
  (a) The columns of one row of A are neighbours of each other in the graph of A^T A, so they lie on one path of the tree
      towards its root; the lowest of them is the row's first column, its `lead`.
  (b) A row's entries stay on the path from its lead to the root. A step subtracts a pivot row p from a row r only when
      both hold a number in the pivot column c; both paths pass through c and are one path above it, so what p adds to r
      lies on r's own path. By induction over the steps this holds whatever rows were the pivots.
  (c) So a row that holds a number in column k when k is eliminated has its lead in k's subtree. It began in the front of
      its lead and, while it was no pivot, was handed up front by front: it is in k's front. Every candidate is there with
      all its steps taken (a row is changed only by pivot rows of fronts it lies in): no pivot is outside its front, none
      is delayed, and nothing is summed from two children into one entry.
  (d) A front's columns are the union of the entries of the rows of A whose lead is in its subtree, from its first pivot
      on: by (b) every number a row of the front can hold. This is the structure of the Cholesky factor of A^T A, which
      bounds L and U under every row exchange (George and Ng 1985, 1987; Gilbert and Ng 1993).
  (e) The columns of a subtree T hold numbers in the rows that lead in T alone. A front with fewer rows than pivots has
      |T| columns in fewer than |T| rows: singular whatever the values (`singular`). Otherwise the rows the roots are
      left with are none (n rows, n pivots), and a column whose candidates are all zero is a zero pivot, found by the
      cells: a matrix singular by its values.
The price of (c) is the size: a front is rows x columns of the bound (d), which can be far more than the factors hold.

NO PIVOT IS EVER DELAYED. A front's rows are every row that can hold a number in one of its pivot columns: the rows of A
that start there and all the rows its children did not use. So a pivot row never lies outside the front, a child's update
is whole rows, copied to rows of the parent that nothing else writes, and there is no sum to assemble.

The numbers are structural, so the storage is fixed before a pivot is known. A matrix with a zero row or column, or with
fewer rows than some of its columns need, is singular whatever its values (`singular`). One whose fronts would hold more
than `most` words (a row of A with an entry in most columns makes every front as wide as A) is `wide`: the caller factors
it by columns, in the storage its factors take, on the tree made here (`LuPlan.tree`: it is not made twice). WHICH WAY is
decided by the count of words of (d), a number of A's structure and the ordering, against `most`, the room the memory of
the call's column has (decomposition/sparse_lu_run.mojo `lu_room`): never by a value, and by no size chosen for a test.
Two machines may so take two ways for one matrix; both ways answer the same words (decomposition/sparse_square_run.mojo
THE CONTRACT OF THE TWO WAYS), the record's levels among them (`tree_levels`, the tree's, not the fronts').

permc_spec='NATURAL' answers the columns in their own order (perm_c the identity, as SciPy's): the postorder only
renumbers independent columns, so the factors of the order as given are these with their rows and columns renamed
(`label`). SuperLU's SymmetricMode (splu's options) is that for any ordering: PERMC_SYMMETRIC beside its code.

SERIAL BY NATURE, ON THE HOST ON EVERY COLUMN: a column's place depends on the columns before it. It reads the structure,
never a value, and a factorization's record says so (its field `execution`). The places of A's entries are independent of
each other and are found over the host's cores. State: none."""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from decomposition.sparse_lu_cells import (
    F_COLS, F_FACTOR, F_FIRST, F_IDS, F_LIST, F_MAP, F_PARENT, F_PIVOTS, F_ROWS, F_SCAN, F_START, F_VALUES,
    LU_CHUNK, LU_FRONT, LU_RUN_WORDS, LU_SMALL_WORDS, LU_SUMS, LU_TILE, SUM_CHUNKS, SUM_COLS, SUM_ROWS, SUM_TILES, Z_PIVOTS,
)
from decomposition.sparse_lu_order import (
    PERMC_AUTO, PERMC_NATURAL, PERMC_SHALLOW, PERMC_SYMMETRIC, column_order,
)
from decomposition.sparse_matrix64 import SpCsr, sp_tasks
from decomposition.structured_run import StWords

#: SciPy's refusal of a singular matrix by a factorization (spsolve has words of its own)
comptime LU_SINGULAR = "RuntimeError: Factor is exactly singular"
#: `most` of a caller that names no number: the words the memory of the call's column has room for, read once a call
#: (decomposition/sparse_lu_run.mojo `lu_room`, where the rule and its reasoning are). No fixed number of words stands
#: here: 2^30 was one, and a device with less memory than 8 GiB could not hold the fronts it let through
comptime LU_MOST_AUTO = -1
#: the most columns of the fronts' lists (int32 places in x): a larger plan is `wide` on every machine
comptime _MOST_LISTED = 1 << 27
#: what a level costs beside its fronts' work, in fused steps: it is a launch at least, and a launch costs about what one
#: thread's elimination of a front of LU_SMALL_WORDS words does (decomposition/sparse_lu_cells.mojo), which for a square
#: front, 64 x 64, is 64^3 / 3 steps. Reasoned from that constant, not timed
comptime _LEVEL_STEPS = LU_SMALL_WORDS * 64 // 3


struct ColumnTree(Copyable, Movable):
    """The columns of a square A in elimination order (`column[k]` A's column at k, `place` its inverse), `parent` and
    the size `below` of each subtree, the rows by their first column (`row_of[row_at[k]] ..` those that start at k, `turn`
    a row's number among them) and the name each column is answered by."""
    var n: Int
    var column: List[Int32]
    var place: List[Int]
    var parent: List[Int]
    var below: List[Int]
    var label: List[Int32]
    var lead: List[Int]
    var row_at: List[Int]
    var row_of: List[Int]
    var turn: List[Int]
    #: a column's level, one more than its children's largest, and how many levels there are: the rounds of
    #: independent columns, and the third word of a factorization's record whichever way it is made
    var level: List[Int]
    var levels: Int
    #: a row of A has no entry
    var singular: Bool

    def __init__(out self, n: Int):
        self.n = n
        self.level = List[Int](length=n, fill=0)
        self.levels = 0
        self.column = List[Int32](capacity=n)
        self.place = List[Int](length=n, fill=0)
        self.parent = List[Int](length=n, fill=-1)
        self.below = List[Int](length=n, fill=1)
        self.label = List[Int32](capacity=n)
        self.lead = List[Int](capacity=n)
        self.row_at = List[Int](length=n + 1, fill=0)
        self.row_of = List[Int](length=n, fill=0)
        self.turn = List[Int](length=n, fill=0)
        self.singular = False


struct LuPlan(Movable):
    """The fronts of one structure."""
    var n: Int
    var fronts: Int
    #: singular whatever the values; too large for fronts. Either: nothing below is made
    var singular: Bool
    var wide: Bool
    #: the schedule's places: level l is level_at[l] .. level_at[l + 1], its small fronts end at small_at[l], and among
    #: those the fronts of a solve's runs at run_end[l] and the others of at most LU_RUN_WORDS words at short_end[l]
    var level_at: List[Int]
    var run_end: List[Int]
    var short_end: List[Int]
    var small_at: List[Int]
    #: the runs of a solve, each the fronts of one whole subtree of at most LU_RUN_WORDS words: two words a run in x from
    #: `runs_at` on, its first front and its last, the subtree's root
    var runs: Int
    var runs_at: Int
    #: the pivots of the front at each place (the large ones of a level by descending count)
    var pivots: List[Int]
    #: the front at each place, then the column of A at each pivot column, the fronts' lists, their maps and the runs
    var x: List[Int32]
    #: the fronts' words, the running sums, then the place of each entry of A (at `places`)
    var t: StWords[DType.int64, False]
    var places: Int
    #: the state a factorization starts from: the rows of A in their fronts
    var z: List[Int32]
    var values: Int   # words of the fronts
    var factors: Int  # words of the factors gathered
    #: the column of L and U each pivot column is answered as
    var label: List[Int32]
    #: `wide`: the tree the plan was made on, for the factorization by columns (else of no column)
    var tree: ColumnTree
    #: the levels of the column elimination tree (`ColumnTree.levels`): the record's, the same by fronts and by columns
    var tree_levels: Int

    def __init__(out self) raises:
        self.tree_levels = 0
        self.n = 0
        self.fronts = 0
        self.singular = False
        self.wide = False
        self.level_at = List[Int]()
        self.run_end = List[Int]()
        self.short_end = List[Int]()
        self.small_at = List[Int]()
        self.runs = 0
        self.runs_at = 0
        self.pivots = List[Int]()
        self.x = List[Int32]()
        self.t = StWords[DType.int64, False](1)
        self.places = 0
        self.z = List[Int32]()
        self.values = 0
        self.factors = 0
        self.label = List[Int32]()
        self.tree = ColumnTree(0)

    def twin(self) raises -> LuPlan:
        """The plan once more, for another factorization held beside the first one's of a matrix of the same structure (the systems of an
        exponential step's contour: decomposition/iteration_factor_run.mojo): the ordering is not made again."""
        var made = LuPlan()
        made.n = self.n
        made.fronts = self.fronts
        made.singular = self.singular
        made.wide = self.wide
        made.level_at = self.level_at.copy()
        made.run_end = self.run_end.copy()
        made.short_end = self.short_end.copy()
        made.small_at = self.small_at.copy()
        made.runs = self.runs
        made.runs_at = self.runs_at
        made.pivots = self.pivots.copy()
        made.x = self.x.copy()
        made.t = StWords[DType.int64, False](self.t.count, Int(self.t.host.unsafe_ptr()))
        _ = len(self.t.host)  # read through its address above
        made.places = self.places
        made.z = self.z.copy()
        made.values = self.values
        made.factors = self.factors
        made.label = self.label.copy()
        made.tree = self.tree.copy()
        made.tree_levels = self.tree_levels
        return made^

    def column(self, k: Int) -> Int:
        """The column of A at pivot column k."""
        return Int(self.x[self.fronts + k])

    def word(self, front: Int, what: Int) -> Int:
        """A word of a front's (F_*)."""
        return Int(self.t.host[front * LU_FRONT + what])


def _tree(t: SpCsr, order: List[Int32], rows: Int) -> List[Int]:
    """The parent of each column of A's columns in `order` (t = A^T) in the elimination tree of A^T A; -1: a root."""
    var n = len(order)
    var parent = List[Int](length=n, fill=-1)
    var above = List[Int](length=n, fill=-1)  # a column's furthest known ancestor
    var before = List[Int](length=rows, fill=-1)  # the last column that held an entry in a row
    for k in range(n):
        var c = Int(order[k])
        for e in range(Int(t.ptr.host[c]), Int(t.ptr.host[c + 1])):
            var r = Int(t.idx.host[e])
            var i = before[r]
            while i != -1 and i < k:
                var up = above[i]
                above[i] = k
                if up == -1:
                    parent[i] = k
                i = up
            before[r] = k
    return parent^


def _postorder(parent: List[Int]) -> List[Int]:
    """The columns with every subtree's together and before its root, a parent's children in ascending order."""
    var n = len(parent)
    var child = List[Int](length=n + 1, fill=-1)  # (n: the roots)
    var sibling = List[Int](length=n, fill=-1)
    for back in range(n):
        var k = n - 1 - back
        var up = parent[k] if parent[k] >= 0 else n
        sibling[k] = child[up]
        child[up] = k
    var made = List[Int](capacity=n)
    var stack = List[Int]()
    var root = child[n]
    while root >= 0:
        stack.append(root)
        while len(stack) > 0:
            var top = stack[len(stack) - 1]
            var down = child[top]
            if down >= 0:
                child[top] = sibling[down]
                stack.append(down)
            else:
                _ = stack.pop()
                made.append(top)
        root = sibling[root]
    return made^


def column_tree(a: SpCsr, t: SpCsr, spec: Int) raises -> ColumnTree:
    """The elimination tree of the square A's columns (t = A^T) in the ordering `spec`, in postorder."""
    var n = a.rows
    var tree = ColumnTree(n)
    var order = column_order(spec & ~PERMC_SYMMETRIC, a, t)
    var natural_parent = _tree(t, order, n)
    var post = _postorder(natural_parent)
    var renamed = List[Int](length=n, fill=0)
    for k in range(n):
        tree.column.append(order[post[k]])
        tree.place[Int(tree.column[k])] = k
        renamed[post[k]] = k
        tree.label.append(Int32(post[k] if spec == PERMC_NATURAL or (spec & PERMC_SYMMETRIC) != 0 else k))
    for k in range(n):
        if natural_parent[post[k]] >= 0:
            tree.parent[k] = renamed[natural_parent[post[k]]]
    for k in range(n):  # (a column's children come before it: its level is whole when it is reached)
        tree.levels = max(tree.levels, tree.level[k] + 1)
        if tree.parent[k] >= 0:
            tree.below[tree.parent[k]] += tree.below[k]
            tree.level[tree.parent[k]] = max(tree.level[tree.parent[k]], tree.level[k] + 1)
    # the rows by their first column
    for r in range(n):
        var least = n
        for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
            least = min(least, tree.place[Int(a.idx.host[e])])
        if least == n:
            tree.singular = True
            return tree^
        tree.lead.append(least)
        tree.row_at[least + 1] += 1
    for k in range(n):
        tree.row_at[k + 1] += tree.row_at[k]
    var taken = tree.row_at.copy()
    for r in range(n):
        tree.turn[r] = taken[tree.lead[r]]
        tree.row_of[tree.turn[r]] = r
        taken[tree.lead[r]] += 1
    return tree^


def _place_in(lists: List[Int32], first: Int, count: Int, column: Int32) -> Int:
    """The place of `column` among the `count` ascending columns from `first` on, one of which it is."""
    var lo = 0
    var hi = count
    while hi - lo > 1:
        var middle = (lo + hi) // 2
        if lists[first + middle] <= column:
            lo = middle
        else:
            hi = middle
    return lo


struct _Fronts(Movable):
    """Steps 2 and 3 of the module note on one tree of the columns of A."""
    #: the fronts' ascending columns one after the other, front g's `cols[g]` of them from `list_at[g]` on
    var lists: List[Int32]
    var first: List[Int]
    var pivots: List[Int]
    var cols: List[Int]
    var list_at: List[Int]
    var front_of: List[Int]
    var given: List[Int]  # the rows its children left
    var start: List[Int]
    var above: List[Int]
    var rows: List[Int]
    var level: List[Int]
    var levels: Int
    var words: Int
    #: a front has fewer rows than pivots; the lists passed _MOST_LISTED. Either: the rest is not made
    var singular: Bool
    var listed: Bool

    def __init__(out self, a: SpCsr, tree: ColumnTree, relax: Int) raises:
        var n = tree.n
        self.lists = List[Int32]()
        self.first = List[Int]()
        self.pivots = List[Int]()
        self.cols = List[Int]()
        self.list_at = List[Int]()
        self.front_of = List[Int](length=n, fill=-1)
        self.given = List[Int]()
        self.start = List[Int]()
        self.above = List[Int]()
        self.rows = List[Int]()
        self.level = List[Int]()
        self.levels = 0
        self.words = 0
        self.singular = False
        self.listed = True
        var relaxed = List[Int](length=n, fill=-1)  # the root of the relaxed subtree that starts at a column
        for k in range(n):
            if tree.below[k] <= relax and (tree.parent[k] < 0 or tree.below[tree.parent[k]] > relax):
                relaxed[k - tree.below[k] + 1] = k
        var seen = List[Int](length=n, fill=-1)
        var found = List[Int32]()  # a front's columns past its pivots: one buffer for all the fronts
        var j = 0
        while j < n:
            if len(self.lists) > _MOST_LISTED:
                self.listed = False
                return
            var end = relaxed[j] if relaxed[j] >= 0 else j
            found.clear()
            for at in range(tree.row_at[j], tree.row_at[end + 1]):
                var r = tree.row_of[at]
                for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                    var c = tree.place[Int(a.idx.host[e])]
                    if c > end and seen[c] != j:
                        seen[c] = j
                        found.append(Int32(c))
            if end == j:
                var c = j - 1
                while c > j - tree.below[j]:  # j's children, the last first
                    var g = self.front_of[c]
                    for at in range(self.list_at[g] + self.pivots[g], self.list_at[g] + self.cols[g]):
                        var one = Int(self.lists[at])
                        if one > j and seen[one] != j:
                            seen[one] = j
                            found.append(Int32(one))
                    c -= tree.below[c]
                if tree.below[j] > 1 and tree.below[j - 1] == tree.below[j] - 1:
                    var g = self.front_of[j - 1]
                    if self.cols[g] - self.pivots[g] == len(found) + 1:
                        self.pivots[g] += 1  # the same columns: j joins its only child's front
                        self.front_of[j] = g
                        j += 1
                        continue
            sort(found)
            self.list_at.append(len(self.lists))
            self.first.append(j)
            self.pivots.append(end - j + 1)
            self.cols.append(end - j + 1 + len(found))
            for c in range(j, end + 1):
                self.front_of[c] = len(self.first) - 1
                self.lists.append(Int32(c))
            self.lists.extend(Span(found))
            j = end + 1
        var fronts = len(self.first)
        self.given = List[Int](length=fronts, fill=0)
        self.start = List[Int](length=fronts, fill=0)
        self.above = List[Int](length=fronts, fill=-1)
        self.rows = List[Int](length=fronts, fill=0)
        self.level = List[Int](length=fronts, fill=0)
        for g in range(fronts):
            var after = self.first[g] + self.pivots[g]
            self.rows[g] = self.given[g] + tree.row_at[after] - tree.row_at[self.first[g]]
            if self.rows[g] < self.pivots[g]:
                self.singular = True
                return
            self.words += self.rows[g] * self.cols[g]
            self.levels = max(self.levels, self.level[g] + 1)
            var up = tree.parent[after - 1]
            if up >= 0:
                var p = self.front_of[up]
                self.above[g] = p
                self.start[g] = self.given[p]
                self.given[p] += self.rows[g] - self.pivots[g]
                self.level[p] = max(self.level[p], self.level[g] + 1)

    def whole(self) -> Bool:
        return self.listed and not self.singular

    def work(self) -> Int:
        """The words of the fronts, each written at least once, and the fused steps of their eliminations: p pivots of a front
        of r rows and c columns take the sum of (r - 1 - k)(c - 1 - k) over k < p."""
        var steps = self.words
        for g in range(len(self.first)):  # small-loop(one number a front, once a plan)
            var p = self.pivots[g]
            var below = self.rows[g] - 1
            var beside = self.cols[g] - 1
            steps += p * below * beside - (below + beside) * (p * (p - 1) // 2) + (p - 1) * p * (2 * p - 1) // 6
        return steps

    def cost(self) -> Int:
        """What a factorization on these fronts takes, in fused steps: their work, and _LEVEL_STEPS a level."""
        return self.work() + self.levels * _LEVEL_STEPS

    def deep(self) -> Bool:
        """The levels, and not the work, are most of the cost, and they are more than twice those of a balanced binary
        tree of as many fronts: a shallower tree has something to win."""
        var balanced = 0
        var left = len(self.first)
        while left > 0:  # small-loop(the bits of one number)
            balanced += 1
            left //= 2
        return self.levels > 2 * balanced and self.levels * _LEVEL_STEPS > self.work()


def lu_plan(a: SpCsr, t: SpCsr, spec: Int, relax: Int, most: Int) raises -> LuPlan:
    """The fronts of the square A (t = A^T, no empty matrix) in the ordering `spec`, of at most `most` words.

    THE ORDER OF A CALLER THAT NAMES NONE (PERMC_AUTO). COLAMD's, whose fill is low, unless its fronts' tree is deep
    (`_Fronts.deep`: a chain-like matrix, tridiagonal or banded, peels from its end and has a level a front) and the
    fronts of the shallow order cost less (`_Fronts.cost`). Both are counts of A's structure, compared before the room of
    the column's memory is looked at, so every machine and every column of the library takes the same order. A matrix whose
    tree is not deep is ordered once, as under 'COLAMD'; a deep one is ordered twice, once a call.

    WHAT THE SHALLOW ORDER MAY ADD. With T = _LEVEL_STEPS, it is taken only when its work is less than COLAMD's by the
    levels it saves, work_s < work_c + T (levels_c - levels_s), and work_c < T levels_c: every added word and step is paid
    by a launch saved, and the fronts hold fewer than 2 T levels_c words. By structure, n columns:
      a chain (tridiagonal)   COLAMD: n levels, 2 rows and 3 columns a front, 6 words and 2 steps. Shallow: about log n
                              levels, fronts of at most 2 pivots, 6 rows and 6 columns, 36 words and 41 steps. T is 87,381:
                              the shallow one
      a band, b each side     COLAMD: n levels, one pivot in b + 1 rows and 2 b + 1 columns, about 2 b^2 words and as many
                              steps a column. Shallow: separators of 2 b pivots in 4 b rows and 6 b columns, 24 b^2 words and
                              (48 - 20 + 8 / 3) b^3 steps, about 15 b^2 steps a column: less than 4 b^2 + T up to b of about
                              90; COLAMD's after that
      an arrow                its full row makes every order one chain of columns, which is one front of one level: COLAMD's
      a k x k grid            work of order k^3 under a tree of order k levels: COLAMD's from k in the tens on; a small
                              grid whose levels cost more than its work takes the cheaper of the two
      a random structure      it fills in: the last front holds a fixed part of n^2 words and its elimination that of n^3
                              steps, more than n levels cost once n is in the thousands: COLAMD's"""
    var n = a.rows
    var plan = LuPlan()
    plan.n = n
    # 1. the tree, and the columns in its postorder
    var tree = column_tree(a, t, spec)
    if tree.singular:
        plan.tree_levels = tree.levels
        plan.singular = True
        return plan^
    # 2 and 3. the fronts, their rows and levels
    var f = _Fronts(a, tree, relax)
    if (spec & ~PERMC_SYMMETRIC) == PERMC_AUTO and f.whole() and f.deep():
        var other_tree = column_tree(a, t, PERMC_SHALLOW | (spec & PERMC_SYMMETRIC))
        var other = _Fronts(a, other_tree, relax)
        if other.whole() and other.cost() < f.cost():
            swap(tree, other_tree)
            swap(f, other)
    plan.tree_levels = tree.levels
    if f.singular:
        plan.singular = True
        return plan^
    if not f.listed or f.words > most:
        plan.wide = True
        swap(plan.tree, tree)
        return plan^
    var fronts = len(f.first)
    var levels = f.levels
    plan.fronts = fronts
    # the subtrees a solve walks in one thread each: the fronts are in postorder, so a subtree is a run of them
    var held = List[Int](length=fronts, fill=0)  # the words of a front's subtree
    var under = List[Int](length=fronts, fill=1)  # and its fronts
    for g in range(fronts):  # (a front's children come before it)
        held[g] += f.rows[g] * f.cols[g]
        if f.above[g] >= 0:
            held[f.above[g]] += held[g]
            under[f.above[g]] += under[g]
    # the schedule: by level, the small fronts first (those of a solve's runs, the others of few words, the rest), the
    # large ones by descending pivots
    var small = List[List[Int]]()
    var large = List[List[Int]]()
    for _ in range(levels):
        small.append(List[Int]())
        large.append(List[Int]())
    for g in range(fronts):
        var l = f.level[g]
        if f.rows[g] * f.cols[g] <= LU_SMALL_WORDS:
            small[l].append(g)
        else:
            large[l].append(g)
            var at = len(large[l]) - 1
            while at > 0 and f.pivots[large[l][at - 1]] < f.pivots[g]:
                large[l][at] = large[l][at - 1]
                at -= 1
            large[l][at] = g
    for l in range(levels):
        plan.level_at.append(len(plan.x))
        for part in range(3):  # small-loop(the three kinds of small fronts)
            for at in range(len(small[l])):
                var g = small[l][at]
                var kind = 2
                if held[g] <= LU_RUN_WORDS:
                    kind = 0
                elif f.rows[g] * f.cols[g] <= LU_RUN_WORDS:
                    kind = 1
                if kind == part:
                    plan.x.append(Int32(g))
            if part == 0:
                plan.run_end.append(len(plan.x))
            elif part == 1:
                plan.short_end.append(len(plan.x))
        plan.small_at.append(len(plan.x))
        for at in range(len(large[l])):
            plan.x.append(Int32(large[l][at]))
    plan.level_at.append(len(plan.x))
    plan.x.extend(tree.column.copy())
    var lists_at = len(plan.x)
    plan.x.extend(f.lists.copy())
    # the words
    var sums = fronts * LU_FRONT
    plan.places = sums + LU_SUMS * (fronts + 1)
    plan.t = StWords[DType.int64, False](plan.places + a.nnz())
    var state = Z_PIVOTS + n  # past the rows' ids: the search's words
    for g in range(fronts):
        state += f.rows[g]
    var ids_at = Z_PIVOTS + n
    for g in range(fronts):
        var w = g * LU_FRONT
        var rows = f.rows[g]
        var cols = f.cols[g]
        var pivots = f.pivots[g]
        plan.t.host[w + F_VALUES] = Int64(plan.values)
        plan.t.host[w + F_ROWS] = Int64(rows)
        plan.t.host[w + F_PIVOTS] = Int64(pivots)
        plan.t.host[w + F_COLS] = Int64(cols)
        plan.t.host[w + F_IDS] = Int64(ids_at)
        plan.t.host[w + F_LIST] = Int64(lists_at + f.list_at[g])
        plan.t.host[w + F_FIRST] = Int64(f.first[g])
        plan.t.host[w + F_PARENT] = Int64(f.above[g])
        plan.t.host[w + F_START] = Int64(f.start[g])
        plan.t.host[w + F_MAP] = Int64(len(plan.x))
        plan.t.host[w + F_SCAN] = Int64(state)
        state += 2 * ((rows + LU_CHUNK - 1) // LU_CHUNK)
        plan.t.host[w + F_FACTOR] = Int64(plan.factors)
        plan.values += rows * cols
        plan.factors += pivots * cols + (rows - pivots) * pivots
        ids_at += rows
        if f.above[g] >= 0:
            var p = f.above[g]
            var at = 0
            for k in range(pivots, cols):  # both lists ascend
                while f.lists[f.list_at[p] + at] != f.lists[f.list_at[g] + k]:
                    at += 1
                plan.x.append(Int32(at))
    plan.runs_at = len(plan.x)
    for g in range(fronts):
        if held[g] <= LU_RUN_WORDS and (f.above[g] < 0 or held[f.above[g]] > LU_RUN_WORDS):
            plan.x.append(Int32(g - under[g] + 1))
            plan.x.append(Int32(g))
            plan.runs += 1
    plan.z = List[Int32](length=state, fill=Int32(0))
    for at in range(fronts):
        var g = Int(plan.x[at])
        var rows = f.rows[g]
        var cols = f.cols[g]
        plan.pivots.append(f.pivots[g])
        plan.t.host[sums + SUM_ROWS * (fronts + 1) + at + 1] = Int64(rows)
        plan.t.host[sums + SUM_COLS * (fronts + 1) + at + 1] = Int64(cols)
        plan.t.host[sums + SUM_CHUNKS * (fronts + 1) + at + 1] = Int64((rows + LU_CHUNK - 1) // LU_CHUNK)
        plan.t.host[sums + SUM_TILES * (fronts + 1) + at + 1] = Int64(rows * ((cols + LU_TILE - 1) // LU_TILE))
    for kind in range(LU_SUMS):
        for at in range(fronts):
            var w = sums + kind * (fronts + 1) + at
            plan.t.host[w + 1] += plan.t.host[w]
    # the rows of A in their fronts, and the place of every entry
    var row_place = List[Int](capacity=n)  # where a row's words begin
    var row_front = List[Int](capacity=n)
    for r in range(n):
        var g = f.front_of[tree.lead[r]]
        var i = f.given[g] + tree.turn[r] - tree.row_at[f.first[g]]
        plan.z[plan.word(g, F_IDS) + i] = Int32(r)
        row_place.append(plan.word(g, F_VALUES) + i * f.cols[g])
        row_front.append(g)
    var tasks = sp_tasks(n, a.nnz())
    var chunk = host_predict_chunk(n, tasks)
    var table = StWords[DType.int64, False](1)
    swap(table, plan.t)
    var at_places = plan.places

    def part(task: Int) {mut table, imm a, imm tree, imm f, imm row_place, imm row_front, imm at_places, imm n, imm chunk}:
        for r in range(task * chunk, min((task + 1) * chunk, n)):  # parallel: this task's rows
            var g = row_front[r]
            for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                var column = Int32(tree.place[Int(a.idx.host[e])])
                table.host[at_places + e] = Int64(row_place[r] + _place_in(f.lists, f.list_at[g], f.cols[g], column))

    host_parallelize(part, tasks, a.nnz())
    swap(table, plan.t)
    swap(plan.label, tree.label)
    return plan^
