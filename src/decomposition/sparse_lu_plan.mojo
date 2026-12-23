# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SYMBOLIC STEP OF A SPARSE LU (lane w786, 2026-12-23): from the structure of a square A and a column ordering, the
fronts decomposition/sparse_lu_cells.mojo eliminates, their places and the order they are taken in.

  1. The column elimination tree: the elimination tree of A^T A (Liu's algorithm with the rows of A as cliques, so the
     product is never formed), then a postorder of it, so that a subtree's columns are neighbours. Whatever rows the
     pivoting takes, columns of different subtrees never meet (Gilbert and Ng 1993).
  2. The fronts: consecutive columns of one structure in the Cholesky factor of A^T A, a bound of U's under any pivoting,
     are one front; a subtree of at most `relax` columns is one front too, its structures joined (SuperLU's relaxed
     supernodes).
  3. The levels: a front comes after its children. The fronts of one level are independent: they are eliminated, and
     solved with, side by side.

The numbers are structural, so the storage is fixed before a pivot is known. A matrix with a zero row or column, or with
fewer rows than some of its columns need, is singular whatever its values and is refused here.

permc_spec='NATURAL' answers the columns in their own order (perm_c the identity, as SciPy's): the postorder only
renumbers independent columns, so the factors of the order as given are these with their rows and columns renamed
(`label`).

SERIAL BY NATURE, ON THE HOST ON EVERY COLUMN: a column's place depends on the columns before it. It reads the structure,
never a value. The places of A's entries are independent of each other and are found over the host's cores. State: none."""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from decomposition.sparse_lu_cells import (
    F_COLS, F_FACTOR, F_FIRST, F_IDS, F_LIST, F_MAP, F_MARKS, F_PARENT, F_PIVOTS, F_ROWS, F_SCAN, F_START, F_VALUES,
    LU_CHUNK, LU_FRONT, LU_SMALL_WORDS, LU_SUMS, LU_TILE, SUM_CHUNKS, SUM_COLS, SUM_PIVOTS, SUM_ROWS, SUM_TILES, Z_PIVOTS,
)
from decomposition.sparse_lu_order import PERMC_NATURAL, column_order
from decomposition.sparse_matrix64 import SpCsr, SpI32, sp_tasks
from decomposition.structured_run import StWords
from x_decomp.cells import I32Ptr

#: SciPy's refusal of a singular matrix by a factorization (spsolve has words of its own)
comptime LU_SINGULAR = "RuntimeError: Factor is exactly singular"
#: the most words of the fronts (8 TiB: past any device's memory, before an allocation is asked for)
comptime _MOST_WORDS = 1 << 40


struct LuPlan(Movable):
    """The fronts of one structure."""
    var n: Int
    var fronts: Int
    #: the schedule's places: level l is level_at[l] .. level_at[l + 1], its small fronts end at small_at[l]
    var level_at: List[Int]
    var small_at: List[Int]
    #: the pivots of the front at each place (the large ones of a level by descending count)
    var pivots: List[Int]
    #: the front at each place, then the column of A at each pivot column, the fronts' lists and their maps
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

    def __init__(out self) raises:
        self.n = 0
        self.fronts = 0
        self.level_at = List[Int]()
        self.small_at = List[Int]()
        self.pivots = List[Int]()
        self.x = List[Int32]()
        self.t = StWords[DType.int64, False](1)
        self.places = 0
        self.z = List[Int32]()
        self.values = 0
        self.factors = 0
        self.label = List[Int32]()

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


def _place_in(list: I32Ptr, count: Int, column: Int32) -> Int:
    """The place of `column` among `count` ascending columns, one of which it is."""
    var lo = 0
    var hi = count
    while hi - lo > 1:
        var middle = (lo + hi) // 2
        if list[middle] <= column:
            lo = middle
        else:
            hi = middle
    return lo


def lu_plan(a: SpCsr, t: SpCsr, spec: Int, relax: Int, marks: Bool, singular: String) raises -> LuPlan:
    """The fronts of the square A (t = A^T, no empty matrix) in the ordering `spec`; `marks`: room for the quotas',
    `singular`: the refusal of a matrix whose structure is singular."""
    var n = a.rows
    var plan = LuPlan()
    plan.n = n
    # 1. the tree, and the columns in its postorder
    var order = column_order(spec, a, t)
    var natural_parent = _tree(t, order, n)
    var post = _postorder(natural_parent)
    var column = List[Int32](capacity=n)
    var place = List[Int](length=n, fill=0)
    var renamed = List[Int](length=n, fill=0)
    for k in range(n):
        column.append(order[post[k]])
        place[Int(column[k])] = k
        renamed[post[k]] = k
        plan.label.append(Int32(post[k] if spec == PERMC_NATURAL else k))
    var parent = List[Int](length=n, fill=-1)
    for k in range(n):
        if natural_parent[post[k]] >= 0:
            parent[k] = renamed[natural_parent[post[k]]]
    var below = List[Int](length=n, fill=1)  # the columns of k's subtree
    for k in range(n):
        if parent[k] >= 0:
            below[parent[k]] += below[k]
    # the rows by their first column
    var lead = List[Int](capacity=n)
    var row_at = List[Int](length=n + 1, fill=0)
    for r in range(n):
        var least = n
        for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
            least = min(least, place[Int(a.idx.host[e])])
        if least == n:
            raise Error(singular)
        lead.append(least)
        row_at[least + 1] += 1
    for k in range(n):
        row_at[k + 1] += row_at[k]
    var taken = row_at.copy()
    var row_of = List[Int](length=n, fill=0)
    var turn = List[Int](length=n, fill=0)  # a row's number among the rows by first column
    for r in range(n):
        turn[r] = taken[lead[r]]
        row_of[turn[r]] = r
        taken[lead[r]] += 1
    # 2. the fronts, each with its ascending columns in `lists`
    var relaxed = List[Int](length=n, fill=-1)  # the root of the relaxed subtree that starts at a column
    for k in range(n):
        if below[k] <= relax and (parent[k] < 0 or below[parent[k]] > relax):
            relaxed[k - below[k] + 1] = k
    var lists = List[Int32]()
    var first = List[Int]()
    var pivots = List[Int]()
    var cols = List[Int]()
    var list_at = List[Int]()
    var front_of = List[Int](length=n, fill=-1)
    var seen = List[Int](length=n, fill=-1)
    var j = 0
    while j < n:
        var end = relaxed[j] if relaxed[j] >= 0 else j
        var found = List[Int32]()
        for at in range(row_at[j], row_at[end + 1]):
            var r = row_of[at]
            for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                var c = place[Int(a.idx.host[e])]
                if c > end and seen[c] != j:
                    seen[c] = j
                    found.append(Int32(c))
        if end == j:
            var c = j - 1
            while c > j - below[j]:  # j's children, the last first
                var g = front_of[c]
                for at in range(list_at[g] + pivots[g], list_at[g] + cols[g]):
                    var one = Int(lists[at])
                    if one > j and seen[one] != j:
                        seen[one] = j
                        found.append(Int32(one))
                c -= below[c]
            if below[j] > 1 and below[j - 1] == below[j] - 1:
                var g = front_of[j - 1]
                if cols[g] - pivots[g] == len(found) + 1:
                    pivots[g] += 1  # the same columns: j joins its only child's front
                    front_of[j] = g
                    j += 1
                    continue
        sort(found)
        list_at.append(len(lists))
        first.append(j)
        pivots.append(end - j + 1)
        cols.append(end - j + 1 + len(found))
        for c in range(j, end + 1):
            front_of[c] = len(first) - 1
            lists.append(Int32(c))
        lists.extend(found^)
        j = end + 1
    # 3. the rows of each front, and its level
    var fronts = len(first)
    plan.fronts = fronts
    var given = List[Int](length=fronts, fill=0)  # the rows its children left
    var start = List[Int](length=fronts, fill=0)
    var above = List[Int](length=fronts, fill=-1)
    var rows = List[Int](length=fronts, fill=0)
    var level = List[Int](length=fronts, fill=0)
    var levels = 0
    for g in range(fronts):
        rows[g] = given[g] + row_at[first[g] + pivots[g]] - row_at[first[g]]
        if rows[g] < pivots[g]:
            raise Error(singular)
        levels = max(levels, level[g] + 1)
        var up = parent[first[g] + pivots[g] - 1]
        if up >= 0:
            var p = front_of[up]
            above[g] = p
            start[g] = given[p]
            given[p] += rows[g] - pivots[g]
            level[p] = max(level[p], level[g] + 1)
    # the schedule: by level, the small fronts first, the large ones by descending pivots
    var small = List[List[Int]]()
    var large = List[List[Int]]()
    for _ in range(levels):
        small.append(List[Int]())
        large.append(List[Int]())
    for g in range(fronts):
        if rows[g] * cols[g] <= LU_SMALL_WORDS:
            small[level[g]].append(g)
        else:
            large[level[g]].append(g)
            var at = len(large[level[g]]) - 1
            while at > 0 and pivots[large[level[g]][at - 1]] < pivots[g]:
                large[level[g]][at] = large[level[g]][at - 1]
                at -= 1
            large[level[g]][at] = g
    for l in range(levels):
        plan.level_at.append(len(plan.x))
        for at in range(len(small[l])):
            plan.x.append(Int32(small[l][at]))
        plan.small_at.append(len(plan.x))
        for at in range(len(large[l])):
            plan.x.append(Int32(large[l][at]))
    plan.level_at.append(len(plan.x))
    plan.x.extend(column^)
    var lists_at = len(plan.x)
    plan.x.extend(lists.copy())
    # the words
    var sums = fronts * LU_FRONT
    plan.places = sums + LU_SUMS * (fronts + 1)
    plan.t = StWords[DType.int64, False](plan.places + a.nnz())
    var ids = Z_PIVOTS + n
    for g in range(fronts):
        ids += rows[g]
    var state = ids  # past the rows' ids: the search's words and the marks
    var ids_at = Z_PIVOTS + n
    for g in range(fronts):
        var w = g * LU_FRONT
        plan.t.host[w + F_VALUES] = Int64(plan.values)
        plan.t.host[w + F_ROWS] = Int64(rows[g])
        plan.t.host[w + F_PIVOTS] = Int64(pivots[g])
        plan.t.host[w + F_COLS] = Int64(cols[g])
        plan.t.host[w + F_IDS] = Int64(ids_at)
        plan.t.host[w + F_LIST] = Int64(lists_at + list_at[g])
        plan.t.host[w + F_FIRST] = Int64(first[g])
        plan.t.host[w + F_PARENT] = Int64(above[g])
        plan.t.host[w + F_START] = Int64(start[g])
        plan.t.host[w + F_MAP] = Int64(len(plan.x))
        plan.t.host[w + F_SCAN] = Int64(state)
        state += 2 * ((rows[g] + LU_CHUNK - 1) // LU_CHUNK)
        plan.t.host[w + F_MARKS] = Int64(state)
        if marks:
            state += max(rows[g], cols[g])
        plan.t.host[w + F_FACTOR] = Int64(plan.factors)
        plan.values += rows[g] * cols[g]
        plan.factors += pivots[g] * cols[g] + (rows[g] - pivots[g]) * pivots[g]
        ids_at += rows[g]
        if above[g] >= 0:
            var p = above[g]
            var at = 0
            for k in range(pivots[g], cols[g]):  # both lists ascend
                while lists[list_at[p] + at] != lists[list_at[g] + k]:
                    at += 1
                plan.x.append(Int32(at))
    plan.z = List[Int32](length=state, fill=Int32(0))
    if plan.values > _MOST_WORDS or len(plan.x) > 2147483647:
        raise Error("MemoryError: mojolearn.sparse.linalg: the factorization would hold " + String(plan.values)
            + " words; another permc_spec may need fewer")
    for at in range(fronts):
        var g = Int(plan.x[at])
        plan.pivots.append(pivots[g])
        plan.t.host[sums + SUM_ROWS * (fronts + 1) + at + 1] = Int64(rows[g])
        plan.t.host[sums + SUM_COLS * (fronts + 1) + at + 1] = Int64(cols[g])
        plan.t.host[sums + SUM_CHUNKS * (fronts + 1) + at + 1] = Int64((rows[g] + LU_CHUNK - 1) // LU_CHUNK)
        plan.t.host[sums + SUM_TILES * (fronts + 1) + at + 1] = Int64(rows[g] * ((cols[g] + LU_TILE - 1) // LU_TILE))
        plan.t.host[sums + SUM_PIVOTS * (fronts + 1) + at + 1] = Int64(pivots[g])
    for kind in range(LU_SUMS):
        for at in range(fronts):
            var w = sums + kind * (fronts + 1) + at
            plan.t.host[w + 1] += plan.t.host[w]
    # the rows of A in their fronts, and the place of every entry
    var row_place = StWords[DType.int64, False](n)  # where a row's words begin
    var row_list = SpI32(n)  # where its front's list begins, and how many columns it has
    var row_cols = SpI32(n)
    var places = SpI32(n)
    for r in range(n):
        places.host[r] = Int32(place[r])
        var g = front_of[lead[r]]
        var i = given[g] + turn[r] - row_at[first[g]]
        var at = plan.word(g, F_IDS) + i
        plan.z[at] = Int32(r)
        row_place.host[r] = Int64(plan.word(g, F_VALUES) + i * cols[g])
        row_list.host[r] = Int32(list_at[g])
        row_cols.host[r] = Int32(cols[g])
    var tasks = sp_tasks(n, a.nnz())
    var chunk = host_predict_chunk(n, tasks)
    var listed = SpI32(len(lists), Int(lists.unsafe_ptr()))
    _ = len(lists)  # read through its address above
    var dst = plan.t.at() + plan.places
    var words = row_place.at()
    var lp = listed.at()
    var rl = row_list.at()
    var rc = row_cols.at()
    var cp = places.at()
    var ap = a.ptr.at()
    var ai = a.idx.at()

    def part(task: Int) {imm lp, imm rl, imm rc, imm cp, imm ap, imm ai, imm words, imm dst, imm n, imm chunk}:
        for r in range(task * chunk, min((task + 1) * chunk, n)):  # parallel: this task's rows
            for e in range(Int(ap[r]), Int(ap[r + 1])):
                dst[e] = words[r] + Int64(_place_in(lp + Int(rl[r]), Int(rc[r]), cp[Int(ai[e])]))

    host_parallelize(part, tasks, a.nnz())
    plan.t.keep()  # read and written through their words above
    row_place.keep()
    listed.keep()
    row_list.keep()
    row_cols.keep()
    places.keep()
    return plan^
