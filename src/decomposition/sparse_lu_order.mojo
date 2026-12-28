# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FILL-REDUCING COLUMN ORDERINGS OF A SPARSE LU (lane w786, 2026-12-23), under SciPy's `permc_spec` words:

  NATURAL        the columns as they are
  MMD_ATA        multiple minimum degree on the graph of A^T A (Liu 1985)
  MMD_AT_PLUS_A  the same on the graph of A^T + A
  COLAMD         column approximate minimum degree (Davis, Gilbert, Larimore and Ng 2004)

A word runs the ordering it names. Without one (None) SciPy takes COLAMD; here the order is PERMC_AUTO's, below.

ONE ELIMINATION GAME, `_eliminated`: a graph is held as CLIQUES of columns. For A^T A the cliques are the rows of A (the
product is never formed), for A^T + A its edges. Eliminating a column joins its cliques into one without it. EXACT, the
minimum-degree words: a column's score is the true number of columns it shares a clique with, and every column of the
least score that no elimination of the round touched is eliminated before the scores are made again (Liu's multiple
elimination). Not EXACT, COLAMD: the score is COLAMD's bound, the sum of its cliques' sizes outside the last pivot's
clique, one pivot a round, a clique inside the pivot's absorbed; rows with more than max(16, 10 sqrt(N)) entries are left
out and columns with more go last. Both: a column left with the pivot's clique alone is eliminated with it, columns with
the same cliques are one from then on, a tie goes to the column put on its list last (at the start, the lowest one).

EVERY WORD ANSWERS A PERMUTATION, WHATEVER THE STRUCTURE (lane w798's reading). The game keeps `left`, the columns not
yet in the order. A column is put in the order exactly once: as a pivot, with a pivot (its only clique left is the
pivot's), or in the chain of the column that stands for it, which is written out when that column is. Every column
still alive and standing for itself is on a list at the start of a round: the columns a round met are taken off and put
back with their new scores, the others never leave. So the least list is not empty while `left` is above zero, a round
takes at least one column, and the game ends with every column once. A column with no entry is in no clique: COLAMD
sets it last with the dense ones (it makes the matrix singular, which the plan says), the exact game takes it first at
score 0. Repeated entries are one entry and a stored zero is an entry before the ordering sees the matrix
(decomposition/sparse_matrix64.mojo), as in SciPy, which sums duplicates and orders on the stored structure.
WHAT A WORD PROMISES: that kind of ordering, by this file's rules for ties. It does not promise the permutation SuperLU's
own COLAMD or MMD code answers for the same matrix; perm_c may differ from SciPy's while Pr A Pc = L U holds for both.

ON THE HOST ON EVERY COLUMN. It reads the matrix' structure and never its values; a factorization's record says so (its
field `execution`, decomposition/sparse_direct_fn_entry.mojo). PARALLEL: the scores, the most of the exact game's work
(each reads the cliques of its own column; `_degrees`, over the host's cores, put on the lists in the round's order, so
the split moves nothing). SERIAL BY NATURE: the choice of a pivot, the join of its cliques and the absorption, each of
which reads what the choice before it wrote. State: none."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from decomposition.sparse_matrix64 import SpCsr, sp_tasks

comptime PERMC_NATURAL = 0
comptime PERMC_SYMMETRIC = 8  # beside a code: the columns answered in that order itself, not in its tree's postorder
comptime PERMC_MMD_ATA = 1
comptime PERMC_MMD_AT_PLUS_A = 2
comptime PERMC_COLAMD = 3
#: no word of SciPy's: the ordering of a factorization that is solved with many times (decomposition/sparse_shift_run.mojo).
#: COLAMD's graph and its dense rows and columns, the EXACT game, and a round takes every column up to twice the least
#: score that no elimination of the round touched (the tolerance of Liu's multiple elimination, 1985, there `delta`). A
#: word that takes the least score alone peels a chain from its end, so a tridiagonal matrix of n rows has a tree of n
#: levels and a solve n launches; here a round takes every second supernode and the tree has about log2 n
comptime PERMC_SHALLOW = 4
#: no word of SciPy's either: this library's own order where the caller names none (permc_spec=None). COLAMD's, unless its
#: elimination tree is deep and the shallow order's costs less; the rule reads the two trees and is in
#: decomposition/sparse_lu_plan.mojo `lu_plan`. A factorization by columns, whose runs of narrow levels are one launch
#: each, takes COLAMD's (`column_order`)
comptime PERMC_AUTO = 5

comptime _ALIVE = 0
comptime _GONE = 1
#: tasks of a round's scores, at most: each holds a mark a column (8 bytes)
comptime _DEGREE_TASKS = 16


struct _Buckets(Movable):
    """The alive columns by score: doubly linked lists, the last one put in first."""
    var head: List[Int]
    var after: List[Int]
    var before: List[Int]
    var score: List[Int]  # -1: on no list
    var low: Int

    def __init__(out self, n: Int):
        self.head = List[Int](length=n + 1, fill=-1)
        self.after = List[Int](length=n, fill=-1)
        self.before = List[Int](length=n, fill=-1)
        self.score = List[Int](length=n, fill=-1)
        self.low = 0

    def put(mut self, c: Int, score: Int):
        var first = self.head[score]
        self.after[c] = first
        self.before[c] = -1
        if first >= 0:
            self.before[first] = c
        self.head[score] = c
        self.score[c] = score
        self.low = min(self.low, score)

    def take(mut self, c: Int):
        """c off its list (nothing when it is on none)."""
        if self.score[c] < 0:
            return
        if self.before[c] >= 0:
            self.after[self.before[c]] = self.after[c]
        else:
            self.head[self.score[c]] = self.after[c]
        if self.after[c] >= 0:
            self.before[self.after[c]] = self.before[c]
        self.score[c] = -1


struct _Cliques(Movable):
    """Clique e: the columns members[start[e]] .. of `count[e]`, `weight[e]` the alive columns among them (a column
    that stands for several counts them all)."""
    var start: List[Int]
    var count: List[Int]
    var weight: List[Int]
    var alive: List[Bool]
    var members: List[Int32]

    def __init__(out self):
        self.start = List[Int]()
        self.count = List[Int]()
        self.weight = List[Int]()
        self.alive = List[Bool]()
        self.members = List[Int32]()

    def close(mut self, first: Int, weight: Int):
        """The members from `first` on are a clique."""
        self.start.append(first)
        self.count.append(len(self.members) - first)
        self.weight.append(weight)
        self.alive.append(len(self.members) > first)


struct _Marks(Movable):
    """A mark a column for each task that scores; a column's mark is the number of the score that met it last."""
    var seen: List[Int]
    var scored: Int

    def __init__(out self, n: Int):
        self.seen = List[Int](length=n, fill=0)
        self.scored = 0


def _degrees(n: Int, columns: List[Int], g: _Cliques, c_start: List[Int], c_count: List[Int], of: List[Int],
             state: List[Int], size: List[Int], mut marks: _Marks, mut made: List[Int]):
    """made[k]: how many columns columns[k] shares a clique with. Each score is its own, so they are split over cores."""
    var count = len(columns)
    var work = 0
    for k in range(count):  # small-loop(the cliques of the columns scored, once each)
        var j = columns[k]
        for at in range(c_start[j], c_start[j] + c_count[j]):
            work += g.count[of[at]]
    work += count
    var tasks = min(sp_tasks(count, work), _DEGREE_TASKS)
    var chunk = host_predict_chunk(count, tasks)
    if len(marks.seen) < tasks * n:
        marks.seen = List[Int](length=tasks * n, fill=0)
    var before = marks.scored

    def part(t: Int) {mut made, mut marks, imm columns, imm g, imm c_start, imm c_count, imm of, imm state, imm size,
                      imm before, imm n, imm count, imm chunk}:
        for k in range(t * chunk, min((t + 1) * chunk, count)):  # parallel: this task's columns
            var j = columns[k]
            var stamp = before + k + 1
            marks.seen[t * n + j] = stamp
            var score = 0
            for at in range(c_start[j], c_start[j] + c_count[j]):
                var e = of[at]
                for m in range(g.start[e], g.start[e] + g.count[e]):
                    var other = Int(g.members[m])
                    if state[other] == _ALIVE and marks.seen[t * n + other] != stamp:
                        marks.seen[t * n + other] = stamp
                        score += size[other]
            made[k] = score

    host_parallelize(part, tasks, work)
    marks.scored = before + count


def _eliminated[EXACT: Bool](n: Int, var g: _Cliques, var last: List[Int32], spread: Int = 1) raises -> List[Int32]:
    """The order in which the game takes the columns, the columns of `last` (in no clique of g) at its end. An EXACT round
    takes scores up to `spread` times the least."""
    var state = List[Int](length=n, fill=_ALIVE)
    for k in range(len(last)):  # serial by nature (module note)
        state[Int(last[k])] = _GONE
    # the cliques of each column, in one list
    var c_start = List[Int](length=n + 1, fill=0)
    for at in range(len(g.members)):
        c_start[Int(g.members[at]) + 1] += 1
    for c in range(n):
        c_start[c + 1] += c_start[c]
    var c_count = List[Int](length=n, fill=0)
    var of = List[Int](length=max(len(g.members), 1), fill=0)
    for e in range(len(g.start)):
        for at in range(g.start[e], g.start[e] + g.count[e]):
            var c = Int(g.members[at])
            of[c_start[c] + c_count[c]] = e
            c_count[c] += 1
    var size = List[Int](length=n, fill=1)  # the columns c stands for, a chain from c by `chain`
    var chain = List[Int](length=n, fill=-1)
    var chain_end = List[Int](capacity=n)
    for c in range(n):
        chain_end.append(c)
    var seen = List[Int](length=n, fill=-1)  # a column's last mark
    var marked = List[Int](length=len(g.start) + n + 1, fill=-1)  # a clique's last mark (at most n are made)
    var outside = List[Int](length=len(g.start) + n + 1, fill=0)  # its weight outside the pivot's clique
    var stamp = 0
    var left = n - len(last)
    var order = List[Int32](capacity=n)
    var lists = _Buckets(n)
    lists.low = n
    var touched = List[Int]()  # the columns to score: every one, then those a round's pivots met
    for back in range(n):
        if state[n - 1 - back] == _ALIVE:
            touched.append(n - 1 - back)
    var scores = List[Int](length=n, fill=0)
    var marks = _Marks(n if EXACT else 0)
    comptime if EXACT:
        _degrees(n, touched, g, c_start, c_count, of, state, size, marks, scores)
    else:
        for k in range(len(touched)):  # small-loop(one sum an entry of the matrix)
            for at in range(c_start[touched[k]], c_start[touched[k]] + c_count[touched[k]]):
                scores[k] += g.weight[of[at]] - 1
    for k in range(len(touched)):
        lists.put(touched[k], min(scores[k], max(left - 1, 0)))
    var in_round = List[Bool](length=n, fill=False)
    var hash_head = List[Int](length=n + 1, fill=-1)
    var hash_next = List[Int](length=n, fill=-1)
    var hash_of = List[Int](length=n, fill=-1)
    while left > 0:
        while lists.head[lists.low] < 0:
            lists.low += 1
        var rung = lists.low  # the score whose list is taken from
        var most = min(rung * spread, n)
        touched.clear()
        var pivot_clique = -1
        while rung <= most:
            var c = lists.head[rung]
            if c < 0:
                rung += 1
                continue
            lists.take(c)
            state[c] = _GONE
            left -= size[c]
            var at_member = c
            while at_member >= 0:
                order.append(Int32(at_member))
                at_member = chain[at_member]
            # its cliques become one
            stamp += 1
            var first = len(g.members)
            var weight = 0
            for at in range(c_start[c], c_start[c] + c_count[c]):
                var e = of[at]
                if not g.alive[e]:
                    continue
                g.alive[e] = False
                for m in range(g.start[e], g.start[e] + g.count[e]):
                    var j = Int(g.members[m])
                    if state[j] == _ALIVE and seen[j] != stamp:
                        seen[j] = stamp
                        g.members.append(Int32(j))
                        weight += size[j]
            pivot_clique = len(g.start)
            g.close(first, weight)
            for m in range(first, len(g.members)):
                var j = Int(g.members[m])
                lists.take(j)
                # one of j's cliques at least is gone, so the new one has its place
                var kept = 0
                for at in range(c_start[j], c_start[j] + c_count[j]):
                    if g.alive[of[at]]:
                        of[c_start[j] + kept] = of[at]
                        kept += 1
                of[c_start[j] + kept] = pivot_clique
                c_count[j] = kept + 1
                if not in_round[j]:
                    in_round[j] = True
                    touched.append(j)
            comptime if not EXACT:
                break
        comptime if not EXACT:
            # what each clique met holds outside the pivot's; none of it: it is inside, and absorbed
            stamp += 1
            for k in range(len(touched)):
                var j = touched[k]
                for at in range(c_start[j], c_start[j] + c_count[j]):
                    var e = of[at]
                    if e == pivot_clique:
                        continue
                    if marked[e] != stamp:
                        marked[e] = stamp
                        outside[e] = g.weight[e]
                    outside[e] -= size[j]
                    if outside[e] == 0:
                        g.alive[e] = False
        # columns with one clique go with the pivot; columns with the same cliques become one
        for k in range(len(touched)):
            var j = touched[k]
            in_round[j] = False
            var kept = 0
            var hashed = 0
            for at in range(c_start[j], c_start[j] + c_count[j]):
                var e = of[at]
                if g.alive[e]:
                    of[c_start[j] + kept] = e
                    kept += 1
                    hashed += e
            c_count[j] = kept
            if kept == 1:
                state[j] = _GONE
                left -= size[j]
                g.weight[of[c_start[j]]] -= size[j]
                var at_member = j
                while at_member >= 0:
                    order.append(Int32(at_member))
                    at_member = chain[at_member]
                continue
            var bucket = hashed % (n + 1)
            stamp += 1
            for at in range(c_start[j], c_start[j] + kept):
                marked[of[at]] = stamp
            var i = hash_head[bucket]
            while i >= 0:
                var same = c_count[i] == kept
                if same:
                    for at in range(c_start[i], c_start[i] + kept):
                        if marked[of[at]] != stamp:
                            same = False
                            break
                if same:
                    break
                i = hash_next[i]
            if i >= 0:
                chain[chain_end[i]] = j
                chain_end[i] = chain_end[j]
                size[i] += size[j]
                state[j] = _GONE
                continue
            hash_next[j] = hash_head[bucket]
            hash_head[bucket] = j
            hash_of[j] = bucket
        var kept_columns = 0  # the columns still here, moved to the front of `touched` in their order
        for k in range(len(touched)):
            var j = touched[k]
            if state[j] == _ALIVE:
                hash_head[hash_of[j]] = -1
                touched[kept_columns] = j
                kept_columns += 1
        touched.shrink(kept_columns)
        comptime if EXACT:
            _degrees(n, touched, g, c_start, c_count, of, state, size, marks, scores)
        else:
            for k in range(kept_columns):
                var j = touched[k]
                var score = 0
                for at in range(c_start[j], c_start[j] + c_count[j]):
                    var e = of[at]
                    score += (g.weight[e] - size[j]) if e == pivot_clique else outside[e]
                scores[k] = score
        for k in range(kept_columns):
            lists.put(touched[k], min(scores[k], left - size[touched[k]]))
    order.extend(last^)
    return order^


def _row_cliques(a: SpCsr, most: Int) raises -> _Cliques:
    """Every row of at most `most` entries as a clique of its columns."""
    var g = _Cliques()
    for r in range(a.rows):  # serial by nature (module note)
        var lo = Int(a.ptr.host[r])
        var hi = Int(a.ptr.host[r + 1])
        if hi - lo > most:
            continue
        var first = len(g.members)
        for e in range(lo, hi):
            g.members.append(a.idx.host[e])
        g.close(first, hi - lo)
    return g^


def _edge_cliques(a: SpCsr, t: SpCsr) raises -> _Cliques:
    """Every edge of the graph of A^T + A as a clique of two; t is A^T, both with ascending columns."""
    var g = _Cliques()
    for r in range(a.rows):  # serial by nature (module note)
        var x = Int(a.ptr.host[r])
        var y = Int(t.ptr.host[r])
        var x_end = Int(a.ptr.host[r + 1])
        var y_end = Int(t.ptr.host[r + 1])
        while x < x_end or y < y_end:  # the two lists of r's neighbours, merged
            var cx = Int(a.idx.host[x]) if x < x_end else a.rows
            var cy = Int(t.idx.host[y]) if y < y_end else a.rows
            var c = min(cx, cy)
            if cx == c:
                x += 1
            if cy == c:
                y += 1
            if c > r:
                var first = len(g.members)
                g.members.append(Int32(r))
                g.members.append(Int32(c))
                g.close(first, 2)
    return g^


def _colamd[EXACT: Bool](a: SpCsr, t: SpCsr, spread: Int) raises -> List[Int32]:
    """The game on COLAMD's graph: the rows of A as cliques, the dense ones left out, the dense and the empty columns last."""
    var n = a.cols
    var most = 16  # and at most 10 sqrt(n), in whole numbers
    while (most + 1) * (most + 1) <= 100 * n:
        most += 1
    var dense = List[Int32]()
    var empty = List[Int32]()
    var kept = List[Bool](length=n, fill=True)
    for c in range(n):  # serial by nature (module note)
        var entries = Int(t.ptr.host[c + 1] - t.ptr.host[c])
        if entries == 0:
            empty.append(Int32(c))
            kept[c] = False
        elif entries > most:
            dense.append(Int32(c))
            kept[c] = False
    var g = _Cliques()
    for r in range(a.rows):
        var lo = Int(a.ptr.host[r])
        var hi = Int(a.ptr.host[r + 1])
        if hi - lo > most:
            continue
        var first = len(g.members)
        for e in range(lo, hi):
            if kept[Int(a.idx.host[e])]:
                g.members.append(a.idx.host[e])
        g.close(first, len(g.members) - first)
    dense.extend(empty^)
    return _eliminated[EXACT](n, g^, dense^, spread)


def column_order(spec: Int, a: SpCsr, t: SpCsr) raises -> List[Int32]:
    """The columns of the square A (t its transpose) in the order `spec` (PERMC_*) eliminates them."""
    if spec == PERMC_COLAMD or spec == PERMC_AUTO:
        return _colamd[False](a, t, 1)
    if spec == PERMC_SHALLOW:
        return _colamd[True](a, t, 2)
    if spec == PERMC_MMD_ATA:
        return _eliminated[True](a.cols, _row_cliques(a, a.cols), List[Int32]())
    if spec == PERMC_MMD_AT_PLUS_A:
        return _eliminated[True](a.cols, _edge_cliques(a, t), List[Int32]())
    var order = List[Int32](capacity=a.cols)
    for c in range(a.cols):  # small-loop(the columns, counted)
        order.append(Int32(c))
    return order^
