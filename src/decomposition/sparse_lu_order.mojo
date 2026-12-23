# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FILL-REDUCING COLUMN ORDERINGS OF A SPARSE LU (lane w786, 2026-12-23), under SciPy's `permc_spec` words:

  NATURAL        the columns as they are
  MMD_ATA        multiple minimum degree on the graph of A^T A (Liu 1985)
  MMD_AT_PLUS_A  the same on the graph of A^T + A
  COLAMD         column approximate minimum degree (Davis, Gilbert, Larimore and Ng 2004)

ONE ELIMINATION GAME, `_eliminated`: a graph is held as CLIQUES of columns. For A^T A the cliques are the rows of A (the
product is never formed), for A^T + A its edges. Eliminating a column joins its cliques into one without it. EXACT, the
minimum-degree words: a column's score is the true number of columns it shares a clique with, and every column of the
least score that no elimination of the round touched is eliminated before the scores are made again (Liu's multiple
elimination). Not EXACT, COLAMD: the score is COLAMD's bound, the sum of its cliques' sizes outside the last pivot's
clique, one pivot a round, a clique inside the pivot's absorbed; rows with more than max(16, 10 sqrt(N)) entries are left
out and columns with more go last. Both: a column left with the pivot's clique alone is eliminated with it, columns with
the same cliques are one from then on, a tie goes to the column put on its list last (at the start, the lowest one).

SERIAL BY NATURE, ON THE HOST ON EVERY COLUMN: each choice reads the graph the choices before it made. It reads the
matrix' structure and never its values; the entry's doc says so (decomposition/sparse_direct_fn_entry.mojo). State: none."""
from decomposition.sparse_matrix64 import SpCsr

comptime PERMC_NATURAL = 0
comptime PERMC_MMD_ATA = 1
comptime PERMC_MMD_AT_PLUS_A = 2
comptime PERMC_COLAMD = 3

comptime _ALIVE = 0
comptime _GONE = 1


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


def _eliminated[EXACT: Bool](n: Int, var g: _Cliques, var last: List[Int32]) raises -> List[Int32]:
    """The order in which the game takes the columns, the columns of `last` (in no clique of g) at its end."""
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
    for back in range(n):
        var c = n - 1 - back
        if state[c] != _ALIVE:
            continue
        var score = 0
        comptime if EXACT:
            stamp += 1
            seen[c] = stamp
            for at in range(c_start[c], c_start[c] + c_count[c]):
                var e = of[at]
                for m in range(g.start[e], g.start[e] + g.count[e]):
                    var j = Int(g.members[m])
                    if seen[j] != stamp:
                        seen[j] = stamp
                        score += 1
        else:
            for at in range(c_start[c], c_start[c] + c_count[c]):
                score += g.weight[of[at]] - 1
        lists.put(c, min(score, max(left - 1, 0)))
    var touched = List[Int]()
    var in_round = List[Bool](length=n, fill=False)
    var hash_head = List[Int](length=n + 1, fill=-1)
    var hash_next = List[Int](length=n, fill=-1)
    var hash_of = List[Int](length=n, fill=-1)
    while left > 0:
        while lists.head[lists.low] < 0:
            lists.low += 1
        var least = lists.low
        touched.clear()
        var pivot_clique = -1
        while lists.head[least] >= 0:
            var c = lists.head[least]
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
        for k in range(len(touched)):
            var j = touched[k]
            if state[j] != _ALIVE:
                continue
            hash_head[hash_of[j]] = -1
            var score = 0
            comptime if EXACT:
                stamp += 1
                seen[j] = stamp
                for at in range(c_start[j], c_start[j] + c_count[j]):
                    var e = of[at]
                    for m in range(g.start[e], g.start[e] + g.count[e]):
                        var other = Int(g.members[m])
                        if state[other] == _ALIVE and seen[other] != stamp:
                            seen[other] = stamp
                            score += size[other]
            else:
                for at in range(c_start[j], c_start[j] + c_count[j]):
                    var e = of[at]
                    score += (g.weight[e] - size[j]) if e == pivot_clique else outside[e]
            lists.put(j, min(score, left - size[j]))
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


def _colamd(a: SpCsr, t: SpCsr) raises -> List[Int32]:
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
    return _eliminated[False](n, g^, dense^)


def column_order(spec: Int, a: SpCsr, t: SpCsr) raises -> List[Int32]:
    """The columns of the square A (t its transpose) in the order `spec` (PERMC_*) eliminates them."""
    if spec == PERMC_COLAMD:
        return _colamd(a, t)
    if spec == PERMC_MMD_ATA:
        return _eliminated[True](a.cols, _row_cliques(a, a.cols), List[Int32]())
    if spec == PERMC_MMD_AT_PLUS_A:
        return _eliminated[True](a.cols, _edge_cliques(a, t), List[Int32]())
    var order = List[Int32](capacity=a.cols)
    for c in range(a.cols):  # small-loop(the columns, counted)
        order.append(Int32(c))
    return order^
