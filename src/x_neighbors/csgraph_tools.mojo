# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORMS AND TREES OF scipy.sparse.csgraph (lane w804, 2026-12-23): the conversions between a dense, a masked and a
sparse graph, the tree of a list of predecessors, distances along given predecessors, the matching of most edges in a
bipartite graph (Hopcroft and Karp) and the K shortest loopless paths (Yen). Weights are float64, the numbers the caller
gave.

WHERE. On the host in every library: a conversion is one pass over the entries, a matching's phase and Yen's candidates
each follow from the ones before. A GPU library says so in the call's notice (x_neighbors/graph_fn_entry.mojo). Ties are
fixed: the lowest node, and of paths of one length the one whose nodes come first.

CARE: once per call; no allocation inside a node's or an arc's step but a list's own growth. No state."""
from core.host_parallel import host_parallelize
from core.sparse_typed import SparseTriples64
from x_decomp.graph_cells import SP_NO_PRED

comptime _FAR = Float64.MAX * Float64(2)


struct Arcs(Movable):
    """A graph's arcs by row: offsets, the nodes they lead to, their weights, each row in stored order."""
    var n: Int
    var starts: List[Int]
    var to: List[Int32]
    var weights: List[Float64]

    def __init__(out self, n: Int):
        self.n = n
        self.starts = List[Int](length=n + 1, fill=0)
        self.to = List[Int32]()
        self.weights = List[Float64]()


def arcs_of(given: SparseTriples64, n: Int, dense: Bool, turned: Bool = False) -> Arcs:
    """The entries by row (`turned`: by column); of a dense graph an infinite entry or a NaN is no arc."""
    var got = Arcs(n)
    var count = len(given.vals)
    var kept = List[Int](capacity=count)
    for e in range(count):  # small-loop(one test per entry, once per call)
        var v = given.vals[e]
        if not dense or v - v == 0.0:
            kept.append(e)
            var u = Int(given.cols[e] if turned else given.rows[e])
            got.starts[u + 1] += 1
    for u in range(n):  # small-loop(one sum per row)
        got.starts[u + 1] += got.starts[u]
    var at = got.starts.copy()
    got.to = List[Int32](length=len(kept), fill=Int32(0))
    got.weights = List[Float64](length=len(kept), fill=0.0)
    for k in range(len(kept)):  # small-loop(one move per entry)
        var e = kept[k]
        var u = Int(given.cols[e] if turned else given.rows[e])
        got.to[at[u]] = given.rows[e] if turned else given.cols[e]
        got.weights[at[u]] = given.vals[e]
        at[u] += 1
    return got^


def weight_table(g: Arcs, directed: Bool) -> List[Float64]:
    """n x n: the least weight stored from u to v (undirected: in either direction), infinite where there is none."""
    var n = g.n
    var w = List[Float64](length=n * n, fill=_FAR)
    for u in range(n):  # small-loop(one compare per arc)
        for e in range(g.starts[u], g.starts[u + 1]):
            var v = Int(g.to[e])
            if g.weights[e] < w[u * n + v]:
                w[u * n + v] = g.weights[e]
            if not directed and g.weights[e] < w[v * n + u]:
                w[v * n + u] = g.weights[e]
    return w^


def least_weight(g: Arcs, u: Int, v: Int) -> Float64:
    var least = _FAR
    for e in range(g.starts[u], g.starts[u + 1]):  # u's arcs
        if Int(g.to[e]) == v and g.weights[e] < least:
            least = g.weights[e]
    return least


def tree_of(g: Arcs, pred: List[Int32], directed: Bool) raises -> Arcs:
    """`reconstruct_path`: an arc from each node's predecessor to it, with the graph's weight, by row and then column."""
    var n = g.n
    var got = Arcs(n)
    for v in range(n):  # small-loop(one count per node)
        var p = Int(pred[v])
        if p >= n:
            raise Error("ValueError: mojolearn.sparse.csgraph.reconstruct_path: predecessors names node " + String(p)
                        + " of " + String(n))
        if p >= 0:
            got.starts[p + 1] += 1
    for u in range(n):  # small-loop(one sum per row)
        got.starts[u + 1] += got.starts[u]
    var at = got.starts.copy()
    var count = got.starts[n]
    got.to = List[Int32](length=count, fill=Int32(0))
    got.weights = List[Float64](length=count, fill=0.0)
    for v in range(n):  # small-loop(one look-up per node)
        var p = Int(pred[v])
        if p < 0:
            continue
        var w = least_weight(g, p, v)
        if not directed:
            w = min(w, least_weight(g, v, p))
        if w == _FAR:
            raise Error("ValueError: mojolearn.sparse.csgraph.reconstruct_path: the graph has no edge from " + String(p)
                        + " to " + String(v) + ", which predecessors names")
        got.to[at[p]] = Int32(v)
        got.weights[at[p]] = w
        at[p] += 1
    return got^


def distances_along(g: Arcs, pred: List[Int32], directed: Bool, null_value: Float64) raises -> List[Float64]:
    """`construct_dist_matrix`: the lengths of the ways that an n x n table of predecessors names, a row a source; each
    way's weights are added from its end back, as SciPy adds them."""
    var n = g.n
    var w = weight_table(g, directed)
    var dist = List[Float64](length=n * n, fill=0.0)
    var bad = List[Bool](length=n, fill=False)

    def row(i: Int) {mut dist, mut bad, imm w, imm pred, imm n, imm null_value}:
        for j in range(n):  # one source's nodes
            if i == j:
                continue
            var total = 0.0
            var v = j
            var steps = 0
            while v != i:  # the way back to the source
                var p = Int(pred[i * n + v])
                if p < 0 or p >= n or steps > n:
                    if p >= n or steps > n:
                        bad[i] = True
                    total = null_value
                    break
                total += w[p * n + v]
                v = p
                steps += 1
            dist[i * n + j] = total

    host_parallelize(row, n, n * n * 8)
    for i in range(n):  # small-loop(one flag per source)
        if bad[i]:
            raise Error("ValueError: mojolearn.sparse.csgraph.construct_dist_matrix: row " + String(i)
                        + " of predecessors does not lead back to its source")
    return dist^


# ---------------------------------------------------------------- the matching of most edges


def most_pairs(given: SparseTriples64, nr: Int, nc: Int) -> List[Int32]:
    """Per row its column in a matching of the most pairs, -1 without one: Hopcroft and Karp's phases, each a search by
    levels from the rows without a partner, then disjoint ways of that length, from the lowest row and the first stored
    column."""
    var starts = List[Int](length=nr + 1, fill=0)
    for e in range(len(given.vals)):  # small-loop(one count per entry)
        if given.vals[e] != 0.0:
            starts[Int(given.rows[e]) + 1] += 1
    for u in range(nr):  # small-loop(one sum per row)
        starts[u + 1] += starts[u]
    var at = starts.copy()
    var to = List[Int32](length=starts[nr], fill=Int32(0))
    for e in range(len(given.vals)):  # small-loop(one move per entry)
        if given.vals[e] != 0.0:
            var u = Int(given.rows[e])
            to[at[u]] = given.cols[e]
            at[u] += 1
    var of_row = List[Int32](length=nr, fill=Int32(-1))
    var of_col = List[Int32](length=nc, fill=Int32(-1))
    var level = List[Int](length=nr, fill=0)
    var queue = List[Int](capacity=nr)
    var way = List[Int](capacity=nr)
    while True:  # driver-loop: over the phases (at most about 2 sqrt(nr))
        queue.clear()
        for u in range(nr):  # small-loop(the rows)
            level[u] = 0 if of_row[u] < 0 else -1
            if of_row[u] < 0:
                queue.append(u)
        var head = 0
        var ends = False
        while head < len(queue):  # small-loop(every row at most once)
            var u = queue[head]
            head += 1
            for e in range(starts[u], starts[u + 1]):  # u's columns
                var partner = Int(of_col[Int(to[e])])
                if partner < 0:
                    ends = True
                elif level[partner] < 0:
                    level[partner] = level[u] + 1
                    queue.append(partner)
        if not ends:
            break
        for u in range(nr):  # small-loop(the rows)
            at[u] = starts[u]
        for root in range(nr):  # small-loop(the rows without a partner)
            if of_row[root] >= 0:
                continue
            way.clear()
            way.append(root)
            while len(way) > 0:  # small-loop(every edge at most once a phase)
                var u = way[len(way) - 1]
                if at[u] == starts[u + 1]:
                    level[u] = -2  # nothing beyond it
                    _ = way.pop()
                    continue
                var v = Int(to[at[u]])
                at[u] += 1
                var partner = Int(of_col[v])
                if partner >= 0:
                    if level[partner] == level[u] + 1:
                        way.append(partner)
                    continue
                # a column without a partner: the way back turns over
                for k in range(len(way) - 1, -1, -1):  # small-loop(the way's rows)
                    var r = way[k]
                    var before = Int(of_row[r])
                    of_row[r] = Int32(v)
                    of_col[v] = Int32(r)
                    level[r] = -2
                    v = before
                way.clear()
    return of_row^


# ---------------------------------------------------------------- the K shortest loopless paths


struct Way(Copyable, Movable):
    """A path: its nodes from the source to the sink, and its length."""
    var nodes: List[Int]
    var length: Float64

    def __init__(out self):
        self.nodes = List[Int]()
        self.length = _FAR


def _shorter(a: Way, b: Way) -> Bool:
    """By length, then by the nodes in order."""
    if a.length != b.length:
        return a.length < b.length
    for k in range(min(len(a.nodes), len(b.nodes))):  # small-loop(one path's nodes)
        if a.nodes[k] != b.nodes[k]:
            return a.nodes[k] < b.nodes[k]
    return len(a.nodes) < len(b.nodes)


def _same_start(a: Way, b: Way, count: Int) -> Bool:
    if len(a.nodes) <= count:
        return False
    for k in range(count):  # small-loop(one path's nodes)
        if a.nodes[k] != b.nodes[k]:
            return False
    return True


def _way(w: List[Float64], n: Int, start: Int, sink: Int, shut: List[Bool], closed: List[Bool]) -> List[Int]:
    """Dijkstra's shortest path from start to sink over the open nodes, whose first step takes no `closed` node; empty
    when there is none."""
    var dist = List[Float64](length=n, fill=_FAR)
    var before = List[Int](length=n, fill=-1)
    var done = shut.copy()
    dist[start] = 0.0
    while True:  # small-loop(a node a step: the nearest of those left, the lowest on a tie)
        var u = -1
        for v in range(n):
            if not done[v] and dist[v] < _FAR and (u < 0 or dist[v] < dist[u]):
                u = v
        if u < 0:
            return List[Int]()
        if u == sink:
            break
        done[u] = True
        for v in range(n):
            if done[v] or w[u * n + v] == _FAR or (u == start and closed[v]):
                continue
            var d = dist[u] + w[u * n + v]
            if d < dist[v]:
                dist[v] = d
                before[v] = u
    var back = List[Int]()
    var v = sink
    while v != start:  # small-loop(the path's nodes)
        back.append(v)
        v = before[v]
    back.append(start)
    back.reverse()
    return back^


def _measured(w: List[Float64], n: Int, var nodes: List[Int]) -> Way:
    var made = Way()
    made.length = 0.0
    for k in range(1, len(nodes)):  # small-loop(one path's edges, from the source)
        made.length += w[nodes[k - 1] * n + nodes[k]]
    made.nodes = nodes^
    return made^


def shortest_ways(w: List[Float64], n: Int, source: Int, sink: Int, most: Int) -> List[Way]:
    """Yen's method: the shortest path, then each next one the shortest that leaves an earlier one at some node."""
    var found = List[Way]()
    var none = List[Bool](length=n, fill=False)
    var first = _way(w, n, source, sink, none, none)
    if len(first) == 0:
        return found^
    found.append(_measured(w, n, first^))
    var waiting = List[Way]()
    while len(found) < most:  # driver-loop: over the paths asked for
        var last = found[len(found) - 1].copy()
        var shut = List[Bool](length=n, fill=False)
        for i in range(len(last.nodes) - 1):  # small-loop(the last path's nodes)
            var spur = last.nodes[i]
            var closed = List[Bool](length=n, fill=False)
            for k in range(len(found)):  # small-loop(the paths found)
                if _same_start(found[k], last, i + 1):
                    closed[found[k].nodes[i + 1]] = True
            var tail = _way(w, n, spur, sink, shut, closed)
            shut[spur] = True
            if len(tail) == 0:
                continue
            var nodes = List[Int](capacity=i + len(tail))
            for k in range(i):  # small-loop(the part they share)
                nodes.append(last.nodes[k])
            nodes.extend(tail^)
            var made = _measured(w, n, nodes^)
            var known = False
            for k in range(len(waiting)):  # small-loop(the candidates)
                if not _shorter(waiting[k], made) and not _shorter(made, waiting[k]):
                    known = True
            if not known:
                waiting.append(made^)
        if len(waiting) == 0:
            break
        var least = 0
        for k in range(1, len(waiting)):  # small-loop(the candidates)
            if _shorter(waiting[k], waiting[least]):
                least = k
        found.append(waiting.pop(least))
    return found^


def ways_before(ways: List[Way], n: Int) -> List[Int32]:
    """The predecessors of each path's nodes, a row a path."""
    var pred = List[Int32](length=len(ways) * n, fill=SP_NO_PRED)
    for p in range(len(ways)):  # small-loop(the paths)
        for k in range(1, len(ways[p].nodes)):
            pred[p * n + ways[p].nodes[k]] = Int32(ways[p].nodes[k - 1])
    return pred^
