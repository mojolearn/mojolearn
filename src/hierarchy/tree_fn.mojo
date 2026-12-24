# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REST OF SCIPY'S `scipy.cluster.hierarchy` OVER A GIVEN LINKAGE MATRIX (lane w804, 2026-12-23): the structure tests
(`is_valid_linkage`, `is_valid_im`, `is_monotonic`, `is_isomorphic`), MATLAB's form, `leaders`, `to_tree`'s nodes and
`dendrogram`'s order and coordinates. Python-free, no state. The entry is hierarchy/tree_fn_entry.mojo.

WHERE. Every body here is one walk or one pass over the n - 1 merges, in host words, once per call: a merge's cluster
number, size and place follow those of the merges below it, so each walk is serial by nature, O(n) (is_isomorphic and
leaders sort n labels once). A GPU library says so in its notice (core/host_ran.mojo). What is parallel per merge
(maxdists, maxinconsts, maxRstat, fclusterdata's distances and labels) runs on the column and is not here: the entry
calls x_cluster's kernels through hierarchy/linkage_fn.mojo.

CARE: no allocation inside a walk but a list's own growth; no call inside a loop but `append`."""
from hierarchy.linkage_matrix import stable_order_by


# ---------------------------------------------------------------- the structure tests


def linkage_faults(z: List[Float64], m: Int, name: String) -> List[String]:
    """Every condition of SciPy's `is_valid_linkage` that the m x 4 words of Z break, in SciPy's words and order (`name`
    its "'Z' " or ""); a NaN first, which SciPy lets through. SciPy tests no matrix of one row; here it is tested too."""
    var bad = List[Bool](length=7, fill=False)
    var seen = List[Bool](length=2 * m + 1, fill=False)
    var limit = Float64(2 * m + 1)
    for t in range(m):  # small-loop(SciPy's checks over the rows of Z, once per call)
        var a = z[4 * t]
        var b = z[4 * t + 1]
        var h = z[4 * t + 2]
        var c = z[4 * t + 3]
        if a != a or b != b or h != h or c != c:
            bad[0] = True
            continue
        if a < 0.0 or b < 0.0:
            bad[1] = True
        if h < 0.0:
            bad[2] = True
        if c < 0.0:
            bad[3] = True
        if c > Float64(m + 1):
            bad[4] = True
        if (a if a > b else b) >= Float64(m + 1 + t):
            bad[5] = True
        if a >= 0.0 and a < limit:
            if seen[Int(a)]:
                bad[6] = True
            seen[Int(a)] = True
        if b >= 0.0 and b < limit:
            if seen[Int(b)]:
                bad[6] = True
            seen[Int(b)] = True
    var found = List[String]()
    if bad[0]:
        found.append("Linkage " + name + "contains non-finite values.")
    if bad[1]:
        found.append("Linkage " + name + "contains negative indices.")
    if bad[2]:
        found.append("Linkage " + name + "contains negative distances.")
    if bad[3]:
        found.append("Linkage " + name + "contains negative counts.")
    if bad[4]:
        found.append("Linkage " + name + "contains excessive observations in a cluster")
    if bad[5]:
        found.append("Linkage " + name + "uses non-singleton cluster before it is formed.")
    if bad[6]:
        found.append("Linkage " + name + "uses the same cluster more than once.")
    return found^


def inconsistency_faults(r: List[Float64], m: Int, name: String) -> List[String]:
    """Every condition of SciPy's `is_valid_im` that the m x 4 words of R break, in its words and order."""
    var mean = False
    var spread = False
    var count = False
    for t in range(m):  # small-loop(SciPy's checks over the rows of R, once per call)
        if r[4 * t] < 0.0:
            mean = True
        if r[4 * t + 1] < 0.0:
            spread = True
        if r[4 * t + 2] < 0.0:
            count = True
    var found = List[String]()
    if mean:
        found.append("Inconsistency matrix " + name + "contains negative link height means.")
    if spread:
        found.append("Inconsistency matrix " + name + "contains negative link height standard deviations.")
    if count:
        found.append("Inconsistency matrix " + name + "contains negative link counts.")
    return found^


def monotonic(z: List[Float64], m: Int) -> Bool:
    """SciPy's `is_monotonic`: no merge lower than the one before it."""
    for t in range(1, m):  # small-loop(one compare per merge)
        if not (z[4 * t + 2] >= z[4 * t - 2]):
            return False
    return True


def _first_of_label(t: List[Float64]) -> List[Int]:
    """Per place, the first place that holds the same label (a stable sort, then one pass over the runs)."""
    var n = len(t)
    var order = List[Int](capacity=n)
    for i in range(n):  # small-loop(one word each)
        order.append(i)
    stable_order_by[DType.float64](t, order)
    var first = List[Int](length=n, fill=0)
    var head = 0
    for k in range(n):  # small-loop(one compare each)
        if k > 0 and t[order[k]] != t[order[k - 1]]:
            head = k
        first[order[k]] = order[head]
    return first^


def isomorphic(t1: List[Float64], t2: List[Float64]) -> Bool:
    """SciPy's `is_isomorphic`: T1[i] == T1[j] exactly where T2[i] == T2[j], for every pair. (SciPy compares neighbours
    after one sort, which calls [1, 2, 3, 4] and [1, 2, 1, 2] the same; the definition does not.)"""
    var a = _first_of_label(t1)
    var b = _first_of_label(t2)
    for i in range(len(a)):  # small-loop(one compare each)
        if a[i] != b[i]:
            return False
    return True


# ---------------------------------------------------------------- sizes, MATLAB's form


def merge_sizes(z: List[Float64], m: Int, cols: Int) raises -> List[Int]:
    """The number of leaves of each of the m merges, whose two 0-based ids lead each row of `cols` words."""
    var n = m + 1
    var size = List[Int](capacity=m)
    for t in range(m):  # small-loop(serial by nature: a merge's size is its two children's)
        var a = Int(z[cols * t])
        var b = Int(z[cols * t + 1])
        if a < 0 or b < 0 or a >= n + t or b >= n + t:
            raise Error("ValueError: Linkage 'Z' uses non-singleton cluster before it is formed.")
        size.append((1 if a < n else size[a - n]) + (1 if b < n else size[b - n]))
    return size^


def from_mlab(z: List[Float64], m: Int, cols: Int) raises -> List[Float64]:
    """SciPy's `from_mlab_linkage` of m >= 1 rows of `cols` words: ids less one, the other columns, the sizes."""
    var low = z[0]
    var high = z[0]
    for t in range(m):  # small-loop(two words per merge)
        for q in range(2):  # small-loop(the two ids)
            var v = z[cols * t + q]
            low = v if v < low else low
            high = v if v > high else high
    if low != 1.0 or high != Float64(2 * m):
        raise Error("ValueError: The format of the indices is not 1..N")
    var wide = List[Float64](capacity=m * (cols + 1))
    for t in range(m):  # small-loop(one row per merge)
        for q in range(cols):  # small-loop(a row's words)
            wide.append(z[cols * t + q] - (1.0 if q < 2 else 0.0))
        wide.append(0.0)
    var size = merge_sizes(wide, m, cols + 1)
    for t in range(m):  # small-loop(one word per merge)
        wide[(cols + 1) * t + cols] = Float64(size[t])
    return wide^


def to_mlab(z: List[Float64], m: Int) -> List[Float64]:
    """SciPy's `to_mlab_linkage`: ids plus one, the distance; no sizes."""
    var narrow = List[Float64](capacity=3 * m)
    for t in range(m):  # small-loop(three words per merge)
        narrow.append(z[4 * t] + 1.0)
        narrow.append(z[4 * t + 1] + 1.0)
        narrow.append(z[4 * t + 2])
    return narrow^


# ---------------------------------------------------------------- leaders


struct Leaders(Movable):
    """SciPy's `leaders`: the root node of each flat cluster and the cluster's number."""
    var nodes: List[Int32]
    var clusters: List[Int32]

    def __init__(out self):
        self.nodes = List[Int32]()
        self.clusters = List[Int32]()


def leaders_of(z: List[Float64], m: Int, t: List[Int32]) raises -> Leaders:
    """A node leads a flat cluster when all its leaves carry that number and its parent's do not. The answer is in the
    order of SciPy's walk: a merge after the merges below it, its left child first."""
    var n = m + 1
    var whole = List[Bool](length=2 * n - 1, fill=True)  # every leaf below carries one number
    var number = List[Int32](length=2 * n - 1, fill=Int32(0))
    for i in range(n):  # small-loop(one word per leaf)
        number[i] = t[i]
    for k in range(m):  # small-loop(serial by nature: a merge reads its two children)
        var a = Int(z[4 * k])
        var b = Int(z[4 * k + 1])
        whole[n + k] = whole[a] and whole[b] and number[a] == number[b]
        number[n + k] = number[a]
    var found = Leaders()
    var stack = List[Int]()
    stack.append(m - 1)
    var entered = List[Bool](length=m, fill=False)
    while len(stack) > 0:  # small-loop(every merge twice: before and after the merges below it)
        var k = stack[len(stack) - 1]
        var a = Int(z[4 * k])
        var b = Int(z[4 * k + 1])
        if not entered[k]:
            entered[k] = True
            if b >= n:
                stack.append(b - n)
            if a >= n:
                stack.append(a - n)
            continue
        _ = stack.pop()
        if whole[n + k]:
            continue
        if whole[a]:
            found.nodes.append(Int32(a))
            found.clusters.append(number[a])
        if whole[b]:
            found.nodes.append(Int32(b))
            found.clusters.append(number[b])
    if whole[2 * n - 2]:
        found.nodes.append(Int32(2 * n - 2))
        found.clusters.append(number[2 * n - 2])
    # a number led twice is no flat cluster of this tree
    var count = len(found.clusters)
    var order = List[Int](capacity=count)
    for k in range(count):  # small-loop(one word per leader)
        order.append(k)
    stable_order_by[DType.int32](found.clusters, order)
    var twice = count
    for k in range(1, count):  # small-loop(one compare per leader)
        if found.clusters[order[k]] == found.clusters[order[k - 1]] and order[k] < twice:
            twice = order[k]
    if twice < count:
        raise Error("ValueError: T is not a valid assignment vector. Error found when examining linkage node "
                    + String(Int(found.nodes[twice])) + " (< 2n-1).")
    return found^


# ---------------------------------------------------------------- dendrogram

comptime TRUNCATE_NONE = 0
comptime TRUNCATE_LASTP = 1
comptime TRUNCATE_LEVEL = 2
comptime SORT_NONE = 0
comptime SORT_ASCENDING = 1
comptime SORT_DESCENDING = 2
#: a link's colour when it is not one of the palette's
comptime COLOR_ABOVE = -1


struct Dendrogram(Movable):
    """The plot's data: one row of four x and four y per link, each link's colour (a place in the palette, or
    COLOR_ABOVE), and per leaf its node and its link's colour."""
    var x: List[Float64]
    var y: List[Float64]
    var color: List[Int]
    var leaves: List[Int64]
    var leaf_color: List[Int]

    def __init__(out self):
        self.x = List[Float64]()
        self.y = List[Float64]()
        self.color = List[Int]()
        self.leaves = List[Int64]()
        self.leaf_color = List[Int]()


struct _Side(Copyable, Movable):
    """What a drawn node tells its parent: the middle of it, its height, and its place among the leaves (-1: a link)."""
    var middle: Float64
    var height: Float64
    var leaf: Int

    def __init__(out self, middle: Float64, height: Float64, leaf: Int):
        self.middle = middle
        self.height = height
        self.leaf = leaf


struct _Open(Copyable, Movable):
    """A link whose two sides are being drawn."""
    var node: Int
    var level: Int
    var second: Int
    var color: Int
    var first: _Side
    var stage: Int

    def __init__(out self, node: Int, level: Int, second: Int):
        self.node = node
        self.level = level
        self.second = second
        self.color = COLOR_ABOVE
        self.first = _Side(0.0, 0.0, -1)
        self.stage = 0


def dendrogram_of(
    z: List[Float64], m: Int, given_p: Int, truncate: Int, threshold: Float64, by_count: Int, by_distance: Int, colors: Int
) -> Dendrogram:
    """SciPy's `dendrogram` without the drawing: the walk of its `_dendrogram_calculate_info`, on a stack of its own
    instead of the caller's (a chain of n merges is n deep). Leaves stand at 5, 15, 25 ...; a link is drawn after its
    left side and its right one, and takes its colour between the two, as SciPy counts them. `threshold`: links at or
    above it take the colour above; `colors` the palette's length."""
    var n = m + 1
    var p = given_p
    if truncate == TRUNCATE_LASTP and (p > n or p == 0):
        p = n
    var limited = truncate == TRUNCATE_LEVEL and p > 0
    var d = Dendrogram()
    var current = 0
    var below = False
    var stack = List[_Open]()
    var node = 2 * n - 2
    var level = 0
    var side = _Side(0.0, 0.0, -1)
    var entering = True
    while True:  # small-loop(every drawn node once on the way in, every link twice more)
        if entering:
            var leaf = node < n
            if not leaf and truncate == TRUNCATE_LASTP:
                leaf = node < 2 * n - p
            if not leaf and limited:
                leaf = level > p
            if leaf:
                var place = len(d.leaves)
                d.leaves.append(Int64(node))
                d.leaf_color.append(COLOR_ABOVE)
                side = _Side(10.0 * Float64(place) + 5.0, 0.0, place)
                entering = False
            else:
                var a = Int(z[4 * (node - n)])
                var b = Int(z[4 * (node - n) + 1])
                var swapped = False
                if by_count != SORT_NONE:
                    var na = z[4 * (a - n) + 3] if a >= n else 1.0
                    var nb = z[4 * (b - n) + 3] if b >= n else 1.0
                    swapped = (na > nb) == (by_count == SORT_ASCENDING)
                elif by_distance != SORT_NONE:
                    var da = z[4 * (a - n) + 2] if a >= n else 0.0
                    var db = z[4 * (b - n) + 2] if b >= n else 0.0
                    swapped = (da > db) == (by_distance == SORT_ASCENDING)
                stack.append(_Open(node, level, a if swapped else b))
                node = b if swapped else a
                level += 1
            continue
        if len(stack) == 0:
            break
        var top = len(stack) - 1
        var h = z[4 * (stack[top].node - n) + 2]
        if stack[top].stage == 0:
            stack[top].first = side.copy()
            stack[top].stage = 1
            if h >= threshold or threshold <= 0.0:
                if below:
                    current = (current + 1) % colors
                below = False
            else:
                below = True
                stack[top].color = current
            node = stack[top].second
            level = stack[top].level + 1
            entering = True
            continue
        var link = stack.pop()
        d.x.append(link.first.middle)
        d.x.append(link.first.middle)
        d.x.append(side.middle)
        d.x.append(side.middle)
        d.y.append(link.first.height)
        d.y.append(h)
        d.y.append(h)
        d.y.append(side.height)
        d.color.append(link.color)
        if link.first.leaf >= 0:
            d.leaf_color[link.first.leaf] = link.color
        if side.leaf >= 0:
            d.leaf_color[side.leaf] = link.color
        side = _Side((link.first.middle + side.middle) / 2.0, h, -1)
    return d^
