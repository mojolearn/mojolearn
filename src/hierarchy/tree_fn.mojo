# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REST OF SCIPY'S `scipy.cluster.hierarchy` OVER A GIVEN LINKAGE MATRIX (lane w804, 2026-12-23): the words of the
structure tests (`is_valid_linkage`, `is_valid_im`), MATLAB's form, and `dendrogram`'s order and coordinates. No state.
The entry is hierarchy/tree_fn_entry.mojo.

WHERE. What is asked of each row, node or label runs on the library's own column: the tests, MATLAB's cluster numbers and
`is_isomorphic` in hierarchy/row_steps.mojo; the sizes, `leaders`, `maxdists`, `maxinconsts`, `maxRstat`, `to_tree` and
fclusterdata in x_cluster's kernels through hierarchy/linkage_fn.mojo (lane w809). One body is a walk on the CPU in every
library: `dendrogram_of`. A link's middle is that of the two sides below it, its colour follows the colours of the links
drawn before it, and the answer is the caller's plot; a GPU library says so in its notice (core/host_ran.mojo).

CARE: no allocation inside the walk but a list's own growth."""
from hierarchy.linkage_fn import LinkageTree, merge_sizes_run
from hierarchy.row_steps import (
    MARK_AGAIN, MARK_COUNT, MARK_CROWDED, MARK_DISTANCE, MARK_EARLY, MARK_NAN, MARK_NEGATIVE, ids_from_one, ids_from_zero,
    inconsistency_marks, linkage_marks,
)
from x_cluster.ops import ClusterOps


# ---------------------------------------------------------------- the structure tests


def linkage_faults(z: List[Float64], m: Int, name: String) raises -> List[String]:
    """Every condition of SciPy's `is_valid_linkage` that the m x 4 words of Z break, in SciPy's words and order (`name`
    its "'Z' " or ""); a NaN first, which SciPy lets through. SciPy tests no matrix of one row; here it is tested too."""
    var marks = linkage_marks(z, m)
    var found = List[String]()
    if marks[MARK_NAN] != 0:
        found.append("Linkage " + name + "contains non-finite values.")
    if marks[MARK_NEGATIVE] != 0:
        found.append("Linkage " + name + "contains negative indices.")
    if marks[MARK_DISTANCE] != 0:
        found.append("Linkage " + name + "contains negative distances.")
    if marks[MARK_COUNT] != 0:
        found.append("Linkage " + name + "contains negative counts.")
    if marks[MARK_CROWDED] != 0:
        found.append("Linkage " + name + "contains excessive observations in a cluster")
    if marks[MARK_EARLY] != 0:
        found.append("Linkage " + name + "uses non-singleton cluster before it is formed.")
    if marks[MARK_AGAIN] != 0:
        found.append("Linkage " + name + "uses the same cluster more than once.")
    return found^


def inconsistency_faults(r: List[Float64], m: Int, name: String) raises -> List[String]:
    """Every condition of SciPy's `is_valid_im` that the m x 4 words of R break, in its words and order."""
    var marks = inconsistency_marks(r, m)
    var found = List[String]()
    if marks[MARK_NEGATIVE] != 0:
        found.append("Inconsistency matrix " + name + "contains negative link height means.")
    if marks[MARK_DISTANCE] != 0:
        found.append("Inconsistency matrix " + name + "contains negative link height standard deviations.")
    if marks[MARK_COUNT] != 0:
        found.append("Inconsistency matrix " + name + "contains negative link counts.")
    return found^


# ---------------------------------------------------------------- MATLAB's form


def from_mlab[O: ClusterOps](mut ops: O, z: List[Float64], m: Int, cols: Int) raises -> List[Float64]:
    """SciPy's `from_mlab_linkage` of m >= 1 rows of `cols` words: ids less one, the other columns, the sizes."""
    var marks = List[Int32]()
    var zero = ids_from_zero(z, m, cols, marks)
    if marks[MARK_NEGATIVE] != 0 or marks[MARK_EARLY] != 0:
        raise Error("ValueError: The format of the indices is not 1..N")
    if marks[MARK_AGAIN] != 0:
        raise Error("ValueError: Linkage 'Z' uses the same cluster more than once.")
    var children = List[Int32](capacity=2 * m)
    var hgt = List[Float32](length=m, fill=Float32(0))  # the sizes do not depend on the distances
    for t in range(m):  # small-loop(two words per merge, once per call)
        children.append(Int32(Int(zero[cols * t])))
        children.append(Int32(Int(zero[cols * t + 1])))
    var tree = LinkageTree(m + 1, children^, hgt^)
    var size = merge_sizes_run(ops, tree)
    var wide = List[Float64](capacity=m * (cols + 1))
    for t in range(m):  # small-loop(the answer's words, once per call)
        for q in range(cols):
            wide.append(zero[cols * t + q])
        wide.append(Float64(size[t]))
    return wide^


def to_mlab(z: List[Float64], m: Int) raises -> List[Float64]:
    """SciPy's `to_mlab_linkage`: ids plus one, the distance; no sizes."""
    var one = ids_from_one(z, m)
    var narrow = List[Float64](capacity=3 * m)
    for t in range(m):  # small-loop(the answer's words, once per call)
        narrow.append(one[4 * t])
        narrow.append(one[4 * t + 1])
        narrow.append(one[4 * t + 2])
    return narrow^


def led_twice(nodes: List[Int32], clusters: List[Int32]) -> Int:
    """The first node, in the order of the leaders, whose number an earlier one leads too (the words of a refusal:
    hierarchy/row_steps.mojo `any_twice` has found that there is one)."""
    var met = Dict[Int, Bool]()
    for k in range(len(nodes)):  # small-loop(a refusal's one pass)
        if Int(clusters[k]) in met:
            return Int(nodes[k])
        met[Int(clusters[k])] = True
    return -1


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
