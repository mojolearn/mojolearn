# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REST OF SCIPY'S `scipy.cluster.hierarchy` OVER A GIVEN LINKAGE MATRIX (lane w804, 2026-12-23): the words of the
structure tests (`is_valid_linkage`, `is_valid_im`) and MATLAB's form. No state. The entry is
hierarchy/tree_fn_entry.mojo.

WHERE. What is asked of each row, node or label runs on the library's own column: the tests, MATLAB's cluster numbers and
`is_isomorphic` in hierarchy/row_steps.mojo; the sizes, `leaders`, `maxdists`, `maxinconsts`, `maxRstat`, `to_tree` and
fclusterdata in x_cluster's kernels through hierarchy/linkage_fn.mojo (lane w809); `dendrogram`'s order, coordinates and
colours in hierarchy/dendro_steps.mojo (lane w842)."""
from hierarchy.linkage_fn import LinkageTree, merge_sizes_run
from hierarchy.row_steps import (
    MARK_AGAIN, MARK_COUNT, MARK_CROWDED, MARK_DISTANCE, MARK_EARLY, MARK_NAN, MARK_NEGATIVE, RowNumbers,
    ids_from_one, ids_from_zero, inconsistency_marks, linkage_marks,
)
from x_cluster.ops import ClusterOps


# ---------------------------------------------------------------- the structure tests


def linkage_faults(z: RowNumbers, m: Int, name: String) raises -> List[String]:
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


def inconsistency_faults(r: RowNumbers, m: Int, name: String) raises -> List[String]:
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
