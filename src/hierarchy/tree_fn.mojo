# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REST OF SCIPY'S `scipy.cluster.hierarchy` OVER A GIVEN LINKAGE MATRIX (lane w804, 2026-12-23): the words of the
structure tests (`is_valid_linkage`, `is_valid_im`) and MATLAB's form. No state. The entry is
hierarchy/tree_fn_entry.mojo.

WHERE. What is asked of each row, node or label runs on the library's own column: the tests, MATLAB's cluster numbers and
`is_isomorphic` in hierarchy/row_steps.mojo; the sizes, `leaders`, `maxdists`, `maxinconsts`, `maxRstat`, `to_tree` and
fclusterdata in x_cluster's kernels through hierarchy/linkage_fn.mojo (lane w809); `dendrogram`'s order, coordinates and
colours in hierarchy/dendro_steps.mojo (lane w842)."""
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from hierarchy.linkage_fn import GivenTree, LinkageTree, merge_sizes_run, slots_over
from hierarchy.row_steps import (
    GivenNumbers, LentMlab, MARK_AGAIN, MARK_COUNT, MARK_DISTANCE, MARK_EARLY, MARK_NEGATIVE, ids_from_one, ids_from_zero,
    inconsistency_marks, lent_to_mlab, linkage_fault_texts, linkage_marks,
)
from x_cluster.lent_slots import ClusterAnswers
from x_cluster.ops import ClusterOps


# ---------------------------------------------------------------- the structure tests


def linkage_faults(z: GivenNumbers, m: Int, name: String) raises -> List[String]:
    """Every condition of SciPy's `is_valid_linkage` that the m x 4 words of Z break, in SciPy's words and order (`name`
    its "'Z' " or ""); a NaN first, which SciPy lets through. SciPy tests no matrix of one row; here it is tested too."""
    return linkage_fault_texts(linkage_marks(z, m), name)


def inconsistency_faults(r: GivenNumbers, m: Int, name: String) raises -> List[String]:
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


def _mlab_refuse(marks: List[Int32]) raises:
    if marks[MARK_NEGATIVE] != 0 or marks[MARK_EARLY] != 0:
        raise Error("ValueError: The format of the indices is not 1..N")
    if marks[MARK_AGAIN] != 0:
        raise Error("ValueError: Linkage 'Z' uses the same cluster more than once.")


def lent_from_mlab[O: ClusterOps](
    mut ops: O, z: GivenNumbers, m: Int, cols: Int, mut answers: ClusterAnswers, mut fields: List[ResultArray]
) raises:
    """`from_mlab` of a matrix on the device, its answer there."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var form = LentMlab(z, m, cols)
        _mlab_refuse(form.marks)
        var children = ops.zeros_i(2 * m)
        var hgt = ops.alloc(m)
        form.tree(ops.at_i(children), ops.at(hgt))
        var s = slots_over(ops, children, hgt, m + 1)
        form.answer(ops.at_i(s.sizes), answers.held.make(String("Z"), MEMBER_F64, [m, cols + 1], 8 * m * (cols + 1),
                                                         len(fields)))
        answers.done(ops, fields)


def lent_mlab[O: ClusterOps](
    mut ops: O, z: GivenNumbers, m: Int, mut answers: ClusterAnswers, mut fields: List[ResultArray]
) raises:
    """`to_mlab` of an admitted matrix on the device, its answer there."""
    lent_to_mlab(z, m, answers.held.make(String("ZM"), MEMBER_F64, [m, 3], 24 * m, len(fields)))
    answers.done(ops, fields)


def from_mlab[O: ClusterOps](mut ops: O, z: GivenNumbers, m: Int, cols: Int) raises -> List[Float64]:
    """SciPy's `from_mlab_linkage` of m >= 1 rows of `cols` words: ids less one, the other columns, the sizes."""
    var marks = List[Int32]()
    var zero = ids_from_zero(z, m, cols, marks)
    _mlab_refuse(marks)
    var children = List[Int32](capacity=2 * m)
    var hgt = List[Float32](length=m, fill=Float32(0))  # the sizes do not depend on the distances
    for t in range(m):  # small-loop(two words per merge, once per call)
        children.append(Int32(Int(zero[cols * t])))
        children.append(Int32(Int(zero[cols * t + 1])))
    var tree = GivenTree(LinkageTree(m + 1, children^, hgt^))
    var size = merge_sizes_run(ops, tree)
    var wide = List[Float64](capacity=m * (cols + 1))
    for t in range(m):  # small-loop(the answer's words, once per call)
        for q in range(cols):
            wide.append(zero[cols * t + q])
        wide.append(Float64(size[t]))
    return wide^


def to_mlab(z: GivenNumbers, m: Int) raises -> List[Float64]:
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
