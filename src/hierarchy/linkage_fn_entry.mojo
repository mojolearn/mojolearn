# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE `cluster.hierarchy` FUNCTIONS' TYPED ENTRY (lane w530-t9, 2026-12-20): SciPy's `scipy.cluster.hierarchy`
`linkage`, `fcluster`, `cophenet`, `leaves_list` and `inconsistent` through the generic C function call (table
mojolearn.hierarchy.functions.v1, routed by hierarchy/function_rows_hierarchy.mojo). Each operation runs its body of
hierarchy/linkage_fn.mojo on this library's column: the CPU column's HostOps, a GPU column's DeviceOps (chosen at
compile time), so the GPU path is GPU only. No estimator is made.

  op 0 linkage       addresses 0 y (float32: the condensed distances, rank 1, or the observations, rank 2); ints 0
                     y's rows (its length when rank 1), 1 its columns, 2 its rank, 3 method (x_cluster/bodies.mojo
                     LINK_*), 4 metric (hierarchy/linkage_fn.mojo LINKAGE_METRIC_* / `bodies.pdist_cell` codes /
                     LINKAGE_METRIC_NAMED + PD_*), 5 optimal_ordering. Field Z (float64, (n - 1) x 4)
  op 1 fcluster      addresses 0 Z (float64 m x 4), 1 R (float64 m x 4; 0 None), 2 monocrit (float32 m; 0 None); ints
                     0 m, 2 depth, 3 criterion (linkage_fn FCLUSTER_*), 5 Z's columns, 6 R's; floats 0 t. Field T
                     (int32, n)
  op 2 cophenet      addresses 0 Z, 3 Y (float32, n (n - 1) / 2; 0 None); ints 0 m, 4 Y's length. Fields c (float64
                     scalar, with Y only), d (float64, n (n - 1) / 2)
  op 3 leaves_list   addresses 0 Z; ints 0 m. Field leaves (int32, n)
  op 4 inconsistent  addresses 0 Z; ints 0 m, 2 d. Field R (float64, m x 4)
  op 5 optimal_leaf_ordering  addresses 0 Z (float64 m x 4), 3 y (float32: condensed, rank 1, or the observations, rank
                     2); ints 0 m, 1 y's rows, 2 its columns, 3 its rank, 4 metric (op 0's), 5 Z's columns. Field
                     Z_ordered (float64, m x 4)
  op 6 cut_tree      addresses 0 Z (float64 m x 4), 1 n_clusters, 2 height (float64 lists); ints 0 m, 1 n_clusters'
                     form (0 None, 1 a list, 2 one), 3 its count, 4 height's form, 5 Z's columns, 6 height's count;
                     floats 0 height's one value, 1 n_clusters'. Field cutree (int64, n x cuts)
  every op           ints 8 + k the dtype word of address k: with core/device_write.mojo's device bit the array is checked
                     and read where it lies on the device (a float32 Z or R widened there), and the call's array answers stay there (lane w913b). A
                     correlation is a host number. cut_tree has no such word: the order in which it applies the merges is
                     a walk from the root, one merge after another, over Z's words on the host
  result             the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")

CARE: once per call: a given host Z or R admitted in one pass over host words, a lent array by one launch a check; one
body on the column (its kernels or the host's cores, parallel inside), the answer widened to float64 once where SciPy
answers float64 (every float32 value is exact in float64). State: none.
"""
from core.device_write import on_device
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_CLUSTER, MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_store import ResultArray, result_mint
from core.result_words import result_words
from core.fn_entry_kit import fn_numbers
from core.fn_words import fn_word_int
from x_cluster.ops import ClusterOps
from x_cluster.host.host_ops import HostOps
from x_cluster.device_ops import DeviceOps, x_cluster_fn_ctx
from x_cluster.lent_slots import ClusterAnswers, GivenWords
from std.math import ceil
from hierarchy.linkage_fn import (
    linkage_run, linkage_admit, fcluster_run, cophenet_run, leaves_list_run, inconsistent_run, GivenTree,
    condensed_count, ObservedDistances, optimal_turned, optimal_turns, merge_ranks, cut_tree_run, _narrow,
)
from hierarchy.row_steps import given_numbers, lent_turned
from hierarchy.uncondensed import UNCONDENSED_TEXT, looks_uncondensed

comptime HIERARCHY_FN_ABI = "mojolearn.hierarchy.functions.v1"
comptime HIERARCHY_FN_LINKAGE = 0
comptime HIERARCHY_FN_FCLUSTER = 1
comptime HIERARCHY_FN_COPHENET = 2
comptime HIERARCHY_FN_LEAVES_LIST = 3
comptime HIERARCHY_FN_INCONSISTENT = 4
comptime HIERARCHY_FN_OPTIMAL_ORDERING = 5
comptime HIERARCHY_FN_CUT_TREE = 6
comptime HIERARCHY_FN_OPERATION_COUNT = 7
comptime HIERARCHY_FN_ADDRESSES = 4
comptime HIERARCHY_FN_INTS = 12
comptime HIERARCHY_FN_FLOATS = 2
#: The operation list a later tool reads (code, public name, the body it runs).
comptime HIERARCHY_FN_OPERATIONS = "0 linkage linkage_run;1 fcluster fcluster_run;2 cophenet cophenet_run;3 leaves_list leaves_list_run;4 inconsistent inconsistent_run;5 optimal_leaf_ordering optimal_turns;6 cut_tree cut_tree_run"
#: the dtype word of address 0; address k's is k after it
comptime _DTYPES = 8

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


@always_inline
def _there(a: _IntP, q: _IntP, k: Int) -> Bool:
    """Whether the array of address k is given and lies on the device."""
    return a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=_DTYPES + k])


def _mistaken_told(mut fields: List[ResultArray]) raises:
    """SciPy's ClusterWarning of observations that read as a distance matrix."""
    var texts: List[String] = [String(UNCONDENSED_TEXT)]
    var categories: List[Int] = [MEMBER_NOTICE_CATEGORY_CLUSTER]
    result_notices_append(fields, texts, categories)


def _optimal_leaf_ordering[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, m: Int, mut fields: List[ResultArray]
) raises -> Bool:
    """Operation 5: a copy of Z, the children of some merges exchanged. Whether y's observations read as a distance matrix."""
    var z_there = _there(a, q, 0)
    var given = given_numbers(ops, a[unsafe_offset=0], q[unsafe_offset=_DTYPES], 4 * m)
    var tree = GivenTree(given, m)
    var n = m + 1
    var condensed = q[unsafe_offset=3] == 1
    var y = GivenWords(a[unsafe_offset=3], q[unsafe_offset=1] if condensed else q[unsafe_offset=1] * q[unsafe_offset=2], _there(a, q, 3))
    if condensed:
        if condensed_count(q[unsafe_offset=1]) != n:
            raise Error("ValueError: mojolearn optimal_leaf_ordering: y has " + String(q[unsafe_offset=1]) + " distances for the "
                        + String(n) + " observations of the linkage matrix Z")
    elif q[unsafe_offset=1] != n:
        raise Error("ValueError: mojolearn optimal_leaf_ordering: y has " + String(q[unsafe_offset=1]) + " observations and the "
                    + "linkage matrix Z " + String(n))
    var pairs: Int
    var mistaken = False
    var formed = ObservedDistances()
    if condensed:
        pairs = y.slot(ops)
    else:
        mistaken = q[unsafe_offset=1] == q[unsafe_offset=2] and looks_uncondensed(ops, y, n)
        formed.form(ops, y, n, q[unsafe_offset=2], q[unsafe_offset=4])
        pairs = formed.slot(ops)
    var answers = ClusterAnswers(z_there or y.there)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if z_there:
            var s = tree.slots(ops)
            var turned = optimal_turns(ops, s, pairs, n)
            var dst = answers.held.make(String("Z_ordered"), MEMBER_F64, [m, 4], 32 * m, len(fields))
            lent_turned(given, m, ops.at_i(turned), dst)
            answers.done(ops, fields)
            return mistaken
    var z = fn_numbers(a[unsafe_offset=0], 4 * m)
    optimal_turned(ops, z, pairs, n)
    answers.numbers(ops, String("Z_ordered"), z, 4, fields)
    answers.done(ops, fields)
    return mistaken


def _cut_tree[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, f: _F64P, m: Int, mut fields: List[ResultArray]
) raises:
    """Operation 6: one column per cut, the cluster number of each observation."""
    var z = fn_numbers(a[unsafe_offset=0], 4 * m)
    var tree = linkage_admit(_narrow(z), m)  # (the heights stay here in float64)
    var n = m + 1
    var by_count = fn_word_int(q, 1)
    var by_height = fn_word_int(q, 4)
    if by_count != 0 and by_height != 0:
        raise Error("ValueError: At least one of either height or n_clusters must be None")
    var heights = List[Float64](capacity=m)
    for t in range(m):  # small-loop(one word per merge)
        heights.append(z[4 * t + 2])
    var order = merge_ranks(tree, heights)
    var applied = List[Int32]()  # per column, how many merges
    if by_count == 0 and by_height == 0:
        for c in range(n):  # small-loop(every cut of the tree)
            applied.append(Int32(c))
    else:
        var given = List[Float64]()
        if by_count == 1:
            given = fn_numbers(a[unsafe_offset=1], q[unsafe_offset=3])
        elif by_height == 1:
            given = fn_numbers(a[unsafe_offset=2], q[unsafe_offset=6])
        elif by_count != 0:
            given.append(f[unsafe_offset=1])
        else:
            given.append(f[unsafe_offset=0])
        for c in range(len(given)):  # small-loop(one bisection or one subtraction per cut)
            var v = given[c]
            if by_count != 0:
                # n - k merges leave k clusters (at least one, at most n)
                var k = Float64(n) if not (v <= Float64(n)) else (v if v > 1.0 else 1.0)
                applied.append(Int32(n - Int(ceil(k))))
            else:
                # the merges strictly below the height (NumPy's searchsorted, side 'left')
                var lo = 0
                var hi = m
                while lo < hi:
                    var middle = (lo + hi) // 2
                    if heights[order[middle]] < v or v != v:
                        lo = middle + 1
                    else:
                        hi = middle
                applied.append(Int32(lo))
    var rows = cut_tree_run(ops, tree, order, applied)
    var cuts = len(applied)
    var bytes = List[UInt8](unsafe_uninit_length=max(n * cuts * 8, 8))
    var dst = bytes.unsafe_ptr().unsafe_bitcast[Int64]()
    for c in range(cuts):  # small-loop(the answer's words turned to one row per observation, once per call)
        for i in range(n):
            dst[unsafe_offset=i * cuts + c] = Int64(rows[c * n + i])
    fields.append(ResultArray(String("cutree"), MEMBER_I64, 2, n, cuts, bytes^))
    comptime if HOST_RAN_REPORTS:
        # (the labels are made on the device; the walk over the merges is not, and the record says so)
        var texts: List[String] = [host_ran_text(String("cluster.hierarchy.cut_tree"), String("the order of the merges"),
            String("each merge's place follows the merges the walk from the root met before it"))]
        var categories: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
        result_notices_append(fields, texts, categories)


def _run[O: ClusterOps](mut ops: O, operation: Int, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """One operation on this column's ops."""
    if operation == HIERARCHY_FN_LINKAGE:
        var rows = q[unsafe_offset=0]
        var cols = q[unsafe_offset=1]
        var condensed = q[unsafe_offset=2] == 1
        var y = GivenWords(a[unsafe_offset=0], rows if condensed else rows * cols, _there(a, q, 0))
        var merges = 0
        # SciPy's one look at the observations: a square matrix that reads as a distance matrix
        var mistaken = not condensed and rows == cols and looks_uncondensed(ops, y, rows)
        var z = linkage_run(ops, y, rows, cols, condensed, q[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5] != 0,
                            merges)
        var made = ClusterAnswers(y.there)
        made.wide(ops, String("Z"), z, [merges, 4], fields)
        made.done(ops, fields)
        if mistaken:
            _mistaken_told(fields)
        return
    var m = q[unsafe_offset=0]
    if q[unsafe_offset=5] != 4:
        raise Error("ValueError: Linkage matrix 'Z' must have 4 columns.")
    if operation == HIERARCHY_FN_OPTIMAL_ORDERING:
        if _optimal_leaf_ordering(ops, a, q, m, fields):
            _mistaken_told(fields)
        return
    if operation == HIERARCHY_FN_CUT_TREE:
        _cut_tree(ops, a, q, f, m, fields)
        return
    var tree = GivenTree(given_numbers(ops, a[unsafe_offset=0], q[unsafe_offset=_DTYPES], 4 * m), m)
    var n = m + 1
    var answers = ClusterAnswers(_there(a, q, 0) or _there(a, q, 1) or _there(a, q, 2) or _there(a, q, 3))
    if operation == HIERARCHY_FN_FCLUSTER:
        if a[unsafe_offset=1] != 0 and q[unsafe_offset=6] != 4:
            raise Error("ValueError: Inconsistency matrix 'R' must have 4 columns.")
        var monocrit = GivenWords(a[unsafe_offset=2], m if a[unsafe_offset=2] != 0 else 0, _there(a, q, 2))
        var r = given_numbers(ops, a[unsafe_offset=1], q[unsafe_offset=_DTYPES + 1], 4 * m)
        var labels = fcluster_run(ops, tree, f[unsafe_offset=0], q[unsafe_offset=3], q[unsafe_offset=2], r, monocrit)
        answers.ints(ops, String("T"), labels, n, fields)
    elif operation == HIERARCHY_FN_COPHENET:
        var has_y = a[unsafe_offset=3] != 0
        var y = GivenWords(a[unsafe_offset=3], q[unsafe_offset=4] if has_y else 0, _there(a, q, 3))
        var answer = cophenet_run(ops, tree, y, has_y)
        if answer.has_c:
            var c: List[Float64] = [answer.c]
            fields.append(result_words(String("c"), c, 0))
        answers.wide(ops, String("d"), answer.d, [answer.pairs], fields)
    elif operation == HIERARCHY_FN_LEAVES_LIST:
        var order = leaves_list_run(ops, tree)
        answers.ints(ops, String("leaves"), order, n, fields)
    elif operation == HIERARCHY_FN_INCONSISTENT:
        var stats = inconsistent_run(ops, tree, q[unsafe_offset=2])
        answers.wide(ops, String("R"), stats, [m, 4], fields)
    else:
        raise Error("RuntimeError: unknown cluster.hierarchy function " + String(operation))
    answers.done(ops, fields)


def hierarchy_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != HIERARCHY_FN_ADDRESSES or np != HIERARCHY_FN_INTS or nf != HIERARCHY_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: cluster.hierarchy function entry: the request layout differs")
        if operation < 0 or operation >= HIERARCHY_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown cluster.hierarchy function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=0]:
            raise Error("RuntimeError: cluster.hierarchy function entry: the request layout differs (no first array)")
        var fields = List[ResultArray]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var ops = HostOps()
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        else:
            var ops = DeviceOps(x_cluster_fn_ctx())
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
