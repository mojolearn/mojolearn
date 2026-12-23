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
  op 1 fcluster      addresses 0 Z (float32 m x 4), 1 R (float32 m x 4; 0 None), 2 monocrit (float32 m; 0 None); ints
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
  result             the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")

CARE: once per call: the arrays read once into host words (a given Z, R or monocrit admitted in one pass), one body
on the column (its kernels or the host's cores, parallel inside), the answer widened to float64 once where SciPy
answers float64 (every float32 value is exact in float64). State: none.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.hostptr import read_f32
from core.result_store import ResultArray, result_mint
from x_cluster.ops import ClusterOps
from x_cluster.host.host_ops import HostOps
from x_cluster.device_ops import DeviceOps
from std.math import ceil
from core.member_dtypes import MEMBER_I64
from core.fn_words import fn_word_int
from hierarchy.linkage_fn import (
    linkage_run, linkage_admit, fcluster_run, cophenet_run, leaves_list_run, inconsistent_run, LinkageTree,
    condensed_count, observed_distances, optimal_turned, merge_ranks, cut_tree_run,
)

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
comptime HIERARCHY_FN_INTS = 8
comptime HIERARCHY_FN_FLOATS = 2
#: The operation list a later tool reads (code, public name, the body it runs).
comptime HIERARCHY_FN_OPERATIONS = "0 linkage linkage_run;1 fcluster fcluster_run;2 cophenet cophenet_run;3 leaves_list leaves_list_run;4 inconsistent inconsistent_run;5 optimal_leaf_ordering optimal_turned;6 cut_tree cut_tree_run"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _f64_matrix(var name: String, words: List[Float64], rows: Int, cols: Int) -> ResultArray:
    """Float64 words (rows x cols, or a vector when cols is 0) as a RESULT field, one copy."""
    var count = rows * max(cols, 1)
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 8, 8))
    var dst = _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(one answer's words, one copy per call)
        dst[k] = words[k]
    if cols == 0:
        return ResultArray(name^, MEMBER_F64, 1, rows, 0, bytes^)
    return ResultArray(name^, MEMBER_F64, 2, rows, cols, bytes^)


def _f32_widened(var name: String, words: List[Float32], rows: Int, cols: Int) -> ResultArray:
    """Float32 words widened to float64 (exact) as a RESULT field, one copy: SciPy answers float64."""
    var count = rows * max(cols, 1)
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 8, 8))
    var dst = _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(one answer's words, one widening copy per call)
        dst[k] = Float64(words[k])
    if cols == 0:
        return ResultArray(name^, MEMBER_F64, 1, rows, 0, bytes^)
    return ResultArray(name^, MEMBER_F64, 2, rows, cols, bytes^)


def _i32_vector(var name: String, words: List[Int32], count: Int) -> ResultArray:
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(one answer's words, one copy per call)
        dst[k] = words[k]
    return ResultArray(name^, MEMBER_I32, 1, count, 0, bytes^)


def _f64_scalar(var name: String, value: Float64) -> ResultArray:
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))[] = value
    return ResultArray(name^, MEMBER_F64, 0, 1, 0, bytes^)


def _f64_words(address: Int, count: Int) -> List[Float64]:
    """`count` float64 words of the request."""
    var src = _F64P(unsafe_from_address=address)
    var words = List[Float64](capacity=max(count, 1))
    for k in range(count):  # small-loop(one copy per call)
        words.append(src[k])
    return words^


def _admitted(z: List[Float64], m: Int) raises -> LinkageTree:
    """`linkage_admit` of a float64 Z (its heights stay with the caller, in float64)."""
    var narrow = List[Float32](capacity=4 * m)
    for k in range(4 * m):  # small-loop(one word each, once per call)
        narrow.append(Float32(z[k]))
    return linkage_admit(narrow, m)


def _optimal_leaf_ordering[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, m: Int, mut fields: List[ResultArray]
) raises:
    """Operation 5: a copy of Z, the children of some merges exchanged."""
    var z = _f64_words(a[0], 4 * m)
    _ = _admitted(z, m)
    var n = m + 1
    var condensed = q[3] == 1
    var y = read_f32(a[3], q[1] if condensed else q[1] * q[2])
    if condensed:
        if condensed_count(q[1]) != n:
            raise Error("ValueError: mojolearn optimal_leaf_ordering: y has " + String(q[1]) + " distances for the "
                        + String(n) + " observations of the linkage matrix Z")
        optimal_turned(ops, z, y, n)
    else:
        if q[1] != n:
            raise Error("ValueError: mojolearn optimal_leaf_ordering: y has " + String(q[1]) + " observations and the "
                        + "linkage matrix Z " + String(n))
        optimal_turned(ops, z, observed_distances(y, n, q[2], q[4]), n)
    fields.append(_f64_matrix(String("Z_ordered"), z, m, 4))


def _cut_tree[O: ClusterOps](
    mut ops: O, a: _IntP, q: _IntP, f: _F64P, m: Int, mut fields: List[ResultArray]
) raises:
    """Operation 6: one column per cut, the cluster number of each observation."""
    var z = _f64_words(a[0], 4 * m)
    var tree = _admitted(z, m)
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
            given = _f64_words(a[1], q[3])
        elif by_height == 1:
            given = _f64_words(a[2], q[6])
        elif by_count != 0:
            given.append(f[1])
        else:
            given.append(f[0])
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
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for c in range(cuts):  # small-loop(the answer's words turned to one row per observation, once per call)
        for i in range(n):
            dst[i * cuts + c] = Int64(rows[c * n + i])
    fields.append(ResultArray(String("cutree"), MEMBER_I64, 2, n, cuts, bytes^))


def _run[O: ClusterOps](mut ops: O, operation: Int, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """One operation on this column's ops."""
    if operation == HIERARCHY_FN_LINKAGE:
        var rows = q[0]
        var cols = q[1]
        var condensed = q[2] == 1
        var count = rows if condensed else rows * cols
        var y = read_f32(a[0], count)
        var z = linkage_run(ops, y, rows, cols, condensed, q[3], q[4], q[5] != 0)
        _ = y^
        fields.append(_f64_matrix(String("Z"), z, len(z) // 4, 4))
        return
    var m = q[0]
    if q[5] != 4:
        raise Error("ValueError: Linkage matrix 'Z' must have 4 columns.")
    if operation == HIERARCHY_FN_OPTIMAL_ORDERING:
        _optimal_leaf_ordering(ops, a, q, m, fields)
        return
    if operation == HIERARCHY_FN_CUT_TREE:
        _cut_tree(ops, a, q, f, m, fields)
        return
    var tree = linkage_admit(read_f32(a[0], 4 * m), m)
    var n = m + 1
    if operation == HIERARCHY_FN_FCLUSTER:
        if a[1] != 0 and q[6] != 4:
            raise Error("ValueError: Inconsistency matrix 'R' must have 4 columns.")
        var r = read_f32(a[1], 4 * m) if a[1] != 0 else List[Float32]()
        var monocrit = read_f32(a[2], m) if a[2] != 0 else List[Float32]()
        var labels = fcluster_run(ops, tree, f[0], q[3], q[2], r, monocrit)
        fields.append(_i32_vector(String("T"), labels, n))
    elif operation == HIERARCHY_FN_COPHENET:
        var has_y = a[3] != 0
        var y = read_f32(a[3], q[4]) if has_y else List[Float32]()
        var answer = cophenet_run(ops, tree, y, has_y)
        if answer.has_c:
            fields.append(_f64_scalar(String("c"), answer.c))
        fields.append(_f32_widened(String("d"), answer.d, len(answer.d), 0))
    elif operation == HIERARCHY_FN_LEAVES_LIST:
        fields.append(_i32_vector(String("leaves"), leaves_list_run(ops, tree), n))
    elif operation == HIERARCHY_FN_INCONSISTENT:
        fields.append(_f32_widened(String("R"), inconsistent_run(ops, tree, q[2]), m, 4))
    else:
        raise Error("RuntimeError: unknown cluster.hierarchy function " + String(operation))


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
        if not a[0]:
            raise Error("RuntimeError: cluster.hierarchy function entry: the request layout differs (no first array)")
        var fields = List[ResultArray]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var ops = HostOps()
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        else:
            var ops = DeviceOps()
            _run(ops, operation, a, q, f, fields)
            _ = ops^
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
