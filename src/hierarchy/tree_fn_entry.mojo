# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE REST OF `cluster.hierarchy` (lane w804, 2026-12-23): the functions of
scipy.cluster.hierarchy that read a linkage matrix and answer about it, and `fclusterdata`. Table
mojolearn.hierarchy.trees.v1, routed by hierarchy/function_rows_hierarchy.mojo, beside hierarchy/linkage_fn_entry.mojo
(whose bodies they run on this library's column), hierarchy/row_steps.mojo and hierarchy/dendro_steps.mojo.

  addresses  0 Z / X / T1 (float64; X float32; T1 float64 or int32), 1 R (float64) / T (int32) / T2 (as T1) / Y, 2 labels
             (text), 3 the palette (text), 4 name / above_threshold_color (text)
  ints       0 rows and 1 columns of array 0; 2 rows and 3 columns of array 1; 4 the palette's count, 5 its bytes; 6 the
             rank and 7 .. 14 the extents of an array of any rank; 15 depth / i / throw / p; 16 criterion / warning /
             truncate_mode; 17 metric; 18 method / count_sort; 19 distance_sort; 20 the bytes of text 4; 21
             color_threshold's form (1 a number); 22 show_leaf_counts; 23 get_leaves; 24 the labels' count, 25 their bytes;
             26 to_tree's rd; 27 + k the dtype word of address k (0 and 1): with core/device_write.mojo's device bit the array
             is checked and read where it lies on the device, and the call's array answers stay there (lane w913b). to_tree
             and dendrogram have no such word: their answers are a tree of host nodes and a drawing's texts and places, made
             merge by merge from Z's words. correspond's Y is asked its length alone
  floats     0 t / color_threshold
  result     the RESULT handle this entry mints ("entry_result")

WHERE. correspond and num_obs_linkage answer a count; what they compute is the check of Z's rows, and it runs where Z lies
(hierarchy/row_steps.mojo `linkage_refuse`): a Z lent on the device there, a host Z by the host's pass, which the RESULT says
(core/result_array.mojo `result_ran_on_cpu`; lane w928: a host call pays no upload, launch or wait).

CARE: once per call: each host array read once into host words, one body, its answer copied once. State: none."""
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.member_dtypes import MEMBER_I32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_CLUSTER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.host_ran import HOST_RAN_REPORTS
from core.result_array import result_notices_append, result_ran_on_cpu
from core.result_store import ResultArray, result_mint
from core.result_words import result_words
from core.fn_entry_kit import fn_numbers, fn_text, field_text, field_i64, FN_U8
from core.fn_words import fn_word_int
from x_cluster.ops import ClusterOps
from x_cluster.host.host_ops import HostOps
from x_cluster.device_ops import DeviceOps, x_cluster_fn_ctx
from x_cluster.lent_slots import ClusterAnswers, GivenWords, words_finite
from x_cluster.tree_bodies import TREE_WALK_MAX
from hierarchy.linkage_fn import (
    linkage_merges, linkage_admit, fcluster_run, inconsistency_slot, ObservedDistances, condensed_count, leaders_run,
    sizes_and_leaves_run, GivenTree, _narrow,
)
from hierarchy.row_steps import GivenNumbers, any_twice, given_numbers, isomorphic, linkage_refuse, monotonic
from hierarchy.tree_fn import (
    linkage_faults, inconsistency_faults, from_mlab, lent_from_mlab, lent_mlab, to_mlab, led_twice,
)
from hierarchy.dendro_steps import COLOR_ABOVE, dendrogram_of

comptime TREE_FN_ABI = "mojolearn.hierarchy.trees.v1"
comptime TREE_FN_FCLUSTERDATA = 0
comptime TREE_FN_LEADERS = 1
comptime TREE_FN_MAXDISTS = 2
comptime TREE_FN_MAXINCONSTS = 3
comptime TREE_FN_MAXRSTAT = 4
comptime TREE_FN_VALID_LINKAGE = 5
comptime TREE_FN_VALID_IM = 6
comptime TREE_FN_MONOTONIC = 7
comptime TREE_FN_ISOMORPHIC = 8
comptime TREE_FN_CORRESPOND = 9
comptime TREE_FN_NUM_OBS = 10
comptime TREE_FN_FROM_MLAB = 11
comptime TREE_FN_TO_MLAB = 12
comptime TREE_FN_TO_TREE = 13
comptime TREE_FN_DENDROGRAM = 14
comptime TREE_FN_OPERATION_COUNT = 15
comptime TREE_FN_ADDRESSES = 5
comptime TREE_FN_INTS = 32
comptime TREE_FN_FLOATS = 1
#: The operation list a later tool reads (code, public name, the body it runs).
comptime TREE_FN_OPERATIONS = "0 fclusterdata linkage_merges;1 leaders leaders_run;2 maxdists tree_walk;3 maxinconsts tree_walk;4 maxRstat tree_walk;5 is_valid_linkage linkage_faults;6 is_valid_im inconsistency_faults;7 is_monotonic monotonic;8 is_isomorphic isomorphic;9 correspond linkage_refuse;10 num_obs_linkage linkage_refuse;11 from_mlab_linkage from_mlab;12 to_mlab_linkage to_mlab;13 to_tree sizes_and_leaves_run;14 dendrogram dendrogram_of"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


#: the dtype word of address 0; address 1's is after it
comptime _DTYPES = 27


@always_inline
def _there(q: _IntP, k: Int) -> Bool:
    """Whether the array of address k (0 or 1) lies on the device; a dtype word nobody packed is 0."""
    return on_device(q[unsafe_offset=_DTYPES + k])


def _numbers_of[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, k: Int, count: Int) raises -> GivenNumbers:
    """The float64 array of address k, of `count` numbers, where it lies; one lent as float32 widened there."""
    return given_numbers(ops, a[unsafe_offset=k], q[unsafe_offset=_DTYPES + k], count)


def _bool_field(name: String, value: Bool) -> ResultArray:
    """A bool answer (rank 0, one byte)."""
    var data = List[UInt8](length=1, fill=UInt8(1) if value else UInt8(0))
    return ResultArray(name.copy(), FN_U8, 0, 1, 0, data^)


def _four_columns(q: _IntP) raises:
    if q[unsafe_offset=1] != 4:
        raise Error("ValueError: Linkage matrix 'Z' must have 4 columns.")


def _texts(address: Int, count: Int, bytes: Int) raises -> List[String]:
    """The `count` NUL-ended values of a TEXT array of `bytes` bytes. Labels and colours of one plot, once per call."""
    var found = List[String](capacity=count)
    if address == 0:
        return found^
    var whole = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=address), length=bytes)
    var at = 0
    for k in range(bytes):  # small-loop(one plot's label bytes)
        if whole[k] == UInt8(0) and len(found) < count:
            found.append(String(from_utf8=whole[at:k]))
            at = k + 1
    return found^


def _fclusterdata[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, t: Float64, mut fields: List[ResultArray]) raises:
    """SciPy's fclusterdata: linkage of X's distances, then fcluster of it."""
    var n = q[unsafe_offset=0]
    var x = GivenWords(a[unsafe_offset=0], n * q[unsafe_offset=1], _there(q, 0))
    var method = q[unsafe_offset=18]
    var metric = q[unsafe_offset=17]
    var m = n - 1
    var formed = ObservedDistances()
    # SciPy hands linkage the distances themselves, so any metric goes with every method
    var tree = GivenTree(linkage_merges(ops, x, n, q[unsafe_offset=1], False, method, metric, formed, any_metric=True))
    # SciPy's fcluster checks the linkage it is handed; of these merges only a height can fail (a centroid's square
    # below zero, whose root is not a number)
    if not words_finite(ops.at(tree.made.hgt), m, not MEMBER_ROUTE_COLUMN_HOST):
        raise Error("ValueError: Linkage 'Z' contains non-finite values.")
    if a[unsafe_offset=1] != 0:
        if q[unsafe_offset=3] != 4:
            raise Error("ValueError: Inconsistency matrix 'R' must have 4 columns.")
        if q[unsafe_offset=2] != m:
            raise Error("ValueError: mojolearn fclusterdata: R has " + String(q[unsafe_offset=2]) + " rows for the " + String(m)
                        + " merges of X's " + String(n) + " observations")
    var none = GivenWords(0, 0, False)
    var r = _numbers_of(ops, a, q, 1, 4 * m)
    var labels = fcluster_run(ops, tree, t, q[unsafe_offset=16], q[unsafe_offset=15], r, none)
    var answers = ClusterAnswers(x.there or _there(q, 1))
    answers.ints(ops, String("T"), labels, n, fields)
    answers.done(ops, fields)


def _greatest[O: ClusterOps](
    mut ops: O, operation: Int, tree: GivenTree, a: _IntP, q: _IntP, mut fields: List[ResultArray]
) raises:
    """maxdists, maxinconsts, maxRstat: each merge's subtree's greatest distance, or greatest column of R."""
    var n = tree.n
    var m = n - 1
    var name = String("MD")
    var rs = -1
    var column = 3
    if operation != TREE_FN_MAXDISTS:
        name = String("MI") if operation == TREE_FN_MAXINCONSTS else String("MR")
        if q[unsafe_offset=3] != 4:
            raise Error("ValueError: Inconsistency matrix 'R' must have 4 columns.")
        var r = _numbers_of(ops, a, q, 1, 4 * q[unsafe_offset=2])
        rs = inconsistency_slot(ops, r, q[unsafe_offset=2])
        if operation == TREE_FN_MAXRSTAT:
            column = q[unsafe_offset=15]
            if column < 0 or column > 3:
                raise Error("ValueError: i must be an integer between 0 and 3 inclusive.")
        if q[unsafe_offset=2] != m:
            raise Error("ValueError: The inconsistency matrix and linkage matrix each have a different number of rows.")
    var s = tree.slots(ops)
    var most = ops.zeros(m)
    if operation == TREE_FN_MAXDISTS:
        ops.tree_walk(TREE_WALK_MAX, s.children, s.parent, s.hgt, s.hgt, 1, 0, n, n, s.sizes, most)
    else:
        ops.tree_walk(TREE_WALK_MAX, s.children, s.parent, s.hgt, rs, 4, column, n, n, s.sizes, most)
    var answers = ClusterAnswers(_there(q, 0) or _there(q, 1))
    answers.wide(ops, name^, most, [m], fields)
    answers.done(ops, fields)


def _structure_answer(
    var field: String, var faults: List[String], throws: Bool, warns: Bool, mut fields: List[ResultArray],
    mut notices: List[String],
) raises:
    """is_valid_linkage's and is_valid_im's answer: True without a fault; else the first one raised (`throws`), or
    False, with every fault a warning (`warns`)."""
    if len(faults) > 0 and throws:
        raise Error("ValueError: " + faults[0])
    fields.append(_bool_field(field, len(faults) == 0))
    if warns:
        for k in range(len(faults)):  # small-loop(at most seven texts)
            notices.append(faults[k].copy())


def _valid[O: ClusterOps](
    mut ops: O, operation: Int, a: _IntP, q: _IntP, mut fields: List[ResultArray], mut notices: List[String]
) raises:
    """is_valid_linkage and is_valid_im: an array of any rank, its shape tested first, as SciPy does."""
    var linkage = operation == TREE_FN_VALID_LINKAGE
    var given = fn_text(a[unsafe_offset=4], q[unsafe_offset=20])
    var name = String("") if given.byte_length() == 0 else "'" + given + "' "
    var what = (String("Linkage") if linkage else String("Inconsistency")) + " matrix " + name
    var faults = List[String]()
    if q[unsafe_offset=6] != 2:
        faults.append(what + "must have shape=2 (i.e. be two-dimensional).")
    elif q[unsafe_offset=8] != 4:
        faults.append(what + "must have 4 columns.")
    elif q[unsafe_offset=7] == 0:
        faults.append(String("Linkage must be computed on at least two observations.") if linkage
                      else what + "must have at least one row.")
    else:
        var given = _numbers_of(ops, a, q, 0, 4 * q[unsafe_offset=7])
        faults = linkage_faults(given, q[unsafe_offset=7], name) if linkage else inconsistency_faults(given, q[unsafe_offset=7], name)
    _structure_answer(String("valid"), faults^, q[unsafe_offset=15] != 0, q[unsafe_offset=16] != 0, fields, notices)


def _mlab[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, mut fields: List[ResultArray]) raises:
    """from_mlab_linkage: an empty array comes back as it is."""
    var rank = q[unsafe_offset=6]
    if rank == 1 and q[unsafe_offset=7] == 0:
        fields.append(result_words(String("Z"), List[Float64]()))
        return
    if rank != 2:
        raise Error("ValueError: The linkage array must be rectangular.")
    if q[unsafe_offset=7] == 0:
        fields.append(result_words(String("Z"), List[Float64](), 2, q[unsafe_offset=8]))
        return
    if q[unsafe_offset=8] < 3:
        raise Error("ValueError: mojolearn from_mlab_linkage: Z has " + String(q[unsafe_offset=8])
                    + " columns; MATLAB's form has three (two clusters and their distance)")
    var given = _numbers_of(ops, a, q, 0, q[unsafe_offset=7] * q[unsafe_offset=8])
    if not given.finite(q[unsafe_offset=7] * q[unsafe_offset=8]):
        raise Error("ValueError: Linkage 'Z' contains non-finite values.")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if given.there:
            var answers = ClusterAnswers(True)
            lent_from_mlab(ops, given, q[unsafe_offset=7], q[unsafe_offset=8], answers, fields)
            return
    fields.append(result_words(String("Z"), from_mlab(ops, given, q[unsafe_offset=7], q[unsafe_offset=8]), 2, q[unsafe_offset=8] + 1))


def _labels_of[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, k: Int, n: Int, name: String) raises -> GivenNumbers:
    """is_isomorphic's array k: float64 or int32 labels where they lie (float32 ones widened there), finite."""
    var given = _numbers_of(ops, a, q, k, n)
    if (q[unsafe_offset=_DTYPES + k] & ~DEVICE_ARRAY_BIT) == MEMBER_I32:
        given.dtype = MEMBER_I32
    if not given.finite(n):
        raise Error("ValueError: " + name + " contains non-finite values.")
    return given^


def _to_tree[O: ClusterOps](
    mut ops: O, tree: GivenTree, z: List[Float64], m: Int, every: Bool, mut fields: List[ResultArray]
) raises:
    """to_tree's nodes 0 .. 2n - 2 (n leaves, then one per merge; the last is the root) as four columns."""
    var n = m + 1
    var size = List[Int32]()
    var leaves = sizes_and_leaves_run(ops, tree, size)
    var left = List[Int32](length=2 * n - 1, fill=Int32(-1))
    var right = List[Int32](length=2 * n - 1, fill=Int32(-1))
    var dist = List[Float64](length=2 * n - 1, fill=0.0)
    var count = List[Int64](length=2 * n - 1, fill=Int64(1))
    for t in range(m):  # small-loop(one node per merge, once per call)
        if z[4 * t + 3] != Float64(size[t]):
            raise Error("ValueError: Corrupt matrix Z. The count Z[" + String(t) + ",3] is incorrect.")
        left[n + t] = Int32(Int(z[4 * t]))
        right[n + t] = Int32(Int(z[4 * t + 1]))
        dist[n + t] = z[4 * t + 2]
        count[n + t] = Int64(size[t])
    fields.append(field_i64(String("id"), 2 * n - 2))
    fields.append(result_words(String("left"), left))
    fields.append(result_words(String("right"), right))
    fields.append(result_words(String("dist"), dist))
    fields.append(result_words(String("count"), count))
    fields.append(result_words(String("pre_order"), leaves))
    if every:  # rd=True (lane w844): SciPy's list of the nodes, node i its row i
        var rows = List[Float64](capacity=5 * (2 * n - 1))
        for i in range(2 * n - 1):  # small-loop(one row per node, once per call)
            rows.append(Float64(i))
            rows.append(Float64(left[i]))
            rows.append(Float64(right[i]))
            rows.append(dist[i])
            rows.append(Float64(count[i]))
        fields.append(result_words(String("nodes"), rows, 2, 5))


def _dendrogram(a: _IntP, q: _IntP, t: Float64, z: List[Float64], m: Int, mut fields: List[ResultArray]) raises:
    """dendrogram's dictionary, without the drawing."""
    var n = m + 1
    var labels = _texts(a[unsafe_offset=2], q[unsafe_offset=24], q[unsafe_offset=25])
    if a[unsafe_offset=2] != 0 and len(labels) != n:
        raise Error("ValueError: Dimensions of Z and labels must be consistent.")
    var palette = _texts(a[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5])
    if len(palette) == 0:
        for k in range(1, 10):  # small-loop(SciPy's nine colours)
            palette.append("C" + String(k))
    var above = fn_text(a[unsafe_offset=4], q[unsafe_offset=20])
    if above.byte_length() == 0:
        above = String("C0")
    var d = dendrogram_of(z, m, q[unsafe_offset=15], q[unsafe_offset=16], fn_word_int(q, 21) == 1, t, fn_word_int(q, 18), fn_word_int(q, 19),
                          len(palette))
    var color_list = List[String](capacity=len(d.color))
    for k in range(len(d.color)):  # small-loop(one text per link)
        color_list.append(above.copy() if Int(d.color[k]) == COLOR_ABOVE else palette[Int(d.color[k])].copy())
    var leaf_colors = List[String](capacity=len(d.leaves))
    var ivl = List[String](capacity=len(d.leaves))
    var leaves = List[Int64](capacity=len(d.leaves))
    for k in range(len(d.leaves)):  # small-loop(two texts per leaf)
        leaf_colors.append(above.copy() if Int(d.leaf_color[k]) == COLOR_ABOVE else palette[Int(d.leaf_color[k])].copy())
        var node = Int(d.leaves[k])
        leaves.append(Int64(node))
        if node >= n:
            ivl.append("(" + String(Int(z[4 * (node - n) + 3])) + ")" if q[unsafe_offset=22] != 0 else String(""))
        elif len(labels) > 0:
            ivl.append(labels[node].copy())
        else:
            ivl.append(String(node))
    fields.append(result_words(String("icoord"), d.x, 2, 4))
    fields.append(result_words(String("dcoord"), d.y, 2, 4))
    fields.append(field_text(String("ivl"), ivl))
    if q[unsafe_offset=23] != 0:
        fields.append(result_words(String("leaves"), leaves))
    fields.append(field_text(String("color_list"), color_list))
    fields.append(field_text(String("leaves_color_list"), leaf_colors))


def _run[O: ClusterOps](
    mut ops: O, operation: Int, a: _IntP, q: _IntP, t: Float64, mut fields: List[ResultArray], mut notices: List[String]
) raises:
    """One operation on this column's ops."""
    if operation == TREE_FN_FCLUSTERDATA:
        _fclusterdata(ops, a, q, t, fields)
        return
    if operation == TREE_FN_VALID_LINKAGE or operation == TREE_FN_VALID_IM:
        _valid(ops, operation, a, q, fields, notices)
        return
    if operation == TREE_FN_FROM_MLAB:
        _mlab(ops, a, q, fields)
        return
    if operation == TREE_FN_ISOMORPHIC:
        if q[unsafe_offset=0] != q[unsafe_offset=2]:
            raise Error("ValueError: T1 and T2 must have the same number of elements.")
        var t1 = _labels_of(ops, a, q, 0, q[unsafe_offset=0], String("T1"))
        var t2 = _labels_of(ops, a, q, 1, q[unsafe_offset=0], String("T2"))
        fields.append(_bool_field(String("isomorphic"), isomorphic(t1, t2, q[unsafe_offset=0])))
        return
    # the rest read a linkage matrix
    var m = q[unsafe_offset=0]
    _four_columns(q)
    if operation == TREE_FN_TO_TREE or operation == TREE_FN_DENDROGRAM:
        var z = fn_numbers(a[unsafe_offset=0], 4 * m)
        var host = linkage_admit(_narrow(z), m)
        if operation == TREE_FN_TO_TREE:
            _to_tree(ops, GivenTree(host^), z, m, q[unsafe_offset=26] != 0, fields)
        else:
            _dendrogram(a, q, t, z, m, fields)
        return
    var given = _numbers_of(ops, a, q, 0, 4 * m)
    if operation == TREE_FN_CORRESPOND or operation == TREE_FN_NUM_OBS:
        if not given.finite(4 * m):
            raise Error("ValueError: Linkage 'Z' contains non-finite values.")
        linkage_refuse(given, m)
        if operation == TREE_FN_NUM_OBS:
            fields.append(field_i64(String("n"), m + 1))
        else:
            fields.append(_bool_field(String("correspond"), condensed_count(q[unsafe_offset=2]) == m + 1))
        comptime if HOST_RAN_REPORTS:
            if not given.there:
                result_ran_on_cpu(fields, "the rows of a matrix on the host are checked there, and the answer is a count")
        return
    var tree = GivenTree(given, m)
    if operation >= TREE_FN_MAXDISTS and operation <= TREE_FN_MAXRSTAT:
        _greatest(ops, operation, tree, a, q, fields)
    elif operation == TREE_FN_LEADERS:
        if q[unsafe_offset=2] != m + 1:
            raise Error("ValueError: Mismatch: len(T)!=Z.shape[0] + 1.")
        var numbers = ops.lend_i(a[unsafe_offset=1], m + 1, _there(q, 1))
        var found = leaders_run(ops, tree, numbers)
        if any_twice(ops.at_i(found.clusters), found.count):  # a number led twice is no flat cluster of this tree
            var nodes = ops.get_i(found.nodes, found.count)
            var clusters = ops.get_i(found.clusters, found.count)
            raise Error("ValueError: T is not a valid assignment vector. Error found when examining linkage node "
                        + String(led_twice(nodes, clusters)) + " (< 2n-1).")
        var answers = ClusterAnswers(_there(q, 0) or _there(q, 1))
        answers.ints(ops, String("L"), found.nodes, found.count, fields)
        answers.ints(ops, String("M"), found.clusters, found.count, fields)
        answers.done(ops, fields)
    elif operation == TREE_FN_MONOTONIC:
        fields.append(_bool_field(String("monotonic"), monotonic(given, m)))
    else:  # TREE_FN_TO_MLAB
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if given.there:
                var answers = ClusterAnswers(True)
                lent_mlab(ops, given, m, answers, fields)
                return
        fields.append(result_words(String("ZM"), to_mlab(given, m), 2, 3))


def hierarchy_tree_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != TREE_FN_ADDRESSES or np != TREE_FN_INTS or nf != TREE_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: cluster.hierarchy tree entry: the request layout differs")
        if operation < 0 or operation >= TREE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown cluster.hierarchy tree function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var t = _F64P(unsafe_from_address=ff)[unsafe_offset=0]
        var fields = List[ResultArray]()
        var notices = List[String]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var ops = HostOps()
            _run(ops, operation, a, q, t, fields, notices)
            _ = ops^
        else:
            var ops = DeviceOps(x_cluster_fn_ctx())
            _run(ops, operation, a, q, t, fields, notices)
            _ = ops^
        if len(notices) > 0:
            # (every notice here is is_valid_linkage's or is_valid_im's with warning=True: SciPy's ClusterWarning)
            result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_CLUSTER))
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
