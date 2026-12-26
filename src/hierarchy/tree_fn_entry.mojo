# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE REST OF `cluster.hierarchy` (lane w804, 2026-12-23): the functions of
scipy.cluster.hierarchy that read a linkage matrix and answer about it, and `fclusterdata`. Table
mojolearn.hierarchy.trees.v1, routed by hierarchy/function_rows_hierarchy.mojo, beside hierarchy/linkage_fn_entry.mojo
(whose bodies they run on this library's column), hierarchy/row_steps.mojo and hierarchy/dendro_steps.mojo.

  addresses  0 Z / X / T1 (float64; X float32), 1 R (float32) / T (int32) / T2 / Y, 2 labels (text), 3 the palette (text),
             4 name / above_threshold_color (text)
  ints       0 rows and 1 columns of array 0; 2 rows and 3 columns of array 1; 4 the palette's count, 5 its bytes; 6 the
             rank and 7 .. 14 the extents of an array of any rank; 15 depth / i / throw / p; 16 criterion / warning /
             truncate_mode; 17 metric; 18 method / count_sort; 19 distance_sort; 20 the bytes of text 4; 21
             color_threshold's form (1 a number); 22 show_leaf_counts; 23 get_leaves; 24 the labels' count, 25 their bytes;
             26 to_tree's rd; the dtype words of arrays read where they lie: 27 X's, T1's or the tested matrix's, 28 T's,
             T2's or Y's, 29 R's
  floats     0 t / color_threshold
  result     the RESULT handle this entry mints ("entry_result")

AN ARRAY LENT ON THE DEVICE (lane w924; x_cluster/lent_slots.mojo, hierarchy/row_steps.mojo `RowNumbers`): X, R, T, T1, T2
and the matrix of the two structure tests are read where they lie, fclusterdata's T and the three subtree maxima answered
there. Y of `correspond` is asked for its length alone. A linkage matrix (float64) is a host array: its admission reads each
row after the rows before it.

CARE: once per call: each array read once into host words, one body, its answer copied once. State: none."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.device_write import on_device
from core.result_array import result_notices_append
from core.result_store import ResultArray, result_mint
from core.result_words import result_words
from core.fn_entry_kit import fn_numbers, fn_text, field_text, field_i64, FN_U8
from core.fn_words import fn_word_int
from x_cluster.ops import ClusterOps
from x_cluster.host.host_ops import HostOps
from x_cluster.device_ops import DeviceOps, x_cluster_fn_ctx
from x_cluster.lent_slots import ClusterAnswers, GivenWords
from x_cluster.bodies import link_squared
from x_cluster.tree_bodies import TREE_WALK_MAX
from hierarchy.linkage_fn import (
    linkage_given, linkage_run, linkage_admit, fcluster_run, inconsistency_admit, observed_distances, condensed_count, leaders_run,
    sizes_and_leaves_run, LinkageTree, LINKAGE_METRIC_EUCLIDEAN, _tree_slots,
)
from hierarchy.row_steps import RowNumbers, any_twice, isomorphic, monotonic
from hierarchy.tree_fn import (
    linkage_faults, inconsistency_faults, from_mlab, to_mlab, led_twice,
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
#: the dtype words of the arrays read where they lie: array 0's; T's, T2's or Y's; R's
comptime _Q_DTYPE = 27
comptime _Q_SECOND_DTYPE = 28
comptime _Q_R_DTYPE = 29
#: The operation list a later tool reads (code, public name, the body it runs).
comptime TREE_FN_OPERATIONS = "0 fclusterdata linkage_run;1 leaders leaders_run;2 maxdists tree_walk;3 maxinconsts tree_walk;4 maxRstat tree_walk;5 is_valid_linkage linkage_faults;6 is_valid_im inconsistency_faults;7 is_monotonic monotonic;8 is_isomorphic isomorphic;9 correspond condensed_count;10 num_obs_linkage linkage_admit;11 from_mlab_linkage from_mlab;12 to_mlab_linkage to_mlab;13 to_tree sizes_and_leaves_run;14 dendrogram dendrogram_of"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _narrow(z: List[Float64]) -> List[Float32]:
    """The words of a linkage matrix as `linkage_admit` reads them."""
    var words = List[Float32](capacity=len(z))
    for k in range(len(z)):  # small-loop(one word each, once per call)
        words.append(Float32(z[k]))
    return words^


def _bool_field(name: String, value: Bool) -> ResultArray:
    """A bool answer (rank 0, one byte)."""
    var data = List[UInt8](length=1, fill=UInt8(1) if value else UInt8(0))
    return ResultArray(name.copy(), FN_U8, 0, 1, 0, data^)


def _four_columns(q: _IntP) raises:
    if q[1] != 4:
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
    var n = q[0]
    var x = GivenWords(a[0], n * q[1], on_device(q[_Q_DTYPE]))
    var method = q[18]
    var metric = q[17]
    var z: List[Float64]
    if link_squared(method) and metric != LINKAGE_METRIC_EUCLIDEAN:
        # SciPy hands linkage the distances themselves, so any metric goes with every method
        if n < 2:
            raise Error("ValueError: The number of observations cannot be determined on an empty distance matrix.")
        var y = observed_distances(x.host(ops), n, q[1], metric)
        z = linkage_run(ops, y, -1, len(y), 0, True, method, metric, False)
    else:
        var held = List[Float32]()
        var slot = linkage_given(ops, x, False, metric, False, held)
        z = linkage_run(ops, held, slot, n, q[1], False, method, metric, False)
    var m = n - 1
    if a[1] != 0:
        if q[3] != 4:
            raise Error("ValueError: Inconsistency matrix 'R' must have 4 columns.")
        if q[2] != m:
            raise Error("ValueError: mojolearn fclusterdata: R has " + String(q[2]) + " rows for the " + String(m)
                        + " merges of X's " + String(n) + " observations")
    var r = GivenWords(a[1], 4 * m if a[1] != 0 else 0, on_device(q[_Q_R_DTYPE]))
    var monocrit = GivenWords(0, 0, False)
    var tree = linkage_admit(_narrow(z), m)
    var own = List[Int32]()
    var labels = fcluster_run(ops, tree, t, q[16], q[15], r, monocrit, own)
    if labels < 0:
        fields.append(result_words(String("T"), own))
        return
    var answers = ClusterAnswers(x.there or r.there)
    answers.ints(ops, String("T"), labels, n, fields)
    answers.done(ops, fields)


def _greatest[O: ClusterOps](
    mut ops: O, operation: Int, tree: LinkageTree, a: _IntP, q: _IntP, mut fields: List[ResultArray]
) raises:
    """maxdists, maxinconsts, maxRstat: each merge's subtree's greatest distance, or greatest column of R."""
    var n = tree.n
    var m = n - 1
    var name = String("MD")
    var r = GivenWords(a[1], 4 * q[2] if operation != TREE_FN_MAXDISTS else 0, on_device(q[_Q_R_DTYPE]))
    var column = 3
    if operation != TREE_FN_MAXDISTS:
        name = String("MI") if operation == TREE_FN_MAXINCONSTS else String("MR")
        if q[3] != 4:
            raise Error("ValueError: Inconsistency matrix 'R' must have 4 columns.")
        inconsistency_admit(r.host(ops), q[2])
        if operation == TREE_FN_MAXRSTAT:
            column = q[15]
            if column < 0 or column > 3:
                raise Error("ValueError: i must be an integer between 0 and 3 inclusive.")
        if q[2] != m:
            raise Error("ValueError: The inconsistency matrix and linkage matrix each have a different number of rows.")
    var s = _tree_slots(ops, tree)
    var most = ops.zeros(m)
    if operation == TREE_FN_MAXDISTS:
        ops.tree_walk(TREE_WALK_MAX, s.children, s.parent, s.hgt, s.hgt, 1, 0, n, n, s.sizes, most)
    else:
        var rs = r.slot(ops)
        ops.tree_walk(TREE_WALK_MAX, s.children, s.parent, s.hgt, rs, 4, column, n, n, s.sizes, most)
    var answers = ClusterAnswers(r.there)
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


def _valid(operation: Int, a: _IntP, q: _IntP, mut fields: List[ResultArray], mut notices: List[String]) raises:
    """is_valid_linkage and is_valid_im: an array of any rank, its shape tested first, as SciPy does."""
    var linkage = operation == TREE_FN_VALID_LINKAGE
    var given = fn_text(a[4], q[20])
    var name = String("") if given.byte_length() == 0 else "'" + given + "' "
    var what = (String("Linkage") if linkage else String("Inconsistency")) + " matrix " + name
    var faults = List[String]()
    if q[6] != 2:
        faults.append(what + "must have shape=2 (i.e. be two-dimensional).")
    elif q[8] != 4:
        faults.append(what + "must have 4 columns.")
    elif q[7] == 0:
        faults.append(String("Linkage must be computed on at least two observations.") if linkage
                      else what + "must have at least one row.")
    else:
        var words = RowNumbers(a[0], q[_Q_DTYPE], 4 * q[7])
        faults = linkage_faults(words, q[7], name) if linkage else inconsistency_faults(words, q[7], name)
    _structure_answer(String("valid"), faults^, q[15] != 0, q[16] != 0, fields, notices)


def _mlab[O: ClusterOps](mut ops: O, a: _IntP, q: _IntP, mut fields: List[ResultArray]) raises:
    """from_mlab_linkage: an empty array comes back as it is."""
    var rank = q[6]
    if rank == 1 and q[7] == 0:
        fields.append(result_words(String("Z"), List[Float64]()))
        return
    if rank != 2:
        raise Error("ValueError: The linkage array must be rectangular.")
    if q[7] == 0:
        fields.append(result_words(String("Z"), List[Float64](), 2, q[8]))
        return
    if q[8] < 3:
        raise Error("ValueError: mojolearn from_mlab_linkage: Z has " + String(q[8])
                    + " columns; MATLAB's form has three (two clusters and their distance)")
    fields.append(result_words(String("Z"), from_mlab(ops, fn_numbers(a[0], q[7] * q[8]), q[7], q[8]), 2, q[8] + 1))


def _to_tree[O: ClusterOps](
    mut ops: O, tree: LinkageTree, z: List[Float64], m: Int, every: Bool, mut fields: List[ResultArray]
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
    var labels = _texts(a[2], q[24], q[25])
    if a[2] != 0 and len(labels) != n:
        raise Error("ValueError: Dimensions of Z and labels must be consistent.")
    var palette = _texts(a[3], q[4], q[5])
    if len(palette) == 0:
        for k in range(1, 10):  # small-loop(SciPy's nine colours)
            palette.append("C" + String(k))
    var above = fn_text(a[4], q[20])
    if above.byte_length() == 0:
        above = String("C0")
    var d = dendrogram_of(z, m, q[15], q[16], fn_word_int(q, 21) == 1, t, fn_word_int(q, 18), fn_word_int(q, 19),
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
            ivl.append("(" + String(Int(z[4 * (node - n) + 3])) + ")" if q[22] != 0 else String(""))
        elif len(labels) > 0:
            ivl.append(labels[node].copy())
        else:
            ivl.append(String(node))
    fields.append(result_words(String("icoord"), d.x, 2, 4))
    fields.append(result_words(String("dcoord"), d.y, 2, 4))
    fields.append(field_text(String("ivl"), ivl))
    if q[23] != 0:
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
        _valid(operation, a, q, fields, notices)
        return
    if operation == TREE_FN_FROM_MLAB:
        _mlab(ops, a, q, fields)
        return
    if operation == TREE_FN_ISOMORPHIC:
        var labels = RowNumbers(a[0], q[_Q_DTYPE], q[0])
        var others = RowNumbers(a[1], q[_Q_SECOND_DTYPE], q[2])
        if not labels.finite():
            raise Error("ValueError: T1 contains non-finite values.")
        if not others.finite():
            raise Error("ValueError: T2 contains non-finite values.")
        if q[0] != q[2]:
            raise Error("ValueError: T1 and T2 must have the same number of elements.")
        fields.append(_bool_field(String("isomorphic"), isomorphic(labels, others)))
        return
    # the rest read a linkage matrix
    var m = q[0]
    _four_columns(q)
    var z = fn_numbers(a[0], 4 * m)
    var tree = linkage_admit(_narrow(z), m)
    if operation >= TREE_FN_MAXDISTS and operation <= TREE_FN_MAXRSTAT:
        _greatest(ops, operation, tree, a, q, fields)
    elif operation == TREE_FN_LEADERS:
        if q[2] != m + 1:
            raise Error("ValueError: Mismatch: len(T)!=Z.shape[0] + 1.")
        var numbers = ops.lend_i(a[1], m + 1, on_device(q[_Q_SECOND_DTYPE]))
        # L and M are host fields: both came home for the refusal below, which reads every number of M
        var found = leaders_run(ops, tree, numbers)
        if any_twice(found.clusters):  # a number led twice is no flat cluster of this tree
            raise Error("ValueError: T is not a valid assignment vector. Error found when examining linkage node "
                        + String(led_twice(found.nodes, found.clusters)) + " (< 2n-1).")
        fields.append(result_words(String("L"), found.nodes))
        fields.append(result_words(String("M"), found.clusters))
    elif operation == TREE_FN_MONOTONIC:
        fields.append(_bool_field(String("monotonic"), monotonic(z, m)))
    elif operation == TREE_FN_CORRESPOND:
        fields.append(_bool_field(String("correspond"), condensed_count(q[2]) == m + 1))
    elif operation == TREE_FN_NUM_OBS:
        fields.append(field_i64(String("n"), m + 1))
    elif operation == TREE_FN_TO_MLAB:
        fields.append(result_words(String("ZM"), to_mlab(z, m), 2, 3))
    elif operation == TREE_FN_TO_TREE:
        _to_tree(ops, tree, z, m, q[26] != 0, fields)
    else:
        _dendrogram(a, q, t, z, m, fields)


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
        var t = _F64P(unsafe_from_address=ff)[0]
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
            result_notices_append(fields, notices, List[Int](length=len(notices), fill=1))
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
