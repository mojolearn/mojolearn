# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTERING METRICS OF THE TYPED FUNCTION ENTRY (lane P3-F1B FN-METRICS-REST, 2026-12-06): the door sequences
of bindings/mcls_cluster_door.mojo (rand / adjusted rand / mutual information / homogeneity / completeness /
v-measure / Fowlkes-Mallows / their fused three, entropy, kl_divergence, silhouette, trustworthiness) and
bindings/metrics_exp_cluster_door.mojo (contingency_matrix, pair_confusion_matrix, normalized / adjusted mutual
information, calinski_harabasz_score, davies_bouldin_score) moved into core for core/metrics_fn_entry.mojo. ONE BODY:
the cluster label-pair table's typed runs (core/metrics_cluster_table.mojo `cluster_pair_run`, `cluster_hcv_run`, the
two-phase LOAD / ON_LOADED / FREE runs the doors call) on the column's table entry (the route row's companion at
FA_CLUSTER), and the clustering comparisons' program (core/metrics_exp_common_run.mojo `cluster_request_run`, the
body core/metrics_cluster_entry.mojo runs) on the column's x_metrics program entry; the labels through
core/metrics_fn_labels.mojo; the refusal words the doors' (file:line at each op).

CARE: per call the label step and one run of the door's body; nothing per row in this file. No state.
"""
from std.math import trunc
from std.memory import bitcast, unsafe_memcpy
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.entry_table import EntryRef
from core.family_cast_impl import family_min_f32
from core.host_column import host_items
from core.hostptr import read_i32
from core.labels_score_encode import score_encode_signed
from core.member_convert import member_convert
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.sparse_admit import sparse_coo_triples, sparse_desc_read
from core.sparse_result import csr_values_as, dense_csr_result
from metrics.mcls_impl import mcls_min_i32, mcls_max_i32
from checks.numerics import portable_exp64, portable_log64
# lane seams (2026-12-10): the seven label-pair operation codes moved unchanged to core
from core.metric_codes import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_MI_COUNTS,
)
from metrics.metrics_cluster_table import (
    cluster_ops_call,
    CLUSTER_OP_ENTROPY,
    CLUSTER_OP_KL_DIVERGENCE, CLUSTER_OP_SILHOUETTE, CLUSTER_OP_TRUSTWORTHINESS,
    cluster_pair_run, cluster_hcv_run, cluster_scalar_run, cluster_silhouette_run, cluster_trustworthiness_run,
    cluster_slots_run, cluster_codes_run, cluster_union_codes,
)
from core.arena_prog_run import MetricRoute, MetricKeptInputs
from core.device_lent import LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, LentAnswers, device_answer_end, lent_slot_marks
from core.host_finite_scan import host_all_finite_f32_strided
from core.fold_x_word import fold_x_slot
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.pairwise_ask import PAIRWISE_METRIC_BASE, PairwiseAsk  # lane w1050: trustworthiness by another metric
from neighbors.impl.distance.detail.distance_cells import PD_PRECOMPUTED
from spatial.seam_pairwise import seam_pairwise_rows
from core.session_context import sequence_ctx
from metrics.metric_lent import MetricLent
from metrics.metrics_fn_kept import (
    fn_kept_open, fn_kept_buffer, fn_kept_codes, fn_kept_lab, fn_kept_raw, fn_kept_signed,
)
from metrics.metrics_fn_lent import fn_i32_table, fn_lab_of  # lane w911: arrays lent on the device
from metrics.metrics_fn_labels import fn_i32_shape, fn_union
from metrics.slot_ops import (
    MS_RAND, MS_ARI, MS_MI, MS_FM, MS_HOMOG, MS_COMPL, MS_V_MEASURE, MS_HCV, MS_ENTROPY, MS_KL, MS_SILHOUETTE,
    MS_TRUST,
)
from metrics.metrics_exp_common_run import (
    cluster_request_run, contingency_dtype_code, CLU_CONTINGENCY, CLU_PAIR, CLU_NMI, CLU_AMI, CLU_CH, CLU_DB,
    cluster_pairs_run, pairs_listed, pair_forms_run, pair_form_score, CLU_MAX_CELLS,
)
from metrics.metrics_exp_impl import mexp_cast_i64
from metrics.metrics_fn_labels import (
    FnClasses, FnLab, fn_lab, fn_i32_labels, fn_label_cols, fn_refuse_matrix,
)
from core.member_labels_types import MEMBER_LABELS_TEXT
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_DATA_CONVERSION, MEMBER_NOTICE_COLUMN_Y_TEXT
from metrics.metrics_fn_request import (
    FnWords, FnFloats, fn_route, fn_companion, fn_scalar,
    FA_TRUE, FA_PRED, FA_OUT0, FA_OUT1, FA_OUT2, FA_POS_TEXT, FA_LABELS, FI_LABELS_COUNT, FI_LABELS_DTYPE,
    FI_N, FI_TRUE_DTYPE, FI_PRED_DTYPE, FI_FORM, FI_COLS, FI_CHOICE, FI_POS_LENGTH, FI_K, FI_BATCH, FI_D,
    FI_TRUE_COLS, FI_PRED_COLS, FI_PRED_ROWS, FI_PRED_RANK, FI_TRUE_RANK,
    FF_PARAM, FF_PARAM2,
    FN_ADJUSTED_RAND, FN_COMPLETENESS, FN_ENTROPY, FN_FOWLKES_MALLOWS, FN_HCV, FN_HOMOGENEITY, FN_KL_DIVERGENCE,
    FN_MUTUAL_INFO, FN_RAND, FN_SILHOUETTE_SAMPLES, FN_SILHOUETTE_SCORE, FN_TRUSTWORTHINESS, FN_V_MEASURE,
    FN_AMI, FN_CALINSKI, FN_CONTINGENCY, FN_DAVIES, FN_NMI, FN_PAIR_CONFUSION,
)
from metrics.metrics_fn_out import FnOut
from metrics.silhouette_forms import FI_SIL_AUX


def _table(a: FnWords) raises -> EntryRef:
    return fn_companion(a, 10, "cluster label-pair table")  # FA_CLUSTER


# ---- the label-pair scores (bindings/mcls_cluster_door.mojo:181-218, 746-810)


def _pair_op(op: Int) -> Int:
    if op == FN_RAND:
        return CLUSTER_OP_RAND
    if op == FN_ADJUSTED_RAND:
        return CLUSTER_OP_ADJUSTED_RAND
    if op == FN_MUTUAL_INFO:
        return CLUSTER_OP_MUTUAL_INFO
    if op == FN_HOMOGENEITY:
        return CLUSTER_OP_HOMOGENEITY
    if op == FN_COMPLETENESS:
        return CLUSTER_OP_COMPLETENESS
    if op == FN_V_MEASURE:
        return CLUSTER_OP_V_MEASURE
    return CLUSTER_OP_FOWLKES_MALLOWS


def _ms_pair_op(op: Int) -> Int:
    """The device-input kernel entry (metrics/slot_ops.mojo) of a label-pair score."""
    if op == FN_RAND:
        return MS_RAND
    if op == FN_ADJUSTED_RAND:
        return MS_ARI
    if op == FN_MUTUAL_INFO:
        return MS_MI
    if op == FN_HOMOGENEITY:
        return MS_HOMOG
    if op == FN_COMPLETENESS:
        return MS_COMPL
    if op == FN_V_MEASURE:
        return MS_V_MEASURE
    if op == FN_HCV:
        return MS_HCV
    return MS_FM


def _labels_wide(t: Int, p: Int, n: Int) -> Bool:
    """Whether a table over the range of two sides' `n` raw int32 labels has more cells than two clusterings are compared
    by (metrics/metrics_exp_common_run.mojo `pairs_listed`): rand and adjusted rand are then given the labels' codes, whose
    range is the number of labels. One pass over both sides, across the host's cores, once per call of those two."""
    if n < 1:
        return False
    comptime CHUNK = 65536
    var tasks = (n + CHUNK - 1) // CHUNK
    var lows = List[Int32](length=tasks, fill=Int32(0))
    var highs = List[Int32](length=tasks, fill=Int32(0))
    var first = _i32_words(t)
    var second = _i32_words(p)

    def reach(c: Int) {mut lows, mut highs, imm first, imm second, imm n}:
        var low = first[unsafe_offset=c * CHUNK]
        var high = low
        for i in range(c * CHUNK, min((c + 1) * CHUNK, n)):  # the chunk's rows
            low = min(low, min(first[unsafe_offset=i], second[unsafe_offset=i]))
            high = max(high, max(first[unsafe_offset=i], second[unsafe_offset=i]))
        lows[c] = low
        highs[c] = high

    host_items(reach, tasks, 4 * n)
    var lo = Int(lows[0])
    var hi = Int(highs[0])
    for c in range(1, tasks):  # small-loop(the chunks' answers)
        lo = min(lo, Int(lows[c]))
        hi = max(hi, Int(highs[c]))
    var width = hi - lo + 1
    return width > 65536 or width * width > CLU_MAX_CELLS  # (the first keeps the product of any int32 range in a word)


@always_inline
def _i32_words(address: Int) -> MutPointer[Int32, MutUntrackedOrigin]:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)


def _pair_forms_written(op: Int, a: FnWords, f: FnFloats, route: MetricRoute, first: Int, second: Int, n: Int, ka: Int,
                        kb: Int, beta: Float64) raises:
    """A label-pair score of two clusterings of many classes (`pairs_listed`), given as their codes: from the list of the
    pairs of classes that hold a row, without the ka x kb table. The answers at the call's outputs."""
    var forms = pair_forms_run(route, first, second, n, ka, kb,
                               op != FN_RAND and op != FN_ADJUSTED_RAND and op != FN_FOWLKES_MALLOWS, List[List[Int32]]())
    if op != FN_HCV:
        fn_scalar(a, FA_OUT0, pair_form_score(forms, _pair_op(op), n, beta))
        return
    fn_scalar(a, FA_OUT0, pair_form_score(forms, CLUSTER_OP_HOMOGENEITY, n, 1.0))
    fn_scalar(a, FA_OUT1, pair_form_score(forms, CLUSTER_OP_COMPLETENESS, n, 1.0))
    fn_scalar(a, FA_OUT2, pair_form_score(forms, CLUSTER_OP_V_MEASURE, n, f[unsafe_offset=FF_PARAM]))


def _cluster_pair_kept(op: Int, a: FnWords, q: FnWords, f: FnFloats, entry: EntryRef, route: MetricRoute, t: Int,
                       p: Int, n: Int, beta: Float64, raw: Bool) raises -> Bool:
    """`_cluster_pair` with its labels kept in the caller-held scope (`fn_kept_open` answered True): rand and
    adjusted rand (`raw`: their labels' range is no wide one) read the int32 words (`fn_kept_raw`: the caller's int32
    buffer, or int64 labels' narrowed copy, kept
    under the caller's buffer); the others the union codes over [0, k - 1] (`cluster_union_codes`), here each side's
    codes over its own classes (`fn_lab`, the same order: the integers ascending) kept under the caller's buffer and
    mapped through the side's class -> union table on the device. The answers written as `_cluster_pair` writes them;
    False when no input was kept (the caller then runs the host-input form). Once per call."""
    if raw:
        var st = fn_kept_raw(route, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], t, n)
        var sp = fn_kept_raw(route, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], p, n)
        if st < 0 and sp < 0:
            return False
        var kept = MetricKeptInputs()
        kept.add(t, st, List[Int32]())
        kept.add(p, sp, List[Int32]())
        var addrs: List[Int] = [t, p]
        var ints: List[Int] = [n]
        var values = List[Float64]()
        _ = cluster_slots_run(entry, _ms_pair_op(op), kept, addrs, ints, List[Float64](), List[Int](), values)
        _ = len(kept.slots)
        fn_scalar(a, FA_OUT0, values[0])
        return True
    # (`fn_i32_labels`' int32 words, whatever the labels were given as: nothing for `fn_lab` to refuse, and the codes
    # of the narrowed words are the codes of the caller's int64 ones)
    var ca = fn_lab(t, MEMBER_I32, n, "labels_true")
    var cb = fn_lab(p, MEMBER_I32, n, "labels_pred")
    var st = fn_kept_codes(route, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], ca.codes, n)
    var sp = fn_kept_codes(route, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], cb.codes, n)
    if st < 0 and sp < 0:
        return False
    _pair_union_run(op, a, f, entry, route, ca, cb, st, sp, n, beta)
    return True


def _pair_union_run(op: Int, a: FnWords, f: FnFloats, entry: EntryRef, route: MetricRoute, ca: FnLab, cb: FnLab, st: Int,
                    sp: Int, n: Int, beta: Float64) raises:
    """A label-pair score in the table's device-input form (CLUSTER_OP_SLOTS) over both sides' codes, each in its slot
    (`st`, `sp`; -1: the host codes, uploaded by the run) and mapped on the device through its class -> union table: the
    union codes over [0, k - 1] that `cluster_pair_run` hands the host-input form; of many classes (`pairs_listed`) from
    the codes as they are (`_pair_forms_written`). The answers at the call's outputs."""
    var tu = List[Int32]()
    var pu = List[Int32]()
    var merged = fn_union(ca.classes, cb.classes, tu, pu)
    var kept = MetricKeptInputs()
    if pairs_listed(n, merged.count(), merged.count()):
        kept.add(Int(ca.codes.unsafe_ptr()), st, List[Int32]())
        kept.add(Int(cb.codes.unsafe_ptr()), sp, List[Int32]())
        _pair_forms_written(op, a, f, route.with_kept(kept), Int(ca.codes.unsafe_ptr()), Int(cb.codes.unsafe_ptr()), n,
                            ca.classes.count(), cb.classes.count(), beta)
        _ = len(kept.slots)  # the run reads it through the route above
        _ = len(ca.codes)  # read through their addresses above (a side not kept)
        _ = len(cb.codes)
        return
    kept.add(Int(ca.codes.unsafe_ptr()), st, tu^)
    kept.add(Int(cb.codes.unsafe_ptr()), sp, pu^)
    var addrs: List[Int] = [Int(ca.codes.unsafe_ptr()), Int(cb.codes.unsafe_ptr())]
    var ints: List[Int] = [n]
    var floats = List[Float64]()
    if op != FN_RAND and op != FN_ADJUSTED_RAND:
        ints = [n, 0, merged.count() - 1]
        if op == FN_V_MEASURE or op == FN_HCV:
            floats.append(f[unsafe_offset=FF_PARAM] if op == FN_HCV else beta)
    var values = List[Float64]()
    _ = cluster_slots_run(entry, _ms_pair_op(op), kept, addrs, ints, floats, List[Int](), values)
    _ = len(kept.slots)
    _ = len(ca.codes)  # read through their addresses above (a side not kept)
    _ = len(cb.codes)
    fn_scalar(a, FA_OUT0, values[0])
    if op == FN_HCV:
        fn_scalar(a, FA_OUT1, values[1])
        fn_scalar(a, FA_OUT2, values[2])


def _pair_side_lent(a: FnWords, q: FnWords, which: Int, n: Int, name: String) raises -> FnLab:
    """One side of a pair of which a side is lent on the device (`_cluster_pair_lent`), with `fn_i32_labels`' refusals in
    its order and words: the shape, then for int64 labels the int32 range (the sorted classes' two ends)."""
    var dtype = q[unsafe_offset=FI_TRUE_DTYPE] if which == FA_TRUE else q[unsafe_offset=FI_PRED_DTYPE]
    var cols = fn_label_cols(q[unsafe_offset=FI_TRUE_COLS] if which == FA_TRUE else q[unsafe_offset=FI_PRED_COLS], dtype)
    if dtype != MEMBER_I32 and dtype != MEMBER_I64:
        # a float or TEXT side is a host array (the schema lends int32 and int64 alone): its int32 words' codes
        var held = List[Int32]()
        var words = fn_i32_labels(a[unsafe_offset=which], dtype, n, cols, name, held)
        var side = fn_lab(words, MEMBER_I32, n, name)
        _ = len(held)  # read through its address above
        return side^
    fn_i32_shape(n, cols, name)
    var lab = fn_lab_of(a, q, which, n, name)
    if dtype == MEMBER_I64:
        _ = fn_i32_table(lab, name)
    return lab^


def _cluster_pair_lent(op: Int, a: FnWords, q: FnWords, f: FnFloats, entry: EntryRef, n: Int,
                       beta: Float64) raises -> Int:
    """`_cluster_pair` of a call lent a side on the device (lane w911): each side's codes over its own classes, a lent
    side's in its slot, through `_pair_union_run`; rand and adjusted rand, which read raw labels from host inputs, answer
    the same from codes in the labels' order (metrics/metrics_cluster_table.mojo `cluster_pair_run`). Once per call."""
    var ca = _pair_side_lent(a, q, FA_TRUE, n, "labels_true")
    var cb = _pair_side_lent(a, q, FA_PRED, n, "labels_pred")
    _pair_union_run(op, a, f, entry, fn_route(a, q), ca, cb, ca.slot, cb.slot, n, beta)
    return 0


def _given_counts(a: FnWords, q: FnWords, k: Int, mut total: Int) raises -> List[Int32]:
    """mutual_info_score's contingency= (FI_K x FI_LABELS_COUNT, dense or sparse, any numeric dtype) as the k x k int32
    counts the label forms make of their labels (k the larger side; the rows and columns past the given ones hold
    nothing), and their sum. A number is read as scikit-learn reads it, as an integer: its fraction is dropped (a matrix
    made with eps gives its counts back), a sparse matrix' before its repeated entries are added. A count below zero, or
    a number that is not finite, is refused. Host work of a host argument, once per call: one conversion of the cells and
    one pass over them, both over the host's cores."""
    comptime who = "mutual_info_score"
    var rows = q[unsafe_offset=FI_K]
    var cols = q[unsafe_offset=FI_LABELS_COUNT]
    var dtype = q[unsafe_offset=FI_LABELS_DTYPE]
    var cells = List[Float64](length=max(rows * cols, 1), fill=0.0)
    if (dtype & MEMBER_LAYOUT_SPARSE) != 0:
        var d = sparse_desc_read(a[unsafe_offset=FA_LABELS], rows, cols, who)
        var values = List[Float64](length=max(d.nnz, 1), fill=1.0)
        if d.data != 0 and d.nnz > 0:
            member_convert(d.data, d.data_dtype, d.nnz, Int(values.unsafe_ptr()), MEMBER_F64, 1, d.nnz, False)
        d.data = 0  # (the structure alone below: the values are read above in their own dtype)
        var held = sparse_coo_triples(d, who)
        if d.nnz > 0:
            var row = read_i32(held.block[0], d.nnz)
            var col = read_i32(held.block[1], d.nnz)
            for e in range(d.nnz):  # the stored entries, serial: repeated ones add into one cell
                cells[Int(row[e]) * cols + Int(col[e])] += trunc(values[e])
        _ = held^  # read through its addresses above
    elif rows * cols > 0:
        member_convert(a[unsafe_offset=FA_LABELS], dtype & 255, cols, Int(cells.unsafe_ptr()), MEMBER_F64, rows, cols, False)
    var counts = List[Int32](length=max(k * k, 1), fill=Int32(0))
    var sums = List[Int](length=max(rows, 1), fill=0)

    def one(i: Int) {mut counts, mut sums, imm cells, imm cols, imm k}:
        var sum = 0
        for j in range(cols):  # row i
            var v = cells[i * cols + j]
            if not (v > -1.0 and v < 2147483648.0):
                sums[i] = -1
                return
            counts[i * k + j] = Int32(Int(v))
            sum += Int(v)
        sums[i] = sum

    host_items(one, rows, 4 * rows * cols)
    total = 0
    for i in range(rows):  # small-loop(the classes)
        if sums[i] < 0:
            raise Error("ValueError: mojolearn mutual_info_score: contingency holds counts from 0 to "
                        + "2147483647; row " + String(i) + " has another number")
        total += sums[i]
    if total > 2147483647:
        raise Error("ValueError: mojolearn mutual_info_score: contingency counts more than 2147483647 samples")
    return counts^


def _given_listed(a: FnWords, q: FnWords) raises -> Float64:
    """The mutual information of a sparse contingency= of many classes: its stored counts as the pairs of labels they count,
    one a sample, scored as two label vectors are (`pair_forms_run`), without a cell for every pair of classes. Host work of
    a host argument, once per call: a pass over the stored entries, and one that writes the samples, over the host's cores."""
    comptime who = "mutual_info_score"
    var rows = q[unsafe_offset=FI_K]
    var cols = q[unsafe_offset=FI_LABELS_COUNT]
    var d = sparse_desc_read(a[unsafe_offset=FA_LABELS], rows, cols, who)
    var values = List[Float64](length=max(d.nnz, 1), fill=1.0)
    if d.data != 0 and d.nnz > 0:
        member_convert(d.data, d.data_dtype, d.nnz, Int(values.unsafe_ptr()), MEMBER_F64, 1, d.nnz, False)
    d.data = 0  # (the structure alone below: the values are read above in their own dtype)
    var count = d.nnz
    var held = sparse_coo_triples(d, who)
    var starts = List[Int](capacity=count + 1)
    var total = 0
    for e in range(count):  # the stored entries: where each one's samples start
        var v = values[e]
        if not (v > -1.0 and v < 2147483648.0):
            raise Error("ValueError: mojolearn mutual_info_score: contingency holds counts from 0 to "
                        + "2147483647; stored entry " + String(e) + " is another number")
        starts.append(total)
        total += Int(v)
    starts.append(total)
    if total > 2147483647:
        raise Error("ValueError: mojolearn mutual_info_score: contingency counts more than 2147483647 samples")
    if total == 0:
        return 0.0
    var row = read_i32(held.block[0], count)
    var col = read_i32(held.block[1], count)
    var first = List[Int32](unsafe_uninit_length=total)
    var second = List[Int32](unsafe_uninit_length=total)

    def write(e: Int) {mut first, mut second, imm starts, imm row, imm col}:
        for i in range(starts[e], starts[e + 1]):  # the samples of stored entry e
            first[i] = row[e]
            second[i] = col[e]

    host_items(write, count, 2 * total)
    _ = held^  # read through its addresses above
    var forms = pair_forms_run(fn_route(a, q), Int(first.unsafe_ptr()), Int(second.unsafe_ptr()), total, rows, cols, True,
                               List[List[Int32]]())
    _ = len(first)  # read through its address above
    _ = len(second)
    return pair_form_score(forms, CLUSTER_OP_MUTUAL_INFO, total, 1.0)


def _given_dense_listed(a: FnWords, q: FnWords, most: Int, mut score: Float64) raises -> Bool:
    """`_given_listed` of a dense contingency= of many classes, into `score`; False, and nothing scored, where it counts more
    than `most` samples: the square matrix of its classes (`_given_counts`) is then the smaller form. Host work of a host
    argument, once per call: one conversion of the cells and two passes over them, all over the host's cores."""
    var rows = q[unsafe_offset=FI_K]
    var cols = q[unsafe_offset=FI_LABELS_COUNT]
    var cells = List[Float64](length=max(rows * cols, 1), fill=0.0)
    if rows * cols > 0:
        member_convert(a[unsafe_offset=FA_LABELS], q[unsafe_offset=FI_LABELS_DTYPE] & 255, cols, Int(cells.unsafe_ptr()),
                       MEMBER_F64, rows, cols, False)
    var starts = List[Int](length=rows + 1, fill=0)  # where each row's samples start

    def count(i: Int) {mut starts, imm cells, imm cols}:
        var sum = 0
        for j in range(cols):  # row i
            var v = cells[i * cols + j]
            if not (v > -1.0 and v < 2147483648.0):
                starts[i + 1] = -1
                return
            sum += Int(v)
        starts[i + 1] = sum

    host_items(count, rows, 4 * rows * cols)
    for i in range(rows):  # a chain: a row's samples start where those of the row before it end
        if starts[i + 1] < 0:
            raise Error("ValueError: mojolearn mutual_info_score: contingency holds counts from 0 to "
                        + "2147483647; row " + String(i) + " has another number")
        starts[i + 1] += starts[i]
    var total = starts[rows]
    if total > 2147483647:
        raise Error("ValueError: mojolearn mutual_info_score: contingency counts more than 2147483647 samples")
    score = 0.0
    if total == 0:
        return True
    if total > most:
        return False
    var first = List[Int32](unsafe_uninit_length=total)
    var second = List[Int32](unsafe_uninit_length=total)

    def write(i: Int) {mut first, mut second, imm starts, imm cells, imm cols}:
        var at = starts[i]
        for j in range(cols):  # row i
            for _ in range(Int(cells[i * cols + j])):  # the samples of the cell
                first[at] = Int32(i)
                second[at] = Int32(j)
                at += 1

    host_items(write, rows, 2 * total + rows * cols)
    var forms = pair_forms_run(fn_route(a, q), Int(first.unsafe_ptr()), Int(second.unsafe_ptr()), total, rows, cols, True,
                               List[List[Int32]]())
    _ = len(first)  # read through its address above
    _ = len(second)
    score = pair_form_score(forms, CLUSTER_OP_MUTUAL_INFO, total, 1.0)
    return True


def _mutual_info_given(a: FnWords, q: FnWords) raises -> Int:
    """mutual_info_score(contingency=): the counts stand for the labels, which are not read (scikit-learn's rule). No
    sample at all is no information, 0. Of many classes the counts are read as the samples they count, so a matrix of one
    long side is not made square."""
    var k = max(q[unsafe_offset=FI_K], q[unsafe_offset=FI_LABELS_COUNT])
    if k * k > CLU_MAX_CELLS:
        var listed = 0.0
        if (q[unsafe_offset=FI_LABELS_DTYPE] & MEMBER_LAYOUT_SPARSE) != 0:
            listed = _given_listed(a, q)
        elif not _given_dense_listed(a, q, min(k * k, 2147483647), listed):  # (the run counts k x k cells in Int32)
            return _mutual_info_counted(a, q, k)
        fn_scalar(a, FA_OUT0, listed)
        return 0
    return _mutual_info_counted(a, q, k)


def _mutual_info_counted(a: FnWords, q: FnWords, k: Int) raises -> Int:
    """`_mutual_info_given` from the k x k matrix of the counts."""
    var total = 0
    var counts = _given_counts(a, q, k, total)
    if total == 0:
        fn_scalar(a, FA_OUT0, 0.0)
        return 0
    var score: Array[Float64, 1] = [0.0]
    _ = cluster_ops_call(_table(a), CLUSTER_OP_MI_COUNTS, Int(counts.unsafe_ptr()), 0, total, k, 0, 1.0,
                         Int(score.unsafe_ptr()))
    _ = len(counts)  # read through its address above
    fn_scalar(a, FA_OUT0, score[0])
    _ = score
    return 0


def _cluster_pair(op: Int, a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """`_cluster_pair`: both label vectors as int32 (`_pair_i32`), beta (v_measure's, FF_PARAM: `float(beta)`; the
    schema refused a non-number), the table's typed run. mutual_info_score's contingency= takes the labels' place
    (`_given_counts`); fowlkes_mallows_score's sparse= is refused by the schema in the door's words
    (mcls_cluster_door.mojo:758-769); fowlkes_mallows_score with both vectors empty answers 0.0 before any conversion
    (:770-781)."""
    var n = q[unsafe_offset=FI_N]
    if op == FN_MUTUAL_INFO:
        if a[unsafe_offset=FA_LABELS] != 0:
            return _mutual_info_given(a, q)
        if a[unsafe_offset=FA_TRUE] == 0 or a[unsafe_offset=FA_PRED] == 0:
            raise Error("ValueError: mojolearn mutual_info_score: give labels_true and labels_pred, or contingency")
    if op == FN_FOWLKES_MALLOWS and n == 0:
        fn_scalar(a, FA_OUT0, 0.0)
        return 0
    if a[unsafe_offset=FA_TRUE] < 0 or a[unsafe_offset=FA_PRED] < 0:
        return _cluster_pair_lent(op, a, q, f, _table(a), n, f[unsafe_offset=FF_PARAM] if op == FN_V_MEASURE else 1.0)
    var held_t = List[Int32]()
    var held_p = List[Int32]()
    var t = fn_i32_labels(a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], n, fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE]),
                          "labels_true", held_t)
    var p = fn_i32_labels(a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], n, fn_label_cols(q[unsafe_offset=FI_PRED_COLS], q[unsafe_offset=FI_PRED_DTYPE]),
                          "labels_pred", held_p)
    var beta = f[unsafe_offset=FF_PARAM] if op == FN_V_MEASURE else 1.0
    var entry = _table(a)
    var route = fn_route(a, q)
    var raw = (op == FN_RAND or op == FN_ADJUSTED_RAND) and not _labels_wide(t, p, n)
    if fn_kept_open(route):
        # THE KEPT INPUTS (2026-12-17, metrics/metrics_fn_kept.mojo): inside the caller-held resident scope on a GPU
        # image the labels stay in the scope and the table's device-input form reads them (CLUSTER_OP_SLOTS: the
        # same kernels on the same words); outside a scope nothing below runs
        if _cluster_pair_kept(op, a, q, f, entry, route, t, p, n, beta, raw):
            _ = len(held_t)  # read through its address above
            _ = len(held_p)
            return 0
    if raw:
        fn_scalar(a, FA_OUT0, cluster_pair_run(entry, _pair_op(op), t, p, n, beta))
    else:
        # the codes among the labels either side holds (`cluster_pair_run` makes the same ones), and by how many those are:
        # the table, or the list of the pairs that hold a row
        var codes = List[Int32]()
        var k = cluster_union_codes(t, p, n, codes)
        var first = Int(codes.unsafe_ptr())
        if pairs_listed(n, k, k):
            _pair_forms_written(op, a, f, route, first, first + 4 * n, n, k, k, beta)
        elif op == FN_HCV:
            var hcv = cluster_hcv_run(entry, first, first + 4 * n, n, k, f[unsafe_offset=FF_PARAM])
            fn_scalar(a, FA_OUT0, hcv[0])
            fn_scalar(a, FA_OUT1, hcv[1])
            fn_scalar(a, FA_OUT2, hcv[2])
        else:
            fn_scalar(a, FA_OUT0, cluster_codes_run(entry, _pair_op(op), first, first + 4 * n, n, k, beta))
        _ = len(codes)  # read through its address above
    _ = len(held_t)  # read through its address above
    _ = len(held_p)
    return 0


# ---- entropy (bindings/mcls_cluster_door.mojo:221-289)


def _entropy(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """base: None, or a number (FF_PARAM; FF_PARAM2 is 1.0 when given). The nats, then
    `log(exp(value), base)` with the pinned binary64 exp and log (checks/numerics.mojo) and their refusals."""
    var n = q[unsafe_offset=FI_N]
    var held = List[Int32]()
    var cols = fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE])
    var kept = MetricKeptInputs()
    var lab: Int
    var lo: Int
    var hi: Int
    if a[unsafe_offset=FA_TRUE] < 0:
        # lent on the device (lane w911): the range from the sorted classes' two ends, the kernel's words the labels
        # themselves (int32 where they lie; int64 as their codes mapped to the class values on the device)
        fn_i32_shape(n, cols, "clustering")
        var side = fn_lab_of(a, q, FA_TRUE, n, "clustering")
        var table = fn_i32_table(side, "clustering")
        lo = Int(table[0])
        hi = Int(table[len(table) - 1])
        lab = a[unsafe_offset=FA_TRUE]
        if q[unsafe_offset=FI_TRUE_DTYPE] == MEMBER_I32:
            kept.add(lab, fold_x_slot(lab), List[Int32]())
        else:
            kept.add(lab, side.slot, table^)
    else:
        lab = fn_i32_labels(a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], n, cols, "clustering", held)
        var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=lab)
        lo = Int(mcls_min_i32(words, n))
        hi = Int(mcls_max_i32(words, n))
    var entry = _table(a)
    # THE KEPT INPUTS (`_cluster_pair_kept`): the labels' int32 words kept in the caller-held scope, read by the
    # table's device-input form (MS_ENTROPY, the same kernel); else the host-input operation, as before
    var route = fn_route(a, q)
    if lab > 0 and fn_kept_open(route):
        var slot = fn_kept_raw(route, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab, n)
        if slot >= 0:
            kept.add(lab, slot, List[Int32]())
    var value: Float64
    if kept.active():
        var values = List[Float64]()
        var addrs: List[Int] = [lab]
        var ints: List[Int] = [n, lo, hi]
        _ = cluster_slots_run(entry, MS_ENTROPY, kept, addrs, ints, List[Float64](), List[Int](), values)
        _ = len(kept.slots)
        value = values[0]
    else:
        # care-classical (2026-12-08): the one-call operations here and below (the two-phase LOAD / ON_LOADED / FREE
        # is the Python door's GIL window; a C call holds none: no heap handle, one entry call, the same body and
        # copies).
        value = cluster_scalar_run(entry, CLUSTER_OP_ENTROPY, lab, 0, n, lo, hi)
    _ = len(held)  # read through its address above
    if f[unsafe_offset=FF_PARAM2] == 0.0:
        fn_scalar(a, FA_OUT0, value)
        return 0
    var e = portable_exp64(value)
    if e == e and e - e != 0.0 and value - value == 0.0:
        raise Error("OverflowError: math range error")
    if e <= 0.0:
        raise Error("ValueError: math domain error")
    var top = portable_log64(e)
    var base = f[unsafe_offset=FF_PARAM]
    if base <= 0.0:
        raise Error("ValueError: math domain error")
    var bottom = portable_log64(base)
    if bottom == 0.0:
        raise Error("ZeroDivisionError: float division by zero")
    fn_scalar(a, FA_OUT0, top / bottom)
    return 0


# ---- kl_divergence (bindings/mcls_cluster_door.mojo:480-524)


def _has_negative(address: Int, n: Int) raises -> Bool:
    """A value below zero among `n` finite float32 values on the host, or in the slot of a hand-off word (lane w911)."""
    if address < 0:
        return (lent_slot_marks(address, n) & LENT_NEGATIVE) != 0
    return Float64(family_min_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), n)) < 0


def _kl(a: FnWords, q: FnWords) raises -> Int:
    """P and Q: float32 vectors or (n, 1) columns (`mc_f32_1d(x, name, True)` of an array is the exact-vector loader,
    bindings/metrics_vector_input_pyapi_unpack.mojo `metric_f32_vector`: any numeric dtype cast to float32, the
    vector rule, empty refused, finiteness scanned by the schema; audit-p3-f1b: the lane refused float64 in the LIST
    loader's words and refused a column); then negative entries refused here in the door's order."""
    var n = q[unsafe_offset=FI_N]
    if q[unsafe_offset=FI_TRUE_COLS] > 1:
        raise Error("ValueError: mojolearn metrics: P must be 1-D, got shape (" + String(n) + ", " + String(q[unsafe_offset=FI_TRUE_COLS]) + ")")
    if n == 0:
        raise Error("ValueError: mojolearn metrics: P is empty")
    if q[unsafe_offset=FI_PRED_COLS] > 1:
        raise Error("ValueError: mojolearn metrics: Q must be 1-D, got shape (" + String(n) + ", " + String(q[unsafe_offset=FI_PRED_COLS]) + ")")
    var pa = a[unsafe_offset=FA_TRUE]
    var qa = a[unsafe_offset=FA_PRED]
    if _has_negative(pa, n):
        raise Error("ValueError: mojolearn kl_divergence: P has a negative entry; pass probabilities that "
                    + "are all >= 0")
    if _has_negative(qa, n):
        raise Error("ValueError: mojolearn kl_divergence: Q has a negative entry; pass probabilities that "
                    + "are all >= 0")
    var entry = _table(a)
    # THE KEPT INPUTS (`_cluster_pair_kept`): P and Q (the caller's float32, or the scope's kept conversion of them)
    # kept in the caller-held scope, read by the table's device-input form (MS_KL, the same kernel)
    var route = fn_route(a, q)
    var kept = MetricKeptInputs()
    var keeping = fn_kept_open(route)
    fn_kept_buffer(route, keeping, pa, n, kept)
    fn_kept_buffer(route, keeping, qa, n, kept)
    var value: Float64
    if kept.active():
        var values = List[Float64]()
        var addrs: List[Int] = [pa, qa]
        var ints: List[Int] = [n]
        _ = cluster_slots_run(entry, MS_KL, kept, addrs, ints, List[Float64](), List[Int](), values)
        _ = len(kept.slots)
        value = values[0]
    else:
        value = cluster_scalar_run(entry, CLUSTER_OP_KL_DIVERGENCE, pa, qa, n, 0, 0)
    fn_scalar(a, FA_OUT0, value)
    return 0


# ---- silhouette_score / silhouette_samples (bindings/mcls_cluster_door.mojo:292-396, 813-822)


def _silhouette(a: FnWords, q: FnWords, samples: Bool) raises -> Int:
    """X (n x m float32: the schema casts float64 and scans finiteness in the door's words), labels (int32 labels,
    `mc_i32_1d`), metric and its aux word (FI_CHOICE, FI_SIL_AUX), the sample and the distances already taken
    (metrics/silhouette_forms.mojo), chunksize (FI_K; None packs 40000). silhouette_samples answers the rows'
    float32 coefficients (FA_OUT1, an array of n: the call's dst or its RESULT), silhouette_score their mean
    (FA_OUT0)."""
    var caller = String("silhouette_samples") if samples else String("silhouette_score")
    var rows = q[unsafe_offset=FI_N]
    var cols = q[unsafe_offset=FI_COLS]
    var held = List[Int32]()
    var mapped = List[Int32]()
    var k: Int
    var lent_codes = -1
    var cols_l = fn_label_cols(q[unsafe_offset=FI_PRED_COLS], q[unsafe_offset=FI_PRED_DTYPE])
    if a[unsafe_offset=FA_PRED] < 0:
        # labels lent on the device (lane w911): the same order rule there (metrics/metrics_fn_lent.mojo `fn_lab_of`)
        fn_i32_shape(rows, cols_l, "labels")
        var side = fn_lab_of(a, q, FA_PRED, rows, "labels")
        if q[unsafe_offset=FI_PRED_DTYPE] == MEMBER_I64:
            _ = fn_i32_table(side, "labels")
        k = side.classes.count()
        lent_codes = side.slot
        mapped = List[Int32](length=1, fill=Int32(0))  # its address names the slot to the run: never read
    else:
        var lab = fn_i32_labels(a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], rows, cols_l, "labels", held)
        # `_labels.encode_labels(lab)`: the signed encoder over the int32 labels (only k is read)
        var store = List[Int32](unsafe_uninit_length=max(rows, 1))
        mapped = List[Int32](unsafe_uninit_length=max(rows, 1))
        k = score_encode_signed(lab, 4, rows, Int(store.unsafe_ptr()), Int(mapped.unsafe_ptr()))
        _ = len(store)  # written through its address above
    if k < 0:
        raise Error("RuntimeError: prepare_targets refused integer labels")
    var chunk = q[unsafe_offset=FI_K]
    if chunk < 1:
        raise Error("ValueError: mojolearn " + caller + ": chunksize must be at least 1, got " + String(chunk))
    var scores = List[Float32]()
    var sa = a[unsafe_offset=FA_OUT1]
    # silhouette_samples of a call lent an array on the device and given no dst (address 0: core/function_call.mojo
    # `_answered_there`): the coefficients stay there, a device field of the RESULT minted below (lane w911)
    var stays = samples and sa == 0
    var answers = LentAnswers(stays)
    var own = MetricLent()
    var there = 0
    if stays:
        there = answers.alloc(4 * rows)
        sa = own.slots.word(there, rows, True)
    elif sa == 0:
        scores = List[Float32](length=max(rows, 1), fill=Float32(0.0))
        sa = Int(scores.unsafe_ptr())
    var entry = _table(a)
    # THE KEPT INPUTS (`_cluster_pair_kept`): X (the caller's float32, or the scope's kept conversion) and the labels'
    # signed codes (a fixed function of the caller's label words, kept under that buffer) in the caller-held scope,
    # read by the table's device-input form (MS_SILHOUETTE, the same kernel); else the host-input operation
    var route = fn_route(a, q)
    var kept = MetricKeptInputs()
    var codes_at = Int(mapped.unsafe_ptr())
    var keeping = fn_kept_open(route)
    var metric = q[unsafe_offset=FI_CHOICE]
    var aux = q[unsafe_offset=FI_SIL_AUX]
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_TRUE], rows * cols, kept)
    if lent_codes >= 0:
        kept.add(codes_at, lent_codes, List[Int32]())
    elif keeping:
        kept.add(codes_at, fn_kept_signed(route, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], codes_at, rows), List[Int32]())
    var mean: Float64
    if kept.active():
        var values = List[Float64]()
        var addrs: List[Int] = [a[unsafe_offset=FA_TRUE], codes_at]
        var ints: List[Int] = [rows, cols, k, chunk, 0, metric, aux]
        var outs: List[Int] = [sa]
        _ = cluster_slots_run(entry, MS_SILHOUETTE, kept, addrs, ints, List[Float64](), outs, values)
        _ = len(kept.slots)
        mean = values[0]
    else:
        mean = cluster_silhouette_run(entry, a[unsafe_offset=FA_TRUE], codes_at, rows, cols, k, chunk, metric, aux, sa)
    _ = len(mapped)  # read through its address above
    _ = len(scores)
    _ = len(held)
    _ = own^  # the answer's slot, written by the run above
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if stays:
            device_answer_end(sequence_ctx(), there, rows, MEMBER_F32)
            var shape: List[Int] = [rows]
            var res = FnOut()
            res.fields.append(answers.field(0, String("samples"), MEMBER_F32, shape))
            if _column_warned(q) != 0:
                res.notice(MEMBER_NOTICE_CATEGORY_DATA_CONVERSION, String(MEMBER_NOTICE_COLUMN_Y_TEXT))
            return res.mint()
    if not samples:
        fn_scalar(a, FA_OUT0, mean)
        return _column_warned(q)
    if _column_warned(q) != 0:
        # (the call's own array, `samples`, joins this RESULT: core/function_call.mojo, THE ENTRY MINTED ITS RESULT)
        var res = FnOut()
        res.notice(MEMBER_NOTICE_CATEGORY_DATA_CONVERSION, String(MEMBER_NOTICE_COLUMN_Y_TEXT))
        return res.mint()
    return 0


@always_inline
def _column_warned(q: FnWords) -> Int:
    """The result word of a clustering scored against X: 1 where `labels` is an (n, 1) column, which scikit-learn's
    `check_X_y` ravels with a DataConversionWarning (the schema's notice of bit 0). A compare."""
    return 1 if q[unsafe_offset=FI_PRED_RANK] == 2 and q[unsafe_offset=FI_PRED_DTYPE] != MEMBER_LABELS_TEXT else 0


# ---- trustworthiness (bindings/mcls_cluster_door.mojo:399-477)


def _trust_x_finite(x: Int, count: Int) raises:
    """X's finite test, where it lies: one pass of the host's cores, or one launch over a slot. Made here and not by the
    schema, which reads no metric: X may hold missing values under 'nan_euclidean' (audit w1050a). Once per call."""
    var finite = (lent_slot_marks(x, count) & (LENT_NAN | LENT_INFINITE)) == 0 if x < 0 else (
        host_all_finite_f32_strided(x, 4 * count, 4, 1, count))
    if not finite:
        raise Error("ValueError: mojolearn trustworthiness: X contains NaN or infinity; remove or replace the "
                    + "non-finite values first")


def _trustworthiness_given(a: FnWords, q: FnWords, entry: EntryRef, code: Int, batch: Int) raises -> Float64:
    """trustworthiness by a metric other than the euclidean distance (lane w1050; `code` its PD_* code): the ranks are
    counted in the n x n distances of X's rows, pairwise_distances' own run of the column (spatial/seam_pairwise.mojo),
    or, 'precomputed', in X itself. On a GPU library the distances stay on the device, in a slot this call owns, and the
    rank kernel reads them there. That run tests X as pairwise_distances does (a NaN is a missing value under
    'nan_euclidean'), and a pair without a distance ranks last (core/trust_cells.mojo). Once per call."""
    var n = q[unsafe_offset=FI_N]
    var m = q[unsafe_offset=FI_COLS]
    var d = q[unsafe_offset=FI_D]
    var k = q[unsafe_offset=FI_K]
    var x = a[unsafe_offset=FA_TRUE]
    var embedded = a[unsafe_offset=FA_PRED]
    if 2 * k >= n:  # (scikit-learn's own first test, before a distance is formed)
        raise Error("ValueError: n_neighbors (" + String(k) + ") should be less than n_samples / 2 ("
                    + String(Float64(n) / 2.0) + ")")
    if code == PD_PRECOMPUTED:
        _trust_x_finite(x, n * m)
        if m != n:
            raise Error("ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(n) + ", "
                        + String(m) + ") for " + String(n) + " indexed.")
        if _has_negative(x, n * n):
            raise Error("ValueError: Negative values in data passed to `pairwise_distances`. Precomputed distance  "
                        + "need to have non-negative values.")
    var ask = PairwiseAsk()
    ask.code = code
    ask.missing = 1
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if code == PD_PRECOMPUTED:
            return cluster_trustworthiness_run(entry, x, embedded, n, n, d, k, batch, True)
        var words = List[Float32](length=n * n, fill=Float32(0.0))
        var at = Int(words.unsafe_ptr())
        seam_pairwise_rows(x, n, m, 0, n, ask, at)
        var value = cluster_trustworthiness_run(entry, at, embedded, n, n, d, k, batch, True)
        _ = len(words)  # read through its address above
        return value
    else:
        var route = fn_route(a, q)
        var kept = MetricKeptInputs()
        var own = MetricLent()
        var distances = x
        if code != PD_PRECOMPUTED:
            distances = own.codes(n * n)
            seam_pairwise_rows(x, n, m, 0, n, ask, distances)
        fn_kept_buffer(route, False, distances, n * n, kept)  # (a slot's word; a host matrix is uploaded by the run)
        fn_kept_buffer(route, False, embedded, n * d, kept)
        var values = List[Float64]()
        var addrs: List[Int] = [distances, embedded]
        var ints: List[Int] = [n, n, d, k, batch, 0, 1]
        _ = cluster_slots_run(entry, MS_TRUST, kept, addrs, ints, List[Float64](), List[Int](), values)
        _ = len(kept.slots)
        _ = own^  # the distances' slot, read by the run above
        return values[0]


def _trustworthiness(a: FnWords, q: FnWords) raises -> Int:
    """X (n x m) and X_embedded (n x d) float32 (cast by the schema, which scans X_embedded), metric (FI_CHOICE: 0
    the euclidean distance, else core/pairwise_ask.mojo PAIRWISE_METRIC_BASE + the PD_* code), n_neighbors (FI_K,
    `int()`), batch_size (FI_BATCH)."""
    var batch = q[unsafe_offset=FI_BATCH]
    if batch < 1:
        raise Error("ValueError: mojolearn trustworthiness: batch_size must be at least 1, got " + String(batch))
    var entry = _table(a)
    if q[unsafe_offset=FI_CHOICE] != 0:
        fn_scalar(a, FA_OUT0, _trustworthiness_given(a, q, entry, q[unsafe_offset=FI_CHOICE] - PAIRWISE_METRIC_BASE, batch))
        return 0
    _trust_x_finite(a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_N] * q[unsafe_offset=FI_COLS])
    # THE KEPT INPUTS (`_cluster_pair_kept`): X kept in the caller-held scope, read in place by the table's
    # device-input form (MS_TRUST: the same rank sum and closed form); X_embedded stays the host words the embedded
    # k-NN uploads, as in the host-input operation
    var route = fn_route(a, q)
    var kept = MetricKeptInputs()
    # (X_embedded lent at X's own address would be found as X's slot: then nothing is kept). Either lent on the device (lane
    # w911) is read from its own slot: the embedded k-NN then queries the slot's rows
    fn_kept_buffer(route, a[unsafe_offset=FA_PRED] != a[unsafe_offset=FA_TRUE] and fn_kept_open(route), a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_N] * q[unsafe_offset=FI_COLS], kept)
    fn_kept_buffer(route, False, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_N] * q[unsafe_offset=FI_D], kept)
    var value: Float64
    if kept.active():
        var values = List[Float64]()
        var addrs: List[Int] = [a[unsafe_offset=FA_TRUE], a[unsafe_offset=FA_PRED]]
        var ints: List[Int] = [q[unsafe_offset=FI_N], q[unsafe_offset=FI_COLS], q[unsafe_offset=FI_D], q[unsafe_offset=FI_K], batch, 0, 0]
        _ = cluster_slots_run(entry, MS_TRUST, kept, addrs, ints, List[Float64](), List[Int](), values)
        _ = len(kept.slots)
        value = values[0]
    else:
        value = cluster_trustworthiness_run(entry, a[unsafe_offset=FA_TRUE], a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_N], q[unsafe_offset=FI_COLS], q[unsafe_offset=FI_D], q[unsafe_offset=FI_K],
                                            batch)
    fn_scalar(a, FA_OUT0, value)
    return 0


# ---- the clustering comparisons (bindings/metrics_exp_cluster_door.mojo)


def _refuse_columns(rows: Int, rank: Int, cols: Int, dtype: Int, name: String) raises:
    """A clustering given as a matrix, one of one column too, in the words of scikit-learn's `check_clusterings`. A TEXT
    array is one-dimensional."""
    if fn_label_cols(cols, dtype) > 1 or (rank == 2 and dtype != MEMBER_LABELS_TEXT):
        raise Error("ValueError: " + name + " must be 1D: shape is (" + String(rows) + ", " + String(cols) + ")")


def _clusterings(a: FnWords, q: FnWords, caller: String, mut ca: FnLab, mut cb: FnLab) raises:
    """`_clusterings` (metrics_exp_cluster_door.mojo:102-114), in its order: both refusals of a matrix, then each
    clustering's classes and codes (`mx_encode`: integer or TEXT labels), then the lengths in its words
    (audit-p3-f1b: labels_pred has its own row count in FI_PRED_ROWS; the lane refused each side's multilabel shape
    just before encoding it and left the lengths to the call surface's other words)."""
    _refuse_columns(q[unsafe_offset=FI_N], q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_COLS],
                    q[unsafe_offset=FI_TRUE_DTYPE], "labels_true")
    _refuse_columns(q[unsafe_offset=FI_PRED_ROWS], q[unsafe_offset=FI_PRED_RANK], q[unsafe_offset=FI_PRED_COLS],
                    q[unsafe_offset=FI_PRED_DTYPE], "labels_pred")
    ca = fn_lab_of(a, q, FA_TRUE, q[unsafe_offset=FI_N], "labels_true")
    cb = fn_lab_of(a, q, FA_PRED, q[unsafe_offset=FI_PRED_ROWS], "labels_pred")
    if ca.n != cb.n:
        raise Error("ValueError: mojolearn " + caller + ": labels_true and labels_pred must have the same length")


def _empty_lab() -> FnLab:
    return FnLab(FnClasses(False), List[Int32](), 0)


def _cluster_run(a: FnWords, q: FnWords, program: Int, ca: FnLab, cb: FnLab, has_eps: Bool, eps: Float64,
                 method: Int, value: Int, array: Int) raises:
    """`_cluster_run`: the program (`cluster_request_run`) over the two code vectors."""
    var kept = MetricKeptInputs()
    var route = _codes_route(a, q, ca, cb, kept)
    cluster_request_run(route, program, Int(ca.codes.unsafe_ptr()), Int(cb.codes.unsafe_ptr()),
                        q[unsafe_offset=FI_N], ca.classes.count(), cb.classes.count(), has_eps, eps, method, List[Int](),
                        value, array)
    _ = len(kept.slots)  # the run reads it through the route above
    _ = len(ca.codes)  # read through its address above
    _ = len(cb.codes)


def _codes_route(a: FnWords, q: FnWords, ca: FnLab, cb: FnLab, mut kept: MetricKeptInputs) raises -> MetricRoute:
    """The route a run over the two clusterings' codes takes: it reads `kept`, which the caller holds until the run is done."""
    # THE KEPT INPUTS (metrics/metrics_fn_kept.mojo, 2026-12-17): each clustering's codes over its own classes (the
    # program's inputs as they are) kept under the caller's label buffer in the caller-held scope; the run finds
    # them by their addresses (core/arena_prog_run.mojo MetricKeptInputs). Outside a scope the one test
    var route = fn_route(a, q)
    if ca.slot >= 0 or cb.slot >= 0 or fn_kept_open(route):  # (a side lent on the device, lane w911, or a scope)
        var sa = fn_kept_lab(route, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], ca)
        var sb = fn_kept_lab(route, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], cb)
        kept.add(Int(ca.codes.unsafe_ptr()), sa, List[Int32]())
        kept.add(Int(cb.codes.unsafe_ptr()), sb, List[Int32]())
    return route.with_kept(kept)


def _listed_csr(a: FnWords, q: FnWords, ca: FnLab, cb: FnLab, mut res: FnOut) raises:
    """contingency_matrix(sparse=True) of many classes (`pairs_listed`): the four fields `dense_csr_result` appends, from
    the pairs of classes that hold a row, without the matrix of the others. Once per call: one pass over the pairs."""
    var ka = ca.classes.count()
    var kb = cb.classes.count()
    var kept = MetricKeptInputs()
    var pairs = cluster_pairs_run(_codes_route(a, q, ca, cb, kept), Int(ca.codes.unsafe_ptr()), Int(cb.codes.unsafe_ptr()),
                                  q[unsafe_offset=FI_N], ka, kb)
    _ = len(kept.slots)  # the run reads it through the route above
    _ = len(ca.codes)  # read through its address above
    _ = len(cb.codes)
    var count = len(pairs.counts)
    var data = res.vector("matrix.data", MEMBER_I64, count)
    member_convert(Int(pairs.counts.unsafe_ptr()), MEMBER_I32, count, data, MEMBER_I64, 1, count, False)
    var indices = res.vector("matrix.indices", MEMBER_I64, count)
    member_convert(Int(pairs.cols.unsafe_ptr()), MEMBER_I32, count, indices, MEMBER_I64, 1, count, False)
    var starts = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=res.vector("matrix.indptr", MEMBER_I64, ka + 1))
    var row = 0
    for e in range(count):  # the pairs, by row
        while row <= Int(pairs.rows[e]):  # (each row starts once)
            starts.unsafe_store(row, Int64(e))
            row += 1
    while row <= ka:  # small-loop(the end, and rows after the last pair)
        starts.unsafe_store(row, Int64(count))
        row += 1
    _ = len(pairs.counts)  # read through its address above
    _ = len(pairs.cols)
    var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=res.vector("matrix.shape", MEMBER_I64, 2))
    shape.unsafe_store(0, Int64(ka))
    shape.unsafe_store(1, Int64(kb))


def _contingency(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """eps: None or a number (FF_PARAM, FF_PARAM2 1.0 when given), sparse (FI_FORM, truthy), dtype (its name lent
    as TEXT at FA_POS_TEXT: 'int64' keeps the counts, 'int32' / 'float64' / 'float32' cast them, any other name
    is refused, `contingency_dtype_code`). The ka x kb "matrix" of the minted RESULT: binary64 with
    eps, else the requested dtype; with sparse its nonzero counts as a CSR matrix ("matrix.data" .. "matrix.shape")."""
    var has_eps = f[unsafe_offset=FF_PARAM2] != 0.0
    var sparse = q[unsafe_offset=FI_FORM] != 0
    if has_eps and sparse:
        raise Error("ValueError: Cannot set 'eps' when sparse=True")
    var ca = _empty_lab()
    var cb = _empty_lab()
    _clusterings(a, q, "contingency_matrix", ca, cb)
    var ka = ca.classes.count()
    var kb = cb.classes.count()
    var cells = ka * kb
    var code = -1
    if a[unsafe_offset=FA_POS_TEXT] != 0:
        # the lent dtype name: its byte count in FI_POS_LENGTH (the lent bytes carry no NUL); copied NUL-ended
        var name = FnClasses(True)
        name.append_text(a[unsafe_offset=FA_POS_TEXT], q[unsafe_offset=FI_POS_LENGTH])
        code = contingency_dtype_code(name.item_text(0, False))
        if code < -1:
            raise Error("TypeError: contingency_matrix: dtype must be 'int64', 'int32', 'float64' or 'float32', got "
                + name.item_text(0, True))
    var res = FnOut()
    if (has_eps or code < 0) and not sparse:
        # the counts (int64), or counts + eps (float64), written in place by the program (the door's own array)
        var dst = res.matrix("matrix", MEMBER_F64 if has_eps else MEMBER_I64, ka, kb)
        _cluster_run(a, q, CLU_CONTINGENCY, ca, cb, has_eps, f[unsafe_offset=FF_PARAM], 0, 0, dst)
        return res.mint()
    var listed = sparse and pairs_listed(q[unsafe_offset=FI_N], ka, kb)
    var counts = List[Int64](length=1 if listed else max(cells, 1), fill=Int64(0))
    if listed:
        _listed_csr(a, q, ca, cb, res)
    else:
        _cluster_run(a, q, CLU_CONTINGENCY, ca, cb, has_eps, f[unsafe_offset=FF_PARAM], 0, 0, Int(counts.unsafe_ptr()))
        if sparse:
            dense_csr_result(res.fields, counts, ka, kb, "matrix.")
    if sparse:
        if code >= 0:
            csr_values_as(res.fields, MEMBER_I32 if code == 0 else (MEMBER_F64 if code == 1 else MEMBER_F32), "matrix.")
        return res.mint()
    var dtype = MEMBER_I32 if code == 0 else (MEMBER_F64 if code == 1 else MEMBER_F32)
    var dst = res.matrix("matrix", dtype, ka, kb)
    mexp_cast_i64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr())), cells,
                  dst, code)
    _ = len(counts)
    return res.mint()


def _pair_confusion(a: FnWords, q: FnWords) raises -> Int:
    """The 2 x 2 int64 "matrix"."""
    var ca = _empty_lab()
    var cb = _empty_lab()
    _clusterings(a, q, "pair_confusion_matrix", ca, cb)
    var res = FnOut()
    var dst = res.matrix("matrix", MEMBER_I64, 2, 2)
    _cluster_run(a, q, CLU_PAIR, ca, cb, False, 0.0, 0, 0, dst)
    return res.mint()


def _mutual(a: FnWords, q: FnWords, ami: Bool) raises -> Int:
    """average_method (FI_CHOICE: 0 min, 1 geometric, 2 arithmetic, 3 max; the schema refused other values in
    `_average_method`'s words before any label is read), the trivial answers, the score."""
    var caller = String("adjusted_mutual_info_score") if ami else String("normalized_mutual_info_score")
    var ca = _empty_lab()
    var cb = _empty_lab()
    _clusterings(a, q, caller, ca, cb)
    var ka = ca.classes.count()
    var kb = cb.classes.count()
    if (ka == kb and kb == 1) or (ka == kb and kb == 0):
        fn_scalar(a, FA_OUT0, 1.0)
        return 0
    if ami and (ka == 1 or kb == 1):
        fn_scalar(a, FA_OUT0, 0.0)
        return 0
    var score: Array[Float64, 1] = [0.0]
    _cluster_run(a, q, CLU_AMI if ami else CLU_NMI, ca, cb, False, 0.0, q[unsafe_offset=FI_CHOICE], Int(score.unsafe_ptr()), 0)
    fn_scalar(a, FA_OUT0, score[0])
    _ = score
    return 0


def _cluster_score(a: FnWords, q: FnWords, db: Bool) raises -> Int:
    """X (n x d float32: cast and scanned by the schema in `_cluster_inputs`' words), labels (`mx_encode`, named
    "labels": its rank rule, then its classes; audit-p3-f1b: its own row count, refused after the encoding in the
    door's words, metrics_exp_cluster_door.mojo:322-324), the label count rule, the program."""
    var n = q[unsafe_offset=FI_N]
    var d = q[unsafe_offset=FI_COLS]
    var caller = String("davies_bouldin_score") if db else String("calinski_harabasz_score")
    fn_refuse_matrix(q[unsafe_offset=FI_PRED_RANK], q[unsafe_offset=FI_PRED_COLS], q[unsafe_offset=FI_PRED_DTYPE], "labels")
    var lab = fn_lab_of(a, q, FA_PRED, q[unsafe_offset=FI_PRED_ROWS], "labels")
    if lab.n != n:
        raise Error("ValueError: mojolearn " + caller + ": X and labels have different numbers of rows")
    var k = lab.classes.count()
    if not (1 < k and k < n):
        raise Error("ValueError: Number of labels is " + String(k) + ". Valid values are 2 to n_samples - 1 (inclusive)")
    var score: Array[Float64, 1] = [0.0]
    # THE KEPT INPUTS (`_cluster_run`): X (the caller's float32, or the scope's kept conversion) and the labels' codes
    # over their own classes kept in the caller-held scope, found by the run by their addresses
    var route = fn_route(a, q)
    var kept = MetricKeptInputs()
    var keeping = fn_kept_open(route)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_TRUE], n * d, kept)
    if keeping or lab.slot >= 0:  # (labels lent on the device, lane w911: their codes' slot)
        kept.add(Int(lab.codes.unsafe_ptr()), fn_kept_lab(route, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], lab), List[Int32]())
    cluster_request_run(route.with_kept(kept), CLU_DB if db else CLU_CH, a[unsafe_offset=FA_TRUE], Int(lab.codes.unsafe_ptr()), n,
                        d, k, False, 0.0, 0, List[Int](), Int(score.unsafe_ptr()), 0)
    _ = len(kept.slots)  # the run reads it through the route above
    _ = len(lab.codes)  # read through its address above
    fn_scalar(a, FA_OUT0, score[0])
    _ = score
    return _column_warned(q)


def metrics_fn_cluster(op: Int, a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """One clustering metric (module note); answers the result word (no warnings: 0)."""
    if (op == FN_RAND or op == FN_ADJUSTED_RAND or op == FN_MUTUAL_INFO or op == FN_HOMOGENEITY
            or op == FN_COMPLETENESS or op == FN_V_MEASURE or op == FN_FOWLKES_MALLOWS or op == FN_HCV):
        return _cluster_pair(op, a, q, f)
    if op == FN_ENTROPY:
        return _entropy(a, q, f)
    if op == FN_KL_DIVERGENCE:
        return _kl(a, q)
    if op == FN_SILHOUETTE_SCORE:
        return _silhouette(a, q, False)
    if op == FN_SILHOUETTE_SAMPLES:
        return _silhouette(a, q, True)
    if op == FN_TRUSTWORTHINESS:
        return _trustworthiness(a, q)
    if op == FN_CONTINGENCY:
        return _contingency(a, q, f)
    if op == FN_PAIR_CONFUSION:
        return _pair_confusion(a, q)
    if op == FN_NMI:
        return _mutual(a, q, False)
    if op == FN_AMI:
        return _mutual(a, q, True)
    if op == FN_CALINSKI:
        return _cluster_score(a, q, False)
    if op == FN_DAVIES:
        return _cluster_score(a, q, True)
    raise Error("RuntimeError: metrics function entry: " + String(op) + " is not a clustering metric")
