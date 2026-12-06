# SPDX-License-Identifier: Apache-2.0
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
from std.memory import bitcast, unsafe_memcpy
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.entry_table import EntryRef
from core.family_cast_impl import family_min_f32
from core.labels_score_encode import score_encode_signed
from core.mcls_impl import mcls_min_i32, mcls_max_i32
from checks.numerics import portable_exp64, portable_log64
from core.metrics_cluster_table import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY,
    CLUSTER_OP_COMPLETENESS, CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS, CLUSTER_OP_ENTROPY,
    CLUSTER_OP_KL_DIVERGENCE, CLUSTER_OP_SILHOUETTE, CLUSTER_OP_TRUSTWORTHINESS,
    cluster_pair_run, cluster_hcv_run, cluster_scalar_run, cluster_load_run, cluster_value_loaded_run,
    cluster_silhouette_loaded_run, cluster_free_run,
)
from core.metrics_exp_common_run import (
    cluster_request_run, contingency_dtype_code, CLU_CONTINGENCY, CLU_PAIR, CLU_NMI, CLU_AMI, CLU_CH, CLU_DB,
    CLU_MAX_CELLS,
)
from core.metrics_exp_impl import mexp_cast_i64
from core.metrics_fn_labels import (
    FnClasses, FnLab, fn_lab, fn_i32_labels, fn_refuse_multilabel, fn_label_cols, fn_refuse_rank2,
)
from core.metrics_fn_request import (
    FnWords, FnFloats, fn_route, fn_companion, fn_scalar,
    FA_TRUE, FA_PRED, FA_OUT0, FA_OUT1, FA_OUT2, FA_POS_TEXT,
    FI_N, FI_TRUE_DTYPE, FI_PRED_DTYPE, FI_FORM, FI_COLS, FI_CHOICE, FI_POS_LENGTH, FI_K, FI_BATCH, FI_D,
    FI_TRUE_COLS, FI_PRED_COLS, FI_PRED_ROWS, FI_PRED_RANK, FI_TRUE_RANK,
    FF_PARAM, FF_PARAM2,
    FN_ADJUSTED_RAND, FN_COMPLETENESS, FN_ENTROPY, FN_FOWLKES_MALLOWS, FN_HCV, FN_HOMOGENEITY, FN_KL_DIVERGENCE,
    FN_MUTUAL_INFO, FN_RAND, FN_SILHOUETTE_SAMPLES, FN_SILHOUETTE_SCORE, FN_TRUSTWORTHINESS, FN_V_MEASURE,
    FN_AMI, FN_CALINSKI, FN_CONTINGENCY, FN_DAVIES, FN_NMI, FN_PAIR_CONFUSION,
)
from core.metrics_fn_out import FnOut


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


def _cluster_pair(op: Int, a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """`_cluster_pair`: both label vectors as int32 (`_pair_i32`), beta (v_measure's, FF_PARAM: `float(beta)`; the
    schema refused a non-number), the table's typed run. mutual_info_score's contingency= and fowlkes_mallows_score's
    sparse= are refused by the schema in the door's words (mcls_cluster_door.mojo:758-769); fowlkes_mallows_score
    with both vectors empty answers 0.0 before any conversion (:770-781)."""
    var n = q[FI_N]
    if op == FN_FOWLKES_MALLOWS and n == 0:
        fn_scalar(a, FA_OUT0, 0.0)
        return 0
    var held_t = List[Int32]()
    var held_p = List[Int32]()
    var t = fn_i32_labels(a[FA_TRUE], q[FI_TRUE_DTYPE], n, fn_label_cols(q[FI_TRUE_COLS], q[FI_TRUE_DTYPE]),
                          "labels_true", held_t)
    var p = fn_i32_labels(a[FA_PRED], q[FI_PRED_DTYPE], n, fn_label_cols(q[FI_PRED_COLS], q[FI_PRED_DTYPE]),
                          "labels_pred", held_p)
    var beta = f[FF_PARAM] if op == FN_V_MEASURE else 1.0
    var entry = _table(a)
    if op == FN_HCV:
        var hcv = cluster_hcv_run(entry, t, p, n, f[FF_PARAM])
        fn_scalar(a, FA_OUT0, hcv[0])
        fn_scalar(a, FA_OUT1, hcv[1])
        fn_scalar(a, FA_OUT2, hcv[2])
    else:
        fn_scalar(a, FA_OUT0, cluster_pair_run(entry, _pair_op(op), t, p, n, beta))
    _ = len(held_t)  # read through its address above
    _ = len(held_p)
    return 0


# ---- entropy (bindings/mcls_cluster_door.mojo:221-289)


def _entropy(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """base: None, or a number (FF_PARAM; FF_PARAM2 is 1.0 when given). The nats, then
    `log(exp(value), base)` with the pinned binary64 exp and log (checks/numerics.mojo) and their refusals."""
    var n = q[FI_N]
    var held = List[Int32]()
    var lab = fn_i32_labels(a[FA_TRUE], q[FI_TRUE_DTYPE], n, fn_label_cols(q[FI_TRUE_COLS], q[FI_TRUE_DTYPE]),
                            "clustering", held)
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=lab)
    var lo = Int(mcls_min_i32(words, n))
    var hi = Int(mcls_max_i32(words, n))
    var entry = _table(a)
    var value = 0.0
    var handle = cluster_load_run(entry, CLUSTER_OP_ENTROPY, lab, 0, n, lo, hi, 0, 0)
    if handle == 0:
        value = cluster_scalar_run(entry, CLUSTER_OP_ENTROPY, lab, 0, n, lo, hi)
    else:
        try:
            value = cluster_value_loaded_run(entry, handle)
        except error:
            cluster_free_run(entry, handle)
            raise error^
        cluster_free_run(entry, handle)
    _ = len(held)  # read through its address above
    if f[FF_PARAM2] == 0.0:
        fn_scalar(a, FA_OUT0, value)
        return 0
    var e = portable_exp64(value)
    if e == e and e - e != 0.0 and value - value == 0.0:
        raise Error("OverflowError: math range error")
    if e <= 0.0:
        raise Error("math domain error")
    var top = portable_log64(e)
    var base = f[FF_PARAM]
    if base <= 0.0:
        raise Error("math domain error")
    var bottom = portable_log64(base)
    if bottom == 0.0:
        raise Error("ZeroDivisionError: float division by zero")
    fn_scalar(a, FA_OUT0, top / bottom)
    return 0


# ---- kl_divergence (bindings/mcls_cluster_door.mojo:480-524)


def _kl(a: FnWords, q: FnWords) raises -> Int:
    """P and Q: float32 vectors or (n, 1) columns (`mc_f32_1d(x, name, True)` of an array is the exact-vector loader,
    bindings/metrics_vector_input_pyapi_unpack.mojo `metric_f32_vector`: any numeric dtype cast to float32, the
    vector rule, empty refused, finiteness scanned by the schema; audit-p3-f1b: the lane refused float64 in the LIST
    loader's words and refused a column); then negative entries refused here in the door's order."""
    var n = q[FI_N]
    if q[FI_TRUE_COLS] > 1:
        raise Error("mojolearn metrics: P must be 1-D, got shape (" + String(n) + ", " + String(q[FI_TRUE_COLS]) + ")")
    if n == 0:
        raise Error("mojolearn metrics: P is empty")
    if q[FI_PRED_COLS] > 1:
        raise Error("mojolearn metrics: Q must be 1-D, got shape (" + String(n) + ", " + String(q[FI_PRED_COLS]) + ")")
    var pa = a[FA_TRUE]
    var qa = a[FA_PRED]
    if Float64(family_min_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=pa), n)) < 0:
        raise Error("mojolearn kl_divergence: P has a negative entry; refused here (metrics/README.md "
                    + "HAND-OFF ask 3) rather than letting log of a negative reach the fold")
    if Float64(family_min_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=qa), n)) < 0:
        raise Error("mojolearn kl_divergence: Q has a negative entry; refused here (metrics/README.md "
                    + "HAND-OFF ask 3) rather than letting log of a negative reach the fold")
    var entry = _table(a)
    var handle = cluster_load_run(entry, CLUSTER_OP_KL_DIVERGENCE, pa, qa, n, 0, 0, 0, 0)
    var value = 0.0
    try:
        value = cluster_value_loaded_run(entry, handle)
    except error:
        cluster_free_run(entry, handle)
        raise error^
    cluster_free_run(entry, handle)
    fn_scalar(a, FA_OUT0, value)
    return 0


# ---- silhouette_score / silhouette_samples (bindings/mcls_cluster_door.mojo:292-396, 813-822)


def _silhouette(a: FnWords, q: FnWords, samples: Bool) raises -> Int:
    """X (n x m float32: the schema casts float64 and scans finiteness in the door's words), labels (int32 labels,
    `mc_i32_1d`), metric (the schema's spelling: 'euclidean' / 'l2', folded), sample_size / random_state (the
    schema refuses anything but None), chunksize (FI_K; None packs 40000). silhouette_samples answers the rows'
    float32 coefficients (FA_OUT1, an array of n: the call's dst or its RESULT), silhouette_score their mean
    (FA_OUT0)."""
    var caller = String("silhouette_samples") if samples else String("silhouette_score")
    var rows = q[FI_N]
    var cols = q[FI_COLS]
    var held = List[Int32]()
    var lab = fn_i32_labels(a[FA_PRED], q[FI_PRED_DTYPE], rows, fn_label_cols(q[FI_PRED_COLS], q[FI_PRED_DTYPE]),
                            "labels", held)
    # `_labels.encode_labels(lab)`: the signed encoder over the int32 labels (only k is read)
    var store = List[Int32](unsafe_uninit_length=max(rows, 1))
    var mapped = List[Int32](unsafe_uninit_length=max(rows, 1))
    var k = score_encode_signed(lab, 4, rows, Int(store.unsafe_ptr()), Int(mapped.unsafe_ptr()))
    _ = len(store)  # written through its address above
    if k < 0:
        raise Error("RuntimeError: prepare_targets refused integer labels")
    var chunk = q[FI_K]
    if chunk < 1:
        raise Error("mojolearn " + caller + ": chunksize must be at least 1, got " + String(chunk))
    var scores = List[Float32]()
    var sa = a[FA_OUT1]
    if sa == 0:
        scores = List[Float32](length=max(rows, 1), fill=Float32(0.0))
        sa = Int(scores.unsafe_ptr())
    var entry = _table(a)
    var handle = cluster_load_run(entry, CLUSTER_OP_SILHOUETTE, a[FA_TRUE], Int(mapped.unsafe_ptr()), rows, cols, k,
                                  chunk, 0)
    var mean = 0.0
    try:
        mean = cluster_silhouette_loaded_run(entry, handle, sa)
    except error:
        cluster_free_run(entry, handle)
        raise error^
    cluster_free_run(entry, handle)
    _ = len(mapped)  # read through its address above
    _ = len(scores)
    _ = len(held)
    if not samples:
        fn_scalar(a, FA_OUT0, mean)
    return 0


# ---- trustworthiness (bindings/mcls_cluster_door.mojo:399-477)


def _trustworthiness(a: FnWords, q: FnWords) raises -> Int:
    """X (n x m) and X_embedded (n x d) float32 (cast and scanned by the schema in the door's words), metric (the
    schema's spelling 'euclidean', folded), n_neighbors (FI_K, `int()`), batch_size (FI_BATCH)."""
    var batch = q[FI_BATCH]
    if batch < 1:
        raise Error("mojolearn trustworthiness: batch_size must be at least 1, got " + String(batch))
    var entry = _table(a)
    var handle = cluster_load_run(entry, CLUSTER_OP_TRUSTWORTHINESS, a[FA_TRUE], a[FA_PRED], q[FI_N], q[FI_COLS],
                                  q[FI_D], q[FI_K], batch)
    var value = 0.0
    try:
        value = cluster_value_loaded_run(entry, handle)
    except error:
        cluster_free_run(entry, handle)
        raise error^
    cluster_free_run(entry, handle)
    fn_scalar(a, FA_OUT0, value)
    return 0


# ---- the clustering comparisons (bindings/metrics_exp_cluster_door.mojo)


def _clusterings(a: FnWords, q: FnWords, caller: String, mut ca: FnLab, mut cb: FnLab) raises:
    """`_clusterings` (metrics_exp_cluster_door.mojo:102-114), in its order: both multilabel refusals, then each
    clustering's rank rule, classes and codes (`mx_encode`: integer or TEXT labels), then the lengths in its words
    (audit-p3-f1b: labels_pred has its own row count in FI_PRED_ROWS; the lane refused each side's multilabel shape
    just before encoding it and left the lengths to the call surface's other words)."""
    fn_refuse_multilabel(fn_label_cols(q[FI_TRUE_COLS], q[FI_TRUE_DTYPE]), "labels_true", caller)
    fn_refuse_multilabel(fn_label_cols(q[FI_PRED_COLS], q[FI_PRED_DTYPE]), "labels_pred", caller)
    fn_refuse_rank2(q[FI_TRUE_RANK], q[FI_TRUE_DTYPE], "labels_true")
    ca = fn_lab(a[FA_TRUE], q[FI_TRUE_DTYPE], q[FI_N], "labels_true")
    fn_refuse_rank2(q[FI_PRED_RANK], q[FI_PRED_DTYPE], "labels_pred")
    cb = fn_lab(a[FA_PRED], q[FI_PRED_DTYPE], q[FI_PRED_ROWS], "labels_pred")
    if ca.n != cb.n:
        raise Error("mojolearn " + caller + ": labels_true and labels_pred must have the same length")


def _empty_lab() -> FnLab:
    return FnLab(FnClasses(False), List[Int32](), 0)


def _cluster_run(a: FnWords, q: FnWords, program: Int, ca: FnLab, cb: FnLab, has_eps: Bool, eps: Float64,
                 method: Int, value: Int, array: Int) raises:
    """`_cluster_run`: the cell cap first, then the program (`cluster_request_run`) over the two code vectors."""
    var ka = ca.classes.count()
    var kb = cb.classes.count()
    if ka * kb > CLU_MAX_CELLS:
        raise Error("mojolearn metrics: the contingency matrix exceeds 2^24 cells")
    cluster_request_run(fn_route(a, q), program, Int(ca.codes.unsafe_ptr()), Int(cb.codes.unsafe_ptr()), q[FI_N], ka,
                        kb, has_eps, eps, method, List[Int](), value, array)
    _ = len(ca.codes)  # read through its address above
    _ = len(cb.codes)


def _contingency(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """eps: None or a number (FF_PARAM, FF_PARAM2 1.0 when given), sparse (FI_FORM, truthy), dtype (its name lent
    as TEXT at FA_POS_TEXT: 'int64' keeps the counts, 'int32' / 'float64' / 'float32' cast them, any other name
    keeps the int64 counts, as `contingency_dtype_code`). The ka x kb "matrix" of the minted RESULT: binary64 with
    eps, else the requested dtype."""
    var has_eps = f[FF_PARAM2] != 0.0
    var sparse = q[FI_FORM] != 0
    if has_eps and sparse:
        raise Error("Cannot set 'eps' when sparse=True")
    if sparse:
        raise Error("NotImplementedError: mojolearn contingency_matrix: sparse=True is NOT IMPLEMENTED; this "
                    + "package has no sparse matrix type (metrics/NOT_IMPLEMENTED.tsv)")
    var ca = _empty_lab()
    var cb = _empty_lab()
    _clusterings(a, q, "contingency_matrix", ca, cb)
    var ka = ca.classes.count()
    var kb = cb.classes.count()
    var cells = ka * kb
    if cells > CLU_MAX_CELLS:
        raise Error("mojolearn metrics: the contingency matrix exceeds 2^24 cells")
    var code = -1
    if not has_eps and a[FA_POS_TEXT] != 0:
        # the lent dtype name: its byte count in FI_POS_LENGTH (the lent bytes carry no NUL); copied NUL-ended
        var name = FnClasses(True)
        name.append_text(a[FA_POS_TEXT], q[FI_POS_LENGTH])
        code = contingency_dtype_code(name.item_text(0, False))
    var out = FnOut()
    if has_eps or code < 0:
        # the counts (int64), or counts + eps (float64), written in place by the program (the door's own array)
        var dst = out.matrix("matrix", MEMBER_F64 if has_eps else MEMBER_I64, ka, kb)
        _cluster_run(a, q, CLU_CONTINGENCY, ca, cb, has_eps, f[FF_PARAM], 0, 0, dst)
        return out.mint()
    var counts = List[Int64](length=max(cells, 1), fill=Int64(0))
    _cluster_run(a, q, CLU_CONTINGENCY, ca, cb, has_eps, f[FF_PARAM], 0, 0, Int(counts.unsafe_ptr()))
    var dtype = MEMBER_I32 if code == 0 else (MEMBER_F64 if code == 1 else MEMBER_F32)
    var dst = out.matrix("matrix", dtype, ka, kb)
    mexp_cast_i64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr())), cells,
                  dst, code)
    _ = len(counts)
    return out.mint()


def _pair_confusion(a: FnWords, q: FnWords) raises -> Int:
    """The 2 x 2 int64 "matrix"."""
    var ca = _empty_lab()
    var cb = _empty_lab()
    _clusterings(a, q, "pair_confusion_matrix", ca, cb)
    var out = FnOut()
    var dst = out.matrix("matrix", MEMBER_I64, 2, 2)
    _cluster_run(a, q, CLU_PAIR, ca, cb, False, 0.0, 0, 0, dst)
    return out.mint()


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
    _cluster_run(a, q, CLU_AMI if ami else CLU_NMI, ca, cb, False, 0.0, q[FI_CHOICE], Int(score.unsafe_ptr()), 0)
    fn_scalar(a, FA_OUT0, score[0])
    _ = score
    return 0


def _cluster_score(a: FnWords, q: FnWords, db: Bool) raises -> Int:
    """X (n x d float32: cast and scanned by the schema in `_cluster_inputs`' words), labels (`mx_encode`, named
    "labels": its rank rule, then its classes; audit-p3-f1b: its own row count, refused after the encoding in the
    door's words, metrics_exp_cluster_door.mojo:322-324), the label count rule, the program."""
    var n = q[FI_N]
    var d = q[FI_COLS]
    var caller = String("davies_bouldin_score") if db else String("calinski_harabasz_score")
    fn_refuse_rank2(q[FI_PRED_RANK], q[FI_PRED_DTYPE], "labels")
    var lab = fn_lab(a[FA_PRED], q[FI_PRED_DTYPE], q[FI_PRED_ROWS], "labels")
    if lab.n != n:
        raise Error("mojolearn " + caller + ": X and labels have different numbers of rows")
    var k = lab.classes.count()
    if not (1 < k and k < n):
        raise Error("Number of labels is " + String(k) + ". Valid values are 2 to n_samples - 1 (inclusive)")
    var score: Array[Float64, 1] = [0.0]
    cluster_request_run(fn_route(a, q), CLU_DB if db else CLU_CH, a[FA_TRUE], Int(lab.codes.unsafe_ptr()), n, d, k,
                        False, 0.0, 0, List[Int](), Int(score.unsafe_ptr()), 0)
    _ = len(lab.codes)  # read through its address above
    fn_scalar(a, FA_OUT0, score[0])
    _ = score
    return 0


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
