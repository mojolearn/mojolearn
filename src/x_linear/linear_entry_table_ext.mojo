# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_linear operations table: every native entry the linear expansion
estimators' owner (bindings/x_linear_native_door.mojo) calls in `_mojolearn_x_linear`
(device) or `_mojolearn_x_linear_host` (CPU), as one `NativeDescriptorCall`
dispatching on its operation id.

This extends the Ridge/OLS table family (core/linear_entry_table.mojo) with a
separate slot per tier and vendor, so the existing V1 slots keep their names
and layouts. Publication and lookup are metadata operations with no
independent numerical work to split.

Request layouts (a: addresses, p: Int words, f: Float64 words):
  XL_OP_FLAGS          -           -> XL_HAS_* bits
  XL_OP_FIT            a [x, y, out]
                       p [algo, n, d, n_x, n_y, n_out, n_fw, n_iw, n_ip, n_fp, ip...]
                       f [fp...]                                    -> n_out
  XL_OP_FIT_FOLD       a [y, out, words (2 Int: finite, range)]
                       p [algo, base_id, base_rows, index_id, n, d, n_x, n_y, n_out, n_fw, n_iw, n_ip, n_fp, ip...]
                       f [fp...]                                    -> n_out
  XL_OP_DECISION       a [x, wb, out]        p [n, d, k, link, status]                     -> n * k
  XL_OP_DECISION_CODES a [x, wb, out]        p [n, d, k, link, strict, below, above, status] -> n
  XL_OP_DECISION_ROWS  a [x, wb, out]        p [n, d, k, link, rows_mode, status]          -> n
  XL_OP_HUBER_OUT      a [x, wb, y, flags]   p [n, d, link]         f [thr]               -> n
  XL_OP_CLASS_PREP     a [codes, sw, cw, out] p [n, k, balanced, weighted]                 -> largest count
  XL_OP_SPEARMAN       a [x, y(, sums)]      p [n]                                        -> sign
                       (sums, lane w550-a3a: six Int64 words, the exact two-word S_xy, S_xx, S_yy)
  XL_OP_BEST_ALPHA     a [scores (float64)]  p [n]                                        -> index or -1
  XL_OP_BAYES_STD      a [x, s, ev, offset, cols, out] p [n, d, dk, form] f [alpha, lambda] -> n
                       (predict(return_std=True): form 1 BayesianRidge from its factor, s = V
                       d x d, ev d: out[i] = sqrt(sum_m (V' (x_i - offset))_m^2 / (alpha ev_m +
                       lambda) + 1 / alpha); form 0 ARDRegression from s = sigma dk x dk over
                       cols (dk int32 indices, 0 for every column): sqrt(xc @ sigma @ xc + 1 / alpha))
  XL_OP_RESIDUE        a [x, wb, y, out]     p [n, d, k]                                  -> 2k
                       (lane w550-a3a, x_linear/path_sums.mojo: out[t] = sum_i r_it^2, out[k + t] = sum_i r_it
                       r_i(t+1), r_it = x_i . w_t + b_t - y_i, wb k x (d + 1) as XL_OP_DECISION's; x and y host words
                       or fold X words on a GPU column)
  XL_OP_HITS           a [x, wb, truth(, sums)] p [n, d, k, strict, below, above, status]  -> correct rows
                       (the rows whose `decision_code_row` code equals the int32 truth code; truth host words or a
                       fold X word on a GPU column; status as XL_OP_DECISION_CODES': X's deferred finite word.
                       With sums, lane w708b: truth is [codes n | float32 row weights n], and sums receives the
                       correct rows' weight and the total weight as two binary64 words, accuracy_score's own sums
                       (x_metrics/wsum.mojo); -> n)
  XL_OP_CODED_XTY      a [x, codes, out]     p [n, d, cols, shift]                        -> cols * d
                       (out[c d + j] = sum_i x_ij s_ic, s_ic = 1 where codes_i == c + shift, else -1)
  XL_OP_BLOCK_CODES    a [s, out]            p [n, k, strict, below, above]               -> n
                       (lane w708c: XL_OP_DECISION_CODES' second half over a decision block a caller holds, s n x k
                       float32 words: each row's int32 `decision_code_row`; s and out host words, or fold X words on a
                       GPU column)
  XL_OP_DEVIANCE       a [x, wb, y, w, sums] p [n, d, log link, status] f [power]         -> n
                       (x_linear/deviance.mojo: sums receives four float64 words, sum of w y, sum of w, the model's half
                       deviance and the null model's, for the predictor x . coef + intercept of the wb row; w 0 for no
                       weights; x, y and w host words, or fold X words on a GPU column; status as XL_OP_DECISION's; n >= 1)
  XL_OP_FOLD_IDS       a [codes, out]        p [n, k, folds]                              -> n
                       (lane w1090f: StratifiedKFold(folds), unshuffled, over the n int32 class codes of k classes: each
                       row's fold, an int32, by LogisticRegressionCV's own body, x_linear/logcv.mojo `lcv_fold_table`; host
                       words on the CPU column, on a GPU column codes a host address or a fold X word and out a slot's word)

RESULTS LEFT ON THE DEVICE (lane w708c), on a GPU column only: XL_OP_DECISION and XL_OP_DECISION_CODES write their n * k
or n words into the resident slot a NEGATIVE out word names (THE FOLD X WORD, core/fold_x_device.mojo), and XL_OP_FIT
with a fourth address (ALGO_RIDGE with RIDGE_LOO_PREDICT) leaves the n x T x A leave-one-out predictions in the slot
that word names, its `out` then holding the fit's other words only.
"""
from core.entry_table import entry_table_publish, entry_table_read
from glm.linear_entry_table import LinearEntryKey
from core.native_descriptor_abi import NativeDescriptorCall

comptime XLINEAR_OPS_ABI = "mojolearn.x_linear.ops.v1"
comptime XL_OP_FLAGS = 0
comptime XL_OP_FIT = 1
comptime XL_OP_FIT_FOLD = 2
comptime XL_OP_DECISION = 3
comptime XL_OP_DECISION_CODES = 4
comptime XL_OP_DECISION_ROWS = 5
comptime XL_OP_HUBER_OUT = 6
comptime XL_OP_CLASS_PREP = 7
comptime XL_OP_SPEARMAN = 8
comptime XL_OP_BEST_ALPHA = 9
comptime XL_OP_BAYES_STD = 10
# lane w550-a3a: the row sums of the cross-validated and information-criterion forms (x_linear/path_sums.mojo)
comptime XL_OP_RESIDUE = 11
comptime XL_OP_HITS = 12
comptime XL_OP_CODED_XTY = 13
comptime XL_OP_BLOCK_CODES = 14  # lane w708c: the codes of a decision block the caller holds
comptime XL_OP_DEVIANCE = 15  # a generalized linear regressor's score (x_linear/deviance.mojo)
comptime XL_OP_FOLD_IDS = 16  # lane w1090f: StratifiedKFold's fold of each row, made where the class codes lie
comptime XL_OPERATION_COUNT = 17
# The word counts of XL_OP_SPEARMAN and of lane w550-a3a's three row-sum operations: THE one definition, read by the
# admission (xl_ops_check_spans), both columns' bodies (ops_entry_host.mojo, ops_entry_device.mojo) and the typed
# calls (door_run.mojo's fixed-size request arrays: a literal of another length does not compile; linear_fn_entry.mojo).
# Lane w611a (2026-12-22): they were numbered by hand in the admission and again in each caller's list.
comptime XL_SPEARMAN_ADDRESSES = 2  # x, y
#: the optional third address (lane w550-a3a): six Int64 words of the exact sums S_xy, S_xx, S_yy
comptime XL_SPEARMAN_A_SUMS = 2
comptime XL_SPEARMAN_ADDRESSES_SUMS = XL_SPEARMAN_A_SUMS + 1
comptime XL_SPEARMAN_INTS = 1  # n
comptime XL_RESIDUE_ADDRESSES = 4  # x, wb, y, out
comptime XL_RESIDUE_INTS = 3  # n, d, k
comptime XL_HITS_ADDRESSES = 3  # x, wb, truth
#: the optional fourth address (lane w708b): four float32 words, the matched rows' weight and the total weight as two
#: binary64 words; `truth` is then 2n words, the int32 codes and the n float32 row weights
comptime XL_HITS_A_SUMS = 3
comptime XL_HITS_ADDRESSES_WEIGHTED = XL_HITS_A_SUMS + 1
comptime XL_HITS_INTS = 7  # n, d, k, strict, below, above, status
comptime XL_CODED_XTY_ADDRESSES = 3  # x, codes, out
comptime XL_CODED_XTY_INTS = 4  # n, d, cols, shift
comptime XL_BLOCK_CODES_ADDRESSES = 2  # s, out
comptime XL_BLOCK_CODES_INTS = 5  # n, k, strict, below, above
comptime XL_DEVIANCE_ADDRESSES = 5  # x, wb, y, w, sums
comptime XL_DEVIANCE_INTS = 4  # n, d, log link, status
comptime XL_DEVIANCE_FLOATS = 1  # power
comptime XL_FOLD_IDS_ADDRESSES = 2  # codes, out
comptime XL_FOLD_IDS_INTS = 3  # n, k, folds
comptime XL_FIT_ADDRESSES = 3  # x, y, out
#: XL_OP_FIT's optional fourth address (lane w708c): the fold X word of the slot that keeps the leave-one-out predictions
comptime XL_FIT_A_KEPT = 3
comptime XL_FIT_ADDRESSES_KEPT = XL_FIT_A_KEPT + 1
# XL_OP_FLAGS bits.
comptime XL_HAS_FIT_FOLD = 1
#: The image's fit and decision entries read THE FOLD X WORD
#: (core/fold_x_device.mojo, lane vdf-scope-linear2): a negative X address
#: names a device store slot of a model-selection fold's rows. Set where every
#: fit route tests the uploaded words on the device (no host finite scan).
comptime XL_HAS_SLOT_X = 2
# Fixed header words before the integer hyperparameters.
comptime XL_FIT_HEADER = 10
comptime XL_FOLD_HEADER = 13


def xl_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                       ff: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if not result:
        raise Error("x_linear ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("x_linear ops: null or invalid request span")
    var want_a = 0
    var want_p = 0
    var want_f = 0
    if operation == XL_OP_FLAGS:
        pass
    elif operation == XL_OP_FIT:
        if np < XL_FIT_HEADER:
            raise Error("x_linear ops: fit header is short")
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        want_a = XL_FIT_ADDRESSES_KEPT if na == XL_FIT_ADDRESSES_KEPT else XL_FIT_ADDRESSES
        want_p = XL_FIT_HEADER + p[unsafe_offset=8]
        want_f = p[unsafe_offset=9]
    elif operation == XL_OP_FIT_FOLD:
        if np < XL_FOLD_HEADER:
            raise Error("x_linear ops: fold fit header is short")
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        want_a = 3
        want_p = XL_FOLD_HEADER + p[unsafe_offset=11]
        want_f = p[unsafe_offset=12]
    elif operation == XL_OP_DECISION:
        want_a = 3
        want_p = 5
    elif operation == XL_OP_DECISION_CODES:
        want_a = 3
        want_p = 8
    elif operation == XL_OP_DECISION_ROWS:
        want_a = 3
        want_p = 6
    elif operation == XL_OP_HUBER_OUT:
        want_a = 4
        want_p = 3
        want_f = 1
    elif operation == XL_OP_CLASS_PREP:
        want_a = 4
        want_p = 4
    elif operation == XL_OP_SPEARMAN:
        # a third address (lane w550-a3a): six Int64 words of the exact sums S_xy, S_xx, S_yy (check_increasing's rho)
        want_a = XL_SPEARMAN_ADDRESSES_SUMS if na == XL_SPEARMAN_ADDRESSES_SUMS else XL_SPEARMAN_ADDRESSES
        want_p = XL_SPEARMAN_INTS
    elif operation == XL_OP_BEST_ALPHA:
        want_a = 1
        want_p = 1
    elif operation == XL_OP_BAYES_STD:
        want_a = 6
        want_p = 4
        want_f = 2
    elif operation == XL_OP_RESIDUE:
        want_a = XL_RESIDUE_ADDRESSES
        want_p = XL_RESIDUE_INTS
    elif operation == XL_OP_HITS:
        want_a = XL_HITS_ADDRESSES_WEIGHTED if na == XL_HITS_ADDRESSES_WEIGHTED else XL_HITS_ADDRESSES
        want_p = XL_HITS_INTS
    elif operation == XL_OP_CODED_XTY:
        want_a = XL_CODED_XTY_ADDRESSES
        want_p = XL_CODED_XTY_INTS
    elif operation == XL_OP_BLOCK_CODES:
        want_a = XL_BLOCK_CODES_ADDRESSES
        want_p = XL_BLOCK_CODES_INTS
    elif operation == XL_OP_DEVIANCE:
        want_a = XL_DEVIANCE_ADDRESSES
        want_p = XL_DEVIANCE_INTS
        want_f = XL_DEVIANCE_FLOATS
    elif operation == XL_OP_FOLD_IDS:
        want_a = XL_FOLD_IDS_ADDRESSES
        want_p = XL_FOLD_IDS_INTS
    else:
        raise Error("x_linear ops: unknown operation " + String(operation))
    if na != want_a or np != want_p or nf != want_f:
        raise Error("x_linear ops: request spans differ from operation " + String(operation))


def xl_ops_int32(pp: Int, offset: Int, count: Int) -> List[Int32]:
    """The integer hyperparameters as the kernels' Int32 words (the same
    `Int32(int)` conversion the Python door applied)."""
    var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
    var words = List[Int32](capacity=max(count, 1))
    for i in range(count):  # small-loop(the route's integer hyperparameters, not data)
        words.append(Int32(p[unsafe_offset=offset + i]))
    return words^


def xl_ops_float32(ff: Int, count: Int) -> List[Float32]:
    """The float hyperparameters as the kernels' Float32 words (the same
    `Float32(float)` rounding the Python door applied)."""
    var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
    var words = List[Float32](capacity=max(count, 1))
    for i in range(count):  # small-loop(the route's float hyperparameters, not data)
        words.append(Float32(f[unsafe_offset=i]))
    return words^


def xl_ops_publish(key: LinearEntryKey, publisher: Int, entry: NativeDescriptorCall) raises:
    var schemas: List[String] = [String(XLINEAR_OPS_ABI)]
    var operations: List[Int] = [XL_OPERATION_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesXLinearOpsIdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesXLinearOpsFastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesXLinearOpsIdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesXLinearOpsFastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesXLinearOpsIdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesXLinearOpsFastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesXLinearOpsIdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesXLinearOpsFastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("native x_linear ops: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def xl_ops_entry(key: LinearEntryKey) raises -> NativeDescriptorCall:
    var schema = String(XLINEAR_OPS_ABI)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesXLinearOpsIdenticalCPUV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesXLinearOpsFastCPUV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesXLinearOpsIdenticalMetalV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesXLinearOpsFastMetalV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesXLinearOpsIdenticalCUDAV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesXLinearOpsFastCUDAV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesXLinearOpsIdenticalHIPV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesXLinearOpsFastHIPV1"](key.mode, key.vendor, 0, schema, XL_OPERATION_COUNT)
    raise Error("native x_linear ops: unsupported execution key")
