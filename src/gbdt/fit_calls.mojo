# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed native calls of a gbdt image's entry (lane calltable-gbdt-forest-dart,
2026-11-11; ABI gbdt/fit_request.mojo, table core/gbdt_entry_table.mojo).
No Python: the caller passes plain values and keeps its buffers alive until
the call returns. The caller resolves the table once per fit (`xg_ref`; a
missing or mismatched publication refuses there with the table's error)
and every call is one indirect call through the `EntryRef` (lane
entry-table-zero-alloc); a refusal of the fit comes back in the words the
fit raised.
"""
from core.entry_table import EntryRef, entry_ref_call, entry_ref_op, entry_ref_word
from xtrees.trees_entry_table import TreesEntryKey
from gbdt.gbdt_entry_table import gbdt_table_entry
from std.memory import unsafe_memcpy
from core.fit_loop_clock import FitLoop
from core.category_map import CATEGORY_MAX_VALUES
from gbdt.fit_request import (
    GbdtFitArgs, GbdtFitOutcome, GBDT_ENTRY_ABI, XG_OP_COUNT, XG_CAPS, XG_NUMERIC_MODE, XG_FIT, XG_FIT_ROWMAJOR,
    XG_OUTCOME_SIZES, XG_OUTCOME_COPY, XG_OUTCOME_FREE, XG_MODEL_DIM, XG_CAP_ROW_MAJOR, gbdt_string_at,
    XG_PREDICT, XG_PREDICT_MULTI, XG_BINARY, XG_SIGMOID_PAIR, XG_RESIDENT_PREPARE, XG_RESIDENT_PREDICT,
    XG_CAP_RESIDENT, XG_ORDERED_FIT, XG_FEATURE_FREQ_FIT, XG_IMPORTANCES, XG_OUTCOME_WORDS, XG_CAP_SLOT_X,
    XG_CAP_FIT_SLOT_X, XG_SLOT_NAN, XG_SLOT_CATEGORY_FIT, XG_GB_OOB, XG_START_LINK, XG_RESIDENT_OOB,
    XG_WEIGHT_SUM,
)


def xg_ref(key: TreesEntryKey) raises -> EntryRef:
    """The gbdt entry of the image the key names, resolved once."""
    return EntryRef(gbdt_table_entry(key, 0, String(GBDT_ENTRY_ABI), XG_OP_COUNT),
                    entry_ref_word(key.mode, key.vendor, XG_OP_COUNT))


def _none_f() -> List[Float64]:
    return List[Float64]()


def xg_row_major(entry: EntryRef) raises -> Bool:
    """The former `gbdt_fit_row_major_available` probe (absent = False)."""
    var none = List[Int]()
    return (entry_ref_call(entry, entry_ref_op(entry, XG_CAPS), none, none, _none_f()) & XG_CAP_ROW_MAJOR) != 0


def xg_numeric_mode(entry: EntryRef) raises -> Int:
    """The image's compiled tier (the former `gbdt_numeric_mode`)."""
    var none = List[Int]()
    return entry_ref_call(entry, entry_ref_op(entry, XG_NUMERIC_MODE), none, none, _none_f())


def xg_model_dim(entry: EntryRef, text: String) raises -> Int:
    """The model's approx dimension (the former `gbdt_model_dim`)."""
    var addrs: List[Int] = [Int(text.unsafe_ptr())]
    var ints: List[Int] = [text.byte_length()]
    var floats: List[Float64] = [Float64(text.byte_length())]
    var dim = entry_ref_call(entry, entry_ref_op(entry, XG_MODEL_DIM), addrs, ints, floats)
    _ = text
    return dim


# ---- The predict operations (lane dw-trees-boost, 2026-11-21): plain words
# on this frame (no heap), one indirect call each. `text` / `text_bytes` are
# a UTF-8 span the caller keeps alive (the model text is copied once, by the
# image, as its Python entry copied it). The image releases the GIL around
# its work.


def xg_resident(entry: EntryRef) raises -> Bool:
    """Whether the image holds device-resident parsed models (the former
    `gbdt_resident_prepare` attribute probe)."""
    var none = List[Int]()
    return (entry_ref_call(entry, entry_ref_op(entry, XG_CAPS), none, none, _none_f()) & XG_CAP_RESIDENT) != 0


def xg_slot_x(entry: EntryRef) raises -> Bool:
    """Whether the image's resident predict reads THE FOLD X WORD
    (core/fold_x_device.mojo; lane vdf-scope-trees2b)."""
    var none = List[Int]()
    return (entry_ref_call(entry, entry_ref_op(entry, XG_CAPS), none, none, _none_f()) & XG_CAP_SLOT_X) != 0


def xg_caps(entry: EntryRef) raises -> Int:
    """The image's capability word (XG_CAP_*), one call (lane
    vdf-scope-trees4: the member reads it once per fold operation)."""
    var none = List[Int]()
    return entry_ref_call(entry, entry_ref_op(entry, XG_CAPS), none, none, _none_f())


def xg_slot_nan(entry: EntryRef, x_word: Int, count: Int) raises -> Int:
    """The first NaN word of the first `count` words of the fold slot the
    negative `x_word` names, or -1 (XG_SLOT_NAN; one int comes home, X never
    does). Asked only of an image that answers XG_CAP_FIT_SLOT_X."""
    var a: Array[Int, 1] = [x_word]
    var p: Array[Int, 1] = [count]
    var f: Array[Float64, 1] = [0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_SLOT_NAN), a, p, f)


def xg_weight_sum(entry: EntryRef, weights: Int, n: Int) raises -> Float64:
    """XG_WEIGHT_SUM (audit w1090da): the exact sum, rounded once, of the `n` row weights in the slot the negative word
    `weights` names. Asked only of an image that answers XG_CAP_FIT_SLOT_X."""
    var total: List[Float64] = [0.0]
    var a: Array[Int, 2] = [weights, Int(total.unsafe_ptr())]
    var p: Array[Int, 1] = [n]
    var f: Array[Float64, 1] = [0.0]
    _ = entry_ref_call(entry, entry_ref_op(entry, XG_WEIGHT_SUM), a, p, f)
    return total[0]


def xg_slot_category_fit(entry: EntryRef, x_word: Int, n_rows: Int, n_cols: Int, columns: List[Int]) raises -> List[UInt64]:
    """The category map of a cat_features fit over the ROW-MAJOR fold slot
    the negative `x_word` names (XG_SLOT_CATEGORY_FIT, lane vdf2-gbdtcat2):
    the ascending distinct feature indices `columns`; the image writes their
    dense codes over the slot and returns the stored map's words
    (gbdt/data/category_map.mojo layout, the estimator's `category_map_`).
    Only the distinct keys come home. Asked only of an image that answers
    XG_CAP_FIT_SLOT_X.

    The destination holds the largest map the fit can make (2 + 2 C header
    words and at most min(n_rows, CATEGORY_MAX_VALUES + 1) keys per column)
    UNINITIALISED: only the words the image writes are touched, so the
    untouched pages are never faulted in."""
    var n_cat = len(columns)
    var per_column = min(n_rows, CATEGORY_MAX_VALUES + 1)
    var capacity = 2 + 2 * n_cat + n_cat * per_column
    var words = List[UInt64](unsafe_uninit_length=max(capacity, 1))
    var a: Array[Int, 3] = [x_word, Int(columns.unsafe_ptr()), Int(words.unsafe_ptr())]
    var p: Array[Int, 4] = [n_rows, n_cols, n_cat, capacity]
    var f: Array[Float64, 4] = [0.0, 0.0, 0.0, 0.0]
    var wrote = entry_ref_call(entry, entry_ref_op(entry, XG_SLOT_CATEGORY_FIT), a, p, f)
    _ = columns  # the image read the indices through their address
    if wrote < 2 + 2 * n_cat or wrote > capacity:
        raise Error("gbdt fold slot category map: the image wrote " + String(wrote) + " words for "
                    + String(n_cat) + " categorical columns")
    # the stored map at its own size (the model keeps it), one copy of its words
    var stored = List[UInt64](unsafe_uninit_length=wrote)
    unsafe_memcpy(dest=stored.unsafe_ptr(), src=words.unsafe_ptr(), count=wrote)
    _ = words^
    return stored^


def xg_predict(entry: EntryRef, text: Int, text_bytes: Int, x: Int, n_rows: Int, dst: Int) raises -> Int:
    """Raw approxes of a one-dimensional model; the rows written."""
    var a: Array[Int, 3] = [text, x, dst]
    var p: Array[Int, 2] = [text_bytes, n_rows]
    var f: Array[Float64, 2] = [0.0, 0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_PREDICT), a, p, f)


def xg_gb_oob(entry: EntryRef, staged: Int, y: Int, w: Int, dst: Int, words: List[Int]) raises -> Int:
    """XG_GB_OOB (lane w520-s4a): GradientBoosting's out-of-bag curve into `dst` (stages + 1 float64); `words` the
    eight parameter words (fit_request.mojo XG_GB_OOB)."""
    var a: Array[Int, 4] = [staged, y, w, dst]
    var f = List[Float64](length=len(words), fill=0.0)
    # the span form (no Array + List overload): the inline addresses and the caller's words as they are
    var result = entry_ref_call(entry, entry_ref_op(entry, XG_GB_OOB), Int(a.unsafe_ptr()), 4, Int(words.unsafe_ptr()),
        len(words), Int(f.unsafe_ptr()), len(f))
    _ = a  # raw span addresses do not retain their owners
    _ = f
    return result


def xg_resident_oob(entry: EntryRef, handle: Int, x: Int, y: Int, w: Int, start: Int, dst: Int, words: List[Int]) raises -> Int:
    """XG_RESIDENT_OOB (audit w1072a): the curve of `xg_gb_oob` over a prepared model's own stages, on the device; `words`
    the seven parameter words behind the handle's (fit_request.mojo XG_RESIDENT_OOB)."""
    var a: Array[Int, 5] = [x, y, w, dst, start]
    var p: Array[Int, 8] = [handle, words[0], words[1], words[2], words[3], words[4], words[5], words[6]]
    var f: Array[Float64, 8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_RESIDENT_OOB), a, p, f)


def xg_predict_multi(entry: EntryRef, text: Int, text_bytes: Int, x: Int, n_rows: Int, dst: Int,
                     mode: Int, start: Int = 0) raises -> Int:
    """A multi-dimensional model in `mode`; the width written per row. `start`: the rows' own starting scores
    (fit_request.mojo XG_PREDICT_MULTI), 0 none."""
    var a: Array[Int, 4] = [text, x, dst, start]
    var p: Array[Int, 3] = [text_bytes, n_rows, mode]
    var f: Array[Float64, 3] = [0.0, 0.0, 0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_PREDICT_MULTI), a, p, f)


def xg_start_link(entry: EntryRef, proba: Int, dst: Int, n: Int, cols: Int, code: Int) raises -> Int:
    """XG_START_LINK (lane w1072): `n` rows of `cols` class probabilities to the scores a boosting starts them at, by
    link `code` (gbdt/start_link_body.mojo); the planes written at `dst`."""
    var a: Array[Int, 2] = [proba, dst]
    var p: Array[Int, 3] = [n, cols, code]
    var f: Array[Float64, 3] = [0.0, 0.0, 0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_START_LINK), a, p, f)


def xg_binary(entry: EntryRef, probabilities: Bool, raw: Int, dst: Int, n: Int) raises -> Int:
    """The adapters' binary transform of n float32 margins; the values
    written (2 n probabilities or n class codes)."""
    var a: Array[Int, 2] = [raw, dst]
    var p: Array[Int, 2] = [n, 1 if probabilities else 0]
    var f: Array[Float64, 2] = [0.0, 0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_BINARY), a, p, f)


def xg_sigmoid_pair(entry: EntryRef, raw: Int, dst: Int, n: Int) raises -> Int:
    """Float64 raw scores to the float64 pair `[1 - p, p]`; n."""
    var a: Array[Int, 2] = [raw, dst]
    var p: Array[Int, 1] = [n]
    var f: Array[Float64, 1] = [0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_SIGMOID_PAIR), a, p, f)


def xg_resident_prepare(entry: EntryRef, text: Int, text_bytes: Int) raises -> Int:
    """Parse, pack and upload the model once; the image's handle."""
    var a: Array[Int, 1] = [text]
    var p: Array[Int, 1] = [text_bytes]
    var f: Array[Float64, 1] = [0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_RESIDENT_PREPARE), a, p, f)


def xg_resident_predict(entry: EntryRef, handle: Int, x: Int, n_rows: Int, dst: Int, mode: Int,
                        row_major: Bool, start: Int = 0) raises -> Int:
    """Apply a prepared model; the width written per row. `start`: `xg_predict_multi`'s."""
    var a: Array[Int, 3] = [x, dst, start]
    var p: Array[Int, 4] = [handle, n_rows, mode, 1 if row_major else 0]
    var f: Array[Float64, 4] = [0.0, 0.0, 0.0, 0.0]
    return entry_ref_call(entry, entry_ref_op(entry, XG_RESIDENT_PREDICT), a, p, f)


def xg_importances(entry: EntryRef, text: String, x: Int, n_rows: Int, n_input: Int, row_major: Bool,
                   weights: Int, n_weights: Int, pairs: Int = 0, n_leaves: Int = 0) raises -> List[Float32]:
    """`feature_importances_` of the model `text` fitted on the `n_rows` x
    `n_input` float32 rows at `x` (C order when `row_major`; the fit's own
    block, categorical columns as its dense codes) with `n_weights` (0 or
    n_rows) float32 sample weights at `weights`: n_input float32 (lane
    mf-imp6; the image computes it on its own column). The caller keeps its
    buffers alive until this returns. `pairs` (0: not asked) takes the
    leaves' exact weights and their scale (XG_IMPORTANCES' note), with room
    for `n_leaves` leaves."""
    var dst = List[Float32](length=max(n_input, 1), fill=Float32(0.0))
    var a: Array[Int, 5] = [Int(text.unsafe_ptr()), x, weights, Int(dst.unsafe_ptr()), pairs]
    var p: Array[Int, 6] = [text.byte_length(), n_rows, n_input, 1 if row_major else 0, n_weights, n_leaves]
    var f: Array[Float64, 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var wrote = entry_ref_call(entry, entry_ref_op(entry, XG_IMPORTANCES), a, p, f)
    _ = text  # the image read the text through its address
    if wrote != n_input:
        raise Error("gbdt importances: the image wrote " + String(wrote) + " values for " + String(n_input)
                    + " columns")
    dst.resize(n_input, Float32(0.0))
    return dst^


def _xg_outcome_text(entry: EntryRef, handle: Int) raises -> String:
    """The model text of a text-only fit's outcome, copied once from the
    image's String, the outcome freed in that image."""
    var sizes = List[Int](length=XG_OUTCOME_WORDS, fill=0)
    var outcome_addrs: List[Int] = [handle, Int(sizes.unsafe_ptr())]
    var none = List[Int]()
    try:
        _ = entry_ref_call(entry, entry_ref_op(entry, XG_OUTCOME_SIZES), outcome_addrs, none, _none_f())
        return gbdt_string_at(sizes[5], sizes[0])
    finally:
        var free_addrs: List[Int] = [handle]
        _ = entry_ref_call(entry, entry_ref_op(entry, XG_OUTCOME_FREE), free_addrs, none, _none_f())
        _ = sizes


def xg_ordered_fit(entry: EntryRef, x: Int, y: Int, weights: Int, permutation: Int, n_rows: Int, n_features: Int,
                   n_weights: Int, n_estimators: Int, max_depth: Int, border_count: Int, learning_rate: Float64,
                   l2_leaf_reg: Float64) raises -> String:
    """The OrderedRMSE fit (the former `gbdt_fit_ordered_rmse` entry): the
    model text. The permutation holds one UInt32 row id per row."""
    var a: Array[Int, 4] = [x, y, weights, permutation]
    var p: Array[Int, 9] = [n_rows, n_features, n_weights, n_rows, n_estimators, max_depth, border_count, 0, 0]
    var f: Array[Float64, 9] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, learning_rate, l2_leaf_reg]
    return _xg_outcome_text(entry, entry_ref_call(entry, entry_ref_op(entry, XG_ORDERED_FIT), a, p, f))


def xg_feature_freq_fit(entry: EntryRef, x: Int, y: Int, weights: Int, sources: Int, n_rows: Int, n_features: Int,
                        n_weights: Int, n_sources: Int, learning_rate: Float64, l2_leaf_reg: Float64,
                        random_seed: Int) raises -> String:
    """The two-level FeatureFreq fit (the former
    `gbdt_fit_two_level_feature_freq` entry): the model text."""
    var a: Array[Int, 4] = [x, y, weights, sources]
    var p: Array[Int, 7] = [n_rows, n_features, n_weights, n_sources, 0, 0, random_seed]
    var f: Array[Float64, 7] = [0.0, 0.0, 0.0, 0.0, learning_rate, l2_leaf_reg, 0.0]
    return _xg_outcome_text(entry, entry_ref_call(entry, entry_ref_op(entry, XG_FEATURE_FREQ_FIT), a, p, f))


def xg_fit_addresses(args: GbdtFitArgs) -> List[Int]:
    """The address words of a fit request as XG_FIT takes them: the six
    views, the bad-value flags, then each option string's address and byte
    count. The strings stay `args`'s: keep it alive through the fit."""
    var addrs: List[Int] = [args.x, args.y, args.weights, args.cat_flags, args.eval_x, args.eval_y,
                            Int(args.bad.unsafe_ptr()) if len(args.bad) else 0]
    for k in range(len(args.strs)):  # small-loop(strs: four to eight option names)
        addrs.append(Int(args.strs[k].unsafe_ptr()))
        addrs.append(args.strs[k].byte_length())
    return addrs^


def xg_fit(entry: EntryRef, row_major: Bool, args: GbdtFitArgs) raises -> GbdtFitOutcome:
    """The fit in the image the key names, its outcome copied out and freed
    in that image (the former `gbdt_fit` / `gbdt_fit_rowmajor` entries)."""
    var addrs = xg_fit_addresses(args)
    var outcome = xg_fit_words(entry, row_major, addrs, args.ints, args.floats)
    _ = args  # the strings, views and flags stay alive through the call above
    return outcome^


def xg_fit_words(entry: EntryRef, row_major: Bool, addrs: List[Int], ints: List[Int],
    floats: List[Float64]) raises -> GbdtFitOutcome:
    """`xg_fit` over the request's plain words (`xg_fit_addresses`, the int
    and float parameter words), the body of `xg_fit`. The caller keeps every
    addressed span alive."""
    var handle = entry_ref_call(entry, entry_ref_op(entry, XG_FIT_ROWMAJOR if row_major else XG_FIT), addrs, ints,
                                        floats)
    var sizes = List[Int](length=XG_OUTCOME_WORDS, fill=0)
    var outcome_addrs: List[Int] = [handle, Int(sizes.unsafe_ptr())]
    var none = List[Int]()
    try:
        _ = entry_ref_call(entry, entry_ref_op(entry, XG_OUTCOME_SIZES), outcome_addrs, none, _none_f())
        # The model text is copied ONCE, straight from the image's outcome
        # String (sizes[5], valid until XG_OUTCOME_FREE below) into ours; the
        # former path copied it into a byte List here, then into a second
        # List and into the String in `gbdt_string_at` (round2-fixes,
        # 2026-11-11; perf audit 2 A pattern 7).
        var text = gbdt_string_at(sizes[5], sizes[0])
        var learn = List[Float64](length=sizes[3], fill=0.0)
        var test = List[Float64](length=sizes[4], fill=0.0)
        var notices = List[Float64](length=sizes[9], fill=0.0)
        var copy_addrs: List[Int] = [
            handle, 0, Int(learn.unsafe_ptr()), Int(test.unsafe_ptr()), Int(notices.unsafe_ptr()),
        ]
        _ = entry_ref_call(entry, entry_ref_op(entry, XG_OUTCOME_COPY), copy_addrs, none, _none_f())
        var outcome = GbdtFitOutcome(text^, sizes[1], sizes[2] != 0, learn^, test^)
        outcome.notices = notices^
        # the fit's boosting loop (`fit_loop_`, lane ab-loop-mode): three words
        outcome.fit_loop = FitLoop(sizes[6], sizes[7], sizes[8] != 0)
        return outcome^
    finally:
        var free_addrs: List[Int] = [handle]
        _ = entry_ref_call(entry, entry_ref_op(entry, XG_OUTCOME_FREE), free_addrs, none, _none_f())
        _ = sizes
