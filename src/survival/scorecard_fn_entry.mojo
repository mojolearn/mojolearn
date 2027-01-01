# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORECARD FUNCTIONS' TYPED ENTRY (lane P3-F2b FN-SURVSC, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences"): the ten public scorecard and inference functions through the generic C function call
(core/function_call.mojo), reached through the route row of core/function_rows_f2b.mojo. Python-free; no state.

ONE BODY. The scorecard table (x_prep/scorecard_table.mojo, its operations SC_OP_*) is the RUN; everything the Python
door bindings/prep_scorecard_native_door.mojo does between its UNPACK and that table, and its PACK of the table's
words into the public values, is here, in the door's words and order: the parameters turned into the table's plan
words (min_prebin = ceil(min_prebin_size * n), the bin bounds, the count bounds), the per-feature dtype list, the
binary target's codes (THE core encoder, core/member_labels.mojo `member_labels_encode`: the larger label the event),
the fitted binning's words read back, the points' scaling words, the PSI bins as a count or as interior edges, the KS
NaN policy and its first-letter alternative, the fitted LogisticRegression read from its state (S-EST), the
statsmodels values. The table runs on the column's image: the route row names its entry by address (slot
SC_FN_TABLE_SLOT): x_prep/host/scorecard_host.mojo `scorecard_ops_host_v1` on the CPU column,
x_prep/scorecard_device.mojo `scorecard_ops_device_v1` on a GPU column, the same operations with the same words the
door passes on that column: the same bits. The Python pass switches the door to this entry and deletes its copies
(bindings/prep_scorecard_native_door.mojo, its UNPACK and PACK of these ten).

  SC_FN_WOE_BINNING (0)        woe_binning                     RESULT minted here
  SC_FN_WOE_TRANSFORM (1)      woe_transform                   RESULT minted here
  SC_FN_SELECT_BY_IV (2)       select_features_by_iv
  SC_FN_POINTS (3)             scorecard_points                RESULT minted here
  SC_FN_SCORE (4)              scorecard_score
  SC_FN_PSI (5)                population_stability_index      RESULT minted here
  SC_FN_CSI (6)                characteristic_stability_index  RESULT minted here
  SC_FN_KS_2SAMP (7)           ks_2samp                        RESULT minted here
  SC_FN_SCORECARD_KS (8)       scorecard_ks
  SC_FN_LOGISTIC_INFERENCE (9) logistic_inference              RESULT minted here

PYTHON'S SHAPES (audit-p3-f2b). A function whose Python value has a shape the call layout cannot state from its dims
(a table of n_features x a bound known after the run, a shape that follows the rank the caller gave, a list of
arrays, a list of texts) MINTS ITS RESULT here (core/entry_result_fields.mojo; audit-p3-f3b SN2 "entry_result": the
call body answers this entry's result word as the call's RESULT): every field has Python's rank, extents and
orientation; a Python list of texts is a TEXT field (W1C-CORE decision (a)); a Python list of d arrays of different
lengths (woe_binning's splits, categories, category_bins; CSI's edges) is their concatenation, feature by feature, the
lengths in the field Python gives them by (n_bins - 1 for CSI's edges) or in a C field beside it (n_splits,
n_categories). The rank of an input whose rank changes Python's answer arrives by the array's `rank_pack` (F9 SN7's
`rank_slot`); None of a parameter is its absent-value flag (`none_flag_word`, audit-p3-f3b SN5), never a value of it (woe_binning's:
a value the parameter's own range refuses from a caller, so its flags' ints carry its options).

THE BINNING THROUGH C. Python's woe_binning returns a dict whose private keys (_table_int, _table_float, _kinds,
_special, _categories, _category_bins, _n_special, _cstride) carry the fit to woe_transform, select_features_by_iv,
scorecard_points and scorecard_score. Through C the same words travel as ONE float64 matrix, the RESULT field
`_binning` of woe_binning, passed as the `binning` array of the other four: w rows x d columns, column j feature j
(every int32 and float32 word is exact in a float64):
  row 0 SC_FN_BINNING_TAG, 1 max_n_bins, 2 the special-code count s, 3 the category stride, 4 the feature's kind,
  5 .. 5 + max(s, 1) - 1 the special codes, then the feature's sc_oi_stride(max_n_bins) table int words, its
  sc_of_stride(max_n_bins) table float words, max(stride, 1) category values and max(stride, 1) category bins.
scorecard_points' `_points` (6 + max_n_bins + 3 rows x d) carries the points to scorecard_score: row 0
SC_FN_POINTS_TAG, rows 1 .. 5 the five scale words, then the feature's points (the table's rows). The Python pass
puts both matrices in the dicts (keys "_binning", "_points") and reads them back here.

THE REQUEST: address SC_FN_TABLE_SLOT (0) the column's scorecard table entry (a `NativeDescriptorCall` address, the
route row's companion); the inputs, outputs and words of each function are listed above its body below.
THE RESULT: 0, or the RESULT handle minted here.

CARE: once per call: the door's checks (each one scan or a model-sized loop the door ran), the label encoder's pass,
the binning's words read back over the host's workers (one task per feature), ONE table call, the PACK over the
host's workers (one task per feature) or the door's model-sized copies. No per-record work is added here: every loop
over records runs in the table's units. State: none (no slot, no global): a CPU and a GPU library may both compile
this file.
"""
from std.math import ceil, floor
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.host_parallel import host_parallelize
from core.device_lent import LentAnswers, LentSlots
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MemberLabels, member_labels_encode
from core.class_weight_plan import class_weight_absent_values
from core.hostptr import read_f32
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_BOOL,
)
from core.member_schema_cache import schema_estimator_ref
# lane w612a: LogisticRegression's own penalty rule for its default penalty='deprecated'
from core.logistic_penalty_rule import logistic_schema_penalty, LOGISTIC_SCHEMA_PENALTY_FROM_RATIO
from core.member_schema_run import SchemaAttributeRead, schema_attribute_find, schema_attribute_read
from core.member_state_entry import MemberStatePtr, member_state_find
from core.result_store import ResultArray, result_shaped
from core.fn_entry_kit import (  # one set of entry helpers (lane W2-CORE folded core/entry_result_fields.mojo)
    FnResult, field_bytes, field_f64, field_i64, field_vector, field_matrix, field_text, fields_mint, fn_array, fn_numbers,
)
from core.fn_words import fn_word_int
from x_prep.axis_plan import _axes_named
from x_prep.scorecard_table import (
    SC_OP_BIN_FIT, SC_OP_BIN_APPLY, SC_OP_POINTS, SC_OP_PSI, SC_OP_KS, SC_OP_LOGIT, SC_OP_IV_SELECT, KsLentSamples, ks_sample, ks_there,
    ks_two_sample_plan, labels_there,
)
from x_prep.scorecard import (
    SC_KIND_NUMERIC, SC_KIND_CATEGORICAL, SCO_NBINS, SCO_NSPLITS, SCO_STATUS, SCO_TREND, SCO_NCAT, SCO_NVALID,
    SCO_NPREBINS, SCO_HEAD, SCF_IV, SCF_JS, SCF_HEAD, SC_METRIC_INDICES, SC_METRIC_SCORE, SC_SCALE_PDO_ODDS,
    SC_SCALE_MIN_MAX, SC_SCALE_NONE, SC_KS_TWO_SIDED, SC_KS_LESS, SC_KS_GREATER, SC_KS_AUTO, SC_KS_OI, SC_KS_OF,
    SC_LOGIT_SCALARS, SC_STATUS_OPTIMAL, SC_STATUS_INFEASIBLE, SC_STATUS_FEASIBLE, SC_STATUS_UNKNOWN, SC_TREND_ASCENDING, SC_TREND_DESCENDING, SC_TREND_PEAK,
    SC_TREND_VALLEY, SC_TREND_AUTO, SC_TREND_AUTO_ASC_DESC, SC_TREND_AUTO_HEURISTIC, SC_TREND_PEAK_HEURISTIC,
    SC_TREND_VALLEY_HEURISTIC, SC_TREND_CONVEX, SC_TREND_CONCAVE, SC_PREBIN_MDLP, SC_PSI_GIVEN, sc_rows, sc_oi_stride, sc_of_stride,
    sc_psi_oi_stride, sc_psi_of_stride,
)
# lane wiring-rows (parity-main G08 W2 edge): LogitInferenceResults.conf_int at another level, the fit's own body
from x_prep.scorecard import SC_COV_HC2, ScF, sc_logit_conf_int, sc_logit_level, sc_ndtri
from survival.conf_int_lent import conf_int_lent
# lane w1047: the inference of a class-weighted or multinomial fit
from core.class_weight_plan import class_weight_text_key
from core.member_class_weight import member_cw_counts
from core.member_schema_types import SCHEMA_VALUE_DICT, SCHEMA_DICT_NAMES
from x_prep.scorecard import sc_mlogit_llnull
from x_prep.scorecard_table import SC_OP_MLOGIT
# woe_binning's options (user_splits, user_splits_fixed, class_weight, outlier_detector, split_digits, cat_unknown)
from x_prep.common import canon, key
from x_prep.scorecard import (
    ScU, SC_MORE, sc_row_held, SC_OUTLIER_NONE, SC_OUTLIER_HDI, SC_OUTLIER_ZSCORE, SC_STATUS_FIXED_LOST, SCF_UNSEEN,
    SCF_UNSEEN_GIVEN, SCX_A, SCX_B, SCX_FIXED, SCX_HEAD, SCX_K, SCX_OUTLIER, SCX_PREBINS, SCX_SCALE, SCX_USERS, SCX_W0, SCX_W1,
    SCX_WEIGHTED, sc_heap_sort_u64, sc_key_value,
)

comptime SC_FN_ABI = "mojolearn.preprocessing.scorecard.functions.v1"
comptime SC_FN_WOE_BINNING = 0
comptime SC_FN_WOE_TRANSFORM = 1
comptime SC_FN_SELECT_BY_IV = 2
comptime SC_FN_POINTS = 3
comptime SC_FN_SCORE = 4
comptime SC_FN_PSI = 5
comptime SC_FN_CSI = 6
comptime SC_FN_KS_2SAMP = 7
comptime SC_FN_SCORECARD_KS = 8
comptime SC_FN_LOGISTIC_INFERENCE = 9
#: lane wiring-rows (parity-main G08 W2 edge): conf_int of a logistic_inference RESULT at another alpha (origin/main
#: bindings/prep_scorecard_native_door.mojo:1148-1177 `prep_logit_conf_int`)
comptime SC_FN_LOGISTIC_CONF_INT = 10
comptime SC_FN_OPERATION_COUNT = 11
comptime SC_FN_ADDRESSES = 28
comptime SC_FN_INTS = 29
comptime SC_FN_FLOATS = 9
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime SC_FN_OPERATIONS = "0 woe_binning -;1 woe_transform -;2 select_features_by_iv -;3 scorecard_points -;4 scorecard_score -;5 population_stability_index -;6 characteristic_stability_index -;7 ks_2samp -;8 scorecard_ks -;9 logistic_inference -;10 logistic_conf_int -"
#: The address slot of the column's scorecard table entry (the route row's companion).
comptime SC_FN_TABLE_SLOT = 0
#: The first word of a binning / points matrix (module note): a matrix of another origin is refused.
comptime SC_FN_BINNING_TAG = 20261206.0
comptime SC_FN_POINTS_TAG = 20261207.0
#: A binning column's header rows before the special codes.
comptime SC_FN_BINNING_HEAD = 5
#: A points matrix's rows before the table's: the tag and the five scale words.
comptime SC_FN_POINTS_HEAD = 6

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _FP = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


# ---- small pieces


def _call(table: NativeDescriptorCall, operation: Int, addresses: List[Int], ints: List[Int],
          floats: List[Float64]) raises:
    """ONE synchronous call of the column's scorecard table (every addressed buffer is alive until it returns)."""
    _ = native_descriptor_call(table, operation, addresses, ints, floats)


@always_inline
def _put_f64(address: Int, value: Float64):
    if address != 0:
        _FP(unsafe_from_address=address)[unsafe_offset=0] = value


@always_inline
def _put_i64(address: Int, value: Int):
    if address != 0:
        _I64P(unsafe_from_address=address)[unsafe_offset=0] = Int64(value)


@always_inline
def _at(data: List[UInt8]) -> Int:
    """The address of a field's bytes (core/entry_result_fields.mojo `field_bytes`: never empty)."""
    return Int(data.unsafe_ptr())


def _capacity(need: Int, capacity: Int, what: String) raises:
    if need > capacity:
        raise Error("RuntimeError: mojolearn core: scorecard " + what + " needs " + String(need) + " words, its "
                    + "output holds " + String(capacity))


def _binary_codes(table: NativeDescriptorCall, y: Int, ny: Int, dtype: Int, n: Int, fn_name: String, mut codes: List[Int32],
                  mut rooms: LentAnswers, mut slots: LentSlots, mut word: Int) raises -> MemberLabels:
    """bindings/prep_scorecard_native_door.mojo `_binary_codes`: the codes of a binary target (the larger label is the
    event, code 1: the encoder's classes are sorted), two classes, one per row. `word`: what the table reads them by, the
    address of `codes`, or, of a target lent on the device, a slot of codes that the table made there (`labels_there`), which `rooms`
    and `slots` own."""
    var labels: MemberLabels
    if on_device(dtype):
        var at = rooms.room(ny)
        labels = MemberLabels(MEMBER_I64 if (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_I32 else MEMBER_F64,
                              labels_there(table, y, dtype, ny, fn_name, at))
        word = slots.word(at, ny, True)
    else:
        labels = member_labels_encode(MemberMatrix(y, ny, 1, dtype), fn_name, codes)
        word = Int(codes.unsafe_ptr())
    if labels.count() != 2:
        raise Error("ValueError: " + fn_name + ": the target must hold exactly two classes")
    if ny != n:
        raise Error("ValueError: " + fn_name + ": X has " + String(n) + " rows but the target has " + String(ny))
    return labels^


@always_inline
def _label_value(labels: MemberLabels, c: Int) -> Float64:
    """Class c of numeric labels as a float64 (int64 values or float64 bits)."""
    if labels.dtype == MEMBER_F64:
        return bitcast[DType.float64](labels.words[c])
    return Float64(bitcast[DType.int64](labels.words[c]))


def _item_is(bytes: _U8P, start: Int, end: Int, word: String) -> Bool:
    """Bytes [start, end) of a lent text equal `word` (a model-sized compare)."""
    if end - start != word.byte_length():
        return False
    var wb = word.as_bytes()
    for k in range(end - start):  # small-loop(one word's bytes)
        if bytes[unsafe_offset=start + k] != wb[k]:
            return False
    return True


# ---- THE BINNING through C (module note)


struct _Bin(Movable):
    """A fitted binning read back: its sizes and the table's typed words (the door's `_Binning`)."""
    var d: Int
    var bmax: Int
    var s: Int
    var cstride: Int
    var kinds: List[Int32]
    var special: List[Float32]
    var bi: List[Int32]
    var bf: List[Float32]
    var cv: List[Float32]
    var cb: List[Int32]

    def __init__(out self, d: Int, bmax: Int, s: Int, cstride: Int):
        self.d = d
        self.bmax = bmax
        self.s = s
        self.cstride = cstride
        self.kinds = List[Int32](length=max(d, 1), fill=Int32(0))
        self.special = List[Float32](length=max(s, 1), fill=Float32(0.0))
        self.bi = List[Int32](length=max(d * sc_oi_stride(bmax), 1), fill=Int32(0))
        self.bf = List[Float32](length=max(d * sc_of_stride(bmax), 1), fill=Float32(0.0))
        self.cv = List[Float32](length=max(d * cstride, 1), fill=Float32(0.0))
        self.cb = List[Int32](length=max(d * cstride, 1), fill=Int32(0))


@always_inline
def _binning_rows(bmax: Int, s: Int, cstride: Int) -> Int:
    """The rows of a binning column (module note)."""
    return SC_FN_BINNING_HEAD + max(s, 1) + sc_oi_stride(bmax) + sc_of_stride(bmax) + 2 * max(cstride, 1)


@always_inline
def _whole_word(x: Float64) -> Bool:
    return x == x and x >= 0.0 and x < 9.0e15 and Float64(Int(x)) == x


def _bin_read(address: Int, w: Int, d: Int, fn_name: String) raises -> _Bin:
    """bindings/prep_scorecard_native_door.mojo `_binning`: the `binning` matrix (w x d, column per feature) read back,
    checked against its stated sizes, its words split over the host's workers (one task per feature)."""
    var m = _FP(unsafe_from_address=address)
    if w < SC_FN_BINNING_HEAD or d < 1 or m[unsafe_offset=0] != SC_FN_BINNING_TAG:
        raise Error("TypeError: " + fn_name + ": binning must be the dict woe_binning returned")
    var bmax_w = m[unsafe_offset=1 * d]
    var s_w = m[unsafe_offset=2 * d]
    var c_w = m[unsafe_offset=3 * d]
    if not (_whole_word(bmax_w) and _whole_word(s_w) and _whole_word(c_w)) or bmax_w < 1.0 or bmax_w > 256.0:
        raise Error("ValueError: " + fn_name + ": binning's arrays do not match its sizes")
    var bmax = Int(bmax_w)
    var s = Int(s_w)
    var cstride = Int(c_w)
    if w != _binning_rows(bmax, s, cstride):
        raise Error("ValueError: " + fn_name + ": binning's arrays do not match its sizes")
    var bn = _Bin(d, bmax, s, cstride)
    var sp = max(s, 1)
    for k in range(s):  # small-loop(the special codes: one column's words, model-sized)
        bn.special[k] = Float32(m[unsafe_offset=(SC_FN_BINNING_HEAD + k) * d])
    var oi = sc_oi_stride(bmax)
    var of_ = sc_of_stride(bmax)
    var cw = max(cstride, 1)
    var base_i = SC_FN_BINNING_HEAD + sp
    var base_f = base_i + oi
    var base_c = base_f + of_
    var base_b = base_c + cw
    # one task per feature (the word list below: its column's sources and destinations)
    var words: List[Int] = [address, d, oi, of_, cstride, base_i, base_f, base_c, base_b,
                            Int(bn.kinds.unsafe_ptr()), Int(bn.bi.unsafe_ptr()), Int(bn.bf.unsafe_ptr()),
                            Int(bn.cv.unsafe_ptr()), Int(bn.cb.unsafe_ptr())]
    var at = Int(words.unsafe_ptr())

    def column(j: Int) {imm at}:
        _bin_read_feature(j, at)

    host_parallelize(column, d, 4096 * d)
    _ = len(words)
    return bn^


def _bin_read_feature(j: Int, at: Int):
    """Feature j's words of a binning matrix into the typed buffers (`at`: _bin_read's word list)."""
    var p = _IP(unsafe_from_address=at)
    var mm = _FP(unsafe_from_address=p[unsafe_offset=0])
    var d = p[unsafe_offset=1]
    var oi = p[unsafe_offset=2]
    var of_ = p[unsafe_offset=3]
    var cstride = p[unsafe_offset=4]
    var base_i = p[unsafe_offset=5]
    var base_f = p[unsafe_offset=6]
    var base_c = p[unsafe_offset=7]
    var base_b = p[unsafe_offset=8]
    _I32P(unsafe_from_address=p[unsafe_offset=9])[unsafe_offset=j] = Int32(Int(mm[unsafe_offset=4 * d + j]))
    var ip = _I32P(unsafe_from_address=p[unsafe_offset=10]).unsafe_offset(j * oi)
    for i in range(oi):  # this feature's table int words
        ip[unsafe_offset=i] = Int32(Int(mm[unsafe_offset=(base_i + i) * d + j]))
    var fp = _F32P(unsafe_from_address=p[unsafe_offset=11]).unsafe_offset(j * of_)
    for i in range(of_):  # this feature's table float words
        fp[unsafe_offset=i] = Float32(mm[unsafe_offset=(base_f + i) * d + j])
    var vp = _F32P(unsafe_from_address=p[unsafe_offset=12]).unsafe_offset(j * cstride)
    var bp = _I32P(unsafe_from_address=p[unsafe_offset=13]).unsafe_offset(j * cstride)
    for c in range(cstride):  # this feature's categories and their bins
        vp[unsafe_offset=c] = Float32(mm[unsafe_offset=(base_c + c) * d + j])
        bp[unsafe_offset=c] = Int32(Int(mm[unsafe_offset=(base_b + c) * d + j]))


# ---- woe_binning
#
# a  1 X (f32 n x d), 2 y (labels, dtype in ints 4), 3 special_codes (f32 s; 0: None), 4 dtype's text (lent, the
#    per-feature list's items joined by "\x1f"), 5 user_splits (f32 u x uw, NaN behind a short group; 0: None),
#    6 user_splits_fixed (u bytes; 0: None), 7 / 8 class_weight's dict (its keys and weights, or its weights and its text
#    keys joined by "\x1f"), 9 / 10 outlier_params' values and keys
# ints 0 n, 1 d, 2 ny, 3 s, 4 y dtype, 5 dtype code (0 'numerical' / None, 1 'categorical'), 6 prebinning method,
#    7 max_n_prebins, 8 min_n_bins, 9 max_n_bins, 10 min_bin_n_nonevent, 11 max_bin_n_nonevent, 12 min_bin_n_event,
#    13 max_bin_n_event, 14 monotonic_trend code, 15 max_pvalue_policy code, 16 dtype's text bytes, 17 dtype's item
#    count (0 for one str: SHARED NEED S-TEXTCOUNT), 18 class_weight's form (0 None, 1 'balanced', 2 a dict), 19 its
#    dict's numbers, 20 its text keys' bytes, 21 u, 22 uw, 23 outlier_detector (SC_OUTLIER_*), 24 outlier_params' count,
#    25 its keys' bytes, 26 split_digits (_NO_DIGITS: None), 27 dtype was a text that is no type word (the union's text form)
# floats 0 min_prebin_size, 1 min_bin_size, 2 max_bin_size, 3 min_event_rate_diff, 4 cat_cutoff, 5 cat_unknown (NaN:
#    None), 6 time_limit, 7 max_pvalue (0: None), 8 gamma
# None of min_n_bins, max_n_bins, the four count bounds, min_bin_size, max_bin_size and cat_cutoff is 0, a value the schema's
#    own range refuses from a caller (for the two minimum counts 0 and None ask the same thing)
# RESULT (minted): n_features, max_n_bins (int64); dtype, status, monotonic_trend (TEXT [d]); n_bins, n_prebins,
#    n_valid, n_splits, n_categories (int32 [d]); total_iv, total_js (float32 [d]); count, event, non_event (int32
#    (d, max_n_bins + 3)), event_rate, woe, iv, js (float32 (d, max_n_bins + 3)); splits (float32, the features'
#    lists concatenated, lengths n_splits), categories (float32) and category_bins (int32) (concatenated, lengths
#    n_categories); _binning (float64 (w, d), module note)

#: woe_binning's X dtype word (lane w911; core/device_write.mojo `on_device`: X lies in device memory and the table
#: reads it there): the last int of the request, which every function of the table now has (SC_FN_INTS 29; lane w930:
#: one length a table, as the schema generator holds every entry to; the other functions leave it 0)
comptime _WB_X_DTYPE = 28
#: split_digits=None: one above the largest value its range takes (every smaller integer is a value of it)
comptime _NO_DIGITS = 9


def _kinds_of(a: _IP, q: _IP, d: Int, mut kinds: List[Int32]) raises -> Int:
    """bindings/prep_scorecard_native_door.mojo `_woe_binning`'s dtype: one word for every feature or one per
    feature, in the door's words; answers 1 when a feature is categorical."""
    var listed = q[unsafe_offset=17]
    if listed == 0 and q[unsafe_offset=27] == 0:
        var kind = SC_KIND_CATEGORICAL if q[unsafe_offset=5] == 1 else SC_KIND_NUMERIC
        for j in range(d):  # small-loop(features: the dtype words)
            kinds[j] = Int32(kind)
        return 1 if kind == SC_KIND_CATEGORICAL else 0
    if listed == 0:
        # one str that is no type word (the union's text form)
        raise Error("ValueError: woe_binning: dtype must be 'numerical', 'categorical' or one of them per feature")
    if listed != d:
        raise Error("ValueError: woe_binning: dtype must name one type per feature (" + String(d) + ")")
    var bytes = _U8P(unsafe_from_address=a[unsafe_offset=4])
    var length = q[unsafe_offset=16]
    var has_cat = 0
    var start = 0
    var j = 0
    for i in range(length + 1):  # small-loop(the dtype list's bytes: model-sized)
        if i == length or bytes[unsafe_offset=i] == UInt8(0x1F):
            if _item_is(bytes, start, i, "categorical"):
                kinds[j] = Int32(SC_KIND_CATEGORICAL)
                has_cat = 1
            elif _item_is(bytes, start, i, "numerical"):
                kinds[j] = Int32(SC_KIND_NUMERIC)
            else:
                raise Error("ValueError: woe_binning: every dtype entry must be 'numerical' or 'categorical'")
            j += 1
            start = i + 1
    return has_cat


def _trend_name(code: Int) -> String:
    """bindings/prep_scorecard_native_door.mojo `_trend_name`."""
    if code == SC_TREND_ASCENDING:
        return "ascending"
    if code == SC_TREND_DESCENDING:
        return "descending"
    if code == SC_TREND_PEAK:
        return "peak"
    if code == SC_TREND_VALLEY:
        return "valley"
    if code == SC_TREND_AUTO:
        return "auto"
    if code == SC_TREND_AUTO_ASC_DESC:
        return "auto_asc_desc"
    if code == SC_TREND_AUTO_HEURISTIC:
        return "auto_heuristic"
    if code == SC_TREND_PEAK_HEURISTIC:
        return "peak_heuristic"
    if code == SC_TREND_VALLEY_HEURISTIC:
        return "valley_heuristic"
    if code == SC_TREND_CONVEX:
        return "convex"
    if code == SC_TREND_CONCAVE:
        return "concave"
    return "none"


@always_inline
def _bits(x: Float64) -> Int32:
    return bitcast[DType.int32](Float32(x))


def _put_word64(mut words: List[Int32], at: Int, x: Float64):
    """A binary64 option as its two int32 words, the low one first."""
    var w = bitcast[DType.uint64](x)
    words[at] = bitcast[DType.int32](UInt32(w & UInt64(0xFFFFFFFF)))
    words[at + 1] = bitcast[DType.int32](UInt32(w >> UInt64(32)))


def _class_weights(a: _IP, q: _IP, labels: MemberLabels) raises -> List[Float64]:
    """The weights of the two classes a class_weight dict gives (the non-event's, the event's), 1 where it names none;
    scikit-learn's refusal when a class has none and a key names no class. A text key names no class of a numeric target."""
    var lent = fn_numbers(a[unsafe_offset=7], q[unsafe_offset=19])
    var texts = q[unsafe_offset=20] > 0
    var size = len(lent) if texts else len(lent) // 2
    var found: List[Float64] = [1.0, 1.0]
    var bare = List[Float64]()
    for c in range(2):  # small-loop(the two classes)
        var value = _label_value(labels, c)
        var named = False
        if not texts:
            for k in range(size):  # small-loop(the dict's keys)
                if lent[k] == value:
                    found[c] = lent[size + k]
                    named = True
                    break
        if not named:
            bare.append(value)
    if len(bare) > 0 and 2 - len(bare) != size:
        raise Error("ValueError: " + class_weight_absent_values(bare))
    for c in range(2):  # small-loop(the two classes)
        # (0 would leave a class no share of the records, so no weight of evidence; the bounds keep a class's weighted count,
        # of up to 2^31 records, and its inverse a float32)
        if not (found[c] >= 1.0e-27 and found[c] <= 1.0e27):
            raise Error("ValueError: woe_binning: class_weight must hold weights above 0, from 1e-27 to 1e27 (the weight of evidence "
                        + "is not defined for a class of weight 0)")
    return found^


def _outlier_words(a: _IP, q: _IP, which: Int, mut words: List[Int32], at: Int) raises:
    """outlier_detector and outlier_params as option words: 'range' takes interval_length (0.5), k (1.5) and method ('ETI', the
    interval with equal tails, or 'HDI', the shortest one), 'zscore' takes threshold (3.5). A key the detector does not have,
    or another word, is refused."""
    var keys_at = a[unsafe_offset=10]
    var keys_length = q[unsafe_offset=25]
    var values_at = a[unsafe_offset=9]
    var count = q[unsafe_offset=24] if values_at != 0 else 0
    words[at + SCX_OUTLIER] = Int32(which)
    var known = 0
    var found = False
    if which == SC_OUTLIER_ZSCORE:
        var threshold = _dict_value(keys_at, keys_length, values_at, count, "threshold", found)
        if found:
            known += 1
            if not (threshold >= 0.0):
                raise Error("ValueError: threshold must be a value >= 0; got " + String(threshold))
        else:
            threshold = 3.5
        _put_word64(words, at + SCX_A, threshold)
        _put_word64(words, at + SCX_B, 0.6745)
        if known != count:
            raise Error("ValueError: woe_binning: outlier_params of 'zscore' takes threshold")
        return
    var word = _dict_word(keys_at, keys_length, "method")
    var shortest = word == "HDI"
    if shortest or word == "ETI":
        known += 1
    elif word.byte_length() > 0:
        raise Error("ValueError: Invalid value for method. Allowed string values are \"ETI\" and \"HDI\".")
    var length = _dict_value(keys_at, keys_length, values_at, count, "interval_length", found)
    if found:
        known += 1
        if not (length >= 0.0 and length <= 1.0):
            raise Error("ValueError: Interval length must a value in [0, 1]; got " + String(length) + ".")
    else:
        length = 0.5
    var factor = _dict_value(keys_at, keys_length, values_at, count, "k", found)
    if found:
        known += 1
        if not (factor >= -1.0e200 and factor <= 1.0e200):
            raise Error("ValueError: woe_binning: outlier_params: k must be a finite number, at most 1e200 in size")
    else:
        factor = 1.5
    if known != count:
        raise Error("ValueError: woe_binning: outlier_params of 'range' takes interval_length, k and method ('ETI' or 'HDI')")
    if shortest:
        words[at + SCX_OUTLIER] = Int32(SC_OUTLIER_HDI)
        _put_word64(words, at + SCX_A, length)
    else:
        # the interval's two equal tails: the percentiles 100 (1 -+ interval_length) / 2
        _put_word64(words, at + SCX_A, (100.0 * (1.0 - length) / 2.0) / 100.0)
        _put_word64(words, at + SCX_B, (100.0 * (1.0 + length) / 2.0) / 100.0)
    _put_word64(words, at + SCX_K, factor)


def _user_words(a: _IP, q: _IP, categorical: Bool, mut words: List[Int32], at: Int) raises -> Int:
    """user_splits and user_splits_fixed as option words (x_prep/scorecard.mojo SCX_USERS on); answers the prebins they make.
    Numerical: the split points, ascending. Categorical: one group of categories a row, NaN behind a short one."""
    var u = q[unsafe_offset=21]
    var uw = q[unsafe_offset=22]
    if not categorical and uw != 1:
        raise Error("ValueError: woe_binning: user_splits of a numerical feature must be a flat list of split points")
    var given = read_f32(a[unsafe_offset=5], u * uw)
    # (key of the value, its row) in one word, sorted: the units look values up by key
    var entries = List[UInt64](capacity=u * uw)
    for i in range(u):  # small-loop(the caller's splits or groups)
        var held = 0
        for k in range(uw):  # small-loop(one group's categories)
            var v = given[i * uw + k]
            if v != v and categorical:
                continue
            if v - v != Float32(0):
                raise Error("ValueError: woe_binning: user_splits must be finite")
            entries.append((UInt64(key(canon(v))) << UInt64(32)) | UInt64(i))
            held += 1
        if held == 0:
            raise Error("ValueError: woe_binning: user_splits: group " + String(i) + " holds no category")
    var users = len(entries)
    if users > 0:
        sc_heap_sort_u64(rebind[ScU](entries.unsafe_ptr()), 0, users)
    for i in range(1, users):  # small-loop(the caller's splits or categories)
        if (entries[i] >> UInt64(32)) == (entries[i - 1] >> UInt64(32)):
            if not categorical:
                raise Error("ValueError: User splits are not unique.")
            for p in range(1, u * uw):  # small-loop(the refusal's words: the first category that stood before, as given)
                for b in range(p):  # small-loop(the categories before it)
                    if given[b] == given[p]:
                        var whole = abs(given[p]) < Float32(16777216.0) and Float32(Int(given[p])) == given[p]
                        raise Error("ValueError: Category " + (String(Int(given[p])) if whole else String(given[p])) + " is repeated.")
    var prebins = u if categorical else u + 1
    if prebins > 256:
        raise Error("ValueError: woe_binning: user_splits makes " + String(prebins) + " prebins; at most 256 are taken")
    words[at + SCX_USERS] = Int32(users)
    words[at + SCX_PREBINS] = Int32(prebins)
    for i in range(users):  # small-loop(the entries' values)
        words.append(bitcast[DType.int32](sc_key_value(UInt32(entries[i] >> UInt64(32)))))
    for i in range(users):  # small-loop(the entries' groups)
        words.append(Int32(Int(entries[i] & UInt64(0xFFFFFFFF))) if categorical else Int32(i))
    var fixed = a[unsafe_offset=6]
    for g in range(prebins):  # small-loop(the prebins: is the split after this one fixed?)
        var on = False
        if fixed != 0 and g < u:
            var row = g if categorical else Int(entries[g] & UInt64(0xFFFFFFFF))
            on = _U8P(unsafe_from_address=fixed)[unsafe_offset=row] != UInt8(0)
        words.append(Int32(1 if on else 0))
        if on:
            words[at + SCX_FIXED] = Int32(1)
    _ = len(entries)
    return prebins


def _binning_options(a: _IP, q: _IP, f: _FP, labels: MemberLabels, d: Int, has_cat: Int,
                     mut kinds: List[Int32]) raises -> Int:
    """The option words of a fit that has some, appended to its kinds (x_prep/scorecard.mojo SCX_*); answers the prebins
    user_splits makes, 0 without it. An option no feature here can use is refused, never passed over. Once per call."""
    var numeric = 0
    for j in range(d):  # small-loop(features: their kinds)
        numeric += 1 if Int(kinds[j]) == SC_KIND_NUMERIC else 0
    var users = a[unsafe_offset=5] != 0
    if a[unsafe_offset=6] != 0 and not users:
        raise Error("ValueError: user_splits must be provided.")
    var unseen = f[unsafe_offset=5]
    if unseen == unseen and has_cat == 0:
        raise Error("ValueError: woe_binning: cat_unknown needs a categorical feature")
    var digits = q[unsafe_offset=26]
    if digits != _NO_DIGITS and numeric == 0:
        raise Error("ValueError: woe_binning: split_digits needs a numerical feature")
    var which = q[unsafe_offset=23]
    if a[unsafe_offset=9] != 0 and which == SC_OUTLIER_NONE:
        raise Error("ValueError: woe_binning: outlier_params needs an outlier_detector")
    if which != SC_OUTLIER_NONE and numeric == 0:
        raise Error("ValueError: woe_binning: outlier_detector needs a numerical feature")
    var form = q[unsafe_offset=18]
    if not users and digits == _NO_DIGITS and which == SC_OUTLIER_NONE and form == 0:
        return 0
    var at = d
    for _ in range(SCX_HEAD):  # small-loop(the head words)
        kinds.append(Int32(0))
    if digits < 0:
        kinds[at + SCX_SCALE] = Int32(max(digits, -39))  # (from -39 on every float32 rounds to 0)
    elif digits != _NO_DIGITS:
        var scale = 1
        for _ in range(digits):  # small-loop(at most 8 digits)
            scale *= 10
        kinds[at + SCX_SCALE] = Int32(scale)
    if which != SC_OUTLIER_NONE:
        _outlier_words(a, q, which, kinds, at)
    if form == 1:
        kinds[at + SCX_WEIGHTED] = Int32(2)
    elif form == 2:
        var weights = _class_weights(a, q, labels)
        kinds[at + SCX_WEIGHTED] = Int32(1)
        kinds[at + SCX_W0] = _bits(weights[0])
        kinds[at + SCX_W1] = _bits(weights[1])
    if not users:
        return 0
    if numeric != 0 and has_cat != 0:
        raise Error("ValueError: woe_binning: user_splits are split points or groups of categories: the features must be of one "
                    + "dtype")
    return _user_words(a, q, has_cat != 0, kinds, at)


def _unseen_words(given: Float64, d: Int, stride: Int, mut outf: List[Float32]):
    """cat_unknown into each feature's table words, over the mean event rate the fit left there (None keeps it)."""
    if given != given:
        return
    for j in range(d):  # small-loop(features)
        outf[j * stride + SCF_UNSEEN_GIVEN] = Float32(1.0)
        outf[j * stride + SCF_UNSEEN] = Float32(given)


def _fixed_kept(outi: List[Int32], outf: List[Float32], kinds: List[Int32], d: Int, oi: Int, of_: Int) raises:
    """The refusal of a fixed split beside a pure prebin: it cannot be kept, for a pure bin has no weight of evidence."""
    for j in range(d):  # small-loop(features: their status)
        if Int(outi[j * oi + SCO_STATUS]) == SC_STATUS_FIXED_LOST:
            var named = String("Fixed user_splits")
            if Int(kinds[j]) == SC_KIND_NUMERIC:
                named += " [" + String(outf[j * of_ + SCF_HEAD]) + "]"
            raise Error("ValueError: " + named + " are removed because produce pure prebins. Provide different splits to be fixed.")


def _categories_left(outi: List[Int32], kinds: List[Int32], d: Int, oi: Int) raises:
    """optbinning's refusal of a cat_cutoff that leaves a feature with values no category of its own."""
    for j in range(d):  # small-loop(features: their counts)
        if Int(kinds[j]) == SC_KIND_CATEGORICAL and Int(outi[j * oi + SCO_NVALID]) > 0 and Int(outi[j * oi + SCO_NPREBINS]) == 0:
            raise Error("ValueError: All categories moved to others' bin. Al least one category is needed to perform binning.")


def _unseen_index(bn: _Bin, score: Bool) raises:
    """cat_unknown as an index (optbinning's `_check_cat_unknown` for the metric 'indices', by which its score too looks the
    points up): a whole number; for the score also a row the feature's table holds, or -1, the missing one."""
    var oi = sc_oi_stride(bn.bmax)
    var of_ = sc_of_stride(bn.bmax)
    for j in range(bn.d):  # small-loop(features: the value their table words carry)
        if Int(bn.kinds[j]) != SC_KIND_CATEGORICAL or bn.bf[j * of_ + SCF_UNSEEN_GIVEN] == Float32(0):
            continue
        var v = Float64(bn.bf[j * of_ + SCF_UNSEEN])
        if floor(v) != v:
            raise Error("ValueError: Invalid value for cat_unknown. cat_unknown must be an integer if metric='indices'.")
        if abs(v) >= 16777216.0:
            raise Error("ValueError: woe_binning: a cat_unknown read as an index must be below 16777216 in size")
        var r = Int(v)
        if score and r != -1 and not sc_row_held(r, bn.bmax, Int(bn.bi[j * oi + SCO_NBINS]),
                                                 Int(bn.bi[j * oi + SCO_HEAD + 3 * (bn.bmax + 2)])):
            raise Error("IndexError: scorecard_score: cat_unknown " + String(r) + " is no row of the table of feature " + String(j)
                        + " (its bins, then the special, the missing and the others row; -1 is the missing one)")


def _woe_binning(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises -> Int:
    var fn_name = String("woe_binning")
    if not (f[unsafe_offset=6] > 0.0):
        raise Error("ValueError: woe_binning: time_limit must be positive")
    var n = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    if n < 1 or d < 1:
        raise Error("ValueError: woe_binning: X must not be empty")
    var codes = List[Int32]()
    var slots = LentSlots()  # (lane w911: X and y lent on the device reach the table as slots of the resident store)
    var rooms = LentAnswers(True)  # (the codes of a lent y; nothing for a host one)
    var coded = 0
    var labels = _binary_codes(table, a[unsafe_offset=2], q[unsafe_offset=2], q[unsafe_offset=4], n, fn_name, codes, rooms, slots, coded)
    var kinds = List[Int32](length=d, fill=Int32(0))
    var has_cat = _kinds_of(a, q, d, kinds)
    var method = q[unsafe_offset=6]
    var m_max = q[unsafe_offset=7]
    if m_max < 2 or m_max > 256:
        raise Error("ValueError: woe_binning: max_n_prebins must be an integer in [2, 256]")
    var made = _binning_options(a, q, f, labels, d, has_cat, kinds)
    if made > 0:
        m_max = max(made, 2)  # (the caller's prebins: max_n_prebins bounds the ones prebinning_method makes)
    var method_word = method + (SC_MORE if len(kinds) > d else 0)
    var prebin_size = f[unsafe_offset=0]
    if not (prebin_size > 0.0 and prebin_size <= 0.5):
        raise Error("ValueError: woe_binning: min_prebin_size must be in (0, 0.5]")
    var min_prebin = max(Int(ceil(prebin_size * Float64(n))), 1)
    var leaves = m_max
    if method == SC_PREBIN_MDLP and made == 0:
        # max_n_prebins does not bound this method (optbinning's neither): its prebins hold min_prebin records each
        var numeric = False
        for j in range(d):  # small-loop(features: their kinds)
            numeric = numeric or Int(kinds[j]) == SC_KIND_NUMERIC
        if numeric:
            var own = n // min_prebin
            if own > 256:
                raise Error("ValueError: woe_binning: prebinning_method 'mdlp' makes up to 1 / min_prebin_size prebins, and at most "
                            + "256 are held: min_prebin_size must be at least 1/256")
            m_max = max(own, 2) if has_cat == 0 else max(own, m_max)
    var min_nb = 0
    if q[unsafe_offset=8] != 0:
        min_nb = q[unsafe_offset=8]
        if min_nb < 1:
            raise Error("ValueError: woe_binning: min_n_bins must be a positive integer or None")
    var max_nb = m_max
    if q[unsafe_offset=9] != 0:
        var v = q[unsafe_offset=9]
        if v < 1:
            raise Error("ValueError: woe_binning: max_n_bins must be a positive integer or None")
        if min_nb > v:
            raise Error("ValueError: woe_binning: min_n_bins must be <= max_n_bins")
        max_nb = min(v, m_max)
    var min_bin = 0
    var has_min_bin = f[unsafe_offset=1] != 0.0
    if has_min_bin:
        var v = f[unsafe_offset=1]
        if not (v > 0.0 and v <= 0.5):
            raise Error("ValueError: woe_binning: min_bin_size must be in (0, 0.5] or None")
        min_bin = Int(ceil(v * Float64(n)))
    var max_bin = 0
    if f[unsafe_offset=2] != 0.0:
        var v = f[unsafe_offset=2]
        if not (v > 0.0 and v <= 1.0):
            raise Error("ValueError: woe_binning: max_bin_size must be in (0, 1] or None")
        max_bin = Int(ceil(v * Float64(n)))  # (optbinning 1.1.0 binning/binning.py `_fit_optimizer` rounds up)
        if has_min_bin and min_bin > max_bin:
            raise Error("ValueError: woe_binning: min_bin_size must be <= max_bin_size")
    var counts = List[Int](length=4, fill=0)
    for c in range(4):  # small-loop(the four count bounds)
        if q[unsafe_offset=10 + c] != 0:
            var v = q[unsafe_offset=10 + c]
            if v < (0 if c % 2 == 0 else 1):
                raise Error("ValueError: woe_binning: min_bin_n_* must be >= 0 and max_bin_n_* >= 1")
            counts[c] = v
    var trend = q[unsafe_offset=14]
    var diff = f[unsafe_offset=3]
    if not (diff >= 0.0 and diff <= 1.0):
        raise Error("ValueError: woe_binning: min_event_rate_diff must be in [0, 1]")
    var s = q[unsafe_offset=3] if a[unsafe_offset=3] != 0 else 0
    var no_special = List[Float32](length=1, fill=Float32(0.0))
    var special = a[unsafe_offset=3] if s > 0 else Int(no_special.unsafe_ptr())
    var cutoff = f[unsafe_offset=4]
    if cutoff != 0.0 and not (cutoff > 0.0 and cutoff <= 1.0):
        raise Error("ValueError: woe_binning: cat_cutoff must be in (0, 1] or None")
    var cut_words = List[Int32](length=2, fill=Int32(0))  # (each feature's count is the units': a share of its own values)
    _put_word64(cut_words, 0, cutoff)
    var bmax = max_nb
    var oi = sc_oi_stride(bmax)
    var of_ = sc_of_stride(bmax)
    var outi = List[Int32](length=d * oi, fill=Int32(0))
    var outf = List[Float32](length=d * of_, fill=Float32(0.0))
    var cwords = d * n if has_cat != 0 else 1
    var cv = List[Float32](length=cwords, fill=Float32(0.0))
    var cb = List[Int32](length=cwords, fill=Int32(0))
    var x = slots.word(a[unsafe_offset=1], n * d, on_device(q[unsafe_offset=_WB_X_DTYPE]))
    var addresses: List[Int] = [x, coded, Int(kinds.unsafe_ptr()), special,
                                Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr()), Int(cv.unsafe_ptr()),
                                Int(cb.unsafe_ptr())]
    var ints: List[Int] = [n, d, s, method_word, m_max, min_prebin, min_bin, max_bin, min_nb, max_nb, trend, counts[2],
                           counts[0], Int(cut_words[0]), has_cat, counts[3], counts[1], Int(cut_words[1]), leaves]
    # max_pvalue (0: None): two bins are apart when |z| reaches the normal quantile of 1 - max_pvalue / 2 (at 1 every
    # pair does: no test)
    var critical = Float64(sc_ndtri(Float32(0.5 * f[unsafe_offset=7]))) if f[unsafe_offset=7] > 0.0 and f[unsafe_offset=7] < 1.0 else 0.0
    var floats: List[Float64] = [diff, critical * critical, Float64(q[unsafe_offset=15]), f[unsafe_offset=8]]
    _call(table, SC_OP_BIN_FIT, addresses, ints, floats)
    slots.keep()
    _ = rooms^
    _ = len(codes)
    _ = labels.count()
    _fixed_kept(outi, outf, kinds, d, oi, of_)
    if cutoff != 0.0 and made == 0:
        _categories_left(outi, kinds, d, oi)
    _unseen_words(f[unsafe_offset=5], d, of_, outf)
    # PACK. The category stride kept (perf-audit-12): the widest CATEGORICAL feature's category count (the door's
    # rule: a numerical feature's NCAT word is never read). The ragged lists' offsets: model-sized prefix sums.
    var cstride = 0
    var soff = List[Int](length=d + 1, fill=0)
    var coff = List[Int](length=d + 1, fill=0)
    if has_cat != 0:
        cstride = 1
    for j in range(d):  # small-loop(features: their split and category counts, model-sized)
        var cat = Int(kinds[j]) == SC_KIND_CATEGORICAL
        var nc = Int(outi[j * oi + SCO_NCAT]) if cat else 0
        if cat:
            cstride = max(cstride, nc)
        soff[j + 1] = soff[j] + Int(outi[j * oi + SCO_NSPLITS])
        coff[j + 1] = coff[j] + nc
    var rows = sc_rows(bmax)
    var w = _binning_rows(bmax, s, cstride)
    var f_nbins = field_bytes(d, MEMBER_I32)
    var f_nprebins = field_bytes(d, MEMBER_I32)
    var f_nvalid = field_bytes(d, MEMBER_I32)
    var f_tiv = field_bytes(d, MEMBER_F32)
    var f_tjs = field_bytes(d, MEMBER_F32)
    var f_nsplits = field_bytes(d, MEMBER_I32)
    var f_ncat = field_bytes(d, MEMBER_I32)
    var f_count = field_bytes(d * rows, MEMBER_I32)
    var f_event = field_bytes(d * rows, MEMBER_I32)
    var f_nonev = field_bytes(d * rows, MEMBER_I32)
    var f_er = field_bytes(d * rows, MEMBER_F32)
    var f_woe = field_bytes(d * rows, MEMBER_F32)
    var f_iv = field_bytes(d * rows, MEMBER_F32)
    var f_js = field_bytes(d * rows, MEMBER_F32)
    var f_splits = field_bytes(soff[d], MEMBER_F32)
    var f_cats = field_bytes(coff[d], MEMBER_F32)
    var f_catbins = field_bytes(coff[d], MEMBER_I32)
    var f_binning = field_bytes(w * d, MEMBER_F64)
    # one task per feature: its vectors, table rows, list slices and binning column (model-sized words each)
    var words: List[Int] = [d, n, bmax, s, cstride, Int(kinds.unsafe_ptr()), special, Int(outi.unsafe_ptr()),
                            Int(outf.unsafe_ptr()), Int(cv.unsafe_ptr()), Int(cb.unsafe_ptr()),
                            Int(soff.unsafe_ptr()), Int(coff.unsafe_ptr()),
                            _at(f_nbins), _at(f_nprebins), _at(f_nvalid), _at(f_tiv), _at(f_tjs), _at(f_nsplits),
                            _at(f_ncat), _at(f_count), _at(f_event), _at(f_nonev), _at(f_er), _at(f_woe), _at(f_iv),
                            _at(f_js), _at(f_splits), _at(f_cats), _at(f_catbins), _at(f_binning)]
    var at = Int(words.unsafe_ptr())

    def feature(j: Int) {imm at}:
        _bin_pack_feature(j, at)

    host_parallelize(feature, d, 4096 * d)
    _ = len(words)
    _ = len(outf)
    _ = len(cv)
    _ = len(cb)
    _ = len(no_special)
    # the text lists (the door's per-feature words; model-sized)
    var dtypes = List[String]()
    var status = List[String]()
    var trends = List[String]()
    for j in range(d):  # small-loop(features: their words)
        dtypes.append(String("categorical") if Int(kinds[j]) == SC_KIND_CATEGORICAL else String("numerical"))
        var st = Int(outi[j * oi + SCO_STATUS])
        if st == SC_STATUS_OPTIMAL:
            status.append(String("OPTIMAL"))
        elif st == SC_STATUS_INFEASIBLE:
            status.append(String("INFEASIBLE"))
        elif st == SC_STATUS_FEASIBLE:
            status.append(String("FEASIBLE"))
        elif st == SC_STATUS_UNKNOWN:
            status.append(String("UNKNOWN"))
        else:
            status.append(String("NO_VALUES"))
        trends.append(_trend_name(Int(outi[j * oi + SCO_TREND])))
    _ = len(outi)
    _ = len(kinds)
    _ = len(soff)
    _ = len(coff)
    var fields = List[ResultArray]()
    fields.append(field_i64("n_features", d))
    fields.append(field_i64("max_n_bins", bmax))
    fields.append(field_text("dtype", dtypes))
    fields.append(field_vector("n_bins", MEMBER_I32, d, f_nbins^))
    fields.append(field_vector("n_prebins", MEMBER_I32, d, f_nprebins^))
    fields.append(field_vector("n_valid", MEMBER_I32, d, f_nvalid^))
    fields.append(field_vector("splits", MEMBER_F32, soff[d], f_splits^))
    fields.append(field_vector("n_splits", MEMBER_I32, d, f_nsplits^))
    fields.append(field_vector("categories", MEMBER_F32, coff[d], f_cats^))
    fields.append(field_vector("category_bins", MEMBER_I32, coff[d], f_catbins^))
    fields.append(field_vector("n_categories", MEMBER_I32, d, f_ncat^))
    fields.append(field_text("status", status))
    fields.append(field_text("monotonic_trend", trends))
    fields.append(field_matrix("count", MEMBER_I32, d, rows, f_count^))
    fields.append(field_matrix("event", MEMBER_I32, d, rows, f_event^))
    fields.append(field_matrix("non_event", MEMBER_I32, d, rows, f_nonev^))
    fields.append(field_matrix("event_rate", MEMBER_F32, d, rows, f_er^))
    fields.append(field_matrix("woe", MEMBER_F32, d, rows, f_woe^))
    fields.append(field_matrix("iv", MEMBER_F32, d, rows, f_iv^))
    fields.append(field_matrix("js", MEMBER_F32, d, rows, f_js^))
    fields.append(field_vector("total_iv", MEMBER_F32, d, f_tiv^))
    fields.append(field_vector("total_js", MEMBER_F32, d, f_tjs^))
    fields.append(field_matrix("_binning", MEMBER_F64, w, d, f_binning^))
    return fields_mint(fields^)


def _bin_pack_feature(j: Int, at: Int):
    """Feature j's PACK of woe_binning (bindings/prep_scorecard_native_door.mojo `_woe_binning` PACK, one feature):
    `at` the word list _woe_binning builds (d, n, bmax, s, cstride, kinds, special, outi, outf, cv, cb, soff, coff,
    then the field buffers at 13 .. 30)."""
    var p = _IP(unsafe_from_address=at)
    var d = p[unsafe_offset=0]
    var n = p[unsafe_offset=1]
    var bmax = p[unsafe_offset=2]
    var s = p[unsafe_offset=3]
    var cstride = p[unsafe_offset=4]
    var kinds = _I32P(unsafe_from_address=p[unsafe_offset=5])
    var special = _F32P(unsafe_from_address=p[unsafe_offset=6])
    var rows = sc_rows(bmax)
    var oi = sc_oi_stride(bmax)
    var of_ = sc_of_stride(bmax)
    var hi = _I32P(unsafe_from_address=p[unsafe_offset=7]).unsafe_offset(j * oi)
    var hf = _F32P(unsafe_from_address=p[unsafe_offset=8]).unsafe_offset(j * of_)
    var cvp = _F32P(unsafe_from_address=p[unsafe_offset=9]).unsafe_offset(j * n)
    var cbp = _I32P(unsafe_from_address=p[unsafe_offset=10]).unsafe_offset(j * n)
    var s0 = _IP(unsafe_from_address=p[unsafe_offset=11])[unsafe_offset=j]
    var c0 = _IP(unsafe_from_address=p[unsafe_offset=12])[unsafe_offset=j]
    var nsp = Int(hi[unsafe_offset=SCO_NSPLITS])
    var cat = Int(kinds[unsafe_offset=j]) == SC_KIND_CATEGORICAL
    var nc = Int(hi[unsafe_offset=SCO_NCAT]) if cat else 0
    # the [d] vectors
    _I32P(unsafe_from_address=p[unsafe_offset=13])[unsafe_offset=j] = hi[unsafe_offset=SCO_NBINS]
    _I32P(unsafe_from_address=p[unsafe_offset=14])[unsafe_offset=j] = hi[unsafe_offset=SCO_NPREBINS]
    _I32P(unsafe_from_address=p[unsafe_offset=15])[unsafe_offset=j] = hi[unsafe_offset=SCO_NVALID]
    _F32P(unsafe_from_address=p[unsafe_offset=16])[unsafe_offset=j] = hf[unsafe_offset=SCF_IV]
    _F32P(unsafe_from_address=p[unsafe_offset=17])[unsafe_offset=j] = hf[unsafe_offset=SCF_JS]
    _I32P(unsafe_from_address=p[unsafe_offset=18])[unsafe_offset=j] = Int32(nsp)
    _I32P(unsafe_from_address=p[unsafe_offset=19])[unsafe_offset=j] = Int32(nc)
    # the tables, Python's (n_features, max_n_bins + 3): row j
    var pc = _I32P(unsafe_from_address=p[unsafe_offset=20]).unsafe_offset(j * rows)
    var pe = _I32P(unsafe_from_address=p[unsafe_offset=21]).unsafe_offset(j * rows)
    var pn = _I32P(unsafe_from_address=p[unsafe_offset=22]).unsafe_offset(j * rows)
    var per = _F32P(unsafe_from_address=p[unsafe_offset=23]).unsafe_offset(j * rows)
    var pw = _F32P(unsafe_from_address=p[unsafe_offset=24]).unsafe_offset(j * rows)
    var pi = _F32P(unsafe_from_address=p[unsafe_offset=25]).unsafe_offset(j * rows)
    var pj = _F32P(unsafe_from_address=p[unsafe_offset=26]).unsafe_offset(j * rows)
    for r in range(rows):  # this feature's table rows
        pc[unsafe_offset=r] = hi[unsafe_offset=SCO_HEAD + 3 * r]
        pe[unsafe_offset=r] = hi[unsafe_offset=SCO_HEAD + 3 * r + 1]
        pn[unsafe_offset=r] = hi[unsafe_offset=SCO_HEAD + 3 * r + 2]
        per[unsafe_offset=r] = hf[unsafe_offset=SCF_HEAD + bmax + 4 * r]
        pw[unsafe_offset=r] = hf[unsafe_offset=SCF_HEAD + bmax + 4 * r + 1]
        pi[unsafe_offset=r] = hf[unsafe_offset=SCF_HEAD + bmax + 4 * r + 2]
        pj[unsafe_offset=r] = hf[unsafe_offset=SCF_HEAD + bmax + 4 * r + 3]
    # this feature's splits, categories and their bins: its slices of the concatenated lists
    var ps = _F32P(unsafe_from_address=p[unsafe_offset=27]).unsafe_offset(s0)
    for i in range(nsp):  # this feature's splits
        ps[unsafe_offset=i] = hf[unsafe_offset=SCF_HEAD + i]
    var kv = _F32P(unsafe_from_address=p[unsafe_offset=28]).unsafe_offset(c0)
    var kb = _I32P(unsafe_from_address=p[unsafe_offset=29]).unsafe_offset(c0)
    for c in range(nc):  # this feature's categories
        kv[unsafe_offset=c] = cvp[unsafe_offset=c]
        kb[unsafe_offset=c] = cbp[unsafe_offset=c]
    # the binning column (module note)
    var m = _FP(unsafe_from_address=p[unsafe_offset=30])
    var sp = max(s, 1)
    var cw = max(cstride, 1)
    m[unsafe_offset=0 * d + j] = SC_FN_BINNING_TAG
    m[unsafe_offset=1 * d + j] = Float64(bmax)
    m[unsafe_offset=2 * d + j] = Float64(s)
    m[unsafe_offset=3 * d + j] = Float64(cstride)
    m[unsafe_offset=4 * d + j] = Float64(Int(kinds[unsafe_offset=j]))
    for k in range(sp):  # the special codes (every column holds them)
        m[unsafe_offset=(SC_FN_BINNING_HEAD + k) * d + j] = Float64(special[unsafe_offset=k]) if k < s else 0.0
    var base_i = SC_FN_BINNING_HEAD + sp
    for i in range(oi):  # this feature's table int words
        m[unsafe_offset=(base_i + i) * d + j] = Float64(Int(hi[unsafe_offset=i]))
    var base_f = base_i + oi
    for i in range(of_):  # this feature's table float words
        m[unsafe_offset=(base_f + i) * d + j] = Float64(hf[unsafe_offset=i])
    var base_c = base_f + of_
    var base_b = base_c + cw
    for c in range(cw):  # this feature's categories and their bins
        m[unsafe_offset=(base_c + c) * d + j] = Float64(cvp[unsafe_offset=c]) if c < nc else 0.0
        m[unsafe_offset=(base_b + c) * d + j] = Float64(Int(cbp[unsafe_offset=c])) if c < nc else 0.0


# ---- woe_transform
#
# a  1 X (f32 n x d), 2 binning (f64 w x d)
# ints 0 n, 1 d, 2 w, 3 metric code, 4 X's rank (rank_pack), 5 metric_special is 'empirical' (the union's spelling
#    form: nonzero), 6 metric_missing is 'empirical', 7 X's dtype word (lane w911: its device bit);
#    floats 0 metric_special, 1 metric_missing (their numbers)
# RESULT (minted): the float32 metric (metric 'woe' / 'event_rate') or the int32 rows ('indices') in X's shape: (n,)
#    for a 1-D X, (n, d) for a 2-D one (the door's `shape`), one field named "transformed" / "indices"


def _woe_transform(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises -> Int:
    var fn_name = String("woe_transform")
    var bn = _bin_read(a[unsafe_offset=2], q[unsafe_offset=2], q[unsafe_offset=1], fn_name)
    var metric = q[unsafe_offset=3]
    var consts = List[Float64](length=2, fill=0.0)
    var given = List[Int](length=2, fill=1)
    for c in range(2):  # small-loop(metric_special, metric_missing)
        if q[unsafe_offset=5 + c] != 0:
            given[c] = 0  # 'empirical': the bin's own metric
        else:
            consts[c] = f[unsafe_offset=c]
    var rows = q[unsafe_offset=0]
    var indices = metric == SC_METRIC_INDICES
    if indices:
        _unseen_index(bn, False)
    var dtype = MEMBER_I32 if indices else MEMBER_F32
    # lane w911: X lent on the device: read there, and the answer is a device field of the RESULT
    var words = rows * bn.d
    var there = on_device(q[unsafe_offset=7]) and words > 0
    var slots = LentSlots()
    var x = slots.word(a[unsafe_offset=1], words, there)
    var answers = LentAnswers(there)
    var data = field_bytes(0 if there else words, dtype)
    var dst = slots.word(answers.alloc(4 * words), words, True) if there else _at(data)
    var fa = 0 if indices else dst
    var ia = dst if indices else 0
    var addresses: List[Int] = [x, Int(bn.kinds.unsafe_ptr()), Int(bn.special.unsafe_ptr()),
                                Int(bn.bi.unsafe_ptr()), Int(bn.bf.unsafe_ptr()), Int(bn.cv.unsafe_ptr()),
                                Int(bn.cb.unsafe_ptr()), 0, fa, ia]
    var ints: List[Int] = [rows, bn.d, bn.s, bn.bmax, bn.cstride, metric, given[0], given[1]]
    var floats: List[Float64] = [consts[0], consts[1], 0.0]
    _call(table, SC_OP_BIN_APPLY, addresses, ints, floats)
    _ = bn.d
    slots.keep()
    var name = String("indices") if indices else String("transformed")
    var fields = List[ResultArray]()
    if there:
        var shape: List[Int] = [rows]
        if q[unsafe_offset=4] != 1:
            shape.append(bn.d)
        fields.append(answers.field(0, name^, dtype, shape))
    elif q[unsafe_offset=4] == 1:
        fields.append(field_vector(name, dtype, rows, data^))
    else:
        fields.append(field_matrix(name, dtype, rows, bn.d, data^))
    return fields_mint(fields^)


# ---- select_features_by_iv
#
# a  1 binning (f64 w x d), outputs 2 indices (i32, data: bound d), 3 sizes (1 i64: the count)
# ints 0 w, 1 d, 2 top, 3 the capacity of output 2, 4 top's absent-value flag, 5 max_iv's; floats 0 min_iv, 1 max_iv


def _select_by_iv(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises:
    var fn_name = String("select_features_by_iv")
    var bn = _bin_read(a[unsafe_offset=1], q[unsafe_offset=0], q[unsafe_offset=1], fn_name)
    var lo = f[unsafe_offset=0]
    var has_hi = q[unsafe_offset=5] != 0
    var hi = f[unsafe_offset=1] if has_hi else 0.0
    var top = bn.d
    if q[unsafe_offset=4] != 0:
        top = q[unsafe_offset=2]
        if top < 1:
            raise Error("ValueError: select_features_by_iv: top must be a positive integer or None")
    var order = List[Int32](length=max(bn.d, 1), fill=Int32(0))
    var kept = List[Int32](length=1, fill=Int32(0))
    var addresses: List[Int] = [Int(bn.bf.unsafe_ptr()), Int(order.unsafe_ptr()), Int(kept.unsafe_ptr())]
    var ints: List[Int] = [bn.d, bn.bmax, Int(has_hi), Int(bitcast[DType.int64](lo)), Int(bitcast[DType.int64](hi))]
    _call(table, SC_OP_IV_SELECT, addresses, ints, List[Float64]())
    var count = min(Int(kept[0]), top)
    _capacity(count, q[unsafe_offset=3], "select_features_by_iv's indices")
    if count > 0:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=a[unsafe_offset=2]), src=_I32P(unsafe_from_address=Int(order.unsafe_ptr())),
                      count=count)
    _put_i64(a[unsafe_offset=3], count)
    _ = len(order)
    _ = len(kept)
    _ = bn.d


# ---- scorecard_points
#
# a  1 binning (f64 w x d), 2 coef (f32 r or r x c), 3 intercept (binary64 elements, lent), 4 scaling_method_params'
#    values (binary64; 0: None), 5 their keys (UTF-8, "\x1f"-joined; S-DICT)
# ints 0 w, 1 d, 2 r, 3 c, 4 the intercept's element count, 5 scaling_method (0 None, 1 'pdo_odds', 2 'min_max'),
#    6 the params' count, 7 their keys' byte length, 8 intercept_based, 9 reverse_scorecard, 10 rounding, 11 coef's
#    rank (rank_pack), 12 metric_special is 'empirical', 13 metric_missing is
# floats 0 metric_special, 1 metric_missing (their numbers)
# RESULT (minted): points (float32 (d, max_n_bins + 3)), factor, offset, min_log_odds, max_log_odds,
#    intercept_points (float64), scaling_method (TEXT: one value, none for None), _points (float64, module note)


def _dict_value(keys_at: Int, keys_length: Int, values_at: Int, count: Int, key: String,
                mut found: Bool) -> Float64:
    """The value of `key` in a DICT lent as its "\\x1f"-joined UTF-8 keys and its binary64 values (S-DICT); `found`
    False when absent. A model-sized scan of the caller's few keys."""
    found = False
    if keys_at == 0 or values_at == 0:
        return 0.0
    var bytes = _U8P(unsafe_from_address=keys_at)
    var start = 0
    var index = 0
    for i in range(keys_length + 1):  # small-loop(the dict's key bytes)
        if i == keys_length or bytes[unsafe_offset=i] == UInt8(0x1F):
            if index < count and _item_is(bytes, start, i, key):
                found = True
                return _FP(unsafe_from_address=values_at)[unsafe_offset=index]
            index += 1
            start = i + 1
    return 0.0


def _dict_word(keys_at: Int, keys_length: Int, key: String) -> String:
    """The TEXT value of `key` in a DICT `_dict_value` reads: past the keys' bytes stand "\\x1e" and the values' texts, joined by
    "\\x1f" and ended by a NUL (core/function_call.mojo); "" for a number or a key that is absent."""
    var word = String("")
    if keys_at == 0:
        return word^
    var bytes = _U8P(unsafe_from_address=keys_at)
    if bytes[unsafe_offset=keys_length] != UInt8(0x1E):
        return word^
    var at = -1
    var start = 0
    var index = 0
    for i in range(keys_length + 1):  # small-loop(the dict's key bytes)
        if i == keys_length or bytes[unsafe_offset=i] == UInt8(0x1F):
            if _item_is(bytes, start, i, key):
                at = index
            index += 1
            start = i + 1
    var i = keys_length + 1
    var item = 0
    while bytes[unsafe_offset=i] != UInt8(0):  # small-loop(the dict's value texts)
        if bytes[unsafe_offset=i] == UInt8(0x1F):
            item += 1
        elif item == at:
            word += chr(Int(bytes[unsafe_offset=i]))
        i += 1
    return word^


def _points(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises -> Int:
    var fn_name = String("scorecard_points")
    var bn = _bin_read(a[unsafe_offset=1], q[unsafe_offset=0], q[unsafe_offset=1], fn_name)
    var r = q[unsafe_offset=2]
    var c = q[unsafe_offset=3]
    # the door: `coef.rows * coef.cols != d or (coef.ndim == 2 and coef.rows != 1)` (a (d, 1) column is refused)
    if r * c != bn.d or (q[unsafe_offset=11] == 2 and r != 1):
        raise Error("ValueError: scorecard_points: coef must hold one coefficient per binned feature (" + String(bn.d)
                    + "), as an (n_features,) or (1, n_features) array")
    if q[unsafe_offset=4] != 1 or a[unsafe_offset=3] == 0:
        raise Error("ValueError: scorecard_points: intercept must be a number or a one-element array")
    var icpt = _FP(unsafe_from_address=a[unsafe_offset=3])[unsafe_offset=0]
    # the schema's codes: None 0 (an enum packs nothing for None), 'pdo_odds' 1, 'min_max' 2
    var method = SC_SCALE_NONE if q[unsafe_offset=5] == 0 else (SC_SCALE_PDO_ODDS if q[unsafe_offset=5] == 1 else SC_SCALE_MIN_MAX)
    var has_params = a[unsafe_offset=4] != 0
    var pdo = 0.0
    var odds = 1.0
    var pts0 = 0.0
    var smin = 0.0
    var smax = 0.0
    if method == SC_SCALE_NONE and has_params:
        raise Error("ValueError: scorecard_points: scaling_method_params needs a scaling_method")
    if method == SC_SCALE_PDO_ODDS:
        pdo = 20.0
        odds = 50.0
        pts0 = 600.0
        if has_params:
            var found = False
            var v = _dict_value(a[unsafe_offset=5], q[unsafe_offset=7], a[unsafe_offset=4], q[unsafe_offset=6], "pdo", found)
            if found:
                pdo = v
            v = _dict_value(a[unsafe_offset=5], q[unsafe_offset=7], a[unsafe_offset=4], q[unsafe_offset=6], "odds", found)
            if found:
                odds = v
            v = _dict_value(a[unsafe_offset=5], q[unsafe_offset=7], a[unsafe_offset=4], q[unsafe_offset=6], "scorecard_points", found)
            if found:
                pts0 = v
        if not (pdo > 0.0) or not (odds > 0.0):
            raise Error("ValueError: scorecard_points: pdo and odds must be positive")
    elif method == SC_SCALE_MIN_MAX:
        var has_min = False
        var has_max = False
        smin = _dict_value(a[unsafe_offset=5], q[unsafe_offset=7], a[unsafe_offset=4], q[unsafe_offset=6], "min", has_min)
        smax = _dict_value(a[unsafe_offset=5], q[unsafe_offset=7], a[unsafe_offset=4], q[unsafe_offset=6], "max", has_max)
        if not has_params or not has_min or not has_max:
            raise Error("ValueError: scorecard_points: min_max scaling needs scaling_method_params "
                        + "{'min': ..., 'max': ...}")
        if not (smin < smax):
            raise Error("ValueError: scorecard_points: min must be < max")
    var rows = sc_rows(bn.bmax)
    var d = bn.d
    # metric_special and metric_missing stand for the two rows' weights of evidence before anything reads them (optbinning 1.1.0
    # scorecard/scorecard.py `_fit`: the scaling's range and intercept_based read them too): written into this call's own copy
    # of the table, so every column's points are one body's
    for row in range(2):  # small-loop(the special row, the missing row)
        if q[unsafe_offset=12 + row] == 0:
            for j in range(d):  # small-loop(features)
                bn.bf[j * sc_of_stride(bn.bmax) + SCF_HEAD + bn.bmax + 4 * (bn.bmax + row) + 1] = Float32(f[unsafe_offset=row])
    var f_points = field_bytes(d * rows, MEMBER_F32)
    var scale = List[Float32](length=5, fill=Float32(0.0))
    var addresses: List[Int] = [Int(bn.kinds.unsafe_ptr()), Int(bn.bi.unsafe_ptr()), Int(bn.bf.unsafe_ptr()), a[unsafe_offset=2],
                                _at(f_points), Int(scale.unsafe_ptr())]
    var ints: List[Int] = [d, bn.bmax, method, q[unsafe_offset=8], q[unsafe_offset=9], q[unsafe_offset=10]]
    var floats: List[Float64] = [icpt, pdo, odds, pts0, smin, smax]
    _call(table, SC_OP_POINTS, addresses, ints, floats)
    # the points matrix (module note): (6 + rows) x d, column per feature (model-sized: d x rows words)
    var f_matrix = field_bytes((SC_FN_POINTS_HEAD + rows) * d, MEMBER_F64)
    var m = _FP(unsafe_from_address=_at(f_matrix))
    var pts = _F32P(unsafe_from_address=_at(f_points))
    for j in range(d):  # small-loop(features: one column of model-sized words each)
        m[unsafe_offset=j] = SC_FN_POINTS_TAG
        for k in range(5):  # small-loop(the five scale words)
            m[unsafe_offset=(1 + k) * d + j] = Float64(scale[k])
        for i in range(rows):  # small-loop(this feature's points)
            m[unsafe_offset=(SC_FN_POINTS_HEAD + i) * d + j] = Float64(pts[unsafe_offset=j * rows + i])
    var given = List[String]()
    if method == SC_SCALE_PDO_ODDS:
        given.append(String("pdo_odds"))
    elif method == SC_SCALE_MIN_MAX:
        given.append(String("min_max"))
    var fields = List[ResultArray]()
    fields.append(field_matrix("points", MEMBER_F32, d, rows, f_points^))
    fields.append(field_f64("factor", Float64(scale[0])))
    fields.append(field_f64("offset", Float64(scale[1])))
    fields.append(field_f64("min_log_odds", Float64(scale[2])))
    fields.append(field_f64("max_log_odds", Float64(scale[3])))
    fields.append(field_f64("intercept_points", Float64(scale[4])))
    fields.append(field_text("scaling_method", given))
    fields.append(field_matrix("_points", MEMBER_F64, SC_FN_POINTS_HEAD + rows, d, f_matrix^))
    _ = len(scale)
    _ = bn.d
    return fields_mint(fields^)


# ---- scorecard_score
#
# a  1 X (f32 n x d), 2 binning (f64 w x d), 3 points (f64 p x e: scorecard_points' _points), output 4 the scores (f32 n)
# ints 0 n, 1 d, 2 w, 3 p, 4 e, 5 X's dtype word (lane w911: its device bit says X lies in device memory; address 4 is
#    then 0 when the caller gave no dst, and the scores are the device field "score" of the RESULT minted here)


def _score(a: _IP, q: _IP, table: NativeDescriptorCall) raises -> Int:
    var fn_name = String("scorecard_score")
    var bn = _bin_read(a[unsafe_offset=2], q[unsafe_offset=2], q[unsafe_offset=1], fn_name)
    var rows = sc_rows(bn.bmax)
    var pm = _FP(unsafe_from_address=a[unsafe_offset=3])
    var p = q[unsafe_offset=3]
    var e = q[unsafe_offset=4]
    if p < 1 or e < 1 or pm[unsafe_offset=0] != SC_FN_POINTS_TAG:
        raise Error("TypeError: scorecard_score: points must be the dict scorecard_points returned")
    if p != SC_FN_POINTS_HEAD + rows or e != bn.d:
        raise Error("ValueError: scorecard_score: points do not belong to this binning")
    _unseen_index(bn, True)
    var d = bn.d
    var points = List[Float32](length=d * rows, fill=Float32(0.0))
    for j in range(d):  # small-loop(features: the points table back to float32, model-sized)
        for i in range(rows):  # small-loop(this feature's points)
            points[j * rows + i] = Float32(pm[unsafe_offset=(SC_FN_POINTS_HEAD + i) * e + j])
    var base_pts = Float64(Float32(pm[unsafe_offset=5 * e]))
    var n = q[unsafe_offset=0]
    var lent = on_device(q[unsafe_offset=5])
    var slots = LentSlots()
    var x = slots.word(a[unsafe_offset=1], n * d, lent)
    var minted = lent and a[unsafe_offset=4] == 0
    var there = minted and n > 0
    var answers = LentAnswers(there)
    var dst = slots.word(answers.alloc(4 * n), n, True) if there else a[unsafe_offset=4]
    var addresses: List[Int] = [x, Int(bn.kinds.unsafe_ptr()), Int(bn.special.unsafe_ptr()),
                                Int(bn.bi.unsafe_ptr()), Int(bn.bf.unsafe_ptr()), Int(bn.cv.unsafe_ptr()),
                                Int(bn.cb.unsafe_ptr()), Int(points.unsafe_ptr()), dst, 0]
    var ints: List[Int] = [q[unsafe_offset=0], d, bn.s, bn.bmax, bn.cstride, SC_METRIC_SCORE, 1, 1]
    var floats: List[Float64] = [0.0, 0.0, base_pts]
    _call(table, SC_OP_BIN_APPLY, addresses, ints, floats)
    _ = len(points)
    _ = bn.d
    slots.keep()
    if not minted:
        return 0
    var fields = List[ResultArray]()
    if there:
        fields.append(answers.field(0, String("score"), MEMBER_F32, [n]))
    else:
        fields.append(field_vector("score", MEMBER_F32, 0, field_bytes(0, MEMBER_F32)))
    return fields_mint(fields^)


# ---- population_stability_index / characteristic_stability_index
#
# a  1 expected (f32 ne x d), 2 actual (f32 na x da), 3 bins as interior edges (binary64 elements, lent by the union's
#    array form; 0: bins is an integer)
# ints 0 ne, 1 d, 2 na, 3 da, 4 the edges' element count (aux_counts), 5 strategy (SC_PSI_*), 6 expected's rank,
#    7 actual's rank (rank_pack), 8 and 9 expected's and actual's dtype words (lane w911); floats 0 eps,
#    1 bins as an integer (the union's int form)
# RESULT (minted). PSI: psi (float64), edges (float32 [n_edges]), then per bin, the missing bin last,
#    expected_count, actual_count (int32), expected_pct, actual_pct, contribution (float32) [n_bins + 1].
#    CSI: csi (float32 [d]), n_bins (int32 [d]), edges (float32: the columns' interior edges concatenated, column j's
#    n_bins[j] - 1 of them: Python's list), and the per-bin tables (d, bins + 1) (rows past a column's bins 0)


def _stability(columns: Bool, a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises -> Int:
    var fn_name = String("characteristic_stability_index") if columns else String("population_stability_index")
    var ne = q[unsafe_offset=0]
    var d = q[unsafe_offset=1]
    var na = q[unsafe_offset=2]
    var da = q[unsafe_offset=3]
    if ne < 1 or d < 1:
        raise Error("ValueError: " + fn_name + ": expected must not be empty")
    if na < 1 or da < 1:
        raise Error("ValueError: " + fn_name + ": actual must not be empty")
    # the door's rank rules, on the ranks the caller gave (a (n, 1) matrix is 2-D)
    if columns:
        if q[unsafe_offset=6] != 2 or q[unsafe_offset=7] != 2 or d != da:
            raise Error("ValueError: characteristic_stability_index: expected and actual must be 2-D with the same "
                        + "columns")
    elif q[unsafe_offset=6] != 1 or q[unsafe_offset=7] != 1:
        raise Error("ValueError: population_stability_index: expected and actual must be 1-D; use "
                    + "characteristic_stability_index for columns")
    var method = q[unsafe_offset=5]
    var nb = 10
    var ngiven = 0
    var edges32 = List[Float32](length=1, fill=Float32(0.0))
    if a[unsafe_offset=3] == 0:
        nb = Int(f[unsafe_offset=1])
        if nb < 2:
            raise Error("ValueError: " + fn_name + ": bins must be an integer >= 2 or 1-D interior edges")
    else:
        # the door's `_matrix(bins, ..., finite=True)` read as float32 words, then nb = edges + 1, SC_PSI_GIVEN
        ngiven = q[unsafe_offset=4]
        if ngiven < 1:
            raise Error("ValueError: " + fn_name + ": bins must not be empty")
        edges32 = List[Float32](length=ngiven, fill=Float32(0.0))
        var src = _FP(unsafe_from_address=a[unsafe_offset=3])
        for k in range(ngiven):  # small-loop(the caller's edges: model-sized)
            var v = src[unsafe_offset=k]
            if not (v == v and v - v == 0.0):
                raise Error("ValueError: " + fn_name + ": bins must be finite")
            edges32[k] = Float32(v)
        nb = ngiven + 1
        method = SC_PSI_GIVEN
    var eps = f[unsafe_offset=0]
    if not (eps > 0.0 and eps < 1.0):
        raise Error("ValueError: " + fn_name + ": eps must be in (0, 1)")
    var oi_s = sc_psi_oi_stride(nb)
    var of_s = sc_psi_of_stride(nb)
    var outi = List[Int32](length=d * oi_s, fill=Int32(0))
    var outf = List[Float32](length=d * of_s, fill=Float32(0.0))
    var slots = LentSlots()  # (lane w911: a sample lent on the device, read there)
    var expected = slots.word(a[unsafe_offset=1], ne * d, on_device(q[unsafe_offset=8]))
    var actual = slots.word(a[unsafe_offset=2], na * d, on_device(q[unsafe_offset=9]))
    var addresses: List[Int] = [expected, actual, Int(edges32.unsafe_ptr()), Int(outi.unsafe_ptr()),
                                Int(outf.unsafe_ptr())]
    var ints: List[Int] = [ne, na, d, nb, method, ngiven]
    var floats: List[Float64] = [eps]
    _call(table, SC_OP_PSI, addresses, ints, floats)
    slots.keep()
    _ = len(edges32)
    for j in range(d):  # small-loop(columns: the status words)
        if Int(outi[j * oi_s + 1]) != 0:
            raise Error("ValueError: " + fn_name + ": bins edges must be strictly increasing")
    var fields = List[ResultArray]()
    if not columns:
        var n_edges = Int(outi[0])
        var nbins = n_edges + 1
        var f_edges = field_bytes(n_edges, MEMBER_F32)
        var f_ec = field_bytes(nbins + 1, MEMBER_I32)
        var f_ac = field_bytes(nbins + 1, MEMBER_I32)
        var f_ep = field_bytes(nbins + 1, MEMBER_F32)
        var f_ap = field_bytes(nbins + 1, MEMBER_F32)
        var f_co = field_bytes(nbins + 1, MEMBER_F32)
        var pe = _F32P(unsafe_from_address=_at(f_edges))
        for k in range(n_edges):  # small-loop(the edges)
            pe[unsafe_offset=k] = outf[4 + k]
        var pec = _I32P(unsafe_from_address=_at(f_ec))
        var pac = _I32P(unsafe_from_address=_at(f_ac))
        var pep = _F32P(unsafe_from_address=_at(f_ep))
        var pap = _F32P(unsafe_from_address=_at(f_ap))
        var pco = _F32P(unsafe_from_address=_at(f_co))
        for r in range(nbins + 1):  # small-loop(bins: the nbins bins, then the missing row)
            var src = r if r < nbins else nb
            pec[unsafe_offset=r] = outi[2 + src]
            pac[unsafe_offset=r] = outi[2 + (nb + 1) + src]
            pep[unsafe_offset=r] = outf[4 + nb + src]
            pap[unsafe_offset=r] = outf[4 + nb + (nb + 1) + src]
            pco[unsafe_offset=r] = outf[4 + nb + 2 * (nb + 1) + src]
        fields.append(field_f64("psi", Float64(outf[0])))
        fields.append(field_vector("edges", MEMBER_F32, n_edges, f_edges^))
        fields.append(field_vector("expected_count", MEMBER_I32, nbins + 1, f_ec^))
        fields.append(field_vector("actual_count", MEMBER_I32, nbins + 1, f_ac^))
        fields.append(field_vector("expected_pct", MEMBER_F32, nbins + 1, f_ep^))
        fields.append(field_vector("actual_pct", MEMBER_F32, nbins + 1, f_ap^))
        fields.append(field_vector("contribution", MEMBER_F32, nbins + 1, f_co^))
        _ = len(outi)
        _ = len(outf)
        return fields_mint(fields^)
    var total = 0
    for j in range(d):  # small-loop(columns: their edge counts)
        total += Int(outi[j * oi_s])
    var w = nb + 1
    var f_csi = field_bytes(d, MEMBER_F32)
    var f_nb = field_bytes(d, MEMBER_I32)
    var f_edges = field_bytes(total, MEMBER_F32)
    var f_ec = field_bytes(d * w, MEMBER_I32)
    var f_ac = field_bytes(d * w, MEMBER_I32)
    var f_ep = field_bytes(d * w, MEMBER_F32)
    var f_ap = field_bytes(d * w, MEMBER_F32)
    var f_co = field_bytes(d * w, MEMBER_F32)
    var pcs = _F32P(unsafe_from_address=_at(f_csi))
    var pnb = _I32P(unsafe_from_address=_at(f_nb))
    var pe = _F32P(unsafe_from_address=_at(f_edges))
    var pec = _I32P(unsafe_from_address=_at(f_ec))
    var pac = _I32P(unsafe_from_address=_at(f_ac))
    var pep = _F32P(unsafe_from_address=_at(f_ep))
    var pap = _F32P(unsafe_from_address=_at(f_ap))
    var pco = _F32P(unsafe_from_address=_at(f_co))
    var at = 0
    for j in range(d):  # small-loop(columns: the tables, model-sized)
        var hi = j * oi_s
        var hf = j * of_s
        pcs[unsafe_offset=j] = outf[hf]
        var n_edges = Int(outi[hi])
        pnb[unsafe_offset=j] = Int32(n_edges + 1)
        for k in range(n_edges):  # small-loop(this column's edges)
            pe[unsafe_offset=at + k] = outf[hf + 4 + k]
        at += n_edges
        for r in range(w):  # small-loop(bins: Python's row j)
            pec[unsafe_offset=j * w + r] = outi[hi + 2 + r]
            pac[unsafe_offset=j * w + r] = outi[hi + 2 + w + r]
            pep[unsafe_offset=j * w + r] = outf[hf + 4 + nb + r]
            pap[unsafe_offset=j * w + r] = outf[hf + 4 + nb + w + r]
            pco[unsafe_offset=j * w + r] = outf[hf + 4 + nb + 2 * w + r]
    _ = len(outi)
    _ = len(outf)
    fields.append(field_vector("csi", MEMBER_F32, d, f_csi^))
    fields.append(field_vector("n_bins", MEMBER_I32, d, f_nb^))
    fields.append(field_vector("edges", MEMBER_F32, total, f_edges^))
    fields.append(field_matrix("expected_count", MEMBER_I32, d, w, f_ec^))
    fields.append(field_matrix("actual_count", MEMBER_I32, d, w, f_ac^))
    fields.append(field_matrix("expected_pct", MEMBER_F32, d, w, f_ep^))
    fields.append(field_matrix("actual_pct", MEMBER_F32, d, w, f_ap^))
    fields.append(field_matrix("contribution", MEMBER_F32, d, w, f_co^))
    return fields_mint(fields^)


# ---- ks_2samp
#
# a  1 data1, 2 data2 (f32, any rank), 3 alternative (UTF-8, lent), 4 axis's sequence (f64)
# ints 0 axis's sequence count, 1 axis's form (0 None, 2 an int, 3 a sequence), 4 the alternative's byte length, 5 method
#    (SC_KS_*), 6 axis, 7 nan_policy (0 propagate, 1 raise, 2 omit), 8 keepdims, 2 and 3 the samples' dtype words, 10 data1's rank, 11 .. 18 its extents,
#    19 data2's rank, 20 .. 27 its extents
# RESULT (minted): SciPy's KstestResult fields: statistic, pvalue, statistic_location (float64 numbers) and
#    statistic_sign (int64) for one test; float32 / int32 arrays (a value a test, SciPy's shape) where the answer has
#    axes (x_prep/scorecard_table.mojo ks_two_sample_plan)


def _alternative(at: Int, length: Int) raises -> Int:
    """SciPy _stats_py.py:8047-8048 (the door's rule): the first letter, any case, names the alternative."""
    var first = Int(_U8P(unsafe_from_address=at)[unsafe_offset=0]) if (at != 0 and length > 0) else 0
    if first >= 65 and first <= 90:
        first += 32
    if first == 116:  # t
        return SC_KS_TWO_SIDED
    if first == 103:  # g
        return SC_KS_GREATER
    if first == 108:  # l
        return SC_KS_LESS
    raise Error("ValueError: ks_2samp: alternative must be 'two-sided', 'less' or 'greater'")


def _ks_2samp(a: _IP, q: _IP, table: NativeDescriptorCall) raises -> Int:
    var alternative = _alternative(a[unsafe_offset=3], q[unsafe_offset=4])
    var x = fn_array(a, q, 1, 10, -1)
    var y = fn_array(a, q, 2, 19, -1)
    if not x.given() or x.count() < 1:
        raise Error("ValueError: ks_2samp: data1 must not be empty")
    if not y.given() or y.count() < 1:
        raise Error("ValueError: ks_2samp: data2 must not be empty")
    var form = fn_word_int(q, 1)
    var axes = List[Int]()
    if form == 3:
        axes = _axes_named(fn_numbers(a[unsafe_offset=4], q[unsafe_offset=0]))
    elif form != 0:
        axes.append(fn_word_int(q, 6))
    var plan = ks_two_sample_plan(x.dims, y.dims, form == 0, axes, alternative, q[unsafe_offset=5], q[unsafe_offset=7] == 2, q[unsafe_offset=8] != 0, "ks_2samp")
    var d = plan.d
    var lines = plan.words[7] != 0
    if on_device(q[unsafe_offset=2]) or on_device(q[unsafe_offset=3]):
        # (lane w1280: a sample lent on the device, ints 2 and 3 the samples' dtype words) the scorecard's table reads it there, and the
        # answers stay there: their dtypes are those of a call over host samples
        var slots = LentSlots()
        x.address = slots.word(x.address, x.count(), on_device(q[unsafe_offset=2]))
        y.address = slots.word(y.address, y.count(), on_device(q[unsafe_offset=3]))
        var samples = KsLentSamples()
        samples.sample(x, plan.first, lines)
        samples.sample(y, plan.second, lines)
        var answers = LentAnswers(True)
        var one = len(plan.shape) == 0
        var names: List[String] = [String("statistic"), String("pvalue"), String("statistic_location"), String("statistic_sign")]
        var number = MEMBER_F64 if one else MEMBER_F32
        var fields = FnResult(names^, [number, number, number, MEMBER_I64 if one else MEMBER_I32])
        ks_there(table, samples, plan, answers, fields, not one,
                 String("ValueError: ks_2samp: the input contains NaN") if q[unsafe_offset=7] == 1 else String(""))
        slots.keep()
        answers.give(fields)
        return fields.mint()
    var first = ks_sample(x, plan.first, lines)
    var second = ks_sample(y, plan.second, lines)
    var outi = List[Int32](length=d * SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=d * SC_KS_OF, fill=Float32(0.0))
    var addresses: List[Int] = [first.address, second.address, Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr())]
    _call(table, SC_OP_KS, addresses, plan.words, List[Float64]())
    _ = len(first.held)  # the samples, alive past the call
    _ = len(second.held)
    if q[unsafe_offset=7] == 1:
        for j in range(d):  # small-loop(columns: the NaN words)
            if Int(outi[j * SC_KS_OI + 1]) == -1:
                raise Error("ValueError: ks_2samp: the input contains NaN")
    var fields = List[ResultArray]()
    if len(plan.shape) == 0:
        fields.append(field_f64("statistic", Float64(outf[0])))
        fields.append(field_f64("pvalue", Float64(outf[1])))
        fields.append(field_f64("statistic_location", Float64(outf[2])))
        fields.append(field_i64("statistic_sign", Int(outi[0])))
        _ = len(outi)
        _ = len(outf)
        return fields_mint(fields^)
    var f_st = field_bytes(d, MEMBER_F32)
    var f_pv = field_bytes(d, MEMBER_F32)
    var f_lc = field_bytes(d, MEMBER_F32)
    var f_sg = field_bytes(d, MEMBER_I32)
    var pst = _F32P(unsafe_from_address=_at(f_st))
    var ppv = _F32P(unsafe_from_address=_at(f_pv))
    var plc = _F32P(unsafe_from_address=_at(f_lc))
    var psg = _I32P(unsafe_from_address=_at(f_sg))
    for j in range(d):  # small-loop(columns: the results)
        pst[unsafe_offset=j] = outf[j * SC_KS_OF]
        ppv[unsafe_offset=j] = outf[j * SC_KS_OF + 1]
        plc[unsafe_offset=j] = outf[j * SC_KS_OF + 2]
        psg[unsafe_offset=j] = outi[j * SC_KS_OI]
    _ = len(outi)
    _ = len(outf)
    fields.append(result_shaped(String("statistic"), MEMBER_F32, plan.shape, f_st^))
    fields.append(result_shaped(String("pvalue"), MEMBER_F32, plan.shape, f_pv^))
    fields.append(result_shaped(String("statistic_location"), MEMBER_F32, plan.shape, f_lc^))
    fields.append(result_shaped(String("statistic_sign"), MEMBER_I32, plan.shape, f_sg^))
    return fields_mint(fields^)


# ---- scorecard_ks
#
# a  1 y_true (labels, dtype in ints 2), 2 y_score (f32 n), outputs 3 statistic, 4 pvalue, 5 threshold (f64),
#    6 n_event, 7 n_non_event (i64)
# ints 0 ny, 1 n, 2 y dtype


def _scorecard_ks(a: _IP, q: _IP, table: NativeDescriptorCall) raises:
    var fn_name = String("scorecard_ks")
    var n = q[unsafe_offset=1]
    var codes = List[Int32]()
    var slots = LentSlots()  # (lane w911: the labels and the scores lent on the device, read there; ints 2, 3 their dtype words)
    var rooms = LentAnswers(True)  # (the codes of lent labels; nothing for host ones)
    var coded = 0
    var labels = _binary_codes(table, a[unsafe_offset=1], q[unsafe_offset=0], q[unsafe_offset=2], n, fn_name, codes, rooms, slots, coded)
    var outi = List[Int32](length=SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=SC_KS_OF, fill=Float32(0.0))
    var addresses: List[Int] = [slots.word(a[unsafe_offset=2], n, on_device(q[unsafe_offset=3])), coded,
                                Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr())]
    var ints: List[Int] = [n, 0, 1, SC_KS_TWO_SIDED, SC_KS_AUTO, 1, 0, 0]
    _call(table, SC_OP_KS, addresses, ints, List[Float64]())
    slots.keep()
    _ = rooms^
    _ = len(codes)
    _ = labels.count()
    _put_f64(a[unsafe_offset=3], Float64(outf[0]))
    _put_f64(a[unsafe_offset=4], Float64(outf[1]))
    _put_f64(a[unsafe_offset=5], Float64(outf[2]))
    _put_i64(a[unsafe_offset=6], Int(outi[2]))
    _put_i64(a[unsafe_offset=7], Int(outi[3]))


# ---- logistic_inference
#
# a  1 X (f32 n x d), 2 y (labels, dtype in ints 3)
# ints 0 n, 1 d, 2 ny, 3 y dtype, 4 the estimator's state handle (S-EST), 5 cov_type (SC_COV_*); floats 0 alpha
# RESULT (minted): statsmodels' Logit result names as the door sets them: params, bse, tvalues, pvalues (float32
#    [k], the intercept first), _conf_int (float32 (k, 2)), _cov_params (float32 (k, k)), _alpha (float64),
#    exog_names (TEXT [k]: 'const' with an intercept, then 'x1' ..), llf, llnull, llr, llr_pvalue, prsquared, aic, bic
#    (float64), df_model, df_resid, nobs, k_constant (int64), cov_type (TEXT, one value), penalized (int64 0 / 1)


struct _Model(Movable):
    """What the door reads of the fitted LogisticRegression (bindings/prep_scorecard_native_door.mojo
    `_logistic_inference`): the L2 strength, the intercept flag, the classes, and `rows` rows of parameters, each the
    intercept (with one) and the coefficients: the fit's one row for two classes, and for more a row for each class but
    the first, less the first class's (lane w1047: statsmodels' MNLogit parameters, x_prep/scorecard_mlogit.mojo).
    `weights`: class_weight as given. `lam_first`: the L2 strength on the intercept itself, which solver='liblinear' alone
    penalizes, as the coefficient of a column of intercept_scaling (lane w1091)."""
    var lam: Float64
    var lam_first: Float64
    var icpt: Int
    var rows: Int
    var beta: List[Float32]
    var classes: List[Float64]
    var weights: SchemaValue

    def __init__(out self):
        self.lam = 0.0
        self.lam_first = 0.0
        self.icpt = 1
        self.rows = 1
        self.beta = List[Float32]()
        self.classes = List[Float64]()
        self.weights = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _param_value(keys: List[String], values: List[SchemaValue], defaults_names: List[String],
                 defaults: List[SchemaValue], name: String) -> SchemaValue:
    """get_params()[name] of a state made by name: its given value, else the parameter's default (capi
    `mojolearn_estimator_get_param`'s reading). Model-sized scans, once per call."""
    for k in range(len(keys)):  # small-loop(the state's named values)
        if keys[k] == name:
            return values[k].copy()
    for j in range(len(defaults_names)):  # small-loop(the estimator's parameters)
        if defaults_names[j] == name:
            return defaults[j].copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _attr_value(r: SchemaAttributeRead, i: Int) -> Float64:
    """Element i (row-major) of a fitted attribute as a float64."""
    if r.held:
        return Float64(r.value)
    if len(r.owned) > 0:
        if r.dtype == MEMBER_F64:
            return bitcast[DType.float64](r.owned[i])
        return Float64(bitcast[DType.int64](r.owned[i]))
    var cols = max(r.cols, 1)
    var row = i // cols
    var col = i - row * cols
    var at = row * r.stride + col
    if r.dtype == MEMBER_F32:
        return Float64(_F32P(unsafe_from_address=r.data)[unsafe_offset=at])
    if r.dtype == MEMBER_F64:
        return _FP(unsafe_from_address=r.data)[unsafe_offset=at]
    if r.dtype == MEMBER_I32:
        return Float64(Int(_I32P(unsafe_from_address=r.data)[unsafe_offset=at]))
    return Float64(_I64P(unsafe_from_address=r.data)[unsafe_offset=at])


def _read_fitted(entry: MemberStatePtr, e: SchemaEstimator, which: Int) raises -> SchemaAttributeRead:
    """coef_ of the state, or the door's not-fitted refusal (Python: no coef_ in the instance's fields)."""
    if which < 0:
        raise Error("RuntimeError: logistic_inference: this LogisticRegression instance is not fitted yet")
    try:
        return schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    except:
        raise Error("RuntimeError: logistic_inference: this LogisticRegression instance is not fitted yet")


def _model(handle: Int) raises -> _Model:
    """The fitted LogisticRegression of state `handle` (S-EST), read in place, in the door's words and order."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "LogisticRegression":
        raise Error("TypeError: logistic_inference: estimator must be a fitted mojolearn LogisticRegression")
    ref e = schema_estimator_ref(record.index)[]
    var names = List[String]()
    var defaults = List[SchemaValue]()
    for j in range(len(e.params)):  # small-loop(the estimator's parameters, once per call)
        names.append(e.params[j].name.copy())
        defaults.append(e.params[j].default_value.copy())
    var model = _Model()
    var coef = _read_fitted(entry, e, schema_attribute_find(e, "coef_"))
    var penalty = _param_value(record.keys, record.values, names, defaults, "penalty")
    # lane w612a: penalty='deprecated' (scikit-learn 1.9's LogisticRegression default, lane w520-s1) is the penalty
    # the member's own rule derives from l1_ratio and C (glm/logistic_schema.mojo `logistic_schema_penalty`): 'l2' for
    # l1_ratio 0 or None, no penalty for C = inf, else an l1 part. Before, the default fell to "unknown penalty
    # deprecated", so logistic_inference refused every default LogisticRegression (the bug lane w612 fixed in the
    # causal nuisance models). Once per call.
    var penalty_text = penalty.text.copy() if penalty.kind == SCHEMA_VALUE_TEXT else String("")
    var derived_none = False
    if penalty.kind == SCHEMA_VALUE_TEXT and penalty.text == "deprecated":
        var rv = _param_value(record.keys, record.values, names, defaults, "l1_ratio")
        var c0 = _param_value(record.keys, record.values, names, defaults, "C")
        var ratio = 0.0 if rv.kind == SCHEMA_VALUE_NONE else rv.number
        var code = logistic_schema_penalty(LOGISTIC_SCHEMA_PENALTY_FROM_RATIO, ratio, c0.number)
        derived_none = code == 0  # LOGISTIC_NO_PENALTY (C = inf)
        penalty_text = String("l2") if code == 2 else String("l1")  # LOGISTIC_L2, else an l1 part
    if penalty.kind != SCHEMA_VALUE_NONE and not derived_none:
        if penalty.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: logistic_inference: the estimator's penalty is not a string")
        if penalty_text == "l2":
            var cv = _param_value(record.keys, record.values, names, defaults, "C")
            if cv.kind == SCHEMA_VALUE_NONE or cv.kind == SCHEMA_VALUE_TEXT or cv.kind == SCHEMA_VALUE_BOOL:
                raise Error("TypeError: logistic_inference: the estimator's C must be a real number")
            if not (cv.number > 0.0):
                raise Error("ValueError: logistic_inference: the estimator's C must be > 0")
            model.lam = 1.0 / cv.number
        elif penalty_text == "l1" or penalty_text == "elasticnet":
            raise Error("NotImplementedError: logistic_inference: a fit with an l1 part has no observed-information "
                        + "standard errors; refit with penalty='l2' or None")
        else:
            raise Error("ValueError: logistic_inference: unknown penalty " + penalty_text)
    model.weights = _param_value(record.keys, record.values, names, defaults, "class_weight")
    var fi = _param_value(record.keys, record.values, names, defaults, "fit_intercept")
    model.icpt = 0 if (fi.kind != SCHEMA_VALUE_NONE and fi.kind != SCHEMA_VALUE_TEXT and fi.number == 0.0) else 1
    var solver = _param_value(record.keys, record.values, names, defaults, "solver")
    if model.icpt != 0 and solver.kind == SCHEMA_VALUE_TEXT and solver.text == "liblinear":
        var scaling = _param_value(record.keys, record.values, names, defaults, "intercept_scaling").number  # (the fit's, > 0)
        model.lam_first = model.lam / (scaling * scaling)
    # coef_ is (n_targets, n_features): a multinomial fit has a row per class, also with ONE feature. Its parameters are each
    # class's difference from the first (lane w1047), formed in float64 and rounded once
    var several = coef.rows > 1 and coef.cols > 0
    var pf = max(coef.cols, 1) if several else max(coef.rows, 1) * max(coef.cols, 1)
    model.rows = coef.rows - 1 if several else 1
    var icpt_at = List[Float64]()
    if model.icpt != 0:
        var ia = schema_attribute_find(e, "intercept_")
        var intercept = schema_attribute_read(entry[].plan, record, entry[].state, e, ia)
        for r in range(coef.rows if several else 1):  # small-loop(the classes)
            icpt_at.append(_attr_value(intercept, r))
    for j in range(model.rows):  # small-loop(the rows of parameters)
        var row = j + 1 if several else 0
        if model.icpt != 0:
            model.beta.append(Float32(icpt_at[row] - (icpt_at[0] if several else 0.0)))
        for i in range(pf):  # small-loop(the coefficients, model-sized)
            model.beta.append(Float32(_attr_value(coef, row * pf + i) - (_attr_value(coef, i) if several else 0.0)))
    var ca = schema_attribute_find(e, "classes_")
    if ca < 0:
        raise Error("RuntimeError: logistic_inference: this LogisticRegression instance has no classes_")
    var classes = schema_attribute_read(entry[].plan, record, entry[].state, e, ca)
    if classes.text:
        raise Error("ValueError: logistic_inference: y must hold the estimator's classes")
    for c in range(max(classes.rows, 1) * max(classes.cols, 1)):  # small-loop(the classes)
        model.classes.append(_attr_value(classes, c))
    return model^


def _class_weights(model: _Model, counts: List[Int64], n: Int) raises -> List[Float32]:
    """The fit's class weights in the order of its classes (lane w1047): 'balanced' is n / (K count), scikit-learn's
    compute_class_weight over the records given; a dict weighs a class no key names 1 (the fit has refused an unknown key).
    R's names spell a numeric class. Model-sized, once a call."""
    var k = len(model.classes)
    var weights = List[Float32](length=k, fill=Float32(1.0))
    ref given = model.weights
    if given.kind == SCHEMA_VALUE_TEXT:  # ('balanced', the one word the fit takes)
        for c in range(k):  # small-loop(classes)
            weights[c] = Float32(Float64(n) / (Float64(k) * Float64(Int(counts[c]))))
    elif given.kind == SCHEMA_VALUE_DICT:
        var texts = len(given.keys) > 0
        var keys = len(given.keys) if texts else len(given.numbers) // 2
        for j in range(keys):  # small-loop(the dict's keys)
            var spelled = Int64(0)
            var is_whole = False
            var ok = True
            var at = Float64(0)
            if texts:
                at = class_weight_text_key(given.keys[j], spelled, is_whole, ok)
            else:
                at = given.numbers[j]
            if not ok or (texts and given.integer != SCHEMA_DICT_NAMES):
                continue
            for c in range(k):  # small-loop(classes)
                if model.classes[c] == at:
                    weights[c] = Float32(given.numbers[j if texts else keys + j])
    return weights^


def _cov_word(cov_type: Int) -> String:
    """cov_type as given (the schema's enum codes)."""
    if cov_type == 1:
        return "HC0"
    if cov_type == 2:
        return "HC1"
    if cov_type == 3:
        return "HC2"
    if cov_type == 4:
        return "HC3"
    return "nonrobust"


def _logistic_inference(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises -> Int:
    var model = _model(q[unsafe_offset=4])
    var icpt = model.icpt
    var rows_of = model.rows
    var pf = len(model.beta) // rows_of - icpt
    var n = q[unsafe_offset=0]
    if q[unsafe_offset=1] != pf:
        raise Error("ValueError: logistic_inference: X has " + String(q[unsafe_offset=1]) + " features, the estimator was fitted "
                    + "with " + String(pf))
    var k = rows_of * (pf + icpt)  # the parameters, of every row
    if n <= k:
        raise Error("ValueError: logistic_inference: needs more rows than parameters (" + String(k) + ")")
    var codes = List[Int32]()
    var labels = member_labels_encode(MemberMatrix(a[unsafe_offset=2], q[unsafe_offset=2], 1, q[unsafe_offset=3]), "logistic_inference", codes)
    if q[unsafe_offset=2] != n:
        raise Error("ValueError: logistic_inference: X has " + String(n) + " rows but y has " + String(q[unsafe_offset=2]))
    var same = labels.count() == len(model.classes) and not labels.is_text()
    for c in range(labels.count() if same else 0):  # small-loop(the classes)
        same = same and _label_value(labels, c) == model.classes[c]
    if not same:
        raise Error("ValueError: logistic_inference: y must hold the estimator's classes")
    var cov_type = q[unsafe_offset=5]
    var alpha = f[unsafe_offset=0]
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: logistic_inference: alpha must be in (0, 1)")
    if cov_type >= SC_COV_HC2 and rows_of != 1:
        # (statsmodels 0.15.0 gives an MNLogit no leverage either: its results have no cov_HC2 or cov_HC3, and base/covtype.py
        # then answers HC0's `cov_white_simple` under the name asked for. A name runs what it names here, or says so)
        raise Error("NotImplementedError: logistic_inference: cov_type '" + _cov_word(cov_type) + "' takes a two-class fit: a "
                    + "record of a multinomial one has no single leverage. Use 'HC0' or 'HC1'")
    var vec = List[Float32](length=6 * k, fill=Float32(0.0))
    var f_cov = field_bytes(k * k, MEMBER_F32)
    var scal = List[Float32](length=SC_LOGIT_SCALARS + 1, fill=Float32(0.0))
    var status = List[Int32](length=1, fill=Int32(0))
    var slots = LentSlots()  # (lane w911: X lent on the device, read there; ints 6 its dtype word)
    var addresses: List[Int] = [slots.word(a[unsafe_offset=1], n * pf, on_device(q[unsafe_offset=6])), Int(codes.unsafe_ptr()),
                                Int(model.beta.unsafe_ptr())]
    if rows_of == 1 and model.weights.kind == SCHEMA_VALUE_NONE and model.lam_first == 0.0:
        addresses.extend([Int(vec.unsafe_ptr()), _at(f_cov), Int(scal.unsafe_ptr()), Int(status.unsafe_ptr())])
        var ints: List[Int] = [n, pf, icpt, cov_type]
        var floats: List[Float64] = [model.lam, alpha]
        _call(table, SC_OP_LOGIT, addresses, ints, floats)
    else:
        # a class-weighted or multinomial fit (lane w1047; x_prep/scorecard_mlogit.mojo), or one whose intercept is
        # penalized: the classes' weights and the
        # constant-only model from the classes' counts, once a call
        var classes = len(model.classes)
        var counts = member_cw_counts(Int(codes.unsafe_ptr()), MEMBER_I32, n, classes)
        var weights = _class_weights(model, counts, n)
        var totals = List[Float32](capacity=classes)
        for c in range(classes):  # small-loop(classes)
            totals.append(Float32(Float64(weights[c]) * Float64(Int(counts[c]))))
        addresses.extend([Int(weights.unsafe_ptr()), Int(vec.unsafe_ptr()), _at(f_cov), Int(scal.unsafe_ptr()),
                          Int(status.unsafe_ptr())])
        var ints: List[Int] = [n, pf, icpt, cov_type, rows_of]
        # (the penalty of the contrasts: that module's THE INFORMATION)
        var shared = model.lam / Float64(classes) if rows_of > 1 else 0.0
        var floats: List[Float64] = [model.lam - shared, -shared, alpha, Float64(sc_mlogit_llnull(totals)),
                                     model.lam_first]
        _call(table, SC_OP_MLOGIT, addresses, ints, floats)
        _ = len(weights)
    slots.keep()
    _ = len(codes)
    _ = labels.count()
    _ = len(model.beta)
    if Int(status[0]) != 0:
        raise Error("ValueError: logistic_inference: the information matrix is not positive definite (perfect "
                    + "separation or collinear features)")
    var fields = List[ResultArray]()
    var vec_at = Int(vec.unsafe_ptr())
    var names: List[String] = ["params", "bse", "tvalues", "pvalues"]
    for v in range(4):  # small-loop(params, bse, tvalues, pvalues: k words each)
        var data = field_bytes(k, MEMBER_F32)
        if rows_of == 1:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=_at(data)),
                          src=_F32P(unsafe_from_address=vec_at).unsafe_offset(v * k), count=k)
            fields.append(field_vector(names[v], MEMBER_F32, k, data^))
            continue
        # statsmodels' MNLogit shape: a regressor a row, a class but the first a column
        var words = _F32P(unsafe_from_address=_at(data))
        var each = pf + icpt
        for j in range(rows_of):  # small-loop(the rows of parameters)
            for i in range(each):  # small-loop(regressors)
                words[unsafe_offset=i * rows_of + j] = vec[v * k + j * each + i]
        fields.append(field_matrix(names[v], MEMBER_F32, each, rows_of, data^))
    var f_ci = field_bytes(2 * k, MEMBER_F32)
    var ci = _F32P(unsafe_from_address=_at(f_ci))
    for i in range(k):  # small-loop(parameters: the intervals)
        ci[unsafe_offset=2 * i] = vec[4 * k + i]
        ci[unsafe_offset=2 * i + 1] = vec[5 * k + i]
    _ = len(vec)
    var ends: List[Int] = [k, 2]
    if rows_of > 1:  # (MNLogit's: a class, a regressor, the two ends)
        ends = [rows_of, pf + icpt, 2]
    fields.append(result_shaped(String("_conf_int"), MEMBER_F32, ends, f_ci^))
    fields.append(field_matrix("_cov_params", MEMBER_F32, k, k, f_cov^))
    fields.append(field_f64("_alpha", alpha))
    var exog = List[String]()
    if icpt != 0:
        exog.append(String("const"))
    for i in range(pf):  # small-loop(parameters: their names)
        exog.append("x" + String(i + 1))
    fields.append(field_text("exog_names", exog))
    var scalar_names: List[String] = ["llf", "llnull", "llr", "llr_pvalue", "prsquared", "aic", "bic"]
    for s in range(7):  # small-loop(llf, llnull, llr, llr_pvalue, prsquared, aic, bic)
        fields.append(field_f64(scalar_names[s], Float64(scal[s])))
    _ = len(scal)
    _ = len(status)
    # df_model = k - icpt, origin/main's public value (bindings/prep_scorecard_native_door.mojo:1137; Andrew,
    # 2026-12-08, parity-main G08: it equals statsmodels' rank(exog) - 1 with an intercept and the parameter count
    # without one; the k - 1 published here before was wrong without an intercept). df_resid = nobs - rank. The
    # llr p-value of x_prep/scorecard.mojo sc_logit_solve_unit is unchanged (origin/main's kernel, k - 1).
    fields.append(field_i64("df_model", k - rows_of * icpt))
    fields.append(field_i64("df_resid", n - k))
    fields.append(field_i64("nobs", n))
    fields.append(field_i64("k_constant", icpt))
    var cov_given: List[String] = [_cov_word(cov_type)]
    fields.append(field_text("cov_type", cov_given))
    fields.append(field_i64("penalized", 1 if model.lam > 0.0 else 0))
    return fields_mint(fields^)


# ---- logistic_conf_int (lane wiring-rows, parity-main G08 W2 edge)
#
# a  1 params (f32 k, or k x j of a multinomial fit), 2 bse (f32 kb x jb); ints 0 k, 1 kb, 2 j, 3 jb, 4 and 5 the two arrays'
#    dtype words (lent on the device: survival/conf_int_lent.mojo); floats 0 alpha
# RESULT (minted): conf_int (float32 (k, 2), or (j, k, 2)): params -/+ z(1 - alpha / 2) bse by x_prep/scorecard.mojo
#    `sc_logit_conf_int`, the quantile and bounds logistic_inference's own interval uses (one body), so a level gives
#    the bits the fit gives at it. Host, O(k) over the parameters (origin/main's door ran it on the host too).


def _logistic_conf_int(a: _IP, q: _IP, f: _FP) raises -> Int:
    """`LogitInferenceResults.conf_int(alpha)` at a level other than the RESULT's (origin/main
    bindings/prep_scorecard_native_door.mojo:1162-1177, in its order and words): the level, then the lengths."""
    var alpha = f[unsafe_offset=0]
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: conf_int: alpha must be in (0, 1)")
    var each = q[unsafe_offset=0]
    var rows_of = max(q[unsafe_offset=2], 1)
    if q[unsafe_offset=1] != each or max(q[unsafe_offset=3], 1) != rows_of:
        raise Error("ValueError: conf_int: params and bse differ in length")
    var k = each * rows_of
    if k > 0 and (on_device(q[unsafe_offset=4]) or on_device(q[unsafe_offset=5])):
        var left = LentAnswers(True)
        var at = left.alloc(8 * k)
        conf_int_lent(a[unsafe_offset=1], on_device(q[unsafe_offset=4]), a[unsafe_offset=2], on_device(q[unsafe_offset=5]),
                      sc_logit_level(Float32(alpha)), each, rows_of, at)
        var there = List[ResultArray]()
        var shape: List[Int] = [k, 2]
        if rows_of > 1:
            shape = [rows_of, each, 2]
        there.append(left.field(0, String("conf_int"), MEMBER_F32, shape))
        return fields_mint(there^)
    var f_ci = field_bytes(2 * k, MEMBER_F32)
    if k > 0:
        sc_logit_conf_int(k, Float32(alpha), ScF(unsafe_from_address=a[unsafe_offset=1]), ScF(unsafe_from_address=a[unsafe_offset=2]),
                          ScF(unsafe_from_address=_at(f_ci)))
    var fields = List[ResultArray]()
    if rows_of > 1:  # a multinomial fit's (k, j) parameters: the answer is `_logistic_inference`'s (j, k, 2)
        var turned = field_bytes(2 * k, MEMBER_F32)
        var given = _F32P(unsafe_from_address=_at(f_ci))
        var words = _F32P(unsafe_from_address=_at(turned))
        for i in range(each):  # small-loop(regressors)
            for j in range(rows_of):  # small-loop(the rows of parameters)
                for end in range(2):
                    words[unsafe_offset=2 * (j * each + i) + end] = given[unsafe_offset=2 * (i * rows_of + j) + end]
        _ = len(f_ci)
        var ends: List[Int] = [rows_of, each, 2]
        fields.append(result_shaped(String("conf_int"), MEMBER_F32, ends, turned^))
        return fields_mint(fields^)
    fields.append(field_matrix("conf_int", MEMBER_F32, k, 2, f_ci^))
    return fields_mint(fields^)


# ---- THE ENTRY


def scorecard_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The scorecard and inference functions (module note); answers 0, or the minted RESULT, in the result word."""
    try:
        if (na != SC_FN_ADDRESSES
                or np != SC_FN_INTS
                or nf != SC_FN_FLOATS or aa == 0 or pp == 0 or ff == 0 or result == 0):
            raise Error("RuntimeError: scorecard function entry: the request layout differs")
        if operation < 0 or operation >= SC_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown scorecard function " + String(operation))
        var a = _IP(unsafe_from_address=aa)
        var q = _IP(unsafe_from_address=pp)
        var f = _FP(unsafe_from_address=ff)
        if a[unsafe_offset=SC_FN_TABLE_SLOT] == 0:
            raise Error("RuntimeError: scorecard function entry: no table entry in slot " + String(SC_FN_TABLE_SLOT))
        var table = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=SC_FN_TABLE_SLOT])[unsafe_offset=0]
        var minted = 0
        if operation == SC_FN_WOE_BINNING:
            minted = _woe_binning(a, q, f, table)
        elif operation == SC_FN_WOE_TRANSFORM:
            minted = _woe_transform(a, q, f, table)
        elif operation == SC_FN_SELECT_BY_IV:
            _select_by_iv(a, q, f, table)
        elif operation == SC_FN_POINTS:
            minted = _points(a, q, f, table)
        elif operation == SC_FN_SCORE:
            minted = _score(a, q, table)
        elif operation == SC_FN_PSI or operation == SC_FN_CSI:
            minted = _stability(operation == SC_FN_CSI, a, q, f, table)
        elif operation == SC_FN_KS_2SAMP:
            minted = _ks_2samp(a, q, table)
        elif operation == SC_FN_SCORECARD_KS:
            _scorecard_ks(a, q, table)
        elif operation == SC_FN_LOGISTIC_CONF_INT:
            minted = _logistic_conf_int(a, q, f)
        else:
            minted = _logistic_inference(a, q, f, table)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
