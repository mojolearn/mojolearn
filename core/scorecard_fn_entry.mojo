# SPDX-License-Identifier: Apache-2.0
"""THE SCORECARD FUNCTIONS' TYPED ENTRY (lane P3-F2b FN-SURVSC, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences"): the ten public scorecard and inference functions through the generic C function call
(core/function_call.mojo), reached through the route row of core/function_rows_f2b.mojo. Python-free; no state.

ONE BODY. The scorecard table (x_prep/scorecard_table.mojo, its operations SC_OP_*) is the RUN; everything the Python
door bindings/prep_scorecard_native_door.mojo does between its UNPACK and that table, and its PACK of the table's
words into the public values, is here, in the door's words and order: the parameters turned into the table's plan
words (min_prebin = ceil(min_prebin_size * n), the bin bounds, the count bounds), the binary target's codes (THE core
encoder, core/member_labels.mojo `member_labels_encode`: the larger label the event), the fitted binning's words
read back, the points' scaling words, the PSI edges' status, the KS NaN policy and its first-letter alternative, the
fitted LogisticRegression read from its state (S-EST below), the statsmodels values. The table runs on the column's
image: the route row names its entry by address (slot SC_FN_TABLE_SLOT): x_prep/host/scorecard_host.mojo
`scorecard_ops_host_v1` on the CPU column, x_prep/scorecard_device.mojo `scorecard_ops_device_v1` on a GPU column, the
same operations with the same words the door passes on that column: the same bits. The Python pass switches the door
to this entry and deletes its copies (bindings/prep_scorecard_native_door.mojo, its UNPACK and PACK of these ten).

  SC_FN_WOE_BINNING (0)        woe_binning
  SC_FN_WOE_TRANSFORM (1)      woe_transform
  SC_FN_SELECT_BY_IV (2)       select_features_by_iv
  SC_FN_POINTS (3)             scorecard_points
  SC_FN_SCORE (4)              scorecard_score
  SC_FN_PSI (5)                population_stability_index
  SC_FN_CSI (6)                characteristic_stability_index
  SC_FN_KS_2SAMP (7)           ks_2samp
  SC_FN_SCORECARD_KS (8)       scorecard_ks
  SC_FN_LOGISTIC_INFERENCE (9) logistic_inference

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
THE RESULT: 0.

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
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_labels import MemberLabels, member_labels_encode
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_BOOL,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import SchemaAttributeRead, schema_attribute_find, schema_attribute_read
from core.member_state_table import MemberStatePtr, member_state_find
from x_prep.scorecard_table import (
    SC_OP_BIN_FIT, SC_OP_BIN_APPLY, SC_OP_POINTS, SC_OP_PSI, SC_OP_KS, SC_OP_LOGIT, SC_OP_IV_SELECT,
)
from x_prep.scorecard import (
    SC_KIND_CATEGORICAL, SCO_NBINS, SCO_NSPLITS, SCO_STATUS, SCO_TREND, SCO_NCAT, SCO_NVALID, SCO_NPREBINS, SCO_HEAD,
    SCF_IV, SCF_JS, SCF_HEAD, SC_METRIC_INDICES, SC_METRIC_SCORE, SC_SCALE_PDO_ODDS, SC_SCALE_MIN_MAX, SC_SCALE_NONE,
    SC_KS_TWO_SIDED, SC_KS_LESS, SC_KS_GREATER, SC_KS_AUTO, SC_KS_OI, SC_KS_OF, SC_LOGIT_SCALARS, sc_rows, sc_oi_stride, sc_of_stride, sc_psi_oi_stride, sc_psi_of_stride,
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
comptime SC_FN_OPERATION_COUNT = 10
comptime SC_FN_ADDRESSES = 28
comptime SC_FN_INTS = 28
comptime SC_FN_FLOATS = 8
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime SC_FN_OPERATIONS = "0 woe_binning -;1 woe_transform -;2 select_features_by_iv -;3 scorecard_points -;4 scorecard_score -;5 population_stability_index -;6 characteristic_stability_index -;7 ks_2samp -;8 scorecard_ks -;9 logistic_inference -"
#: The address slot of the column's scorecard table entry (the route row's companion).
comptime SC_FN_TABLE_SLOT = 0
#: The first word of a binning / points matrix (module note): a matrix of another origin is refused.
comptime SC_FN_BINNING_TAG = 20261206.0
comptime SC_FN_POINTS_TAG = 20261207.0
#: A binning column's header rows before the special codes.
comptime SC_FN_BINNING_HEAD = 5
#: A points matrix's rows before the table's: the tag and the five scale words.
comptime SC_FN_POINTS_HEAD = 6
#: None of an int parameter packed into an int word (the schema's "none"): no integer a caller means is it.
comptime SC_FN_NONE = -9223372036854775808
#: woe_transform's metric_special / metric_missing 'empirical' (the schema's spelling code in the float word).
comptime SC_FN_EMPIRICAL = 1.0e300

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
        _FP(unsafe_from_address=address)[0] = value


@always_inline
def _put_i64(address: Int, value: Int):
    if address != 0:
        _I64P(unsafe_from_address=address)[0] = Int64(value)


@always_inline
def _given(word: Int) -> Bool:
    """An int parameter that is not None (SC_FN_NONE)."""
    return word != SC_FN_NONE


@always_inline
def _given_f(word: Float64) -> Bool:
    """A float parameter that is not None (NaN)."""
    return word == word


def _capacity(need: Int, capacity: Int, what: String) raises:
    if need > capacity:
        raise Error("RuntimeError: mojolearn core: scorecard " + what + " needs " + String(need) + " words, its "
                    + "output holds " + String(capacity))


def _binary_codes(y: Int, ny: Int, dtype: Int, n: Int, fn_name: String, mut codes: List[Int32]) raises -> MemberLabels:
    """bindings/prep_scorecard_native_door.mojo `_binary_codes`: the codes of a binary target (the larger label is the
    event, code 1: the encoder's classes are sorted), two classes, one per row."""
    var labels = member_labels_encode(MemberMatrix(y, ny, 1, dtype), fn_name, codes)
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
    if w < SC_FN_BINNING_HEAD or d < 1 or m[0] != SC_FN_BINNING_TAG:
        raise Error("TypeError: " + fn_name + ": binning must be the dict woe_binning returned")
    var bmax_w = m[1 * d]
    var s_w = m[2 * d]
    var c_w = m[3 * d]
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
        bn.special[k] = Float32(m[(SC_FN_BINNING_HEAD + k) * d])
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

    host_parallelize(column, d)
    _ = len(words)
    return bn^


def _bin_read_feature(j: Int, at: Int):
    """Feature j's words of a binning matrix into the typed buffers (`at`: _bin_read's word list)."""
    var p = _IP(unsafe_from_address=at)
    var mm = _FP(unsafe_from_address=p[0])
    var d = p[1]
    var oi = p[2]
    var of_ = p[3]
    var cstride = p[4]
    var base_i = p[5]
    var base_f = p[6]
    var base_c = p[7]
    var base_b = p[8]
    _I32P(unsafe_from_address=p[9])[j] = Int32(Int(mm[4 * d + j]))
    var ip = _I32P(unsafe_from_address=p[10]) + j * oi
    for i in range(oi):  # this feature's table int words
        ip[i] = Int32(Int(mm[(base_i + i) * d + j]))
    var fp = _F32P(unsafe_from_address=p[11]) + j * of_
    for i in range(of_):  # this feature's table float words
        fp[i] = Float32(mm[(base_f + i) * d + j])
    var vp = _F32P(unsafe_from_address=p[12]) + j * cstride
    var bp = _I32P(unsafe_from_address=p[13]) + j * cstride
    for c in range(cstride):  # this feature's categories and their bins
        vp[c] = Float32(mm[(base_c + c) * d + j])
        bp[c] = Int32(Int(mm[(base_b + c) * d + j]))


def _check_width(xd: Int, bn: _Bin, fn_name: String) raises:
    """bindings/prep_scorecard_native_door.mojo `_check_width`."""
    if xd != bn.d:
        raise Error("ValueError: " + fn_name + ": X has " + String(xd) + " features, the binning has " + String(bn.d))


# ---- woe_binning
#
# a  1 X (f32 n x d), 2 y (labels, dtype in ints 4), 3 special_codes (f32 s; 0: None)
#    outputs 4 n_features (i64), 5 max_n_bins (i64), 6 n_bins, 7 n_prebins, 8 n_valid ([d] i32), 9 total_iv,
#    10 total_js ([d] f32), 11 status_code, 12 monotonic_trend_code, 13 dtype_code, 14 n_splits, 15 n_categories
#    ([d] i32), 16 count, 17 event, 18 non_event (i32), 19 event_rate, 20 woe, 21 iv, 22 js (f32): flat d x
#    (max_n_bins + 3); 23 splits (f32 flat d x max_n_bins), 24 categories (f32 k x d), 25 category_bins (i32 k x d),
#    26 _binning (f64 w x d), 27 sizes (4 i64: table cells, split cells, k, w)
# ints 0 n, 1 d, 2 ny, 3 s, 4 y dtype, 5 dtype code, 6 prebinning method, 7 max_n_prebins, 8 min_n_bins, 9 max_n_bins,
#    10 min_bin_n_nonevent, 11 max_bin_n_nonevent, 12 min_bin_n_event, 13 max_bin_n_event, 14 monotonic_trend code,
#    15 max_pvalue_policy code, 16 .. 26 the capacities of outputs 16 .. 26
# floats 0 min_prebin_size, 1 min_bin_size, 2 max_bin_size, 3 min_event_rate_diff, 4 cat_cutoff, 5 gamma, 6 time_limit


def _woe_binning(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises:
    var fn_name = String("woe_binning")
    if f[5] != 0.0:
        raise Error("NotImplementedError: woe_binning: gamma (the IV regularization) must be 0")
    if not (f[6] > 0.0):
        raise Error("ValueError: woe_binning: time_limit must be positive")
    var n = q[0]
    var d = q[1]
    if n < 1 or d < 1:
        raise Error("ValueError: woe_binning: X must not be empty")
    var codes = List[Int32]()
    var labels = _binary_codes(a[2], q[2], q[4], n, fn_name, codes)
    var kind = q[5]
    var has_cat = 1 if kind == SC_KIND_CATEGORICAL else 0
    var kinds = List[Int32](length=d, fill=Int32(kind))
    var method = q[6]
    var m_max = q[7]
    if m_max < 2 or m_max > 256:
        raise Error("ValueError: woe_binning: max_n_prebins must be an integer in [2, 256]")
    var prebin_size = f[0]
    if not (prebin_size > 0.0 and prebin_size <= 0.5):
        raise Error("ValueError: woe_binning: min_prebin_size must be in (0, 0.5]")
    var min_prebin = max(Int(ceil(prebin_size * Float64(n))), 1)
    var min_nb = 0
    if _given(q[8]):
        min_nb = q[8]
        if min_nb < 1:
            raise Error("ValueError: woe_binning: min_n_bins must be a positive integer or None")
    var max_nb = m_max
    if _given(q[9]):
        var v = q[9]
        if v < 1:
            raise Error("ValueError: woe_binning: max_n_bins must be a positive integer or None")
        if min_nb > v:
            raise Error("ValueError: woe_binning: min_n_bins must be <= max_n_bins")
        max_nb = min(v, m_max)
    var min_bin = 0
    if _given_f(f[1]):
        var v = f[1]
        if not (v > 0.0 and v <= 0.5):
            raise Error("ValueError: woe_binning: min_bin_size must be in (0, 0.5] or None")
        min_bin = Int(ceil(v * Float64(n)))
    var max_bin = 0
    if _given_f(f[2]):
        var v = f[2]
        if not (v > 0.0 and v <= 1.0):
            raise Error("ValueError: woe_binning: max_bin_size must be in (0, 1] or None")
        max_bin = max(Int(floor(v * Float64(n))), 1)
        if _given_f(f[1]) and min_bin > max_bin:
            raise Error("ValueError: woe_binning: min_bin_size must be <= max_bin_size")
    var counts = List[Int](length=4, fill=0)
    for c in range(4):  # small-loop(the four count bounds)
        var v = q[10 + c]
        if _given(v):
            if v < (0 if c % 2 == 0 else 1):
                raise Error("ValueError: woe_binning: min_bin_n_* must be >= 0 and max_bin_n_* >= 1")
            counts[c] = v
    var trend = q[14]
    var diff = f[3]
    if not (diff >= 0.0 and diff < 1.0):
        raise Error("ValueError: woe_binning: min_event_rate_diff must be in [0, 1)")
    var s = q[3] if a[3] != 0 else 0
    var no_special = List[Float32](length=1, fill=Float32(0.0))
    var special = a[3] if s > 0 else Int(no_special.unsafe_ptr())
    var cat_min = 0
    if _given_f(f[4]):
        var v = f[4]
        if not (v > 0.0 and v <= 1.0):
            raise Error("ValueError: woe_binning: cat_cutoff must be in (0, 1] or None")
        cat_min = Int(ceil(v * Float64(n)))
    var bmax = max_nb
    var oi = sc_oi_stride(bmax)
    var of_ = sc_of_stride(bmax)
    var outi = List[Int32](length=d * oi, fill=Int32(0))
    var outf = List[Float32](length=d * of_, fill=Float32(0.0))
    var cwords = d * n if has_cat != 0 else 1
    var cv = List[Float32](length=cwords, fill=Float32(0.0))
    var cb = List[Int32](length=cwords, fill=Int32(0))
    var addresses: List[Int] = [a[1], Int(codes.unsafe_ptr()), Int(kinds.unsafe_ptr()), special,
                                Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr()), Int(cv.unsafe_ptr()),
                                Int(cb.unsafe_ptr())]
    var ints: List[Int] = [n, d, s, method, m_max, min_prebin, min_bin, max_bin, min_nb, max_nb, trend, counts[2],
                           counts[0], cat_min, has_cat, counts[3], counts[1]]
    var floats: List[Float64] = [diff]
    _call(table, SC_OP_BIN_FIT, addresses, ints, floats)
    _ = len(codes)
    _ = labels.count()
    _ = len(no_special)
    # PACK: the category stride kept (perf-audit-12: the widest feature's category count, not the fit's rows)
    var cstride = 0
    if has_cat != 0:
        var cmax = 1
        for j in range(d):  # small-loop(features: their category counts, model-sized)
            cmax = max(cmax, Int(outi[j * oi + SCO_NCAT]))
        cstride = cmax
    var rows = sc_rows(bmax)
    var w = _binning_rows(bmax, s, cstride)
    _capacity(d * rows, q[16], "woe_binning's tables")
    _capacity(d * bmax, q[23], "woe_binning's splits")
    _capacity(cstride * d, q[24], "woe_binning's categories")
    _capacity(w * d, q[26], "woe_binning's binning words")
    _put_i64(a[4], d)
    _put_i64(a[5], bmax)
    var sizes = _I64P(unsafe_from_address=a[27])
    sizes[0] = Int64(d * rows)
    sizes[1] = Int64(d * bmax)
    sizes[2] = Int64(cstride)
    sizes[3] = Int64(w)
    # one task per feature: its tables, splits, categories and binning column (model-sized words each)
    var words: List[Int] = [d, n, bmax, s, cstride, Int(kinds.unsafe_ptr()), special, Int(outi.unsafe_ptr()),
                            Int(outf.unsafe_ptr()), Int(cv.unsafe_ptr()), Int(cb.unsafe_ptr())]
    for k in range(6, 27):  # small-loop(the output addresses 6 .. 26)
        words.append(a[k])
    var at = Int(words.unsafe_ptr())

    def feature(j: Int) {imm at}:
        _bin_pack_feature(j, at)

    host_parallelize(feature, d)
    _ = len(words)
    _ = len(kinds)
    _ = len(outi)
    _ = len(outf)
    _ = len(cv)
    _ = len(cb)


def _bin_pack_feature(j: Int, at: Int):
    """Feature j's PACK of woe_binning (bindings/prep_scorecard_native_door.mojo `_woe_binning` PACK, one feature):
    `at` the word list _woe_binning builds (d, n, bmax, s, cstride, kinds, special, outi, outf, cv, cb, then the
    output addresses 6 .. 26 at 11 .. 31)."""
    var p = _IP(unsafe_from_address=at)
    var d = p[0]
    var n = p[1]
    var bmax = p[2]
    var s = p[3]
    var cstride = p[4]
    var kinds = _I32P(unsafe_from_address=p[5])
    var special = _F32P(unsafe_from_address=p[6])
    var rows = sc_rows(bmax)
    var oi = sc_oi_stride(bmax)
    var of_ = sc_of_stride(bmax)
    var hi = _I32P(unsafe_from_address=p[7]) + j * oi
    var hf = _F32P(unsafe_from_address=p[8]) + j * of_
    var cvp = _F32P(unsafe_from_address=p[9]) + j * n
    var cbp = _I32P(unsafe_from_address=p[10]) + j * n
    # the [d] vectors (outputs 6 .. 15 at 11 .. 20)
    _I32P(unsafe_from_address=p[11])[j] = hi[SCO_NBINS]
    _I32P(unsafe_from_address=p[12])[j] = hi[SCO_NPREBINS]
    _I32P(unsafe_from_address=p[13])[j] = hi[SCO_NVALID]
    _F32P(unsafe_from_address=p[14])[j] = hf[SCF_IV]
    _F32P(unsafe_from_address=p[15])[j] = hf[SCF_JS]
    _I32P(unsafe_from_address=p[16])[j] = hi[SCO_STATUS]
    _I32P(unsafe_from_address=p[17])[j] = hi[SCO_TREND]
    _I32P(unsafe_from_address=p[18])[j] = kinds[j]
    var nsp = Int(hi[SCO_NSPLITS])
    _I32P(unsafe_from_address=p[19])[j] = Int32(nsp)
    var cat = Int(kinds[j]) == SC_KIND_CATEGORICAL
    var nc = Int(hi[SCO_NCAT]) if cat else 0
    _I32P(unsafe_from_address=p[20])[j] = Int32(nc)
    # the tables, row-major (d, rows) flat (outputs 16 .. 22 at 21 .. 27)
    var pc = _I32P(unsafe_from_address=p[21]) + j * rows
    var pe = _I32P(unsafe_from_address=p[22]) + j * rows
    var pn = _I32P(unsafe_from_address=p[23]) + j * rows
    var per = _F32P(unsafe_from_address=p[24]) + j * rows
    var pw = _F32P(unsafe_from_address=p[25]) + j * rows
    var pi = _F32P(unsafe_from_address=p[26]) + j * rows
    var pj = _F32P(unsafe_from_address=p[27]) + j * rows
    for r in range(rows):  # this feature's table rows
        pc[r] = hi[SCO_HEAD + 3 * r]
        pe[r] = hi[SCO_HEAD + 3 * r + 1]
        pn[r] = hi[SCO_HEAD + 3 * r + 2]
        per[r] = hf[SCF_HEAD + bmax + 4 * r]
        pw[r] = hf[SCF_HEAD + bmax + 4 * r + 1]
        pi[r] = hf[SCF_HEAD + bmax + 4 * r + 2]
        pj[r] = hf[SCF_HEAD + bmax + 4 * r + 3]
    # the splits, (d, bmax) flat: feature j's first n_splits[j] words (output 23 at 28)
    var ps = _F32P(unsafe_from_address=p[28]) + j * bmax
    for i in range(bmax):  # this feature's split slots
        ps[i] = hf[SCF_HEAD + i] if i < nsp else Float32(0.0)
    # the categories and their bins, (k, d): column j (outputs 24, 25 at 29, 30)
    var kv = _F32P(unsafe_from_address=p[29])
    var kb = _I32P(unsafe_from_address=p[30])
    for c in range(cstride):  # this feature's category slots
        kv[c * d + j] = cvp[c] if c < nc else Float32(0.0)
        kb[c * d + j] = cbp[c] if c < nc else Int32(0)
    # the binning column (module note; output 26 at 31)
    var m = _FP(unsafe_from_address=p[31])
    var sp = max(s, 1)
    var cw = max(cstride, 1)
    m[0 * d + j] = SC_FN_BINNING_TAG
    m[1 * d + j] = Float64(bmax)
    m[2 * d + j] = Float64(s)
    m[3 * d + j] = Float64(cstride)
    m[4 * d + j] = Float64(Int(kinds[j]))
    for k in range(sp):  # the special codes (every column holds them)
        m[(SC_FN_BINNING_HEAD + k) * d + j] = Float64(special[k]) if k < s else 0.0
    var base_i = SC_FN_BINNING_HEAD + sp
    for i in range(oi):  # this feature's table int words
        m[(base_i + i) * d + j] = Float64(Int(hi[i]))
    var base_f = base_i + oi
    for i in range(of_):  # this feature's table float words
        m[(base_f + i) * d + j] = Float64(hf[i])
    var base_c = base_f + of_
    var base_b = base_c + cw
    for c in range(cw):  # this feature's categories and their bins
        m[(base_c + c) * d + j] = Float64(cvp[c]) if c < nc else 0.0
        m[(base_b + c) * d + j] = Float64(Int(cbp[c])) if c < nc else 0.0


# ---- woe_transform
#
# a  1 X (f32 n x d), 2 binning (f64 w x d), outputs 3 transformed (f32 n x d; metric != 'indices'), 4 indices
#    (i32 n x d; metric 'indices')
# ints 0 n, 1 d, 2 w, 3 metric code; floats 0 metric_special, 1 metric_missing (SC_FN_EMPIRICAL: 'empirical')


def _woe_transform(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises:
    var fn_name = String("woe_transform")
    var bn = _bin_read(a[2], q[2], q[1], fn_name)
    var metric = q[3]
    var consts = List[Float64](length=2, fill=0.0)
    var given = List[Int](length=2, fill=1)
    for c in range(2):  # small-loop(metric_special, metric_missing)
        if f[c] == SC_FN_EMPIRICAL:
            given[c] = 0
        else:
            consts[c] = f[c]
    var rows = q[0]
    var fa = a[3] if metric != SC_METRIC_INDICES else 0
    var ia = a[4] if metric == SC_METRIC_INDICES else 0
    if fa == 0 and ia == 0:
        raise Error("RuntimeError: woe_transform: no output buffer for the metric")
    var addresses: List[Int] = [a[1], Int(bn.kinds.unsafe_ptr()), Int(bn.special.unsafe_ptr()),
                                Int(bn.bi.unsafe_ptr()), Int(bn.bf.unsafe_ptr()), Int(bn.cv.unsafe_ptr()),
                                Int(bn.cb.unsafe_ptr()), 0, fa, ia]
    var ints: List[Int] = [rows, bn.d, bn.s, bn.bmax, bn.cstride, metric, given[0], given[1]]
    var floats: List[Float64] = [consts[0], consts[1], 0.0]
    _call(table, SC_OP_BIN_APPLY, addresses, ints, floats)
    _ = bn.d


# ---- select_features_by_iv
#
# a  1 binning (f64 w x d), outputs 2 indices (i32, data: bound d), 3 sizes (1 i64: the count)
# ints 0 w, 1 d, 2 top (SC_FN_NONE: None), 3 the capacity of output 2; floats 0 min_iv, 1 max_iv (NaN: None)


def _select_by_iv(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises:
    var fn_name = String("select_features_by_iv")
    var bn = _bin_read(a[1], q[0], q[1], fn_name)
    var lo = f[0]
    var has_hi = _given_f(f[1])
    var hi = f[1] if has_hi else 0.0
    var top = bn.d
    if _given(q[2]):
        top = q[2]
        if top < 1:
            raise Error("ValueError: select_features_by_iv: top must be a positive integer or None")
    var order = List[Int32](length=max(bn.d, 1), fill=Int32(0))
    var kept = List[Int32](length=1, fill=Int32(0))
    var addresses: List[Int] = [Int(bn.bf.unsafe_ptr()), Int(order.unsafe_ptr()), Int(kept.unsafe_ptr())]
    var ints: List[Int] = [bn.d, bn.bmax, Int(has_hi), Int(bitcast[DType.int64](lo)), Int(bitcast[DType.int64](hi))]
    _call(table, SC_OP_IV_SELECT, addresses, ints, List[Float64]())
    var count = min(Int(kept[0]), top)
    _capacity(count, q[3], "select_features_by_iv's indices")
    if count > 0:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=a[2]), src=_I32P(unsafe_from_address=Int(order.unsafe_ptr())),
                      count=count)
    _put_i64(a[3], count)
    _ = len(order)
    _ = len(kept)
    _ = bn.d


# ---- scorecard_points
#
# a  1 binning (f64 w x d), 2 coef (f32 r or r x c), 3 intercept (one binary64: a number or a one-element array,
#    lent), 4 scaling_method_params' values (binary64; 0: None), 5 their keys (UTF-8, "\x1f"-joined; S-DICT),
#    outputs 6 points (f32 flat d x (max_n_bins + 3)), 7 factor, 8 offset, 9 min_log_odds, 10 max_log_odds,
#    11 intercept_points (f64), 12 _points (f64 (6 + max_n_bins + 3) x d), 13 sizes (2 i64)
# ints 0 w, 1 d, 2 r, 3 c, 4 the intercept's count, 5 scaling_method (0 None, 1 'pdo_odds', 2 'min_max'), 6 the
#    params' count, 7 their keys'
#    byte length, 8 intercept_based, 9 reverse_scorecard, 10 rounding, 11 the capacity of output 6, 12 of output 12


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
        if i == keys_length or bytes[i] == UInt8(0x1F):
            if index < count and i - start == key.byte_length():
                var same = True
                var kb = key.as_bytes()
                for k in range(i - start):  # small-loop(one key's bytes)
                    if bytes[start + k] != kb[k]:
                        same = False
                        break
                if same:
                    found = True
                    return _FP(unsafe_from_address=values_at)[index]
            index += 1
            start = i + 1
    return 0.0


def _points(a: _IP, q: _IP, table: NativeDescriptorCall) raises:
    var fn_name = String("scorecard_points")
    var bn = _bin_read(a[1], q[0], q[1], fn_name)
    var r = q[2]
    var c = q[3]
    if r * c != bn.d:
        raise Error("ValueError: scorecard_points: coef must hold one coefficient per binned feature (" + String(bn.d)
                    + "), as an (n_features,) or (1, n_features) array")
    if q[4] != 1 or a[3] == 0:
        raise Error("ValueError: scorecard_points: intercept must be a number or a one-element array")
    var icpt = _FP(unsafe_from_address=a[3])[0]
    # the schema's codes: None 0 (an enum packs nothing for None), 'pdo_odds' 1, 'min_max' 2
    var method = SC_SCALE_NONE if q[5] == 0 else (SC_SCALE_PDO_ODDS if q[5] == 1 else SC_SCALE_MIN_MAX)
    var has_params = a[4] != 0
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
            var v = _dict_value(a[5], q[7], a[4], q[6], "pdo", found)
            if found:
                pdo = v
            v = _dict_value(a[5], q[7], a[4], q[6], "odds", found)
            if found:
                odds = v
            v = _dict_value(a[5], q[7], a[4], q[6], "scorecard_points", found)
            if found:
                pts0 = v
        if not (pdo > 0.0) or not (odds > 0.0):
            raise Error("ValueError: scorecard_points: pdo and odds must be positive")
    elif method == SC_SCALE_MIN_MAX:
        var has_min = False
        var has_max = False
        smin = _dict_value(a[5], q[7], a[4], q[6], "min", has_min)
        smax = _dict_value(a[5], q[7], a[4], q[6], "max", has_max)
        if not has_params or not has_min or not has_max:
            raise Error("ValueError: scorecard_points: min_max scaling needs scaling_method_params "
                        + "{'min': ..., 'max': ...}")
        if not (smin < smax):
            raise Error("ValueError: scorecard_points: min must be < max")
    var rows = sc_rows(bn.bmax)
    _capacity(bn.d * rows, q[11], "scorecard_points' points")
    _capacity((SC_FN_POINTS_HEAD + rows) * bn.d, q[12], "scorecard_points' _points")
    var scale = List[Float32](length=5, fill=Float32(0.0))
    var addresses: List[Int] = [Int(bn.kinds.unsafe_ptr()), Int(bn.bi.unsafe_ptr()), Int(bn.bf.unsafe_ptr()), a[2],
                                a[6], Int(scale.unsafe_ptr())]
    var ints: List[Int] = [bn.d, bn.bmax, method, q[8], q[9], q[10]]
    var floats: List[Float64] = [icpt, pdo, odds, pts0, smin, smax]
    _call(table, SC_OP_POINTS, addresses, ints, floats)
    _put_f64(a[7], Float64(scale[0]))
    _put_f64(a[8], Float64(scale[1]))
    _put_f64(a[9], Float64(scale[2]))
    _put_f64(a[10], Float64(scale[3]))
    _put_f64(a[11], Float64(scale[4]))
    var sizes = _I64P(unsafe_from_address=a[13])
    sizes[0] = Int64(bn.d * rows)
    sizes[1] = Int64(SC_FN_POINTS_HEAD + rows)
    # the points matrix (module note): (6 + rows) x d, column per feature (model-sized: d x rows words)
    var m = _FP(unsafe_from_address=a[12])
    var pts = _F32P(unsafe_from_address=a[6])
    var d = bn.d
    for j in range(d):  # small-loop(features: one column of model-sized words each)
        m[j] = SC_FN_POINTS_TAG
        for k in range(5):  # small-loop(the five scale words)
            m[(1 + k) * d + j] = Float64(scale[k])
        for i in range(rows):  # small-loop(this feature's points)
            m[(SC_FN_POINTS_HEAD + i) * d + j] = Float64(pts[j * rows + i])
    _ = len(scale)
    _ = bn.d


# ---- scorecard_score
#
# a  1 X (f32 n x d), 2 binning (f64 w x d), 3 points (f64 p x e: scorecard_points' _points), output 4 the scores (f32 n)
# ints 0 n, 1 d, 2 w, 3 p, 4 e


def _score(a: _IP, q: _IP, table: NativeDescriptorCall) raises:
    var fn_name = String("scorecard_score")
    var bn = _bin_read(a[2], q[2], q[1], fn_name)
    var rows = sc_rows(bn.bmax)
    var pm = _FP(unsafe_from_address=a[3])
    var p = q[3]
    var e = q[4]
    if p < 1 or e < 1 or pm[0] != SC_FN_POINTS_TAG:
        raise Error("TypeError: scorecard_score: points must be the dict scorecard_points returned")
    if p != SC_FN_POINTS_HEAD + rows or e != bn.d:
        raise Error("ValueError: scorecard_score: points do not belong to this binning")
    var d = bn.d
    var points = List[Float32](length=d * rows, fill=Float32(0.0))
    for j in range(d):  # small-loop(features: the points table back to float32, model-sized)
        for i in range(rows):  # small-loop(this feature's points)
            points[j * rows + i] = Float32(pm[(SC_FN_POINTS_HEAD + i) * e + j])
    var base_pts = Float64(Float32(pm[5 * e]))
    var addresses: List[Int] = [a[1], Int(bn.kinds.unsafe_ptr()), Int(bn.special.unsafe_ptr()),
                                Int(bn.bi.unsafe_ptr()), Int(bn.bf.unsafe_ptr()), Int(bn.cv.unsafe_ptr()),
                                Int(bn.cb.unsafe_ptr()), Int(points.unsafe_ptr()), a[4], 0]
    var ints: List[Int] = [q[0], d, bn.s, bn.bmax, bn.cstride, SC_METRIC_SCORE, 1, 1]
    var floats: List[Float64] = [0.0, 0.0, base_pts]
    _call(table, SC_OP_BIN_APPLY, addresses, ints, floats)
    _ = len(points)
    _ = bn.d


# ---- population_stability_index / characteristic_stability_index
#
# a  1 expected (f32 ne x d), 2 actual (f32 na x da)
#    PSI outputs 3 psi (f64), 4 edges (f32, data: bound b), 5 expected_count, 6 actual_count (i32), 7 expected_pct,
#      8 actual_pct, 9 contribution (f32) (data: bound b + 1), 10 sizes (2 i64: the edges, the rows)
#    CSI outputs 3 csi (f32 d), 4 n_bins (i32 d), 5 edges (f32 b x d, column j's first n_bins[j] - 1 rows),
#      6 expected_count, 7 actual_count (i32 (b + 1) x d), 8 expected_pct, 9 actual_pct, 10 contribution (f32
#      (b + 1) x d): Python's (d, b + 1) tables given transposed (column per feature)
# ints 0 ne, 1 d, 2 na, 3 da, 4 bins, 5 strategy (SC_PSI_*), 6 .. 12 the capacities of outputs 4 .. 10;
# floats 0 eps


def _stability(columns: Bool, a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises:
    var fn_name = String("characteristic_stability_index") if columns else String("population_stability_index")
    var ne = q[0]
    var d = q[1]
    var na = q[2]
    var da = q[3]
    if ne < 1 or d < 1:
        raise Error("ValueError: " + fn_name + ": expected must not be empty")
    if na < 1 or da < 1:
        raise Error("ValueError: " + fn_name + ": actual must not be empty")
    if columns:
        if d != da:
            raise Error("ValueError: characteristic_stability_index: expected and actual must be 2-D with the same "
                        + "columns")
    elif d != 1 or da != 1:
        raise Error("ValueError: population_stability_index: expected and actual must be 1-D; use "
                    + "characteristic_stability_index for columns")
    var method = q[5]
    var nb = q[4]
    if nb < 2:
        raise Error("ValueError: " + fn_name + ": bins must be an integer >= 2 or 1-D interior edges")
    var eps = f[0]
    if not (eps > 0.0 and eps < 1.0):
        raise Error("ValueError: " + fn_name + ": eps must be in (0, 1)")
    var oi_s = sc_psi_oi_stride(nb)
    var of_s = sc_psi_of_stride(nb)
    var outi = List[Int32](length=d * oi_s, fill=Int32(0))
    var outf = List[Float32](length=d * of_s, fill=Float32(0.0))
    var given = List[Float32](length=1, fill=Float32(0.0))
    var addresses: List[Int] = [a[1], a[2], Int(given.unsafe_ptr()), Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr())]
    var ints: List[Int] = [ne, na, d, nb, method, 0]
    var floats: List[Float64] = [eps]
    _call(table, SC_OP_PSI, addresses, ints, floats)
    _ = len(given)
    for j in range(d):  # small-loop(columns: the status words)
        if Int(outi[j * oi_s + 1]) != 0:
            raise Error("ValueError: " + fn_name + ": bins edges must be strictly increasing")
    if not columns:
        var n_edges = Int(outi[0])
        var nbins = n_edges + 1
        _capacity(n_edges, q[6], "the PSI edges")
        _capacity(nbins + 1, q[7], "the PSI rows")
        _put_f64(a[3], Float64(outf[0]))
        var pe = _F32P(unsafe_from_address=a[4])
        for k in range(n_edges):  # small-loop(the edges)
            pe[k] = outf[4 + k]
        var pec = _I32P(unsafe_from_address=a[5])
        var pac = _I32P(unsafe_from_address=a[6])
        var pep = _F32P(unsafe_from_address=a[7])
        var pap = _F32P(unsafe_from_address=a[8])
        var pco = _F32P(unsafe_from_address=a[9])
        for r in range(nbins + 1):  # small-loop(bins: the nbins bins, then the missing row)
            var src = r if r < nbins else nb
            pec[r] = outi[2 + src]
            pac[r] = outi[2 + (nb + 1) + src]
            pep[r] = outf[4 + nb + src]
            pap[r] = outf[4 + nb + (nb + 1) + src]
            pco[r] = outf[4 + nb + 2 * (nb + 1) + src]
        var sizes = _I64P(unsafe_from_address=a[10])
        sizes[0] = Int64(n_edges)
        sizes[1] = Int64(nbins + 1)
        _ = len(outi)
        _ = len(outf)
        return
    var pcs = _F32P(unsafe_from_address=a[3])
    var pnb = _I32P(unsafe_from_address=a[4])
    var pe = _F32P(unsafe_from_address=a[5])
    var pec = _I32P(unsafe_from_address=a[6])
    var pac = _I32P(unsafe_from_address=a[7])
    var pep = _F32P(unsafe_from_address=a[8])
    var pap = _F32P(unsafe_from_address=a[9])
    var pco = _F32P(unsafe_from_address=a[10])
    for j in range(d):  # small-loop(columns: the tables, model-sized)
        var hi = j * oi_s
        var hf = j * of_s
        pcs[j] = outf[hf]
        var n_edges = Int(outi[hi])
        pnb[j] = Int32(n_edges + 1)
        for k in range(nb):  # small-loop(the edge rows: this column's first n_edges)
            pe[k * d + j] = outf[hf + 4 + k] if k < n_edges else Float32(0.0)
        for r in range(nb + 1):  # small-loop(bins)
            pec[r * d + j] = outi[hi + 2 + r]
            pac[r * d + j] = outi[hi + 2 + (nb + 1) + r]
            pep[r * d + j] = outf[hf + 4 + nb + r]
            pap[r * d + j] = outf[hf + 4 + nb + (nb + 1) + r]
            pco[r * d + j] = outf[hf + 4 + nb + 2 * (nb + 1) + r]
    _ = len(outi)
    _ = len(outf)


# ---- ks_2samp
#
# a  1 data1 (f32 n1 x d), 2 data2 (f32 n2 x d2), 3 alternative (UTF-8, lent), outputs 4 statistic, 5 pvalue,
#    6 statistic_location (f32 d), 7 statistic_sign (i32 d)
# ints 0 n1, 1 d, 2 n2, 3 d2, 4 the alternative's byte length, 5 method (SC_KS_*), 6 axis, 7 nan_policy (0 propagate,
#    1 raise), 8 keepdims


def _alternative(at: Int, length: Int) raises -> Int:
    """SciPy _stats_py.py:8047-8048 (the door's rule): the first letter, any case, names the alternative."""
    var first = Int(_U8P(unsafe_from_address=at)[0]) if (at != 0 and length > 0) else 0
    if first >= 65 and first <= 90:
        first += 32
    if first == 116:  # t
        return SC_KS_TWO_SIDED
    if first == 103:  # g
        return SC_KS_GREATER
    if first == 108:  # l
        return SC_KS_LESS
    raise Error("ValueError: ks_2samp: alternative must be 'two-sided', 'less' or 'greater'")


def _ks_2samp(a: _IP, q: _IP, table: NativeDescriptorCall) raises:
    var alternative = _alternative(a[3], q[4])
    if q[8] != 0:
        raise Error("NotImplementedError: ks_2samp: keepdims=True is not supported")
    var n1 = q[0]
    var d = q[1]
    var n2 = q[2]
    if n1 < 1 or d < 1:
        raise Error("ValueError: ks_2samp: data1 must not be empty")
    if n2 < 1 or q[3] < 1:
        raise Error("ValueError: ks_2samp: data2 must not be empty")
    if q[3] != d:
        raise Error("ValueError: ks_2samp: data1 and data2 must both be 1-D, or 2-D with the same columns")
    var axis = q[6]
    # a 1-D sample through C is one column: axis 0 or -1 (1-D) and -2 (2-D) name its rows
    if (axis != 0 and axis != -1 and axis != -2) or (d > 1 and axis == -1):
        raise Error("NotImplementedError: ks_2samp: only axis=0 (the samples along the rows) is supported")
    var outi = List[Int32](length=d * SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=d * SC_KS_OF, fill=Float32(0.0))
    var addresses: List[Int] = [a[1], a[2], Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr())]
    var ints: List[Int] = [n1, n2, d, alternative, q[5], 0]
    _call(table, SC_OP_KS, addresses, ints, List[Float64]())
    if q[7] == 1:
        for j in range(d):  # small-loop(columns: the NaN words)
            if Int(outi[j * SC_KS_OI + 1]) == -1:
                raise Error("ValueError: ks_2samp: the input contains NaN")
    var pst = _F32P(unsafe_from_address=a[4])
    var ppv = _F32P(unsafe_from_address=a[5])
    var plc = _F32P(unsafe_from_address=a[6])
    var psg = _I32P(unsafe_from_address=a[7])
    for j in range(d):  # small-loop(columns: the results)
        pst[j] = outf[j * SC_KS_OF]
        ppv[j] = outf[j * SC_KS_OF + 1]
        plc[j] = outf[j * SC_KS_OF + 2]
        psg[j] = outi[j * SC_KS_OI]
    _ = len(outi)
    _ = len(outf)


# ---- scorecard_ks
#
# a  1 y_true (labels, dtype in ints 2), 2 y_score (f32 n), outputs 3 statistic, 4 pvalue, 5 threshold (f64),
#    6 n_event, 7 n_non_event (i64)
# ints 0 ny, 1 n, 2 y dtype


def _scorecard_ks(a: _IP, q: _IP, table: NativeDescriptorCall) raises:
    var fn_name = String("scorecard_ks")
    var n = q[1]
    var codes = List[Int32]()
    var labels = _binary_codes(a[1], q[0], q[2], n, fn_name, codes)
    var outi = List[Int32](length=SC_KS_OI, fill=Int32(0))
    var outf = List[Float32](length=SC_KS_OF, fill=Float32(0.0))
    var addresses: List[Int] = [a[2], Int(codes.unsafe_ptr()), Int(outi.unsafe_ptr()), Int(outf.unsafe_ptr())]
    var ints: List[Int] = [n, 0, 1, SC_KS_TWO_SIDED, SC_KS_AUTO, 1]
    _call(table, SC_OP_KS, addresses, ints, List[Float64]())
    _ = len(codes)
    _ = labels.count()
    _put_f64(a[3], Float64(outf[0]))
    _put_f64(a[4], Float64(outf[1]))
    _put_f64(a[5], Float64(outf[2]))
    _put_i64(a[6], Int(outi[2]))
    _put_i64(a[7], Int(outi[3]))


# ---- logistic_inference
#
# a  1 X (f32 n x d), 2 y (labels, dtype in ints 3), outputs 3 params, 4 bse, 5 tvalues, 6 pvalues (f32, data: bound
#    d + 1), 7 _conf_int (f32 flat k x 2), 8 _cov_params (f32 flat k x k), 9 llf, 10 llnull, 11 llr, 12 llr_pvalue,
#    13 prsquared, 14 aic, 15 bic (f64), 16 df_model, 17 df_resid, 18 nobs, 19 k_constant, 20 penalized (i64),
#    21 _alpha (f64), 22 sizes (3 i64: k, 2k, k * k)
# ints 0 n, 1 d, 2 ny, 3 y dtype, 4 the estimator's state handle (S-EST), 5 cov_type (SC_COV_*), 6 .. 8 the
#    capacities of outputs 3, 7, 8; floats 0 alpha


struct _Model(Movable):
    """What the door reads of the fitted LogisticRegression (bindings/prep_scorecard_native_door.mojo
    `_logistic_inference`): the L2 strength, the intercept flag, the coefficients, the intercept, the classes."""
    var lam: Float64
    var icpt: Int
    var coef: List[Float32]
    var intercept: Float32
    var classes: List[Float64]

    def __init__(out self):
        self.lam = 0.0
        self.icpt = 1
        self.coef = List[Float32]()
        self.intercept = Float32(0.0)
        self.classes = List[Float64]()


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
        return Float64(_F32P(unsafe_from_address=r.data)[at])
    if r.dtype == MEMBER_F64:
        return _FP(unsafe_from_address=r.data)[at]
    if r.dtype == MEMBER_I32:
        return Float64(Int(_I32P(unsafe_from_address=r.data)[at]))
    return Float64(_I64P(unsafe_from_address=r.data)[at])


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
    var fn_name = String("logistic_inference")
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
    if penalty.kind != SCHEMA_VALUE_NONE:
        if penalty.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: logistic_inference: the estimator's penalty is not a string")
        if penalty.text == "l2":
            var cv = _param_value(record.keys, record.values, names, defaults, "C")
            if cv.kind == SCHEMA_VALUE_NONE or cv.kind == SCHEMA_VALUE_TEXT or cv.kind == SCHEMA_VALUE_BOOL:
                raise Error("TypeError: logistic_inference: the estimator's C must be a real number")
            if not (cv.number > 0.0):
                raise Error("ValueError: logistic_inference: the estimator's C must be > 0")
            model.lam = 1.0 / cv.number
        elif penalty.text == "l1" or penalty.text == "elasticnet":
            raise Error("NotImplementedError: logistic_inference: a fit with an l1 part has no observed-information "
                        + "standard errors; refit with penalty='l2' or None")
        else:
            raise Error("ValueError: logistic_inference: unknown penalty " + penalty.text)
    var cw = _param_value(record.keys, record.values, names, defaults, "class_weight")
    if cw.kind != SCHEMA_VALUE_NONE:
        raise Error("NotImplementedError: " + fn_name + ": a class-weighted fit is not supported (the information "
                    + "matrix of unweighted records)")
    var fi = _param_value(record.keys, record.values, names, defaults, "fit_intercept")
    model.icpt = 0 if (fi.kind != SCHEMA_VALUE_NONE and fi.kind != SCHEMA_VALUE_TEXT and fi.number == 0.0) else 1
    if coef.rows > 1 and coef.cols > 1:
        raise Error("NotImplementedError: logistic_inference: a multinomial fit (more than two classes) is not "
                    + "supported")
    var pf = max(coef.rows, 1) * max(coef.cols, 1)
    for i in range(pf):  # small-loop(the coefficients, model-sized)
        model.coef.append(Float32(_attr_value(coef, i)))
    if model.icpt != 0:
        var ia = schema_attribute_find(e, "intercept_")
        var intercept = schema_attribute_read(entry[].plan, record, entry[].state, e, ia)
        model.intercept = Float32(_attr_value(intercept, 0))
    var ca = schema_attribute_find(e, "classes_")
    if ca < 0:
        raise Error("RuntimeError: logistic_inference: this LogisticRegression instance has no classes_")
    var classes = schema_attribute_read(entry[].plan, record, entry[].state, e, ca)
    if classes.text:
        raise Error("ValueError: logistic_inference: y must hold the estimator's two classes")
    for c in range(max(classes.rows, 1) * max(classes.cols, 1)):  # small-loop(the classes)
        model.classes.append(_attr_value(classes, c))
    return model^


def _logistic_inference(a: _IP, q: _IP, f: _FP, table: NativeDescriptorCall) raises:
    var model = _model(q[4])
    var pf = len(model.coef)
    var icpt = model.icpt
    var n = q[0]
    if q[1] != pf:
        raise Error("ValueError: logistic_inference: X has " + String(q[1]) + " features, the estimator was fitted "
                    + "with " + String(pf))
    var k = pf + icpt
    if n <= k:
        raise Error("ValueError: logistic_inference: needs more rows than parameters (" + String(k) + ")")
    var codes = List[Int32]()
    var labels = member_labels_encode(MemberMatrix(a[2], q[2], 1, q[3]), "logistic_inference", codes)
    if q[2] != n:
        raise Error("ValueError: logistic_inference: X has " + String(n) + " rows but y has " + String(q[2]))
    var same = labels.count() == len(model.classes) and not labels.is_text()
    for c in range(labels.count() if same else 0):  # small-loop(the classes)
        same = same and _label_value(labels, c) == model.classes[c]
    if not same:
        raise Error("ValueError: logistic_inference: y must hold the estimator's two classes")
    var cov_type = q[5]
    var alpha = f[0]
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: logistic_inference: alpha must be in (0, 1)")
    _capacity(k, q[6], "logistic_inference's vectors")
    _capacity(2 * k, q[7], "logistic_inference's conf_int")
    _capacity(k * k, q[8], "logistic_inference's cov_params")
    # beta: the intercept first (statsmodels' const column), then the coefficients
    var beta = List[Float32](length=k, fill=Float32(0.0))
    if icpt != 0:
        beta[0] = model.intercept
    for i in range(pf):  # small-loop(the coefficients)
        beta[icpt + i] = model.coef[i]
    var vec = List[Float32](length=6 * k, fill=Float32(0.0))
    var scal = List[Float32](length=SC_LOGIT_SCALARS + 1, fill=Float32(0.0))
    var status = List[Int32](length=1, fill=Int32(0))
    var addresses: List[Int] = [a[1], Int(codes.unsafe_ptr()), Int(beta.unsafe_ptr()), Int(vec.unsafe_ptr()), a[8],
                                Int(scal.unsafe_ptr()), Int(status.unsafe_ptr())]
    var ints: List[Int] = [n, pf, icpt, cov_type]
    var floats: List[Float64] = [model.lam, alpha]
    _call(table, SC_OP_LOGIT, addresses, ints, floats)
    _ = len(codes)
    _ = labels.count()
    _ = len(beta)
    if Int(status[0]) != 0:
        raise Error("ValueError: logistic_inference: the information matrix is not positive definite (perfect "
                    + "separation or collinear features)")
    for v in range(4):  # small-loop(params, bse, tvalues, pvalues: k words each)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=a[3 + v]),
                      src=_F32P(unsafe_from_address=Int(vec.unsafe_ptr())) + v * k, count=k)
    var ci = _F32P(unsafe_from_address=a[7])
    for i in range(k):  # small-loop(parameters: the intervals)
        ci[2 * i] = vec[4 * k + i]
        ci[2 * i + 1] = vec[5 * k + i]
    for s in range(7):  # small-loop(llf, llnull, llr, llr_pvalue, prsquared, aic, bic)
        _put_f64(a[9 + s], Float64(scal[s]))
    _put_i64(a[16], k - icpt)
    _put_i64(a[17], n - k)
    _put_i64(a[18], n)
    _put_i64(a[19], icpt)
    _put_i64(a[20], 1 if model.lam > 0.0 else 0)
    _put_f64(a[21], alpha)
    var sizes = _I64P(unsafe_from_address=a[22])
    sizes[0] = Int64(k)
    sizes[1] = Int64(2 * k)
    sizes[2] = Int64(k * k)
    _ = len(vec)
    _ = len(scal)
    _ = len(status)


# ---- THE ENTRY


def scorecard_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The scorecard and inference functions (module note); answers 0 in the result word."""
    try:
        if (na != SC_FN_ADDRESSES or np != SC_FN_INTS or nf != SC_FN_FLOATS or aa == 0 or pp == 0 or ff == 0
                or result == 0):
            raise Error("RuntimeError: scorecard function entry: the request layout differs")
        if operation < 0 or operation >= SC_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown scorecard function " + String(operation))
        var a = _IP(unsafe_from_address=aa)
        var q = _IP(unsafe_from_address=pp)
        var f = _FP(unsafe_from_address=ff)
        if a[SC_FN_TABLE_SLOT] == 0:
            raise Error("RuntimeError: scorecard function entry: no table entry in slot " + String(SC_FN_TABLE_SLOT))
        var table = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[SC_FN_TABLE_SLOT])[0]
        if operation == SC_FN_WOE_BINNING:
            _woe_binning(a, q, f, table)
        elif operation == SC_FN_WOE_TRANSFORM:
            _woe_transform(a, q, f, table)
        elif operation == SC_FN_SELECT_BY_IV:
            _select_by_iv(a, q, f, table)
        elif operation == SC_FN_POINTS:
            _points(a, q, table)
        elif operation == SC_FN_SCORE:
            _score(a, q, table)
        elif operation == SC_FN_PSI or operation == SC_FN_CSI:
            _stability(operation == SC_FN_CSI, a, q, f, table)
        elif operation == SC_FN_KS_2SAMP:
            _ks_2samp(a, q, table)
        elif operation == SC_FN_SCORECARD_KS:
            _scorecard_ks(a, q, table)
        else:
            _logistic_inference(a, q, f, table)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
