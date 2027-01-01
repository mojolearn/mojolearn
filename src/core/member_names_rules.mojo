# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OTHER NAMES RULES of get_feature_names_out IN CORE (lane lack-b, 2026-12-07). Python-free.

core/member_names.mojo answers scikit-learn's PREFIXED rule (`<class><i>`). The old package's transformers follow
several more rules (bindings/mojolearn/_feature_names.py kinds, bodies in bindings/feature_names_pack.mojo); this
file holds, in Mojo, the ones whose fitted inputs the C state already gives:

- NAMES_KIND_ONE_TO_ONE (0; scikit-learn's OneToOneFeatureMixin, feature_names_pack.mojo :630-632): the input names,
  one per column: `input_features` when given (its length checked against n_features_in_), else `x0` .. `x{d-1}`.
  StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, Binarizer, Normalizer, QuantileTransformer,
  PowerTransformer, OrdinalEncoder and the count-data transformers.
- NAMES_KIND_MASKED (2; SelectorMixin, `_masked` :366-378): the input names whose fitted mask word (the method's
  names attribute, one word per input column) is not zero. HighlyVariableGenes (`highly_variable_`).
- NAMES_KIND_SPLINE (5; `_spline` :451-463): `<input>_sp_<j>` for j below n_features_out_ / n_features_in_, column
  after column. SplineTransformer (`n_features_out_`).

Lane lack-b2 adds the rules whose inputs are the member's own export blocks or NEW words (no public attribute):
NAMES_KIND_ONEHOT (3), _POLYNOMIAL (4), _KBINS (6), _KEEP_INDICATOR (7, SimpleImputer), _TARGET (8) over
x_prep/prep_member.mojo's blocks (categories_ items, the derived powers_ / n_bins_, `_keep` / `_indicator`,
`_drop_after`, the infrequent lists, target_type_); _KNN_IMPUTER (12) and _ADDITIVE_CHI2 (13) over
core/xneighbors_member.mojo's blocks and the NEW words; and MASKED over a member block (`SchemaMethod.names_block`:
VarianceThreshold / SelectKBest's support mask). A PREFIXED count from a NEW word (`names_word`: PolynomialCountSketch's
n_components, SparseCoder's dictionary rows, the latter answered unfitted) is core/member_names.mojo's.

The C path never sees a DataFrame, so it has no `feature_names_in_` and the "input_features is not equal to
feature_names_in_" refusal never applies (as core/member_names.mojo). The NotFittedError and the length refusal are
Python's words (`_input_names` :300-339).

THE C FORM: the schema method's "names" gains "kind" ("one_to_one" | "masked" | "spline"; absent: "prefixed"), which
the generator writes as `SchemaMethod.names_kind` (lane lack-b WIRING). core/member_names.mojo
`member_feature_names` hands every kind but PREFIXED to `member_names_by_rule` below.

Cost: per get_feature_names_out call, one attribute read (a view of the state's words, no copy) and the names (a
handful of short strings); nothing here runs on fit, transform or predict. Serial by nature (metadata: one name per
column).
"""
# lane w696: `_fit_is_query`
from core.abi.abi_core import (
    MemberPlan, MemberMatrix, member_block_view, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_OP_FIT,
    MEMBER_OP_PARTIAL_FIT,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaEstimator, SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_DTYPE_TEXT
from core.member_schema_run import schema_attribute_read, SchemaAttributeRead
from core.member_host_surface import member_host_shape
from core.member_labels_types import MEMBER_LABELS_TEXT_NA  # lane w938: a missing category among texts
from core.result_store import ResultArray
from core.member_families import MEMBER_FAMILY_PREP
from core.sequence_array_format import sequence_float_text
from core.native_archive_scalar_text import archive_float_text

#: the names rules (bindings/mojolearn/_feature_names.py holds the same numbers)
comptime NAMES_KIND_ONE_TO_ONE = 0
comptime NAMES_KIND_PREFIXED = 1
comptime NAMES_KIND_MASKED = 2
comptime NAMES_KIND_SPLINE = 5
# lane lack-b2: the Prep family's own rules (bindings/feature_names_pack.mojo `_onehot`, `_polynomial`, `_kbins`,
# `_keep_indicator`, `_target`), over the member's export blocks
comptime NAMES_KIND_ONEHOT = 3
comptime NAMES_KIND_POLYNOMIAL = 4
comptime NAMES_KIND_KBINS = 6
comptime NAMES_KIND_KEEP_INDICATOR = 7
comptime NAMES_KIND_TARGET = 8
# lane lack-b2: the neighbors-family samplers' and imputer's rules (bindings/neighbors_feature_names_pyapi_door.mojo
# :139-173): KNNImputer's kept columns then its indicators; AdditiveChi2Sampler's `<x>` and `sqrt/cos/sin` columns
# (PolynomialCountSketch and SparseCoder are PREFIXED with a NEW-word count: core/member_names.mojo `names_word`)
comptime NAMES_KIND_KNN_IMPUTER = 12
comptime NAMES_KIND_ADDITIVE_CHI2 = 13
comptime _UNIT_SEPARATOR = UInt8(31)
# NumPy's scalar notation (no legacy print mode): bindings/feature_names_pack.mojo `_PRINT_MODE`
comptime _PRINT_MODE = 2147483647
# x_prep/prep_member.mojo's export blocks, by number (that member is not on the host door's import path): the category
# list items (PREP_TARGET_LIST_BLOCK + 2 j), the derived int64 words (PREP_BLOCK_DERIVED: powers_ / n_bins_), EXTRA
# (SimpleImputer's `_keep`), ANCHOR (`_indicator`; OneHotEncoder's `_drop_after`), GROUPS (TargetEncoder's
# target_type_ code), INFREQUENT (the per-column `[k, k indices]` lists)
comptime _PREP_EXTRA = MEMBER_BLOCK_FAMILY + 2
comptime _PREP_ANCHOR = MEMBER_BLOCK_FAMILY + 3
comptime _PREP_GROUPS = MEMBER_BLOCK_FAMILY + 5
comptime _PREP_INFREQUENT = MEMBER_BLOCK_FAMILY + 6
comptime _PREP_DERIVED = MEMBER_BLOCK_FAMILY + 15
comptime _PREP_LIST = MEMBER_BLOCK_FAMILY + 16
# IterativeImputer's kept / indicator column indices (core/meta_iterimp_owner.mojo II_BLOCK_INITIAL + 4 / + 6, float32)
comptime _ITERIMP_KEEP = MEMBER_BLOCK_FAMILY + 14
comptime _ITERIMP_INDICATOR = MEMBER_BLOCK_FAMILY + 16
# KBinsDiscretizer's encode word (NEW word 1: 0 'onehot', 1 'onehot-dense', 2 'ordinal'); TargetEncoder's
# target_type_ code for 'multiclass' (core/schema/prep.json text_codes)
comptime _KBINS_ORDINAL = 2
comptime _TARGET_MULTICLASS = 1


def _given_names(e: SchemaEstimator, method: String, keys: List[String],
                 values: List[SchemaValue]) raises -> Optional[List[String]]:
    """The call's `input_features` as names (a TEXTS value, or one TEXT value joined by "\\x1f"), None when not given
    or None. Any other keyword is refused in Python's TypeError words. Once per call."""
    var found: Optional[List[String]] = None
    for k in range(len(keys)):  # small-loop(the call's keywords: one)
        if keys[k] != "input_features":
            raise Error("TypeError: " + e.name + "." + method + "() got an unexpected keyword argument '" + keys[k]
                + "'")
        if values[k].kind == SCHEMA_VALUE_NONE:
            continue
        if values[k].kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: mojolearn core C API: " + e.name + "." + method + " takes input_features as TEXT "
                + "names (joined by the unit separator \\x1f) or None")
        var names = List[String]()
        if len(values[k].texts) > 0:
            for i in range(len(values[k].texts)):  # small-loop(the given names)
                names.append(values[k].texts[i].copy())
        else:
            var bytes = values[k].text.as_bytes()
            var part = List[UInt8]()
            for b in range(len(bytes)):  # small-loop(the bytes of the given names)
                if bytes[b] == _UNIT_SEPARATOR:
                    names.append(String(from_utf8=Span(part)))
                    part.clear()
                else:
                    part.append(bytes[b])
            names.append(String(from_utf8=Span(part)))
        found = names^
    return found^


def _input_names(given: Optional[List[String]], d: Int, kept: List[String]) raises -> List[String]:
    """scikit-learn's `_check_feature_names_in(self, input_features)`: the given names (equal to feature_names_in_ when
    the fit kept names, and their number n_features_in_), else the fit's kept names (`kept`: feature_names_in_, the
    record's `feature_names`), else `x0` .. `x{d-1}`. Lane deleted-doors-audit: the kept names were never read here,
    so a state fitted on a DataFrame answered x0 .. (old bindings/feature_names_pack.mojo:300 `_input_names`)."""
    if given:
        var names = given.value().copy()
        if len(kept) > 0:
            var same = len(names) == len(kept)
            if same:
                for i in range(len(names)):  # small-loop(the d input names, once per names call)
                    if names[i] != kept[i]:
                        same = False
            if not same:
                raise Error("ValueError: input_features is not equal to feature_names_in_")
        if d >= 0 and len(names) != d:
            raise Error("ValueError: input_features should have length equal to number of features (" + String(d)
                + "), got " + String(len(names)))
        return names^
    if len(kept) > 0:
        return kept.copy()
    var names = List[String](capacity=max(d, 0))
    for i in range(max(d, 0)):  # small-loop(the d input columns: metadata)
        names.append("x" + String(i))
    return names^


def _word(at: Int, dtype: Int, index: Int) raises -> Float64:
    """Element `index` of a dense view of `dtype` at address `at` (the mask's words, as fit stored them)."""
    if dtype == MEMBER_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=index])
    if dtype == MEMBER_F64:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=index]
    if dtype == MEMBER_I32:
        return Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=index])
    if dtype == MEMBER_I64:
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=index])
    if dtype == MEMBER_U8:
        return Float64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=index])
    raise Error("RuntimeError: mojolearn core: a names mask of dtype " + String(dtype))


def _mask_words(got: SchemaAttributeRead) raises -> List[Bool]:
    """The mask attribute's words in C order (row r, column c at data + (r * stride + c) elements), nonzero kept."""
    var at = got.data
    if at == 0 and len(got.owned) > 0:
        at = Int(got.owned.unsafe_ptr())
    var out = List[Bool](capacity=max(got.rows * got.cols, 0))
    if got.rows * got.cols == 0:
        return out^
    if at == 0:
        raise Error("RuntimeError: mojolearn core: a names mask with no words")
    var stride = got.stride if got.stride > 0 else got.cols
    for r in range(got.rows):  # small-loop(the mask's rows: one, or one per column)
        for c in range(got.cols):  # small-loop(the mask's words: one per input column, metadata)
            out.append(_word(at, got.dtype, r * stride + c) != 0.0)
    return out^


def _scalar(got: SchemaAttributeRead) raises -> Int:
    """A scalar attribute's value as an int (n_features_out_)."""
    if got.held:
        return Int(got.value)
    var at = got.data
    if at == 0 and len(got.owned) > 0:
        at = Int(got.owned.unsafe_ptr())
    if at == 0 or got.rows * got.cols < 1:
        raise Error("RuntimeError: mojolearn core: a names count with no value")
    return Int(_word(at, got.dtype, 0))


def _pack(names: List[String]) -> ResultArray:
    """The ONE TEXT field "names" of the RESULT: the names NUL-ended, back to back (core/member_names.mojo's form)."""
    var shown = List[UInt8]()
    for i in range(len(names)):  # small-loop(the output's names, once per call)
        var bytes = names[i].as_bytes()
        for b in range(len(bytes)):  # small-loop(the bytes of one name)
            shown.append(bytes[b])
        shown.append(UInt8(0))
    return ResultArray(String("names"), SCHEMA_DTYPE_TEXT, 1, len(names), 0, shown^)


def _view_word(v: MemberMatrix, index: Int) raises -> Float64:
    """Element `index` (row-major over rows x cols) of an export view, by its dtype (its stride and row offset)."""
    var cols = v.cols if v.cols > 0 else 1
    var stride = v.stride if v.stride > 0 else cols
    var r = index // cols
    var c = index - r * cols
    return _word(v.data, v.dtype, (v.offset + r) * stride + c)


def _view_ints(v: MemberMatrix) raises -> List[Int]:
    """The view's elements as ints (index words stored as float32, int32 or int64), row-major."""
    var out = List[Int](capacity=max(v.rows * v.cols, 0))
    if v.rows * v.cols > 0 and v.data == 0:
        raise Error("RuntimeError: mojolearn core: a names block with no words")
    for i in range(v.rows * v.cols):  # small-loop(the words of one metadata block: one per column or term)
        out.append(Int(_view_word(v, i)))
    return out^


def _float32_text(v: MemberMatrix, index: Int) raises -> String:
    """NumPy's str of a float32 category (bindings/feature_names_pack.mojo `sequence_float_text(bits, _PRINT_MODE)`)."""
    var cols = v.cols if v.cols > 0 else 1
    var stride = v.stride if v.stride > 0 else cols
    var r = index // cols
    var at = v.data + ((v.offset + r) * stride + index - r * cols) * 4
    return sequence_float_text(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)[], _PRINT_MODE)


def _label_texts(got: SchemaAttributeRead) raises -> List[String]:
    """`str(label)` of each fitted class (bindings/feature_names_pack.mojo `_label_texts`): a TEXT class as it is, an
    int in decimal, a float in NumPy's scalar notation (float32 in float32's)."""
    var out = List[String]()
    var at = got.data
    if at == 0 and len(got.owned) > 0:
        at = Int(got.owned.unsafe_ptr())
    if got.text:
        var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)
        var part = List[UInt8]()
        for b in range(got.rows * got.cols):  # small-loop(the bytes of the fitted classes: metadata)
            if bytes[unsafe_offset=b] == 0:
                out.append(String(from_utf8=Span(part)))
                part.clear()
            else:
                part.append(bytes[unsafe_offset=b])
        return out^
    var stride = got.stride if got.stride > 0 else got.cols
    for r in range(got.rows):  # small-loop(the classes' rows: one)
        for c in range(got.cols):  # small-loop(the fitted classes: metadata)
            var k = r * stride + c
            if got.dtype == MEMBER_F64:
                out.append(archive_float_text(MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k], 8,
                                              _PRINT_MODE))
            elif got.dtype == MEMBER_F32:
                out.append(sequence_float_text(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=k],
                                               _PRINT_MODE))
            else:
                out.append(String(Int(_word(at, got.dtype, k))))
    return out^


def _category_texts(categories: MemberMatrix) raises -> List[String]:
    """The categories of a column of texts (lane w938; x_prep/encode_texts.mojo `shown`: each with its NUL) as they are
    named: the text itself, and the missing one (the lone byte MEMBER_LABELS_TEXT_NA) "None", scikit-learn's str(None).
    Empty for a column of numbers. Once per column of a names call."""
    var texts = List[String]()
    if categories.dtype != SCHEMA_DTYPE_TEXT:
        return texts^
    var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=categories.data)
    var part = List[UInt8]()
    for b in range(categories.rows * categories.cols):  # small-loop(the bytes of one column's categories: metadata)
        if bytes[unsafe_offset=b] != 0:
            part.append(bytes[unsafe_offset=b])
        elif len(part) == 1 and Int(part[0]) == MEMBER_LABELS_TEXT_NA:
            texts.append(String("None"))
            part.clear()
        else:
            texts.append(String(from_utf8=Span(part)))
            part.clear()
    return texts^


def _onehot_names(plan: MemberPlan, state: Int, names: List[String]) raises -> List[String]:
    """OneHotEncoder (`_onehot`): per column, `<name>_<category>` of every category kept by the infrequent grouping
    (then `infrequent_sklearn` when the column groups any), less the dropped one (`_drop_after`, after the grouping).
    The C path has feature_name_combiner 'concat' only (its parameter is refused otherwise)."""
    var d = len(names)
    var rare_words = member_block_view(plan, state, _PREP_INFREQUENT)
    var rare_flat = _view_ints(rare_words)
    var drops = _view_ints(member_block_view(plan, state, _PREP_ANCHOR))
    var out = List[String]()
    var at = 0
    for i in range(d):  # small-loop(the d input columns: metadata)
        var categories = member_block_view(plan, state, _PREP_LIST + 2 * i)
        # `[k, k indices]` per column (k 0: none); an empty block: no grouping
        var rare = List[Int]()
        if len(rare_flat) > 0:
            if at >= len(rare_flat):
                raise Error("TypeError: the fitted infrequent categories must be one entry per column")
            var k = rare_flat[at]
            for t in range(k):  # small-loop(one column's infrequent categories: metadata)
                rare.append(rare_flat[at + 1 + t])
            at += 1 + k
        var labels = List[String]()
        var texts = _category_texts(categories)  # (lane w938: a column of texts; empty for one of numbers)
        var count = len(texts) if categories.dtype == SCHEMA_DTYPE_TEXT else categories.rows * categories.cols
        for j in range(count):  # small-loop(one column's categories: metadata)
            var grouped = False
            for t in range(len(rare)):  # small-loop(one column's infrequent categories: metadata)
                if rare[t] == j:
                    grouped = True
                    break
            if not grouped:
                labels.append(texts[j].copy() if len(texts) > 0 else _float32_text(categories, j))
        if len(rare) > 0:
            labels.append(String("infrequent_sklearn"))
        var dropped = drops[i] if i < len(drops) else -1
        for j in range(len(labels)):  # small-loop(one column's output categories: metadata)
            if j != dropped:
                out.append(names[i] + "_" + labels[j])
    return out^


def _polynomial_names(plan: MemberPlan, state: Int, names: List[String]) raises -> List[String]:
    """PolynomialFeatures (`_polynomial`): each term's `<name>` / `<name>^<power>` factors joined by a space, "1" for
    the bias; powers_ is the member's PREP_BLOCK_DERIVED (n_output_features_ x n_features_in_ int64)."""
    var count = Int(_view_word(member_block_view(plan, state, MEMBER_BLOCK_SCALARS), 1))
    var powers = _view_ints(member_block_view(plan, state, _PREP_DERIVED))
    var d = len(names)
    if count < 0 or count * d > len(powers):
        raise Error("ValueError: powers_ does not hold n_output_features_ rows of n_features_in_ powers")
    var out = List[String](capacity=count)
    for r in range(count):  # small-loop(the output terms: metadata)
        var term = String("")
        for c in range(d):  # small-loop(one term's input columns: metadata)
            var power = powers[r * d + c]
            if power == 0:
                continue
            if term.byte_length() > 0:
                term += " "
            if power == 1:
                term += names[c]
            else:
                term += names[c] + "^" + String(power)
        if term.byte_length() == 0:
            term = String("1")
        out.append(term^)
    return out^


def _fit_is_query(e: SchemaEstimator) -> Bool:
    """`e` has no method of op FIT or PARTIAL_FIT (its fit is a family query: TEXT_FEATURES). Once per names call."""
    for k in range(len(e.methods)):  # small-loop(the estimator's methods, once per names call)
        if e.methods[k].op == MEMBER_OP_FIT or e.methods[k].op == MEMBER_OP_PARTIAL_FIT:
            return False
    return True


def _query_fit_width(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                     attribute: Int) raises -> Int:
    """The fitted width of a state whose fit is a query (`_fit_is_query`): its scalar attribute `attribute`
    (n_features_in_) read from the member, which refuses it before the fit; a width below 1, or no attribute, is
    scikit-learn's NotFittedError. Once per names call."""
    var unfitted = ("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with appropriate "
        + "arguments before using this estimator.")
    if attribute < 0 or attribute >= len(e.attributes):
        raise Error(unfitted)
    var width = 0
    try:
        var got = schema_attribute_read(plan, record, state, e, attribute)
        if got.held:
            width = Int(got.value)
        else:
            var at = got.data
            if at == 0 and len(got.owned) > 0:
                at = Int(got.owned.unsafe_ptr())
            if at != 0 and got.rows * got.cols >= 1:
                if got.dtype == MEMBER_F64:
                    width = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
                elif got.dtype == MEMBER_I64:
                    width = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[])
                elif got.dtype == MEMBER_F32:
                    width = Int(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[])
                elif got.dtype == MEMBER_I32:
                    width = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[])
        _ = len(got.owned)  # read through its address above
    except:
        width = 0  # the member refused the attribute: not fitted (below)
    if width < 1:
        raise Error(unfitted)
    return width


def member_names_by_rule(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                         method: Int, keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """get_feature_names_out of method `method` of `e` by its names kind (module note), for a fitted state; Python's
    order: the fitted check, the fitted inputs, `input_features` checked, the names."""
    ref m = e.methods[method]
    if not record.fitted and m.names_kind == NAMES_KIND_ONE_TO_ONE and _fit_is_query(e):
        # lane w696: a class whose fit is a family QUERY (TEXT_FEATURES' TfidfTransformer: no op FIT, so no fit marks its
        # record fitted, and no shape reading of its family) is fitted when its member answers the names attribute
        # (n_features_in_, which its member refuses before the fit) with a width; that width is d. It answered
        # NotFittedError after its fit (member case w550_a17.text_tfidf_transformer_defaults). Once per names call
        var fitted_width = _query_fit_width(plan, record, state, e, m.names_attribute)
        var given = _given_names(e, m.name, keys, values)
        return _pack(_input_names(given, fitted_width, record.feature_names))
    if not record.fitted:
        raise Error("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    var d = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[0]
    if m.names_kind == NAMES_KIND_ONE_TO_ONE:
        var given = _given_names(e, m.name, keys, values)
        return _pack(_input_names(given, d, record.feature_names))
    # lane lack-b2: the rules over the member's export blocks or NEW words (no attribute)
    if m.names_kind == NAMES_KIND_ONEHOT:
        var names = _input_names(_given_names(e, m.name, keys, values), d, record.feature_names)
        return _pack(_onehot_names(plan, state, names))
    if m.names_kind == NAMES_KIND_POLYNOMIAL:
        var names = _input_names(_given_names(e, m.name, keys, values), d, record.feature_names)
        return _pack(_polynomial_names(plan, state, names))
    if m.names_kind == NAMES_KIND_KBINS:
        # `_kbins`: encode='ordinal' answers the input names; else `<name>_<j>.0` for j below n_bins_[i] (the inner
        # encoder's float64 categories `np.arange(n)`)
        var bins = _view_ints(member_block_view(plan, state, _PREP_DERIVED))
        var names = _input_names(_given_names(e, m.name, keys, values), d, record.feature_names)
        if len(record.words) > 1 and Int(record.words[1]) == _KBINS_ORDINAL:
            return _pack(names)
        if len(bins) != len(names):
            raise Error("ValueError: n_bins_ must hold one count per column")
        var out = List[String]()
        for i in range(len(names)):  # small-loop(the d input columns: metadata)
            for j in range(bins[i]):  # small-loop(one column's bins: metadata)
                out.append(names[i] + "_" + String(j) + ".0")
        return _pack(out)
    if m.names_kind == NAMES_KIND_KEEP_INDICATOR:
        # `_keep_indicator`, ONE body (lane wire-core3, contract A8): the kept columns, then `missingindicator_<name>`
        # of each indicator column. The two index blocks by the state's family: SimpleImputer (PREP) its `_keep`
        # (EXTRA) and `_indicator` (ANCHOR; empty without add_indicator); IterativeImputer (the ENSEMBLE family's
        # owner, core/meta_iterimp_owner.mojo II_BLOCK_INITIAL + 4 / + 6) its float32 blocks FAMILY+14 / FAMILY+16
        # (lane lack-a2's `_keep_indicator_names`, folded here). One compare per names call
        var prep = e.family == MEMBER_FAMILY_PREP
        var keep = _view_ints(member_block_view(plan, state, _PREP_EXTRA if prep else _ITERIMP_KEEP))
        var indicator = _view_ints(member_block_view(plan, state, _PREP_ANCHOR if prep else _ITERIMP_INDICATOR))
        var names = _input_names(_given_names(e, m.name, keys, values), d, record.feature_names)
        return _pack(_keep_then_indicators(keep, indicator, names))
    if m.names_kind == NAMES_KIND_KNN_IMPUTER:
        # KNNImputer (bindings/neighbors_feature_names_pyapi_door.mojo `_imputer_names`): the columns `_valid` keeps (all
        # with keep_empty_features, NEW word 5), then `missingindicator_<name>` of each `_miss_cols` column when
        # add_indicator (NEW word 6); `_valid` / `_miss_cols` are the member's blocks FAMILY+1 / FAMILY+2
        # (core/xneighbors_member.mojo IM_BLOCK_VALID / IM_BLOCK_MISSING)
        var valid = _view_ints(member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 1))
        var names = _input_names(_given_names(e, m.name, keys, values), d, record.feature_names)
        if len(valid) < len(names):
            raise Error("IndexError: list index out of range")
        var keep_empty = len(record.words) > 5 and record.words[5] != 0.0
        var keep = List[Int]()
        for f in range(len(names)):  # small-loop(the d input columns: metadata)
            if keep_empty or valid[f] != 0:
                keep.append(f)
        var indicator = List[Int]()
        if len(record.words) > 6 and record.words[6] != 0.0:
            indicator = _view_ints(member_block_view(plan, state, MEMBER_BLOCK_FAMILY + 2))
        return _pack(_keep_then_indicators(keep, indicator, names))
    if m.names_kind == NAMES_KIND_ADDITIVE_CHI2:
        # AdditiveChi2Sampler (`_achi2_names`): `<class>_<name>_sqrt`, then per step j from 1 the `_cos<j>` and
        # `_sin<j>` names; sample_steps is NEW word `names_word`
        var names = _input_names(_given_names(e, m.name, keys, values), d, record.feature_names)
        if m.names_word < 0 or m.names_word >= len(record.words):
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " names no sample_steps word")
        var steps = Int(record.words[m.names_word])
        var base = e.name.lower()
        var out = List[String]()
        for i in range(len(names)):  # small-loop(the d input columns: metadata)
            out.append(base + "_" + names[i] + "_sqrt")
        for j in range(1, steps):  # small-loop(the sample steps: metadata)
            for i in range(len(names)):  # small-loop(the d input columns: metadata)
                out.append(base + "_" + names[i] + "_cos" + String(j))
            for i in range(len(names)):  # small-loop(the d input columns: metadata)
                out.append(base + "_" + names[i] + "_sin" + String(j))
        return _pack(out)
    if m.names_kind == NAMES_KIND_TARGET:
        # TargetEncoder (`_target`): the input names, or for a multiclass target `<name>_<class>` per class
        var names = _input_names(_given_names(e, m.name, keys, values), d, record.feature_names)
        var kind = _view_ints(member_block_view(plan, state, _PREP_GROUPS))
        if len(kind) == 0 or kind[0] != _TARGET_MULTICLASS:
            return _pack(names)
        var at = -1
        for a in range(len(e.attributes)):  # small-loop(the estimator's attributes, once per call)
            if e.attributes[a].name == "classes_":
                at = a
        if at < 0:
            raise Error("RuntimeError: mojolearn core: " + e.name + " has no classes_ to name its columns")
        var labels = _label_texts(schema_attribute_read(plan, record, state, e, at))
        var out = List[String](capacity=len(names) * len(labels))
        for i in range(len(names)):  # small-loop(the d input columns: metadata)
            for j in range(len(labels)):  # small-loop(the fitted classes: metadata)
                out.append(names[i] + "_" + labels[j])
        return _pack(out)
    if m.names_kind == NAMES_KIND_MASKED and m.names_block >= 0:
        # SelectorMixin (`_masked`) over a member block Python keeps as no attribute (lane lack-b2: the selectors'
        # support mask, x_prep/select_member.mojo SELECT_BLOCK_SUPPORT)
        var view = member_block_view(plan, state, m.names_block)
        var given = _given_names(e, m.name, keys, values)
        var names = _input_names(given, d, record.feature_names)
        return _pack(_masked_names(_mask_words(SchemaAttributeRead(view.rows, view.cols, view.dtype,
            view.data, view.stride if view.stride > 0 else view.cols)), names))
    if m.names_attribute < 0 or m.names_attribute >= len(e.attributes):
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " names no attribute to read")
    var got = schema_attribute_read(plan, record, state, e, m.names_attribute)
    if m.names_kind == NAMES_KIND_MASKED:
        var mask = _mask_words(got)
        var given = _given_names(e, m.name, keys, values)
        var names = _input_names(given, d, record.feature_names)
        return _pack(_masked_names(mask, names))
    if m.names_kind == NAMES_KIND_SPLINE:
        var total = _scalar(got)
        var given = _given_names(e, m.name, keys, values)
        var names = _input_names(given, d, record.feature_names)
        var per = total // len(names) if len(names) > 0 else 0
        var out = List[String](capacity=max(total, 0))
        for i in range(len(names)):  # small-loop(the d input columns: metadata)
            for j in range(per):  # small-loop(one column's splines: metadata)
                out.append(names[i] + "_sp_" + String(j))
        return _pack(out)
    raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " has names rule " + String(m.names_kind)
        + ", which the core does not build")


def _masked_names(mask: List[Bool], names: List[String]) raises -> List[String]:
    """SelectorMixin's `_masked`: the input names whose mask word is set (the mask one word per input column)."""
    if len(mask) != len(names):
        raise Error("IndexError: boolean index did not match indexed array along axis 0; size of axis is "
            + String(len(names)) + " but size of corresponding boolean axis is " + String(len(mask)))
    var kept = List[String]()
    for i in range(len(names)):  # small-loop(the d input columns: metadata)
        if mask[i]:
            kept.append(names[i].copy())
    return kept^


def _keep_then_indicators(keep: List[Int], indicator: List[Int], names: List[String]) raises -> List[String]:
    """The kept columns' names, then `missingindicator_<name>` of each indicator column (`_keep_indicator`)."""
    var out = List[String](capacity=len(keep) + len(indicator))
    for i in range(len(keep)):  # small-loop(the kept columns: metadata)
        if keep[i] < 0 or keep[i] >= len(names):
            raise Error("IndexError: index out of range")
        out.append(names[keep[i]].copy())
    for i in range(len(indicator)):  # small-loop(the indicator columns: metadata)
        if indicator[i] < 0 or indicator[i] >= len(names):
            raise Error("IndexError: index out of range")
        out.append("missingindicator_" + names[indicator[i]])
    return out^
