# SPDX-License-Identifier: Apache-2.0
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
from core.member_abi import MemberPlan, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaEstimator, SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_DTYPE_TEXT
from core.member_schema_run import schema_attribute_read, SchemaAttributeRead
from core.member_host_surface import member_host_shape
from core.result_store import ResultArray

#: the names rules (bindings/mojolearn/_feature_names.py holds the same numbers)
comptime NAMES_KIND_ONE_TO_ONE = 0
comptime NAMES_KIND_PREFIXED = 1
comptime NAMES_KIND_MASKED = 2
comptime NAMES_KIND_SPLINE = 5
comptime _UNIT_SEPARATOR = UInt8(31)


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


def _input_names(given: Optional[List[String]], d: Int) raises -> List[String]:
    """scikit-learn's `_check_feature_names_in(self, input_features)` with no feature_names_in_: the given names
    (their number must be n_features_in_), else `x0` .. `x{d-1}`."""
    if given:
        var names = given.value().copy()
        if d >= 0 and len(names) != d:
            raise Error("ValueError: input_features should have length equal to number of features (" + String(d)
                + "), got " + String(len(names)))
        return names^
    var names = List[String](capacity=max(d, 0))
    for i in range(max(d, 0)):  # small-loop(the d input columns: metadata)
        names.append("x" + String(i))
    return names^


def _word(at: Int, dtype: Int, index: Int) raises -> Float64:
    """Element `index` of a dense view of `dtype` at address `at` (the mask's words, as fit stored them)."""
    if dtype == MEMBER_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[index])
    if dtype == MEMBER_F64:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[index]
    if dtype == MEMBER_I32:
        return Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[index])
    if dtype == MEMBER_I64:
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[index])
    if dtype == MEMBER_U8:
        return Float64(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[index])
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


def member_names_by_rule(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                         method: Int, keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """get_feature_names_out of method `method` of `e` by its names kind (module note), for a fitted state; Python's
    order: the fitted check, the fitted inputs, `input_features` checked, the names."""
    ref m = e.methods[method]
    if not record.fitted:
        raise Error("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    var d = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[0]
    if m.names_kind == NAMES_KIND_ONE_TO_ONE:
        var given = _given_names(e, m.name, keys, values)
        return _pack(_input_names(given, d))
    if m.names_attribute < 0 or m.names_attribute >= len(e.attributes):
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " names no attribute to read")
    var got = schema_attribute_read(plan, record, state, e, m.names_attribute)
    if m.names_kind == NAMES_KIND_MASKED:
        var mask = _mask_words(got)
        var given = _given_names(e, m.name, keys, values)
        var names = _input_names(given, d)
        if len(mask) != len(names):
            raise Error("IndexError: boolean index did not match indexed array along axis 0; size of axis is "
                + String(len(names)) + " but size of corresponding boolean axis is " + String(len(mask)))
        var kept = List[String]()
        for i in range(len(names)):  # small-loop(the d input columns: metadata)
            if mask[i]:
                kept.append(names[i].copy())
        return _pack(kept)
    if m.names_kind == NAMES_KIND_SPLINE:
        var total = _scalar(got)
        var given = _given_names(e, m.name, keys, values)
        var names = _input_names(given, d)
        var per = total // len(names) if len(names) > 0 else 0
        var out = List[String](capacity=max(total, 0))
        for i in range(len(names)):  # small-loop(the d input columns: metadata)
            for j in range(per):  # small-loop(one column's splines: metadata)
                out.append(names[i] + "_sp_" + String(j))
        return _pack(out)
    raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " has names rule " + String(m.names_kind)
        + ", which the core does not build")
