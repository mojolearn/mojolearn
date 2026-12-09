# SPDX-License-Identifier: Apache-2.0
"""A METHOD CALL'S ARGUMENT FORMS, DECIDED BY THE CORE (lane core-params, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md
rows 26, 27). The generated Python adapter decided three things about a method's arguments that its schema describes
(tools/ops/adapter_templates/python_template.py :1240-1271, :1429-1435):

  row 26  "python_input_alias" (PLSRegression.fit(X, y=None, Y=None)): Y is another name of y; the input's own name
          wins when both are given (the old door's rule, bindings/mojolearn/_decomp_pls.py:240)
          "python_flags" (GaussianProcessRegressor.predict(X, return_std=False), RFE.get_support(indices=False)): a
          flag set selects ANOTHER method, whose outputs answer in Python's order; two flags set are refused in the
          schema's "exclusive" words; a flag whose method the library does not offer is refused in words
  row 27  "python_block_keywords" (Session.vjp_if(..., seeds=[...]), Session.fit(..., targets=None)): a keyword's arrays
          are appended to the method's array block; a param named by its "flag" is whether it was given, one named by
          its "count" its list's length

Now the adapter passes what it was given, as it was given (an alias as the named ARRAY keyword of its own name; a flag
as the named BOOL keyword; a block keyword's arrays as NAMED entries of the call's array block), and the core decides:

  member_call_flag_choice(e, method, names, methods, exclusive, keys, values) -> the method index to run (the flagged
                                       method, or `method` itself), refused in the schema's and Python's words
  member_call_alias(names, targets, mut call, keys, values)
                                       an alias keyword given as the named ARRAY of its own name becomes the input it
                                       names (y) when the input itself is not given; a view of the value, no copy
  member_call_exog(e, operation, query, fit, mut call, mut keys, mut values, mut held)
                                       a method declaring the `exog` input takes the named ARRAY "exog" as X (its
                                       float32 words, laid out by the member); lane runtime-decisions
  member_call_block_keywords(items, flags, counts, block_names, mut keys, mut values)
                                       each block keyword's flag (given) and count (its arrays) derived from the named
                                       block, appended as the method's named values

The schema facts each function reads are passed in (WIRING: SchemaMethod gains them from the generator), so this module
compiles alone. Cost: once per call of a method that HAS such a form, over its few names; a method without one pays
nothing (the caller tests one list length). Serial by nature: one call's arguments.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_schema_types import SCHEMA_INPUT_EXOG  # lane runtime-decisions: member_call_exog
from core.member_abi import MemberCall, MemberMatrix, MEMBER_F64, MEMBER_F32
from core.member_lent import lent_len, lent_f64_ptr


def _truthy(v: SchemaValue) -> Bool:
    """Python's bool(v) of a flag keyword (core/meta_admit_boost.mojo `_truthy`'s rule, which that module keeps
    private)."""
    if v.kind == SCHEMA_VALUE_INT:
        return v.integer != 0
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_ESTIMATOR:
        return True
    if v.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        return v.integer > 0
    return len(v.numbers) > 0 or len(v.keys) > 0 or v.lent_count > 0


def member_call_flag_choice(e: SchemaEstimator, method: Int, names: List[String], methods: List[Int],
                            exclusive: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """THE FLAG DISPATCH (row 26; was the template's `python_flags` lines): `names[k]` a flag keyword of method `method`
    of `e` and `methods[k]` the index (in `e.methods`) of the method it selects, -1 when the schema names a method the
    estimator does not have. More than one flag set (truthy, as Python reads it) is refused in `exclusive` (the
    schema's words, "" none: then the first set flag wins, as Python's `if` chain reads them); one set answers its
    method's index, its outputs in Python's order (the schema's "returns": the adapter lays them out by name); a selected
    method the C path does not serve (its c_pending, or -1) is refused in the template's words. None set: `method`.
    Once per call of a method with flags; one length test otherwise."""
    if len(names) == 0:
        return method
    var chosen = -1
    var set_count = 0
    for k in range(len(names)):  # small-loop(the flags of one method: one or two)
        for j in range(len(keys)):  # small-loop(the call's keywords)
            if keys[j] == names[k] and _truthy(values[j]):
                set_count += 1
                if chosen < 0:
                    chosen = k
    if set_count == 0:
        return method
    if set_count > 1 and exclusive.byte_length() > 0:
        raise Error(exclusive)
    var target = methods[chosen]
    if target < 0 or e.methods[target].c_pending.byte_length() > 0:
        var target_name = e.methods[target].name.copy() if target >= 0 else String("?")
        raise Error("NotImplementedError: " + e.name + "." + e.methods[method].name + "(" + names[chosen] + "=True) is "
            + "the method " + target_name + ", which this package does not offer")
    return target


def member_call_alias(names: List[String], targets: List[String], mut call: MemberCall, keys: List[String],
                      values: List[SchemaValue]) raises:
    """THE INPUT ALIAS (row 26; was the template's `python_input_alias` lines): `names[k]` another name of the input
    `targets[k]` (the schema's "python_input_alias": {"Y": "y"}). An alias given as the named ARRAY keyword of its own
    name is the input when the input itself is not given (`call.y` rows 0); when both are given the input's own value
    wins (the old door's rule). The view is the value's own elements (float64: the door's one input cast reads it, as it
    reads a float64 y), no copy. Only `y` is an alias target (the generator refuses any other: WIRING). Once per call of
    a method with an alias; one length test otherwise."""
    for k in range(len(names)):  # small-loop(the aliases of one method: one)
        if targets[k] != "y":
            raise Error("NotImplementedError: mojolearn core C API: an input alias names y only (" + names[k] + " -> "
                + targets[k] + ")")
        for j in range(len(keys)):  # small-loop(the call's keywords)
            if keys[j] != names[k] or values[j].kind != SCHEMA_VALUE_ARRAY:
                continue
            if call.y.rows > 0:
                break  # the input's own name wins
            var count = lent_len(values[j])
            var cols = values[j].cols
            var rows = count if cols == 0 else count // cols
            call.y = MemberMatrix(Int(lent_f64_ptr(values[j])), rows, 1 if cols == 0 else cols, MEMBER_F64)
            break


def member_call_exog(e: SchemaEstimator, operation: Int, query: Int, fit: Bool, mut call: MemberCall,
                     mut keys: List[String], mut values: List[SchemaValue], mut held: List[Float32]) raises:
    """THE REGRESSORS GIVEN BY NAME (lane runtime-decisions; was python_capi `_exog_rows` / `_series_of` and the
    template's `inputs=(('exog', ...),)`, which no core step read: the keyword was refused as unexpected): a method
    whose schema inputs declare `exog` (SCHEMA_INPUT_EXOG: ARIMA's fit, forecast, predict) takes the named ARRAY
    "exog" as its regressors, X of the C form, in whatever rank the caller holds it: its float32 words (one copy into
    `held`, which the caller keeps alive past the member call) as one column, laid out (series x steps) x n_exog by the
    member, which knows the series and steps (tsa/forecast_member.mojo `forecast_exog_rows`). An "exog" of None is
    dropped; given together with X it is refused. The keyword leaves `keys` / `values` (it is no param). One compare
    per keyword for every other call."""
    var at = -1
    for j in range(len(keys)):  # small-loop(the call's keywords)
        if keys[j] == "exog":
            at = j
            break
    if at < 0:
        return
    var takes = False
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per call given "exog")
        ref m = e.methods[i]
        if m.op == operation and (m.fit_output == query if fit else m.query == query) and (
                m.inputs & SCHEMA_INPUT_EXOG) != 0:
            takes = True
            break
    if not takes:
        return  # an "exog" PARAM of another method (MixedLM.predict's): the schema reads it
    var v = values[at].copy()
    _ = keys.pop(at)
    _ = values.pop(at)
    if v.kind == SCHEMA_VALUE_NONE:
        return
    if v.kind != SCHEMA_VALUE_ARRAY:
        raise Error("TypeError: " + e.name + ": exog must be an array of regressors")
    if call.x.rows > 0:
        raise Error("TypeError: " + e.name + ": the regressors are given twice (X and exog)")
    var count = lent_len(v)
    # audit runtime-decisions: the value's own rows x cols (a vector n x 1; a rank-3 or higher array in the X_STEPS
    # form, rows its leading axis, cols the rest: capi `_strided_value`), so the member applies origin/main's
    # `_exog_array` rules by shape (tsa/forecast_member.mojo `forecast_exog_rows`), not by element count alone
    var cols = v.cols if v.cols > 0 else 1
    if count % cols != 0:
        raise Error("ValueError: " + e.name + ": exog holds " + String(count) + " values, not whole rows of "
            + String(cols))
    var src = lent_f64_ptr(v)
    held = List[Float32](capacity=count)
    for k in range(count):  # small-loop(the regressors' elements, once per call: the one float32 cast X takes)
        held.append(Float32(src[k]))
    call.x = MemberMatrix(Int(held.unsafe_ptr()), count // cols, cols, MEMBER_F32)
    _ = v.kind  # the value (and its words) alive past the copy


def member_call_block_keywords(items: List[String], flags: List[String], counts: List[String],
                               block_names: List[String], mut keys: List[String], mut values: List[SchemaValue]) raises:
    """THE BLOCK KEYWORDS' DERIVED PARAMS (row 27; was the template's `python_block_keywords` lines: `flag=(x is not
    None)`, `count=len(x)`): `items[k]` a keyword whose arrays travel as entries of the call's NAMED array block named
    `items[k]` (`block_names`: the block's names, in order), `flags[k]` the param that says it was given ("" none),
    `counts[k]` the param that holds its array count ("" none). Each derived param is appended to the call's named
    values (BOOL / INT), so the method's keyword reader checks and packs it as any keyword; one given by the caller is
    refused (the adapter never passes it: Python's signature has no such argument). Once per call of a method with
    block keywords; one length test otherwise."""
    for k in range(len(items)):  # small-loop(the block keywords of one method: one or two)
        var count = 0
        for b in range(len(block_names)):  # small-loop(the call's named block entries)
            if block_names[b] == items[k]:
                count += 1
        if flags[k].byte_length() > 0:
            _derived(keys, values, flags[k], SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if count > 0 else 0.0, String("")))
        if counts[k].byte_length() > 0:
            _derived(keys, values, counts[k], SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(count), String("")))


def _derived(mut keys: List[String], mut values: List[SchemaValue], name: String, var value: SchemaValue) raises:
    for j in range(len(keys)):  # small-loop(the call's keywords)
        if keys[j] == name:
            raise Error("TypeError: mojolearn core C API: " + name + " is derived from the call's array block; do not "
                + "give it")
    keys.append(name.copy())
    values.append(value^)
