# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONSTRUCTOR VALUES OF `NonlinearMixedEffects` AS TYPED WORDS (lane N-NLME, pass 3, 2026-12-06;
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, 7.1 row N-NLME): the ONE core body of the Python door's UNPACK checks
(bindings/nlme_native_door.mojo `_parse` and its helpers, bindings/nlme_saem_unpack.mojo `saem_settings`), over the
schema reader's typed values (core/member_schema_types.mojo `SchemaValue`), in the door's order and with the door's
words. It turns the 42 constructor values into the NEW words of the NLME member (nlme/nlme_member.mojo), which builds
`NlmeSettings` / `SaemSettings` from them (nlme/fit_entry.mojo) and runs `nlme_request` (nlme/settings.mojo) at every
fit, predict and simulate, as the door's `_parse` does per public call.

ONE BODY. The C library reaches it through the schema hook (core/nlme_schema.mojo `nlme_settings_hook`, core/schema/
nlme.json); the Python door keeps its own copy until the Python pass, which builds the same `SchemaValue` list from
the estimator's attributes (as every Python door already does for its schema checks) and calls
`nlme_settings_words` instead of `_parse` / `saem_settings` (then deletes them).

THE C FORMS of the values Python takes as nested Python objects (the schema's notes say each; the schema reader has no
list-of-text value kind, so a list of names travels as ONE text with the names joined by "\x1f", the convention of
docs/plans/C_LIBRARY_PASS3_SPEC.md 9.1 D5):
  eta, dose_parameters      TEXT: the names joined by "\x1f" (one name: a list of one); None
  eta_model                 TEXT: one name (Python's str: every eta), or the names joined by "\x1f" (one per eta)
  covariates                TEXT: the effects joined by "\x1e", each "parameter\x1fcolumn\x1fkind\x1freference
                            \x1finitial" (the column a decimal integer, the numbers decimal); None
  theta, sigma              NUMBERS or ARRAY (any rank up to 2, row-major, as the door's `_floats`); a number: one value
  omega                     NUMBERS (q variances) or ARRAY (q x q: a full block)
  theta_bounds, covariate_bounds
                            ARRAY n x 2 (lower, upper), NaN for a side with no bound and a row of two NaN for an entry
                            None; None
  theta_fixed, covariate_fixed, omega_fixed, sigma_fixed
                            NUMBERS of 0 / 1 (False / True), one per parameter; omega_fixed / sigma_fixed also a BOOL
  n_kernel_iter             NUMBERS of three whole numbers

THE WORDS (Float64; `NW_*` below). Word NW_STATUS: 1 the values passed the door's checks, -1 they did not: the
refusal text follows the fixed words (`nlme_words_text`), raised by the member at its next fit, predict or simulate
in the door's place (before `nlme_request`). SAEM's values are read only with method='saem', after `nlme_request` in
the door: NW_SAEM_STATUS 1 read, 0 not read (another method), -1 refused (its text after the first text).

Light by design: this file imports the reader's value types, their Python type names and nlme/layout.mojo only, so
the schema table that dispatches the hook (core/member_schema_table.mojo, imported by many images) compiles nothing
of the family's bodies. Cost: once per construction (the hook) and one decode per public call (the member): a few
hundred words, small loops over the model's parameters; nothing per record.
"""
from std.collections.string import chr, atol
from core.float_text import decimal_float64
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_text_type
from nlme.layout import (
    MKMAX, MKX, MQ, MC, MODEL_ONE_CMT, MODEL_ONE_CMT_ORAL, MODEL_TWO_CMT, MODEL_TWO_CMT_ORAL, MODEL_THREE_CMT,
    MODEL_THREE_CMT_ORAL, MODEL_ONE_CMT_RATE, MODEL_ONE_CMT_ORAL_RATE, MODEL_THREE_CMT_RATE, MODEL_ONE_CMT_KCL,
    MODEL_ONE_CMT_ORAL_KCL, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE, METHOD_SAEM, COVMAT_SANDWICH,
    COVMAT_R, COVMAT_S, ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED, ERROR_COMBINED1,
    ERROR_LOG_ADDITIVE, ETA_EXPONENTIAL, ETA_ADDITIVE, ETA_PROPORTIONAL, COV_POWER, COV_EXPONENTIAL, COV_LINEAR,
    model_is_oral, sigma_params,
)

# ---- THE NEW WORDS
comptime NW_STATUS = 0
comptime NW_MODEL = 1           # the model code AFTER the parameterization (nlme/layout.mojo MODEL_*)
comptime NW_METHOD = 2
comptime NW_ERROR = 3
comptime NW_K = 4               # the structural parameters (the model's, then ALAG1 / F1 / R1 / D1)
comptime NW_Q = 5
comptime NW_OMEGA_FULL = 6
comptime NW_N_THETA = 7         # the counts of the values as given (nlme_request refuses a wrong count)
comptime NW_N_OMEGA = 8
comptime NW_N_SIGMA = 9
comptime NW_C = 10
comptime NW_MAX_ITER = 11
comptime NW_TOL = 12
comptime NW_MAX_INNER = 13
comptime NW_COVARIANCE = 14
comptime NW_MATRIX = 15
comptime NW_DOSE_ALAG = 16
# lane w802: was NW_DOSE_F (0 / 1). The same word, now the sum of 1 (F1), 2 (R1) and 4 (D1): the fixed words keep
# their count and their places (NW_WORDS is in the generated schema rows), and words written before read as they did
comptime NW_DOSE_FRD = 17
comptime NW_DOSE_BIT_F = 1
comptime NW_DOSE_BIT_R = 2
comptime NW_DOSE_BIT_D = 4
comptime NW_OMEGA_BLOCK_FIXED = 18
comptime NW_NCOV_NEEDED = 19
comptime NW_SAEM_STATUS = 20
comptime NW_SAEM = 21           # 21 words: n_burn .. is_df, then the seed's low and high 32 bits
comptime NW_SAEM_WORDS = 21
comptime NW_ETA_OF = 42         # MKMAX
comptime NW_ETA_KIND = 50       # MKMAX
comptime NW_THETA = 58          # at most MKMAX values kept (a longer theta is refused by its count before its values)
comptime NW_OMEGA = 66          # at most MQ * MQ values kept (likewise)
comptime NW_SIGMA = 91          # at most 2 values kept (likewise)
comptime NW_COV = 93            # MC effects x 5 words: parameter index, column, kind, reference, initial
comptime NW_THETA_BOUNDS = 133  # MKMAX x 4: has lower, lower, has upper, upper
comptime NW_THETA_FIXED = 165   # MKMAX
comptime NW_COV_BOUNDS = 173    # MC x 4
comptime NW_COV_FIXED = 205     # MC
comptime NW_OMEGA_FIXED = 213   # MQ
comptime NW_SIGMA_FIXED = 218   # 2
comptime NW_WORDS = 220         # the fixed words; the refusal texts follow (`nlme_words_text`)

comptime _THETA_KEPT = 8
comptime _OMEGA_KEPT = 25
comptime _SIGMA_KEPT = 2


# ---------------------------------------------------------------- the refusal texts as words


def _put_text(mut words: List[Float64], text: String):
    """`text`'s UTF-8 bytes appended one per word after its byte count (a refusal: a few dozen bytes)."""
    var b = text.as_bytes()
    words.append(Float64(len(b)))
    for i in range(len(b)):  # small-loop(the bytes of one refusal text, once per construction)
        words.append(Float64(Int(b[i])))


def nlme_words_text(words: List[Float64], which: Int) -> String:
    """Refusal text `which` (0 the family's, 1 SAEM's) appended after the fixed words; "" when absent."""
    var at = NW_WORDS
    for _ in range(which):  # small-loop(at most one text skipped)
        if at >= len(words):
            return String("")
        at += 1 + Int(words[at])
    if at >= len(words):
        return String("")
    var n = Int(words[at])
    var bytes = List[UInt8](capacity=n)
    for i in range(n):  # small-loop(the bytes of one refusal text, once per refused call)
        if at + 1 + i < len(words):
            bytes.append(UInt8(Int(words[at + 1 + i])))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def nlme_words_refused(text: String) -> List[Float64]:
    """The words of values the door refuses: status -1 and the text (NEW makes such a state; its every fit,
    predict and simulate raises the text, as the Python door's `_parse` raises it per public call)."""
    var words = List[Float64](length=NW_WORDS, fill=0.0)
    words[NW_STATUS] = -1.0
    _put_text(words, text)
    _put_text(words, String(""))
    return words^


# ---------------------------------------------------------------- the door's readings of one value


def _type(v: SchemaValue) -> String:
    return schema_text_type(v)


def _str(v: SchemaValue, what: String) raises -> String:
    """The door's `_str`: a str, lower-cased; else its TypeError."""
    if v.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + what + " must be a string")
    return v.text.lower()


def _as_int(v: SchemaValue) raises -> Int:
    """Python's Int(py=value) (the door's int reads: max_iter, a covariate's column, covariance): an int or a
    bool; anything else is refused with CPython's index words."""
    if v.kind == SCHEMA_VALUE_INT:
        return Int(v.integer)
    if v.kind == SCHEMA_VALUE_BOOL:
        return 1 if v.number != 0.0 else 0
    raise Error("TypeError: '" + _type(v) + "' object cannot be interpreted as an integer")


def _as_float(v: SchemaValue) raises -> Float64:
    """Python's Float64(py=value) (the door's float reads: tol, a covariate's reference): a real number."""
    if v.kind == SCHEMA_VALUE_INT:
        return Float64(v.integer)
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        return v.number
    raise Error("TypeError: must be real number, not " + _type(v))


def _exact_int(v: SchemaValue, what: String) raises -> Int:
    """SAEM's `_int` (bindings/nlme_saem_unpack.mojo:38-42): an exact Python int; a bool is refused."""
    if v.kind != SCHEMA_VALUE_INT:
        raise Error("TypeError: " + what + " must be an int")
    return Int(v.integer)


def _number(v: SchemaValue, what: String) raises -> Float64:
    """SAEM's `_float` (bindings/nlme_saem_unpack.mojo:45-49): None refused, else any real number."""
    if v.kind == SCHEMA_VALUE_NONE:
        raise Error("TypeError: " + what + " must be a number")
    return _as_float(v)


def _no_len(v: SchemaValue) -> Error:
    """CPython's len() of a scalar (the door's `_len` of an int, a float or a bool)."""
    return Error("TypeError: object of type '" + _type(v) + "' has no len()")


def _names(v: SchemaValue) -> List[String]:
    """A TEXT list of names (joined by "\x1f"; "" is the empty list)."""
    return _split(v.text, chr(31))


def _split(text: String, sep: String) -> List[String]:
    """`text`'s parts between `sep` ("" is no part)."""
    var out = List[String]()
    if text.byte_length() == 0:
        return out^
    var parts = text.split(sep)
    for i in range(len(parts)):  # small-loop(the parts of one value, once per construction)
        out.append(String(parts[i]))
    return out^


def _shape_text(ndim: Int, rows: Int, cols: Int) -> String:
    if ndim == 1:
        return "(" + String(rows) + ",)"
    return "(" + String(rows) + ", " + String(cols) + ")"


def _floats(v: SchemaValue, what: String, mut ndim: Int, mut cols: Int) raises -> List[Float64]:
    """The door's `_floats_shaped` (bindings/nlme_native_door.mojo:159-177): numbers of any rank up to 2, row-major,
    float64; `ndim` and `cols` the input's rank and column count (1 below rank 2). Empty: admit_typed's words."""
    var out = List[Float64]()
    if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        ndim = 0
        cols = 1
        out.append(_as_float(v))
        return out^
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        var n = len(v.numbers)
        ndim = 2 if (v.kind == SCHEMA_VALUE_ARRAY and v.cols > 0) else 1
        cols = v.cols if ndim == 2 else 1
        var rows = n // cols if ndim == 2 and cols > 0 else n
        if n == 0:
            var shape = _shape_text(ndim, rows, cols)
            var unit = String("feature(s)") if ndim == 2 and rows != 0 else String("sample(s)")
            raise Error("ValueError: mojolearn: " + what + " is empty, shape " + shape + ": Found array with 0 " + unit
                        + " (shape=" + shape + ") while a minimum of 1 is required.")
        for i in range(n):  # small-loop(the entries of a model-size vector, once per construction)
            out.append(v.numbers[i])
        return out^
    raise Error("TypeError: mojolearn: " + what + " must be numbers (a sequence or an array), got " + _type(v))


def _index_of(names: List[String], name: String, what: String) raises -> Int:
    """The door's `_index_of` (bindings/nlme_native_door.mojo:149-156)."""
    var up = name.upper()
    for i in range(len(names)):  # small-loop(the model's parameter names)
        if names[i] == up:
            return i
    var known = String("")
    for i in range(len(names)):  # small-loop(the model's parameter names)
        known += (", " if i > 0 else "") + names[i]
    raise Error("ValueError: " + what + " names " + up + ", which is not a parameter of this model (" + known + ")")


def _param_names(model: Int) -> List[String]:
    """The door's `_param_names` (bindings/nlme_native_door.mojo:86-132), moved unchanged."""
    var names = List[String]()
    if model == MODEL_ONE_CMT:
        names.append("CL")
        names.append("V")
    elif model == MODEL_ONE_CMT_ORAL:
        names.append("KA")
        names.append("CL")
        names.append("V")
    elif model == MODEL_TWO_CMT:
        names.append("CL")
        names.append("V1")
        names.append("Q")
        names.append("V2")
    elif model == MODEL_TWO_CMT_ORAL:
        names.append("KA")
        names.append("CL")
        names.append("V1")
        names.append("Q")
        names.append("V2")
    elif model >= MODEL_ONE_CMT_RATE:
        if model_is_oral(model):
            names.append("KA")
        names.append("K")
        if model == MODEL_ONE_CMT_KCL or model == MODEL_ONE_CMT_ORAL_KCL:
            names.append("CL")
        elif model <= MODEL_ONE_CMT_ORAL_RATE:
            names.append("V")
        else:
            names.append("V1")
            names.append("K12")
            names.append("K21")
            if model >= MODEL_THREE_CMT_RATE:
                names.append("K13")
                names.append("K31")
    else:
        if model == MODEL_THREE_CMT_ORAL:
            names.append("KA")
        names.append("CL")
        names.append("V1")
        names.append("Q2")
        names.append("V2")
        names.append("Q3")
        names.append("V3")
    return names^


def nlme_param_names(model: Int, dose_alag: Bool, dose_f: Bool, dose_r: Bool, dose_d: Bool) -> List[String]:
    """The structural parameters' names of a model code (after its parameterization), then ALAG1 / F1 / R1 / D1
    (the order nlme/settings.mojo `nlme_request` lays them out in)."""
    var names = _param_names(model)
    if dose_alag:
        names.append("ALAG1")
    if dose_f:
        names.append("F1")
    if dose_r:
        names.append("R1")
    if dose_d:
        names.append("D1")
    return names^


def _eta_kind(name: String) raises -> Int:
    if name == "exponential":
        return ETA_EXPONENTIAL
    if name == "additive":
        return ETA_ADDITIVE
    if name == "proportional":
        return ETA_PROPORTIONAL
    raise Error("ValueError: eta_model must be 'exponential', 'additive' or 'proportional', not '" + name + "'")


def _is_bool_value(v: SchemaValue) -> Bool:
    return v.kind == SCHEMA_VALUE_BOOL


def _flags_into(v: SchemaValue, n: Int, what: String, mut words: List[Float64], at: Int, slots: Int) raises:
    """The door's `_flags_into` (bindings/nlme_native_door.mojo:398-411): None, or n booleans (the C form: numbers
    0 / 1), into words at .. at + n."""
    if v.kind == SCHEMA_VALUE_NONE:
        return
    if v.kind == SCHEMA_VALUE_TEXT or v.kind == SCHEMA_VALUE_BOOL:
        raise Error("TypeError: " + what + " must be None or a sequence of " + String(n) + " booleans")
    if v.kind != SCHEMA_VALUE_NUMBERS and v.kind != SCHEMA_VALUE_ARRAY:
        raise _no_len(v)
    var count = len(v.numbers) if v.kind == SCHEMA_VALUE_NUMBERS or v.cols <= 0 else len(v.numbers) // v.cols
    if count != n:
        raise Error("ValueError: " + what + " must hold " + String(n) + " booleans (one per parameter), got "
                    + String(count))
    for i in range(n):  # small-loop(a model-size vector, once per construction)
        var x = v.numbers[i]
        if x != 0.0 and x != 1.0:
            raise Error("TypeError: each entry of " + what + " must be True or False")
        if i < slots:
            words[at + i] = x


def _bounds_into(v: SchemaValue, n: Int, what: String, mut words: List[Float64], at: Int, slots: Int) raises:
    """The door's `_bounds_into` (bindings/nlme_native_door.mojo:414-440): None, or n (lower, upper) pairs (the C
    form: an n x 2 array, NaN for no bound) into words at + 4 i: has lower, lower, has upper, upper."""
    if v.kind == SCHEMA_VALUE_NONE:
        return
    if v.kind == SCHEMA_VALUE_TEXT:
        raise Error("TypeError: " + what + " must be None or a sequence of (lower, upper) pairs")
    if v.kind == SCHEMA_VALUE_NUMBERS or (v.kind == SCHEMA_VALUE_ARRAY and v.cols <= 0):
        # a flat list: its entries are numbers, which the door's len() of an entry refuses (after the count)
        if len(v.numbers) != n:
            raise Error("ValueError: " + what + " must hold " + String(n) + " (lower, upper) pairs (one per "
                        + "parameter), got " + String(len(v.numbers)))
        if n > 0:
            raise Error("TypeError: object of type 'float' has no len()")
        return
    if v.kind != SCHEMA_VALUE_ARRAY:
        raise _no_len(v)
    var rows = len(v.numbers) // v.cols
    if rows != n:
        raise Error("ValueError: " + what + " must hold " + String(n) + " (lower, upper) pairs (one per parameter), got "
                    + String(rows))
    if v.cols != 2:
        raise Error("ValueError: each entry of " + what + " is None or a (lower, upper) pair")
    for i in range(n):  # small-loop(a model-size vector, once per construction)
        var a = v.numbers[2 * i]
        var b = v.numbers[2 * i + 1]
        var has_lo = a == a
        var has_hi = b == b
        if has_lo and has_hi and not (a < b):
            raise Error("ValueError: a lower bound in " + what + " must be below its upper bound")
        if i < slots:
            words[at + 4 * i] = 1.0 if has_lo else 0.0
            words[at + 4 * i + 1] = a if has_lo else 0.0
            words[at + 4 * i + 2] = 1.0 if has_hi else 0.0
            words[at + 4 * i + 3] = b if has_hi else 0.0


def _covariance_matrix(v: SchemaValue) raises -> Int:
    var word = _str(v, "covariance_matrix")
    if word == "sandwich" or word == "r,s":
        return COVMAT_SANDWICH
    if word == "r":
        return COVMAT_R
    if word == "s":
        return COVMAT_S
    raise Error("ValueError: covariance_matrix must be 'sandwich' (or 'r,s'), 'R' or 'S', not '" + word + "'")


def _int_text(field: String) raises -> Int:
    """A covariate's column given as text in the C form (module note): Python's Int(py=) of the number it names."""
    try:
        return Int(atol(field))
    except:
        pass
    try:
        _ = decimal_float64(field)
    except:
        raise Error("TypeError: 'str' object cannot be interpreted as an integer")
    raise Error("TypeError: 'float' object cannot be interpreted as an integer")


def _float_text(field: String) raises -> Float64:
    """A covariate's reference or initial value given as text in the C form: the number it names."""
    try:
        return decimal_float64(field)
    except:
        raise Error("TypeError: must be real number, not str")


# ---------------------------------------------------------------- THE ONE BODY


def _value(names: List[String], values: List[SchemaValue], name: String) -> SchemaValue:
    """The value of parameter `name` in `values` (aligned with `names`); None when it is not listed."""
    for i in range(len(names)):  # small-loop(the constructor's 42 parameters, once per construction)
        if names[i] == name:
            return values[i].copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def nlme_settings_words(names: List[String], values: List[SchemaValue]) -> List[Float64]:
    """The NEW words of the constructor values `values` (each the final value of the parameter of the same index in
    `names`: given, else its default), in the door's order (bindings/nlme_native_door.mojo `_parse`, then
    bindings/nlme_saem_unpack.mojo `saem_settings` for method='saem'): never raises; values the door refuses give the
    refused words (`nlme_words_refused`), with the door's text. `device` is not read here (the route reads it at
    construction) and `nlme_request`'s validation is the member's, at each public call (nlme/fit_entry.mojo)."""
    try:
        var words = _family_words(names, values)
        var saem_text = String("")
        if Int(words[NW_METHOD]) == METHOD_SAEM:
            try:
                _saem_words(names, values, words)
                words[NW_SAEM_STATUS] = 1.0
            except error:
                words[NW_SAEM_STATUS] = -1.0
                saem_text = String(error)
        _put_text(words, String(""))
        _put_text(words, saem_text)
        return words^
    except error:
        return nlme_words_refused(String(error))


def _family_words(names: List[String], values: List[SchemaValue]) raises -> List[Float64]:
    """`_parse`'s checks and readings (bindings/nlme_native_door.mojo:197-365) up to `nlme_request`, into words."""
    var w = List[Float64](length=NW_WORDS, fill=0.0)
    var mname = _str(_value(names, values, "model"), "model")
    var model = 0
    if mname == "one_compartment":
        model = MODEL_ONE_CMT
    elif mname == "one_compartment_oral":
        model = MODEL_ONE_CMT_ORAL
    elif mname == "two_compartment":
        model = MODEL_TWO_CMT
    elif mname == "two_compartment_oral":
        model = MODEL_TWO_CMT_ORAL
    elif mname == "three_compartment":
        model = MODEL_THREE_CMT
    elif mname == "three_compartment_oral":
        model = MODEL_THREE_CMT_ORAL
    else:
        raise Error("ValueError: model must be 'one_compartment', 'one_compartment_oral', 'two_compartment', "
                    "'two_compartment_oral', 'three_compartment' or 'three_compartment_oral', not '" + mname + "'")
    var trans = _str(_value(names, values, "parameterization"), "parameterization")
    if trans == "rate":
        model = model + (MODEL_ONE_CMT_RATE - MODEL_ONE_CMT)
    elif trans == "rate_clearance":
        if model != MODEL_ONE_CMT and model != MODEL_ONE_CMT_ORAL:
            raise Error("ValueError: parameterization='rate_clearance' (K and CL) is offered for the one-compartment "
                        "models; use 'clearance' or 'rate' for " + mname)
        model = MODEL_ONE_CMT_KCL if model == MODEL_ONE_CMT else MODEL_ONE_CMT_ORAL_KCL
    elif trans != "clearance":
        raise Error("ValueError: parameterization must be 'clearance', 'rate' or 'rate_clearance', not '" + trans + "'")
    var meth = _str(_value(names, values, "method"), "method")
    var method = 0
    if meth == "fo":
        method = METHOD_FO
    elif meth == "foce":
        method = METHOD_FOCE
    elif meth == "focei":
        method = METHOD_FOCEI
    elif meth == "laplace":
        method = METHOD_LAPLACE
    elif meth == "saem":
        method = METHOD_SAEM
    else:
        raise Error("ValueError: method must be 'fo', 'foce', 'focei', 'laplace' or 'saem', not '" + meth + "'")
    var ename = _str(_value(names, values, "error"), "error")
    var error = 0
    if ename == "additive":
        error = ERROR_ADDITIVE
    elif ename == "proportional":
        error = ERROR_PROPORTIONAL
    elif ename == "combined" or ename == "combined2":
        error = ERROR_COMBINED
    elif ename == "combined1":
        error = ERROR_COMBINED1
    elif ename == "log_additive":
        error = ERROR_LOG_ADDITIVE
    else:
        raise Error("ValueError: error must be 'additive', 'proportional', 'combined' (or 'combined2', variances add), "
                    "'combined1' (standard deviations add) or 'log_additive' (additive on the logarithm, DV holding "
                    "logarithms), not '" + ename + "'")
    w[NW_MODEL] = Float64(model)
    w[NW_METHOD] = Float64(method)
    w[NW_ERROR] = Float64(error)
    # dose_parameters (the door's `_dose_parameters`, :368-391)
    var dose_alag = False
    var dose_f = False
    var dose_r = False
    var dose_d = False
    var dp = _value(names, values, "dose_parameters")
    if dp.kind != SCHEMA_VALUE_NONE:
        var items = List[String]()
        if dp.kind == SCHEMA_VALUE_TEXT:
            items = _names(dp)
        elif dp.kind == SCHEMA_VALUE_NUMBERS or dp.kind == SCHEMA_VALUE_ARRAY:
            if len(dp.numbers) > 0:
                raise Error("TypeError: each dose_parameters name must be a string")
        else:
            raise _no_len(dp)
        for i in range(len(items)):  # small-loop(at most four names)
            var word = items[i].lower()
            if word == "alag1":
                if dose_alag:
                    raise Error("ValueError: dose_parameters names ALAG1 twice")
                dose_alag = True
            elif word == "f1":
                if dose_f:
                    raise Error("ValueError: dose_parameters names F1 twice")
                dose_f = True
            elif word == "r1":
                # lane w802: NONMEM's R1 and D1, the modelled rate and duration of RATE -1 / RATE -2 records
                if dose_r:
                    raise Error("ValueError: dose_parameters names R1 twice")
                dose_r = True
            elif word == "d1":
                if dose_d:
                    raise Error("ValueError: dose_parameters names D1 twice")
                dose_d = True
            else:
                raise Error("ValueError: dose_parameters takes 'ALAG1', 'F1', 'R1' and 'D1' (doses into CMT 1), not '"
                            + word + "'")
    w[NW_DOSE_ALAG] = 1.0 if dose_alag else 0.0
    var frd = 0
    if dose_f:
        frd += NW_DOSE_BIT_F
    if dose_r:
        frd += NW_DOSE_BIT_R
    if dose_d:
        frd += NW_DOSE_BIT_D
    w[NW_DOSE_FRD] = Float64(frd)
    var pnames = nlme_param_names(model, dose_alag, dose_f, dose_r, dose_d)
    var k = len(pnames)
    w[NW_K] = Float64(k)
    for req_name in ["theta", "omega", "sigma"]:  # small-loop(the three required initial estimates)
        if _value(names, values, String(req_name)).kind == SCHEMA_VALUE_NONE:
            raise Error("ValueError: " + String(req_name) + " (initial estimates) is required")
    var ndim = 0
    var cols = 1
    var theta = _floats(_value(names, values, "theta"), "theta", ndim, cols)
    w[NW_N_THETA] = Float64(len(theta))
    for i in range(min(len(theta), _THETA_KEPT)):  # small-loop(the structural parameters)
        w[NW_THETA + i] = theta[i]
    # eta: which parameters carry one, in OMEGA's order. `eta_of` holds every structural parameter (k may exceed the
    # MKMAX word slots: a three-compartment oral model with ALAG1 and F1 has 9, which nlme_request refuses by its count
    # before reading a slot); only the first MKMAX reach the words (audit p3-n-nlme: the slots were written past
    # NW_ETA_OF + MKMAX into NW_ETA_KIND and NW_THETA, and a 9th parameter named in eta read NW_ETA_KIND's word and
    # was refused as "named twice")
    var eta_of = List[Int](length=max(k, MKMAX), fill=-1)
    var eta = _value(names, values, "eta")
    var q = 0
    if eta.kind == SCHEMA_VALUE_NONE:
        for i in range(k):  # small-loop(the structural parameters)
            eta_of[i] = i
        q = k
    else:
        var items = List[String]()
        if eta.kind == SCHEMA_VALUE_TEXT:
            items = _names(eta)
            q = len(items)
        elif eta.kind == SCHEMA_VALUE_NUMBERS or eta.kind == SCHEMA_VALUE_ARRAY:
            q = len(eta.numbers)
        else:
            raise _no_len(eta)
        if q < 1 or q > MQ:
            raise Error("ValueError: eta must name between 1 and " + String(MQ) + " parameters")
        if eta.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: each eta name must be a string")
        for a in range(q):  # small-loop(the etas)
            var pk = _index_of(pnames, items[a].lower(), "eta")
            if eta_of[pk] >= 0:
                raise Error("ValueError: eta names " + pnames[pk] + " twice")
            eta_of[pk] = a
    for i in range(MKMAX):  # small-loop(the parameter slots)
        w[NW_ETA_OF + i] = Float64(eta_of[i])
    w[NW_Q] = Float64(q)
    var em = _value(names, values, "eta_model")
    var kinds = List[Int](length=q, fill=ETA_EXPONENTIAL)
    if em.kind == SCHEMA_VALUE_TEXT and em.text.find(chr(31)) < 0:
        var kd = _eta_kind(_str(em, "eta_model"))
        for a in range(q):  # small-loop(the etas)
            kinds[a] = kd
    else:
        var items = List[String]()
        var count = 0
        if em.kind == SCHEMA_VALUE_TEXT:
            items = _names(em)
            count = len(items)
        elif em.kind == SCHEMA_VALUE_NUMBERS or em.kind == SCHEMA_VALUE_ARRAY:
            count = len(em.numbers)
        else:
            raise _no_len(em)
        if count != q:
            raise Error("ValueError: eta_model must be one name or one name per eta (" + String(q) + ")")
        if em.kind != SCHEMA_VALUE_TEXT and q > 0:
            raise Error("TypeError: each eta_model must be a string")
        for a in range(q):  # small-loop(the etas)
            kinds[a] = _eta_kind(items[a].lower())
    for i in range(min(k, MKMAX)):  # small-loop(the structural parameters' slots)
        var a = eta_of[i]
        w[NW_ETA_KIND + i] = Float64(kinds[a]) if a >= 0 else 0.0
    # OMEGA: q variances (diagonal) or a q x q matrix (full block)
    var omega = _floats(_value(names, values, "omega"), "omega", ndim, cols)
    w[NW_OMEGA_FULL] = 1.0 if ndim == 2 and cols > 1 else 0.0
    w[NW_N_OMEGA] = Float64(len(omega))
    for i in range(min(len(omega), _OMEGA_KEPT)):  # small-loop(OMEGA's entries)
        w[NW_OMEGA + i] = omega[i]
    var sigma = _floats(_value(names, values, "sigma"), "sigma", ndim, cols)
    w[NW_N_SIGMA] = Float64(len(sigma))
    for i in range(min(len(sigma), _SIGMA_KEPT)):  # small-loop(the residual variances)
        w[NW_SIGMA + i] = sigma[i]
    # covariate effects (the C form: one TEXT, module note)
    var cv = _value(names, values, "covariates")
    var effects = List[String]()
    if cv.kind == SCHEMA_VALUE_TEXT:
        effects = _split(cv.text, chr(30))
    elif cv.kind == SCHEMA_VALUE_NUMBERS or cv.kind == SCHEMA_VALUE_ARRAY:
        if len(cv.numbers) > MC:
            raise Error("ValueError: at most " + String(MC) + " covariate effects are supported")
        if len(cv.numbers) > 0:
            raise Error("TypeError: object of type 'float' has no len()")
    elif cv.kind != SCHEMA_VALUE_NONE:
        raise _no_len(cv)
    var c = len(effects)
    if c > MC:
        raise Error("ValueError: at most " + String(MC) + " covariate effects are supported")
    w[NW_C] = Float64(c)
    var ncov_needed = 0
    for e in range(c):  # small-loop(the covariate effects)
        var fields = _split(effects[e], chr(31))
        if len(fields) != 5:
            raise Error("ValueError: each covariate effect is (parameter, column, kind, reference, initial)")
        var at = NW_COV + 5 * e
        w[at] = Float64(_index_of(pnames, fields[0].lower(), "covariates"))
        var col = _int_text(fields[1])
        if col < 0:
            raise Error("ValueError: a covariate column must be >= 0")
        w[at + 1] = Float64(col)
        ncov_needed = max(ncov_needed, col + 1)
        var kn = fields[2].lower()
        if kn == "power":
            w[at + 2] = Float64(COV_POWER)
        elif kn == "exponential":
            w[at + 2] = Float64(COV_EXPONENTIAL)
        elif kn == "linear":
            w[at + 2] = Float64(COV_LINEAR)
        else:
            raise Error("ValueError: a covariate's kind must be 'power', 'exponential' or 'linear', not '" + kn + "'")
        w[at + 3] = _float_text(fields[3])
        w[at + 4] = _float_text(fields[4])
    w[NW_NCOV_NEEDED] = Float64(ncov_needed)
    w[NW_MAX_ITER] = Float64(_as_int(_value(names, values, "max_iter")))
    w[NW_TOL] = _as_float(_value(names, values, "tol"))
    w[NW_MAX_INNER] = Float64(_as_int(_value(names, values, "max_inner_iter")))
    w[NW_COVARIANCE] = 1.0 if _as_int(_value(names, values, "covariance")) != 0 else 0.0
    w[NW_MATRIX] = Float64(_covariance_matrix(_value(names, values, "covariance_matrix")))
    # THETA bounds and fixed parameters (lane pmx-gaps-2), once per construction (None: none)
    _bounds_into(_value(names, values, "theta_bounds"), k, "theta_bounds", w, NW_THETA_BOUNDS, MKMAX)
    _flags_into(_value(names, values, "theta_fixed"), k, "theta_fixed", w, NW_THETA_FIXED, MKMAX)
    _bounds_into(_value(names, values, "covariate_bounds"), c, "covariate_bounds", w, NW_COV_BOUNDS, MC)
    _flags_into(_value(names, values, "covariate_fixed"), c, "covariate_fixed", w, NW_COV_FIXED, MC)
    var omf = _value(names, values, "omega_fixed")
    if _is_bool_value(omf):
        w[NW_OMEGA_BLOCK_FIXED] = 1.0 if omf.number != 0.0 else 0.0
    else:
        _flags_into(omf, q, "omega_fixed", w, NW_OMEGA_FIXED, MQ)
    var sgf = _value(names, values, "sigma_fixed")
    if _is_bool_value(sgf):
        for i in range(sigma_params(error)):  # small-loop(the residual parameters)
            w[NW_SIGMA_FIXED + i] = 1.0 if sgf.number != 0.0 else 0.0
    else:
        _flags_into(sgf, sigma_params(error), "sigma_fixed", w, NW_SIGMA_FIXED, 2)
    w[NW_STATUS] = 1.0
    return w^


def _saem_words(names: List[String], values: List[SchemaValue], mut w: List[Float64]) raises:
    """`saem_settings` (bindings/nlme_saem_unpack.mojo:52-89): SAEM's values, read only with method='saem'."""
    var at = NW_SAEM
    # the door's order (bindings/nlme_saem_unpack.mojo:55-56): n_burn is read (and refused) before n_exploratory
    w[at] = Float64(_exact_int(_value(names, values, "n_burn"), "n_burn"))
    var n_exploratory = _exact_int(_value(names, values, "n_exploratory"), "n_exploratory")
    w[at + 1] = Float64(n_exploratory)
    w[at + 2] = Float64(_exact_int(_value(names, values, "n_smoothing"), "n_smoothing"))
    w[at + 3] = _number(_value(names, values, "exploratory_alpha"), "exploratory_alpha")
    w[at + 4] = _number(_value(names, values, "smoothing_alpha"), "smoothing_alpha")
    var sa_on = _as_int(_value(names, values, "simulated_annealing")) != 0
    var n_sa = _value(names, values, "n_annealing")
    if not sa_on:
        w[at + 5] = 0.0
    elif n_sa.kind == SCHEMA_VALUE_NONE:
        w[at + 5] = Float64(n_exploratory // 2)   # saemix nbiter.sa: half the exploratory iterations
    else:
        w[at + 5] = Float64(_exact_int(n_sa, "n_annealing"))
    w[at + 6] = _number(_value(names, values, "annealing_factor"), "annealing_factor")
    w[at + 7] = Float64(_exact_int(_value(names, values, "n_chains"), "n_chains"))
    var kern = _value(names, values, "n_kernel_iter")
    var n_k = 0
    if kern.kind == SCHEMA_VALUE_NUMBERS or kern.kind == SCHEMA_VALUE_ARRAY:
        n_k = len(kern.numbers)
    elif kern.kind == SCHEMA_VALUE_TEXT:
        n_k = kern.text.byte_length()
    else:
        raise _no_len(kern)
    if n_k != 3:
        raise Error("ValueError: n_kernel_iter must hold three counts (prior, component, block kernels)")
    for i in range(3):  # small-loop(the three kernels)
        if kern.kind == SCHEMA_VALUE_TEXT:
            raise Error("TypeError: each n_kernel_iter count must be an int")
        var x = kern.numbers[i]
        if not (x == x) or Float64(Int(x)) != x:
            raise Error("TypeError: each n_kernel_iter count must be an int")
        w[at + 8 + i] = x
    w[at + 11] = _number(_value(names, values, "target_acceptance"), "target_acceptance")
    w[at + 12] = _number(_value(names, values, "rw_step"), "rw_step")
    w[at + 13] = _number(_value(names, values, "rw_init"), "rw_init")
    w[at + 14] = Float64(_exact_int(_value(names, values, "optimization_iter"), "optimization_iter"))
    w[at + 15] = _number(_value(names, values, "optimization_tol"), "optimization_tol")
    w[at + 16] = Float64(_exact_int(_value(names, values, "n_fim_iter"), "n_fim_iter"))
    w[at + 17] = Float64(_exact_int(_value(names, values, "n_is_samples"), "n_is_samples"))
    w[at + 18] = Float64(_exact_int(_value(names, values, "is_df"), "is_df"))
    var sv = _value(names, values, "seed")
    var seed = _exact_int(sv, "seed")
    if seed < 0:
        raise Error("ValueError: seed must be a non-negative integer")
    var bits = UInt64(seed)
    w[at + 19] = Float64(Int(bits & UInt64(0xFFFFFFFF)))
    w[at + 20] = Float64(Int(bits >> 32))
