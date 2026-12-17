# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`NonlinearMixedEffects.from_nmtran` IN CORE (lane lack-b3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 4, docs/
plans/SCHEMA_READER_SPEC.md C56): the constructor values a control stream sets, as the schema reader's typed values
(core/member_schema_types.mojo `SchemaValue`, in the C forms nlme/settings_words.mojo reads), merged with the caller's
other constructor values in Python's order, then the NEW words of the NLME member (`nlme_settings_words`, the one
body) with the control stream's text and its directory kept after them.

  nmtran_defined(name)                 the sixteen constructor parameters the control stream defines (from_nmtran
                                       refuses each as a keyword: the door's `defined` list, bindings/
                                       nlme_nmtran_door.mojo `nmtran_from`)
  nmtran_estimator_values(m, names, values)
                                       the door's `_estimator_kwargs` (bindings/nlme_nmtran_door.mojo:126-179), moved:
                                       the values the control stream sets, in its order, in the C forms of
                                       nlme/settings_words.mojo's module note
  nmtran_python_default(name)          NonlinearMixedEffects' own default of a parameter the control stream MAY set
                                       (max_iter, tol, n_exploratory, n_smoothing, n_chains, seed, n_is_samples; the
                                       stream sets method, covariance and covariance_matrix always)
  nmtran_new_words(names, finals, at, m, text, base, spec)
                                       Python's from_nmtran order (`nmtran_from` :301-311): the constructor's
                                       defaults, then what the control stream sets, then the caller's parameters;
                                       the NEW words, then the text, its directory and the specification's JSON
                                       (`nmtran_words_text` 2, 3 and 4: nmtran_spec_, made once here as the door
                                       made it once at from_nmtran)
  nmtran_words_text(words, which)      text `which` after the fixed words (0 / 1 the refusals, 2 the control stream,
                                       3 its directory, 4 the specification's JSON); "" when absent

THE MERGE OF A VALUE THE STREAM MAY SET. The named constructor (core/schema/nlme.json "NonlinearMixedEffects.
from_nmtran") lists method, covariance, covariance_matrix, max_iter, tol, n_exploratory, n_smoothing, n_chains, seed
and n_is_samples with the default None, so a value the caller gives wins over the stream's (Python's `params` set
last) and a value not given takes the stream's, else NonlinearMixedEffects' default. A None the caller gives on
purpose reads as not given (Python would refuse it at fit: the only difference, in the caller's favour).

Light by design (the schema table imports the hook that calls this): nlme/nmtran.mojo (the parser), nlme/
settings_words.mojo and the reader's value types. Cost: once per construction: the parse (the door's) and a few
hundred words; serial by nature (one control stream).
"""
from std.collections.string import chr
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_NONE_UNSET,
)
from core.member_schema_text import schema_float_repr
from nlme.nmtran import NmModel
from nlme.settings_words import NW_WORDS, nlme_settings_words


def nmtran_defined(name: String) -> Bool:
    """Whether the control stream defines constructor parameter `name` (NMTRAN_DEFINED: the sixteen constructor
    parameters the control stream defines; Python's `nmtran_from` refuses each as a keyword). Sixteen compares,
    nothing allocated (lane audit-lack: it split a comma-joined NMTRAN_DEFINED constant into a fresh list of sixteen
    strings at every call, and both callers call it once per parameter, inside their loops; the constant is gone)."""
    return (name == "model" or name == "theta" or name == "omega" or name == "sigma" or name == "eta"
            or name == "eta_model" or name == "error" or name == "covariates" or name == "theta_bounds"
            or name == "theta_fixed" or name == "covariate_bounds" or name == "covariate_fixed"
            or name == "omega_fixed" or name == "sigma_fixed" or name == "parameterization"
            or name == "dose_parameters")


def _none() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _text(s: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, s.copy())


def _int(x: Int) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))


def _float(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _bool(b: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if b else 0.0, String(""))


def _numbers(values: List[Float64]) -> SchemaValue:
    """A Python list of floats (the door's `_flist`)."""
    var v = SchemaValue(SCHEMA_VALUE_NUMBERS, 0.0, String(""))
    v.numbers = values.copy()
    return v^


def _joined(items: List[String], sep: String) -> String:
    var out = String("")
    for i in range(len(items)):  # small-loop(a model-size list of names)
        if i > 0:
            out += sep
        out += items[i]
    return out^


def _names(items: List[String]) -> SchemaValue:
    """A list of names in the C form (joined by "\\x1f"; the door's `_slist`)."""
    return _text(_joined(items, chr(31)))


def _flags(flags: List[Bool]) -> SchemaValue:
    """The door's `_flags_object`: None when no flag is set, else one 0 / 1 per parameter."""
    var seen = False
    for i in range(len(flags)):  # small-loop(a model-size vector)
        if flags[i]:
            seen = True
    if not seen:
        return _none()
    var values = List[Float64](length=len(flags), fill=0.0)
    for i in range(len(flags)):  # small-loop(a model-size vector)
        values[i] = 1.0 if flags[i] else 0.0
    return _numbers(values)


def _bounds(has_lo: List[Bool], lo: List[Float64], has_hi: List[Bool], hi: List[Float64]) -> SchemaValue:
    """The door's `_bounds_object` in the C form: None when no bound is set, else an n x 2 ARRAY (lower, upper), NaN
    for a side with no bound (a row of two NaN for Python's None entry)."""
    var seen = False
    for i in range(len(has_lo)):  # small-loop(a model-size vector)
        if has_lo[i] or has_hi[i]:
            seen = True
    if not seen:
        return _none()
    var nan = nan_f64()
    var n = len(has_lo)
    var v = SchemaValue(SCHEMA_VALUE_ARRAY, 0.0, String(""))
    v.numbers = List[Float64](length=2 * n, fill=nan)
    v.cols = 2
    for i in range(n):  # small-loop(a model-size vector)
        if has_lo[i]:
            v.numbers[2 * i] = lo[i]
        if has_hi[i]:
            v.numbers[2 * i + 1] = hi[i]
    return v^


def _omega(m: NmModel) -> SchemaValue:
    """The estimator's omega: q variances, or the q x q block (the door's `_omega_object`: a list of rows, an ARRAY
    with q columns in the C form)."""
    if not m.omega_full:
        return _numbers(m.omega)
    var v = SchemaValue(SCHEMA_VALUE_ARRAY, 0.0, String(""))
    v.numbers = m.omega.copy()
    v.cols = len(m.eta_names)
    return v^


def _covariates(m: NmModel) -> SchemaValue:
    """The covariate effects (parameter, column, kind, reference, initial) in the C form: the fields joined by
    "\\x1f", the effects by "\\x1e" (numbers as Python's repr, which nlme/settings_words.mojo reads back exactly);
    None when there is none."""
    if len(m.cv_param) == 0:
        return _none()
    var effects = List[String]()
    for e in range(len(m.cv_param)):  # small-loop(the covariate effects, at most 8)
        var fields: List[String] = [m.cv_param[e].copy(), String(m.cv_col[e]), m.cv_kind[e].copy(),
                                    schema_float_repr(m.cv_ref[e]), schema_float_repr(m.cv_init[e])]
        effects.append(_joined(fields, chr(31)))
    return _text(_joined(effects, chr(30)))


def _put(mut names: List[String], mut values: List[SchemaValue], name: String, var value: SchemaValue):
    names.append(name.copy())
    values.append(value^)


def nmtran_estimator_values(m: NmModel, mut names: List[String], mut values: List[SchemaValue]):
    """The constructor values the control stream sets (the door's `_estimator_kwargs`, in its order), appended."""
    _put(names, values, "model", _text(m.model_word))
    _put(names, values, "parameterization", _text(m.param_word))
    _put(names, values, "method", _text(m.method_word))
    _put(names, values, "theta", _numbers(m.theta))
    _put(names, values, "omega", _omega(m))
    _put(names, values, "sigma", _numbers(m.sigma))
    _put(names, values, "eta", _names(m.eta_names))
    _put(names, values, "eta_model", _names(m.eta_models))
    _put(names, values, "error", _text(m.error_word))
    _put(names, values, "covariates", _covariates(m))
    _put(names, values, "theta_bounds", _bounds(m.t_has_lo, m.t_lo, m.t_has_hi, m.t_hi))
    _put(names, values, "theta_fixed", _flags(m.t_fixed))
    _put(names, values, "covariate_bounds", _bounds(m.c_has_lo, m.c_lo, m.c_has_hi, m.c_hi))
    _put(names, values, "covariate_fixed", _flags(m.c_fixed))
    _put(names, values, "omega_fixed", _bool(True) if m.om_block_fixed else _flags(m.om_fixed))
    _put(names, values, "sigma_fixed", _flags(m.sg_fixed))
    if m.dose_alag or m.dose_f:
        var dp = List[String]()
        if m.dose_alag:
            dp.append("ALAG1")
        if m.dose_f:
            dp.append("F1")
        _put(names, values, "dose_parameters", _names(dp))
    else:
        _put(names, values, "dose_parameters", _none())
    _put(names, values, "covariance", _bool(m.covariance))
    _put(names, values, "covariance_matrix", _text(m.matrix_word))
    if m.has_max_iter:
        _put(names, values, "max_iter", _int(m.max_iter))
    if m.has_tol:
        _put(names, values, "tol", _float(m.tol))
    if m.has_n_exploratory:
        _put(names, values, "n_exploratory", _int(m.n_exploratory))
    if m.has_n_smoothing:
        _put(names, values, "n_smoothing", _int(m.n_smoothing))
    if m.has_n_chains:
        _put(names, values, "n_chains", _int(m.n_chains))
    if m.has_seed:
        _put(names, values, "seed", _int(m.seed))
    if m.has_n_is:
        _put(names, values, "n_is_samples", _int(m.n_is))


def nmtran_python_default(name: String) -> SchemaValue:
    """NonlinearMixedEffects' default (bindings/mojolearn/_pmx_estimator.py `__init__`) of a value the named
    constructor lists with None so that the stream's may stand (module note); None for any other name."""
    if name == "max_iter":
        return _int(200)
    if name == "tol":
        return _float(1e-6)
    if name == "n_exploratory":
        return _int(300)
    if name == "n_smoothing":
        return _int(100)
    if name == "n_chains":
        return _int(1)
    if name == "seed":
        return _int(23456)
    if name == "n_is_samples":
        return _int(5000)
    if name == "method":
        return _text("focei")
    if name == "covariance":
        return _bool(True)
    if name == "covariance_matrix":
        return _text("sandwich")
    return _none()


def _index(names: List[String], name: String) -> Int:
    for i in range(len(names)):  # small-loop(the constructor's parameters, once per construction)
        if names[i] == name:
            return i
    return -1


def _put_text(mut words: List[Float64], text: String):
    """`text`'s UTF-8 bytes appended one per word after its byte count (nlme/settings_words.mojo's form)."""
    var b = text.as_bytes()
    words.reserve(len(words) + 1 + len(b))
    words.append(Float64(len(b)))
    for i in range(len(b)):  # small-loop(the bytes of the control stream, once per construction)
        words.append(Float64(Int(b[i])))


def nmtran_words_text(words: List[Float64], which: Int) -> String:
    """Text `which` after the fixed words (module note); "" when absent."""
    var at = NW_WORDS
    for _ in range(which):  # small-loop(at most three texts skipped)
        if at >= len(words):
            return String("")
        at += 1 + Int(words[at])
    if at >= len(words):
        return String("")
    var n = Int(words[at])
    if at + 1 + n > len(words):
        return String("")
    var bytes = List[UInt8](capacity=n)
    for i in range(n):  # small-loop(the bytes of one kept text, once per fit or to_nmtran)
        bytes.append(UInt8(Int(words[at + 1 + i])))
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def nmtran_new_words(entry_names: List[String], finals: List[SchemaValue], at: Int, m: NmModel, text: String,
                     base: String, spec: String) -> List[Float64]:
    """The NEW words of `NonlinearMixedEffects.from_nmtran` (module note): `entry_names` / `finals` the named
    constructor's parameters and final values (the control stream's at `at`, skipped; the sixteen the stream defines
    are refused before this when given, and skipped). Never raises: values the door refuses give the refused words
    (nlme/settings_words.mojo), raised at the state's first fit, predict or simulate, as the door's `_parse`."""
    var names = List[String]()
    var values = List[SchemaValue]()
    nmtran_settings(entry_names, finals, at, m, names, values)
    var words = nlme_settings_words(names, values)
    _put_text(words, text)
    _put_text(words, base)
    _put_text(words, spec)
    return words^


def nmtran_settings(entry_names: List[String], finals: List[SchemaValue], at: Int, m: NmModel,
                    mut names: List[String], mut values: List[SchemaValue]):
    """NonlinearMixedEffects' constructor values of a from_nmtran construction (Python's: the stream's
    `_estimator_kwargs`, then the caller's `params`, which win; a value the caller left out keeps the stream's or
    Python's default): what NEW packs (`nmtran_new_words`) and what the state's get_params answers (leftovers3:
    core/member_state_ops.mojo `_nmtran_record`). Once per construction."""
    var stream_names = List[String]()
    var stream_values = List[SchemaValue]()
    nmtran_estimator_values(m, stream_names, stream_values)
    names.reserve(len(entry_names) + len(stream_names))
    values.reserve(len(entry_names) + len(stream_names))
    # the caller's values (Python's `params`, set last: they win), then the stream's for every name not given
    for i in range(len(entry_names)):  # small-loop(the named constructor's parameters, once per construction)
        if i == at or nmtran_defined(entry_names[i]):
            continue
        # lane wire6 (leftovers3's open item): only a None LEFT OUT takes the stream's value or Python's default (the
        # reader marks it: core/member_schema_types.mojo SCHEMA_NONE_UNSET); a None the caller GAVE is Python's
        # `params` entry, set last, and wins (method=None stays None)
        if finals[i].kind == SCHEMA_VALUE_NONE and finals[i].integer == Int64(SCHEMA_NONE_UNSET):
            if _index(stream_names, entry_names[i]) >= 0:
                continue  # the stream's value stands (appended below)
            var fallback = nmtran_python_default(entry_names[i])
            if fallback.kind != SCHEMA_VALUE_NONE:
                names.append(entry_names[i].copy())
                values.append(fallback^)
                continue
        names.append(entry_names[i].copy())
        values.append(finals[i].copy())
    for i in range(len(stream_names)):  # small-loop(the values the stream sets, once per construction)
        if _index(names, stream_names[i]) >= 0:
            continue
        names.append(stream_names[i].copy())
        values.append(stream_values[i].copy())
