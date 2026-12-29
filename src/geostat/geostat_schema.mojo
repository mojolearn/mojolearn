# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GEOSTAT SCHEMA'S PARAMETER HOOKS (lane N-GEO, pass 3 wave 1, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16;
docs/plans/C_LIBRARY_PASS3_SPEC.md 5.1, family 51 GEOSTAT): the parameters of the GEOSTAT family whose reading is
the geostat door's own computation (bindings/geostat_door.mojo), kept in core as the door's RUN functions
(geostat/door_run.mojo) so that the C path refuses in the door's words, from the same function:

  `geo_model_hook`       VariogramModel `model`, the kriging classes' `variogram_model`: the model word as its code
                         (geostat/door_run.mojo `geo_model_kind`: a custom model and an
                         unknown word refused in its words; a value that is not a str is read as "", as the door's
                         `_text` reads it, bindings/geostat_door.mojo:126). Packs the code (geostat/items.mojo MODEL_*).
  `geo_nu_hook`          VariogramModel `nu`: Python's float() of the value (a numeric str parses), then
                         `geo_nu_code` (above 0, at most 1000). Packs the code (NU_*, or the float32 bits).
  `geo_vparams_hook`     the kriging classes' `variogram_parameters`: None, a list (NUMBERS / a vector ARRAY) or a dict
                         (text keys), packed as SEVEN words the member reads AFTER the experimental variogram, where the
                         door parses them (bindings/geostat_door.mojo:449-489 `_variogram_parameters`, after the
                         request at :590-606), so the count and key refusals (`geo_vparams_check_count` /
                         `geo_vparams_check_keys`) come in the door's order, from the member (geostat/geostat_member.mojo
                         `_krige_vparams`): [k] form 0 None / 1 list / 2 dict; a list: [k+1] its length, [k+2 .. k+5]
                         its first four numbers, [k+6] 0 (a str: the bits of the entries whose character float()
                         refuses, each such entry holding the character's code point; audit-p3-n-geo: a str is the
                         door's sequence of characters, it was refused in words of our own); a dict: [k+1] the keys
                         present (1 'nugget', 2 'range', 4 'psill', 8 'sill', 16 'nu'), [k+2] psill, [k+3] range,
                         [k+4] nugget, [k+5] sill, [k+6] nu; for 'linear' and 'power' the keys 1 'nugget', 32 'slope'
                         or 'scale', 64 'exponent', [k+2] the slope or scale, [k+3] the exponent. A value
                         the door's len() refuses (an int, a float, a bool: Python's TypeError words) is refused here.
  `geo_drift_hook`       UniversalKriging `drift_terms`: None, or the term names (a TEXT value: one name, or several
                         joined by "\\x1f", the unit separator: the C form of a list of names, C_LIBRARY_PASS3_SPEC.md
                         9.1 D5; a NUMBERS value: a list whose elements are not names, each read as "" by the door's
                         `_text`), each through `geo_drift_term` ('functional' and unknown names refused in its words). Packs
                         [k] 1 when 'regional_linear' is named, [k+1] the number of times 'specified' is named (the
                         door appends the specified drifts once per 'specified', bindings/geostat_door.mojo:616-627).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate`
False: pack only, never raise). `who` is the estimator's class name (`e.name`), the door's `who` of the kriging
constructors (bindings/geostat_door.mojo:526) and of `VariogramModel`'s evaluation (:352). Python-free; once per
construction or stage check, never per row. Serial by nature (a handful of words).
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.member_schema_text import (
    schema_word_put, schema_hook_refuse, schema_text_format, schema_parse_float, schema_repr_text,
)
from geostat.door_run import (
    geo_model_kind, geo_nu_code, geo_drift_term, GEO_DRIFT_REGIONAL_LINEAR, GEO_DRIFT_POINT_LOG, GEO_DRIFT_EXTERNAL,
)

#: the NEW words of a kriging object that say whether drift_terms names 'point_log' and 'external_Z'
comptime GEO_WORD_POINT_LOG = 32
comptime GEO_WORD_EXTERNAL = 33

#: the words `geo_vparams_hook` writes from its pack word (the member reads the same layout)
comptime GEO_VPARAMS_WORDS = 7
comptime GEO_VPARAMS_NONE = 0
comptime GEO_VPARAMS_LIST = 1
comptime GEO_VPARAMS_DICT = 2
#: the key bits of a dict `variogram_parameters`
comptime GEO_VKEY_NUGGET = 1
comptime GEO_VKEY_RANGE = 2
comptime GEO_VKEY_PSILL = 4
comptime GEO_VKEY_SILL = 8
comptime GEO_VKEY_NU = 16
comptime GEO_VKEY_SCALE = 32
comptime GEO_VKEY_EXPONENT = 64


def _kind_text(p_texts: List[String], value: SchemaValue, estimator: String, name: String) -> String:
    """The param's kind text for `value`'s kind, or the reader's generic words when the param gives none."""
    var text = String("")
    if value.kind >= 0 and value.kind < len(p_texts):
        text = p_texts[value.kind].copy()
    if text.byte_length() == 0:
        text = "TypeError: {estimator}: " + name + "={repr} is not one of the accepted forms"
    return schema_text_format(text, value, estimator)


def geo_model_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """The variogram model word as its code (module note); every value kind goes through `geo_model_kind`, a
    non-str as "" (the door's `_text`)."""
    ref p = e.params[at]
    ref value = finals[at]
    var word = String("")
    if value.kind == SCHEMA_VALUE_TEXT:
        word = value.text.copy()
    var code = -1
    try:
        code = geo_model_kind(word, e.name)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    schema_word_put(words, p.index, Float64(code))


def geo_nu_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                validate: Bool) raises:
    """VariogramModel `nu`: float(nu) (bindings/geostat_door.mojo:132 `_f64`), then its Matern code."""
    ref p = e.params[at]
    ref value = finals[at]
    var x = 0.0
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        x = value.number
    elif value.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_float(value.text)
        if not parsed.ok:
            _ = schema_hook_refuse(validate, "ValueError: could not convert string to float: "
                                   + schema_repr_text(value.text))
            return
        x = parsed.number
    else:
        _ = schema_hook_refuse(validate, _kind_text(p.kind_texts, value, e.name, p.name))
        return
    var code = -1
    try:
        code = geo_nu_code(x, e.name)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    schema_word_put(words, p.index, Float64(code))


def geo_vparams_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """The kriging classes' `variogram_parameters` as GEO_VPARAMS_WORDS words (module note); its count and key
    checks are the member's, in the door's place."""
    ref p = e.params[at]
    ref value = finals[at]
    var k = p.index
    for i in range(GEO_VPARAMS_WORDS):  # small-loop(seven words, once per construction)
        schema_word_put(words, k + i, 0.0)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if value.kind == SCHEMA_VALUE_TEXT:
        # a str is a sequence to the door (audit-p3-n-geo, traced: bindings/geostat_door.mojo:479-489): len() counts its
        # characters and each entry read is float() of one character, AFTER the count check, in the member's place.
        # So the count and the first four characters are packed: a character float() parses as its number, one it
        # refuses as its code point with its bit set in word k + 6 (the member raises float()'s words for it when it
        # reads that entry: geostat/geostat_member.mojo `_krige_vparams`)
        var count = 0
        var bad = 0
        for point in value.text.codepoints():  # small-loop(the characters of one short str, once per construction)
            var cp = Int(point)
            if count < 4:
                var parsed = schema_parse_float(String(chr(cp)))
                if parsed.ok:
                    schema_word_put(words, k + 2 + count, parsed.number)
                else:
                    schema_word_put(words, k + 2 + count, Float64(cp))
                    bad |= 1 << count
            count += 1
        schema_word_put(words, k, Float64(GEO_VPARAMS_LIST))
        schema_word_put(words, k + 1, Float64(count))
        schema_word_put(words, k + 6, Float64(bad))
        return
    if value.kind == SCHEMA_VALUE_NUMBERS or (value.kind == SCHEMA_VALUE_ARRAY
                                               and (value.cols <= 0 or value.cols == len(value.numbers))):
        # a list (or a vector): the door's len() and its first entries (bindings/geostat_door.mojo:479-489)
        var count = len(value.numbers)
        schema_word_put(words, k, Float64(GEO_VPARAMS_LIST))
        schema_word_put(words, k + 1, Float64(count))
        for i in range(min(count, 4)):  # small-loop(at most four numbers: sill, range, nugget, nu)
            schema_word_put(words, k + 2 + i, value.numbers[i])
        return
    if value.kind == SCHEMA_VALUE_DICT:
        # text keys (`keys` with their values in `numbers`); numeric keys hold none of the door's keys
        var flags = 0
        # 'linear' and 'power' name other keys (PyKrige: slope; scale, exponent), kept in the psill and range words
        var scale_key = String("")
        for i in range(min(len(e.params), len(finals))):  # small-loop(the parameters, once per construction from a dict)
            if e.params[i].name == "variogram_model" and finals[i].kind == SCHEMA_VALUE_TEXT:
                if finals[i].text == "linear":
                    scale_key = String("slope")
                elif finals[i].text == "power":
                    scale_key = String("scale")
                break
        for i in range(len(value.keys)):  # small-loop(the keys of one small dict)
            if i >= len(value.numbers):
                break
            ref key = value.keys[i]
            var x = value.numbers[i]
            if key == "nugget":
                flags |= GEO_VKEY_NUGGET
                schema_word_put(words, k + 4, x)
            elif scale_key.byte_length() > 0:
                if key == scale_key:
                    flags |= GEO_VKEY_SCALE
                    schema_word_put(words, k + 2, x)
                elif key == "exponent":
                    flags |= GEO_VKEY_EXPONENT
                    schema_word_put(words, k + 3, x)
            elif key == "range":
                flags |= GEO_VKEY_RANGE
                schema_word_put(words, k + 3, x)
            elif key == "psill":
                flags |= GEO_VKEY_PSILL
                schema_word_put(words, k + 2, x)
            elif key == "sill":
                flags |= GEO_VKEY_SILL
                schema_word_put(words, k + 5, x)
            elif key == "nu":
                flags |= GEO_VKEY_NU
                schema_word_put(words, k + 6, x)
        schema_word_put(words, k, Float64(GEO_VPARAMS_DICT))
        schema_word_put(words, k + 1, Float64(flags))
        return
    _ = schema_hook_refuse(validate, _kind_text(p.kind_texts, value, e.name, p.name))


def geo_drift_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """UniversalKriging `drift_terms` (module note): [k] the regional linear flag, [k+1] the 'specified' count, and 1 in
    GEO_WORD_POINT_LOG and GEO_WORD_EXTERNAL when 'point_log' and 'external_Z' are named."""
    ref p = e.params[at]
    ref value = finals[at]
    var k = p.index
    schema_word_put(words, k, 0.0)
    schema_word_put(words, k + 1, 0.0)
    schema_word_put(words, GEO_WORD_POINT_LOG, 0.0)
    schema_word_put(words, GEO_WORD_EXTERNAL, 0.0)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    var names = List[String]()
    if value.kind == SCHEMA_VALUE_TEXT:
        var text = value.text.copy()
        var parts = text.split(chr(31))  # the unit separator joins the names (capi/mojolearn_core_capi.mojo:972)
        for t in range(len(parts)):  # small-loop(the names of one drift_terms value)
            names.append(String(parts[t]))
        _ = text.byte_length()  # the slices above read it
    elif value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        # a list of numbers: each element is not a str, which the door reads as "" (`_text`)
        for _ in range(len(value.numbers)):  # small-loop(the elements of one drift_terms value)
            names.append(String(""))
    elif value.kind == SCHEMA_VALUE_DICT:
        # audit-p3-n-geo, traced (bindings/geostat_door.mojo:615-617): the door takes len(terms), then terms[0]: an
        # empty dict names no term (accepted, as Python); a C dict has text keys only, so terms[0] is Python's
        # KeyError for key 0 (was our own words, "drift_terms is a list of drift term names, not a dict")
        if len(value.keys) > 0:
            _ = schema_hook_refuse(validate, _kind_text(p.kind_texts, value, e.name, p.name))
            return
    else:
        _ = schema_hook_refuse(validate, _kind_text(p.kind_texts, value, e.name, p.name))
        return
    var linear = 0.0
    var specified = 0.0
    for t in range(len(names)):  # small-loop(the named drift terms)
        var term = -1
        try:
            term = geo_drift_term(names[t], e.name)
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        if term == GEO_DRIFT_REGIONAL_LINEAR:
            linear = 1.0
        elif term == GEO_DRIFT_POINT_LOG:
            schema_word_put(words, GEO_WORD_POINT_LOG, 1.0)
        elif term == GEO_DRIFT_EXTERNAL:
            schema_word_put(words, GEO_WORD_EXTERNAL, 1.0)
        else:
            specified += 1.0
    schema_word_put(words, k, linear)
    schema_word_put(words, k + 1, specified)
