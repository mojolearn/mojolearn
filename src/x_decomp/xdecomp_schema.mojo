# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE XDECOMP SCHEMA'S PARAMETER HOOKS (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16 and the
FILE FIX rows "manifold_metric", "radius_words", "none_reciprocal_of"): a door's computation kept in one core function
each, called by core/member_schema_table.mojo `schema_hook` at the parameter's value stage with the hook signature
`(e, at, finals, mut words, validate)` (`validate` False: pack only, never raise).

  manifold_metric_hook  Isomap / MDS / ClassicalMDS `metric` (+ the sibling `p` and `metric_params`): the door's
                        `_metric_spec` / `_mani_metric` (bindings/mani_decomp_native_door.mojo:125-168): MDS and
                        ClassicalMDS name 'precomputed' (-2) and 'euclidean' (-1) first; then metric_params may only
                        carry 'p' (which wins over the `p` parameter); 'euclidean' / 'l2' -> (0, 2); 'minkowski' p:
                        p > 0, 2 -> (0, 2), 1 -> (1, 1), +inf -> (2, 0), else (3, p); a named metric -> (its code, 0).
                        The code into the pack word, the power into the next word.
  isomap_radius_hook    Isomap `radius`: word 9 given (1 / 0), word 10 the radius rounded to float32 (`_mani_f32`),
                        word 11 the byte count of Python's str(radius) and its bytes after the words
                        (core/xdecomp_member.mojo XDECOMP_ISOMAP_PARAM_COUNT "plus the radius text's byte words").
  lda_prior_hook        LatentDirichletAllocation doc_topic_prior / topic_word_prior: None packs 1 / n_components
                        (scikit-learn's default prior), a number packs itself.
  ica_fun_args_hook     FastICA fun_args (lane P3-M-XDEC): falsy -> alpha 1.0; a dict's 'alpha' (1.0 absent) in
                        [1, 2]; a truthy non-dict fails `.get` in Python's words; the alpha into word 5.
  lda_batch_size_hook   LatentDirichletAllocation batch_size (lane AUDIT-P3-M-XDEC): a positive int packs itself;
                        anything else is refused under learning_method='online' and packs 0 under 'batch' (the
                        member's partial_fit refuses it), as the door reads it at an online fit and a partial_fit.

The parameter's own kind texts and number checks ran before the hook (core/member_schema.mojo); a str reaches a
hook unread. Python-free; once per construction or fit stage. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT,
    SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_number_of, schema_hook_refuse, schema_text_format,
    schema_text_str, schema_repr_text, schema_parse_float,
)
from core.cluster_member_words import member_words_append_text

#: core/xdecomp_member.mojo's Isomap words: 9 radius given, 10 radius, 11 its text's byte count, 12
#: neighbors_algorithm (lane w749b), 13 the bytes
comptime _ISOMAP_RADIUS_GIVEN = 9
comptime _ISOMAP_RADIUS_TEXT_COUNT = 11
comptime _ISOMAP_PARAM_COUNT = 13


def _sorted(var names: List[String]) -> List[String]:
    """`sorted(names)` (a handful of metric_params keys, in a refusal text)."""
    for i in range(1, len(names)):  # small-loop(the extra metric_params keys of one refusal)
        var k = i
        while k > 0 and names[k] < names[k - 1]:
            var held = names[k].copy()
            names[k] = names[k - 1].copy()
            names[k - 1] = held^
            k -= 1
    return names^


def manifold_metric_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """Isomap / MDS / ClassicalMDS metric (module note)."""
    ref p = e.params[at]
    var who = e.name.copy()
    var metric = finals[at].copy()
    if metric.kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, metric, who))
        return
    var name = metric.text.copy()
    var mds = False
    for k in range(len(p.spellings)):  # small-loop(the metric spellings: does this class name 'precomputed'?)
        if p.spellings[k] == "precomputed":
            mds = True
    var code = 0.0
    var power = 0.0
    if mds and name == "precomputed":
        schema_word_put(words, p.index, -2.0)
        schema_word_put(words, p.index + 1, 0.0)
        return
    if mds and name == "euclidean":
        schema_word_put(words, p.index, -1.0)
        schema_word_put(words, p.index + 1, 2.0)
        return
    # p: the `p` parameter (Isomap) or 2 (MDS, ClassicalMDS), then metric_params' 'p' wins
    var pw = 2.0
    var shown_p = String("2")
    var p_at = schema_param_index(e, "p")
    if p_at >= 0 and p_at < len(finals):
        pw = schema_number_of(finals[p_at], 2.0)
        if finals[p_at].kind == SCHEMA_VALUE_TEXT:
            var parsed = schema_parse_float(finals[p_at].text)
            if not parsed.ok:
                _ = schema_hook_refuse(validate, "ValueError: could not convert string to float: "
                    + schema_repr_text(finals[p_at].text))
                return
            pw = parsed.number
        shown_p = schema_text_str(finals[p_at])
    var params_at = schema_param_index(e, "metric_params")
    if params_at >= 0 and params_at < len(finals) and finals[params_at].kind == SCHEMA_VALUE_DICT:
        ref given = finals[params_at]
        var extra = List[String]()
        var from_dict = -1
        for k in range(len(given.keys)):  # small-loop(the keys of one metric_params dict)
            if given.keys[k] == "p":
                from_dict = k
            else:
                extra.append(given.keys[k].copy())
        if len(extra) > 0:
            var shown = String("[")
            var ordered = _sorted(extra^)
            for k in range(len(ordered)):  # small-loop(the extra keys, in the refusal text)
                if k > 0:
                    shown += ", "
                shown += schema_repr_text(ordered[k])
            _ = schema_hook_refuse(validate, "NotImplementedError: " + who + ": metric_params " + shown
                + "] are not carried")
            return
        if from_dict >= 0 and from_dict < len(given.numbers):
            pw = given.numbers[from_dict]
    _ = shown_p
    if name == "euclidean" or name == "l2":
        code = 0.0
        power = 2.0
    elif name == "minkowski":
        if not pw > 0.0:
            # scikit-learn's class (a ValueError, as the other words of this hook carry theirs); it had none
            _ = schema_hook_refuse(validate, "ValueError: " + who + ": minkowski p must be > 0")
            return
        if pw == 2.0:
            code = 0.0
            power = 2.0
        elif pw == 1.0:
            code = 1.0
            power = 1.0
        elif pw - pw != 0.0:
            code = 2.0
            power = 0.0
        else:
            code = 3.0
            power = pw
    else:
        var found = -1
        for k in range(len(p.spellings)):  # small-loop(the metric spellings of one parameter)
            if p.spellings[k] == name:
                found = k
                break
        if found < 0:
            _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, metric, who))
            return
        code = p.codes[found]
        power = 0.0
    schema_word_put(words, p.index, code)
    schema_word_put(words, p.index + 1, power)


def isomap_radius_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """Isomap radius (module note): None packs word 9 = 0; a number packs 1, its float32 rounding and its str's
    bytes."""
    var value = finals[at].copy()
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, _ISOMAP_RADIUS_GIVEN, 0.0)
        schema_word_put(words, _ISOMAP_RADIUS_GIVEN + 1, 0.0)
        schema_word_put(words, _ISOMAP_RADIUS_TEXT_COUNT, 0.0)
        return
    var x = schema_number_of(value, 0.0)
    var shown = schema_text_str(value)
    if value.kind == SCHEMA_VALUE_TEXT:
        var parsed = schema_parse_float(value.text)
        if not parsed.ok:
            _ = schema_hook_refuse(validate, "ValueError: could not convert string to float: "
                + schema_repr_text(value.text))
            return
        x = parsed.number
    if not (x >= 0.0):
        _ = schema_hook_refuse(validate, "Isomap: radius must be >= 0")
        return
    schema_word_put(words, _ISOMAP_RADIUS_GIVEN, 1.0)
    schema_word_put(words, _ISOMAP_RADIUS_GIVEN + 1, Float64(Float32(x)))
    schema_word_put(words, _ISOMAP_RADIUS_TEXT_COUNT, Float64(shown.byte_length()))
    while len(words) < _ISOMAP_PARAM_COUNT:  # small-loop(the scalar words before the text, once per pack)
        words.append(0.0)
    member_words_append_text(words, shown)


def lda_prior_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """LatentDirichletAllocation doc_topic_prior / topic_word_prior: None -> 1 / n_components (module note)."""
    ref p = e.params[at]
    var value = finals[at].copy()
    if value.kind != SCHEMA_VALUE_NONE:
        schema_word_put(words, p.index, schema_number_of(value, 0.0))
        return
    var n_at = schema_param_index(e, "n_components")
    var n = schema_number_of(finals[n_at], 10.0) if n_at >= 0 and n_at < len(finals) else 10.0
    if n == 0.0:
        _ = schema_hook_refuse(validate, "ZeroDivisionError: float division by zero")
        return
    schema_word_put(words, p.index, 1.0 / n)


def ica_fun_args_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """FastICA `fun_args` (lane P3-M-XDEC, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 2.3 "Also" and P40), read for
    fun='logcosh' only (the param's read_when; otherwise its default None reaches here and packs 1.0): the door's
    `_ica_words` (bindings/member_xdecomp_boundary_door.mojo:430-436): a falsy value is {} (alpha 1.0); a truthy
    value that is not a dict fails `.get` ("AttributeError: '<type>' object has no attribute 'get'"); a dict gives
    its 'alpha' (1.0 when absent; other keys unread), refused outside [1, 2] (NaN included: Python's chained
    compare) in the door's words "alpha must be in [1,2]". The alpha into the pack word (NEW word 5). A NumPy array
    of more than one element has no truth value (NumPy's ValueError). Once per construction or fit stage."""
    ref p = e.params[at]
    ref value = finals[at]
    var alpha = 1.0
    var truthy = False
    if value.kind == SCHEMA_VALUE_DICT:
        # text keys: `keys` with their values in `numbers`; numeric keys (`keys` empty): n keys then n values
        truthy = len(value.keys) > 0 or len(value.numbers) > 0
        for k in range(len(value.keys)):  # small-loop(the keys of one fun_args dict)
            if value.keys[k] == "alpha" and k < len(value.numbers):
                alpha = value.numbers[k]
        if truthy and not (1.0 <= alpha and alpha <= 2.0):
            _ = schema_hook_refuse(validate, "alpha must be in [1,2]")
            return
        schema_word_put(words, p.index, alpha)
        return
    if value.kind == SCHEMA_VALUE_ARRAY and len(value.numbers) > 1:
        _ = schema_hook_refuse(validate, "ValueError: The truth value of an array with more than one element is "
            + "ambiguous. Use a.any() or a.all()")
        return
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        truthy = value.number != 0.0
    elif value.kind == SCHEMA_VALUE_TEXT:
        truthy = value.text.byte_length() > 0
    elif value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        truthy = len(value.numbers) > 0 and (value.kind == SCHEMA_VALUE_NUMBERS or value.numbers[0] != 0.0)
    elif value.kind != SCHEMA_VALUE_NONE:
        truthy = True  # an estimator handle or a list of them: a truthy object without `.get`
    if truthy:
        if value.kind == SCHEMA_VALUE_ARRAY:
            # an AttributeError names a NumPy array by its qualified type, 'numpy.ndarray' (lane AUDIT-P3-M-XDEC: the
            # generic {type} is type(x).__name__, 'ndarray', the TypeError form)
            _ = schema_hook_refuse(validate, "AttributeError: 'numpy.ndarray' object has no attribute 'get'")
            return
        _ = schema_hook_refuse(validate, schema_text_format("AttributeError: '{type}' object has no attribute 'get'",
            value, e.name))
        return
    schema_word_put(words, p.index, alpha)


def lda_batch_size_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """LatentDirichletAllocation `batch_size` (lane AUDIT-P3-M-XDEC, 2026-12-06): read where the Python door reads
    it, `_batch_size` (bindings/lda_native_door.mojo:130-137: an int, not a bool, >= 1, else "batch_size must be a
    positive integer"), at an ONLINE fit and at every partial_fit (bindings/member_xdecomp_boundary_door.mojo
    `_lda_words` :3792), never at a batch fit. Under learning_method='online' the fit refuses here (its stage); under
    'batch' nothing is refused (a batch fit does not read it) and a value the door would refuse packs 0, which the
    member's partial_fit refuses in the door's words (core/xdecomp_member.mojo `_lda_own_partial`). A positive int
    packs itself into word 5. Was (lane P3-M-XDEC) a range_when with kind texts that refused a bool / float / str at
    a batch fit, which Python accepts. Once per construction or fit stage."""
    ref p = e.params[at]
    ref value = finals[at]
    var positive = value.kind == SCHEMA_VALUE_INT and value.integer >= 1
    if positive:
        schema_word_put(words, p.index, value.number)
        return
    var method_at = schema_param_index(e, "learning_method")
    var online = (method_at >= 0 and method_at < len(finals) and finals[method_at].kind == SCHEMA_VALUE_TEXT
                  and finals[method_at].text == "online")
    if online:
        _ = schema_hook_refuse(validate, "batch_size must be a positive integer")
        return
    schema_word_put(words, p.index, 0.0)
