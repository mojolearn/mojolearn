# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE XDECOMP SCHEMA'S PARAMETER HOOKS (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16 and the
FILE FIX rows "manifold_metric", "radius_words", "none_reciprocal_of"): a door's computation kept in one core function
each, called by core/member_schema_table.mojo `schema_hook` at the parameter's value stage with the hook signature
`(e, at, finals, mut words, validate)` (`validate` False: pack only, never raise).

  manifold_metric_hook  Isomap / MDS / ClassicalMDS `metric` (+ the sibling `p` and `metric_params`): the door's
                        `_metric_spec` / `_mani_metric` (bindings/mani_decomp_native_door.mojo:125-168): 'precomputed'
                        (-2; Isomap 15) reads no keyword; MDS and ClassicalMDS name 'euclidean' -1; 'euclidean' / 'l2'
                        -> (0, 2); 'minkowski' p (metric_params' 'p' wins over the `p` parameter): p > 0, 2 -> (0, 2),
                        1 -> (1, 1), +inf -> (2, 0), else (3, p); a named metric -> (its code, 0), 16 and above for the
                        metrics pairwise_distances' own run computes (core/pairwise_ask.mojo). The code into the pack
                        word, the power into the next word, the values of metric_params ('w', 'V', 'VI') after the
                        class's own words.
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
from core.cluster_member_words import member_words_append_text, member_words_byte_slots
from core.pairwise_ask import PAIRWISE_METRIC_BASE
from neighbors.impl.distance.detail.distance_cells import (
    PD_CHEBYSHEV, PD_CITYBLOCK, PD_COSINE, PD_EUCLIDEAN, PD_MINKOWSKI,
)
from neighbors.metric_params_schema import pairwise_params_words

#: core/xdecomp_member.mojo's Isomap words: 9 radius given, 10 radius, 11 its text's byte count, 12
#: neighbors_algorithm (lane w749b), 13 the bytes
comptime _ISOMAP_RADIUS_GIVEN = 9
comptime _ISOMAP_RADIUS_TEXT_COUNT = 11
comptime _ISOMAP_PARAM_COUNT = 13


#: the kit's kind of minkowski (x_decomp/cells.mojo XD_DIST_MINKOWSKI)
comptime _XD_MINKOWSKI = 3.0


def _pd_code(code: Float64) -> Int:
    """The PD_* code of a manifold metric word: the kit's own kinds (x_decomp/cells.mojo XD_DIST_*: 0 and -1 the euclidean
    distance, 1 manhattan, 2 chebyshev, 3 minkowski, 4 cosine), or PAIRWISE_METRIC_BASE + the code."""
    if code >= Float64(PAIRWISE_METRIC_BASE):
        return Int(code) - PAIRWISE_METRIC_BASE
    if code == 1.0:
        return PD_CITYBLOCK
    if code == 2.0:
        return PD_CHEBYSHEV
    if code == 3.0:
        return PD_MINKOWSKI
    if code == 4.0:
        return PD_COSINE
    return PD_EUCLIDEAN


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
    var code = _XD_MINKOWSKI
    if name != "minkowski":
        var found = -1
        for k in range(len(p.spellings)):  # small-loop(the metric spellings of one parameter)
            if p.spellings[k] == name:
                found = k
                break
        if found < 0:
            _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, metric, who))
            return
        code = p.codes[found]
    var power = 0.0
    if name == "precomputed":  # (its keywords go nowhere, as in the reference)
        schema_word_put(words, p.index, code)
        schema_word_put(words, p.index + 1, power)
        return
    # p: the `p` parameter (Isomap) or 2 (MDS, ClassicalMDS), then metric_params' 'p' wins
    var pw = 2.0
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
    var given = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var params_at = schema_param_index(e, "metric_params")
    if params_at >= 0 and params_at < len(finals):
        given = finals[params_at].copy()
    # lane w1050: pairwise_distances' keywords by their one reader. MDS and ClassicalMDS hand it the whole X, so a V or a VI
    # left out is X's own; Isomap searches neighbours by the metric and needs them (a ball tree, which 'auto' may take,
    # reads mahalanobis' covariance 'V' too: audit w1050a)
    var tail = List[Float64]()
    var covariance = False
    if who == "Isomap":
        var search_at = schema_param_index(e, "neighbors_algorithm")
        covariance = search_at < 0 or search_at >= len(finals) or finals[search_at].text != "brute"
    try:
        power = pairwise_params_words(_pd_code(code), name, given, pw, who != "Isomap", tail, 0, covariance)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    if len(tail) > 0:
        # a keyword with values: the distances are pairwise_distances' run, whatever the name
        code = Float64(PAIRWISE_METRIC_BASE + _pd_code(code))
        if name != "minkowski":
            power = 0.0
    elif name == "minkowski":
        if power == 2.0:
            code = 0.0
        elif power == 1.0:
            code = 1.0
        elif power - power != 0.0:
            code = 2.0
            power = 0.0
    else:
        power = 2.0 if code == 0.0 or code == -1.0 else 0.0
    schema_word_put(words, p.index, code)
    schema_word_put(words, p.index + 1, power)
    if len(tail) > 0:
        # after the class's own words: MDS' fifteen, ClassicalMDS' seven, Isomap's thirteen and its radius text, whose words
        # are counted from the radius itself, never from a word its hook may not have written yet (audit w1050a)
        var first = 15 if who == "MDS" else 7
        if who == "Isomap":
            first = _ISOMAP_PARAM_COUNT + _isomap_radius_slots(e, finals)
        for k in range(len(tail)):  # small-loop(the metric's own values)
            schema_word_put(words, first + k, tail[k])


def _isomap_radius_slots(e: SchemaEstimator, finals: List[SchemaValue]) -> Int:
    """The words the text of Isomap's radius takes (`isomap_radius_hook`): none for None. The two hooks that write past the
    thirteen words each place their own by this count, so the order the schema lists `radius` and `metric` in is free."""
    var at = schema_param_index(e, "radius")
    if at < 0 or at >= len(finals) or finals[at].kind == SCHEMA_VALUE_NONE:
        return 0
    return member_words_byte_slots(schema_text_str(finals[at]).byte_length())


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
    var text = List[Float64]()
    member_words_append_text(text, shown)
    for k in range(len(text)):  # small-loop(the text's words, at their place: `_isomap_radius_slots`)
        schema_word_put(words, _ISOMAP_PARAM_COUNT + k, text[k])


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
