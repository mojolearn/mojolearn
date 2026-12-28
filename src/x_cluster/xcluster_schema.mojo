# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE XCLUSTER SCHEMA'S PARAMETER HOOK (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16, FILE
FIX "code_of_minkowski"): OPTICS `metric` (pack word 9) with the power word 10, as the door's `OPTICS._metric_code`
(cluster/cluster_fit_door_run.mojo `optics_minkowski_metric`, the same body): a named metric packs its spelling's
code; 'minkowski' packs the code and power of its p (a 'p' in `metric_params` wins over the `p` parameter; p None is
2): p 2 the squared-distance euclidean route (-1, 2), 1 manhattan (1, 1), +inf chebyshev (2, inf), else (3, p).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). The `p` parameter's own range (p >= 1) is checked at its place (read_when minkowski).
Python-free; once per fit stage. Serial by nature.

THE ARRAY PARAMETERS AS DATA WORDS (lane M-XCL, pass 3; C_LIBRARY_PASS3_SPEC.md 2.4 / 2.5): MiniBatchKMeans `init`,
MeanShift `seeds`, AffinityPropagation `preference`, BayesianGaussianMixture `mean_prior`, `covariance_prior` and
`warm_start`. Each hook packs its value into the x_cluster member's NEW DATA WORDS (x_cluster/xcluster_member.mojo
module note: kind 0 [11] rows, [12] cols, [13..] the float32 words two per word; kind 2 [6], [7], [8..]; kind 4 [5]
mode, [6] scalar, [8] count, [9..]; kind 5 the 14 head words [13 .. 26], then the mean prior, the covariance prior),
exactly as the Python boundary door packs them for every member caller (bindings/member_xcluster_boundary_door.mojo
`_data_words`, `_affinity_admit`, `_bgmm_data`). The member then refuses them at fit in the door's words and order
(the NaN / infinity, then the shape against X: `_minibatch_fit`, `_meanshift_fit`, `_affinity_fit`, `_bgmm_fit`), the
ONE body the Python member callers run. This replaces the aux lending of spec 2.5 for these four estimators: the
member's MEMBER_SEEDS_LENT form trusts the caller to have refused a NaN and a wrong width already, which the C lending
does not (core/member_host_door.mojo `_aux_lend`), so their "aux_lent" stays false and no aux pack is left in
core/schema/xcluster.json. The hooks refuse here only what the door's ADMISSION refuses before any data (a rank other
than 2-D for the matrices, an empty array, a covariance prior of the wrong kind for its covariance_type), with the
admission's words (bindings/admitted_family_door.mojo:167-176, :134-142). Once per construction (the staged pack) and
once per fit stage check; the copy of the array into float32 data words is once per construction.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT,
    SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_number_of, schema_hook_refuse, schema_text_format, schema_parse_float,
)
from core.cluster_member_words import member_words_append_f32, member_words_append_text, member_words_byte_slots
from std.math import isinf
from cluster.cluster_fit_door_run import optics_minkowski_metric
from neighbors.metric_params_schema import metric_params_words, pairwise_params_words
from neighbors.pairwise_ask import PAIRWISE_METRIC_BASE
from neighbors.metric_space import MSPACE_TAIL, MSPACE_TAIL_VALUES

#: x_cluster/xcluster_member.mojo `_OPTICS_WORDS`: metric_params' tail follows them
comptime _OPTICS_WORDS = 14

# the admission's hint for a rank below 2 (bindings/admitted_input_run.mojo:81 RESHAPE_HINT, after ". ")
comptime _RESHAPE_HINT = ". Reshape your data either using array.reshape(-1, 1) if your data has a single feature or array.reshape(1, -1) if it contains a single sample."
# the x_cluster member's data-word layouts (x_cluster/xcluster_member.mojo `_MB_DATA`, `_MS_DATA`, `_AP_DATA`,
# `_BG_DATA` and the kind-5 head words 13 .. 26)
comptime _MB_ROWS_WORD = 11
comptime _MS_ROWS_WORD = 6
comptime _AP_COUNT_WORD = 8
comptime _BG_HEAD = 13
comptime _BG_DATA = 27


def optics_metric_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """OPTICS metric (module note)."""
    ref p = e.params[at]
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[value.kind], value, e.name))
        return
    var found = -1
    for k in range(len(p.spellings)):  # small-loop(the metric spellings of one parameter)
        if p.spellings[k] == value.text:
            found = k
            break
    if found < 0:
        _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, value, e.name))
        return
    if p.codes[found] >= Float64(PAIRWISE_METRIC_BASE):
        # lane w1050: a metric of pairwise_distances the fit has no kernel of its own for: its keywords, their tail at the
        # same words. seuclidean's V and mahalanobis' VI must be given (scikit-learn's OPTICS asks the distances of one row
        # at a time, from which none can be taken)
        var given = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        var given_at = schema_param_index(e, "metric_params")
        if given_at >= 0 and given_at < len(finals):
            given = finals[given_at].copy()
        try:
            _ = pairwise_params_words(Int(p.codes[found]) - PAIRWISE_METRIC_BASE, value.text, given, 0.0, False, words,
                                      _OPTICS_WORDS)
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        schema_word_put(words, p.index, p.codes[found])
        return
    # metric_params (lane w849): scikit-learn's DistanceMetric keywords by the neighbours' one reader ('p' and 'w' of
    # 'minkowski'; every other key was ignored), its tail at words [14 ..]. A precomputed distance has none and
    # scikit-learn passes them nowhere
    var tail = List[Float64]()
    var params_at = schema_param_index(e, "metric_params")
    if params_at >= 0 and params_at < len(finals) and value.text != "precomputed":
        ref given = finals[params_at]
        if len(given.keys) == 1 and given.keys[0] == "p" and len(given.numbers) == 1 and isinf(given.numbers[0]):
            # p = infinity, which scikit-learn resolves to 'chebyshev' and the reader refuses for a kernel's power
            schema_word_put(tail, MSPACE_TAIL + 2, given.numbers[0])
        else:
            try:
                metric_params_words(e.name, True, value.text, given, tail, False)
            except error:
                _ = schema_hook_refuse(validate, String(error))
                return
    if value.text != "minkowski":
        schema_word_put(words, p.index, p.codes[found])
        return
    var power = 2.0
    var p_at = schema_param_index(e, "p")
    if p_at >= 0 and p_at < len(finals) and finals[p_at].kind != SCHEMA_VALUE_NONE:
        power = schema_number_of(finals[p_at], 2.0)
    if len(tail) >= MSPACE_TAIL_VALUES and tail[MSPACE_TAIL + 2] != 0.0:
        power = tail[MSPACE_TAIL + 2]
    var metric = optics_minkowski_metric(power)
    schema_word_put(words, p.index, Float64(metric.code))
    schema_word_put(words, p.index + 1, metric.power)
    if len(tail) >= MSPACE_TAIL_VALUES and tail[MSPACE_TAIL] != 0.0:
        if isinf(power):
            _ = schema_hook_refuse(validate, String("TypeError: metric 'chebyshev' got an unexpected keyword argument "
                + "'w' in metric_params"))
            return
        for k in range(MSPACE_TAIL, len(tail)):  # small-loop(the metric's own values)
            schema_word_put(words, _OPTICS_WORDS + k - MSPACE_TAIL, tail[k])


# ---- the array parameters as the member's data words (lane M-XCL, pass 3; module note)


def _rank(value: SchemaValue) -> Int:
    """The rank Python's admission sees: 2 a matrix (an ARRAY with columns), 1 a vector or a tuple of numbers, 0 a
    number; -1 any other kind (None, a str, a dict, an estimator)."""
    if value.kind == SCHEMA_VALUE_ARRAY:
        return 2 if value.cols > 0 else 1
    if value.kind == SCHEMA_VALUE_NUMBERS:
        return 1
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        return 0
    return -1


def _shape_text(value: SchemaValue) -> String:
    """Python's repr of the value's shape tuple: (), (m,) or (r, c)."""
    var rank = _rank(value)
    var count = len(value.numbers)
    if rank == 2:
        return "(" + String(count // value.cols) + ", " + String(value.cols) + ")"
    if rank == 1:
        return "(" + String(count) + ",)"
    return "()"


def _forms_text(e: SchemaEstimator, name: String, value: SchemaValue) -> String:
    """The reader's words for a value of a kind no form takes (core/member_schema.mojo `_union`'s fallback)."""
    return schema_text_format("TypeError: {estimator}: " + name + "={repr} is not one of the accepted forms", value,
                              e.name)


def _empty_text(name: String, value: SchemaValue) -> String:
    """The admission's refusal of an array with no elements (bindings/admitted_family_door.mojo:134-142
    `admit_family_refuse_empty`): 'feature(s)' only for a 2-D shape with rows."""
    var text = _shape_text(value)
    var what = String("sample(s)")
    if _rank(value) == 2 and len(value.numbers) // value.cols != 0:
        what = "feature(s)"
    return ("mojolearn: " + name + " is empty, shape " + text + ": Found array with 0 " + what + " (shape=" + text
        + ") while a minimum of 1 is required.")


def _matrix_refused(e: SchemaEstimator, value: SchemaValue, validate: Bool, name: String) raises -> Bool:
    """`admit_family(value, 2, name)`'s refusals before any data (bindings/admitted_family_door.mojo:167-176): a
    kind that is no array, a rank other than 2 (with the reshape hint below 2), then an empty array. True when
    refused (packing: nothing is packed for it)."""
    var rank = _rank(value)
    if rank < 0:
        return schema_hook_refuse(validate, _forms_text(e, name, value))
    if rank != 2:
        return schema_hook_refuse(validate, "mojolearn: " + name + " must be 2-D, got " + String(rank) + "-D shape "
            + _shape_text(value) + _RESHAPE_HINT)
    if len(value.numbers) == 0:
        return schema_hook_refuse(validate, _empty_text(name, value))
    return False


def _append_f32(mut words: List[Float64], value: SchemaValue):
    """The value's elements rounded to float32 (Python's admission cast), packed two per word after `words` (the
    door's `member_words_append_f32` of its admitted array). A number is one element. Once per pack."""
    var count = len(value.numbers)
    var halves = List[Float32](capacity=max(count, 1))
    if _rank(value) == 0:
        halves.append(Float32(value.number))
        count = 1
    else:
        for k in range(count):  # small-loop(the elements of one parameter array, once per pack)
            halves.append(Float32(value.numbers[k]))
    member_words_append_f32(words, Int(halves.unsafe_ptr()), count)
    _ = len(halves)  # read through the address above: named again past the copy


def _put_matrix(e: SchemaEstimator, value: SchemaValue, mut words: List[Float64], rows_word: Int) raises:
    """A 2-D array as the member's data words: [rows_word] rows, [rows_word + 1] cols, then its float32 words (the
    door's `_data_words`). The NEW words end at rows_word exactly (the estimator's "words"); any other length is a
    layout error of this file, refused in words, never a shifted read."""
    var count = len(value.numbers)
    var cols = value.cols
    schema_word_put(words, rows_word, Float64(count // cols))
    schema_word_put(words, rows_word + 1, Float64(cols))
    if len(words) != rows_word + 2:
        raise Error("RuntimeError: mojolearn core: " + e.name + "'s data words start at word " + String(rows_word + 2)
            + ", the packed words hold " + String(len(words)))
    _append_f32(words, value)


def minibatch_init_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """MiniBatchKMeans `init` (pack word 2): 'k-means++' 0, 'random' 1, another str the door's enum words; an array
    of starting centers word 2 = 0 and the data words [11] rows, [12] cols, [13..] (bindings/member_xcluster_boundary_
    door.mojo `_minibatch_admit`: the member then refuses a NaN, then the shape against n_clusters and X, at fit)."""
    ref p = e.params[at]
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind == SCHEMA_VALUE_TEXT:
        if value.text == "k-means++":
            schema_word_put(words, p.index, 0.0)
        elif value.text == "random":
            schema_word_put(words, p.index, 1.0)
        else:
            _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, value, e.name))
        return
    if _matrix_refused(e, value, validate, "init"):
        return
    schema_word_put(words, p.index, 0.0)
    _put_matrix(e, value, words, _MB_ROWS_WORD)


def meanshift_seeds_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """MeanShift `seeds`: None packs nothing; an array the data words [6] rows, [7] cols, [8..] (bindings/
    member_xcluster_boundary_door.mojo `_meanshift_admit`: the member refuses a NaN, then a width other than X's,
    at fit, in `meanshift_fit_stage`'s words)."""
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if _matrix_refused(e, value, validate, "seeds"):
        return
    _put_matrix(e, value, words, _MS_ROWS_WORD)


def affinity_preference_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                             validate: Bool) raises:
    """AffinityPropagation `preference`: None mode 0 (word 5), a number (an int, a float or a bool: the door's
    isinstance(int, float)) mode 1 with the value in word 6, an array or a sequence of numbers mode 2 with its
    element count in word 8 and its float32 words from word 9 (bindings/member_xcluster_boundary_door.mojo
    `_affinity_admit`; the member refuses a count other than the rows at fit: `affinity_preference_rows`)."""
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, 5, 0.0)
        schema_word_put(words, 6, 0.0)
        return
    var rank = _rank(value)
    if rank == 0:
        schema_word_put(words, 5, 1.0)
        schema_word_put(words, 6, value.number)
        return
    if rank < 0:
        _ = schema_hook_refuse(validate, _forms_text(e, "preference", value))
        return
    # lane w3-core (Python test_preference_missing_or_nonfinite_refused_before_length[nan]): a NaN or infinite
    # preference is refused here, before the member's per-sample count check at fit (it was refused in the count's
    # words when the count also differed). One pass over the parameter's values, once per construction check
    for i in range(len(value.numbers)):  # small-loop(the preference values: a parameter, once per check)
        var p = value.numbers[i]
        if not (p == p and p - p == 0.0):
            _ = schema_hook_refuse(validate, String("ValueError: AffinityPropagation: preference must be finite "
                + "(NaN or infinity found)"))
            return
    schema_word_put(words, 5, 2.0)
    schema_word_put(words, 6, 0.0)
    schema_word_put(words, _AP_COUNT_WORD, Float64(len(value.numbers)))
    if len(words) != _AP_COUNT_WORD + 1:
        raise Error("RuntimeError: mojolearn core: AffinityPropagation's preference words start at word "
            + String(_AP_COUNT_WORD + 1) + ", the packed words hold " + String(len(words)))
    _append_f32(words, value)


def _bgmm_head(mut words: List[Float64]):
    """The kind-5 head words [13 .. 26] the door writes when any data word is present (bindings/member_xcluster_
    boundary_door.mojo `_bgmm_data` :537-538): no mean prior (-1), no covariance prior, no held warm state, not
    plain, no starts, precisions finite. Written once; a later hook writes its own words over it."""
    if len(words) >= _BG_DATA:
        return
    var head: List[Float64] = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, -1.0, 1.0]
    for k in range(len(head)):  # small-loop(the fourteen head words)
        schema_word_put(words, _BG_HEAD + k, head[k])


def bgmm_mean_prior_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """BayesianGaussianMixture `mean_prior`: None packs nothing; any array or number (the door's `_any_f32`: any
    rank, not empty) its element count in word 13 and its float32 words first after the head (the member refuses a
    size other than X's width at fit: `mixture_mean_prior_size`)."""
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    var rank = _rank(value)
    if rank < 0:
        _ = schema_hook_refuse(validate, _forms_text(e, "mean_prior", value))
        return
    var count = 1 if rank == 0 else len(value.numbers)
    if count == 0:
        _ = schema_hook_refuse(validate, _empty_text("mean_prior", value))
        return
    _bgmm_head(words)
    if len(words) != _BG_DATA:
        raise Error("RuntimeError: mojolearn core: BayesianGaussianMixture's mean prior words start at word "
            + String(_BG_DATA) + ", the packed words hold " + String(len(words)))
    schema_word_put(words, _BG_HEAD, Float64(count))
    _append_f32(words, value)


def bgmm_covariance_prior_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                               validate: Bool) raises:
    """BayesianGaussianMixture `covariance_prior` by covariance_type, the door's admissions (`_bgmm_data`): 'full' /
    'tied' a finite 2-D array (`_x_finite`: mode 1, rows x cols), 'diag' any array or number (`_any_f32`: mode 2, its
    size x 1), 'spherical' a float (`read_float_like`: mode 3, 1 x 1); its float32 words after the mean prior's
    (words 14 .. 16; the member refuses its shape against X at fit). An unknown covariance_type packs nothing (that
    parameter's own check refuses it first, at its earlier stage)."""
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    var ct_at = schema_param_index(e, "covariance_type")
    if ct_at < 0 or ct_at >= len(finals) or finals[ct_at].kind != SCHEMA_VALUE_TEXT:
        return
    ref ct_text = finals[ct_at].text
    var ct = -1
    if ct_text == "full":
        ct = 0
    elif ct_text == "tied":
        ct = 1
    elif ct_text == "diag":
        ct = 2
    elif ct_text == "spherical":
        ct = 3
    if ct < 0:
        return
    var mode = 0
    var rows = 0
    var cols = 0
    var spherical = 0.0  # 'spherical': float(value), packed as its one float32 (the other types pack `value` itself)
    if ct == 0 or ct == 1:
        if _matrix_refused(e, value, validate, "covariance_prior"):
            return
        for k in range(len(value.numbers)):  # small-loop(the elements of one prior, once per pack)
            var x = Float32(value.numbers[k])
            if x != x or x == Float32.MAX * Float32(2) or x == -Float32.MAX * Float32(2):
                _ = schema_hook_refuse(validate, "mojolearn: covariance_prior contains NaN or infinity")
                return
        mode = 1
        rows = len(value.numbers) // value.cols
        cols = value.cols
    elif ct == 2:
        var rank = _rank(value)
        if rank < 0:
            _ = schema_hook_refuse(validate, _forms_text(e, "covariance_prior", value))
            return
        var count = 1 if rank == 0 else len(value.numbers)
        if count == 0:
            _ = schema_hook_refuse(validate, _empty_text("covariance_prior", value))
            return
        mode = 2
        rows = count
        cols = 1
    else:
        # float(value): a number, a numeric str, or an array of one element (NumPy's float() of a size-1 array)
        var x = 0.0
        var rank = _rank(value)
        if rank == 0:
            x = value.number
        elif value.kind == SCHEMA_VALUE_TEXT:
            var parsed = schema_parse_float(value.text)
            if not parsed.ok:
                _ = schema_hook_refuse(validate, schema_text_format(
                    "ValueError: could not convert string to float: {repr}", value, e.name))
                return
            x = parsed.number
        elif rank > 0 and len(value.numbers) == 1:
            x = value.numbers[0]
        elif rank > 0:
            _ = schema_hook_refuse(validate, "TypeError: only length-1 arrays can be converted to Python scalars")
            return
        else:
            _ = schema_hook_refuse(validate, schema_text_format(
                "TypeError: float() argument must be a string or a real number, not '{type}'", value, e.name))
            return
        mode = 3
        rows = 1
        cols = 1
        spherical = x
    _bgmm_head(words)
    schema_word_put(words, _BG_HEAD + 1, Float64(mode))
    schema_word_put(words, _BG_HEAD + 2, Float64(rows))
    schema_word_put(words, _BG_HEAD + 3, Float64(cols))
    if mode == 3:
        # the door's `spherical.append(Float32(read_float_like(...)))` (bindings/member_xcluster_boundary_door.mojo:515)
        var one: List[Float32] = [Float32(spherical)]
        member_words_append_f32(words, Int(one.unsafe_ptr()), 1)
        _ = len(one)  # read through the address above
    else:
        _append_f32(words, value)  # the value read in place (audit M-XCL: it was copied whole per pack)


def bgmm_warm_start_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """BayesianGaussianMixture `warm_start` (the door's `read_bool`): truthy writes the head and word 17 = 2, THE
    STATE'S OWN WARM START (x_cluster/xcluster_member.mojo `_bgmm_fit`: a refit of the same state resumes from its
    previous fit when X has that fit's width, with that fit's lower_bound_, as the door resumes from the model's
    `_warm`); falsy packs nothing (the door's head words when no prior is given either: none)."""
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    var truthy = False
    if value.kind == SCHEMA_VALUE_BOOL or value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT:
        truthy = value.number != 0.0
    elif value.kind == SCHEMA_VALUE_TEXT:
        truthy = value.text.byte_length() > 0
    elif value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        truthy = len(value.numbers) > 0
    elif value.kind == SCHEMA_VALUE_DICT:
        truthy = len(value.keys) > 0
    if not truthy:
        return
    _bgmm_head(words)
    schema_word_put(words, _BG_HEAD + 4, 2.0)


# ---- Harmony (x_cluster kind 6): reference_values, numbers or one TEXT label (audit M-XCL)


comptime _HM_REF_MODE_WORD = 17
comptime _HM_WORDS = 20


def harmony_reference_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """Harmony `reference_values` (the door reads it once per fit: bindings/harmony_native_door.mojo:100-106, a
    label is one value, a list / tuple / array several), into the member's words (x_cluster/xcluster_member.mojo
    `_harmony_fit`): None word 17 = -1; one number (an int, a float, a bool) word 17 = 0 and the value in word 18; a
    list of numbers word 17 = 1, its count in word 19 and its float64 values first in the tail (word 20 on: the union's
    old count_tail form, unchanged); ONE TEXT label (audit M-XCL; was refused: W1b's text labels are the core's) word
    17 = 2, its UTF-8 byte count in word 18, its bytes packed eight per word first in the tail and their word count in
    word 19 (so theta's and lamb's tails follow it, as `_harmony_tail` reads them). The member matches a TEXT
    reference against the TEXT classes of each covariate, a number against numeric classes (the door's py_contains).
    A list of TEXT labels has no C value form yet (SHARED NEED: a texts value kind); any other kind is refused in the
    reader's words. Once per pack and per fit stage check; no loop over data."""
    ref value = finals[at]
    if value.kind == SCHEMA_VALUE_NONE:
        schema_word_put(words, _HM_REF_MODE_WORD, -1.0)
        return
    var rank = _rank(value)
    if rank == 0:
        schema_word_put(words, _HM_REF_MODE_WORD, 0.0)
        schema_word_put(words, _HM_REF_MODE_WORD + 1, value.number)
        return
    if value.kind != SCHEMA_VALUE_TEXT and rank < 0:
        _ = schema_hook_refuse(validate, _forms_text(e, "reference_values", value))
        return
    if len(words) != _HM_WORDS:
        raise Error("RuntimeError: mojolearn core: Harmony's reference_values tail starts at word " + String(_HM_WORDS)
            + ", the packed words hold " + String(len(words)))
    if value.kind == SCHEMA_VALUE_TEXT:
        var count = value.text.byte_length()
        schema_word_put(words, _HM_REF_MODE_WORD, 2.0)
        schema_word_put(words, _HM_REF_MODE_WORD + 1, Float64(count))
        schema_word_put(words, _HM_REF_MODE_WORD + 2, Float64(member_words_byte_slots(count)))
        member_words_append_text(words, value.text)
        return
    var count = len(value.numbers)
    schema_word_put(words, _HM_REF_MODE_WORD, 1.0)
    schema_word_put(words, _HM_REF_MODE_WORD + 2, Float64(count))
    for k in range(count):  # small-loop(the reference values given, once per pack)
        words.append(value.numbers[k])


# ---- SelfOrganizingMap / FlowSOM (x_cluster kinds 7 / 8; lane M-XCL): the given codes and the importance weights


comptime _SOM_CODES_WORD = 24
comptime _SOM_IMPORTANCE_WORD = 26
comptime _SOM_DATA = 27


def som_codes_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """`codes` (R FlowSOM's initial codes): None packs nothing (words 24 / 25 stay 0); a 2-D array (the door's
    `admit_f32(codes, 2, "codes")`) its rows and columns in words 24 / 25 and its float32 words first after the 27
    words (bindings/flowsom_native_door.mojo:203-213; the member refuses it with init other than False and a shape
    other than (xdim * ydim, n_features) at fit, in the door's order)."""
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if _matrix_refused(e, value, validate, "codes"):
        return
    schema_word_put(words, _SOM_CODES_WORD, Float64(len(value.numbers) // value.cols))
    schema_word_put(words, _SOM_CODES_WORD + 1, Float64(value.cols))
    if len(words) != _SOM_DATA:
        raise Error("RuntimeError: mojolearn core: " + e.name + "'s codes words start at word " + String(_SOM_DATA)
            + ", the packed words hold " + String(len(words)))
    _append_f32(words, value)


def som_importance_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """`importance` (one positive weight per feature): None packs nothing (word 26 stays the fixed -1); a vector
    (the door's `admit_f32(importance, 1, "importance")`: 1-D, not empty) its count in word 26 and its float32 words
    after the codes' (the member refuses a count other than X's width or a weight that is not positive and finite
    at fit, bindings/flowsom_native_door.mojo:219-231)."""
    ref value = finals[at]  # read in place (audit M-XCL: an array value was copied per fit stage check)
    if value.kind == SCHEMA_VALUE_NONE:
        return
    var rank = _rank(value)
    if rank < 0:
        _ = schema_hook_refuse(validate, _forms_text(e, "importance", value))
        return
    if rank != 1:
        _ = schema_hook_refuse(validate, "mojolearn: importance must be 1-D, got " + String(rank) + "-D shape "
            + _shape_text(value))
        return
    if len(value.numbers) == 0:
        _ = schema_hook_refuse(validate, _empty_text("importance", value))
        return
    if len(words) < _SOM_DATA:
        raise Error("RuntimeError: mojolearn core: " + e.name + "'s importance words follow word " + String(_SOM_DATA)
            + ", the packed words hold " + String(len(words)))
    schema_word_put(words, _SOM_IMPORTANCE_WORD, Float64(len(value.numbers)))
    _append_f32(words, value)
