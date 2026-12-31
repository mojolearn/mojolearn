# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MANIFOLD SCHEMA'S PARAMETER HOOKS (pass 3, lane M-MANI, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16): a
door's computation kept in one core function each, called by core/member_schema_table.mojo `schema_hook` at the
parameter's value stage with the hook signature `(e, at, finals, mut words, validate)` (`validate` False: pack only,
never raise).

  umap_metric_kwds_hook  UMAP `metric_kwds` (core/schema/manifold.json): the Python door's reading
                         (bindings/umap_parameters_native_door.mojo :200-221 `umap_extras_fields`, run by the compiled
                         constructor and set_params, so at construction): None packs p = 2.0; a dict's keys must be
                         strings ("TypeError: UMAP metric_kwds requires exact string keys"); with metric='minkowski'
                         its 'p' (default 2.0) must be a finite float32 value ("ValueError: UMAP metric_kwds['p'] must
                         be a finite float32 value", `umap_scalar`), rounded to float32 as `umap_scalar` answers it,
                         and positive ("ValueError: UMAP minkowski p must
                         be positive"); every other key (every key for another metric) is refused naming the sorted
                         keys and the metric ("ValueError: UMAP metric_kwds [...] are not used by metric=..."). The
                         p, as the door's float64 `extras[1]`, into the pack word (NEW word 13, the member's metric
                         argument, core/manifold_member.mojo). seuclidean's 'sigma' and mahalanobis' 'vinv' (lane w1289d)
                         go behind the output metric's values in the tail, their count first. The kind phase refused a value that is not a dict or
                         None in the door's words before the hook.

  umap_output_metric_kwds_hook  UMAP `output_metric_kwds`, and with it what the named `output_metric` needs of the
                         other settings (umap/output_metric_words.mojo): the number of components, minkowski's and
                         wminkowski's 'p' (2), symmetric_kl's 'z' (1e-11), and the array of seuclidean ('sigma'),
                         wminkowski ('w') and mahalanobis ('vinv'), which an embedding of two components may leave out
                         (ones, the identity: umap-learn's placeholders) and any other must give, in its words. The
                         scalar into the pack word (NEW word 68), the values into the tail (words 73 on), all rounded
                         to float32. Run on the default too (the schema's "hook_default").
  umap_target_metric_kwds_hook  UMAP `target_metric_kwds`: minkowski's 'p' (2) into the pack word (NEW word 69); every
                         other key refused.
  umap_precomputed_knn_hook  UMAP `precomputed_knn`: (indices, distances), the last part of the tail.
  tsne_metric_hook       TSNE `metric` with its `metric_params`: any metric of pairwise_distances, or 'precomputed'.
  THE FORMS of both dicts are `metric_params`' (neighbors/metric_params_schema.mojo): a number, a list, a list of rows,
                         or a flat dict that names each element ('sigma.0', 'vinv.0.1').

A dict value of the C library is MOJOLEARN_VALUE_DICT (ABI 8): text keys in `keys` with their numbers in `numbers`;
numeric keys leave `keys` empty (n keys then n values in `numbers`), which is Python's non-str key. Python-free;
once per construction (and set_params). Serial by nature: a handful of keys.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_hook_refuse, schema_repr_text, schema_number_of, schema_text_format,
)
from core.pairwise_ask import PAIRWISE_METRIC_BASE
from neighbors.impl.distance.detail.distance_cells import PD_CITYBLOCK, PD_EUCLIDEAN, PD_MINKOWSKI, PD_PRECOMPUTED
from neighbors.metric_params_schema import _Entry, _TREE, _dotted, _tree  # the one reader of a metric's keywords
from neighbors.metric_params_schema import _TREE_LIST, _TREE_TUPLE, _node, _number
from neighbors.metric_params_schema import pairwise_params_words
from umap.output_metric_words import (
    OM_DEFAULT_P, OM_DEFAULT_Z, OM_MAHALANOBIS, OM_SEUCLIDEAN, OM_WMINKOWSKI, om_code, om_components_refusal,
    om_keyword, om_scalar_keyword, om_values_count,
)
from umap.pair_metrics import UM_MAHALANOBIS, UM_SEUCLIDEAN, um_keyword

#: umap/manifold_member.mojo MF_OUTPUT_COUNT_WORD and MF_OUTPUT_VALUES_WORD (restated: the member imports its kernels'
#: words, this file is the schema's)
comptime _OUTPUT_COUNT_WORD = 73
comptime _OUTPUT_VALUES_WORD = 74

#: float32's largest finite value (the door's UMAP_F32_MAX: `umap_scalar`'s bound)
comptime _F32_MAX = 3.4028234663852886e38


def _sorted(var names: List[String]) -> List[String]:
    """`sorted(names)` (a handful of metric_kwds keys, in a refusal text)."""
    for i in range(1, len(names)):  # small-loop(the unused metric_kwds keys of one refusal)
        var k = i
        while k > 0 and names[k] < names[k - 1]:
            var held = names[k].copy()
            names[k] = names[k - 1].copy()
            names[k - 1] = held^
            k -= 1
    return names^


def umap_metric_kwds_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """UMAP metric_kwds (module note)."""
    ref p = e.params[at]
    var power = 2.0
    ref given = finals[at]  # read in place (care-classical: was a SchemaValue copy per construction)
    var named = schema_param_index(e, "metric")
    if named >= 0 and named < len(finals) and finals[named].kind == SCHEMA_VALUE_TEXT:
        var pair = _array_metric(finals[named].text)
        if pair >= 0 or given.kind == _TREE:
            schema_word_put(words, p.index, power)
            var values = List[Float64]()
            var refusal = _metric_numbers(finals[named].text, pair, given, values)
            if refusal.byte_length() > 0:
                _ = schema_hook_refuse(validate, refusal)
            elif len(values) > 0:
                var tail = _OUTPUT_VALUES_WORD + _output_held(e, finals)
                schema_word_put(words, tail, Float64(len(values)))
                for k in range(len(values)):  # small-loop(the metric's own values)
                    schema_word_put(words, tail + 1 + k, values[k])
            return
    if given.kind != SCHEMA_VALUE_DICT:
        # None (the kind phase refused every other kind in the door's words): p = 2.0, as the door's default
        schema_word_put(words, p.index, power)
        return
    if len(given.keys) == 0 and len(given.numbers) > 0:
        _ = schema_hook_refuse(validate, "TypeError: UMAP metric_kwds requires exact string keys")
        return
    var metric_at = schema_param_index(e, "metric")
    var metric = String("euclidean")
    if metric_at >= 0 and metric_at < len(finals) and finals[metric_at].kind == SCHEMA_VALUE_TEXT:
        metric = finals[metric_at].text.copy()
    var minkowski = metric == "minkowski"
    if minkowski:
        for k in range(len(given.keys)):  # small-loop(the keys of one metric_kwds dict)
            if given.keys[k] == "p" and k < len(given.numbers):
                power = given.numbers[k]
        if not (power - power == 0.0) or power > _F32_MAX or power < -_F32_MAX:
            _ = schema_hook_refuse(validate, "ValueError: UMAP metric_kwds['p'] must be a finite float32 value")
            return
        # `umap_scalar` answers the float32 value (`Float64(Float32(result))`, bindings/umap_parameters_native_door.mojo
        # :128), and the door tests and packs that (audit-p3-m-mani: the lane packed the unrounded float64, so a p
        # such as 3.3 gave the C fit other distances, and other bits, than the Python fit on the same column)
        power = Float64(Float32(power))
        if not power > 0.0:
            _ = schema_hook_refuse(validate, "ValueError: UMAP minkowski p must be positive")
            return
    var unused = List[String]()
    for k in range(len(given.keys)):  # small-loop(the keys of one metric_kwds dict)
        if not minkowski or given.keys[k] != "p":
            unused.append(given.keys[k].copy())
    if len(unused) > 0:
        var ordered = _sorted(unused^)
        var shown = String("[")
        for k in range(len(ordered)):  # small-loop(the unused keys, in the refusal text)
            if k > 0:
                shown += ", "
            shown += schema_repr_text(ordered[k])
        _ = schema_hook_refuse(validate, "ValueError: UMAP metric_kwds " + shown + "] are not used by metric="
            + schema_repr_text(metric))
        return
    schema_word_put(words, p.index, power)


def _kwds(name: String, given: SchemaValue, mut entries: List[_Entry]) -> String:
    """The entries of the dict `given` of parameter `name` (THE FORMS, module note); "" or the refusal. None: none."""
    var refusal = String("")
    if given.kind == _TREE:
        refusal = _tree(given, entries)
    elif given.kind == SCHEMA_VALUE_DICT:
        refusal = _dotted(given, entries)
    return refusal.replace("metric_params", name)


def _scalar_refused(name: String, entry: _Entry, least: Bool) -> String:
    """The refusal of a scalar keyword that is no finite float32 number above 0 (`least`: 0 itself admitted)."""
    var ok = entry.rank == 0 and len(entry.values) == 1
    if ok:
        var x = Float64(Float32(entry.values[0]))
        ok = x - x == 0.0 and (x > 0.0 or (least and x == 0.0))
    if ok:
        return String("")
    return ("ValueError: UMAP " + name + "['" + entry.name + "'] must be a finite float32 value "
        + ("of at least 0" if least else "above 0"))


def _shape_text(rows: Int, cols: Int, rank: Int) -> String:
    """A shape in Python's words."""
    if rank == 0:
        return String("()")
    if rank == 1:
        return "(" + String(rows) + ",)"
    return "(" + String(rows) + ", " + String(cols) + ")"


def _output_values(code: Int, metric: String, nc: Int, entry: _Entry, mut values: List[Float64]) -> String:
    """One value a component (`sigma`, `w`) or the matrix (`vinv`) out of its keyword, as float32 numbers; "" or the
    refusal: umap-learn's `_check_metric_kwds_shape` words for the shape, then the range (a variance above 0, a weight
    of at least 0, every number finite)."""
    var rank = 2 if code == OM_MAHALANOBIS else 1
    var count = om_values_count(code, nc)
    var held = len(entry.values)
    var rows = held // entry.cols if entry.rank == 2 and entry.cols > 0 else held
    # (a language whose one-element vector or matrix is a single number: an embedding of one component)
    var fits = held == count and (entry.rank == rank and (rank == 1 or entry.cols == nc) or (nc == 1 and held == 1))
    if not fits:
        return ("ValueError: metric '" + metric + "' needs output_metric_kwds={'" + om_keyword(code)
            + "': ...} with an array of shape " + _shape_text(nc, nc, rank) + ", got shape "
            + _shape_text(rows, entry.cols, entry.rank))
    for k in range(held):  # small-loop(the metric's own values)
        var x = Float64(Float32(entry.values[k]))
        if not (x - x == 0.0) or (code == OM_SEUCLIDEAN and not (x > 0.0)) or (code == OM_WMINKOWSKI and x < 0.0):
            return ("ValueError: UMAP output_metric_kwds['" + entry.name + "'] must hold finite float32 values"
                + (" above 0" if code == OM_SEUCLIDEAN else (" of at least 0" if code == OM_WMINKOWSKI else "")))
        values.append(x)
    return String("")


def _array_metric(metric: String) -> Int:
    """The code (umap/pair_metrics.mojo) of a `metric` with an array keyword, -1 for the others."""
    if metric == "seuclidean" or metric == "standardised_euclidean":
        return UM_SEUCLIDEAN
    return UM_MAHALANOBIS if metric == "mahalanobis" else -1


def _metric_numbers(metric: String, code: Int, given: SchemaValue, mut values: List[Float64]) -> String:
    """`metric_kwds` of such a metric: `sigma`, one variance above 0 a feature, or `vinv`, a square matrix row by row, as
    float32 numbers; "" or the refusal. None leaves them out (the fit then knows whether it can). The number of features is the
    fit's to test. Another metric (code -1) takes no array: its keys are refused."""
    var entries = List[_Entry]()
    var refusal = _kwds("metric_kwds", given, entries)
    var key = um_keyword(code)
    for k in range(len(entries)):  # small-loop(the keys of one dict)
        if refusal.byte_length() > 0:
            break
        ref entry = entries[k]
        if key.byte_length() == 0 or entry.name != key:
            return ("ValueError: UMAP metric_kwds [" + schema_repr_text(entry.name) + "] are not used by metric="
                + schema_repr_text(metric))
        var held = len(entry.values)
        # (one feature: a language whose one-element vector or matrix is a single number)
        if held == 0 or not (held == 1 or (entry.rank == 1 and code == UM_SEUCLIDEAN) or (
                entry.rank == 2 and code == UM_MAHALANOBIS and entry.cols * entry.cols == held)):
            return ("ValueError: UMAP metric_kwds['" + key + "'] must be "
                + ("one variance per feature" if code == UM_SEUCLIDEAN else "a square matrix"))
        for i in range(held):  # small-loop(the metric's own values)
            var x = Float64(Float32(entry.values[i]))
            if not (x - x == 0.0) or (code == UM_SEUCLIDEAN and not (x > 0.0)):
                return ("ValueError: UMAP metric_kwds['" + key + "'] must hold finite float32 values"
                    + (" above 0" if code == UM_SEUCLIDEAN else ""))
            values.append(x)
    return refusal^


def _output_held(e: SchemaEstimator, finals: List[SchemaValue]) -> Int:
    """How many values `umap_output_metric_kwds_hook` puts after their count: the metric's own begin behind them."""
    var metric_at = schema_param_index(e, "output_metric")
    var nc_at = schema_param_index(e, "n_components")
    if metric_at < 0 or metric_at >= len(finals) or finals[metric_at].kind != SCHEMA_VALUE_TEXT:
        return 0
    var nc = Int(schema_number_of(finals[nc_at], 2.0)) if nc_at >= 0 and nc_at < len(finals) else 2
    return om_values_count(om_code(finals[metric_at].text), nc) if nc >= 1 and nc <= 32 else 0


def _output_kwds(metric: String, code: Int, nc: Int, given: SchemaValue, mut arg: Float64,
                 mut values: List[Float64]) -> String:
    """`output_metric_kwds` read for the metric of `code` over nc components into its scalar and its values; "" or the
    refusal."""
    var entries = List[_Entry]()
    var refusal = om_components_refusal(code, nc)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = _kwds("output_metric_kwds", given, entries)
    if refusal.byte_length() > 0:
        return refusal^
    var array_key = om_keyword(code)
    var scalar_key = om_scalar_keyword(code)
    var held = False
    for k in range(len(entries)):  # small-loop(the keys of one dict)
        ref entry = entries[k]
        if scalar_key.byte_length() > 0 and entry.name == scalar_key:
            refusal = _scalar_refused("output_metric_kwds", entry, scalar_key == "z")
            if refusal.byte_length() == 0:
                arg = Float64(Float32(entry.values[0]))
        elif array_key.byte_length() > 0 and entry.name == array_key:
            refusal = _output_values(code, metric, nc, entry, values)
            held = True
        else:
            refusal = ("TypeError: output_metric " + schema_repr_text(metric) + " got an unexpected keyword argument "
                + schema_repr_text(entry.name) + " in output_metric_kwds")
        if refusal.byte_length() > 0:
            return refusal^
    if array_key.byte_length() > 0 and not held:
        if nc != 2:
            return ("ValueError: metric '" + metric + "' needs output_metric_kwds={'" + array_key
                + "': ...} with an array of shape " + _shape_text(nc, nc, 2 if code == OM_MAHALANOBIS else 1))
        for i in range(om_values_count(code, nc)):  # small-loop(umap-learn's placeholder: two ones, or the identity)
            values.append(1.0 if code != OM_MAHALANOBIS or i % (nc + 1) == 0 else 0.0)
    return String("")


def umap_output_metric_kwds_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                 validate: Bool) raises:
    """UMAP output_metric_kwds, and the output metric's own needs (module note)."""
    ref p = e.params[at]
    var metric = String("euclidean")
    var metric_at = schema_param_index(e, "output_metric")
    if metric_at >= 0 and metric_at < len(finals) and finals[metric_at].kind == SCHEMA_VALUE_TEXT:
        metric = finals[metric_at].text.copy()
    var code = om_code(metric)
    if code < 0:
        return  # (output_metric's own row refuses the name)
    var nc_at = schema_param_index(e, "n_components")
    var nc = 2
    if nc_at >= 0 and nc_at < len(finals):
        nc = Int(schema_number_of(finals[nc_at], 2.0))
    if nc < 1 or nc > 32:
        return  # (n_components' own row refuses the count)
    var arg = 0.0
    if om_scalar_keyword(code) == "p":
        arg = OM_DEFAULT_P
    elif om_scalar_keyword(code) == "z":
        arg = Float64(Float32(OM_DEFAULT_Z))
    var values = List[Float64]()
    var refusal = _output_kwds(metric, code, nc, finals[at], arg, values)
    if refusal.byte_length() > 0:
        _ = schema_hook_refuse(validate, refusal)
        return
    schema_word_put(words, p.index, arg)
    if len(values) > 0:
        schema_word_put(words, _OUTPUT_COUNT_WORD, Float64(len(values)))
        for k in range(len(values)):  # small-loop(the metric's own values)
            schema_word_put(words, _OUTPUT_VALUES_WORD + k, values[k])


def _knn_matrix(given: SchemaValue, mut j: Int, mut values: List[Float64], mut cols: Int) -> Int:
    """The rows of numbers at TREE node `j`, row by row into `values`; `j` is left behind them. The number of rows, -1 for a
    node that is no such list."""
    if _node(given, j) != _TREE_LIST and _node(given, j) != _TREE_TUPLE:
        return -1
    var rows = Int(given.exact[2 * j]) >> 8
    j += 1
    for r in range(rows):  # small-loop(the rows of one parameter)
        if _node(given, j) != _TREE_LIST and _node(given, j) != _TREE_TUPLE:
            return -1
        var width = Int(given.exact[2 * j]) >> 8
        if r == 0:
            cols = width
        elif width != cols:
            return -1
        j += 1
        for _ in range(width):  # small-loop(one row)
            if not _number(given, j, values):
                return -1
            j += 1
    return rows


def umap_precomputed_knn_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                              validate: Bool) raises:
    """UMAP `precomputed_knn`: umap-learn's (indices, distances), with a third entry of None for its search index, as a TREE;
    or one matrix of numbers, the row numbers above the distances. Its rows, its columns and the two matrices go behind the
    metric's own numbers in the tail (umap/manifold_member.mojo `_knn_word`). None packs nothing."""
    ref given = finals[at]
    if given.kind == SCHEMA_VALUE_NONE:
        return
    var ids = List[Float64]()
    var distances = List[Float64]()
    var cols = 0
    var rows = -1
    if given.kind == _TREE and (_node(given, 0) == _TREE_LIST or _node(given, 0) == _TREE_TUPLE):
        var parts = Int(given.exact[0]) >> 8
        if parts == 2 or parts == 3:
            var j = 1
            var width = 0
            rows = _knn_matrix(given, j, ids, cols)
            if rows > 0 and (_knn_matrix(given, j, distances, width) != rows or width != cols):
                rows = -1
            if parts == 3 and rows > 0 and _node(given, j) != SCHEMA_VALUE_NONE:
                _ = schema_hook_refuse(validate, "TypeError: UMAP precomputed_knn[2], umap-learn's search index, must be "
                    + "None: transform searches the training rows itself")
                return
    elif given.kind == SCHEMA_VALUE_ARRAY and given.cols > 0:
        cols = given.cols
        rows = len(given.numbers) // cols
        rows = rows // 2 if rows % 2 == 0 else -1
        for k in range(rows * cols if rows > 0 else 0):  # small-loop(the elements of one parameter)
            ids.append(given.numbers[k])
            distances.append(given.numbers[rows * cols + k])
    if rows < 1 or cols < 1:
        _ = schema_hook_refuse(validate, "ValueError: UMAP precomputed_knn must be (indices, distances), two matrices of the "
            + "same shape, one row per sample")
        return
    for k in range(rows * cols):  # small-loop(the elements of one parameter)
        var i = ids[k]
        if not (i >= 0.0 and i < Float64(rows)) or i != Float64(Int(i)):
            _ = schema_hook_refuse(validate, "ValueError: UMAP precomputed_knn's indices must be row numbers of X")
            return
        var x = Float64(Float32(distances[k]))
        if not (x - x == 0.0 and x >= 0.0) or (k % cols > 0 and x < distances[k - 1]):
            _ = schema_hook_refuse(validate, "ValueError: UMAP precomputed_knn's distances must be finite, at least 0 and "
                + "sorted in each row")
            return
        distances[k] = x
    var tail = _OUTPUT_VALUES_WORD + _output_held(e, finals)
    if len(words) <= tail:
        schema_word_put(words, tail, 0.0)  # (no numbers of the metric's own)
    tail += 1 + Int(words[tail])
    schema_word_put(words, tail, Float64(rows))
    schema_word_put(words, tail + 1, Float64(cols))
    for k in range(rows * cols):  # small-loop(the elements of one parameter)
        schema_word_put(words, tail + 2 + k, ids[k])
    for k in range(rows * cols):  # small-loop(the elements of one parameter)
        schema_word_put(words, tail + 2 + rows * cols + k, distances[k])


def tsne_metric_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """TSNE metric with metric_params (lane w1050): the code into the pack word (NEW word 11: 0 the euclidean distance, else
    core/pairwise_ask.mojo PAIRWISE_METRIC_BASE + the PD_* code), minkowski's power into the next, metric_params' values
    into the tail. minkowski of the powers 2 and 1 without weights is the euclidean and the manhattan distance.
    'precomputed' reads no keyword. 'matching', SciPy's second name of 'hamming', is taken with method='exact' only, whose
    distances are pairwise_distances'; method='barnes_hut' asks scikit-learn's NearestNeighbors, which has no such name."""
    ref p = e.params[at]
    ref value = finals[at]
    if value.kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[value.kind], value, e.name))
        return
    var found = -1
    for k in range(len(p.spellings)):  # small-loop(the metric spellings of one parameter)
        if p.spellings[k] == value.text:
            found = k
            break
    if value.text == "matching":
        var method_at = schema_param_index(e, "method")
        if method_at < 0 or method_at >= len(finals) or finals[method_at].text != "exact":
            _ = schema_hook_refuse(validate, String("ValueError: Metric 'matching' not valid. Use ")
                + "sorted(sklearn.neighbors.VALID_METRICS['brute']) to get valid options: 'hamming' is the same distance.")
            return
    if found < 0:
        _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, value, e.name))
        return
    var code = Int(p.codes[found])
    var power = 0.0
    if code != PAIRWISE_METRIC_BASE + PD_PRECOMPUTED:
        var given = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        var given_at = schema_param_index(e, "metric_params")
        if given_at >= 0 and given_at < len(finals):
            given = finals[given_at].copy()
        var tail = List[Float64]()
        try:
            power = pairwise_params_words(code - PAIRWISE_METRIC_BASE if code != 0 else PD_EUCLIDEAN, value.text, given,
                                          2.0, True, tail, 0)
        except error:
            _ = schema_hook_refuse(validate, String(error))
            return
        if code != PAIRWISE_METRIC_BASE + PD_MINKOWSKI:
            power = 0.0
        elif len(tail) == 0 and power == 2.0:
            code = 0
        elif len(tail) == 0 and power == 1.0:
            code = PAIRWISE_METRIC_BASE + PD_CITYBLOCK
        for k in range(len(tail)):  # small-loop(the metric's own values)
            schema_word_put(words, p.index + 2 + k, tail[k])
    schema_word_put(words, p.index, Float64(code))
    schema_word_put(words, p.index + 1, power)


def umap_target_metric_kwds_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                 validate: Bool) raises:
    """UMAP target_metric_kwds (module note)."""
    ref p = e.params[at]
    var metric = String("categorical")
    var metric_at = schema_param_index(e, "target_metric")
    if metric_at >= 0 and metric_at < len(finals) and finals[metric_at].kind == SCHEMA_VALUE_TEXT:
        metric = finals[metric_at].text.copy()
    var power = OM_DEFAULT_P
    var entries = List[_Entry]()
    var refusal = _kwds("target_metric_kwds", finals[at], entries)
    for k in range(len(entries) if refusal.byte_length() == 0 else 0):  # small-loop(the keys of one dict)
        ref entry = entries[k]
        if metric == "minkowski" and entry.name == "p":
            refusal = _scalar_refused("target_metric_kwds", entry, False)
            if refusal.byte_length() == 0:
                power = Float64(Float32(entry.values[0]))
        else:
            refusal = ("TypeError: target_metric " + schema_repr_text(metric) + " got an unexpected keyword argument "
                + schema_repr_text(entry.name) + " in target_metric_kwds")
        if refusal.byte_length() > 0:
            break
    if refusal.byte_length() > 0:
        _ = schema_hook_refuse(validate, refusal)
        return
    schema_word_put(words, p.index, power)
