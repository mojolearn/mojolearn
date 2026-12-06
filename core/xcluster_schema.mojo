# SPDX-License-Identifier: Apache-2.0
"""THE XCLUSTER SCHEMA'S PARAMETER HOOK (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16, FILE
FIX "code_of_minkowski"): OPTICS `metric` (pack word 9) with the power word 10, as the door's `OPTICS._metric_code`
(cluster/cluster_fit_door_run.mojo `optics_minkowski_metric`, the same body): a named metric packs its spelling's
code; 'minkowski' packs the code and power of its p (a 'p' in `metric_params` wins over the `p` parameter; p None is
2): p 2 the squared-distance euclidean route (-1, 2), 1 manhattan (1, 1), +inf chebyshev (2, inf), else (3, p).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). The `p` parameter's own range (p >= 1) is checked at its place (read_when minkowski).
Python-free; once per fit stage. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_number_of, schema_hook_refuse, schema_text_format,
)
from cluster.cluster_fit_door_run import optics_minkowski_metric


def optics_metric_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """OPTICS metric (module note)."""
    ref p = e.params[at]
    var value = finals[at].copy()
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
    if value.text != "minkowski":
        schema_word_put(words, p.index, p.codes[found])
        return
    var power = 2.0
    var p_at = schema_param_index(e, "p")
    if p_at >= 0 and p_at < len(finals) and finals[p_at].kind != SCHEMA_VALUE_NONE:
        power = schema_number_of(finals[p_at], 2.0)
    var params_at = schema_param_index(e, "metric_params")
    if params_at >= 0 and params_at < len(finals) and finals[params_at].kind == SCHEMA_VALUE_DICT:
        for k in range(len(finals[params_at].keys)):  # small-loop(the keys of one metric_params dict)
            if finals[params_at].keys[k] == "p" and k < len(finals[params_at].numbers):
                power = finals[params_at].numbers[k]
    var metric = optics_minkowski_metric(power)
    schema_word_put(words, p.index, Float64(metric.code))
    schema_word_put(words, p.index + 1, metric.power)
