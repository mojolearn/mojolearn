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
                         argument, core/manifold_member.mojo). The kind phase refused a value that is not a dict or
                         None in the door's words before the hook.

A dict value of the C library is MOJOLEARN_VALUE_DICT (ABI 8): text keys in `keys` with their numbers in `numbers`;
numeric keys leave `keys` empty (n keys then n values in `numbers`), which is Python's non-str key. Python-free;
once per construction (and set_params). Serial by nature: a handful of keys.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse, schema_repr_text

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
