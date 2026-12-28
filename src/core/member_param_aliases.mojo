# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OTHER NAMES OF A CONSTRUCTOR PARAMETER (lane w1057): the one place that resolves them, for every estimator and
every language. A parameter's schema row lists its documented synonyms ("aliases": CatBoost's `iterations` is also
`num_boost_round`, `n_estimators` and `num_trees`); the generator writes them on the SchemaEstimator
(`alias_names` / `alias_params`), beside the names of other libraries that mean something else, each with its refusal
("refused_names").

THE RULES. A name the class holds is that parameter. An alias is the parameter it stands for, and the state keeps the
value under the parameter's own name, so get_params answers that name alone. One parameter given under two names is
refused, whatever the two values are. The one exception is a CONSTRUCTION with the parameter's own name holding its
DEFAULT beside an alias: that is an unset parameter, because an adapter whose constructor lists every parameter (the
Mojo one) sends the defaults too. A set_params is sent only what its caller wrote, so there it is refused as well. A
name in neither list is left for the reader, which refuses it as an unknown keyword.

THE LANGUAGES. A typed parameter (a struct field, a builder's setter, a named argument) exists under the class's own name
alone. An alias goes through the open keywords each language has: Python's **kwargs, R's `...`, Julia's keywords,
MATLAB's name-value pairs, C++'s `Params::kwargs`, Rust's `set`, Go's `Set`, Lean's `make`, Mojo's `kwargs_keys` /
`kwargs_values`, and C's named values. No adapter knows an alias.

COST. Once per construction or set_params, never at a fit or a call: two length tests for a class without aliases; for
one with them, a scan of its parameters per given name, and nothing copied when every name is the class's own.
Replaces the hand-written table of core/gbdt_names.mojo (`_alias_row`, `gbdt_schema_names`, recoverable at ca321a956d),
which served the gradient boosting classes alone. Imports no member and no kernel."""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_param_index


struct ParamNames(Movable):
    """`schema_param_names`' answer: `changed` False keeps the caller's keys and values (the common call: no copy)."""
    var changed: Bool
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.changed = False
        self.keys = List[String]()
        self.values = List[SchemaValue]()


def _same_scalar(a: SchemaValue, b: SchemaValue) -> Bool:
    """None is None; one type and equal for an int, a float, a bool or a text; anything else differs."""
    if a.kind != b.kind:
        return False
    if a.kind == SCHEMA_VALUE_NONE:
        return True
    if a.kind == SCHEMA_VALUE_INT:
        return a.integer == b.integer
    if a.kind == SCHEMA_VALUE_FLOAT or a.kind == SCHEMA_VALUE_BOOL:
        return a.number == b.number
    if a.kind == SCHEMA_VALUE_TEXT:
        return a.text == b.text
    return False


def schema_param_of(e: SchemaEstimator, name: String) -> Int:
    """The index of the parameter `name` names, itself or as an alias; -1 for neither."""
    var at = schema_param_index(e, name)
    if at >= 0:
        return at
    for k in range(len(e.alias_names)):  # small-loop(the class's aliases, none for most)
        if e.alias_names[k] == name:
            return e.alias_params[k]
    return -1


def schema_param_canonical(e: SchemaEstimator, name: String) -> String:
    """The class's own name of the parameter `name` names; `name` as it is when the class has no such parameter."""
    var at = schema_param_of(e, name)
    return e.params[at].name.copy() if at >= 0 else name.copy()


def schema_seed_name(e: SchemaEstimator) -> String:
    """The class's own name of its `random_state` (GradientBoosting's is CatBoost's `random_seed`, whose alias that is);
    "" for a class that has none. For a meta-estimator that seeds its nested estimators, once per nested estimator."""
    var at = schema_param_of(e, String("random_state"))
    return e.params[at].name.copy() if at >= 0 else String("")


def schema_param_names(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                       defaults_sent: Bool) raises -> ParamNames:
    """The given names onto the class's own (module note), in the given order. `defaults_sent`: the caller may have sent
    parameters nobody gave, at their defaults (a construction). Once per construction or set_params."""
    var out = ParamNames()
    if len(e.alias_names) == 0 and len(e.refused_names) == 0:
        return out^
    var extra = False
    for k in range(len(keys)):  # small-loop(the caller's named parameters)
        if schema_param_index(e, keys[k]) < 0:
            extra = True
    if not extra:
        return out^
    var given_as = List[String]()  # per output key: the name it came under
    for k in range(len(keys)):  # small-loop(the caller's named parameters)
        var name = keys[k].copy()
        var j = schema_param_of(e, name)
        if j < 0:
            for r in range(len(e.refused_names)):  # small-loop(the names that mean something else)
                if e.refused_names[r] == name:
                    raise Error(e.refused_texts[r])
        else:
            name = e.params[j].name.copy()
        var at = -1
        if j >= 0:
            for i in range(len(out.keys)):  # small-loop(the names kept so far)
                if out.keys[i] == name and (given_as[i] != name or keys[k] != name):
                    at = i
        if at < 0:
            out.keys.append(name^)
            out.values.append(values[k].copy())
            given_as.append(keys[k].copy())
            continue
        if defaults_sent and keys[k] == name and _same_scalar(values[k], e.params[j].default_value):
            continue  # the parameter's own name at its default, after an alias: unset
        if defaults_sent and given_as[at] == name and _same_scalar(out.values[at], e.params[j].default_value):
            out.values[at] = values[k].copy()  # ... before one
            given_as[at] = keys[k].copy()
            continue
        raise Error("ValueError: " + name + " was given twice, as " + given_as[at] + " and " + keys[k]
            + "; give one of them")
    out.changed = True
    return out^
