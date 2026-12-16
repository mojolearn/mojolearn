# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""get_feature_names_out OF THE COMPOSITIONS (lane w28-compose, 2026-12-12): Pipeline, FeatureUnion and
ColumnTransformer as scikit-learn 1.6 answers them (sklearn/pipeline.py `Pipeline.get_feature_names_out`,
`FeatureUnion.get_feature_names_out` / `_add_prefix_for_feature_names_out`; sklearn/compose/_column_transformer.py
`ColumnTransformer.get_feature_names_out` / `_get_feature_name_out_for_transformer`), each entry's names asked of the
entry itself through the core's one names port (core/member_host_door.mojo `member_host_feature_names`, every
estimator's rule in core/member_names.mojo), a nested composition by this file again.

- Pipeline: the input names (input_features, else the fit's feature_names_in_, else x0 ..) through every step that is not
  'passthrough' / None, each step's names the next step's input_features; a step with no get_feature_names_out is
  refused in scikit-learn's words.
- FeatureUnion: each entry that is not 'drop' asked with the input names ('passthrough': the input names themselves),
  then the prefix rule.
- ColumnTransformer: the input names checked as `_check_feature_names_in` does, each fitted entry (the remainder last,
  named 'remainder') asked with the names of ITS columns (an entry with no column is skipped; 'passthrough': those
  names), then the prefix rule.
- THE PREFIX RULE: verbose_feature_names_out True: "<entry name>__<name>"; False: the names as they are, refused in
  scikit-learn's words when two entries give the same name (the first six repeats, sorted).

Each entry is read through a NEW state of its fitted member (ensemble/meta_admit_result.mojo `_clone_unit`, the clone
every handle-valued attribute makes), freed after its names are read. Once per call: a clone per entry and a few short
strings; nothing on a fit or predict path. The C entry dispatches here (core/seam_meta.mojo `seam_meta_names_out`) for a
composition's NAMES method. No Python.
"""
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_BOOL, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH,
    SCHEMA_OP_NAMES,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_state_entry import member_state_find, MemberStatePtr
from core.member_host_door import member_host_feature_names
from core.member_host_surface import member_host_shape
from core.member_names_rules import _pack, _input_names
from core.result_store import ResultArray
from core.meta_words import META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR, META_COLUMNS, meta_names_serves
from core.member_meta_archive import MetaForeignNested
from ensemble.ensemble_member import meta_state_view, meta_state_words
from ensemble.meta_admit_result import _clone_unit, _release_all
from ensemble.meta_union_run import union_parse, union_columns, UNION_DROP, UNION_PASSTHROUGH, UNION_SEL_REMAINDER
from ensemble.meta_pipeline_run import PIPE_HEAD, PIPE_PASSTHROUGH

comptime _UNIT = UInt8(31)


def _given(name: String, keys: List[String], values: List[SchemaValue]) raises -> Optional[List[String]]:
    """The call's input_features (TEXTS, or one TEXT joined by "\\x1f"), None when absent or None."""
    var found: Optional[List[String]] = None
    for k in range(len(keys)):  # small-loop(the call's keywords: one)
        if keys[k] != "input_features":
            raise Error("TypeError: " + name + ".get_feature_names_out() got an unexpected keyword argument '" + keys[k]
                + "'")
        if values[k].kind == SCHEMA_VALUE_NONE:
            continue
        if values[k].kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: mojolearn core C API: " + name + ".get_feature_names_out takes input_features as "
                + "TEXT names (joined by the unit separator \\x1f) or None")
        if len(values[k].texts) > 0:
            found = values[k].texts.copy()
        else:
            var parts = values[k].text.split(chr(31))
            var names = List[String](capacity=len(parts))
            for i in range(len(parts)):  # small-loop(the given names)
                names.append(String(parts[i]))
            found = names^
    return found^


def _texts(r: ResultArray) -> List[String]:
    """A names RESULT field's NUL-ended names."""
    var out = List[String]()
    var current = List[UInt8]()
    for i in range(len(r.data)):  # small-loop(the names' bytes, once per entry)
        if r.data[i] == 0:
            out.append(String(StringSlice(unsafe_from_utf8=Span(current))))
            current.clear()
        else:
            current.append(r.data[i])
    return out^


def _joined(names: List[String]) -> SchemaValue:
    """input_features as one TEXTS value."""
    var v = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(""))
    for i in range(len(names)):  # small-loop(the names handed on)
        if i > 0:
            v.text += chr(31)
        v.text += names[i]
    v.texts = names.copy()
    return v^


def _verbose(record: MemberSchemaRecord) -> Bool:
    """verbose_feature_names_out (its default True)."""
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] == "verbose_feature_names_out":
            ref v = record.values[k]
            if v.kind == SCHEMA_VALUE_NONE:
                return False
            return v.number != 0.0 or (v.kind == SCHEMA_VALUE_TEXT and v.text.byte_length() > 0)
    return True


def _listed(record: MemberSchemaRecord, name: String) -> SchemaValue:
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] == name:
            return record.values[k].copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _leaf_names(handle: Int, input: List[String], entry_name: String, pipeline: Bool) raises -> List[String]:
    """The names of the fitted entry made as NEW state `handle` (no composition: `meta_names_list` asks a nested one
    itself, direct recursion) given `input` as its input_features, by its own NAMES method (core/member_names.mojo
    through `member_host_feature_names`); an estimator without one refused in scikit-learn's words."""
    var entry = member_state_find(handle)
    ref e = schema_estimator_ref(entry[].record.index)[]
    var has = False
    for i in range(len(e.methods)):  # small-loop(the entry's methods)
        has = has or e.methods[i].op == SCHEMA_OP_NAMES
    if not has:
        if pipeline:
            raise Error("AttributeError: Estimator " + entry_name + " does not provide get_feature_names_out. Did you "
                + "mean to call pipeline[:-1].get_feature_names_out()?")
        raise Error("AttributeError: Transformer " + entry_name + " (type " + e.name + ") does not provide "
            + "get_feature_names_out.")
    var keys: List[String] = [String("input_features")]
    var values = List[SchemaValue]()
    values.append(_joined(input))
    return _texts(member_host_feature_names(entry[].plan, entry[].record, entry[].state, keys, values))


def _prefixed(record: MemberSchemaRecord, names: List[String], parts: List[List[String]]) raises -> List[String]:
    """`_add_prefix_for_feature_names_out` over each entry's name and names."""
    var out = List[String]()
    if _verbose(record):
        for p in range(len(parts)):  # small-loop(the entries)
            for i in range(len(parts[p])):  # small-loop(one entry's names)
                out.append(names[p] + "__" + parts[p][i])
        return out^
    # Counter(names): each distinct name in first-seen order with its count
    var seen = List[String]()
    var counts = List[Int]()
    var repeats = False
    for p in range(len(parts)):  # small-loop(the entries)
        for i in range(len(parts[p])):  # small-loop(one entry's names)
            var name = parts[p][i]
            var at = -1
            for o in range(len(seen)):  # small-loop(the distinct names so far: metadata)
                if seen[o] == name:
                    at = o
                    break
            if at < 0:
                seen.append(name)
                counts.append(1)
            else:
                counts[at] += 1
                repeats = True
            out.append(name)
    if repeats:
        # `[name for name, count in Counter(...).most_common(6) if count > 1]`, sorted: the six highest counts (ties
        # in first-seen order), those seen more than once (was: the first six names to repeat, whatever their counts)
        var used = List[Bool](length=len(seen), fill=False)
        var top = List[String](capacity=6)
        for _ in range(min(6, len(seen))):  # small-loop(at most six)
            var best = -1
            for o in range(len(seen)):  # small-loop(the distinct names: the first of the highest count left)
                if not used[o] and (best < 0 or counts[o] > counts[best]):
                    best = o
            used[best] = True
            if counts[best] < 2:
                continue
            var at = len(top)
            top.append(seen[best])
            while at > 0 and top[at - 1] > seen[best]:  # small-loop(insertion into sorted order)
                top[at] = top[at - 1]
                at -= 1
            top[at] = seen[best]
        var count = len(top)
        var shown = String("[")
        var upto = 5 if count == 6 else count
        for r in range(upto):  # small-loop(the shown names)
            if r > 0:
                shown += ", "
            shown += "'" + top[r] + "'"
        shown += ", ...]" if count == 6 else "]"
        raise Error("ValueError: Output feature names: " + shown + " are not unique. Please set "
            + "verbose_feature_names_out=True to add prefixes to feature names")
    return out^


def _entry_width(made: MemberStatePtr, width: Int):
    """(lane w62a-audit) A nested COMPOSITION's clone (`_clone_unit`) read for its names here keeps no fitted shape when
    its input was transformed by the outer one (a Pipeline's later step, a ColumnTransformer's entry:
    ensemble/meta_admit_result.mojo `_unit_shape` gives none there), and `meta_names_list` reads its n_features_in_ to
    check the names it is handed: it refused "no fitted-shape reading for the Ensemble member family" (a
    ColumnTransformer over a Pipeline). The width it was fitted on is the count of those names (the outer
    composition hands exactly its entry's input), so the temporary clone (freed after this read) keeps that width; a
    kept shape stands. One length test per nested composition, once per names call."""
    if len(made[].record.fitted_shape) != 3:
        var shape: List[Int] = [width, 0, 0]
        made[].record.fitted_shape = shape^


def meta_names_list(plan: MemberPlan, record: MemberSchemaRecord, state: Int, given: List[String],
                    has_given: Bool) raises -> List[String]:
    """The output names of a fitted composition (module note) given its input names (`has_given` False: the fit's
    feature_names_in_, else x0 .. x{d-1})."""
    if not record.fitted:
        raise Error("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    var d = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[0]
    var maybe: Optional[List[String]] = None
    if has_given:
        maybe = given.copy()
    var input = _input_names(maybe, d, record.feature_names)
    var kind = Int(plan.params[0])
    var view = meta_state_view(state)
    var foreign = MetaForeignNested(plan)
    var words = meta_state_words(state)
    var handles = List[Int]()
    var families = List[Int]()
    var out = List[String]()
    try:
        if kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR:
            var steps = _listed(record, String("steps"))
            var current = input.copy()
            for s in range(len(steps.handles)):  # small-loop(the steps, in order)
                var code = Int(words[PIPE_HEAD + s]) if PIPE_HEAD + s < len(words) else PIPE_PASSTHROUGH
                if code == PIPE_PASSTHROUGH:
                    continue
                var h = _clone_unit(record, view, code, foreign)
                handles.append(h)
                families.append(view.plans[code].family)
                var made = member_state_find(h)
                if meta_names_serves(made[].plan):
                    _entry_width(made, len(current))  # lane w62a-audit (helper note)
                    current = meta_names_list(made[].plan, made[].record, made[].state, current, True)
                else:
                    current = _leaf_names(h, current, steps.keys[s] if s < len(steps.keys) else String(""), True)
            out = current^
        else:
            var columns = kind == META_COLUMNS
            var listed = _listed(record, String("transformers") if columns else String("transformer_list"))
            var u = union_parse(words)
            var names = List[String]()
            var parts = List[List[String]]()
            for e in range(u.count()):  # small-loop(the entries, the remainder last)
                var code = u.codes[e]
                if code == UNION_DROP:
                    continue
                var name = String("remainder") if u.sels[e] == UNION_SEL_REMAINDER else (
                    listed.keys[e].copy() if e < len(listed.keys) else String(""))
                var cols_in = input.copy()
                if columns:
                    var cols = union_columns(u, e, d)
                    if len(cols) == 0:
                        continue  # `_iter(skip_empty_columns=True)`
                    cols_in = List[String](capacity=len(cols))
                    for j in range(len(cols)):  # small-loop(the entry's columns)
                        cols_in.append(input[Int(cols[j])])
                var got = List[String]()
                if code == UNION_PASSTHROUGH:
                    got = cols_in^
                else:
                    var h = _clone_unit(record, view, code, foreign)
                    handles.append(h)
                    families.append(view.plans[code].family)
                    var made = member_state_find(h)
                    if meta_names_serves(made[].plan):
                        _entry_width(made, len(cols_in))  # lane w62a-audit (helper note)
                        got = meta_names_list(made[].plan, made[].record, made[].state, cols_in, True)
                    else:
                        got = _leaf_names(h, cols_in, name, False)
                names.append(name)
                parts.append(got^)
            out = _prefixed(record, names, parts)
    except error:
        _release_all(handles, families)
        raise error^
    _release_all(handles, families)
    return out^


def meta_names_out(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                   values: List[SchemaValue]) raises -> ResultArray:
    """get_feature_names_out(input_features) of a composition as the one TEXT field "names" (core/member_names.mojo's
    form). Once per call."""
    var given = _given(record.name, keys, values)
    var names = List[String]()
    if given:
        names = meta_names_list(plan, record, state, given.value(), True)
    else:
        names = meta_names_list(plan, record, state, List[String](), False)
    return _pack(names)
