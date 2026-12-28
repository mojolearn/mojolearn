# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META ADMISSION OF FEATUREUNION AND COLUMNTRANSFORMER, BY NAME (lane w25-pipeline, 2026-12-12). scikit-learn's
FeatureUnion(transformer_list, *, n_jobs=None, transformer_weights=None, verbose=False, verbose_feature_names_out=True)
and ColumnTransformer(transformers, *, remainder='drop', sparse_threshold=0.3, n_jobs=None, transformer_weights=None,
verbose=False, verbose_feature_names_out=True; scikit-learn 1.9 removed force_int_remainder_cols), made by the C library from their checked
named values (ensemble/meta_admit_named.mojo), every entry a STATE HANDLE of this library cloned here (the clones Voting
makes). The plan: THE UNION KIND's entry words (ensemble/meta_union_run.mojo), the estimator entries' plans and masks
in entry order, the six NEW words of `meta_admit_plan` (NEW word 4: the worker bound from n_jobs).

THE VALUES. transformer_list / transformers: an ESTIMATOR_LIST (names in `keys`, a handle per entry, 'drop' and
'passthrough' as their handle words). A ColumnTransformer entry's COLUMNS travel in the same value's `numbers`, one run
per entry: [selection, count, payload...] with the selection codes of ensemble/meta_union_run.mojo (UNION_SEL_INDICES:
the indices; UNION_SEL_SLICE: start, stop, step, UNION_NONE for None; UNION_SEL_MASK: 0 / 1 per column). Columns by
NAME (strings, which need the fit's feature names) are not served yet (refused in words: exact gap, the adapter's
feature names do not reach a construction). remainder: 'drop' (TEXT or None), 'passthrough' (TEXT) or an estimator
(ESTIMATOR), the remainder entry last. transformer_weights: a DICT name -> weight (an unknown name refused in
scikit-learn's words). sparse_threshold: a tail word of the entry words, read by the fit
(ensemble/meta_union_run.mojo `union_sparse_decided`) when an entry's transform is a sparse matrix. n_jobs: the worker bound.

THE CHECKS (scikit-learn's `_validate_transformers` / `_validate_names` / `_validate_transformer_weights`), raised by
the FIT first (`meta_plan_refuse`, as Pipeline's): no entries; repeated names, a name that is a constructor argument,
a name holding "__"; an entry that is not 'drop' / 'passthrough' and has no fit and transform; a weight for a name
the list does not hold.

SECOND BINARY: compiled into the C library only; no state of its own. Cost: once per construction (one clone per entry,
a few words per entry); nothing per fit, call or row.
"""
from core.member_abi import MemberPlan, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.member_schema import schema_given
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_DICT, SCHEMA_VALUE_INT, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH,
)
from core.meta_words import MetaNested, META_UNION, META_COLUMNS
from ensemble.meta_admit import meta_admit_cap
from ensemble.meta_admit_vote import _admitted, _refused, _clone, _final
from ensemble.meta_admit_pipeline import meta_names_refusal  # ONE BODY: _BaseComposition._validate_names
from ensemble.meta_admit_pipeline import meta_labels_readers  # audit w1055a
from core.meta_words import META_PARAM_LABELS_READ
from model_selection.msel_split_spec_run import MselSplitSpec
from ensemble.meta_union_run import (
    UNION_DROP, UNION_PASSTHROUGH, UNION_SEL_ALL, UNION_SEL_INDICES, UNION_SEL_SLICE, UNION_SEL_MASK,
    UNION_SEL_REMAINDER, UNION_SEL_NAMES, UNION_HEAD, UNION_ENTRY_WORDS,
)
# lane w28-compose: columns by name, resolved at each fit (`meta_columns_renew`)
from core.meta_words import META_PARAM_COUNT, META_PARAM_KIND_RENEW, META_PARAM_RENEW_COLUMNS, MetaAdmitFit
from core.meta_words import META_PARAM_RENEW_NESTED_NAMES, meta_columns_renews
from core.meta_words import META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR
from core.member_state_entry import MemberStatePtr
from ensemble.ensemble_member import meta_state_words, meta_state_words_set
from ensemble.ensemble_member import meta_state_plans, meta_plan_words, meta_plan_words_set  # lane w28-compose

comptime _COLUMNS_BY_NAME = (
    "ValueError: mojolearn core C API: a ColumnTransformer entry's columns are an index, a list of indices, a slice, "
    "a boolean mask or column names (the transformers value's column runs, written by the core from (name, "
    "transformer, columns) entries): "
)


def meta_admit_union_serves(e: SchemaEstimator) -> Bool:
    """Whether this admission serves `e`: FeatureUnion (19) and ColumnTransformer (20), family ENSEMBLE."""
    return e.family == MEMBER_FAMILY_ENSEMBLE and (e.kind == META_UNION or e.kind == META_COLUMNS)


def _weight_of(weights: SchemaValue, name: String) -> Float64:
    """transformer_weights[name], 1.0 when no weight is given for it (scikit-learn multiplies only weighted entries;
    1.0 changes no bit)."""
    if weights.kind != SCHEMA_VALUE_DICT:
        return 1.0
    for k in range(len(weights.keys)):  # small-loop(the weights' names)
        if weights.keys[k] == name and k < len(weights.numbers):
            return weights.numbers[k]
    return 1.0


def meta_admit_union(e: SchemaEstimator, keys: List[String], values: List[SchemaValue],
                     mut nested: List[MetaNested]) raises -> MemberPlan:
    """The admitted plan of a FeatureUnion or a ColumnTransformer (module note). Once per construction."""
    var given = schema_given(e, keys, values)
    var columns_kind = e.kind == META_COLUMNS
    var listed = _final(e, given, String("transformers") if columns_kind else String("transformer_list"))
    var jobs = _final(e, given, "n_jobs")
    var cap = meta_admit_cap(Int(jobs.integer) if jobs.kind == SCHEMA_VALUE_INT else -1)
    var made = List[MetaNested]()
    var kind = e.kind
    if listed.kind != SCHEMA_VALUE_ESTIMATOR_LIST or len(listed.handles) == 0:
        return _refused(kind, cap, String("ValueError: not enough values to unpack (expected 2, got 0)"), made, nested)
    var count = len(listed.handles)
    var names = List[String](capacity=count)
    for s in range(count):  # small-loop(the entries)
        names.append(listed.keys[s].copy() if s < len(listed.keys) else String(""))
    # the class's constructor arguments (`get_params(deep=False)`'s keys), sorted
    var column_params: List[String] = ["n_jobs", "remainder", "sparse_threshold",
                                       "transformer_weights", "transformers", "verbose", "verbose_feature_names_out"]
    var union_params: List[String] = ["n_jobs", "transformer_list", "transformer_weights", "verbose",
                                      "verbose_feature_names_out"]
    var bad_names = meta_names_refusal(names, column_params if columns_kind else union_params)
    if bad_names.byte_length() > 0:
        return _refused(kind, cap, bad_names^, made, nested)
    var weights = _final(e, given, "transformer_weights")
    if weights.kind == SCHEMA_VALUE_DICT:
        for k in range(len(weights.keys)):  # small-loop(the weights' names)
            var found = False
            for s in range(count):  # small-loop(the entries)
                if names[s] == weights.keys[k]:
                    found = True
            if not found:
                return _refused(kind, cap, "ValueError: Attempting to weight transformer " + weights.keys[k]
                    + ", but it is not present in transformer_list.", made, nested)
    # ColumnTransformer's column runs, one per entry, in the value's `numbers`
    var runs = listed.numbers.copy()
    var at = 0
    if columns_kind and len(runs) == 0:
        return _refused(kind, cap, String(_COLUMNS_BY_NAME) + "no column runs were given", made, nested)
    var words = List[Float64]()
    words.append(0.0)  # the entry count, written below
    var entries = 0
    var by_name = False
    var nested_names = False
    for s in range(count):  # small-loop(the entries: one clone each, once per construction)
        var h = Int(listed.handles[s])
        var code = UNION_DROP if h == SCHEMA_HANDLE_DROP else (UNION_PASSTHROUGH if h == SCHEMA_HANDLE_PASSTHROUGH
                                                                else -100)
        var sel = UNION_SEL_ALL
        var payload = List[Float64]()
        if columns_kind:
            if at + 2 > len(runs):
                return _refused(kind, cap, String(_COLUMNS_BY_NAME) + "entry " + names[s] + " has no column run",
                                made, nested)
            sel = Int(runs[at])
            var k = Int(runs[at + 1])
            if (sel != UNION_SEL_INDICES and sel != UNION_SEL_SLICE and sel != UNION_SEL_MASK
                    and sel != UNION_SEL_NAMES) or k < 0 or (at + 2 + k > len(runs)):
                return _refused(kind, cap, String(_COLUMNS_BY_NAME) + "entry " + names[s], made, nested)
            for j in range(k):  # small-loop(one entry's column words)
                payload.append(runs[at + 2 + j])
            at += 2 + k
            if sel == UNION_SEL_NAMES:
                # lane w28-compose: columns by name, resolved at each fit from its feature names (`meta_columns_renew`)
                by_name = True
        if code == -100:
            _clone(h, made, not columns_kind)  # (scikit-learn's FeatureUnion fits its entries, not clones: lane w931a)
            code = len(made) - 1
            if not made[code].has(MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM):
                var t = made[code].name.copy()
                return _refused(kind, cap, "TypeError: All estimators should implement fit and transform, or can be "
                    + "'drop' or 'passthrough' specifiers. '" + t + "()' (type <class 'mojolearn." + t + "'>) doesn't.",
                    made, nested)
            if not columns_kind and meta_columns_renews(made[code].plan):
                # lane w28-compose: a FeatureUnion entry that is a ColumnTransformer by name reads the union's own X
                nested_names = True
        words.append(Float64(code))
        words.append(_weight_of(weights, names[s]))
        words.append(Float64(sel))
        words.append(Float64(len(payload)))
        for j in range(len(payload)):  # small-loop(one entry's column words)
            words.append(payload[j])
        entries += 1
    if columns_kind:
        # the remainder entry, last (scikit-learn's ('remainder', remainder, remaining columns)); 'drop' adds nothing
        var rem = _final(e, given, "remainder")
        var rem_code = -100
        if rem.kind == SCHEMA_VALUE_TEXT and rem.text == "passthrough":
            rem_code = UNION_PASSTHROUGH
        elif rem.kind == SCHEMA_VALUE_ESTIMATOR:
            var rh = Int(rem.handles[0]) if len(rem.handles) > 0 else Int(rem.integer)
            _clone(rh, made)
            rem_code = len(made) - 1
            if not made[rem_code].has(MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM):
                var t = made[rem_code].name.copy()
                return _refused(kind, cap, "ValueError: The remainder keyword needs to be one of 'drop', 'passthrough', "
                    + "or estimator. '" + t + "()' was passed instead", made, nested)
        elif not (rem.kind == SCHEMA_VALUE_NONE or (rem.kind == SCHEMA_VALUE_TEXT and rem.text == "drop")):
            return _refused(kind, cap, "ValueError: The remainder keyword needs to be one of 'drop', 'passthrough', or "
                + "estimator. '" + rem.text + "' was passed instead", made, nested)
        if rem_code != -100:
            words.append(Float64(rem_code))
            words.append(_weight_of(weights, String("remainder")))
            words.append(Float64(UNION_SEL_REMAINDER))
            words.append(0.0)
            entries += 1
        # the two tail words (ensemble/meta_union_run.mojo UNION_TAIL_WORDS): sparse_threshold, and the fit's decision
        var limit = _final(e, given, "sparse_threshold")
        words.append(limit.number if limit.kind != SCHEMA_VALUE_INT else Float64(limit.integer))
        words.append(0.0)
    words[0] = Float64(entries)
    var sparse = False
    for u in range(len(made)):  # small-loop(the nested estimators)
        sparse = sparse or made[u].plan.answers_sparse
    var reads = meta_labels_readers(made)  # (an entry that reads which labels its codes are: UMAP)
    var plan = _admitted(kind, 0.0, 0, cap, made, List[Float64](), List[Int](), words^, String(""), nested,
                         MselSplitSpec())
    var marks = (META_PARAM_RENEW_COLUMNS if by_name else 0) | (META_PARAM_RENEW_NESTED_NAMES if nested_names else 0)
    marks |= META_PARAM_LABELS_READ if reads else 0
    if marks != 0 and len(plan.params) == META_PARAM_COUNT:
        # lane w28-compose: `meta_columns_renew` / `meta_nested_columns_renew` at each fit; its own word (word 5 may
        # mark a nested search)
        plan.params[META_PARAM_KIND_RENEW] = Float64(marks)
    plan.answers_sparse = sparse
    return plan^


def meta_columns_renew(entry: MemberStatePtr) raises -> MetaAdmitFit:
    """THE FIT-TIME ADMISSION OF A ColumnTransformer WITH COLUMNS BY NAME (lane w28-compose; scikit-learn's
    `_get_column_indices` over a DataFrame's columns): each named column found among THIS fit's feature names (the C
    entry keeps them in the record before a META fit: capi/mojolearn_core_capi.mojo `_feature_names_before_fit`) and its
    index written into the entry's run in the state's kind words (ensemble/meta_union_run.mojo UNION_SEL_NAMES), so the
    fit and every later call take those columns. A name the fit's columns do not hold: scikit-learn's words; a fit with
    no feature names leaves them unresolved (-1), which the fit refuses in scikit-learn's words ("Specifying the
    columns using strings is only supported for dataframes."). Once per fit: a scan of the names per named column."""
    ref record = entry[].record
    var words = meta_state_words(entry[].state)
    _resolve_names(words, _names_table(record.keys, record.values), record.feature_names)
    meta_state_words_set(entry[].state, words)
    return MetaAdmitFit()


def _names_table(keys: List[String], values: List[SchemaValue]) -> List[String]:
    """A ColumnTransformer's named columns table (its transformers value's texts)."""
    for k in range(len(keys)):  # small-loop(the named values)
        if keys[k] == "transformers":
            return values[k].texts.copy()
    return List[String]()


def meta_nested_columns_renew(entry: MemberStatePtr) raises:
    """THE FIT-TIME ADMISSION OF A COMPOSITION HOLDING A ColumnTransformer BY NAME on its own X (lane w28-compose;
    core/meta_words.mojo META_PARAM_RENEW_NESTED_NAMES: a Pipeline's first fitted step, a FeatureUnion's entry): that
    nested plan's entry words resolved from THIS carrier fit's feature names (`_resolve_names`, the one body), written into
    its plan store entry (ensemble/ensemble_member.mojo `meta_plan_words_set`), which the carrier's fit copies into the
    nested state it makes. Once per carrier fit: one plan read and write per such nested estimator."""
    ref record = entry[].record
    var plans = meta_state_plans(entry[].state)
    var kind = Int(entry[].plan.params[0])
    var pipe = kind == META_PIPE_CLASSIFIER or kind == META_PIPE_REGRESSOR
    for u in range(len(plans)):  # small-loop(the nested estimators)
        if pipe and u > 0:
            break  # a Pipeline: its first fitted step only (the next steps read a transformed array)
        if not meta_columns_renews(plans[u]) or u >= len(record.nested_keys):
            continue
        var handle = Int(plans[u].params[1])
        var words = meta_plan_words(handle)
        _resolve_names(words, _names_table(record.nested_keys[u], record.nested_values[u]), record.feature_names)
        meta_plan_words_set(handle, words)


def _resolve_names(mut words: List[Float64], texts: List[String], feature_names: List[String]) raises:
    """Each UNION_SEL_NAMES run of a ColumnTransformer's entry words given its columns' indices among
    `feature_names` (-1 when the fit has none: the fit refuses in scikit-learn's words); a name the fit's columns do not
    hold refused in scikit-learn's words. THE ONE BODY of the own and the nested renew."""
    if len(words) < UNION_HEAD:
        raise Error("mojolearn: internal error (please report it): a ColumnTransformer member's entry words are malformed")
    var at = UNION_HEAD
    for _ in range(Int(words[0])):  # small-loop(the entries)
        if at + UNION_ENTRY_WORDS > len(words):
            raise Error("mojolearn: internal error (please report it): a ColumnTransformer member's entry words are malformed")
        var sel = Int(words[at + 2])
        var k = Int(words[at + 3])
        if sel == UNION_SEL_NAMES and k >= 2:
            var first = Int(words[at + UNION_ENTRY_WORDS])
            var n = Int(words[at + UNION_ENTRY_WORDS + 1])
            if n != k - 2 or at + UNION_ENTRY_WORDS + k > len(words):
                # the run's own count must fill its payload (was unchecked: a larger count wrote into the next entry)
                raise Error("mojolearn: internal error (please report it): a ColumnTransformer member's entry words are malformed")
            for j in range(n):  # small-loop(the entry's named columns)
                var found = -1
                if first + j < len(texts):
                    for c in range(len(feature_names)):  # small-loop(the fit's columns)
                        if feature_names[c] == texts[first + j]:
                            found = c
                            break
                if found < 0 and len(feature_names) > 0:
                    raise Error("ValueError: A given column is not a column of the dataframe")
                words[at + UNION_ENTRY_WORDS + 2 + j] = Float64(found)
        at += UNION_ENTRY_WORDS + k
