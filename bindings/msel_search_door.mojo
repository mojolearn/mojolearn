# SPDX-License-Identifier: Apache-2.0
# Hyperparameter search and the validation tools of
# python/mojolearn/model_selection.py, natively (lane mcb2-msel):
# `ParameterGrid` / `ParameterSampler` iteration, the shared `_BaseSearch.fit`
# of GridSearchCV and RandomizedSearchCV, `validation_curve`,
# `learning_curve` and `permutation_test_score`. The folds are drawn ONCE
# and X, y and the fold indices stay resident for every candidate, value,
# size or permutation (`MselFoldRows`); the loops over candidates, folds,
# sizes and permutations are this owner's; the estimator and the scorers are
# the caller's objects. The score tables use the `row_means_f64` /
# `row_stds_f64` passes (through bindings/msel_search_stats_run.mojo) and the permutations the same counter
# draws, so every result is unchanged.
from std.memory import unsafe_memcpy
from core.admitted_convert import admitted_convert_vector
from bindings.admitted_family_door import admit_family
from bindings.native_loaded_module_door import native_loaded_module
from bindings.metrics_exp_common_unpack import mx_raise_obj
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_setattr, py_contains, py_fields
from bindings.classical_arrays_door import classical_wrap_array
from bindings.arena_materialize_native_door import _cast
from bindings.family_common_unpack import (
    FAMILY_I64P,
    family_isinstance,
    family_repr,
    family_str,
    family_type_name,
)
from bindings.family_common_pack import (
    family_call,
)
from bindings.metrics_program_door import MetricDoorProg, metric_door_run
from bindings.msel_common_door import (
    msel_take_labels, msel_b, msel_try, msel_missed, msel_catch, msel_warn, msel_is_bool, msel_is_integral, msel_is_real,
    msel_int, msel_op, msel_cmp, msel_materialize, msel_try_materialize, msel_flatten, msel_is_array, msel_addr,
    msel_p64, msel_pf64, msel_new, msel_new2, msel_f64_list, msel_f64_block, msel_i64_list,
    msel_slice_i64, msel_index_i64, msel_get_scorer, msel_score, msel_admit, MselRng, MselGroups, msel_apply,
)
from bindings.msel_split_door import msel_truth, msel_flag_truth, msel_field, msel_cls, msel_sabotage
from bindings.msel_helpers_key_unpack import msel_helpers_key
from bindings.msel_member_device_unpack import msel_member_host_folds, msel_params_name_device
# lane calltable-msel: the score-table passes both base bindings exported,
# linked into this door instead of called through CPython.
from bindings.msel_search_stats_run import (
    msel_row_means, msel_pvalue, msel_train_sizes_run, MSEL_TRAIN_SIZES_FRACTIONS, MSEL_TRAIN_SIZES_ABSOLUTE,
)
from bindings.family_common_unpack import FAMILY_I32P
from bindings.msel_member_units_door import msel_member_refit, msel_member_fit_cloned, msel_text_rows
from bindings.member_owner_unpack import MEMBER_SET_FOREIGN
from bindings.msel_cv_door import (
    msel_cv_folds,
    msel_cv_splitter,
    msel_materialize_y,
    msel_device_rows_ok,
    msel_rows_scope_open,
    msel_rows_scope_close,
    msel_unit_jobs,
    msel_scorers,
    msel_cv_by_search,
)
from bindings.msel_split_unpack import msel_split_route, MselRoutePin
from bindings.msel_split_spec_unpack import msel_split_spec_read
from bindings.msel_split_plan_run import msel_mix_seed
from bindings.msel_split_spec_run import (
    MselSplitSpec, MSEL_SPEC_KFOLD, MSEL_SPEC_STRATIFIED_KFOLD, MSEL_SPEC_GROUP_KFOLD,
    MSEL_SPEC_STRATIFIED_GROUP_KFOLD, MSEL_SPEC_SHUFFLE, MSEL_SPEC_GROUP_SHUFFLE, MSEL_SPEC_STRATIFIED_SHUFFLE,
    MSEL_SPEC_REPEATED_KFOLD, MSEL_SPEC_REPEATED_STRATIFIED_KFOLD,
)
from core.msel_search_run import (
    MSEL_TARGETS_COUNT, MSEL_TARGETS_N, MSEL_TARGETS_SEED, MSEL_TARGETS_ROUTE, MSEL_TARGETS_MEANS,
    MSEL_TARGETS_GROUPS, MSEL_TARGETS_GROUP_KEY, MSEL_TARGETS_GROUP_ORDER, MSEL_TARGETS_GROUP_OFFSETS,
    MSEL_TARGETS_GROUP_INVERSE, MSEL_TARGETS_SPEC, MSEL_TARGETS_SEEDS, MSEL_TARGETS_WORDS, MSEL_TARGETS_Y_PIN,
)
from bindings.member_scope_door import member_pin_take, member_pin_return
from bindings.msel_estimator_native_door import msel_native_clone

from bindings.msel_estimator_native_door import msel_estimator_plan
from bindings.msel_search_state_door import (
    msel_search_fields, msel_parameter_values, msel_search_update, msel_carrier_search,
)
from bindings.msel_candidates_door import (
    _search_scalar, _search_index, _search_seed, msel_grid_dicts, msel_grid_list, msel_grid_len, msel_sampler_check,
    msel_sampler_list, msel_sampler_len, msel_candidates,
)
from bindings.py_optional import py_present
from core.msel_refusal_words import MSEL_REFIT_CALLBACK_WORDS


# The candidates (grids, samplers) and the scalar admissions: bindings/msel_candidates_door.mojo.

def _search_host_folds(fields: PythonObject, candidates: PythonObject, b: PythonObject,
                       context: PythonObject) raises -> Bool:
    """True when a search gathers its fold rows on the host: the search's
    own `device` is `'cpu'` in a process with a GPU set, or a candidate sets
    a `device`. `fields` is the search's admitted instance dictionary; its
    `device` reads through the same rule as a member's."""
    if msel_member_host_folds(fields, b, context):
        return True
    for k in range(len(candidates)):  # driver-loop: over the candidates' parameter dicts, names only
        if msel_params_name_device(candidates[k], b):
            return True
    return False


def _door_folds_cv(cv: PythonObject, context: PythonObject, b: PythonObject) raises -> Bool:
    """True for a search cv whose folds THE DOOR draws and hands to the
    search kind as given folds (lane mf-msel5c, as the cv tools hand theirs:
    bindings/msel_cv_door.mojo `msel_cv_by_search`): one of our splitter
    objects (every class `family_msel_splitter_layouts` connects, the group
    splitters with the fit's `groups`) or a user's index list. None and an
    integer are the kind's own unshuffled folds (no splitter object; a
    user's own splitter object is refused by the kind in the door's words,
    never split here: it is a Python callback)."""
    if cv is None or py_type(cv) is b.bool or py_type(cv) is b.int:
        return False
    if py_type(cv) is b.list or py_type(cv) is b.tuple:
        return True
    if msel_is_integral(cv, context):
        return False
    var layouts = py_get(context, "family_msel_splitter_layouts")
    return layouts is not None and py_contains(layouts, py_type(cv))


def _search_settings_check(fields: PythonObject, context: PythonObject, b: PythonObject) raises:
    """scikit-learn's `fit` order (sklearn 1.9 model_selection/_search.py:
    `_get_scorers` and the multi-metric refit check come before the split):
    the search's scorers and refit word, refused in the door's words. Read
    only on the refusal path of a door split (`_search_member_fit`)."""
    var refit = fields["refit"]
    var multi = msel_scorers(fields["scoring"], context)
    if py_type(refit) is not b.bool and py_type(refit) is not b.str:
        raise Error(MSEL_REFIT_CALLBACK_WORDS)
    if (multi is not None and refit is not PythonObject(False)
            and (py_type(refit) is not b.str or not py_contains(multi, refit))):
        raise Error("For multi-metric scoring, refit must be False or a scorer key.")


def _search_base_plan(model: PythonObject, base: PythonObject, context: PythonObject) raises:
    """The search's base checked against its plan (`msel_estimator_plan`: its
    class rows and fields), after the two refusals the search admission words
    as scikit-learn's fit and the meta door do (lane w3f3-f;
    providers/python/member_ensemble_boundary_door.mojo `_search_base_refusal`,
    which the plan's generic "Python estimator callbacks" words pre-empted):
    no estimator, scikit-learn's parameter validation words; a class with no
    plan that is not a built-in pending migration (a third-party or a user's
    own class), MEMBER_SET_FOREIGN. Read once per search fit."""
    var name = String(py=py_type(model).__name__)
    if base is None:
        raise Error("ValueError: The 'estimator' parameter of " + name
                    + " must be an object implementing 'fit'. Got None instead.")
    var cls = py_type(base)
    # A CLASS WITH ITS OWN METACLASS (scikit-learn's estimators: ABCMeta). LANE w3f5-b: every connected
    # Mojolearn class is an exact `type` (`msel_estimator_plan` refuses any other before its table), so such a
    # class is never a Mojolearn estimator: MEMBER_SET_FOREIGN's words, as for a plain foreign class (was: the
    # plan's metaclass words, which pre-empted them since 17a4827d0b). No table lookup hashes the class and its
    # name is read through `type`'s own C descriptor, so no metaclass hook runs.
    if py_type(cls) is not msel_b().type:
        var shown = py_call(msel_b().type.__dict__["__name__"].__get__, cls)
        raise Error("TypeError: " + String(py=shown) + String(MEMBER_SET_FOREIGN))
    if (py_get(context["family_msel_estimators"], cls) is None
            and not py_contains(context["family_msel_pending_estimators"], cls)):
        raise Error("TypeError: " + String(py=cls.__name__) + String(MEMBER_SET_FOREIGN))
    _ = msel_estimator_plan(base, context)


def _search_member_fit(model: PythonObject, fields: PythonObject, x_in: PythonObject, y_in: PythonObject,
                       groups: PythonObject, context: PythonObject, b: PythonObject) raises:
    """The search fitted as ONE native member of its own META kind: UNPACK
    (X and y read once; `msel_member_refit` admits the search's clone through
    the member boundary, encodes the labels, releases the GIL around the
    member fit = `msel_search_run` and packs the clone), then the clone's
    fitted attributes are the model's. A search, base or data the kind does
    not fit is refused natively, before any fit, in the words of whoever
    refuses it (lane mf-r9a, THE REFUSAL RULE of
    bindings/msel_member_units_door.mojo; lane mf-r9b: no Bool, no fallback
    after it). y None fits an unsupervised base without a target.
    A label table y (rows of Python labels, a text or object 2-D array) is
    handed as given, as the cv tools hand it (bindings/msel_cv_door.mojo
    `msel_cv_by_search`): the kind's UNPACK reads it per output.

    THE DOOR'S FOLDS (lane mf-msel5c): a splitter object or an index list
    (`_door_folds_cv`) is split ONCE here, with the fit's `groups`, by the
    door's own checked split (`msel_cv_folds`; its words, after the search's
    scorer and refit words as scikit-learn orders them); the search's clone
    carries them as the cv tools' carrier does (`_msel_cv_tool` with no
    response, estimators or indices asked) and is fitted in place
    (`msel_member_fit_cloned`: the clone admitted its parameters, so no
    second admission clone; the old route also made one clone). A
    Mojolearn base with no member is refused by the carrier's admission; a
    class that is no Mojolearn estimator by its plan, first. An integer
    cv: the kind's own folds; scikit-learn ignores `groups` there."""
    # A base class that is no Mojolearn estimator: the search's words
    # (`_search_base_plan`), before any split reads it.
    _search_base_plan(model, fields["estimator"], context)
    var cv = py_get(fields, "cv")
    var table = y_in is not None and msel_text_rows(y_in, context, b)
    if _door_folds_cv(cv, context, b):
        var got = PythonObject(None)
        try:
            got = msel_cv_folds(fields["estimator"], x_in, y_in, cv, groups, True, context)
        except error:
            _search_settings_check(fields, context, b)
            raise error^
        var carrier = msel_native_clone(model, context)
        var carrier_fields = msel_search_fields(carrier, context)
        py_setitem(carrier_fields, "_msel_cv_tool", Python.tuple(PythonObject(False), PythonObject(None),
                                                                 PythonObject(False), got[2],
                                                                 Python.list(PythonObject(None)), PythonObject(0),
                                                                 got[0].shape[0]))
        msel_member_fit_cloned(carrier, y_in if table else got[1], got[0], context, b)
        _search_adopt(fields, msel_search_fields(carrier, context), context)
        return
    var xa = msel_materialize(x_in, "X", context)
    var ya = PythonObject(None)
    if table:
        ya = y_in
    elif y_in is not None:
        ya = msel_materialize_y(y_in, context)
    var fitted = msel_member_refit(model, Python.dict(), ya, xa, context, b)
    _search_adopt(fields, msel_search_fields(fitted, context), context)


def _search_adopt(fields: PythonObject, source: PythonObject, context: PythonObject) raises:
    """The fitted attributes of the kind's fitted search (`source`, its
    instance dictionary) written into the caller's search (`fields`)."""
    var updates = Python.dict()
    # The fitted attributes the search RUN's PACK writes (providers/python/
    # member_ensemble_boundary_door.mojo `_search_pack`): the door's own set.
    var names: List[String] = ["cv_results_", "n_splits_", "multimetric_", "best_index_", "best_score_",
                               "best_params_", "best_estimator_", "scorer_"]
    for i in range(len(names)):  # driver-loop: over the fitted attribute names (eight, once per fit)
        var name = names[i]
        var value = py_get(source, name)
        if value is None:
            # refit=False writes no best_estimator_ / scorer_ (and a
            # multi-metric one no best_*; lane mf-search4b); the first three
            # are always written.
            if i < 3:
                raise Error("RuntimeError: search member fit invariant: the search kind's PACK wrote no " + name)
            if name == "scorer_" and py_contains(source, PythonObject(name)):
                py_setitem(updates, name, value)  # scoring=None: the door's scorer_ None
            continue
        py_setitem(updates, name, value)
    msel_search_update(fields, updates, context)


def msel_search_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_BaseSearch.fit(X, y, groups=...)`."""
    var b = msel_b()
    var fields = msel_search_fields(model, context)
    var x_in = args[0]
    var y_in = args[1]
    var groups = args[2]
    var estimator = fields["estimator"]
    var error_score = fields["error_score"]
    _ = msel_unit_jobs(fields["n_jobs"], error_score, String(py=py_type(model).__name__), context)  # their words, first
    _search_base_plan(model, estimator, context)
    msel_admit(fields["n_jobs"], context)
    msel_admit(error_score, context)
    # THE ONE SEARCH BODY (lane mf-search4 follow-up): a search its member
    # kind admits (core/ensemble_member.mojo META_SEARCH_*: an int cv or one
    # of our splitters or an index list; scoring None or scorer names
    # core/msel_scorer_run.mojo serves, one or several (lane mf-search4b);
    # refit True, False or a scorer name; its own `device`; every candidate a
    # serving member) is fitted by the typed search RUN
    # (core/msel_search_run.mojo) through `_search_member_fit`; what that
    # kind does not take is refused there in its words (lane mf-r9b: the
    # units fallback is deleted; module note of
    # providers/python/member_ensemble_boundary_door.mojo `_admit_search`).
    # TOMBSTONE: MOJOLEARN_MSEL_MEMBER_UNITS_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # THE RESIDENT FOLD ROWS (lane mf-search5): where the old units handed a
    # device member DeviceRows (the member's own
    # device, the search's own `device`, no candidate naming a `device`),
    # the search's own resident scope is opened around the member fit, as
    # `MselFoldRows` opens it: the RUN's units then read every side as the
    # whole X plus the fold's rows, X resident once in that scope and the
    # rows taken on the device by the member's own program (the kernels of
    # the DeviceRows route; only who gathers the rows moved). Read once per
    # search fit.
    var candidates = PythonObject(None)
    var scope = PythonObject(None)
    if msel_device_rows_ok(estimator, fields["scoring"], context):
        candidates = msel_candidates(model, context)
        if not _search_host_folds(fields, candidates, b, context):
            scope = msel_rows_scope_open(context)
    try:
        # raises every refusal in its words (THE REFUSAL RULE); lane mf-r9b:
        # the units fallback that ran after a False is deleted, with its
        # refit site, which carried this marker:
        # TOMBSTONE: MOJOLEARN_MSEL_MEMBER_UNITS_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
        _search_member_fit(model, fields, x_in, y_in, groups, context, b)
    finally:
        if scope is not None:
            msel_rows_scope_close(scope, context)
    return model


# ---------------------------------------------------------------- validation_curve


def _curve_by_search(estimator: PythonObject, args: PythonObject, param_range: PythonObject, context: PythonObject,
                     b: PythonObject) raises -> PythonObject:
    """UNPACK of a validation curve as its grid search (lane mf-cluster5):
    a GridSearchCV over {param_name: param_range} with the curve's cv,
    scoring, n_jobs and error_score, refit=False and train scores, fitted by
    the search kind's typed RUN; PACK: its split<i>_train_score /
    split<i>_test_score columns as the curve's (values x folds) blocks.
    Never None (lane mf-r9b): what the kind does not fit is refused by
    `_search_member_fit` in its words; y None fits an unsupervised base."""
    var grid = Python.dict()
    py_setitem(grid, args[3], py_call(b.list, param_range))
    var keywords = Python.dict()
    py_setitem(keywords, "scoring", args[7])
    py_setitem(keywords, "cv", args[6])
    py_setitem(keywords, "n_jobs", args[8])
    py_setitem(keywords, "error_score", args[9])
    py_setitem(keywords, "refit", PythonObject(False))
    py_setitem(keywords, "return_train_score", PythonObject(True))
    py_setitem(keywords, "estimator", estimator)
    py_setitem(keywords, "param_grid", grid)
    var search = msel_carrier_search(msel_cls("GridSearchCV", context), keywords, context)
    var fields = msel_search_fields(search, context)
    # THE RESIDENT FOLD ROWS (lane mf-r9b), as `msel_search_fit` opens them
    # for a device member (the units' DeviceRows rule): none when the curve
    # moves `device` (one of its values is the CPU) or the base says
    # device="cpu". Read once per curve.
    var scope = PythonObject(None)
    if msel_device_rows_ok(estimator, args[7], context) and not msel_member_host_folds(fields, b, context):
        var name = String(py=args[3])
        if name != "device" and not name.endswith("__device"):
            scope = msel_rows_scope_open(context)
    try:
        # raises every refusal in its words (THE REFUSAL RULE)
        _search_member_fit(search, fields, args[1], args[2], args[5], context, b)
    finally:
        if scope is not None:
            msel_rows_scope_close(scope, context)
    var fitted = msel_search_fields(search, context)
    var results = py_get(fitted, "cv_results_")
    var splits = py_get(fitted, "n_splits_")
    if results is None or splits is None:
        raise Error("RuntimeError: validation_curve invariant: the search kind's PACK wrote no cv_results_ or"
                    + " n_splits_")
    var k = Int(py=splits)
    var count = len(param_range)
    var tr = List[Float64](capacity=count * k)
    var te = List[Float64](capacity=count * k)
    var train_cols = List[List[Float64]]()
    var test_cols = List[List[Float64]]()
    for i in range(k):  # driver-loop: over the folds (one cv_results_ column each)
        train_cols.append(_f64_values(results["split" + String(i) + "_train_score"]))
        test_cols.append(_f64_values(results["split" + String(i) + "_test_score"]))
    for v in range(count):  # driver-loop: over the param_range values (their rows of the blocks)
        for i in range(k):  # small-loop(one value's folds)
            tr.append(train_cols[i][v])
            te.append(test_cols[i][v])
    return Python.tuple(msel_f64_block(tr, count, k, context), msel_f64_block(te, count, k, context))


def _f64_values(column: PythonObject) raises -> List[Float64]:
    """PACK: a cv_results_ float64 column (the search PACK's own list)."""
    var out = List[Float64](capacity=len(column))
    for i in range(len(column)):  # driver-loop: over the candidates of one column
        out.append(Float64(py=column[i]))
    return out^


def msel_validation_curve(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`validation_curve(estimator, X, y, param_name, param_range, groups,
    cv, scoring, n_jobs, error_score)`."""
    var b = msel_b()
    var estimator = args[0]
    if py_type(args[3]) is not b.str:
        raise Error("TypeError: param_name must be an exact string")
    var param_range = msel_parameter_values(args[4], context)
    # ONE SCORER (lane mf-r9b): validate_params' scoring constraint, in
    # signature order (after param_name and param_range, before n_jobs and
    # error_score); several scorers were the units' KeyError 'train_score'.
    _one_scorer_check("validation_curve", args[7], context)
    _ = msel_unit_jobs(args[8], args[9], "validation_curve", context)  # n_jobs and error_score words
    if len(param_range) == 0:
        # scikit-learn 1.9 validation_curve (model_selection/_validation.py
        # 2493-2510): the split runs, no fit, then `_aggregate_score_dicts([])`
        # reads `scores[0]`. The door's split checks first, then those words.
        _ = msel_cv_folds(estimator, args[1], args[2], args[6], args[5], True, context)
        raise Error("IndexError: list index out of range")
    # THE TYPED SEARCH RUN (lane mf-cluster5): a validation curve IS the grid
    # search over {param_name: param_range} with return_train_score=True and
    # refit=False, so the search kind's typed RUN (core/msel_search_run.mojo,
    # through `_search_member_fit`) fits and scores it (every value a serving
    # member; a scorer it serves; lane mf-msel5c: a splitter with the curve's
    # groups split by the door, as a search's); its split scores are the
    # curve's. Lane mf-r9b: the only route, y None included (an unsupervised
    # base); the kind refuses what it does not fit in its words. Its
    # resident fold rows follow the units' device rule (`_curve_by_search`).
    return _curve_by_search(estimator, args, param_range, context, b)


# ---------------------------------------------------------------- learning_curve


def _invalid_parameter_class(context: PythonObject) raises -> PythonObject:
    """scikit-learn's `InvalidParameterError` (sklearn/utils/_param_validation.py:
    a ValueError and a TypeError) when sklearn is already loaded (no import
    here), else one native class with the same name and both bases, made
    once and kept in the context (lane mf-tail5b)."""
    var b = msel_b()
    var module = py_call(native_loaded_module("sys").modules.get, PythonObject("sklearn.utils._param_validation"))
    if module is not None:
        var cls = py_call(b.getattr, module, PythonObject("InvalidParameterError"), PythonObject(None))
        if cls is not None:
            return cls
    var kept = py_call(context.get, PythonObject("_msel_invalid_parameter_error"), PythonObject(None))
    if kept is not None:
        return kept
    var body = Python.dict()
    py_setitem(body, PythonObject("__module__"), PythonObject("mojolearn.model_selection"))
    var made = py_call(b.type, PythonObject("InvalidParameterError"), Python.tuple(b.ValueError, b.TypeError), body)
    py_setitem(context, PythonObject("_msel_invalid_parameter_error"), made)
    return made


def _one_scorer_check(caller: String, scoring_in: PythonObject, context: PythonObject) raises:
    """SEVERAL SCORERS (lane mf-tail5; lane mf-r9b: validation_curve too):
    scikit-learn 1.9's `validate_params` of learning_curve and
    validation_curve allows `scoring` only as a scorer name, a callable or
    None ([StrOptions(set(get_scorer_names())), callable, None],
    model_selection/_validation.py 1763 and 2274): a list, tuple, set or
    dict is its InvalidParameterError, raised before any fold or fit. Lane
    mf-tail5b: its CLASS (`InvalidParameterError`, a ValueError and a
    TypeError: scikit-learn's own when sklearn is loaded, else
    `_invalid_parameter_class`'s) and its words as `StrOptions.__str__`
    writes them: the names' reprs in the order of the Python set it holds."""
    var b = msel_b()
    var many = py_type(scoring_in)
    if many is b.list or many is b.tuple or many is b.set or many is b.dict:
        var names = py_call(b.list, py_call(b.set, py_call(b.list, context["family_msel_scorers"])))
        var shown = String("{")
        for i in range(len(names)):  # driver-loop: over the scorer names (the refusal's words, once)
            if i > 0:
                shown += ", "
            shown += family_repr(names[i])
        mx_raise_obj(_invalid_parameter_class(context),
                     PythonObject("The 'scoring' parameter of " + caller + " must be a str among " + shown
                                  + "}, a callable or None. Got " + family_repr(scoring_in) + " instead."))


def _train_sizes(requested: PythonObject, n_max: Int, context: PythonObject) raises -> List[Int]:
    """scikit-learn 1.9's `_translate_train_sizes(train_sizes, n_max)`
    (model_selection/_validation.py 2114-2179), over the admitted scalars:
    an empty list is NumPy's reduction words (`np.min` of a zero-size
    array); any float makes every value a fraction (np.asarray's float
    dtype), all in (0, 1] or the fractions words with min and max as `%f`,
    then int(fraction * n_max) clipped to [1, n_max]; integers all in
    (0, n_max] or the absolute words with min and max; the unique sizes,
    sorted, with the RuntimeWarning when duplicates were dropped. Lane
    mf-r9b (each value was refused alone in the absolute words before, and
    an empty list ran no fit).

    UNPACK here (each value admitted, then read as a Float64 fraction or an
    Int count), the translation in the typed RUN
    (bindings/msel_search_stats_run.mojo `msel_train_sizes_run`, moved there
    unchanged by lane FW-MS, wave 6), PACK the refusal words and the warning."""
    var b = msel_b()
    var count = len(requested)
    if count == 0:
        raise Error("ValueError: zero-size array to reduction operation minimum which has no identity")
    var values = Python.list()
    var fractions = False
    for i in range(count):  # small-loop(the requested train sizes, admitted once)
        var s = _search_scalar(requested[i], "train_sizes", context)
        fractions = fractions or py_type(s) is b.float
        _ = py_call(values.append, s)
    # Each admitted Python number read once into its typed word (any float makes every value a fraction).
    var floats = List[Float64]()
    var counts = List[Int]()
    if fractions:
        floats = List[Float64](capacity=count)
        var unconverted = False
        for i in range(count):  # small-loop(the requested train sizes: float())
            try:
                floats.append(Float64(py=family_call(b.float, values[i])))
            except:
                # An int beyond float range (the one admitted number float() refuses). The words and their order
                # are the old door's, which converted only Python's min and max before the bounds check: the
                # reductions over the Python numbers (exact int / float comparison) run on this refusal path only
                # (audit AMS, wave 6: the typed read raised OverflowError where an infinite float beside the
                # int made the old door raise the fractions ValueError).
                unconverted = True
                floats.append(0.0)
        if unconverted:
            var low = Float64(py=family_call(b.float, family_call(b.min, values)))  # the old door's OverflowError
            var high = Float64(py=family_call(b.float, family_call(b.max, values)))
            if low <= 0.0 or high > 1.0:
                var bound_fmt = PythonObject("%f")
                raise Error("ValueError: train_sizes has been interpreted as fractions of the maximum number of"
                            + " training samples and must be within (0, 1], but is within ["
                            + String(py=family_call(msel_op("mod"), bound_fmt, PythonObject(low))) + ", "
                            + String(py=family_call(msel_op("mod"), bound_fmt, PythonObject(high))) + "].")
            for i in range(count):  # small-loop(the requested train sizes: the old door's per-value float())
                _ = family_call(b.float, values[i])  # raises at the int beyond float range, as the old loop did
            raise Error("OverflowError: int too large to convert to float")
    else:
        counts = List[Int](capacity=count)
        for i in range(count):  # small-loop(the requested train sizes: int())
            counts.append(msel_int(values[i]))
    var got = msel_train_sizes_run(fractions, floats, counts, n_max)
    if got.status == MSEL_TRAIN_SIZES_FRACTIONS:
        var fmt = PythonObject("%f")
        raise Error("ValueError: train_sizes has been interpreted as fractions of the maximum number of training"
                    + " samples and must be within (0, 1], but is within ["
                    + String(py=family_call(msel_op("mod"), fmt, PythonObject(got.low))) + ", "
                    + String(py=family_call(msel_op("mod"), fmt, PythonObject(got.high))) + "].")
    if got.status == MSEL_TRAIN_SIZES_ABSOLUTE:
        raise Error("ValueError: train_sizes has been interpreted as absolute numbers of training samples and"
                    + " must be within (0, " + String(n_max) + "], but is within [" + String(got.low_count) + ", "
                    + String(got.high_count) + "].")
    var sizes = got.sizes.copy()  # a few words; the field is not moved out of its struct (AGENTS.md part 6)
    if len(sizes) < count:
        msel_warn("Removed duplicate entries from 'train_sizes'. Number of ticks will be less than the size of"
                  + " 'train_sizes': " + String(len(sizes)) + " instead of " + String(count) + ".",
                  b.RuntimeWarning, context)
    return sizes^


def msel_learning_curve(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`learning_curve(estimator, X, y, groups, train_sizes, cv, scoring,
    n_jobs, shuffle, random_state, error_score, return_times)`."""
    var b = msel_b()
    var estimator = args[0]
    # One scorer (`_one_scorer_check`), in validate_params' signature order:
    # scoring comes before n_jobs, shuffle, random_state and error_score.
    _one_scorer_check("learning_curve", args[6], context)
    _ = msel_unit_jobs(args[7], args[10], "learning_curve", context)  # n_jobs and error_score words
    var shuffle = msel_flag_truth(args[8], context)
    var seed = _search_seed(args[9], context)
    var return_times = msel_flag_truth(args[11], context)
    var got = msel_cv_folds(estimator, args[1], args[2], args[5], args[3], False, context)
    var x = got[0]
    var y = got[1]
    var folds = got[2]
    var nf = len(folds)
    # scikit-learn 1.9 learning_curve (model_selection/_validation.py 2035-2036):
    # n_max_training_samples is the FIRST fold's train size; a larger size of
    # a shorter fold takes all its rows (`train[:n]`, clamped below). Lane
    # mf-r9b: the minimum over folds before.
    var n_max = Int(py=folds[0][0].size)
    var sizes = _train_sizes(msel_parameter_values(args[4], context), n_max, context)
    var orders = Python.list()
    if shuffle:
        # ONE program for every fold (lane vdf-scope-cv, 2026-11-24): fold f's
        # draw is a `permute` stage (the draws in fold order, as
        # `permutation_rows` made them) and `take_rows64` gathers the fold's
        # train rows by it on the device (TAB[IDX[i]], the word the helper
        # table's `gather_i64` gave); every fold's order is read back once.
        # Was: the permutations read back, then one helper-table gather per
        # fold (its device twin uploaded the train rows and the permutation and
        # downloaded the order, per fold). Same draws, same rows, same order:
        # no bit changes. The train rows go in as int32 words (the arena's
        # word; the permutation is int32 too), narrowed by the typed parallel
        # conversion, which refuses a row past int32 in its own words.
        var rng = MselRng(seed, context)
        var prog = MetricDoorProg()
        var trains = List[PythonObject]()
        var outs = List[Int]()
        for f in range(nf):  # driver-loop: over folds (stages of the one program)
            var tr = msel_index_i64(folds[f][0], context)
            var size = Int(py=folds[f][0].size)
            var drawn = rng.permute_stage(prog, size)
            var w = -1
            if size > 0:
                var narrow = msel_new(size, "<i4", context)
                if not admitted_convert_vector(msel_addr(tr), "<i8", msel_addr(narrow), "<i4", size):
                    raise Error("TypeError: learning_curve train rows are not int64 row indices")
                _ = tr  # keep the Python object alive through the native call above
                var table = prog.put_temp(narrow)  # this call's narrowed rows: pinned until the run, never kept resident (lane vdf-xm-wire2)
                var slot = prog.alloc(2 * size)
                w = prog.want(slot, 2 * size)
                prog.stage("take_rows64", size, [table, drawn, w])
            trains.append(tr)
            outs.append(w)
        var arena = metric_door_run(prog, PythonObject(None), context)
        var base = arena.base()
        for f in range(nf):  # driver-loop: over folds (one copy of its order out of the arena each)
            if outs[f] < 0:
                _ = py_call(orders.append, trains[f])
                continue
            var size = Int(py=trains[f].size)
            var out = msel_new(size, "<i8", context)
            unsafe_memcpy(dest=msel_p64(out), src=FAMILY_I64P(unsafe_from_address=base + 4 * outs[f]), count=size)
            _ = out  # keep the Python object alive through the native copy above
            _ = py_call(orders.append, out)
        # The copied offsets are raw addresses into the arena: keep it (and
        # the program's pins) through the last copy.
        _ = arena^
        _ = prog^
    else:
        for f in range(nf):  # driver-loop: over folds
            _ = py_call(orders.append, msel_index_i64(folds[f][0], context))
    var scoring = args[6]
    var error_score = args[10]
    # Every (train size, fold) is one given fold of the carrier, size-major,
    # so the results keep the old order (sklearn's fold-major units reshaped
    # to the same (sizes, folds) blocks).
    var unit_folds = Python.list()
    for si in range(len(sizes)):  # driver-loop: over train sizes
        for f in range(nf):  # driver-loop: over folds
            var take = min(sizes[si], Int(py=orders[f].size))  # `train[:n]` of a shorter fold: all its rows
            _ = py_call(unit_folds.append, Python.tuple(msel_slice_i64(orders[f], 0, take, context), folds[f][1]))
    var tr_s = List[Float64]()
    var te_s = List[Float64]()
    var ft = List[Float64]()
    var st = List[Float64]()
    # THE ONE TYPED SEARCH RUN (lane mf-msel5, bindings/msel_cv_door.mojo
    # `msel_cv_by_search`): the size-major units as one candidate's given
    # folds (each size's train rows the fold's first `size` of its order),
    # one gathered test block per fold (the RUN's `_same_rows`), the units'
    # fit and test-score seconds. Lane mf-r9b: the only route (one scorer,
    # `_one_scorer_check`; the kind refuses what it does not fit in its words).
    var by = msel_cv_by_search(estimator, x, y, unit_folds, scoring, args[7], error_score, True, False,
                               PythonObject(None), False, 0, 0, context)
    var te_by = by["test"][0]
    var tr_by = by["train"][0]
    var ft_by = by["fit_time"]
    var st_by = by["score_time"]
    for u in range(len(unit_folds)):  # driver-loop: over size x fold units (results only)
        tr_s.append(Float64(py=tr_by[u]))
        te_s.append(Float64(py=te_by[u]))
        ft.append(Float64(py=ft_by[u]))
        st.append(Float64(py=st_by[u]))
    var out = Python.list()
    _ = py_call(out.append, msel_i64_list(sizes, context))
    _ = py_call(out.append, msel_f64_block(tr_s, len(sizes), nf, context))
    _ = py_call(out.append, msel_f64_block(te_s, len(sizes), nf, context))
    if return_times:
        _ = py_call(out.append, msel_f64_block(ft, len(sizes), nf, context))
        _ = py_call(out.append, msel_f64_block(st, len(sizes), nf, context))
    return py_call(b.tuple, out)


# ---------------------------------------------------------------- permutation_test_score


def _y_free(splitter: PythonObject, context: PythonObject) raises -> Bool:
    """`_y_free(splitter)`: its split cannot read y and draws the same folds
    on every call."""
    var b = msel_b()
    var t = py_type(splitter)
    var fixed: List[String] = ["LeaveOneGroupOut", "LeavePGroupsOut", "TimeSeriesSplit", "LeaveOneOut", "LeavePOut",
                                "PredefinedSplit", "_IterableCV"]
    for i in range(len(fixed)):  # driver-loop: over the y-free splitter classes
        if t is msel_cls(fixed[i], context):
            return True
    if t is msel_cls("KFold", context) or t is msel_cls("GroupKFold", context):
        var seeded = msel_is_integral(msel_field(splitter, "random_state", context), context)
        return not msel_flag_truth(msel_field(splitter, "shuffle", context), context) or seeded
    if t is msel_cls("ShuffleSplit", context) or t is msel_cls("GroupShuffleSplit", context):
        return msel_is_integral(msel_field(splitter, "random_state", context), context)
    return False


def _perm_base(y: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_NativePermutation._base(y)`: y as the definition's first
    `mean_score` array (int32 or float32), or None."""
    var b = msel_b()
    var array_mod = native_loaded_module("array")
    msel_admit(y, context)
    if py_type(y) is b.list or py_type(y) is b.tuple:
        var kinds = py_call(b.set, py_call(b.map, b.type, y))
        var code = String("")
        var dtype = String("")
        var ints = py_call(b.set, Python.tuple(b.int, b.bool))
        if len(kinds) > 0 and msel_truth(py_call(kinds.issubset, ints)):
            code = "i"
            dtype = "<i4"
        elif len(kinds) == 1 and py_contains(kinds, b.float):
            code = "f"
            dtype = "<f4"
        else:
            return PythonObject(None)
        var store = msel_try(array_mod.array, Python.tuple(PythonObject(code), y), b.OverflowError, context)
        if msel_missed(store, context):
            return PythonObject(None)
        return classical_wrap_array(store, Python.tuple(len(store)), dtype, "C", context)
    var a = msel_try_materialize(y, "y", Python.tuple(b.TypeError, b.ValueError), context)
    if msel_missed(a, context):
        return PythonObject(None)
    if Int(py=a.ndim) != 1 or Int(py=a.size) < 1:
        return PythonObject(None)
    var d = String(py=a.dtype)
    if d == "<f2" or d == "<f4" or d == "<f8":
        return admit_family(a, 1, "y", context).array
    if d == "<i4":
        return a
    if d == "<i8" or d == "<u1" or d == "<u4":
        var narrow = msel_new(Int(py=a.size), "<i4", context)
        # The typed parallel conversion (core/admitted_convert.mojo), not a
        # py_call into the base binding's cast_elements; a label outside
        # int32 is the conversion's refusal, which keeps the labels as they are.
        try:
            if not admitted_convert_vector(msel_addr(a), d, msel_addr(narrow), "<i4", Int(py=a.size)):
                return PythonObject(None)
        except:
            return PythonObject(None)
        _ = a  # keep the Python object alive through the native calls above
        _ = narrow  # keep the Python object alive through the native calls above
        return narrow
    if d == "<i2" or d == "<u2" or d == "<i1":
        var store = family_call(array_mod.array, PythonObject("i"), a._mv)
        return classical_wrap_array(store, Python.tuple(len(store)), "<i4", "C", context)
    return PythonObject(None)


def _mean_test(estimator: PythonObject, x: PythonObject, y: PythonObject, folds: PythonObject, scoring: PythonObject,
               jobs: Int, targets: Int, context: PythonObject) raises -> Float64:
    """`_row_means([cross_validate(...)['test_score']])[0]`: the mean of the
    folds' test scores.

    THE ONE TYPED SEARCH RUN (lane mf-msel5c): the folds are the carrier
    search's given folds (`msel_cv_by_search`, error_score nan as
    scikit-learn's permutation_test_score scores them; n_jobs the call's
    bound), fitted and scored by the search kind's RUN. Lane mf-r9b: the
    only route (what the kind does not fit is refused there in its words).
    THE TARGETS (lane typed-core-L8 wave 5): with `targets` (a permuted-targets
    descriptor, core/msel_search_run.mojo) the same RUN then searches every
    permuted target and writes their means into the descriptor's buffer."""
    var one = List[List[Float64]]()
    var by = msel_cv_by_search(estimator, x, y, folds, scoring, PythonObject(jobs), PythonObject(_nan()), False,
                               False, PythonObject(None), False, targets, 0, context)
    var te = by["test"][0]
    var values = List[Float64](capacity=len(te))
    for i in range(len(te)):  # driver-loop: over the folds (their test scores, once per call)
        values.append(Float64(py=te[i]))
    one.append(values^)
    return msel_row_means(one)[0]


def _nan() -> Float64:
    return Float64(0.0) / Float64(0.0)


struct _GroupOrder(Movable):
    """`_NativePermutation._group_order`: the groups in sorted-group order as the permuted targets' draws read
    them (core/msel_search_run.mojo THE TARGETS: GROUP_KEY .. GROUP_INVERSE). The int32 words are host Arrays
    this call owns; `m` the group count."""
    var codes: PythonObject
    var order: PythonObject
    var offsets: PythonObject
    var inverse: PythonObject
    var m: Int

    def __init__(out self):
        """No groups (m 0)."""
        self.codes = PythonObject(None)
        self.order = PythonObject(None)
        self.offsets = PythonObject(None)
        self.inverse = PythonObject(None)
        self.m = 0

    def __init__(out self, groups: PythonObject, n: Int, context: PythonObject) raises:
        """One program over the groups' codes: the group-sorted rows and the m + 1 group offsets, then each row's
        position in that order (the inverse), read back as int32 words."""
        var gc = MselGroups(groups, n, "groups", context)
        var m = gc.m
        var prog = MetricDoorProg()
        var key = prog.put_temp(gc.codes)  # this call's group codes: never kept resident (lane vdf-xm-wire2)
        var off_slot = prog.alloc(m + 1)
        var off = prog.want(off_slot, m + 1)
        var ordr_slot = prog.alloc(n)
        prog.stage("group_sort", 1, [key, n, m, off, ordr_slot])
        var off2 = prog.alloc(n + 1)
        var inv_slot = prog.alloc(n)
        prog.stage("group_sort", 1, [ordr_slot, n, n, off2, inv_slot])
        var w_ord32 = prog.want(ordr_slot, n)
        var w_inv32 = prog.want(inv_slot, n)
        var arena = metric_door_run(prog, PythonObject(None), context)
        var base = arena.base()
        # Locals first, the fields last (no field of `self` is read before every field is set).
        var order = msel_new(n, "<i4", context)
        var inverse = msel_new(n, "<i4", context)
        var offsets = msel_new(m + 1, "<i4", context)
        unsafe_memcpy(dest=FAMILY_I32P(unsafe_from_address=msel_addr(order)),
                      src=FAMILY_I32P(unsafe_from_address=base + 4 * w_ord32), count=n)
        unsafe_memcpy(dest=FAMILY_I32P(unsafe_from_address=msel_addr(inverse)),
                      src=FAMILY_I32P(unsafe_from_address=base + 4 * w_inv32), count=n)
        unsafe_memcpy(dest=FAMILY_I32P(unsafe_from_address=msel_addr(offsets)),
                      src=FAMILY_I32P(unsafe_from_address=base + 4 * off), count=m + 1)
        # The raw source addresses point into this arena: keep it through the copies above.
        _ = arena^
        _ = prog^
        self.codes = gc.codes
        self.order = order
        self.offsets = offsets
        self.inverse = inverse
        self.m = m


# TOMBSTONE: `_group_sizes` / `_group_index` (permutation_test_score's per-permutation group draw: one door program
# and one int64 row Array per permutation, then a resident gather of y) and `_group_order`'s int64 rows, inverse and
# Python list of group sizes deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at d8227f9461. The
# same draws run on demand in the search RUN (core/msel_search_run.mojo `_target_rows`).


def _splitter_draws(spec: MselSplitSpec) -> Bool:
    """Whether a split of `spec` draws from its seed: the KFold family when it shuffles, the shuffle family and the
    repeated splitters (bindings/msel_split_spec_unpack.mojo reads the seed for exactly these)."""
    var kind = spec.kind
    if (kind == MSEL_SPEC_KFOLD or kind == MSEL_SPEC_STRATIFIED_KFOLD or kind == MSEL_SPEC_GROUP_KFOLD
            or kind == MSEL_SPEC_STRATIFIED_GROUP_KFOLD):
        return spec.shuffle
    return (kind == MSEL_SPEC_SHUFFLE or kind == MSEL_SPEC_GROUP_SHUFFLE or kind == MSEL_SPEC_STRATIFIED_SHUFFLE
            or kind == MSEL_SPEC_REPEATED_KFOLD or kind == MSEL_SPEC_REPEATED_STRATIFIED_KFOLD)


def msel_permutation_test_score(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`permutation_test_score(estimator, X, y, groups, cv, n_permutations,
    n_jobs, random_state, verbose, scoring, fit_params, params)`.

    UNPACK -> ONE search RUN -> PACK (lane typed-core-L8 wave 5): the base
    target's search and every permutation's search are one carrier fit
    (`_mean_test` with THE TARGETS descriptor, core/msel_search_run.mojo):
    each permutation's rows are drawn there on demand by the program this
    door ran per permutation, its target gathered natively, and its folds
    are the base folds (a splitter whose folds do not read y, `_y_free`) or
    the splitter's folds over that permuted target (its `MselSplitSpec`,
    read once here). Before, every permutation was its own UNPACK, carrier
    search and PACK."""
    var b = msel_b()
    var estimator = args[0]
    var y = args[2]
    var groups = args[3]
    var cv = args[4]
    var jobs = msel_unit_jobs(args[6], PythonObject(_nan()), "permutation_test_score", context)
    var n_permutations = msel_int(_search_scalar(args[5], "n_permutations", context))
    var random_state = _search_seed(args[7], context)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var base = Optional[PythonObject]()
    # admission of the helper table the permutations' draws use
    _ = msel_helpers_key(context)
    if not msel_sabotage():
        base = py_present(_perm_base(y, context))
        if Bool(base) and Int(py=base.value().size) < 2:
            base = Optional[PythonObject]()
    if not base:
        # The definition's y (label objects `_perm_base` cannot hold, a 2-D or one-row y, the sabotage arm): y
        # flattened, materialized and cast ONCE by its first value's kind, then permuted by the same native draws
        # as every other y (lane typed-core-L8 wave 4g; was a Python list rebuilt per permutation through
        # `map(getattr(y, "__getitem__"), perm)` / `__setitem__` and one materialize-and-cast per permutation).
        base = _definition_base(y, context)
    var x = msel_materialize(args[1], "X", context)
    var sc = msel_get_scorer(args[9], context)
    var n = Int(py=base.value().size)
    var folds0 = msel_cv_folds(estimator, x, base.value(), cv, groups, False, context)[2]
    var count = max(n_permutations, 0)
    # THE TARGETS descriptor (core/msel_search_run.mojo MSEL_TARGETS_*), its buffers and pins, alive to the PACK.
    var words = List[Int](length=MSEL_TARGETS_WORDS, fill=0)
    var means = List[Float64](length=max(count, 1), fill=0.0)
    var seeds = List[Int]()
    var spec = MselSplitSpec()
    var pin = MselRoutePin()
    var order = _GroupOrder()
    if count > 0:
        # The permutations' seed: `MselRng`'s (None draws eight bytes from the operating system once per call).
        var rng = MselRng(random_state, context)
        if groups is not None:
            order = _GroupOrder(groups, n, context)
        # The splitter, resolved once (`check_cv(cv, y, classifier)`, as every permutation's split resolved it):
        # a splitter whose folds do not read y keeps the base folds for every permutation (an integer or None cv
        # of a regressor resolves to an unshuffled KFold: the same folds the door redrew per permutation before);
        # any other is read once into its spec and redraws its folds over each permuted target.
        var splitter = msel_cv_splitter(estimator, base.value(), cv, False, context)
        if _y_free(splitter, context):
            pin = msel_split_route(context, True)
        else:
            if not msel_split_spec_read(splitter, context, spec, pin, True):
                raise Error("RuntimeError: permutation_test_score invariant: a splitter whose folds read y is not"
                            + " one of the sixteen splitters (msel_cv_folds split it above)")
            words[MSEL_TARGETS_SPEC] = Int(UnsafePointer(to=spec))
            if _splitter_draws(spec) and msel_field(splitter, "random_state", context) is None:
                # An unseeded splitter drew a new seed for each permutation's split: one seed per permutation,
                # derived natively from the seed its spec drew (`msel_mix_seed`, a repeated splitter's rule).
                seeds = List[Int](length=count, fill=0)
                for t in range(count):  # driver-loop: over the permutations (one seed word each, no Python)
                    seeds[t] = msel_mix_seed(spec.seed.value, t)
                words[MSEL_TARGETS_SEEDS] = Int(seeds.unsafe_ptr())
        words[MSEL_TARGETS_COUNT] = count
        words[MSEL_TARGETS_N] = n
        words[MSEL_TARGETS_SEED] = Int(rng.seed)
        words[MSEL_TARGETS_ROUTE] = Int(UnsafePointer(to=pin.route))
        words[MSEL_TARGETS_MEANS] = Int(means.unsafe_ptr())
        if groups is not None:
            words[MSEL_TARGETS_GROUPS] = order.m
            words[MSEL_TARGETS_GROUP_KEY] = msel_addr(order.codes)
            words[MSEL_TARGETS_GROUP_ORDER] = msel_addr(order.order)
            words[MSEL_TARGETS_GROUP_OFFSETS] = msel_addr(order.offsets)
            words[MSEL_TARGETS_GROUP_INVERSE] = msel_addr(order.inverse)
    # THE TARGETS' Y PIN (core/msel_search_run.mojo MSEL_TARGETS_Y_PIN; audit A8): one reference, lent to each
    # permuted target's resident y copy for that target's folds (one upload per permutation, as each old
    # per-permutation carrier pinned its own y) and back after it (the RUN drops every copy, failed free or not:
    # `arena_scope_release`), so it is returned here once. Once per call.
    var y_lender = Python.list()
    var y_token = 0
    if count > 0:
        y_token = member_pin_take(y_lender, 1)
        words[MSEL_TARGETS_Y_PIN] = y_token
    var score: Float64 = 0.0
    try:
        score = _mean_test(estimator, x, base.value(), folds0, sc, jobs,
                           Int(words.unsafe_ptr()) if count > 0 else 0, context)
    finally:
        if y_token != 0:
            member_pin_return(y_token, 1)
    _ = y_lender
    if count == 0 and groups is not None:
        # The old door built the group order after the base search whatever n_permutations was, so a groups
        # argument its codes refuse was refused with no permutation too (audit A8: nothing it refused is
        # accepted). The admission alone, no program: nothing reads the order.
        _ = MselGroups(groups, n, "groups", context)
    # keep-alive: the RUN read these through the descriptor's addresses
    _ = len(words)
    _ = len(seeds)
    _ = spec.kind
    _ = pin.route.ranges
    _ = order.m
    var perm_scores = List[Float64](capacity=count)
    for t in range(count):  # driver-loop: over the permutations (their means, read back once)
        perm_scores.append(means[t])
    _ = len(means)
    return Python.tuple(PythonObject(score), msel_f64_list(perm_scores, context),
                        PythonObject(msel_pvalue(perm_scores, score, n_permutations)))


# TOMBSTONE: `_permutation_definition` (permutation_test_score's per-permutation Python list route: y rebuilt by
# `map(getattr(y, "__getitem__"), perm)` / `__setitem__` per permutation and group) deleted 2026-12-04 by lane
# typed-core-L8 wave 4g; code recoverable at 2917af4989. Its y now enters the native route once (`_definition_base`).


def _definition_base(y: PythonObject, context: PythonObject) raises -> PythonObject:
    """The definition's y as the native route's base: flattened, materialized, and cast once to float32 when its
    first value is a float, else int32 (`Array.from_list`'s kinds, as the definition's `mean_score` cast it per
    permutation)."""
    var b = msel_b()
    var yv = msel_flatten(y, context)
    var first = _search_scalar(yv[0], "y", context)
    var dtype = String("<f4") if py_type(first) is b.float else String("<i4")
    return _cast(msel_materialize(yv, "y", context), dtype, context["family_msel_resident_context"])
