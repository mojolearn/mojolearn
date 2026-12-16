# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ITERATIVEIMPUTER OVER A META-ESTIMATOR (lane w33-iterimp, 2026-12-12; core/meta_admit_select.mojo `_admit_iterimp`
THE NESTED META, x_prep/meta_iterimp_owner.mojo): IterativeImputer(estimator=Pipeline([("scale", StandardScaler()),
("lr", LinearRegression())]), max_iter=1, random_state=0) was refused ITERIMP_NESTED_META; each imputation step's state
is now a Pipeline state made from the imputer plan's own copy of the Pipeline's plan and refitted on that step's rows.

THE DATA AND THE ANSWER, BY HAND (5 x 2, x1 = 2 x0, one missing entry):

    x0 = 1 2 3 4 5        x1 = NaN 4 6 8 10

  initial imputation (initial_strategy 'mean'): x1[0] = (4 + 6 + 8 + 10) / 4 = 7
  round 1, imputation_order 'ascending' (skip_complete=False: both features, x0 first, it has no missing entry): the
    x0 step fits and predicts nothing; the x1 step fits the Pipeline on the rows where x1 is observed (X = x0 rows 1-4
    = 2 3 4 5, y = 4 6 8 10): StandardScaler then LinearRegression is the exact line y = 2 x0 (an affine scaling of X
    leaves a least-squares fit's predictions unchanged), so x1[0] = 2 * 1 = 2
  transform(X) runs the fitted steps again on X: [[1, 2], [2, 4], [3, 6], [4, 8], [5, 10]]

  unit 0  fit, then transform: x1[0] is 2 within 1e-4 (float32 solves), every observed entry word for word as given
  unit 1  clone (the settings hand-over: the imputer made again by name, a fresh copy of the Pipeline's plan) fitted
          on the same X transforms to unit 0's words exactly (same code, same inputs)
  unit 2  the state blob (every adapter's pickle) of the fitted imputer loads back to a fitted IterativeImputer whose
          transform is the saved state's word for word (its step states are Pipeline states, saved and loaded through
          their own walk: core/member_meta_archive.mojo `_iterimp_step_plan`, wave33-core-causes.md item C)

  units 3-5 (lane w35-core, THE NESTED SEARCH; wave33-core-causes.md D, was refused "a search is not taken as the
          nested estimator of this meta-estimator"): the same three with estimator=GridSearchCV(LinearRegression(),
          {"fit_intercept": [True]}, cv=2), admitted again at EVERY imputation step on that step's rows
          (model_selection/meta_admit_search.mojo `meta_iterimp_renew_v1`). By hand: each step's search fits one
          candidate on 2-fold splits and refits it on the step's rows; the x1 step's rows are the exact line y = 2 x0,
          so its refit predicts x1[0] = 2 (the initial mean was 7), within 1e-4 (float32 solves); clone and state
          blob as units 1 and 2. The search handle is freed right after the imputer is made: the imputer HOLDS it
          (core/meta_words.mojo `meta_iterimp_renews`), so every step's admission still reads it.
          Fail-proof: restore the refusal (`meta_nested_of_handle` without search_ok in `_admit_iterimp`): construction
          is refused; drop the hold: the steps' admission reads a freed search.
  unit 6  (lane w35-core, THE NESTED CV SPLITTER; wave33-core-causes.md D, second item: the spec had no holder and
          leaked once per construction) IterativeImputer(estimator=RidgeCV(cv=KFold(n_splits=2)), max_iter=1): the
          imputer plan's word 1 names its own entry, whose plan holds the minted spec as RidgeCV's cv word 3 (minus
          its handle); a copy of the plan (`meta_nested_of_plan`, a search candidate's) holds ANOTHER spec (minted for
          it, released with it: one owner each). By hand, the x1 step: RidgeCV's alphas (0.1, 1, 10) scored on KFold(2)
          of x0 = 2 3 4 5, y = 4 6 8 10 (an exact line, so every fold scores the smallest alpha best); the refit at
          alpha 0.1 has slope Sxy / (Sxx + alpha) = 10 / 5.1 about mean x0 3.5 and mean y 7, so
          x1[0] = 7 - 2.5 x 10 / 5.1 = 2.0980392 (within 1e-4); every observed entry as given.

  unit 7  (lane w37-audit, THE CARRIED FIT: set_params of a FITTED meta-estimator then save, load, transform)
          IterativeImputer(estimator=GridSearchCV(Pipeline([scale, lr]), {"lr__fit_intercept": [True]}, cv=2),
          max_iter=1): each step admits the search again (its own plan store entry, owning the Pipeline candidates'
          entries), fitted; set_params(max_iter=1) carries the steps into a new state (core/member_host_params.mojo);
          the old state is freed with them before: its step entries went at its FREE and its own entry at once, under the
          carried steps, so the state blob's walk into a step's best_estimator_ Pipeline read a freed entry. Now the
          entries go WITH the steps (x_prep/meta_iterimp_owner.mojo `_save_export` / `_import`) and the old own entry is
          adopted by the new one (ensemble/meta_admit.mojo `meta_admit_carry`). By hand: transform after set_params,
          and after the blob is loaded with the imputer freed, is unit 0's answer (x1[0] = 2 within 1e-4).
  unit 8  (lane w37-audit, every carrier) Pipeline([("a", Pipeline([("b", Pipeline([scale, lr]))]))]) fitted on
          x0 = 1..5, y = 2 x0; set_params(verbose=False) carries the fit; the carried "a" state's own nested plan names
          the OLD innermost copy, which went with the old entry. By hand: predict after set_params, and after the
          blob is loaded with the Pipeline freed, is 2 4 6 8 10 within 1e-4 (an exact line).
          Fail-proof (both): restore `seam_meta_admit_release(plan)` for a carried fit: the blob save reads a freed
          entry and is refused (or reads another state's entry).
  unit 9  (lane w60a-live-state, THE LOADED SEARCH: a loaded IterativeImputer(GridSearchCV) fitted again) unit 5's
          state blob of the fitted imputer, loaded with the imputer freed, is FITTED again on the same X, then cloned
          and the clone fitted: each step admits the search again from its STATE, which the load made and the loaded
          imputer holds and owns (core/member_meta_archive.mojo `_construct`, `meta_children_adopt`; the blob writes
          the held search with its grid, `_save_template`). Both transform to the first fit's words exactly (same
          code, same inputs). Was refused "the search given to this IterativeImputer was freed": the load freed the
          search it made. Fail-proof: free the load's children again in `_construct`: the refit is refused.

The Pipeline's step handles and the Pipeline handle are freed right after the imputer is made (the imputer holds its
own copies, capi/mojolearn_core.h THREADS). PARALLEL PLAN: the ten units are independent across the host cores
(`check_cases`), each with its own states.
"""
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_fit, pb_call, f64s, pb_clone, pb_state_save, pb_state_load,
)
from checks.native_tests.parity_b_common import pb_grid  # lane w35-core: the search's grid
from checks.native_tests.parity_b_common import pb_set_params  # lane w37-audit: units 7, 8
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL
from core.meta_iterimp_words import II_OWNER_STORE  # unit 6
from ensemble.ensemble_member import meta_plan_wrapped  # unit 6
from ensemble.meta_admit import meta_nested_of_plan, meta_nested_release  # unit 6
from core.member_state_table import member_state_find
from core.member_host_params import member_host_class
from std.testing import TestSuite

comptime N = 5
comptime D = 2


def _x() -> List[Float32]:
    var nan = Float32(0.0) / Float32(0.0)
    var x: List[Float32] = [1.0, nan, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0, 5.0, 10.0]
    return x^


def _imputer() raises -> Int:
    """IterativeImputer(estimator=Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())]), max_iter=1,
    random_state=0), unfitted; the Pipeline and its steps freed before it is used."""
    var scale = pb_new0(String("StandardScaler"))
    var lr = pb_new0(String("LinearRegression"))
    var pipe = 0
    var imp = 0
    try:
        var pkw = Kw()
        var steps: List[Int] = [scale, lr]
        pkw.put_estimators(String("steps"), [String("scale"), String("lr")], steps)
        pipe = pb_new(String("Pipeline"), pkw)
        var ikw = Kw()
        ikw.put_estimator(String("estimator"), pipe)
        ikw.put_int(String("max_iter"), 1)
        ikw.put_int(String("random_state"), 0)
        imp = pb_new(String("IterativeImputer"), ikw)
    finally:
        if pipe != 0:
            pb_free(pipe)
        pb_free(lr)
        pb_free(scale)
    return imp


def _search_imputer() raises -> Int:
    """IterativeImputer(estimator=GridSearchCV(LinearRegression(), {"fit_intercept": [True]}, cv=2), max_iter=1,
    random_state=0), unfitted; the regressor and the search freed before it is used (the imputer holds the search)."""
    var lr = pb_new0(String("LinearRegression"))
    var gs = 0
    var imp = 0
    try:
        var gkw = Kw()
        gkw.put_estimator(String("estimator"), lr)
        gkw.put_int(String("cv"), 2)
        gs = pb_new(String("GridSearchCV"), gkw)
        var flags = List[SchemaValue]()
        flags.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
        pb_grid(gs, 0, String("fit_intercept"), flags)
        var ikw = Kw()
        ikw.put_estimator(String("estimator"), gs)
        ikw.put_int(String("max_iter"), 1)
        ikw.put_int(String("random_state"), 0)
        imp = pb_new(String("IterativeImputer"), ikw)
    finally:
        if gs != 0:
            pb_free(gs)
        pb_free(lr)
    return imp


def _transform(handle: Int) raises -> List[Float64]:
    return f64s(pb_call(handle, String("transform"), _x(), N, D)[0])


def _same(label: String, want: List[Float64], got: List[Float64]) raises:
    require(len(want) == N * D and len(got) == N * D, label + ": " + String(len(got)) + " words, expected "
        + String(N * D))
    for k in range(N * D):  # small-loop(oracle: one 5 x 2 result)
        require(got[k] == want[k], label + ": word " + String(k) + " is " + String(got[k]) + ", expected "
            + String(want[k]))


def _cv_case() raises:
    """Unit 6 (module note)."""
    var kfold_kw = Kw()
    kfold_kw.put_int(String("n_splits"), 2)
    var kfold = pb_new(String("KFold"), kfold_kw)
    var ridge = 0
    var imp = 0
    try:
        var rkw = Kw()
        rkw.put_estimator(String("cv"), kfold)
        ridge = pb_new(String("RidgeCV"), rkw)
        var ikw = Kw()
        ikw.put_estimator(String("estimator"), ridge)
        ikw.put_int(String("max_iter"), 1)
        ikw.put_int(String("random_state"), 0)
        imp = pb_new(String("IterativeImputer"), ikw)
    finally:
        if ridge != 0:
            pb_free(ridge)
        pb_free(kfold)  # the spec was minted at construction: the splitter may go
    try:
        var plan = member_state_find(imp)[].plan.copy()
        var store = Int(plan.params[II_OWNER_STORE])
        require(store != 0, "IterativeImputer(RidgeCV(cv=KFold)): the plan names no entry of its own")
        var foreign = 1
        var held = meta_plan_wrapped(store, foreign)
        require(foreign == 0 and len(held.params) > 3 and held.params[3] < 0.0,
                "IterativeImputer(RidgeCV(cv=KFold)): its entry's RidgeCV words hold no minted cv spec at word 3")
        var copy = meta_nested_of_plan(plan.copy())
        var copy_held = meta_plan_wrapped(Int(copy.plan.params[II_OWNER_STORE]), foreign)
        var own_spec = copy_held.params[3] < 0.0 and copy_held.params[3] != held.params[3]
        meta_nested_release(copy)
        require(own_spec, "IterativeImputer(RidgeCV(cv=KFold)): a copy of the plan shares the source's cv spec")
        pb_fit(imp, _x(), N, D, List[Float32]())
        var got = _transform(imp)
        var by_hand: List[Float64] = [1.0, 7.0 - 2.5 * 10.0 / 5.1, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0, 5.0, 10.0]
        require(len(got) == N * D, "IterativeImputer(RidgeCV(cv=KFold)): " + String(len(got)) + " words")
        for k in range(N * D):  # small-loop(oracle: one 5 x 2 result)
            if k == 1:
                require(abs(got[k] - by_hand[k]) <= 1e-4, "IterativeImputer(RidgeCV(cv=KFold)): x1[0] imputed "
                    + String(got[k]) + ", by hand 7 - 2.5 x 10 / 5.1 (alpha 0.1 on the exact line)")
            else:
                require(got[k] == by_hand[k], "IterativeImputer(RidgeCV(cv=KFold)): observed word " + String(k)
                    + " is " + String(got[k]) + ", given " + String(by_hand[k]))
    finally:
        pb_free(imp)


def _pipe(scale: Int, lr: Int) raises -> Int:
    """Pipeline([("scale", scale), ("lr", lr)]) (the caller frees the steps and the Pipeline)."""
    var pkw = Kw()
    var steps: List[Int] = [scale, lr]
    pkw.put_estimators(String("steps"), [String("scale"), String("lr")], steps)
    return pb_new(String("Pipeline"), pkw)


def _near(label: String, want: List[Float64], got: List[Float64]) raises:
    """`got` is `want` word for word within 1e-4 (float32 solves of an exact line)."""
    require(len(got) == len(want), label + ": " + String(len(got)) + " words, by hand " + String(len(want)))
    for k in range(len(want)):  # small-loop(oracle: one small result)
        require(abs(got[k] - want[k]) <= 1e-4, label + ": word " + String(k) + " is " + String(got[k])
            + ", by hand " + String(want[k]))


def _carried_search_case() raises:
    """Unit 7 (module note)."""
    var scale = pb_new0(String("StandardScaler"))
    var lr = pb_new0(String("LinearRegression"))
    var pipe = 0
    var gs = 0
    var imp = 0
    try:
        pipe = _pipe(scale, lr)
        var gkw = Kw()
        gkw.put_estimator(String("estimator"), pipe)
        gkw.put_int(String("cv"), 2)
        gs = pb_new(String("GridSearchCV"), gkw)
        var flags = List[SchemaValue]()
        flags.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
        pb_grid(gs, 0, String("lr__fit_intercept"), flags)
        var ikw = Kw()
        ikw.put_estimator(String("estimator"), gs)
        ikw.put_int(String("max_iter"), 1)
        ikw.put_int(String("random_state"), 0)
        imp = pb_new(String("IterativeImputer"), ikw)
    finally:
        if gs != 0:
            pb_free(gs)
        if pipe != 0:
            pb_free(pipe)
        pb_free(lr)
        pb_free(scale)
    var other = 0
    var by_hand: List[Float64] = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0, 5.0, 10.0]
    var label = String("IterativeImputer(GridSearchCV(Pipeline)) after set_params")
    try:
        pb_fit(imp, _x(), N, D, List[Float32]())
        var again = Kw()
        again.put_int(String("max_iter"), 1)
        pb_set_params(imp, again)  # the fit carried into a new state, the old one freed
        _near(label, by_hand, _transform(imp))
        var bytes = pb_state_save(imp)  # walks every step's best_estimator_ Pipeline (its plan store entry)
        pb_free(imp)
        imp = 0
        other = pb_state_load(bytes)
        _near(label + ", state blob loaded", by_hand, _transform(other))
    finally:
        if other != 0:
            pb_free(other)
        if imp != 0:
            pb_free(imp)


def _carried_pipeline_case() raises:
    """Unit 8 (module note)."""
    var scale = pb_new0(String("StandardScaler"))
    var lr = pb_new0(String("LinearRegression"))
    var b = 0
    var a = 0
    var outer = 0
    try:
        b = _pipe(scale, lr)
        var akw = Kw()
        var a_steps: List[Int] = [b]
        akw.put_estimators(String("steps"), [String("b")], a_steps)
        a = pb_new(String("Pipeline"), akw)
        var okw = Kw()
        var o_steps: List[Int] = [a]
        okw.put_estimators(String("steps"), [String("a")], o_steps)
        outer = pb_new(String("Pipeline"), okw)
    finally:
        if a != 0:
            pb_free(a)
        if b != 0:
            pb_free(b)
        pb_free(lr)
        pb_free(scale)
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var y: List[Float32] = [2.0, 4.0, 6.0, 8.0, 10.0]
    var by_hand: List[Float64] = [2.0, 4.0, 6.0, 8.0, 10.0]
    var label = String("Pipeline(Pipeline(Pipeline)) after set_params")
    var other = 0
    try:
        pb_fit(outer, x, 5, 1, y)
        var again = Kw()
        again.put_bool(String("verbose"), False)
        pb_set_params(outer, again)  # the fit carried into a new state, the old one freed
        _near(label, by_hand, f64s(pb_call(outer, String("predict"), x, 5, 1)[0]))
        var bytes = pb_state_save(outer)  # walks the carried "a" state's nested plan (the innermost copy's entry)
        pb_free(outer)
        outer = 0
        other = pb_state_load(bytes)
        _near(label + ", state blob loaded", by_hand, f64s(pb_call(other, String("predict"), x, 5, 1)[0]))
    finally:
        if other != 0:
            pb_free(other)
        if outer != 0:
            pb_free(outer)


def _loaded_refit_case() raises:
    """Unit 9 (module note)."""
    var imp = _search_imputer()
    var other = 0
    var copy = 0
    var label = String("IterativeImputer(GridSearchCV) loaded from its state blob")
    try:
        pb_fit(imp, _x(), N, D, List[Float32]())
        var want = _transform(imp)
        var bytes = pb_state_save(imp)
        pb_free(imp)
        imp = 0
        other = pb_state_load(bytes)
        pb_fit(other, _x(), N, D, List[Float32]())  # every step admits the loaded state's own search again
        _same(label + ", fitted again", want, _transform(other))
        copy = pb_clone(other)
        pb_fit(copy, _x(), N, D, List[Float32]())
        _same(label + ", its clone fitted", want, _transform(copy))
    finally:
        if copy != 0:
            pb_free(copy)
        if other != 0:
            pb_free(other)
        if imp != 0:
            pb_free(imp)


def meta_case(unit: Int) raises:
    if unit == 9:
        _loaded_refit_case()
        return
    if unit == 6:
        _cv_case()
        return
    if unit == 7:
        _carried_search_case()
        return
    if unit == 8:
        _carried_pipeline_case()
        return
    var search = unit >= 3
    var imp = _search_imputer() if search else _imputer()
    var label = String("IterativeImputer(GridSearchCV)") if search else String("IterativeImputer(Pipeline)")
    var which = unit % 3
    var other = 0
    try:
        pb_fit(imp, _x(), N, D, List[Float32]())
        var got = _transform(imp)
        if which == 0:
            var by_hand: List[Float64] = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0, 5.0, 10.0]
            require(len(got) == N * D, label + ": " + String(len(got)) + " words")
            for k in range(N * D):  # small-loop(oracle: one 5 x 2 result)
                if k == 1:
                    require(abs(got[k] - by_hand[k]) <= 1e-4, label + ": x1[0] imputed "
                        + String(got[k]) + ", by hand 2 (the line y = 2 x0 at x0 = 1; the initial mean was 7)")
                else:
                    require(got[k] == by_hand[k], label + ": observed word " + String(k) + " is "
                        + String(got[k]) + ", given " + String(by_hand[k]))
        elif which == 1:
            other = pb_clone(imp)
            require(member_host_class(member_state_find(other)[].record) == "IterativeImputer", "clone: the class")
            pb_fit(other, _x(), N, D, List[Float32]())
            _same(label + " clone", got, _transform(other))
        else:
            var bytes = pb_state_save(imp)
            other = pb_state_load(bytes)
            require(member_state_find(other)[].record.fitted, "state blob: the loaded IterativeImputer is fitted")
            _same(label + " state blob", got, _transform(other))
    finally:
        if other != 0:
            pb_free(other)
        pb_free(imp)


def test_iterimp_meta() raises:
    check_cases("iterimp_meta", 10, meta_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
