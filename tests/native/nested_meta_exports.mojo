# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/nested_meta_exports.mojo, which made, fitted and
# read its states through the core's member code in place (core/member_state_ops.mojo, `meta_admit_result`), so the
# program compiled the whole member route (trees_44 of job 0101: 3,633 s, 21.8 GB); every step is now the C entry
# (native.parity_b_common: made by name, fit, mojolearn_estimator_result for the exports, an export's fitted state
# read as its n_features_in_, which an unfitted state refuses). Same two cases and assertions; the cases run on the
# own pthreads (testsuite_base.mojo `check_cases_threads`; w51-native: on the runtime's pool they hung, job 0105).
"""THE NESTED EXPORTS nested-meta AUDIT I served (2026-12-09), each read through the core's RESULT reader
(mojolearn_estimator_result: ensemble/meta_admit_named.mojo `meta_admit_result`, the body it runs) on a fitted
meta-estimator made by name, then the meta-estimator FREED while the export lives: the export owns its storage (a
model-file walk into a new state with its own plan store entry and nested states; an IMPORT copy of the initial
imputer's blocks), so it is still fitted and readable after the free, and freeing it after is safe. The cases run in
parallel (one per task), each on its own states.

    test_exports_outlive_their_meta
      case 0  OneVsRestClassifier(BaggingClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=2,
              random_state=0, bootstrap_features=True)).estimators_: each unit a fitted BaggingClassifier STATE (was refused: "a fitted nested
              meta-estimator is not handed out as a state yet"); after the OvR is freed, the export's own estimators_
              read (its nested trees are its own). Fail-proof: restore the refusal in core/meta_admit_result.mojo
              `meta_fitted_clone`.
      case 1  IterativeImputer(missing_values=0.0, max_iter=2).initial_imputer_: a fitted SimpleImputer state (was
              refused in words); after the imputer is freed the export is still fitted. Fail-proof: restore the
              refusal in `_iterimp_result`.

    test_fitted_copies_answer_their_shape (lane w80-shapes, 2026-12-14)
      Each case fits one estimator by name and reads its n_features_in_ (3, the fixture's columns), then reads the same
      attribute on three fitted copies of it: (a) GridSearchCV(<estimator>, {<one parameter>: [<one value>]}, cv=2)'s
      best_estimator_, (b) CalibratedClassifierCV(<estimator>, cv=2)'s calibrated_classifiers_ (the two fitted bases;
      classifiers only), (c) the fitted estimator saved and loaded back: by its model file where the schema names one
      (mojolearn_estimator_model_format, `Member.model_format`), else by its state blob (mojolearn_state_save /
      mojolearn_state_load, what every class has; lane w97-shapes-check: GaussianNB has no model file, box job
      cpc1-0020 "'GaussianNB' object has no attribute 'save'"). Every copy answers 3.
      case 0  SVC                       (a family whose shape is its last fit's: no block reading)
      case 1  GaussianNB                (the same kind; no model file: the state blob)
      case 2  GaussianProcessRegressor  (the same kind; a regressor: no calibrated copy; grid alpha [2^-20], one of
                                        the two alphas an identical library takes: gaussian_process/host/gpr_oracle.mojo
                                        `gpr_host_validate_alpha`; the grid's 1e-10 was refused at every fold, cpc1-0020)
      case 3  RandomForestClassifier(n_estimators=2, max_depth=2, random_state=0)  (reads its shape from its blocks)
      case 4  Pipeline([("scale", StandardScaler()), ("svc", SVC())]), grid {"svc__C": [1.0]}  (a meta-estimator: a
              kept shape)
      Fail-proof: drop the from-fit leaf's kept shape in ensemble/meta_admit_result.mojo `meta_fitted_clone_shaped`
      (cases 0 to 2 refuse n_features_in_ on (a), cases 0 and 1 on (b)), or hand the search's best_estimator_ no shape
      in model_selection/meta_admit_search.mojo `_best_estimator` (cases 0 to 2 on (a)).

    test_fingerprint_gp_copy_answers_bits (audit w80a-state, 2026-12-14; reworked by lane w97-shapes-check)
      GaussianProcessClassifier(kernel=TanimotoKernel()) fitted on 12 packed uint8 rows of 2 bytes answers
      n_features_in_ 16 (one feature a bit), and so does its fitted copy saved and loaded back (as (c) above: the GPC's
      model file). GridSearchCV of it ({max_iter_predict: [100]}, cv=2) REFUSES the packed rows ("reads X as a dense
      host float32 view": no META fit takes packed words, so no META shape in packed columns ever reaches a fitted
      copy; the audit's width branch in ensemble/meta_admit_result.mojo `meta_fitted_clone_shaped` was removed for
      that, recoverable at 1731864cc3). Should a META ever admit packed words, this case fails: restore that branch
      with the admission. Fail-proof: the copy's 16 drops if the door keeps the packed width for a Tanimoto GP
      (core/member_host_door.mojo, w31-pa) or the GPC file loses the fitted width (gaussian_process/
      archive_member_gp.mojo `archive_load_gpc`, `load.fitted_shape`).

The fixture: the conformance X (12 rows x 3, two groups around 0 and 10; its exact zeros are the imputer's holes),
codes y the group (a regressor's y the group as a float).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require, check_cases_threads
from native.parity_b_common import (
    Kw, ResultArray, pb_new, pb_free, pb_fit, pb_fit_codes, pb_result, pb_attr_refusal, pb_fitted,
    pb_new0, pb_grid, pb_attr, pb_attr_state, pb_save, pb_load,  # lane w80-shapes
    pb_fit_labels_u8,  # audit w80a-state: packed fingerprint rows
    pb_state_save, pb_state_load,  # lane w97-shapes-check: a class with no model file
)
from mojo_api.member import Member  # lane w97-shapes-check: the schema's model format (`Member.model_format`)
from mojo_api.values import SchemaValue  # lane w80-shapes: the one-value grids
from mojo_api.capi_extern import SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT

comptime _ROWS = 12
comptime _COLS = 3


def _x() -> List[Float32]:
    var x = List[Float32](capacity=_ROWS * _COLS)
    for g in range(2):  # small-loop(the two groups)
        for i in range(6):  # small-loop(six rows a group)
            for j in range(_COLS):  # small-loop(three columns)
                x.append(Float32(Float64(g * 10) + Float64(((i + j) % 3) - 1) * 0.25))
    return x^


def _handles(fields: List[ResultArray], name: String) raises -> List[Int]:
    """The int64 handles of RESULT field `name` (little-endian words)."""
    for f in range(len(fields)):  # small-loop(the RESULT's fields)
        if fields[f].name == name:
            var out = List[Int]()
            var n = len(fields[f].data) // 8
            for k in range(n):  # small-loop(the handles)
                var h = 0
                for b in range(8):  # small-loop(one int64's bytes)
                    h |= Int(fields[f].data[8 * k + b]) << (8 * b)
                out.append(h)
            return out^
    raise Error("the RESULT holds no field " + name)


def _fitted(handle: Int) raises -> Bool:
    """The state is fitted: its record's fitted flag (the fitted word of its state blob, `pb_fitted`: what the in-place
    check read as `record.fitted`; lane w41-audit) and its n_features_in_ reads (an unfitted state refuses it)."""
    return pb_fitted(handle) and pb_attr_refusal(handle, String("n_features_in_")).byte_length() == 0


def _case_nested_meta() raises -> Bool:
    var x = _x()
    var codes = List[Int32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' group codes)
        codes.append(Int32(r // 6))
    var dt_kw = Kw()
    dt_kw.put_int(String("max_depth"), 2)
    var dt = pb_new(String("DecisionTreeClassifier"), dt_kw)
    # bootstrap_features=True: the members fitted one by one (THE BATCHED ROUTE's estimators_ is still refused)
    var bag_kw = Kw()
    bag_kw.put_estimator(String("estimator"), dt)
    bag_kw.put_int(String("n_estimators"), 2)
    bag_kw.put_int(String("random_state"), 0)
    bag_kw.put_bool(String("bootstrap_features"), True)
    var bag = pb_new(String("BaggingClassifier"), bag_kw)
    var ovr_kw = Kw()
    ovr_kw.put_estimator(String("estimator"), bag)
    var ovr = pb_new(String("OneVsRestClassifier"), ovr_kw)
    var exported = List[Int]()
    var ok = False
    try:
        pb_fit_codes(ovr, x, _ROWS, _COLS, codes, 2)
        exported = _handles(pb_result(ovr, String("estimators_")), String("estimators_"))
        pb_free(ovr)  # the META freed while its exports live
        ovr = 0
        ok = len(exported) > 0
        for u in range(len(exported)):  # small-loop(the exported units)
            ok = ok and _fitted(exported[u])
            # the export's OWN nested trees: read through its own plan store entry and nested states
            var trees = _handles(pb_result(exported[u], String("estimators_")), String("estimators_"))
            ok = ok and len(trees) == 2
            for t in range(len(trees)):  # small-loop(its trees)
                pb_free(trees[t])
    finally:
        for u in range(len(exported)):  # small-loop(the exported units)
            pb_free(exported[u])
        if ovr != 0:
            pb_free(ovr)
        pb_free(bag)
        pb_free(dt)
    return ok


def _case_initial_imputer() raises -> Bool:
    var x = _x()
    var kw = Kw()
    kw.put_float(String("missing_values"), 0.0)
    kw.put_int(String("max_iter"), 2)
    var imputer = pb_new(String("IterativeImputer"), kw)
    var exported = List[Int]()
    var ok = False
    try:
        pb_fit(imputer, x, _ROWS, _COLS, List[Float32]())
        exported = _handles(pb_result(imputer, String("initial_imputer_")), String("initial_imputer_"))
        pb_free(imputer)  # freed while its export lives
        imputer = 0
        ok = len(exported) == 1 and _fitted(exported[0])
    finally:
        for u in range(len(exported)):  # small-loop(the one export)
            pb_free(exported[u])
        if imputer != 0:
            pb_free(imputer)
    return ok


def _one_case(c: Int, failed_at: Int) raises:  # (never raises: every outcome is the case's verdict; a file-scope
    # ThreadBody: checks/native_tests/testsuite_base.mojo; `failed_at` is the verdict list's address)
    var verdict = UInt8(0)
    try:
        var ok = _case_nested_meta() if c == 0 else _case_initial_imputer()
        if not ok:
            verdict = UInt8(1)
    except:
        verdict = UInt8(2)
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict


def test_exports_outlive_their_meta() raises:
    comptime cases = 2
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())

    check_cases_threads("nested exports", cases, _one_case, failed_at)
    require(failed[0] == UInt8(0), "a fitted nested META export outlives its meta-estimator (verdict "
            + String(Int(failed[0])) + ")")
    require(failed[1] == UInt8(0), "initial_imputer_ outlives its IterativeImputer (verdict " + String(Int(failed[1]))
            + ")")
    _ = len(failed)


# ---------------------------------------------------------------- lane w80-shapes: the fitted copies' n_features_in_

comptime _SHAPE_CASES = 5


def _shape_label(c: Int) -> String:
    var names: List[String] = [String("SVC"), String("GaussianNB"), String("GaussianProcessRegressor"),
                               String("RandomForestClassifier"), String("Pipeline(StandardScaler, SVC)")]
    return names[c].copy()  # audit w80a-state: an explicit copy out of the list (AGENTS.md part 6)


def _shape_made(c: Int, mut owned: List[Int]) raises -> Int:
    """Case `c`'s estimator, unfitted, made by name; it and every state it was made from appended to `owned` (the
    Pipeline's steps before the Pipeline, so a reverse free frees the Pipeline first)."""
    var made = 0
    if c == 0:
        made = pb_new0(String("SVC"))
    elif c == 1:
        made = pb_new0(String("GaussianNB"))
    elif c == 2:
        made = pb_new0(String("GaussianProcessRegressor"))
    elif c == 3:
        var kw = Kw()
        kw.put_int(String("n_estimators"), 2)
        kw.put_int(String("max_depth"), 2)
        kw.put_int(String("random_state"), 0)
        made = pb_new(String("RandomForestClassifier"), kw)
    else:
        var scale = pb_new0(String("StandardScaler"))
        owned.append(scale)
        var svc = pb_new0(String("SVC"))
        owned.append(svc)
        var kw = Kw()
        var names: List[String] = [String("scale"), String("svc")]
        var handles: List[Int] = [scale, svc]
        kw.put_estimators(String("steps"), names, handles)
        made = pb_new(String("Pipeline"), kw)
    owned.append(made)
    return made


def _shape_class(c: Int) -> String:
    """Case `c`'s class name, as made by `_shape_made` (the schema's name, which `Member.model_format` reads)."""
    var names: List[String] = [String("SVC"), String("GaussianNB"), String("GaussianProcessRegressor"),
                               String("RandomForestClassifier"), String("Pipeline")]
    return names[c].copy()


def _saved_and_loaded(handle: Int, class_name: String) raises -> Int:
    """(lane w97-shapes-check) A fitted state `handle` of class `class_name` saved and loaded back as a NEW state the
    caller frees: through its model file where the schema names a format for the class (mojolearn_estimator_model_format
    not empty), else through its state blob, the form every class has (core/member_meta_archive.mojo
    `meta_handover_bytes`: the walk, which carries the fitted shape). Decided from the schema, not by name."""
    if Member.model_format(class_name).byte_length() > 0:
        return pb_load(pb_save(handle))
    return pb_state_load(pb_state_save(handle))


def _shape_grid(c: Int, search: Int) raises:
    """The case's one-candidate grid: one parameter, one value (the search refits that candidate)."""
    var values = List[SchemaValue]()
    if c == 3:
        values.append(SchemaValue(SCHEMA_VALUE_INT, 2.0, Int64(2), String("")))
        pb_grid(search, 0, String("max_depth"), values)
        return
    if c == 1:
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0e-9, String("")))
        pb_grid(search, 0, String("var_smoothing"), values)
        return
    if c == 2:
        # lane w97-shapes-check: 2^-20 (float32 bits 0x35800000), the schema's default and one of the two alphas an
        # identical library takes (gpr_oracle.mojo `gpr_host_validate_alpha`); the 1e-10 here was refused at every fold
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 9.5367431640625e-07, String("")))
        pb_grid(search, 0, String("alpha"), values)
        return
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("")))
    pb_grid(search, 0, String("svc__C") if c == 4 else String("C"), values)


def _shape_fit(handle: Int, x: List[Float32], classifier: Bool) raises:
    if classifier:
        var codes = List[Int32](capacity=_ROWS)
        for r in range(_ROWS):  # small-loop(the rows' group codes)
            codes.append(Int32(r // 6))
        pb_fit_codes(handle, x, _ROWS, _COLS, codes, 2)
        return
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the rows' groups as targets)
        y.append(Float32(r // 6))
    pb_fit(handle, x, _ROWS, _COLS, y)


def _features(handle: Int, what: String) raises -> Int:
    """n_features_in_ of a fitted state (one value); a refusal raises naming `what`."""
    var v = List[Float64]()
    try:
        v = pb_attr(handle, String("n_features_in_"))
    except error:
        raise Error(what + ": n_features_in_ refused: " + String(error))
    if len(v) != 1:
        raise Error(what + ": n_features_in_ holds " + String(len(v)) + " values")
    return Int(v[0])


def _shape_case(c: Int) raises:
    var label = _shape_label(c)
    var classifier = c != 2
    var x = _x()
    var owned = List[Int]()  # the estimators made by name (and a Pipeline's steps)
    var made = List[Int]()  # the searches, wrappers and copies
    try:
        var original = _shape_made(c, owned)
        _shape_fit(original, x, classifier)
        var expect = _features(original, label)
        require(expect == _COLS, label + ": n_features_in_ " + String(expect) + ", expected " + String(_COLS))
        # (a) a search's best_estimator_
        var base = _shape_made(c, owned)
        var gs_kw = Kw()
        gs_kw.put_estimator(String("estimator"), base)
        gs_kw.put_int(String("cv"), 2)
        var gs = pb_new(String("GridSearchCV"), gs_kw)
        made.append(gs)
        _shape_grid(c, gs)
        _shape_fit(gs, x, classifier)
        var best = pb_attr_state(gs, String("best_estimator_"), -1)
        made.append(best)
        var got = _features(best, label + " best_estimator_")
        require(got == expect, label + " best_estimator_: n_features_in_ " + String(got) + ", the original's "
                + String(expect))
        # (b) a calibrated wrapper's fitted bases
        if classifier:
            var cal_base = _shape_made(c, owned)
            var cal_kw = Kw()
            cal_kw.put_estimator(String("estimator"), cal_base)
            cal_kw.put_int(String("cv"), 2)
            var cal = pb_new(String("CalibratedClassifierCV"), cal_kw)
            made.append(cal)
            _shape_fit(cal, x, True)
            var pairs = _handles(pb_result(cal, String("calibrated_classifiers_")), String("calibrated_classifiers_"))
            for p in range(len(pairs)):  # small-loop(the two folds' bases)
                made.append(pairs[p])
            require(len(pairs) == 2, label + ": calibrated_classifiers_ holds " + String(len(pairs)) + " bases")
            for p in range(len(pairs)):  # small-loop(the two folds' bases)
                got = _features(pairs[p], label + " calibrated_classifiers_[" + String(p) + "]")
                require(got == expect, label + " calibrated_classifiers_[" + String(p) + "]: n_features_in_ "
                        + String(got) + ", the original's " + String(expect))
        # (c) saved and loaded back: the model file, or the state blob for a class with none
        var loaded = _saved_and_loaded(original, _shape_class(c))
        made.append(loaded)
        got = _features(loaded, label + " loaded")
        require(got == expect, label + " loaded: n_features_in_ " + String(got) + ", the original's "
                + String(expect))
    finally:
        for k in range(len(made)):  # small-loop(the case's searches, wrappers and copies, newest first)
            pb_free(made[len(made) - 1 - k])
        for k in range(len(owned)):  # small-loop(the case's estimators, a Pipeline before its steps)
            pb_free(owned[len(owned) - 1 - k])


def _shape_body(c: Int, context: Int) raises:  # (a file-scope ThreadBody: checks/native_tests/testsuite_base.mojo)
    _ = context
    _shape_case(c)


def test_fitted_copies_answer_their_shape() raises:
    check_cases_threads("fitted copies' n_features_in_", _SHAPE_CASES, _shape_body)


def test_fingerprint_gp_copy_answers_bits() raises:
    """A fitted copy of a Tanimoto GP on packed rows answers the bit count its original answers, and a search refuses
    the packed rows (module note). One case: a single fit, its copy and a refused search fit, no case list to split."""
    var packed = List[UInt8](capacity=_ROWS * 2)
    var y = List[Float32](capacity=_ROWS)
    for r in range(_ROWS):  # small-loop(the fixture rows)
        var group = r // 6
        packed.append(UInt8(0xF0) if group == 0 else UInt8(0x0F))  # the group's half of the first byte
        packed.append(UInt8(1 + r))  # a second byte that tells the rows apart (never all zero)
        y.append(Float32(group))
    var owned = List[Int]()  # the kernel and the estimators made by name
    var made = List[Int]()  # the copy and the search
    try:
        var tanimoto = pb_new0(String("TanimotoKernel"))
        owned.append(tanimoto)
        var kw = Kw()
        kw.put_estimator(String("kernel"), tanimoto)
        var alone = pb_new(String("GaussianProcessClassifier"), kw)
        owned.append(alone)
        pb_fit_labels_u8(alone, packed, _ROWS, 2, y)
        var expect = _features(alone, String("GaussianProcessClassifier(TanimotoKernel)"))
        require(expect == 16, "a packed Tanimoto GP fit answers n_features_in_ " + String(expect) + ", not its 16 bits")
        # lane w97-shapes-check: the fitted copy of the packed fit (saved and loaded back, as the shape cases' (c))
        var copy = _saved_and_loaded(alone, String("GaussianProcessClassifier"))
        made.append(copy)
        var got = _features(copy, String("GaussianProcessClassifier(TanimotoKernel) loaded"))
        require(got == expect, "the packed Tanimoto GP's loaded copy answers n_features_in_ " + String(got)
                + ", the original's " + String(expect))
        var base_kw = Kw()
        base_kw.put_estimator(String("kernel"), tanimoto)
        var base = pb_new(String("GaussianProcessClassifier"), base_kw)
        owned.append(base)
        var gs_kw = Kw()
        gs_kw.put_estimator(String("estimator"), base)
        gs_kw.put_int(String("cv"), 2)
        var gs = pb_new(String("GridSearchCV"), gs_kw)
        made.append(gs)
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_INT, 100.0, Int64(100), String("")))
        pb_grid(gs, 0, String("max_iter_predict"), values)
        # lane w97-shapes-check: no META fit takes packed words (the search's folds read dense float32 X), so no META
        # shape in packed columns reaches a fitted copy (module note). A search that fits here is a new admission:
        # this case then fails, and the copy's width branch (1731864cc3) comes back with it
        var words = String("")
        try:
            pb_fit_labels_u8(gs, packed, _ROWS, 2, y)
        except error:
            words = String(error)
        require(words.find("reads X as a dense host float32 view") >= 0,
                "GridSearchCV(GaussianProcessClassifier(TanimotoKernel)) on packed rows: expected the dense float32 "
                + "refusal, got '" + words + "'")
    finally:
        for k in range(len(made)):  # small-loop(the copy and the search, newest first)
            pb_free(made[len(made) - 1 - k])
        for k in range(len(owned)):  # small-loop(the estimators, then the kernel)
            pb_free(owned[len(owned) - 1 - k])
    _ = len(packed)  # read through the fits' views: alive past them (AGENTS.md part 6)
    _ = len(y)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
