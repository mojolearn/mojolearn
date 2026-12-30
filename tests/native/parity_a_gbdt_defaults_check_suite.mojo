# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""GradientBoosting's CatBoost defaults at the public boundary (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). From the old test python_capi/tests/
test_parity_gbdt_options.py (archive/python-tests-disaster-20261209; from e8b04101e1^ test_gbdt_catboost_defaults.py)
rows the parity audit marked MISSING. As in the old test, no rate is computed here: a resolved learning_rate_ is
compared with the core's own `ensemble.catboost_auto_learning_rate` function (or the old test's literal 0.03 / 0.2).

Data (the old test's `_xy`): X = arange(64 * 3) / 7 as (64, 3) float32, y = row % 2.

    0  Depthwise / Lossguide (Logloss, depth 2): iterations and bootstrap_type stay None; the fit runs CatBoost's 1000
       iterations (len(loss_curve_)) at learning_rate_ 0.03
    1  the auto rate is switched off as CatBoost's (options_helper.cpp:273-278): Logloss, 20 iterations, Plain, the
       auto rate; with l2_leaf_reg 3 / leaf_estimation_method Newton / leaf_estimation_iterations 10 it is 0.03;
       learning_rate 0.2 is kept; CrossEntropy is 0.03
    2  the rate key reads boost_from_average: RMSE 20 iterations Plain gives rate(RMSE, 64, 20, False, True);
       boost_from_average=False gives rate(RMSE, 64, 20, False, False)
    3  querywise losses (QueryRMSE, PairLogit, YetiRank): bootstrap_type stays None; 'No' is kept
    4  GradientBoostingClassifier / Regressor (lane w520-s4): scikit-learn's defaults (loss, criterion, n_iter_no_change,
       max_features, random_state); a 20-stage fit keeps its 20 stages (n_estimators_)
    5  an unset boosting_type resolves Plain at 500 iterations under MultiClass, MultiClassOneVsAll, score L2,
       NewtonL2, Depthwise, Lossguide, use_pointwise_searcher, feature_fraction 0.5 (boosting_type_)
    6  explicit boosting_type='Ordered' refused by name: Depthwise ("nonsymmetric"), MultiClass and score L2 ("can't
       be used with ordered"), Exact under MAE ("Exact leaf estimation"), use_pointwise_searcher ("doc-parallel"); and
       served: QueryRMSE (with no group_id each row is a group of its own, its residual about its group's mean is 0 and
       so is every prediction) and feature_fraction 0.5 (finite predictions)
    7  an explicit Ordered fit (Logloss, 20, fold_len_multiplier 1.5, fold_permutation_block 16) reports
       boosting_type_ 'Ordered' and predicts finite values; a default fit of 100 iterations resolves 'Plain'
"""
from std.collections import Optional
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import expect_words, is_none, is_text, one_key, one_value, call
from mojo_api.member import Member, Value, named_text, named_int, named_bool, named_float
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import GradientBoosting, GradientBoostingClassifier, GradientBoostingRegressor
from mojo_api.values import SchemaValue

comptime PARITY_GBDT_DEFAULTS_CASES = 8


def _x() -> List[Float32]:
    var x = List[Float32](length=64 * 3, fill=0.0)
    for i in range(64 * 3):  # small-loop(fixture values)
        x[i] = Float32(i) / Float32(7)
    return x^


def _y() -> List[Float32]:
    var y = List[Float32](length=64, fill=0.0)
    for i in range(64):  # small-loop(fixture rows)
        y[i] = Float32(i % 2)
    return y^


def _codes() -> List[Int32]:
    var y = List[Int32](length=64, fill=0)
    for i in range(64):  # small-loop(fixture rows)
        y[i] = Int32(i % 2)
    return y^


def _rate(loss: String, iterations: Int, use_best_model: Bool, boost_from_average: Bool) raises -> Float64:
    """ensemble.catboost_auto_learning_rate(loss, 64, iterations, use_best_model, boost_from_average)."""
    var keys: List[String] = ["loss", "n_rows", "iterations", "use_best_model", "boost_from_average"]
    var values = List[SchemaValue]()
    values.append(named_text(loss))
    values.append(named_int(64))
    values.append(named_int(iterations))
    values.append(named_bool(use_best_model))
    values.append(named_bool(boost_from_average))
    var answer = call(String("ensemble.catboost_auto_learning_rate"), keys, values, List[String](),
                      List[FunctionArray]())
    var has = answer.get("has_rate")
    require(len(has) == 1 and has[0] == 1.0, "catboost_auto_learning_rate has no rate for " + loss)
    return answer.get("learning_rate")[0]


def _gb(loss: String, n: Optional[Int], *, grow: Optional[String] = None, boosting: Optional[String] = None,
        score: Optional[String] = None) raises -> GradientBoosting:
    return GradientBoosting(n, depth=Optional[Int](2), loss_function=loss, grow_policy=grow, boosting_type=boosting, score_function=score)


def _non_symmetric() raises:
    var policies: List[String] = ["Depthwise", "Lossguide"]
    for p in range(2):  # small-loop(the two policies)
        var m = _gb(String("Logloss"), None, grow=Optional[String](policies[p]))
        require(is_none(m.member.get_param("iterations")), policies[p] + ": iterations is not None")
        require(is_none(m.member.get_param("bootstrap_type")), policies[p] + ": bootstrap_type is not None")
        m.fit(_x(), _y(), 64, 3)
        require(len(m.loss_curve_()) == 1000, policies[p] + ": None did not resolve to CatBoost's 1000 iterations")
        require(m.learning_rate_() == 0.03, policies[p] + ": learning_rate_ is not 0.03")


def _auto_rate_off() raises:
    var plain = Optional[String](String("Plain"))
    var auto = _rate(String("Logloss"), 20, False, False)
    var base = _gb(String("Logloss"), Optional[Int](20), boosting=plain)
    base.fit(_x(), _y(), 64, 3)
    require(base.learning_rate_() == auto, "Logloss 20 Plain is not the auto rate")
    var a = GradientBoosting(Optional[Int](20), depth=Optional[Int](2), loss_function=String("Logloss"), l2_leaf_reg=Optional[Float64](3.0),
                             boosting_type=plain)
    a.fit(_x(), _y(), 64, 3)
    require(a.learning_rate_() == 0.03, "l2_leaf_reg set: learning_rate_ is not 0.03")
    var b = GradientBoosting(Optional[Int](20), depth=Optional[Int](2), loss_function=String("Logloss"),
                             leaf_estimation_method=Optional[String](String("Newton")), boosting_type=plain)
    b.fit(_x(), _y(), 64, 3)
    require(b.learning_rate_() == 0.03, "leaf_estimation_method set: learning_rate_ is not 0.03")
    var c = GradientBoosting(Optional[Int](20), depth=Optional[Int](2), loss_function=String("Logloss"),
                             leaf_estimation_iterations=Optional[Int](10), boosting_type=plain)
    c.fit(_x(), _y(), 64, 3)
    require(c.learning_rate_() == 0.03, "leaf_estimation_iterations set: learning_rate_ is not 0.03")
    var d = GradientBoosting(Optional[Int](20), Optional[Float64](0.2), Optional[Int](2), loss_function=String("Logloss"),
                             boosting_type=plain)
    d.fit(_x(), _y(), 64, 3)
    require(d.learning_rate_() == 0.2, "learning_rate 0.2 is not kept")
    var e = _gb(String("CrossEntropy"), Optional[Int](20), boosting=plain)
    e.fit(_x(), _y(), 64, 3)
    require(e.learning_rate_() == 0.03, "CrossEntropy: learning_rate_ is not 0.03")


def _rate_key() raises:
    var plain = Optional[String](String("Plain"))
    var on = _gb(String("RMSE"), Optional[Int](20), boosting=plain)
    on.fit(_x(), _y(), 64, 3)
    require(on.learning_rate_() == _rate(String("RMSE"), 20, False, True), "RMSE 20 Plain is not its rate")
    var off = GradientBoosting(Optional[Int](20), depth=Optional[Int](2), loss_function=String("RMSE"),
                               boost_from_average=Optional[Value](Value.boolean(False)), boosting_type=plain)
    off.fit(_x(), _y(), 64, 3)
    require(off.learning_rate_() == _rate(String("RMSE"), 20, False, False),
            "boost_from_average=False does not select its rate")


def _querywise() raises:
    var losses: List[String] = ["QueryRMSE", "PairLogit", "YetiRank"]
    for k in range(3):  # small-loop(the querywise losses)
        var m = Member(String("GradientBoosting"), one_key("loss_function"), one_value(named_text(losses[k])))
        require(is_none(m.get_param("bootstrap_type")), losses[k] + ": bootstrap_type is not None")
        var keys: List[String] = ["loss_function", "bootstrap_type"]
        var values = List[SchemaValue]()
        values.append(named_text(losses[k]))
        values.append(named_text("No"))
        var kept = Member(String("GradientBoosting"), keys^, values^)
        require(is_text(kept.get_param("bootstrap_type"), String("No")), losses[k] + ": bootstrap_type 'No' not kept")


def _adapters() raises:
    """Case 4 (lane w520-s4): GradientBoostingClassifier / Regressor take scikit-learn's parameters with its defaults
    (the loss, n_iter_no_change and max_features None) and keep every stage of a fit that does not stop early
    (n_estimators_ is n_estimators). The case read their CatBoost names and the CatBoost auto rate before; those names
    are GradientBoosting's only now."""
    var names: List[String] = ["GradientBoostingClassifier", "GradientBoostingRegressor"]
    var losses: List[String] = ["log_loss", "squared_error"]
    for c in range(2):  # small-loop(the two scikit-learn classes)
        var m = Member(names[c], List[String](), List[SchemaValue]())
        require(is_text(m.get_param("loss"), losses[c]), names[c] + ": loss is not " + losses[c])
        require(is_text(m.get_param("criterion"), String("deprecated")), names[c] + ": criterion is not 'deprecated'")
        require(is_none(m.get_param("n_iter_no_change")), names[c] + ": n_iter_no_change is not None")
        require(is_none(m.get_param("max_features")), names[c] + ": max_features is not None")
        require(is_none(m.get_param("random_state")), names[c] + ": random_state is not None")
    var clf = GradientBoostingClassifier(wrapped=Member(String("GradientBoostingClassifier"), one_key("n_estimators"),
                                                        one_value(named_int(20))))
    clf.fit(_x(), _codes(), 64, 3, 2)
    require(clf.n_estimators_() == 20, "GradientBoostingClassifier did not keep its 20 stages")
    var reg = GradientBoostingRegressor(wrapped=Member(String("GradientBoostingRegressor"), one_key("n_estimators"),
                                                       one_value(named_int(20))))
    reg.fit(_x(), _y(), 64, 3)
    require(reg.n_estimators_() == 20, "GradientBoostingRegressor did not keep its 20 stages")


def _resolves_plain_for(unit: Int) raises -> String:
    """The boosting_type_ of a 500-iteration fit with setting `unit` (module note case 5)."""
    var n = Optional[Int](500)
    var depth = Optional[Int](2)
    if unit == 0:
        var m = GradientBoosting(n, depth=depth, loss_function=String("MultiClass"))
        m.fit(_x(), _y(), 64, 3)
        return m.boosting_type_()
    if unit == 1:
        var m = GradientBoosting(n, depth=depth, loss_function=String("MultiClassOneVsAll"))
        m.fit(_x(), _y(), 64, 3)
        return m.boosting_type_()
    if unit == 2:
        var m = GradientBoosting(n, depth=depth, loss_function=String("RMSE"), score_function=Optional[String](String("L2")))
        m.fit(_x(), _y(), 64, 3)
        return m.boosting_type_()
    if unit == 3:
        var m = GradientBoosting(n, depth=depth, loss_function=String("RMSE"), score_function=Optional[String](String("NewtonL2")))
        m.fit(_x(), _y(), 64, 3)
        return m.boosting_type_()
    if unit == 4:
        var m = GradientBoosting(n, depth=depth, loss_function=String("Logloss"), grow_policy=Optional[String](String("Depthwise")))
        m.fit(_x(), _y(), 64, 3)
        return m.boosting_type_()
    if unit == 5:
        var m = GradientBoosting(n, depth=depth, loss_function=String("Logloss"), grow_policy=Optional[String](String("Lossguide")))
        m.fit(_x(), _y(), 64, 3)
        return m.boosting_type_()
    if unit == 6:
        var m = GradientBoosting(n, depth=depth, loss_function=String("RMSE"), use_pointwise_searcher=True)
        m.fit(_x(), _y(), 64, 3)
        return m.boosting_type_()
    var m = GradientBoosting(n, depth=depth, loss_function=String("RMSE"), feature_fraction=0.5)
    m.fit(_x(), _y(), 64, 3)
    return m.boosting_type_()


def _resolves_plain() raises:
    for u in range(8):  # small-loop(the eight settings)
        var resolved = _resolves_plain_for(u)
        require(resolved == "Plain", "setting " + String(u) + " resolved " + resolved + ", not Plain")


def _ordered_refusal(keys: List[String], values: List[SchemaValue]) -> String:
    """GradientBoosting(boosting_type='Ordered', **kw) made by name and fitted on the data: its first refusal."""
    try:
        var all_keys = keys.copy()
        var all_values = values.copy()
        all_keys.append(String("boosting_type"))
        all_values.append(named_text("Ordered"))
        var m = GradientBoosting(wrapped=Member(String("GradientBoosting"), all_keys^, all_values^))
        m.fit(_x(), _y(), 64, 3)
    except problem:
        return String(problem)
    return String("")


def _two(k0: String, var v0: SchemaValue, k1: String, var v1: SchemaValue) -> Tuple[List[String], List[SchemaValue]]:
    var keys: List[String] = [k0, k1]
    var values = List[SchemaValue]()
    values.append(v0^)
    values.append(v1^)
    return (keys^, values^)


def _ordered_refusals() raises:
    var a = _two(String("grow_policy"), named_text("Depthwise"), String("loss_function"), named_text("Logloss"))
    expect_words(_ordered_refusal(a[0], a[1]), "nonsymmetric", "Ordered with Depthwise")
    expect_words(_ordered_refusal(one_key("loss_function"), one_value(named_text("MultiClass"))), "can't be used with ordered",
                 "Ordered with MultiClass")
    expect_words(_ordered_refusal(one_key("score_function"), one_value(named_text("L2"))),
                 "can't be used with ordered", "Ordered with score L2")
    var b = _two(String("leaf_estimation_method"), named_text("Exact"), String("loss_function"), named_text("MAE"))
    expect_words(_ordered_refusal(b[0], b[1]), "Exact leaf estimation", "Ordered with Exact under MAE")
    expect_words(_ordered_refusal(one_key("use_pointwise_searcher"), one_value(named_bool(True))), "doc-parallel",
                 "Ordered with use_pointwise_searcher")


def _ordered_served(option: String, var value: SchemaValue, what: String) raises -> List[Float32]:
    """The predictions on the fit's rows of an Ordered fit of 20 trees of depth 2 with one more option, which keeps
    boosting_type_ 'Ordered'."""
    var keys: List[String] = ["iterations", "depth", "boosting_type", "bootstrap_type", option]
    var values = List[SchemaValue]()
    values.append(named_int(20))
    values.append(named_int(2))
    values.append(named_text("Ordered"))
    values.append(named_text("No"))
    values.append(value^)
    var m = GradientBoosting(wrapped=Member(String("GradientBoosting"), keys^, values^))
    m.fit(_x(), _y(), 64, 3)
    require(m.boosting_type_() == "Ordered", what + " reports " + m.boosting_type_())
    var pred = m.predict(_x(), 64, 3)
    require(len(pred) == 64, what + " predicts " + String(len(pred)) + " values")
    return pred^


def _ordered_serves() raises:
    var ranked = _ordered_served(String("loss_function"), named_text("QueryRMSE"), "Ordered with QueryRMSE")
    for i in range(len(ranked)):  # small-loop(the 64 rows)
        require(ranked[i] == 0.0, "Ordered with QueryRMSE, each row its own group, predicts " + String(ranked[i]))
    var drawn = _ordered_served(String("feature_fraction"), named_float(0.5), "Ordered with feature_fraction 0.5")
    for i in range(len(drawn)):  # small-loop(the 64 rows)
        require(drawn[i] - drawn[i] == 0.0, "Ordered with feature_fraction 0.5 predicts a non-finite value")


def _ordered_fit() raises:
    var m = GradientBoosting(Optional[Int](20), depth=Optional[Int](2), loss_function=String("Logloss"),
                             boosting_type=Optional[String](String("Ordered")), fold_len_multiplier=1.5,
                             fold_permutation_block=Optional[Int](16))
    m.fit(_x(), _y(), 64, 3)
    require(m.boosting_type_() == "Ordered", "an explicit Ordered fit reports " + m.boosting_type_())
    var ones = List[Float32](length=6, fill=1.0)
    var pred = m.predict(ones, 2, 3)
    for i in range(len(pred)):  # small-loop(two predictions)
        require(pred[i] == pred[i] and pred[i] - pred[i] == 0.0, "an Ordered fit predicts a non-finite value")
    var p = GradientBoosting(Optional[Int](100), depth=Optional[Int](2), loss_function=String("RMSE"))
    p.fit(_x(), _y(), 64, 3)
    require(p.boosting_type_() == "Plain", "a default 100-iteration fit resolved " + p.boosting_type_())


def gbdt_defaults_case(unit: Int) raises:
    if unit == 0:
        _non_symmetric()
    elif unit == 1:
        _auto_rate_off()
    elif unit == 2:
        _rate_key()
    elif unit == 3:
        _querywise()
    elif unit == 4:
        _adapters()
    elif unit == 5:
        _resolves_plain()
    elif unit == 6:
        _ordered_refusals()
        _ordered_serves()
    else:
        _ordered_fit()


def run_checks() raises:
    check_cases_serial("parity_a gbdt defaults", PARITY_GBDT_DEFAULTS_CASES, gbdt_defaults_case)


def test_gbdt_catboost_defaults() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
