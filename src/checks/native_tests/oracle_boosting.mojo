# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The boosting family against its pinned fixtures (lane oracle-G6, 2026-12-04).

checks/oracle_fixtures/boosting/ (tools/oracle/gen_boosting.py):
  - GradientBoosting, GradientBoostingRegressor, GradientBoostingClassifier: CatBoost's documented boosting step as a
    float64 restatement on one two-valued feature (each symmetric depth-1 tree splits it at its one border; no
    bootstrap, random strength 0, one leaf-estimation iteration), fitted through the public fit's request on the host
    image (checks/native_tests/gbdt_public_fits.mojo `fit[_HostFit]`, the request `GradientBoosting.fit` builds) and
    predicted by the host model-text reader (`predict`); the raw predictions are compared. The two files named after
    GradientBoostingRegressor / GradientBoostingClassifier pin GradientBoosting's RMSE / Logloss step at these CatBoost
    settings (lane w520-s4: those two classes take scikit-learn's parameters now, on the same learner and kernels).
  - AdaBoostClassifier: scikit-learn's SAMME over depth-1 stumps; the fit the boost door builds for the default base
    (checks/native_tests/mf_ada_fits.mojo `ada_fit`), its `estimator_weights_`, `estimator_errors_` and the training
    predictions.
  - ensemble.catboost_auto_learning_rate: the documented closed form, through gbdt/trees_gbdt_fit_run.mojo
    `gbdt_auto_rate` (the native computation after the door's table lookup).

    pixi run mojo run -I . checks/native_tests/oracle_boosting.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from checks.native_tests.gbdt_public_fits import GbdtInputs, GbdtOpts, _HostFit, fit, predict
from checks.native_tests.bm_rest_boost_fits import publish_host_images
from checks.native_tests.mf_ada_fits import AdaSpec, ada_fit, ada_predict_codes, publish_host_members
from gbdt.trees_gbdt_fit_run import gbdt_auto_rate

comptime BOOSTING_ORACLE_FILES = 5


def _gbdt(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var loss = String("RMSE") if c.word("LOSS", 0) == 0 else String("Logloss")
    var o = GbdtOpts(loss, c.word("ITERS", 1), 1)
    o.deterministic()
    o.learning_rate = c.real("LR", 0.03)
    o.l2_leaf_reg = c.real("L2", 3.0)
    o.leaf_method = String("Newton") if c.word("NEWTON", 1) != 0 else String("Gradient")
    o.leaf_iterations = 1
    o.boost_from_average = c.word("BFA", 0)
    var x = c.ins[0].words.copy()
    var outcome = fit[_HostFit](o, GbdtInputs(x.copy(), n, 1, c.ins[1].words.copy()))
    var out = List[List[Float64]]()
    out.append(widen(predict(outcome.text, x, n)))
    return out^


def _ada(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 1)
    var d = c.word("D", 1)
    var k = c.word("K", 2)
    var x = c.ins[0].words.copy()
    var codes = List[Int32](length=n, fill=Int32(0))
    for i in range(n):  # small-loop(the class codes)
        codes[i] = Int32(Int(c.ins[1].words[i]))
    var m = ada_fit(AdaSpec(True, c.word("N_EST", 1), 0), x, n, d, codes, k, List[Float32]())
    var pred = ada_predict_codes(m, x, n)
    var p64 = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(the predictions)
        p64[i] = Float64(Int(pred[i]))
    var out = List[List[Float64]]()
    out.append(m.alphas.copy())
    out.append(m.errors.copy())
    out.append(p64^)
    return out^


def _auto_lr(c: OracleCase) raises -> List[List[Float64]]:
    var rate = gbdt_auto_rate(c.real("A", 0.0), c.real("B", 0.0), c.real("C", 0.0), c.real("D", 0.0),
                              c.real("N_ROWS", 1.0), c.real("ITERS", 1.0))
    var out = List[List[Float64]]()
    var one: List[Float64] = [rate]
    out.append(one^)
    return out^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        if c.op == "GBDT":
            results = _gbdt(c)
        elif c.op == "ADA":
            results = _ada(c)
        elif c.op == "AUTO_LR":
            results = _auto_lr(c)
        else:
            raise Error("unknown boosting operation " + c.op)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) != len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _boosting_file(unit: Int) raises:
    var paths = oracle_index("boosting")
    var fx = oracle_read(paths[unit], "boosting")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a fit or a closed form)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_boosting_oracle() raises:
    publish_host_images()
    publish_host_members()
    var n = len(oracle_index("boosting"))
    require(n == BOOSTING_ORACLE_FILES, "src/checks/oracle_fixtures/boosting/INDEX lists " + String(n)
            + " files, expected " + String(BOOSTING_ORACLE_FILES))
    check_cases("boosting oracle", n, _boosting_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
