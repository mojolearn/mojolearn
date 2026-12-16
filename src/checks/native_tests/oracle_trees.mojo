# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The trees family against its pinned scikit-learn fixtures (lane oracle-G2b, 2026-12-04).

`DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor` (the two classifiers also on a y of two outputs, op MULTI_FIT, lane trees-multioutput),
`ExtraTreesClassifier`, `ExtraTreesRegressor`, `IsolationForest`: one file each
under checks/oracle_fixtures/trees/ (written once, offline, by tools/oracle/gen_trees.py, which says why the trees
are the same: fewer than 128 rows, every node's best partition clear, the query rows off every node's gap). A case
fits on the host image the way the door does (`py2mojo_forest_fits.rf_fit`: `_rf_config`, `forest_request`,
`_rf_fit_forest`) and predicts on the STRICT route (`sequential`) or, with GROVES, the RESIDENT route
(`parallel_groves`). ExtraTrees fits and predicts through the host image's typed fit and walk
(`bm_trees_et_fits.et_fit` / `et_predict`); IsolationForest through the host column's fit-and-query
(isolation_forest/iforest_host_impl.mojo `iforest_run_host`, the binding's `iforest_run` contract). The cases are independent fits across the host cores (`check_cases`), each with its own
parallel builder.

    pixi run mojo run -I . checks/native_tests/oracle_trees.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from checks.native_tests.py2mojo_forest_fits import RfSpec, rf_fit, predict, INT32_MAX
from checks.native_tests.bm_trees_et_fits import EtSpec, et_fit, et_predict
from checks.native_tests.trees_multi_fits import rf_fit_multi, rf_fit_multi_reg, compact_proba
from ensemble.forest_config_run import FOREST_FEATURES_ALL
from isolation_forest.iforest_host_impl import iforest_run_host

#: One file per public name of the family covered here.
comptime TREES_ORACLE_FILES = 7


def _et(c: OracleCase) raises -> List[List[Float64]]:
    var classifier = c.word("CLASSIFIER", 1) != 0
    var x = c.ins[0].words.copy()
    var y = c.ins[1].words.copy()
    var q = c.ins[2].words.copy()
    var spec = EtSpec(classifier, c.word("TREES", 1), 0)
    var forest = et_fit(spec, x, c.word("N", 1), c.word("D", 1), y, c.word("K", 0))
    var got = et_predict(forest, q, c.word("NT", 1))
    var res = List[List[Float64]]()
    res.append(widen(got))
    _ = x^
    _ = y^
    _ = q^
    return res^


def _iforest(c: OracleCase) raises -> List[List[Float64]]:
    """IsolationForest(n_estimators=TREES, max_samples=N): max_samples an int, max_depth None, max_features 1.0, no
    bootstrap, random_state 0, contamination 'auto'."""
    var n = c.word("N", 1)
    var d = c.word("D", 1)
    var nt = c.word("NT", 1)
    var want = c.word("WANT", 0)
    var x = c.ins[0].words.copy()
    var q = c.ins[1].words.copy()
    var run = iforest_run_host(Int(x.unsafe_ptr()), Int(q.unsafe_ptr()), n, d, nt, c.word("TREES", 1), 1, n, 1.0, -1,
                               0, d, 1.0, False, 0, True, 0.0, want)
    _ = x^
    _ = q^
    var out = List[Float64](length=nt, fill=0.0)
    for i in range(nt):  # driver-loop: over the query rows (a widening copy)
        out[i] = Float64(run.labels[i]) if want == 2 else Float64(run.values[i])
    var res = List[List[Float64]]()
    res.append(out^)
    return res^


def _multi(c: OracleCase) raises -> List[List[Float64]]:
    """op MULTI_FIT (lane trees-multioutput): a DecisionTreeClassifier / RandomForestClassifier (bootstrap False,
    every feature) fitted on NO label outputs (`trees_multi_fits.rf_fit_multi`: the host image's multi-output fit),
    predict_proba on the STRICT route compacted to every output's classes side by side."""
    var n = c.word("N", 1)
    var d = c.word("D", 1)
    var n_out = c.word("NO", 2)
    var depth = c.word("DEPTH", 0)
    var nt = c.word("NT", 1)
    var spec: RfSpec
    if c.word("FOREST", 0) != 0:
        spec = RfSpec(True, c.word("TREES", 1), 0)
        spec.bootstrap = False
        spec.features = FOREST_FEATURES_ALL
        spec.max_depth = depth if depth > 0 else INT32_MAX
    else:
        spec = RfSpec.decision_tree(True, depth if depth > 0 else INT32_MAX)
    spec.criterion = c.word("CRIT", 0)
    var x = c.ins[0].words.copy()
    var y = c.ins[1].words.copy()
    var weights = List[Float32]()
    if c.word("WEIGHTED", 0) != 0:
        weights = c.ins[2].words.copy()
    var counts = List[Int]()
    var stride = 2
    for o in range(n_out):  # small-loop(the fixture's outputs)
        counts.append(Int(c.ins[3].words[o]))
        if counts[o] > stride:
            stride = counts[o]
    var q = c.ins[4].words.copy()
    var codes = List[Int32](length=n * n_out, fill=Int32(0))
    for i in range(n * n_out):  # driver-loop: over the fixture's codes (the core's int32 words)
        codes[i] = Int32(Int(y[i]))
    var forest = rf_fit_multi(spec, x, n, d, codes, n_out, stride, weights)
    var votes = predict(forest, q, nt)
    var res = List[List[Float64]]()
    res.append(widen(compact_proba(votes, nt, n_out, stride, counts)))
    _ = x^
    _ = q^
    return res^


def _multi_reg(c: OracleCase) raises -> List[List[Float64]]:
    """op MULTI_REG_FIT (lane trees-multi2): a DecisionTreeRegressor / RandomForestRegressor (bootstrap False, every
    feature) fitted on NO targets (`trees_multi_fits.rf_fit_multi_reg`: the host image's multi-output regressor fit),
    predict on the STRICT route (NT x NO)."""
    var n = c.word("N", 1)
    var d = c.word("D", 1)
    var n_out = c.word("NO", 2)
    var depth = c.word("DEPTH", 0)
    var nt = c.word("NT", 1)
    var spec: RfSpec
    if c.word("FOREST", 0) != 0:
        spec = RfSpec(False, c.word("TREES", 1), 0)
        spec.bootstrap = False
        spec.features = FOREST_FEATURES_ALL
        spec.max_depth = depth if depth > 0 else INT32_MAX
    else:
        spec = RfSpec.decision_tree(False, depth if depth > 0 else INT32_MAX)
    var x = c.ins[0].words.copy()
    var y = c.ins[1].words.copy()
    var weights = List[Float32]()
    if c.word("WEIGHTED", 0) != 0:
        weights = c.ins[2].words.copy()
    var q = c.ins[3].words.copy()
    var forest = rf_fit_multi_reg(spec, x, n, d, y, n_out, weights)
    var values = predict(forest, q, nt)
    var res = List[List[Float64]]()
    res.append(widen(values))
    _ = x^
    _ = q^
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "ET_FIT":
        return _et(c)
    if c.op == "MULTI_FIT":
        return _multi(c)
    if c.op == "MULTI_REG_FIT":
        return _multi_reg(c)
    if c.op == "IF_RUN":
        return _iforest(c)
    if c.op != "TREE_FIT":
        raise Error("unknown trees operation " + c.op)
    var classifier = c.word("CLASSIFIER", 1) != 0
    var n = c.word("N", 1)
    var d = c.word("D", 1)
    var k = c.word("K", 0)
    var depth = c.word("DEPTH", 0)
    var nt = c.word("NT", 1)
    var spec: RfSpec
    if c.word("FOREST", 0) != 0:
        spec = RfSpec(classifier, c.word("TREES", 1), 0)
        spec.bootstrap = False
        spec.features = FOREST_FEATURES_ALL
        spec.max_depth = depth if depth > 0 else INT32_MAX
    else:
        spec = RfSpec.decision_tree(classifier, depth if depth > 0 else INT32_MAX)
    spec.criterion = c.word("CRIT", 0)
    var x = c.ins[0].words.copy()
    var y = c.ins[1].words.copy()
    var q = c.ins[3].words.copy()
    var weights = List[Float32]()
    if c.word("WEIGHTED", 0) != 0:
        weights = c.ins[2].words.copy()
    var codes = List[Int32]()
    var targets = List[Float32]()
    if classifier:
        codes = List[Int32](length=n, fill=Int32(0))
        for i in range(n):  # driver-loop: over the fixture rows (the class codes as the door's int32 words)
            codes[i] = Int32(Int(y[i]))
    else:
        targets = y.copy()
    var forest = rf_fit(spec, x, n, d, codes, targets, k, weights)
    var got = predict(forest, q, nt, c.word("GROVES", 0) != 0)
    var res = List[List[Float64]]()
    res.append(widen(got))
    _ = x^
    _ = q^
    return res^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _trees_file(unit: Int) raises:
    var paths = oracle_index("trees")
    var fx = oracle_read(paths[unit], "trees")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_trees_oracle() raises:
    var n = len(oracle_index("trees"))
    require(n == TREES_ORACLE_FILES, "src/checks/oracle_fixtures/trees/INDEX lists " + String(n) + " files, expected "
            + String(TREES_ORACLE_FILES))
    check_cases("trees oracle", n, _trees_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
