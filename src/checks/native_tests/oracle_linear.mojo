# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_linear regressors' and isotonic fits against their pinned reference fixtures (lane oracle-G6, 2026-12-04).

`PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`, `HuberRegressor`, `BayesianRidge`, `ARDRegression`,
`Lars`, `LassoLars`, `QuantileRegressor`, `IsotonicRegression`, the SGD family (`SGDRegressor`, `SGDClassifier`,
`Perceptron`, `PassiveAggressiveClassifier`, `PassiveAggressiveRegressor`, `SGDOneClassSVM`), `RidgeClassifier`,
`RidgeCV`, `Lasso`, `ElasticNet`, `LassoCV`, `ElasticNetCV`, `LogisticRegressionCV` and
`LogisticRegression` (op QN: the door's QN
request on the host QN entry, glm/host/logistic_native_host.mojo `qn_host_native_v1`) each have one file under
checks/oracle_fixtures/linear/ (written once, offline, by tools/oracle/gen_linear.py from scikit-learn; the file
names the reference and its version). A case holds the door's request: the fit route (`op`), the rows (`items`), the
features (word D), the int words IP_* and float words FP_* in the order the door lists them
(bindings/x_linear_regressors_unpack.mojo; isotonic core/xlinear_member.mojo `_isotonic_fit`), X and y (+ weights) as float32 words.
This check sizes the buffers as the door does (x_linear/door_run.mojo `xl_fit_sizes`), runs the host fit entry the
door's XL_OP_FIT reaches on the host column (x_linear/x_linear_host_impl.mojo `x_linear_fit_host`), and compares
output slot k with the result words from word OUT<k>_AT on. Lasso and ElasticNet (op CD) run the door's
coordinate-descent request (bindings/x_linear_cd_unpack.mojo) on the host solver entry
(solver/ops_entry_host.mojo `solver_ops_host_v1`, core/solver_entry_table.mojo `solver_cd_fit_call`); their output
slots are the coefficients and the intercept.

The files run in order on the calling thread: each fit already spreads its row passes across every host core
(x_linear/ops_host.mojo `par_rows`), so a second pool over the files would nest the host pool.

    pixi run mojo run -I . checks/native_tests/oracle_linear.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from x_linear.door_run import (
    ALGO_GLM, ALGO_HUBER, ALGO_BAYES, ALGO_ARD, ALGO_LARS, ALGO_QUANTILE, ALGO_ISOTONIC, ALGO_SGD, ALGO_RIDGE,
    ALGO_ENETCV, ALGO_LOGCV, XlFitSizes, xl_fit_sizes, xl_sgd_sizes, xl_ridge_class_sizes, xl_ridge_cv_sizes,
    xl_enetcv_sizes, xl_logcv_sizes,
)
from solver.solver_entry_table import solver_cd_fit_call
from solver.ops_entry_host import solver_ops_host_v1
from glm.logistic_native_api import QnFitRequest, QnNativeDriver
from glm.host.logistic_native_host import qn_host_native_v1
from x_linear.x_linear_host_impl import x_linear_fit_host
from x_linear.cd import ECV_IP_WORDS  # lane w612a: the ElasticNetCV request's one int-word count

#: One file per public estimator of the family.
comptime LINEAR_ORACLE_FILES = 24


def _algo(op: String) raises -> Int:
    if op == "GLM":
        return ALGO_GLM
    if op == "HUBER":
        return ALGO_HUBER
    if op == "BAYES":
        return ALGO_BAYES
    if op == "ARD":
        return ALGO_ARD
    if op == "LARS":
        return ALGO_LARS
    if op == "QUANTILE":
        return ALGO_QUANTILE
    if op == "ISOTONIC":
        return ALGO_ISOTONIC
    if op == "SGD":
        return ALGO_SGD
    if op == "RIDGE":
        return ALGO_RIDGE
    if op == "ENETCV":
        return ALGO_ENETCV
    if op == "LOGCV":
        return ALGO_LOGCV
    raise Error("unknown linear fit route " + op)


def _sizes(c: OracleCase, algo: Int, n: Int, d: Int) -> XlFitSizes:
    """The door's buffer words for the case's route (x_linear/door_run.mojo)."""
    if algo == ALGO_SGD:
        return xl_sgd_sizes(c.word("PROBLEMS", 1), n, d)
    if algo == ALGO_RIDGE:
        if c.has_word("IP_CODES"):
            return xl_ridge_class_sizes(c.word("TARGETS", 1), n, d)
        return xl_ridge_cv_sizes(n, d, c.word("IP_GRID", 1))
    if algo == ALGO_ENETCV:
        return xl_enetcv_sizes(d, c.word("GRID", 1), c.word("FOLDS", 5), c.word("L1S", 1))
    if algo == ALGO_LOGCV:
        return xl_logcv_sizes(n, d, c.word("KP", 1), c.word("FOLDS", 5), c.word("NCS", 1))
    return xl_fit_sizes(algo, n, d, c.word("FIT_INTERCEPT", 1) != 0)


def _cd(c: OracleCase) raises -> List[Float32]:
    """Lasso / ElasticNet: the door's coordinate-descent request (bindings/x_linear_cd_unpack.mojo) on the host
    solver entry; [coef d | intercept]."""
    var n = c.items
    var d = c.word("D", 1)
    var x = c.ins[0].words.copy()
    var y = c.ins[1].words.copy()
    var sw = List[Float32]()
    var sw_addr = 0
    if c.word("SW", 0) != 0:
        sw = c.ins[2].words.copy()
        sw_addr = Int(sw.unsafe_ptr())
    var coef = List[Float32](length=d + 1, fill=Float32(0))
    var info = List[Float32](length=2, fill=Float32(0))  # intercept, dual_gap_ (lane w520-s1a)
    _ = solver_cd_fit_call(solver_ops_host_v1, Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(coef.unsafe_ptr()),
                           Int(info.unsafe_ptr()), sw_addr, n, d, c.word("FIT_INTERCEPT", 1) != 0,
                           c.word("EPOCHS", 1000), False, c.word("ROW_MAJOR", 1) != 0, c.real("ALPHA", 1.0),
                           c.real("L1_RATIO", 1.0), c.real("TOL", 1e-3))
    coef[d] = info[0]
    _ = len(x)
    _ = len(y)
    _ = len(sw)
    return coef^


def _qn(c: OracleCase) raises -> List[Float32]:
    """LogisticRegression: the door's QN request (bindings/logistic_native_door.mojo: l2 = 1 / C through
    core/logistic_config.mojo `logistic_strength_plan`, tol and tol / 100, lbfgs_memory 5, penalty_normalized) on the
    host QN entry; the weight words [coef feature-major, targets inner | intercepts]."""
    var n = c.items
    var d = c.word("D", 1)
    var t = c.word("TARGETS", 1)
    var intercept = c.word("INTERCEPT", 1) != 0
    var x = c.ins[0].words.copy()
    var y = c.ins[1].words.copy()
    var sw = List[Float32]()
    var sw_addr = 0
    if c.word("SW", 0) != 0:
        sw = c.ins[2].words.copy()
        sw_addr = Int(sw.unsafe_ptr())
    var w = List[Float32](length=t * (d + (1 if intercept else 0)), fill=Float32(0))
    var info = List[Float32](length=4, fill=Float32(0))
    var status = List[Int32](length=1, fill=Int32(0))
    var request = QnFitRequest(Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(w.unsafe_ptr()), Int(info.unsafe_ptr()),
                               sw_addr, Int(status.unsafe_ptr()), n, d, c.word("CLASSES", 2), c.word("MAX_ITER", 100),
                               c.word("LS_MAX", 50), c.word("MEMORY", 5), intercept, c.word("NORMALIZED", 1) != 0,
                               c.word("LOSS", 0), c.real("L1", 0.0), c.real("L2", 1.0), c.real("GTOL", 1e-4),
                               c.real("CTOL", 1e-6), 0.0)
    _ = QnNativeDriver(qn_host_native_v1).fit(request)
    if status[0] != 0:
        raise Error("QN fit: non-finite status " + String(status[0]))
    _ = len(x)
    _ = len(y)
    _ = len(sw)
    _ = len(info)
    return w^


def _fit(c: OracleCase) raises -> List[Float32]:
    """The case's request on the host fit entry; the result words."""
    if c.op == "CD":
        return _cd(c)
    if c.op == "QN":
        return _qn(c)
    var algo = _algo(c.op)
    var n = c.items
    var d = c.word("D", 1)
    var ipl = List[Int32]()
    for k in range(len(c.word_names)):  # small-loop(the request's int words, in the door's order)
        if c.word_names[k].startswith("IP_"):
            ipl.append(Int32(c.word_values[k]))
    if algo == ALGO_ENETCV:
        # lane w612a: the pinned cases carry the cross-validated fit's eight words; the request is the one count the
        # entry reads (x_linear/cd.mojo ECV_IP_WORDS: ip[8] no path, ip[9] no coef_init; lane w689: ip[10] cyclic,
        # ip[11] seed 0), sent whole as the member sends it (the entry refuses another count)
        for _ in range(len(ipl), ECV_IP_WORDS):  # small-loop(the path and selection words)
            ipl.append(Int32(0))
    var fpl = List[Float32]()
    for k in range(len(c.float_names)):  # small-loop(the request's float words, in the door's order)
        if c.float_names[k].startswith("FP_"):
            fpl.append(Float32(c.float_values[k]))
    var sz = _sizes(c, algo, n, d)
    var x = c.ins[0].words.copy()
    var y = c.ins[1].words.copy()
    var res = List[Float32](length=max(sz.out, 1), fill=Float32(0))
    var dims: List[Int] = [n, d, len(x), len(y), sz.out, sz.fw, sz.iw, len(ipl), len(fpl)]
    _ = x_linear_fit_host(algo, Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), dims, ipl, fpl, Int(res.unsafe_ptr()))
    _ = len(x)
    _ = len(y)
    return res^


def _slot(c: OracleCase, res: List[Float32], k: Int) raises -> List[Float64]:
    var at = c.word("OUT" + String(k) + "_AT", -1)
    var count = c.outs[k].count
    if c.op == "LOGCV" and at == c.word("KP", 1) * (c.word("D", 1) + 1) + 2 and at + 2 * count <= len(res):
        # LogisticRegressionCV's fold scores: float64, two of the fit's words each (lane w999)
        var scores = List[Float64](capacity=count)
        for i in range(count):  # small-loop(one output slot's scores)
            scores.append(bitcast[DType.float64, 1](SIMD[DType.float32, 2](res[at + 2 * i], res[at + 2 * i + 1])))
        return scores^
    if at < 0 or at + count > len(res):
        raise Error(c.label() + " out " + String(k) + ": result words [" + String(at) + ", " + String(at + count)
                    + ") outside the " + String(len(res)) + " the fit writes")
    var part = List[Float32](length=count, fill=Float32(0))
    for i in range(count):  # small-loop(one output slot's words)
        part[i] = res[at + i]
    return widen(part)


def _run_case(c: OracleCase) raises:
    var res = List[Float32]()
    try:
        res = _fit(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for k in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, k, _slot(c, res, k))


def _linear_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("linear")
    var fx = oracle_read(paths[unit], "linear")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a whole fit)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_linear_oracle() raises:
    var n = len(oracle_index("linear"))
    require(n == LINEAR_ORACLE_FILES, "src/checks/oracle_fixtures/linear/INDEX lists " + String(n) + " files, expected "
            + String(LINEAR_ORACLE_FILES) + " (one per public estimator)")
    check_cases_serial("linear oracle", n, _linear_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
