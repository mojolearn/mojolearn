# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The scikit-learn comparisons of the old linear sanity script that no pinned fixture held (audit parity-tests E
chunk 1, 2026-12-09; bindings/mojolearn/tests/test_x_linear_sanity.py at e8b04101e1^, cases "lars-crossing",
"cd-pos", "logistic-cv-w", "sgd-w", "ridge-w"), against fixtures pinned once, offline, by
tools/oracle/gen_parity_linear.py under src/checks/native_tests/fixtures/parity_linear/ (one file per estimator,
listed in its INDEX):

    Lars                  correlated features where an active coefficient crosses zero: least squares (DEVIATION 5010)
    LassoCV, ElasticNetCV positive=True (every coefficient >= 0)
    LogisticRegressionCV  sample_weight (fit and score weights)
    SGDClassifier         class weights: a dict (binary) and 'balanced' with sample weights (multiclass)
    Perceptron            class_weight='balanced' with sample weights
    RidgeClassifier       class_weight='balanced' with sample weights (the core's row weights)

A case is the door's request in the format of checks/oracle_fixtures/linear/ (checks/native_tests/oracle_fixture.mojo
reads it); each runs on the host fit entry the door's XL_OP_FIT reaches on the host column
(x_linear/x_linear_host_impl.mojo `x_linear_fit_host`), sized as the door sizes it (x_linear/door_run.mojo), exactly
as checks/native_tests/oracle_linear.mojo runs the family's pinned files; output slot k is compared with the result
words from word OUT<k>_AT on.

Serial by nature here (the reason oracle_linear.mojo gives): each fit already spreads its row passes across every
host core (x_linear/ops_host.mojo `par_rows`), so a second pool over the files would nest the host pool; the files
run in order on the calling thread through `check_cases_serial`.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, fixture_path, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from x_linear.door_run import (
    ALGO_GLM, ALGO_HUBER, ALGO_BAYES, ALGO_ARD, ALGO_LARS, ALGO_QUANTILE, ALGO_ISOTONIC, ALGO_SGD, ALGO_RIDGE,
    ALGO_ENETCV, ALGO_LOGCV, XlFitSizes, xl_fit_sizes, xl_sgd_sizes, xl_ridge_class_sizes, xl_ridge_cv_sizes,
    xl_enetcv_sizes, xl_logcv_sizes,
)
from x_linear.x_linear_host_impl import x_linear_fit_host
from x_linear.cd import ECV_IP_WORDS  # lane w612a: the ElasticNetCV request's one int-word count

comptime PARITY_LINEAR_FAMILY = "parity_linear"
#: Lars, LassoCV, ElasticNetCV, LogisticRegressionCV, SGDClassifier, Perceptron, RidgeClassifier.
comptime PARITY_LINEAR_FILES = 7


def _index() raises -> List[String]:
    """The fixture paths in the order of fixtures/parity_linear/INDEX (one file name a line)."""
    var f = open(fixture_path(PARITY_LINEAR_FAMILY, "INDEX"), "r")
    var text = f.read()
    f.close()
    var paths = List[String]()
    for raw in text.splitlines():
        var name = String(String(raw).strip())
        if name.byte_length() > 0:
            paths.append(fixture_path(PARITY_LINEAR_FAMILY, name))
    return paths^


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
    """The door's buffer words for the case's route (x_linear/door_run.mojo), as oracle_linear.mojo sizes them."""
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


def _fit(c: OracleCase) raises -> List[Float32]:
    """The case's request on the host fit entry; the result words."""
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


def _nonnegative(c: OracleCase, res: List[Float32]) raises:
    """positive=True: every fitted coefficient (slot 0) is >= 0, the old script's own assertion."""
    if c.word("IP_POSITIVE", 0) == 0 or len(c.outs) == 0:
        return
    var coef = _slot(c, res, 0)
    for j in range(len(coef)):  # small-loop(the case's coefficients)
        require(coef[j] >= 0.0, c.label() + ": positive=True fitted coef[" + String(j) + "] = " + String(coef[j]))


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
    _nonnegative(c, res)


def _parity_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = _index()
    var fx = oracle_read(paths[unit], PARITY_LINEAR_FAMILY)
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a whole fit)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_parity_linear() raises:
    var n = len(_index())
    require(n == PARITY_LINEAR_FILES, "fixtures/parity_linear/INDEX lists " + String(n) + " files, expected "
            + String(PARITY_LINEAR_FILES))
    check_cases_serial("parity linear", n, _parity_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
