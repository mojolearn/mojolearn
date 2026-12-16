# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The probabilistic classifiers against their pinned reference fixtures (lane oracle-G5b, 2026-12-04).

`GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB`, `CategoricalNB`, `LinearDiscriminantAnalysis` and
`QuadraticDiscriminantAnalysis` each have one file under checks/oracle_fixtures/classify/ (written once, offline, by
tools/oracle/gen_classify.py from scikit-learn 1.9.1; the family's words are in its docstring). Each case runs the
typed programs the doors and the members build (bindings/prep_classify_prog_run.mojo) on the host column, through
the shared host runs:

    GaussianNB, the discrete kinds   prep_cls_host.mojo `gnb_fit`, `dnb_fit`, `cls_scores` (core/naive_bayes_member.mojo
                                     `_fit_gaussian`, `_fit_discrete`, `_score`)
    CategoricalNB                    prep_nb_bm_host.mojo `cat_fit`, `cat_blocks`, `cat_proba`
    LDA, QDA                         prep_da_host.mojo `lda_fit`, `lda_transform`, `lda_scores`, `qda_fit`,
                                     `qda_scores` (core/discriminant_member.mojo `_fit_lda`, `_fit_qda`, `_score`)

The fitted blocks, predict_proba, predict_log_proba and predict are compared; LDA's transform with each column's sign
fixed so its largest-magnitude entry is positive (the generator applies the same rule). Each file is an independent
unit across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_classify.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from x_prep.prep_classify_prog_run import (
    CLS_KIND_GNB, CLS_KIND_MNB, CLS_KIND_BNB, CLS_KIND_CNB, CLS_KIND_CAT,
)
from checks.native_tests.prep_cls_host import ClsAnswer, gnb_fit, dnb_fit, cls_scores
from checks.native_tests.prep_nb_bm_host import cat_empty, cat_fit, cat_blocks, cat_proba
from checks.native_tests.prep_da_host import lda_fit, lda_transform, lda_scores, qda_fit, qda_scores

#: One file per public name of the family.
comptime CLASSIFY_ORACLE_FILES = 7


def _codes(c: OracleCase, slot: Int) -> List[Int32]:
    """The class codes (stored as float32 values 0..K-1)."""
    var values = c.ins[slot].words.copy()
    var out = List[Int32](length=len(values), fill=0)
    for i in range(len(values)):  # driver-loop: over the class codes (a conversion of the fixture)
        out[i] = Int32(Int(values[i]))
    return out^


def _weights(c: OracleCase, slot: Int) -> List[Float32]:
    if c.word("WEIGHTED", 0) == 0:
        return List[Float32]()
    return c.ins[slot].words.copy()


def _priors(c: OracleCase, slot: Int) -> List[Float64]:
    if c.word("NPRI", 0) == 0:
        return List[Float64]()
    return c.ins[slot].wide.copy()


def _code_values(codes: List[Int32]) -> List[Float64]:
    var out = List[Float64](length=len(codes), fill=0.0)
    for i in range(len(codes)):  # small-loop(oracle: the predicted codes)
        out[i] = Float64(Int(codes[i]))
    return out^


def _answer(mut out: List[List[Float64]], a: ClsAnswer, log: Bool):
    out.append(widen(a.proba))
    if log:
        out.append(widen(a.log_proba))
    out.append(_code_values(a.codes))


def _gnb(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var K = c.word("K", 1)
    var m = gnb_fit(c.ins[0].words, _codes(c, 1), _weights(c, 3), n, d, K, _priors(c, 4),
        c.real("VAR_SMOOTHING", 1e-9))
    var out = List[List[Float64]]()
    out.append(widen(m.theta))
    out.append(widen(m.var_))
    out.append(widen(m.class_prior))
    out.append(widen(m.class_count))
    var records = List[List[Float32]]()
    records.append(m.theta.copy())
    records.append(m.var_.copy())
    records.append(m.cst.copy())
    _answer(out, cls_scores(CLS_KIND_GNB, c.ins[2].words, c.word("M", 0), d, K, records^, False, 0.0, False), True)
    return out^


def _dnb(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var K = c.word("K", 1)
    var w = c.word("KIND", 1)
    var kind = CLS_KIND_MNB if w == 1 else (CLS_KIND_BNB if w == 2 else CLS_KIND_CNB)
    var has_threshold = c.word("HAS_THRESHOLD", 0) != 0
    var threshold = c.real("THRESHOLD", 0.0)
    var m = dnb_fit(kind, c.ins[0].words, _codes(c, 1), _weights(c, 3), n, d, K, c.real("ALPHA", 1.0),
        c.word("PRIOR", 1), _priors(c, 4), has_threshold, threshold, c.word("NORM", 0) != 0)
    var out = List[List[Float64]]()
    out.append(widen(m.class_count))
    out.append(widen(m.feature_count))
    out.append(widen(m.log_prior))
    out.append(widen(m.log_prob))
    var records = List[List[Float32]]()
    if kind == CLS_KIND_BNB:
        records.append(m.w.copy())
        records.append(m.bias.copy())
    else:
        records.append(m.log_prob.copy())
        # ComplementNB adds the class log prior only with one class
        records.append(m.log_prior.copy() if kind == CLS_KIND_MNB else List[Float32]())
    _answer(out, cls_scores(kind, c.ins[2].words, c.word("M", 0), d, K, records^, has_threshold, threshold, False),
        True)
    return out^


def _cat(c: OracleCase) raises -> List[List[Float64]]:
    var d = c.word("D", 0)
    var K = c.word("K", 1)
    var mincat = c.word("MINCAT", 0)
    # min_categories as one integer: the door's admission writes it for every feature
    var mins = List[Int](length=d, fill=mincat) if mincat > 0 else List[Int]()
    var m = cat_fit(cat_empty(), c.ins[0].words, _codes(c, 1), _weights(c, 3), d, K, c.real("ALPHA", 1.0),
        mincat > 0, mins, False)
    var out = List[List[Float64]]()
    out.append(widen(m.cnt))
    out.append(widen(m.clp))
    var ncat = List[Float64](length=d, fill=0.0)
    for j in range(d):  # small-loop(oracle: n_categories_ per feature)
        ncat[j] = Float64(m.ncat[j])
    out.append(ncat^)
    out.append(widen(cat_blocks(m.flp, d, K, m.cmax, m.ncat)))
    var p = cat_proba(m, c.ins[2].words, c.word("M", 0), d, K)
    out.append(widen(p.proba))
    out.append(_code_values(p.codes))
    return out^


def _signed_columns(t: List[Float32], n: Int, w: Int) -> List[Float64]:
    """Each column's sign so its largest-magnitude entry is positive (gen_classify.py `sign_columns`)."""
    var out = widen(t)
    for j in range(w):  # small-loop(oracle: the transform's columns)
        var at = 0
        for i in range(n):  # small-loop(oracle: one column's rows)
            if abs(out[i * w + j]) > abs(out[at * w + j]):
                at = i
        if out[at * w + j] < 0:
            for i in range(n):  # small-loop(oracle: one column's rows)
                out[i * w + j] = -out[i * w + j]
    return out^


def _shrinkage(c: OracleCase) -> Float64:
    """The door's `da_shrinkage` word: -1.0 for 'auto', else the float."""
    return -1.0 if c.word("SHRINK", 0) == 2 else c.real("SHRINKAGE", 0.0)


def _lda(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var K = c.word("K", 1)
    var M = c.word("M", 0)
    var solver = c.word("SOLVER", 0)
    var m = lda_fit(c.ins[0].words, _codes(c, 1), n, d, K, solver, c.word("SHRINK", 0) != 0, _shrinkage(c),
        c.word("STORE_COV", 0) != 0, _priors(c, 3), True)
    var out = List[List[Float64]]()
    out.append(widen(m.pub_coef))
    out.append(widen(m.pub_inter))
    _answer(out, lda_scores(m, c.ins[2].words, M, d), False)
    if c.word("TRANSFORM", 0) != 0:
        out.append(widen(m.evr))
        out.append(_signed_columns(lda_transform(m, c.ins[2].words, M, d, solver == 2), M, m.width))
    if c.word("STORE_COV", 0) != 0:
        out.append(widen(m.cov))
    return out^


def _qda(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var K = c.word("K", 1)
    var M = c.word("M", 0)
    var store = c.word("STORE_COV", 0) != 0
    var m = qda_fit(c.ins[0].words, _codes(c, 1), n, d, K, False, c.real("REG_PARAM", 0.0), False, 0.0, store,
        _priors(c, 3), True)
    var out = List[List[Float64]]()
    out.append(widen(m.mean))
    out.append(widen(m.scalings))
    _answer(out, qda_scores(m, c.ins[2].words, M, d, False), True)
    if K == 2:
        out.append(widen(qda_scores(m, c.ins[2].words, M, d, True).scores))
    if store:
        out.append(widen(m.cov))
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "CLS_OP_GNB":
        return _gnb(c)
    if c.op == "CLS_OP_DNB":
        return _dnb(c)
    if c.op == "CLS_OP_CAT":
        return _cat(c)
    if c.op == "CLS_OP_LDA":
        return _lda(c)
    if c.op == "CLS_OP_QDA":
        return _qda(c)
    raise Error("unknown classify operation " + c.op)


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


def _classify_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("classify")
    var fx = oracle_read(paths[unit], "classify")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a few native programs)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_classify_oracle() raises:
    var n = len(oracle_index("classify"))
    require(n == CLASSIFY_ORACLE_FILES, "src/checks/oracle_fixtures/classify/INDEX lists " + String(n)
            + " files, expected " + String(CLASSIFY_ORACLE_FILES) + " (one per public name)")
    check_cases("classify oracle", n, _classify_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
