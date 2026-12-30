# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""A FITTED ESTIMATOR OF THE CALLER'S, GIVEN AS A VALUE TO A SESSION'S FUNCTION (lane w927a, 2026-12-25; restated by lane
w1094 to what lane w1087 serves). Such an estimator goes into the node by its saved words (autograd/member_node.mojo
`member_fitted_text`), its fit with it. The one here is an SVC fitted with a fingerprint kernel, whose own model file is
refused (svm/archive_member_svm.mojo) and whose words are the walk of its state, the fingerprint rows with it
(core/member_meta_archive.mojo `_handover_bytes`): s.function('FrozenEstimator', positional=[svc]) answers as the SVC does.

By hand, as identity.w1087.copied-fingerprint-svc: SVC(kernel='minmax', C=10) on the counts (4, 0), (0, 4) with the labels
5, 7. The rows share no count, so the kernel matrix is the identity, both multipliers are 1 and the intercept is 0: the
decision is k(x, second) - k(x, first), which is -1 at (4, 0), 1 at (0, 4) and -2/4 at (2, 0).

No verify test states it: a verify table gives an estimator as a whole value, never inside a call's list of arguments.
Serial: the calls of one session."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TREE, TREE_LIST
from mojo_api.values import SchemaValue
from native.parity_b_common import Kw, pb_new, pb_free, pb_fit_labels, f64s
from native.parity_c_common import call0, field_at, kw_text, put_ints, ints2
from native.parity_c_session import s_new, s_tensor, s_numpy


def _listed(handle: Int) -> SchemaValue:
    """The list [the estimator] as one TREE: per node two words (kind | count << 8, the handle), a number and a text."""
    var v = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
    var words: List[Int64] = [Int64(TREE_LIST | (1 << 8)), Int64(0), Int64(SCHEMA_VALUE_ESTIMATOR), Int64(handle)]
    v.exact = words^
    v.numbers = List[Float64](length=2, fill=0.0)
    var texts: List[String] = [String(""), String("")]
    v.texts = texts^
    return v^


def _first_output(s: Int, call: Kw) raises -> Int:
    """The first tensor that the node `call` answers."""
    var fields = call0(s, String("function"), call)
    var at = field_at(fields, String("outputs"))
    require(at >= 0, "the node answered no outputs")
    return Int(f64s(fields[at])[0])


def _frozen_answers(s: Int, svc: Int, want: List[Float64], when: String) raises:
    """FrozenEstimator(svc) made in session `s` from the caller's `svc` as it is now decides the three rows (4, 0), (0, 4)
    and (2, 0) as `want` says."""
    var make = kw_text("function", String("FrozenEstimator"))
    make.put_value("positional", _listed(svc))
    var frozen = _first_output(s, make)
    var asked: List[Float32] = [4.0, 0.0, 0.0, 4.0, 2.0, 0.0]
    var rows = s_tensor(s, asked, ints2(3, 2))
    var ask = kw_text("function", String("FrozenEstimator.decision_function"))
    ask.put_text("arguments", "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}")
    put_ints(ask, "inputs", ints2(frozen, rows))
    var got = s_numpy(s, _first_output(s, ask))
    require(len(got) == 3, when + ": the frozen SVC answered " + String(len(got)) + " decisions for three rows")
    for i in range(3):  # small-loop(three rows)
        require(abs(got[i] - want[i]) <= 1e-5, when + ": the decision of row " + String(i) + " is " + String(got[i])
                + ", want " + String(want[i]))


def test_a_fitted_estimator_goes_into_a_node_with_its_fit() raises:
    """Given to three calls of one session: twice as it is (the second call reads the text the first one wrote,
    `MemberTexts`), then fitted again on the same rows with the labels the other way round, so its handle is the same and
    its fit is not: the decision is then k(x, first) - k(x, second), each value's sign turned. Fails when the text of an
    estimator is kept by its handle alone: the third call answers as the first."""
    var kw = Kw()
    kw.put_text("kernel", "minmax")
    kw.put_float("C", 10.0)
    var svc = pb_new(String("SVC"), kw)
    try:
        var x: List[Float32] = [4.0, 0.0, 0.0, 4.0]
        var y: List[Float32] = [5.0, 7.0]
        pb_fit_labels(svc, x, 2, 2, y, 1)
        var s = s_new()
        try:
            _frozen_answers(s, svc, [-1.0, 1.0, -0.5], String("as fitted"))
            _frozen_answers(s, svc, [-1.0, 1.0, -0.5], String("given again"))
            var turned: List[Float32] = [7.0, 5.0]
            pb_fit_labels(svc, x, 2, 2, turned, 1)
            _frozen_answers(s, svc, [1.0, -1.0, 0.5], String("fitted again"))
        finally:
            pb_free(s)
    finally:
        pb_free(svc)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
