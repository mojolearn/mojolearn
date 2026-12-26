# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""A FITTED ESTIMATOR OF THE CALLER'S THAT HAS NO SAVED FORM, GIVEN AS A VALUE TO A SESSION'S FUNCTION (lane w927a,
2026-12-25). Such an estimator goes into the node by its saved words (autograd/member_node.mojo `member_fitted_text`). An
SVC fitted with the fingerprint kernel 'tanimoto' is not saved (svm/archive_member_svm.mojo: its state is the fingerprint
rows, which the format does not store), so s.function('FrozenEstimator', positional=[svc]) is refused, naming the class and
the save's reason: before lane w927 the unfitted settings went in its place without a word.

No verify test states it: a verify table gives an estimator as a whole value, never inside a call's list of arguments. The
rows and labels are those of identity.x-neighbors-fingerprint-knn.svc-tanimoto. Serial: the calls of one session."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.capi_extern import SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TREE, TREE_LIST
from mojo_api.values import SchemaValue
from native.parity_b_common import Kw, pb_new, pb_free, pb_fit_labels_u8
from native.parity_c_common import call0_refusal, kw_text
from native.parity_c_session import s_new


def _listed(handle: Int) -> SchemaValue:
    """The list [the estimator] as one TREE: per node two words (kind | count << 8, the handle), a number and a text."""
    var v = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
    var words: List[Int64] = [Int64(TREE_LIST | (1 << 8)), Int64(0), Int64(SCHEMA_VALUE_ESTIMATOR), Int64(handle)]
    v.exact = words^
    v.numbers = List[Float64](length=2, fill=0.0)
    var texts: List[String] = [String(""), String("")]
    v.texts = texts^
    return v^


def test_fitted_without_a_saved_form() raises:
    var kw = Kw()
    kw.put_text("kernel", "tanimoto")
    kw.put_float("C", 2.0)
    kw.put_int("max_iter", 50)
    var svc = pb_new(String("SVC"), kw)
    try:
        var x: List[UInt8] = [11, 64, 0, 0, 11, 64, 7, 33, 255, 1, 12, 66]
        var y: List[Float32] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        pb_fit_labels_u8(svc, x, 6, 2, y)
        var s = s_new()
        try:
            var call = kw_text("function", String("FrozenEstimator"))
            call.put_value("positional", _listed(svc))
            var said = call0_refusal(s, String("function"), call)
            require(said.find("the fitted SVC given as a value has no saved form") >= 0,
                    "want the refusal that names the fitted SVC, got '" + said + "'")
            require(said.find("fingerprint kernel") >= 0, "the refusal does not carry the save's reason: '" + said + "'")
        finally:
            pb_free(s)
    finally:
        pb_free(svc)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
