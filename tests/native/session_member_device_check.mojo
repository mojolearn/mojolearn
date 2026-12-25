# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""AN ESTIMATOR NODE READS A SESSION'S TENSOR WHERE IT LIES (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(f), T-f6): what no verify test can state, because the counts are a GPU library's. A Ridge(alpha=1) is fitted on x = (-1,
1), y = (-2, 2): its slope is 4 / (2 + 1). Ridge.predict of a tensor the session holds on the device answers 4/3 at 1, and
the node's record says it downloaded nothing; the fit, whose admission reads the host, says it downloaded X and y.
On Metal, whose contexts copy no buffer of another, the prediction downloads X once instead.
Fail-proof: answer 0 from capi/mojolearn_core_capi.mojo `_member_reads_inside`: the prediction's record says one download.
Light: two rows of one column; serial (the calls of one session)."""
from std.sys.info import CompilationTarget
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, pb_free, f64s
from native.parity_c_common import call0, field_at, field_text, kw_text, put_ints, ints1, ints2
from native.parity_c_session import s_new, s_tensor, s_numpy
from mojo_api.capi_extern import MEMBER_F32  # a LINKED check: tools/ops/native_testsuite.sh `is_linked`


def _node(s: Int, name: String, arguments: String, inputs: List[Int]) raises -> Int:
    """The first output of an estimator node."""
    var kw = kw_text("function", name)
    kw.put_text("arguments", arguments)
    if len(inputs) > 0:
        put_ints(kw, "inputs", inputs)
    var fields = call0(s, String("function"), kw)
    var at = field_at(fields, String("outputs"))
    require(at >= 0, name + " answered no outputs")
    return Int(f64s(fields[at])[0])


def _downloads(s: Int, name: String) raises -> Int:
    """The downloads the last record of node `name` counts."""
    var report = field_text(call0(s, String("function_report"), Kw()), String("report"))
    var at = report.rfind("\"function\": \"" + name + "\"")
    require(at >= 0, "no record of " + name + ": " + report)
    var rest = String(report[byte=at:])
    var mark = String("\"downloads\": ")
    var count = rest.find(mark)
    require(count >= 0, "the record of " + name + " counts no downloads: " + rest)
    var digits = rest.as_bytes()
    var i = count + mark.byte_length()
    var n = 0
    while i < len(digits) and Int(digits[i]) >= 48 and Int(digits[i]) <= 57:  # small-loop(one count's digits)
        n = 10 * n + Int(digits[i]) - 48
        i += 1
    return n


def test_lent_on_the_device() raises:
    var s = s_new()
    try:
        var xs: List[Float32] = [-1.0, 1.0]
        var ys: List[Float32] = [-2.0, 2.0]
        var one: List[Float32] = [1.0]
        var x = s_tensor(s, xs, ints2(2, 1))
        var y = s_tensor(s, ys, ints1(2))
        var at_one = s_tensor(s, one, ints2(1, 1))
        var made = _node(s, String("Ridge"), String("{\"@new\": {\"alpha\": 1.0}}"), List[Int]())
        var given: List[Int] = [made, x, y]
        var fitted = _node(s, String("Ridge.fit"), String(
            "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"y\": {\"@input\": 2}}"), given)
        require(_downloads(s, String("Ridge.fit")) == 2, "a fit reads X and y on the host")
        var p = _node(s, String("Ridge.predict"), String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"),
                      ints2(fitted, at_one))
        var got = s_numpy(s, p)[0]
        require(abs(got - 4.0 / 3.0) <= 1e-6, "the prediction at 1 is " + String(got) + ", want 4/3")
        var want = 1 if CompilationTarget.is_macos() else 0
        require(_downloads(s, String("Ridge.predict")) == want, "the prediction's downloads are not " + String(want))
    finally:
        pb_free(s)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
