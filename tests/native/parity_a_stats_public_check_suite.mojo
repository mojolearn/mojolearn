# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The stats functions at the public boundary (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). From the old test test_stats (python_capi/tests/
test_parity_stats.py, archive/python-tests-disaster-20261209) rows the parity audit marked MISSING at the API (the
kernels' values are checks/native_tests/x_prep_stats_tests_check.mojo's and parity_a_stats_check's). The calls are the
public functions (core/schema/functions/stats.json) through mojo_api/functions.mojo.

    0  mannwhitneyu: zstatistic is answered for method 'asymptotic' and absent for 'exact' (scipy's
       MannwhitneyuResult carries it only for the normal approximation); ranksums has no zstatistic output
    1  ttest_ind over (5, 3) and (6, 3) samples, axis 0: three statistics, each equal (bits) to the 1-D call on its
       column; keepdims=True answers shape (1, 3); axis=None one statistic (all values one sample)
    2  nan_policy: 'propagate' answers NaN, 'omit' equals the call without the NaN value, 'raise' refuses naming NaN;
       an unknown word refused "`nan_policy` must be one of {'propagate', 'omit', 'raise'}"
    3  multipletests on the CPU column: device='cpu' answers the default call's words (bits)
    4  multipletests keeps float64 p-values below float32's range: bonferroni of [1e-60, 0.2, 0.5] corrects the
       first to 3e-60 (float64) and rejects it
"""
from std.math import nan, isnan
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import expect_words, one_key, one_value, call, call_refusal, linked_cpu
from mojo_api.member import named_text, named_bool, named_none, named_float
from mojo_api.functions import FunctionArray, FunctionOutputs
from mojo_api.values import SchemaValue

comptime PARITY_STATS_PUBLIC_CASES = 5


def _two(a: List[Float32], ra: Int, b: List[Float32], rb: Int, cols: Int) raises -> List[FunctionArray]:
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(a.copy(), ra, cols))
    arrays.append(FunctionArray.f32(b.copy(), rb, cols))
    return arrays^


def _keys(first: String, second: String) -> List[String]:
    var k: List[String] = [first, second]
    return k^


def _present(outs: FunctionOutputs, name: String) -> Bool:
    var k = outs.index(name)
    return k >= 0 and outs.present[k]


def _zstatistic() raises:
    var x: List[Float32] = [1.0, 2.0, 4.0, 7.0, 9.0, 12.0]
    var y: List[Float32] = [3.0, 5.0, 6.0, 8.0, 10.0, 11.0, 13.0]
    var xy = _keys(String("x"), String("y"))
    var exact = call(String("stats.mannwhitneyu"), one_key("method"), one_value(named_text("exact")), xy, _two(x, 6, y, 7, 0))
    require(not _present(exact, String("zstatistic")), "mannwhitneyu method='exact' answers a zstatistic")
    var normal = call(String("stats.mannwhitneyu"), one_key("method"), one_value(named_text("asymptotic")), xy,
                      _two(x, 6, y, 7, 0))
    require(_present(normal, String("zstatistic")), "mannwhitneyu method='asymptotic' answers no zstatistic")
    var rs = call(String("stats.ranksums"), List[String](), List[SchemaValue](), xy, _two(x, 6, y, 7, 0))
    require(not _present(rs, String("zstatistic")), "ranksums answers a zstatistic")


def _column(values: List[Float32], rows: Int, cols: Int, c: Int) -> List[Float32]:
    var out = List[Float32](capacity=rows)
    for i in range(rows):  # small-loop(fixture rows)
        out.append(values[i * cols + c])
    return out^


def _batched() raises:
    var a = List[Float32](length=15, fill=0.0)
    var b = List[Float32](length=18, fill=0.0)
    for i in range(15):  # small-loop(fixture values)
        a[i] = Float32((i * 7) % 11) / Float32(3)
    for i in range(18):  # small-loop(fixture values)
        b[i] = Float32((i * 5) % 13) / Float32(4) + Float32(0.5)
    var ab = _keys(String("a"), String("b"))
    var none_k = List[String]()
    var none_v = List[SchemaValue]()
    var batch = call(String("stats.ttest_ind"), none_k, none_v, ab, _two(a, 5, b, 6, 3)).get("statistic")
    require(len(batch) == 3, "ttest_ind over (5, 3) and (6, 3) answers " + String(len(batch)) + " statistics")
    for c in range(3):  # small-loop(the three columns)
        var one = call(String("stats.ttest_ind"), none_k, none_v, ab,
                       _two(_column(a, 5, 3, c), 5, _column(b, 6, 3, c), 6, 0)).get("statistic")
        require(len(one) == 1 and one[0] == batch[c], "column " + String(c) + " of the batch is not the 1-D call")
    var kept = call(String("stats.ttest_ind"), one_key("keepdims"), one_value(named_bool(True)), ab, _two(a, 5, b, 6, 3))
    var k = kept.index("statistic")
    require(k >= 0 and kept.rows[k] == 1 and kept.cols[k] == 3, "keepdims=True does not answer shape (1, 3)")
    var flat = call(String("stats.ttest_ind"), one_key("axis"), one_value(named_none()), ab, _two(a, 5, b, 6, 3))
    require(len(flat.get("statistic")) == 1, "axis=None does not answer one statistic")


def _nan_policy() raises:
    var a: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var b: List[Float32] = [2.0, 4.0, 6.0, 8.0, 10.0]
    a[2] = nan[DType.float32]()
    var clean: List[Float32] = [1.0, 2.0, 4.0, 5.0]
    var ab = _keys(String("a"), String("b"))
    var spread = call(String("stats.ttest_ind"), one_key("nan_policy"), one_value(named_text("propagate")), ab,
                      _two(a, 5, b, 5, 0)).get("statistic")
    require(len(spread) == 1 and isnan(spread[0]), "nan_policy='propagate' does not answer NaN")
    var omit = call(String("stats.ttest_ind"), one_key("nan_policy"), one_value(named_text("omit")), ab,
                    _two(a, 5, b, 5, 0)).get("statistic")
    var without = call(String("stats.ttest_ind"), List[String](), List[SchemaValue](), ab,
                       _two(clean, 4, b, 5, 0)).get("statistic")
    require(len(omit) == 1 and omit[0] == without[0], "nan_policy='omit' is not the call without the NaN")
    var raised = call_refusal(String("stats.ttest_ind"), one_key("nan_policy"), one_value(named_text("raise")), ab,
                              _two(a, 5, b, 5, 0))
    require(raised.byte_length() > 0 and (raised.find("nan") >= 0 or raised.find("NaN") >= 0),
            "nan_policy='raise' does not refuse naming NaN: " + raised)
    expect_words(call_refusal(String("stats.ttest_ind"), one_key("nan_policy"), one_value(named_text("bogus")), ab,
                              _two(a, 5, b, 5, 0)),
                 "`nan_policy` must be one of {'propagate', 'omit', 'raise'}", "nan_policy='bogus'")


def _pvals(values: List[Float64]) raises -> List[FunctionArray]:
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f64(values.copy(), len(values), 0))
    return arrays^


def _corrections_cpu() raises:
    if linked_cpu():
        var p: List[Float64] = [0.01, 0.04, 0.03, 0.2]
        var key: List[String] = ["pvals"]
        var plain = call(String("stats.multipletests"), one_key("method"), one_value(named_text("holm")), key, _pvals(p))
        var keys: List[String] = ["method", "device"]
        var values = List[SchemaValue]()
        values.append(named_text("holm"))
        values.append(named_text("cpu"))
        var placed = call(String("stats.multipletests"), keys, values, key, _pvals(p))
        var names: List[String] = ["reject", "pvals_corrected", "alphac_sidak", "alphac_bonf"]
        for k in range(len(names)):  # small-loop(the four outputs)
            var x = plain.get(names[k])
            var y = placed.get(names[k])
            require(len(x) == len(y), "device='cpu' changes the size of " + names[k])
            for i in range(len(x)):  # small-loop(a few values)
                require(x[i] == y[i], "device='cpu' changes " + names[k] + "[" + String(i) + "]")


def _tiny_pvalues() raises:
    var p: List[Float64] = [1e-60, 0.2, 0.5]
    var key: List[String] = ["pvals"]
    var res = call(String("stats.multipletests"), one_key("method"), one_value(named_text("bonferroni")), key, _pvals(p))
    var corrected = res.get("pvals_corrected")
    # the float64 product statsmodels forms (pvals * m), at run time: `3.0 * 1e-60` is a literal product, folded
    # exactly and rounded once, which is not the rounded word of 1e-60 times 3
    require(len(corrected) == 3 and corrected[0] == p[0] * Float64(3), "bonferroni of 1e-60 over 3 tests is not 3e-60")
    require(res.get("reject")[0] != 0.0, "a p-value of 1e-60 is not rejected")


def stats_public_case(unit: Int) raises:
    if unit == 0:
        _zstatistic()
    elif unit == 1:
        _batched()
    elif unit == 2:
        _nan_policy()
    elif unit == 3:
        _corrections_cpu()
    else:
        _tiny_pvalues()


def run_checks() raises:
    check_cases_serial("parity_a stats public", PARITY_STATS_PUBLIC_CASES, stats_public_case)


def test_stats_public() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
