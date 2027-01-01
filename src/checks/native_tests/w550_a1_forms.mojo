# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FUNCTIONTRANSFORMER, MISSINGINDICATOR AND KERNELCENTERER (lane w550-a1, 2026-12-22; w523 task A1), driven through
the core's C steps as a C caller drives them (parity_b_common: made by name, fitted, asked, read). The cases run in
parallel (one per host task), each on its own states.

EXPECTED VALUES ARE WORKED BY HAND from scikit-learn 1.9.1's definitions (sklearn/preprocessing/_function_transformer.py,
sklearn/impute/_base.py MissingIndicator, sklearn/preprocessing/_data.py KernelCenterer), never read from the class
under test; every value below is exact in float32, so the comparisons are word for word.

    test_w550_cases
      case 0  FunctionTransformer(func='log1p', inverse_func='expit').fit leaves scikit-learn's check_inverse warning
              (expit(log1p(x)) is not x); with check_inverse=False, or with inverse_func None, it leaves none.
      case 1  FunctionTransformer(func=<a callable>) is refused in words naming the alternative (the function's name);
              the callable is never called.
      case 2  FunctionTransformer is stateless: func=None transforms before any fit to X word for word; func='expit'
              of 0 is 0.5 and inverse_func='expm1' of 0 is 0.
      case 3  MissingIndicator(missing_values=0): fit on [[0, 1, 3], [4, 5, 0], [8, 1, 2]] keeps features_ [0, 2];
              a transform whose column 1 holds a 0 is refused in scikit-learn's words ("The features [1] have missing
              values in transform but have no missing values in fit."); with error_on_new=False the same X gives the
              indicator of columns 0 and 2 alone, all zeros.
      case 4  MissingIndicator(missing_values=1, sparse=True) on [[1, 2, 3], [4, 5, 1]]: the columns 0 and 2 hold a 1, so
              row 0 misses the first of the two and row 1 the second: a CSR matrix of the data 1, 1 in the columns 0, 1,
              the row starts 0, 1, 2, the shape (2, 2). A fit with no missing value at all gives a transform of zero
              columns (scikit-learn's (n, 0)).
      case 5  KernelCenterer: a 2 x 3 K is refused at fit in scikit-learn's words; fitted on scikit-learn's docstring
              kernel [[9, 2, -2], [2, 14, -13], [-2, -13, 21]], K_fit_rows_ is [3, 1, 2] and K_fit_all_ 2; the
              rectangular query [[1, 2, 3], [0, 0, 6]] (row means 2 and 2) centers to [[-2, 1, 1], [-3, -1, 4]]; a
              query of two columns is refused; the state blob's load transforms the same words.
    Fail-proof: in x_prep/sc_prep.mojo `sp_close_unit`, never write the flag: case 0 fails. In x_prep/prep_member.mojo
    `_transform_missing`, skip the error_on_new check: case 3 fails. In x_decomp/kpca_native_plan.mojo
    `kpca_center_query`, divide the row sums by rows in place of fitted_rows: case 5 fails.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import (
    Kw, pb_new, pb_new0, pb_free, pb_new_refusal, pb_fit, pb_call, pb_call_refusal, pb_field, pb_fit_refusal, pb_attr, f64s,
    pb_state_save, pb_state_load,
)
from core.host_parallel import host_parallelize
from core.member_state_table import member_state_find
from core.member_notice_text import member_notices_render_named
from core.abi.abi_core import MEMBER_CAN_NOTICES
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_CALLABLE


def _state_notices(handle: Int) raises -> List[String]:
    """The state's fit warnings as the C library's reader renders them (checks/native_tests/w25_pipeline.mojo's rule:
    the record's kind-exact mask on a copy of the plan)."""
    var entry = member_state_find(handle)
    var out = List[String]()
    if (entry[].record.mask & MEMBER_CAN_NOTICES) == 0:
        return out^
    var plan = entry[].plan.copy()
    plan.member.capabilities = entry[].record.mask
    var texts = member_notices_render_named(plan, entry[].state, entry[].record)
    for i in range(texts.count()):  # small-loop(a fit's notices)
        out.append(texts.texts[i].copy())
    return out^


def _warned(handle: Int) raises -> Bool:
    """Whether the state holds FunctionTransformer's check_inverse warning."""
    var texts = _state_notices(handle)
    for i in range(len(texts)):  # small-loop(a fit's notices)
        if texts[i].find("are not strictly inverse of each other") >= 0:
            return True
    return False


def _same(got: List[Float64], want: List[Float64]) -> Bool:
    """Word for word (every expected value here is exact in float32)."""
    if len(got) != len(want):
        return False
    for i in range(len(want)):  # small-loop(a few values)
        if got[i] != want[i]:
            return False
    return True


def _function_transformer(func: String, inverse: String, check: Bool) raises -> Int:
    var kw = Kw()
    if func.byte_length() > 0:
        kw.put_text(String("func"), func)
    if inverse.byte_length() > 0:
        kw.put_text(String("inverse_func"), inverse)
    kw.put_bool(String("check_inverse"), check)
    return pb_new(String("FunctionTransformer"), kw)


def _case_check_inverse() raises -> Bool:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var ok = True
    for which in range(3):  # small-loop(warned, check_inverse=False, no inverse_func)
        var ft = _function_transformer(String("log1p"), String("") if which == 2 else String("expit"), which != 1)
        try:
            pb_fit(ft, x, 2, 2, List[Float32]())
            ok = ok and (_warned(ft) == (which == 0))
        finally:
            pb_free(ft)
    _ = len(x)
    return ok


def _case_callable() raises -> Bool:
    var kw = Kw()
    kw.keys.append(String("func"))
    kw.values.append(SchemaValue(SCHEMA_VALUE_CALLABLE, 0.0, String("<function f at 0x0>")))
    var words = pb_new_refusal(String("FunctionTransformer"), kw)
    if words.byte_length() == 0:
        # refused at its own stage (fit) when construction keeps it
        var ft = pb_new(String("FunctionTransformer"), kw)
        try:
            var x: List[Float32] = [0.0, 1.0]
            words = pb_fit_refusal(ft, x, 1, 2, List[Float32]())
            _ = len(x)
        finally:
            pb_free(ft)
    return words.find("a Python callable is never called") >= 0 and words.find("pass the function's name") >= 0


def _case_stateless() raises -> Bool:
    var x: List[Float32] = [0.0, -1.5, 2.25, 1e-3]
    var ok = True
    var as_given: List[Float64] = [0.0, -1.5, 2.25, Float64(Float32(1e-3))]
    var half: List[Float64] = [0.5]
    var nought: List[Float64] = [0.0]
    var identity = pb_new0(String("FunctionTransformer"))
    try:
        ok = ok and _same(f64s(pb_call(identity, String("transform"), x, 2, 2)[0]), as_given)
    finally:
        pb_free(identity)
    var zero: List[Float32] = [0.0]
    var ft = _function_transformer(String("expit"), String("expm1"), True)
    try:
        ok = ok and _same(f64s(pb_call(ft, String("transform"), zero, 1, 1)[0]), half)
        ok = ok and _same(f64s(pb_call(ft, String("inverse_transform"), zero, 1, 1)[0]), nought)
    finally:
        pb_free(ft)
    _ = len(x)
    _ = len(zero)
    return ok


def _missing(error_on_new: Bool) raises -> Int:
    var kw = Kw()
    kw.put_float(String("missing_values"), 0.0)
    kw.put_bool(String("error_on_new"), error_on_new)
    return pb_new(String("MissingIndicator"), kw)


def _case_missing_new() raises -> Bool:
    var x1: List[Float32] = [0.0, 1.0, 3.0, 4.0, 5.0, 0.0, 8.0, 1.0, 2.0]
    var x3: List[Float32] = [1.0, 0.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    var ok = True
    var fitted_columns: List[Float64] = [0.0, 2.0]
    var zeros: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var strict = _missing(True)
    try:
        pb_fit(strict, x1, 3, 3, List[Float32]())
        ok = ok and _same(pb_attr(strict, String("features_")), fitted_columns)
        var words = pb_call_refusal(strict, String("transform"), x3, 3, 3)
        ok = ok and words.find("The features [1] have missing values in transform but have no missing values in "
                               + "fit.") >= 0
    finally:
        pb_free(strict)
    var lenient = _missing(False)
    try:
        pb_fit(lenient, x1, 3, 3, List[Float32]())
        ok = ok and _same(f64s(pb_call(lenient, String("transform"), x3, 3, 3)[0]), zeros)
    finally:
        pb_free(lenient)
    _ = len(x1)
    _ = len(x3)
    return ok


def _case_missing_forms() raises -> Bool:
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var ok = True
    var kw = Kw()
    kw.put_float(String("missing_values"), 1.0)
    kw.put_bool(String("sparse"), True)
    var holed: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 1.0]
    var sparse = pb_new(String("MissingIndicator"), kw)
    try:
        pb_fit(sparse, holed, 2, 3, List[Float32]())
        var matrix = pb_call(sparse, String("transform"), holed, 2, 3)
        ok = ok and _same(pb_field(matrix, String("data")), [1.0, 1.0])
        ok = ok and _same(pb_field(matrix, String("indices")), [0.0, 1.0])
        ok = ok and _same(pb_field(matrix, String("indptr")), [0.0, 1.0, 2.0])
        ok = ok and _same(pb_field(matrix, String("shape")), [2.0, 2.0])
    finally:
        pb_free(sparse)
    var none_missing = _missing(True)
    try:
        pb_fit(none_missing, x, 2, 3, List[Float32]())
        ok = ok and len(pb_attr(none_missing, String("features_"))) == 0
        ok = ok and len(f64s(pb_call(none_missing, String("transform"), x, 2, 3)[0])) == 0
    finally:
        pb_free(none_missing)
    _ = len(x)
    return ok


def _case_kernel_centerer() raises -> Bool:
    var ok = True
    var wide: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var refused = pb_new0(String("KernelCenterer"))
    try:
        ok = ok and pb_fit_refusal(refused, wide, 2, 3, List[Float32]()).find(
            "Kernel matrix must be a square matrix. Input is a 2x3 matrix.") >= 0
    finally:
        pb_free(refused)
    var k: List[Float32] = [9.0, 2.0, -2.0, 2.0, 14.0, -13.0, -2.0, -13.0, 21.0]
    var q: List[Float32] = [1.0, 2.0, 3.0, 0.0, 0.0, 6.0]
    var narrow: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var kc = pb_new0(String("KernelCenterer"))
    var loaded = 0
    try:
        pb_fit(kc, k, 3, 3, List[Float32]())
        var means: List[Float64] = [3.0, 1.0, 2.0]
        var total: List[Float64] = [2.0]
        ok = ok and _same(pb_attr(kc, String("K_fit_rows_")), means)
        ok = ok and _same(pb_attr(kc, String("K_fit_all_")), total)
        var want: List[Float64] = [-2.0, 1.0, 1.0, -3.0, -1.0, 4.0]
        ok = ok and _same(f64s(pb_call(kc, String("transform"), q, 2, 3)[0]), want)
        ok = ok and pb_call_refusal(kc, String("transform"), narrow, 2, 2).find(
            "X has 2 features, but KernelCenterer is expecting 3 features as input.") >= 0
        loaded = pb_state_load(pb_state_save(kc))
        ok = ok and _same(f64s(pb_call(loaded, String("transform"), q, 2, 3)[0]), want)
    finally:
        if loaded != 0:
            pb_free(loaded)
        pb_free(kc)
    _ = len(wide)
    _ = len(k)
    _ = len(q)
    _ = len(narrow)
    return ok


def test_w550_cases() raises:
    comptime cases = 6
    var failed = List[UInt8](length=cases, fill=UInt8(0))
    var failed_at = Int(failed.unsafe_ptr())
    var messages = List[String](length=cases, fill=String(""))
    var mp = messages.unsafe_ptr()

    def one_case(c: Int) {imm failed_at, imm mp}:
        var verdict = UInt8(0)
        try:
            var ok = False
            if c == 0:
                ok = _case_check_inverse()
            elif c == 1:
                ok = _case_callable()
            elif c == 2:
                ok = _case_stateless()
            elif c == 3:
                ok = _case_missing_new()
            elif c == 4:
                ok = _case_missing_forms()
            else:
                ok = _case_kernel_centerer()
            if not ok:
                verdict = UInt8(1)
        except problem:
            verdict = UInt8(2)
            mp[unsafe_offset=c] = String(problem)
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=failed_at)[c] = verdict

    host_parallelize(one_case, cases)
    var labels: List[String] = [
        String("FunctionTransformer's check_inverse warning (and none without check_inverse or inverse_func)"),
        String("FunctionTransformer refuses a callable in words naming the function's name"),
        String("FunctionTransformer is stateless: identity, expit(0) = 0.5, expm1(0) = 0 before any fit"),
        String("MissingIndicator features_ [0, 2], error_on_new's refusal in scikit-learn's words, and its absence"),
        String("MissingIndicator(sparse=True) answers the CSR matrix of the ones; nothing missing gives zero columns"),
        String("KernelCenterer: the square check, K_fit_rows_ / K_fit_all_, a rectangular query by hand, the width "
               + "check and the state blob's load"),
    ]
    var failures = String("")
    var failing = 0
    for c in range(cases):  # small-loop(the cases' verdicts, with a raised case's words)
        if failed[c] == UInt8(0):
            continue
        var said = String(Int(failed[c])) + (": " + messages[c] if messages[c].byte_length() > 0 else String(""))
        if failing > 0:
            failures += "; "
        failures += "case " + String(c) + ": " + labels[c] + " (verdict " + said + ")"
        failing += 1
    require(failing == 0, String(failing) + " of " + String(cases) + " cases failed: " + failures)
    _ = len(failed)
    _ = len(messages)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
