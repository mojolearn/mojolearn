# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native cases for the linear expansion door's Python-free RUN pieces
(x_linear/door_run.mojo): the fit request words, the [coef | intercept]
block, the joins, slices and part concatenation, the seed halves, the
L-BFGS work size, the SGD class-weight parameters, the ridge result layout
and the row-weight refusals of the class-weight step. Analytic answers over
Mojo buffers; independent fixtures run through the shared host worker pool.
The operations-entry calls (xl_run_fit / xl_run_fit_fold, the class-weight
step, the RidgeCV runs and their R^2 entry) need
a published x_linear table and are covered by checks/native_tests/x_linear_ops_*;
the cv split RUNs (xl_cv_fold_ids_run / xl_cv_roles_run) need the base helper
table and are covered with the installed wheel's linear CV cases."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from x_linear.door_run import (
    xl_run_fit_ints, xl_run_word, xl_run_copy, xl_run_join, xl_run_parts, xl_parts_total, xl_block_dims,
    xl_run_block, xl_seed_halves, xl_lbfgs_work, xl_sgd_class_floats, xl_run_status_refuse,
    xl_class_prep_none, xl_ridge_out, xl_ridge_singular, xl_row_weights_check,
)
from x_linear.cv_roles import cv_role_stride, cv_role_words

comptime XL_DOOR_FIXTURES = 13


def fit_ints_fixture() raises:
    var header: List[Int] = [8, 5, 3]
    var ip: List[Int] = [1, 0, 4]
    var words = xl_run_fit_ints(header, ip)
    require(len(words) == 6 and words[0] == 8 and words[2] == 3 and words[3] == 1 and words[5] == 4,
            "fit words are not header then route ints")
    require(len(header) == 3, "the header was modified")


def block_fixture() raises:
    # two classes, three coefficients each
    var coef: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var intercept: List[Float32] = [-1.0, -2.0]
    var dims = xl_block_dims(len(coef), len(intercept))
    require(dims[0] == 2 and dims[1] == 3, "block dims changed")
    var block = List[Float32](length=8, fill=0.0)
    xl_run_block(Int(block.unsafe_ptr()), Int(coef.unsafe_ptr()), Int(intercept.unsafe_ptr()), dims[0], dims[1])
    var expected: List[Float32] = [1.0, 2.0, 3.0, -1.0, 4.0, 5.0, 6.0, -2.0]
    for i in range(8):
        require(block[i] == expected[i], "block word " + String(i) + " changed")
    var zero = xl_block_dims(4, 0)
    require(zero[0] == 0 and zero[1] == 4, "an empty intercept must not divide by zero")
    _ = coef^
    _ = intercept^
    _ = block^


def join_fixture() raises:
    var a: List[Float32] = [1.0, 2.0]
    var b: List[Float32] = [3.0, 4.0, 5.0]
    var out = List[Float32](length=5, fill=0.0)
    xl_run_join(Int(out.unsafe_ptr()), Int(a.unsafe_ptr()), 2, Int(b.unsafe_ptr()), 3)
    for i in range(5):
        require(out[i] == Float32(i + 1), "join word " + String(i) + " changed")
    var only = List[Float32](length=2, fill=9.0)
    xl_run_join(Int(only.unsafe_ptr()), Int(a.unsafe_ptr()), 2, 0, 0)
    require(only[0] == 1.0 and only[1] == 2.0, "a join with an empty second part changed")
    _ = a^
    _ = b^
    _ = out^
    _ = only^


def copy_fixture() raises:
    var src: List[Float32] = [0.5, 1.5, 2.5, 3.5]
    var dst = List[Float32](length=2, fill=0.0)
    xl_run_copy(Int(dst.unsafe_ptr()), Int(src.unsafe_ptr()), 1, 2)
    require(dst[0] == 1.5 and dst[1] == 2.5, "slice copy changed")
    xl_run_copy(Int(dst.unsafe_ptr()), Int(src.unsafe_ptr()), 3, 0)
    require(dst[0] == 1.5, "a zero-count slice wrote")
    require(xl_run_word(Int(src.unsafe_ptr()), 3) == 3.5, "word read changed")
    _ = src^
    _ = dst^


def parts_fixture() raises:
    var a: List[Float32] = [1.0]
    var b: List[Float32] = [2.0, 3.0]
    var addrs: List[Int] = [Int(a.unsafe_ptr()), 0, Int(b.unsafe_ptr())]
    var counts: List[Int] = [1, 0, 2]
    require(xl_parts_total(counts) == 3, "parts total changed")
    var out = List[Float32](length=3, fill=0.0)
    xl_run_parts(Int(out.unsafe_ptr()), addrs, counts)
    require(out[0] == 1.0 and out[1] == 2.0 and out[2] == 3.0, "parts concatenation changed")
    _ = a^
    _ = b^
    _ = out^


def seed_fixture() raises:
    var small = xl_seed_halves(42, 0)
    require(small[0] == 42 and small[1] == 0, "a small seed changed")
    var wide = xl_seed_halves(4294967295, 2147483648)
    require(wide[0] == -1 and wide[1] == -2147483648, "the signed halves changed")


def class_floats_fixture(classes: Int) raises:
    var weights: List[Float32] = [0.25, 4.0, 2.0]
    var fp: List[Float64] = [9.0]
    xl_sgd_class_floats(fp, Int(weights.unsafe_ptr()), classes)
    if classes == 2:
        require(len(fp) == 3 and fp[1] == 4.0 and fp[2] == 0.25, "binary class weights changed")
    else:
        require(len(fp) == 7 and fp[1] == 0.25 and fp[3] == 2.0 and fp[4] == 1.0 and fp[6] == 1.0,
                "multiclass class weights changed")
    _ = weights^


def status_fixture() raises:
    xl_run_status_refuse(0, "Ridge")
    var word = List[Int32](length=1, fill=0)
    xl_run_status_refuse(Int(word.unsafe_ptr()), "Ridge")
    word[0] = 3
    var text = String("")
    try:
        xl_run_status_refuse(Int(word.unsafe_ptr()), "Ridge")
    except error:
        text = String(error)
    require(text == "Input X contains NaN or infinity (Ridge).", "finite refusal text changed: " + text)
    _ = word^


def roles_stride_fixture() raises:
    # x_linear/cv_roles.mojo: the least s >= n whose s + 1 a float32 holds: 2^24 = 16777216, then steps of 2 to 2^25
    # = 33554432, then steps of 4
    var rows: List[Int] = [1, 16777215, 16777216, 16777217, 16777218, 33554431, 33554432, 33554435]
    var strides: List[Int] = [1, 16777215, 16777217, 16777217, 16777219, 33554431, 33554435, 33554435]
    for k in range(len(rows)):
        var s = cv_role_stride(rows[k])
        require(s == strides[k], "the stride of " + String(rows[k]) + " rows is " + String(s))
        require(Int(Float32(-(s + 1))) == -(s + 1), "a stride's word is rounded")
    require(cv_role_words(10, 3, 2) == 30, "3 splits of 10 rows take 30 words")
    require(cv_role_words(16777216, 1, 2) == 16777219, "one split of 2^24 rows: 2 words of gap before its 16777217")
    require(cv_role_words(10, 0, 2) == 0, "a partition has no marks")


def ridge_layout_fixture() raises:
    # coef (d), intercept, alpha, score, the grid's scores, status
    require(xl_ridge_out(3, 1) == 8, "ridge result words changed for one alpha")
    require(xl_ridge_out(3, 4) == 11, "ridge result words changed for a grid")
    var words = List[Float32](length=11, fill=0.0)
    require(not xl_ridge_singular(Int(words.unsafe_ptr()), 3, 4), "a clear status read as singular")
    words[10] = 2.0
    require(xl_ridge_singular(Int(words.unsafe_ptr()), 3, 4), "status 2 of a grid fit was not read")
    require(not xl_ridge_singular(Int(words.unsafe_ptr()), 3, 1), "the one-alpha status word moved")
    words[7] = 2.0
    require(xl_ridge_singular(Int(words.unsafe_ptr()), 3, 1), "status 2 of a one-alpha fit was not read")
    require(not xl_class_prep_none().active, "the empty class-weight step is active")
    _ = words^


def row_weights_fixture() raises:
    var weights: List[Float32] = [0.5, 0.0, 2.0]
    xl_row_weights_check(Int(weights.unsafe_ptr()), 3)
    var zeros = List[Float32](length=3, fill=0.0)
    var text = String("")
    try:
        xl_row_weights_check(Int(zeros.unsafe_ptr()), 3)
    except error:
        text = String(error)
    require(text == "ValueError: Sample weights must contain at least one non-zero number.", "all-zero refusal changed: " + text)
    weights[1] = Float32(0.0) / Float32(0.0)
    text = String("")
    try:
        xl_row_weights_check(Int(weights.unsafe_ptr()), 3)
    except error:
        text = String(error)
    require(text == "Input sample_weight contains NaN or infinity.", "finite refusal changed: " + text)
    _ = weights^
    _ = zeros^


def fixture(index: Int) raises:
    if index == 0:
        fit_ints_fixture()
    elif index == 1:
        block_fixture()
    elif index == 2:
        join_fixture()
    elif index == 3:
        copy_fixture()
    elif index == 4:
        parts_fixture()
    elif index == 5:
        seed_fixture()
    elif index == 6:
        require(xl_lbfgs_work(3) == 4 * 3 + 2 * 10 * 3 + 2 * 10, "L-BFGS work size changed")
    elif index == 7:
        class_floats_fixture(2)
    elif index == 8:
        class_floats_fixture(3)
    elif index == 9:
        status_fixture()
    elif index == 10:
        ridge_layout_fixture()
    elif index == 11:
        row_weights_fixture()
    else:
        roles_stride_fixture()


def test_door_pieces() raises:
    check_cases("x_linear_door_run", XL_DOOR_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
