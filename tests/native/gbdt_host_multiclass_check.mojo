# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HostGBDT.predict_proba of a multi-output classification model, through the C functions.

A HostGBDT made from a fitted GradientBoosting's model text answers predict_proba with the bits of that
GradientBoosting's own predict_proba (gbdt/gbdt_member.mojo `_proba`: one body for both). Before, every MultiClass and
MultiClassOneVsAll HostGBDT refused predict_proba, through a family flag no caller set.

  - MultiClass, three classes, twelve rows in three far-apart groups of four, eight trees of depth 2: the host's
    float64 rows have the estimator's bits, each row sums to 1 within 1e-5 (a softmax over all three classes, the
    last one's score pinned at zero), and each row's largest probability is its group's class;
  - MultiClassOneVsAll: the same bits as the estimator (its columns are independent sigmoids, so no sum is asked);
  - n_classes left None is read from the model text (3 for both losses: MultiClass stores two scores per row,
    MultiClassOneVsAll three), and a HostGBDT given n_classes=4 is refused "archive n_classes disagrees with model text".

Planted faults this catches: refusing a multiclass loss in `_proba` again, or dropping `_multi_output(loss)` from the
HostGBDT capabilities (the C function refuses the call: the check raises); a softmax over the stored scores only,
without the pinned class (the sums are not 1 and the width is 2); packing the given n_classes without the agreement
test in gbdt/gbdt_schema.mojo `gbdt_host_hook` (the n_classes=4 construction is not refused).

Light fixture: 12 rows x 2 features. Two fits per test; nothing to split across cores.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.member import Value
from mojo_api.estimators_generated import GradientBoosting, HostGBDT

comptime _ROWS = 12
comptime _COLS = 2
comptime _CLASSES = 3


def _x() -> List[Float32]:
    # three groups of four rows, far apart: class 0 near (0, 0), class 1 near (5, 5), class 2 near (10, 0)
    var x: List[Float32] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0,
                            5.0, 5.0, 5.0, 6.0, 6.0, 5.0, 6.0, 6.0,
                            10.0, 0.0, 10.0, 1.0, 11.0, 0.0, 11.0, 1.0]
    return x^


def _y() -> List[Float32]:
    var y: List[Float32] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    return y^


def _fitted(loss: String) raises -> GradientBoosting:
    var model = GradientBoosting(loss=loss, n_estimators=Optional[Int](8), max_depth=Optional[Int](2),
                                 learning_rate=Optional[Float64](0.5))
    model.fit(_x(), _y(), _ROWS, _COLS)
    return model^


def _host(loss: String, text: String, dim: Int, classes: Optional[Int]) raises -> HostGBDT:
    return HostGBDT(loss=Optional[Value](Value.text(loss)), text=Optional[Value](Value.text(text)),
                    n_features_in=Optional[Value](Value.integer(_COLS)),
                    approx_dim=Optional[Value](Value.integer(dim)), n_classes=classes)


def _same_bits(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if bitcast[DType.uint64](a[i]) != bitcast[DType.uint64](b[i]):
            return False
    return True


def _check_loss(loss: String, sums_to_one: Bool) raises:
    var model = _fitted(loss)
    var raw = model.predict(_x(), _ROWS, _COLS)
    var dim = len(raw) // _ROWS
    var want = model.predict_proba(_x(), _ROWS, _COLS)
    require(len(want) == _ROWS * _CLASSES, loss + ": the estimator's predict_proba is 12 x 3, got "
            + String(len(want)) + " values")
    var text = model.model_()
    var host = _host(loss, text, dim, Optional[Int](_CLASSES))
    var got = host.predict_proba(_x(), _ROWS, _COLS)
    require(_same_bits(got, want), loss + ": HostGBDT.predict_proba does not have GradientBoosting's bits")
    for r in range(_ROWS):
        var best = 0
        var total = 0.0
        for c in range(_CLASSES):
            total += got[r * _CLASSES + c]
            if got[r * _CLASSES + c] > got[r * _CLASSES + best]:
                best = c
        if sums_to_one:
            require(abs(total - 1.0) <= 1e-5, loss + ": row " + String(r) + " sums to " + String(total))
        require(best == r // 4, loss + ": row " + String(r) + " is most likely class " + String(best) + ", its group is "
                + String(r // 4))
    var derived = _host(loss, text, dim, None)
    require(derived.n_classes_() == _CLASSES, loss + ": n_classes None is read from the model text as 3, got "
            + String(derived.n_classes_()))
    require(_same_bits(derived.predict_proba(_x(), _ROWS, _COLS), want),
            loss + ": a HostGBDT with n_classes None does not have GradientBoosting's bits")
    var refused = String("")
    try:
        _ = _host(loss, text, dim, Optional[Int](4))
    except problem:
        refused = String(problem)
    require(refused.find("archive n_classes disagrees with model text") >= 0,
            loss + ": n_classes=4 is not refused in the agreement words, got '" + refused + "'")


def test_host_gbdt_multiclass_proba() raises:
    _check_loss(String("MultiClass"), True)


def test_host_gbdt_one_vs_all_proba() raises:
    _check_loss(String("MultiClassOneVsAll"), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
