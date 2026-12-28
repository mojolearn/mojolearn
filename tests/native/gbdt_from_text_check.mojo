# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GradientBoosting.from_text: a saved model's text made into a GradientBoosting on the library's own device, through
the C functions. It replaces the deleted HostGBDT (one name per feature; `device=` picks where it runs).

A GradientBoosting made from a fitted GradientBoosting's model text answers predict and predict_proba with the bits of
that GradientBoosting's own answers on the same column (gbdt/gbdt_member.mojo: one predict body, one `_proba`; the
made state is the booster itself, kind 1, imported at construction). The same file runs on the CPU column and on every
GPU column: the old HostGBDT ran on the CPU only and was forwarded there from a GPU library.

  - MultiClass, three classes, twelve rows in three far-apart groups of four, eight rounds of depth 2: predict and
    predict_proba have the fitted model's bits, each probability row sums to 1 within 1e-5 (a softmax over all three
    classes, the last one's score pinned at zero) and each row's largest probability is its group's class;
  - MultiClassOneVsAll: the same bits as the fitted model (independent sigmoids: no sum is asked);
  - n_classes left None is read from the model text (3 for both losses: MultiClass stores two scores per row,
    MultiClassOneVsAll three); n_classes=4 is refused "archive n_classes disagrees with model text";
  - model_sha256 and n_trees of the made model equal the fitted model's (the attributes moved from HostGBDT);
  - DEVICE IS OBEYED: on the CPU column, from_text(device='gpu') is refused in the route's words (this library has
    no GPU). Before, HostGBDT took no device and always ran on the CPU.

Planted faults this catches: refusing a multiclass loss in `_proba` again; mapping NEW kind word 6 to a predict-only
kind whose capabilities drop predict_proba (the call raises); a softmax over the stored scores only (the sums are not
1 and the width is 2); packing n_classes without the agreement test in gbdt/gbdt_schema.mojo `gbdt_text_model_hook`
(n_classes=4 is not refused); a named constructor that records `device` and routes on the CPU anyway (the
device='gpu' construction on the CPU column is not refused).

Light fixture: 12 rows x 2 features. Two fits per test; nothing to split across cores.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from mojo_api.values import SchemaValue
from native.parity_a_public import linked_cpu
from mojo_api.member import Member, named_text, named_int, named_none
from mojo_api.estimators_generated import GradientBoosting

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
    var model = GradientBoosting(Optional[Int](8), Optional[Float64](0.5), Optional[Int](2), loss_function=loss)
    model.fit(_x(), _y(), _ROWS, _COLS)
    return model^


def _raw(mut model: GradientBoosting) raises -> List[Float32]:
    """The raw scores, by name: predict's own answer for these losses is the class."""
    return model.predict(_x(), _ROWS, _COLS, prediction_type=Optional[String](String("RawFormulaVal")))


def _from_text(loss: String, text: String, dim: Int, classes: Optional[Int],
               device: Optional[String] = None) raises -> GradientBoosting:
    var keys: List[String] = [String("loss_function"), String("text"), String("n_features_in"), String("approx_dim"),
                              String("n_classes")]
    var values = List[SchemaValue]()
    values.append(named_text(loss))
    values.append(named_text(text))
    values.append(named_int(_COLS))
    values.append(named_int(dim))
    values.append(named_int(classes.value()) if classes else named_none())
    if device:
        keys.append(String("device"))
        values.append(named_text(device.value()))
    return GradientBoosting.from_text(keys^, values^)


def _same_bits64(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if bitcast[DType.uint64](a[i]) != bitcast[DType.uint64](b[i]):
            return False
    return True


def _same_bits32(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            return False
    return True


def _check_loss(loss: String, sums_to_one: Bool) raises:
    var model = _fitted(loss)
    var raw = _raw(model)
    var dim = len(raw) // _ROWS
    var want = model.predict_proba(_x(), _ROWS, _COLS)
    require(len(want) == _ROWS * _CLASSES, loss + ": the estimator's predict_proba is 12 x 3, got "
            + String(len(want)) + " values")
    var text = model.model_()
    var made = _from_text(loss, text, dim, Optional[Int](_CLASSES))
    require(_same_bits32(_raw(made), raw),
            loss + ": GradientBoosting.from_text predict does not have the fitted model's bits")
    var got = made.predict_proba(_x(), _ROWS, _COLS)
    require(_same_bits64(got, want), loss + ": GradientBoosting.from_text predict_proba does not have the fitted "
            + "model's bits")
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
    require(made.model_sha256() == model.model_sha256(), loss + ": model_sha256 differs from the fitted model's")
    require(made.n_trees() == model.n_trees() and made.n_trees() == 8,
            loss + ": n_trees is " + String(made.n_trees()) + ", the fitted model has 8 trees")
    var derived = _from_text(loss, text, dim, None)
    var read_classes = derived.n_classes_()  # (an Optional: None for a model that is no classifier)
    require(Bool(read_classes), loss + ": n_classes None is read from the model text as 3, got None")
    require(read_classes.value() == _CLASSES, loss + ": n_classes None is read from the model text as 3, got "
            + String(read_classes.value()))
    require(_same_bits64(derived.predict_proba(_x(), _ROWS, _COLS), want),
            loss + ": from_text with n_classes None does not have the fitted model's bits")
    var refused = String("")
    try:
        _ = _from_text(loss, text, dim, Optional[Int](4))
    except problem:
        refused = String(problem)
    require(refused.find("archive n_classes disagrees with model text") >= 0,
            loss + ": n_classes=4 is not refused in the agreement words, got '" + refused + "'")


def test_gbdt_from_text_multiclass() raises:
    _check_loss(String("MultiClass"), True)


def test_gbdt_from_text_one_vs_all() raises:
    _check_loss(String("MultiClassOneVsAll"), False)


def test_gbdt_from_text_keeps_its_loss() raises:
    """Audit post091a: the made GradientBoosting answers get_params()['loss_function'] with the loss it was made from (it
    answered the default 'RMSE', so its save wrote loss RMSE for a MultiClass model and the loaded model refused
    predict_proba); its model file, loaded again, is a MultiClass model; it has no
    feature_importances_ (a model text carries none: AttributeError, not an empty array). Planted faults this
    catches: dropping the loss copy in core/member_host_door.mojo `_made_values` (step 1a), or the absent mark."""
    var model = _fitted(String("MultiClass"))
    var dim = len(_raw(model)) // _ROWS
    var made = _from_text(String("MultiClass"), model.model_(), dim, Optional[Int](_CLASSES))
    var loss = made.member.get_param(String("loss_function"))
    require(loss.text == "MultiClass", "from_text get_params()['loss_function'] is '" + loss.text + "', made with MultiClass")
    var refused = String("")
    try:
        _ = made.feature_importances_()
    except problem:
        refused = String(problem)
    require(refused.startswith("AttributeError") and refused.find("feature_importances_") >= 0,
            "from_text feature_importances_ is not absent: got '" + refused + "'")
    var loaded = Member.load(made.member.save())
    var saved_loss = loaded.get_param(String("loss_function"))
    require(saved_loss.text == "MultiClass", "the saved from_text model loads with loss '" + saved_loss.text
            + "', made with MultiClass")


def test_gbdt_from_text_device_obeyed() raises:
    """device='gpu' on the CPU column is refused (the device is a route, never only a recorded word)."""
    if linked_cpu():
        var model = _fitted(String("MultiClass"))
        var dim = len(_raw(model)) // _ROWS
        var refused = String("")
        try:
            _ = _from_text(String("MultiClass"), model.model_(), dim, None, Optional[String](String("gpu")))
        except problem:
            refused = String(problem)
        require(refused.byte_length() > 0, "from_text(device='gpu') on the CPU column was not refused: the device "
                + "was recorded and not obeyed")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
