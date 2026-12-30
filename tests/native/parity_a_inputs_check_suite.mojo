# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Input safety at the public boundary: GradientBoosting's labels / weights / groups, MLPClassifier's partial_fit
classes, the medical-image metrics' empty rules (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Rows the parity audit marked MISSING in the old tests
test_gbdt_input_safety, test_gbdt_group_id, test_mlp_partial_fit_boundary and test_medimg_metrics
(archive/python-tests-disaster-20261209 python_capi/tests/test_parity_*.py). Through the Mojo API.

    0  GradientBoosting(loss='MultiClass') refuses a non-integral label naming the class; Logloss with three
       class_weights for two classes refused naming class_weights
    1  sample_weight NaN, inf, negative and all-zero refused at fit; nan_mode='Forbidden' refuses NaN in X;
       a (0, 2) X refused
    2  group_id under RMSE and Logloss refused naming group_id; under QueryRMSE a non-consecutive grouping refused;
       a group_id one value short refused; non-integral ids refused "should be string or integral type"
    3  MLPClassifier.partial_fit: the first call without classes refused naming classes; declared classes [0, 1, 2]
       with only 0 and 1 observed give classes_ [0, 1, 2] and (n, 3) probabilities; a later call with one feature
       fewer is refused and classes_ stays; non-integral float classes refused
    4  medimg empty rules (MONAI's): both channels empty: Dice NaN under ignore_empty (the default), 1 with
       ignore_empty=False, IoU 1 with ignore_empty=False; Hausdorff distance of an empty prediction against a
       non-empty truth is inf, of both empty NaN
    5  medimg on the CPU column: compute_dice(device='cpu') gives the default call's bits; y_pred and y of other
       shapes are refused
"""
from std.collections import Optional
from std.math import nan, inf, isnan, isinf
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import expect_words, one_key, one_value, call, call_refusal, has, linked_cpu
from mojo_api.member import Member, Value, named_text, named_bool, named_int
from mojo_api.functions import FunctionArray
from mojo_api.estimators_generated import GradientBoosting, MLPClassifier
from mojo_api.values import SchemaValue

comptime PARITY_INPUTS_CASES = 6


def _x(n: Int) -> List[Float32]:
    var x = List[Float32](length=n * 2, fill=0.0)
    for i in range(n * 2):  # small-loop(fixture values)
        x[i] = Float32((i * 7) % 11) / Float32(3)
    return x^


def _refusal_of(mut m: GradientBoosting, x: List[Float32], y: List[Float32], rows: Int) -> String:
    try:
        m.fit(x, y, rows, 2)
    except problem:
        return String(problem)
    return String("")


def _labels_weights() raises:
    var y = List[Float32](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float32(i % 3)
    y[4] = 1.5
    var multi = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("MultiClass"))
    expect_words(_refusal_of(multi, _x(12), y, 12), "class", "MultiClass with a label 1.5")
    var binary = List[Float32](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        binary[i] = Float32(i % 2)
    var weights: List[Float64] = [1.0, 2.0, 3.0]
    var weighted = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("Logloss"),
                                    class_weights=Optional[Value](Value.numbers(weights)))
    expect_words(_refusal_of(weighted, _x(12), binary, 12), "class_weights", "three class_weights for two classes")


def _weights_nan_empty() raises:
    var y = List[Float32](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float32(i) * Float32(0.5)
    for k in range(4):  # small-loop(the four bad weight vectors)
        var w = List[Float32](length=12, fill=1.0)
        if k == 0:
            w[3] = nan[DType.float32]()
        elif k == 1:
            w[3] = inf[DType.float32]()
        elif k == 2:
            w[3] = -1.0
        else:
            for i in range(12):  # small-loop(fixture rows)
                w[i] = 0.0
        var problem = String("")
        try:
            var m = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("RMSE"))
            m.fit(_x(12), y, 12, 2, w)
        except error:
            problem = String(error)
        require(problem.byte_length() > 0, "sample_weight case " + String(k) + " (NaN, inf, negative, all zero) admitted")
    var holes = _x(12)
    holes[5] = nan[DType.float32]()
    var forbidden = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("RMSE"), nan_mode=String("Forbidden"))
    var refused = _refusal_of(forbidden, holes, y, 12)
    require(has(refused, "NaN") or has(refused, "nan"), "nan_mode='Forbidden' admitted NaN in X: " + refused)
    var empty_x = List[Float32]()
    var empty_y = List[Float32]()
    var none = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=String("RMSE"))
    expect_words(_refusal_of(none, empty_x, empty_y, 0), "ValueError", "a (0, 2) X")


def _grouped(loss: String, groups: List[Float64], rows: Int) -> String:
    var y = List[Float32](length=rows, fill=0.0)
    for i in range(rows):  # small-loop(fixture rows)
        y[i] = Float32(i % 2)
    try:
        var m = GradientBoosting(Optional[Int](5), depth=Optional[Int](2), loss_function=loss)
        m.fit(_x(rows), y, rows, 2, group_id=Optional[List[Float64]](groups.copy()))
    except problem:
        return String(problem)
    return String("")


def _group_id() raises:
    var g: List[Float64] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]
    expect_words(_grouped(String("RMSE"), g, 12), "group_id", "group_id under RMSE")
    expect_words(_grouped(String("Logloss"), g, 12), "group_id", "group_id under Logloss")
    var split: List[Float64] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
    require(_grouped(String("QueryRMSE"), split, 12).byte_length() > 0, "a non-consecutive grouping was admitted")
    var short: List[Float64] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0]
    require(_grouped(String("QueryRMSE"), short, 12).byte_length() > 0, "a group_id one value short was admitted")
    var halves: List[Float64] = [0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 3.5, 3.5, 3.5]
    expect_words(_grouped(String("QueryRMSE"), halves, 12), "should be string or integral type",
                 "non-integral group ids")


def _mlp() raises:
    var x = _x(12)
    var y = List[Float64](length=12, fill=0.0)
    for i in range(12):  # small-loop(fixture rows)
        y[i] = Float64(i % 2)
    var first = String("")
    try:
        var m = MLPClassifier(random_state=Optional[Int](0))
        m.partial_fit(x, y, 12, 2)
    except error:
        first = String(error)
    expect_words(first, "classes", "a first partial_fit without classes")
    var declared: List[Float64] = [0.0, 1.0, 2.0]
    var m = MLPClassifier(random_state=Optional[Int](0))
    m.partial_fit(x, y, 12, 2, class_values=Optional[List[Float64]](declared.copy()))
    var classes = m.classes_()
    require(len(classes) == 3 and classes[2] == 2.0, "declared classes [0, 1, 2] are not classes_")
    require(len(m.predict_proba(x, 12, 2)) == 36, "predict_proba is not (12, 3)")
    var narrow = List[Float32](length=12, fill=0.0)
    var narrowed = String("")
    try:
        m.partial_fit(narrow, y, 12, 1)
    except error:
        narrowed = String(error)
    require(narrowed.byte_length() > 0, "a partial_fit with one feature fewer was admitted")
    require(len(m.classes_()) == 3, "a refused partial_fit changed classes_")
    var halves: List[Float64] = [0.5, 1.0]
    var fractional = String("")
    try:
        var f = MLPClassifier(random_state=Optional[Int](0))
        f.partial_fit(x, y, 12, 2, class_values=Optional[List[Float64]](halves.copy()))
    except error:
        fractional = String(error)
    require(fractional.byte_length() > 0, "non-integral float classes were admitted")


def _volume(fill_channel: Int) raises -> FunctionArray:
    """(1, 2, 4, 4) one-hot: channel `fill_channel` (-1: none) holds a 2 x 2 square, the other channel empty."""
    var v = List[Float32](length=32, fill=0.0)
    if fill_channel >= 0:
        for r in range(1, 3):  # small-loop(square rows)
            for c in range(1, 3):  # small-loop(square columns)
                v[fill_channel * 16 + r * 4 + c] = 1.0
    var shape: List[Int] = [1, 2, 4, 4]
    return FunctionArray.f32(v^, 32, 0).with_shape(shape)


def _pair(pred: Int, truth: Int) raises -> List[FunctionArray]:
    var arrays = List[FunctionArray]()
    arrays.append(_volume(pred))
    arrays.append(_volume(truth))
    return arrays^


def _ykeys() -> List[String]:
    var k: List[String] = ["y_pred", "y"]
    return k^


def _medimg_empty() raises:
    var none_k = List[String]()
    var none_v = List[SchemaValue]()
    var dice = call(String("medimg.compute_dice"), none_k, none_v, _ykeys(), _pair(-1, -1)).get("out")
    require(len(dice) == 2 and isnan(dice[0]) and isnan(dice[1]), "Dice of empty channels is not NaN")
    var counted = call(String("medimg.compute_dice"), one_key("ignore_empty"), one_value(named_bool(False)), _ykeys(),
                       _pair(-1, -1)).get("out")
    require(len(counted) == 2 and counted[0] == 1.0 and counted[1] == 1.0, "Dice of empty channels with "
            + "ignore_empty=False is not 1")
    var iou = call(String("medimg.compute_iou"), one_key("ignore_empty"), one_value(named_bool(False)), _ykeys(),
                   _pair(-1, -1)).get("out")
    require(len(iou) == 2 and iou[0] == 1.0, "IoU of empty channels with ignore_empty=False is not 1")
    # the truth's square in channel 1: compute_hausdorff_distance drops channel 0 by default (MONAI's
    # include_background=False, medimg.json), so a square in channel 0 left two empty channels (NaN, not inf)
    var hd = call(String("medimg.compute_hausdorff_distance"), none_k, none_v, _ykeys(), _pair(-1, 1)).get("out")
    require(len(hd) >= 1 and isinf(hd[0]), "Hausdorff distance of an empty prediction is not inf")
    var both = call(String("medimg.compute_hausdorff_distance"), none_k, none_v, _ykeys(), _pair(-1, -1)).get("out")
    require(len(both) >= 1 and isnan(both[0]), "Hausdorff distance of two empty surfaces is not NaN")


def _medimg_cpu_and_shapes() raises:
    if linked_cpu():
        var plain = call(String("medimg.compute_dice"), List[String](), List[SchemaValue](), _ykeys(),
                         _pair(0, 0)).get("out")
        var placed = call(String("medimg.compute_dice"), one_key("device"), one_value(named_text("cpu")), _ykeys(),
                          _pair(0, 0)).get("out")
        require(len(plain) == len(placed), "device='cpu' changes the size of Dice")
        for i in range(len(plain)):  # small-loop(channels)
            require(plain[i] == placed[i] or (isnan(plain[i]) and isnan(placed[i])), "device='cpu' changes Dice")
    # y of one channel is a label map (MONAI's DiceHelper reads each side by its own channels): every voxel is class 0, 16 of
    # them, and y_pred's 2 x 2 square is class 0's: 2 * 4 / (4 + 16) = 0.4. Neither side holds class 1: NaN
    var mapped = List[FunctionArray]()
    mapped.append(_volume(0))
    var background = List[Float32](length=16, fill=0.0)
    var one_channel: List[Int] = [1, 1, 4, 4]
    mapped.append(FunctionArray.f32(background^, 16, 0).with_shape(one_channel))
    var dice = call(String("medimg.compute_dice"), List[String](), List[SchemaValue](), _ykeys(), mapped).get("out")
    require(len(dice) == 2 and abs(dice[0] - 0.4) <= 1e-6 and isnan(dice[1]), "Dice against a label map is not [0.4, NaN]")
    # volumes of other sizes are refused
    var arrays = List[FunctionArray]()
    arrays.append(_volume(0))
    var other = List[Float32](length=16, fill=0.0)
    var shape: List[Int] = [1, 2, 2, 4]
    arrays.append(FunctionArray.f32(other^, 16, 0).with_shape(shape))
    require(call_refusal(String("medimg.compute_dice"), List[String](), List[SchemaValue](), _ykeys(), arrays)
            .byte_length() > 0, "y_pred and y of other shapes were admitted")


def inputs_case(unit: Int) raises:
    if unit == 0:
        _labels_weights()
    elif unit == 1:
        _weights_nan_empty()
    elif unit == 2:
        _group_id()
    elif unit == 3:
        _mlp()
    elif unit == 4:
        _medimg_empty()
    else:
        _medimg_cpu_and_shapes()


def run_checks() raises:
    check_cases_serial("parity_a inputs", PARITY_INPUTS_CASES, inputs_case)


def test_input_safety() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
