# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The image resampling functions at the public boundary (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). From the old test test_image_resample (python_capi/tests/
test_parity_image.py, archive/python-tests-disaster-20261209) rows the parity audit marked MISSING at the API (the
kernels' coefficients and values are checks/native_tests/image_resample.mojo's). Calls: ndimage.zoom, image.rescale,
image.resize, ndimage.spline_filter, ndimage.spline_filter1d, image.resample_to_spacing (core/schema/functions/
image.json and ndimage.json: lane w641 moved SciPy's three to ndimage) through mojo_api/functions.mojo; every answer
is the output "out", float32 (the inputs here are float32).

    0  shapes: zoom of a (4, 6) array by 2 is (8, 12) (round(n * zoom) per axis); rescale of (8, 6) by 0.5 is (4, 3);
       zoom's output= is refused by the read-only call and written by function_call_in_place
    1 skimage's integer scaling: resize of a uint8 image of 255 answers 1.0 (img_as_float), with
       preserve_range=True 255; order 0 keeps the input's values (only values present in the input come out)
    2  Pillow's integer code 2 is 'bilinear': convention='pil', resample=2 and resample='bilinear' give the same bits
    3  spline_filter and spline_filter1d of order 1 are the identity (the order-1 B-spline coefficients are the
       samples)
    4  resample_to_spacing with new_spacing equal to current_spacing returns the volume unchanged (shape and values)
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import expect_words, one_key, one_value, call
from mojo_api.member import named_text, named_int, named_bool, named_float, named_numbers
from mojo_api.functions import FunctionArray, FunctionOutputs, function_call, function_call_in_place, function_id
from mojo_api.values import SchemaValue

comptime PARITY_IMAGE_CASES = 5


def _ramp(rows: Int, cols: Int) -> List[Float32]:
    var x = List[Float32](length=rows * cols, fill=0.0)
    for i in range(rows * cols):  # small-loop(fixture pixels)
        x[i] = Float32((i * 5) % 7) / Float32(7)
    return x^


def _one(key: String, var a: FunctionArray) -> Tuple[List[String], List[FunctionArray]]:
    var keys: List[String] = [key]
    var arrays = List[FunctionArray]()
    arrays.append(a^)
    return (keys^, arrays^)


def _over_input(path: String, param: String, value: SchemaValue, var input: FunctionArray) raises -> FunctionOutputs:
    """A read-only call of an ndimage function whose optional `output=` (SciPy's, an array it writes) is not given
    (lane w854: `function_call` refused every call of such a function)."""
    var values = List[SchemaValue]()
    values.append(value.copy())
    var arrays = List[FunctionArray]()
    arrays.append(input^)
    return function_call(function_id(path), one_key(param), values, one_key("input"), arrays)


def _output_needs_a_mutable_borrow() raises:
    """zoom given an `output` writes it: refused by `function_call`, whose arrays are borrowed read-only, and written
    by `function_call_in_place`, with the values the call without it answers."""
    var want = _over_input(String("ndimage.zoom"), String("zoom"), named_float(2.0),
                           FunctionArray.f32(_ramp(4, 6), 4, 6)).get("out")
    var keys: List[String] = ["input", "output"]
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(_ramp(4, 6), 4, 6))
    arrays.append(FunctionArray.f32(List[Float32](length=96, fill=Float32(-1.0)), 8, 12))
    var id = function_id(String("ndimage.zoom"))
    var said = String("")
    try:
        _ = function_call(id, one_key("zoom"), one_value(named_float(2.0)), keys, arrays)
    except error:
        said = String(error)
    expect_words(said, "writes the array 'output'", "function_call of ndimage.zoom with an output")
    _ = function_call_in_place(id, one_key("zoom"), one_value(named_float(2.0)), keys, arrays)
    for i in range(96):  # small-loop(output pixels)
        require(Float64(arrays[1].f32s[i]) == want[i], "zoom's output= differs from its answer at " + String(i))


def _shape(outs: FunctionOutputs) raises -> Tuple[Int, Int]:
    var k = outs.index("out")
    require(k >= 0, "no output 'out'")
    return (outs.rows[k], outs.cols[k])


def _shapes() raises:
    var zoomed = _over_input(String("ndimage.zoom"), String("zoom"), named_float(2.0),
                             FunctionArray.f32(_ramp(4, 6), 4, 6))
    var s = _shape(zoomed)
    require(s[0] == 8 and s[1] == 12 and len(zoomed.get("out")) == 96, "zoom of (4, 6) by 2 is not (8, 12)")
    var r = _one(String("image"), FunctionArray.f32(_ramp(8, 6), 8, 6))
    var rescaled = call(String("image.rescale"), one_key("scale"), one_value(named_float(0.5)), r[0], r[1])
    var t = _shape(rescaled)
    require(t[0] == 4 and t[1] == 3, "rescale of (8, 6) by 0.5 is not (4, 3)")
    _output_needs_a_mutable_borrow()


def _u8_image() raises -> FunctionArray:
    var px = List[UInt8](length=16, fill=UInt8(255))
    return FunctionArray.u8(px^, 4, 4)


def _integer_scaling() raises:
    var size: List[Float64] = [2.0, 2.0]
    var a = _one(String("image"), _u8_image())
    var plain = call(String("image.resize"), one_key("output_shape"), one_value(named_numbers(size)), a[0], a[1])
    var v = plain.get("out")
    require(len(v) == 4, "resize to (2, 2) does not answer 4 values")
    for i in range(4):  # small-loop(output pixels)
        require(v[i] == 1.0, "a uint8 255 does not resize to 1.0 (img_as_float)")
    var keys: List[String] = ["output_shape", "preserve_range"]
    var values = List[SchemaValue]()
    values.append(named_numbers(size))
    values.append(named_bool(True))
    var b = _one(String("image"), _u8_image())
    var kept = call(String("image.resize"), keys, values, b[0], b[1]).get("out")
    for i in range(4):  # small-loop(output pixels)
        require(kept[i] == 255.0, "preserve_range=True does not keep 255")
    var mixed = List[Float32](length=16, fill=0.0)
    for i in range(16):  # small-loop(fixture pixels)
        mixed[i] = Float32(i % 3)
    var keys0: List[String] = ["output_shape", "order", "preserve_range"]
    var values0 = List[SchemaValue]()
    var bigger: List[Float64] = [7.0, 5.0]
    values0.append(named_numbers(bigger))
    values0.append(named_int(0))
    values0.append(named_bool(True))
    var c = _one(String("image"), FunctionArray.f32(mixed^, 4, 4))
    var nearest = call(String("image.resize"), keys0, values0, c[0], c[1]).get("out")
    for i in range(len(nearest)):  # small-loop(output pixels)
        var w = nearest[i]
        require(w == 0.0 or w == 1.0 or w == 2.0, "order 0 made a value that is not in the input: " + String(w))


def _pil_code() raises:
    var size: List[Float64] = [3.0, 5.0]
    var keys: List[String] = ["output_shape", "convention", "resample"]
    var by_code = List[SchemaValue]()
    by_code.append(named_numbers(size))
    by_code.append(named_text("pil"))
    by_code.append(named_int(2))
    var by_name = List[SchemaValue]()
    by_name.append(named_numbers(size))
    by_name.append(named_text("pil"))
    by_name.append(named_text("bilinear"))
    var a = _one(String("image"), FunctionArray.f32(_ramp(6, 8), 6, 8))
    var b = _one(String("image"), FunctionArray.f32(_ramp(6, 8), 6, 8))
    var x = call(String("image.resize"), keys, by_code, a[0], a[1]).get("out")
    var y = call(String("image.resize"), keys, by_name, b[0], b[1]).get("out")
    require(len(x) == 15 and len(x) == len(y), "resize to (3, 5) does not answer 15 values")
    for i in range(len(x)):  # small-loop(output pixels)
        require(x[i] == y[i], "Pillow code 2 is not 'bilinear' at pixel " + String(i))


def _spline_identity() raises:
    var x = _ramp(5, 6)
    var two = _over_input(String("ndimage.spline_filter"), String("order"), named_int(1),
                          FunctionArray.f32(x.copy(), 5, 6)).get("out")
    var one = _over_input(String("ndimage.spline_filter1d"), String("order"), named_int(1),
                          FunctionArray.f32(x.copy(), 5, 6)).get("out")
    require(len(two) == 30 and len(one) == 30, "spline_filter does not keep the input's shape")
    for i in range(30):  # small-loop(fixture values)
        require(two[i] == Float64(x[i]), "spline_filter order 1 is not the identity at " + String(i))
        require(one[i] == Float64(x[i]), "spline_filter1d order 1 is not the identity at " + String(i))


def _spacing_identity() raises:
    var n = 3 * 4 * 5
    var v = List[Float32](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture voxels)
        v[i] = Float32((i * 11) % 13)
    var vol = FunctionArray.f32(v.copy(), n, 0)
    var shape: List[Int] = [3, 4, 5]
    vol = vol^.with_shape(shape)
    var a = _one(String("data"), vol^)
    var spacing: List[Float64] = [1.0, 2.0, 2.0]
    var keys: List[String] = ["current_spacing", "new_spacing"]
    var values = List[SchemaValue]()
    values.append(named_numbers(spacing))
    values.append(named_numbers(spacing))
    var res = call(String("image.resample_to_spacing"), keys, values, a[0], a[1]).get("out")
    require(len(res) == n, "an identity spacing changed the volume's size")
    for i in range(n):  # small-loop(fixture voxels)
        require(abs(res[i] - Float64(v[i])) <= 1e-5, "an identity spacing changed voxel " + String(i))


def image_case(unit: Int) raises:
    if unit == 0:
        _shapes()
    elif unit == 1:
        _integer_scaling()
    elif unit == 2:
        _pil_code()
    elif unit == 3:
        _spline_identity()
    else:
        _spacing_identity()


def run_checks() raises:
    check_cases_serial("parity_a image", PARITY_IMAGE_CASES, image_case)


def test_image_resample() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
