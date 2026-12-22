# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The scipy-convention image functions `mojolearn.ndimage.zoom` (moved from image by lane w641), `map_coordinates`, `spline_filter` and
`spline_filter1d` against their pinned scipy.ndimage fixtures (lane oracle-G7, 2026-12-04).

Each function has one file under checks/oracle_fixtures/image/ (written once, offline, by tools/oracle/gen_image.py
from scipy.ndimage in float64 on the float32 input words; the file names the version): every spline order 0..5, every
boundary mode, grid_mode, prefilter off, 1-D to 3-D inputs, downsampling, a unit-zoom axis and the zoom refusal. This
check forms the request words with the door's own builders (image/image_plan.mojo `img_scipy_mode_word`,
`img_zoom_out_dims`, `img_zoom_ints`, `img_zoom_floats`, `img_map_ints`, `img_spline_ints`), runs the host table
(image/host/image_native.mojo `image_native_operation`, the CPU column the door's provider runs) and compares the
output with the case's tolerance and reason. The files are independent units across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_image.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from image.image_plan import (
    IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER, img_scipy_mode_word, img_zoom_out_dims,
    img_zoom_ints, img_zoom_floats, img_map_ints, img_spline_ints,
)
from image.host.image_native import image_native_operation as host_operation

#: One file per function (gen_image.py BUILDERS).
comptime IMAGE_ORACLE_FILES = 4


def _mode(c: OracleCase) raises -> Int:
    """The MODE word: an index into gen_image.py's MODES, named to the door's mode table."""
    var names: List[String] = ["nearest", "wrap", "reflect", "grid-mirror", "mirror", "constant", "grid-wrap",
                               "grid-constant"]
    var w = img_scipy_mode_word(names[c.word("MODE", -1)])
    require(w >= 0, c.label() + ": unknown mode word")
    return w


def _dims(c: OracleCase) -> List[Int]:
    var d = List[Int]()
    for a in range(c.word("RANK", 0)):  # small-loop(rank <= 5)
        d.append(c.word("D" + String(a), 1))
    return d^


def _count(d: List[Int]) -> Int:
    var n = 1
    for a in range(len(d)):  # small-loop(rank <= 5)
        n *= d[a]
    return n


def _call(op: Int, mut inputs: List[List[Float32]], n_out: Int, ints: List[Int],
          floats: List[Float64]) raises -> List[Float64]:
    var y = List[Float32](length=max(n_out, 1), fill=Float32(-7))
    var a = List[Int]()
    for i in range(len(inputs)):  # small-loop(the call's input slots)
        a.append(Int(inputs[i].unsafe_ptr()))
    a.append(Int(y.unsafe_ptr()))
    _ = host_operation(op, a, ints, floats)
    _ = len(a)
    _ = len(inputs)  # read through `a`: named past the call (AGENTS.md part 6)
    return widen(y)


def _run(c: OracleCase) raises -> List[List[Float64]]:
    var in_d = _dims(c)
    var order = c.word("ORDER", -1)
    var mode = _mode(c)
    var inputs = List[List[Float32]]()
    for s in range(len(c.ins)):  # small-loop(a case's input slots)
        inputs.append(c.ins[s].words.copy())
    var res = List[List[Float64]]()
    if c.op == "IMG_ZOOM":
        var zooms = List[Float64]()
        for a in range(len(in_d)):  # small-loop(rank <= 5)
            zooms.append(c.real("Z" + String(a), 1.0))
        var out_d = img_zoom_out_dims(in_d, zooms, "zoom")
        var ints = img_zoom_ints(in_d, out_d, order, mode, c.word("GRID", 0) != 0, c.word("PREFILTER", 1) != 0)
        res.append(_call(IMG_OP_ZOOM, inputs, _count(out_d), ints, img_zoom_floats(c.real("CVAL", 0.0))))
    elif c.op == "IMG_MAP":
        var npts = c.word("NPTS", -1)
        var ints = img_map_ints(in_d, npts, order, mode, c.word("PREFILTER", 1) != 0)
        var floats: List[Float64] = [c.real("CVAL", 0.0)]
        res.append(_call(IMG_OP_MAP_COORDINATES, inputs, npts, ints, floats))
    elif c.op == "IMG_SPLINE":
        var ints = img_spline_ints(in_d, order, mode, c.word("MASK", -1))
        res.append(_call(IMG_OP_SPLINE_FILTER, inputs, _count(in_d), ints, List[Float64]()))
    else:
        raise Error("unknown image operation " + c.op)
    return res^


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _image_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("image")
    var fx = oracle_read(paths[unit], "image")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each a native call over its samples)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_image_oracle() raises:
    var n = len(oracle_index("image"))
    require(n == IMAGE_ORACLE_FILES, "src/checks/oracle_fixtures/image/INDEX lists " + String(n) + " files, expected "
            + String(IMAGE_ORACLE_FILES))
    check_cases("image oracle", n, _image_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
