# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONNX ScatterND and NonMaxSuppression of lane onnx-ops-4 (2026-11-29): autograd/nn_scatter.mojo nn_scatter_nd,
autograd/nn_scatter_ops.mojo OP_SCT_ND_FOLD, autograd/nms.mojo and autograd/nms_ops.mojo.

One test, test_scatter_nd_nms, runs seven independent units across host cores (each on its own HostExec), every
expected word written here by hand:
  - unit 0, ScatterND none: ONNX's first example (data 1..8, rows 4, 3, 1, 7); a repeated row (the LAST update
    wins); a negative position; k = 2 slices of a (2, 2, 2) data.
  - unit 1, ScatterND add: three updates of one cell, 1, 1e8, -1e8, folded from data 0 in ascending update order
    ((0 + 1) + 1e8) - 1e8 = 0 in float32 (another order gives 1); a cell no row names keeps data's word.
  - unit 2, ScatterND mul (2 * 3 * 4 = 24), min with a NaN (np.minimum: the NaN propagates), max (the largest).
  - unit 3, ScatterND refusals in words: a position outside its axis, a fraction, updates of the wrong shape, a
    reduction kind out of range.
  - unit 4, NonMaxSuppression on ONNX's six boxes: two batches and two classes (score threshold 0.4: the second
    class keeps one box, so its row follows the first class's two and the padding comes last), the center-point
    format, max_output 0 (one padding row), and the count op on each result.
  - unit 5, NaN scores: with a score threshold a NaN is never kept; without one it ranks first.
  - unit 6, equal scores: the lower box index first.
  - one `SCATTER_ND_NMS <unit> digest` line over each unit's words.

Columns: the CPU column runs on HostExec. The device column runs each unit on DeviceExec AND HostExec and requires
the same words.
"""
from std.math import isnan
from std.memory import bitcast
from std.testing import TestSuite
from std.time import perf_counter_ns
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.rankn_api import rn_as_shape, rn_shape
from autograd.nn_scatter import nn_scatter_nd
from autograd.nn_scatter_ops import SCT_ND_NONE, SCT_ND_ADD, SCT_ND_MUL, SCT_ND_MIN, SCT_ND_MAX
from autograd.nms import nms_select, nms_count
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD


def _fail(message: String) raises:
    print("FAIL SCATTER_ND_NMS", message)
    raise Error(message)


def _require(ok: Bool, message: String) raises:
    if not ok:
        _fail(message)


def _digest(words: List[Float32]) -> UInt64:
    var d = UInt64(1469598103934665603)
    for i in range(len(words)):  # small-loop(check digest): fixture-sized, no product work
        d = (d ^ UInt64(bitcast[DType.uint32](words[i]))) * UInt64(1099511628211)
    return d


def _same_words(name: String, a: List[Float32], b: List[Float32]) raises:
    if len(a) != len(b):
        _fail(name + ": word counts differ " + String(len(a)) + " vs " + String(len(b)))
    for i in range(len(a)):  # small-loop(check comparison): fixture-sized
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            _fail(name + ": words differ at " + String(i) + " (" + String(a[i]) + " vs " + String(b[i]) + ")")


def _same_ints(name: String, got: List[Float32], want: List[Int]) raises:
    """got holds int32 words (bit patterns)."""
    if len(got) != len(want):
        _fail(name + ": " + String(len(got)) + " words, expected " + String(len(want)))
    for i in range(len(want)):  # small-loop(check comparison): fixture-sized
        var v = Int(bitcast[DType.int32](got[i]))
        if v != want[i]:
            _fail(name + ": word " + String(i) + " is " + String(v) + ", expected " + String(want[i]))


def _t[E: Exec](mut tape: Tape, mut ex: E, values: List[Float32], dims: List[Int]) raises -> Tensor:
    """A tensor of `dims` holding `values` (row-major)."""
    var t = tape.tensor(ex, values, len(values), 1, False)
    return rn_as_shape(tape, ex, t, rn_shape(dims, "fixture"))


def _scatter[E: Exec](mut ex: E, data: List[Float32], ddims: List[Int], idx: List[Float32], idims: List[Int],
                      upd: List[Float32], udims: List[Int], kind: Int) raises -> List[Float32]:
    var tape = Tape()
    var d = _t(tape, ex, data, ddims)
    var i = _t(tape, ex, idx, idims)
    var u = _t(tape, ex, upd, udims)
    var y = nn_scatter_nd(tape, ex, d, i, u, kind)
    var got = tape.values(ex, y)
    tape.release(ex)
    return got^


# ---------------------------------------------------------------- ScatterND
def run_scatter_none[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var got = _scatter(ex, [1, 2, 3, 4, 5, 6, 7, 8], [8], [4, 3, 1, 7], [4, 1], [9, 10, 11, 12], [4], SCT_ND_NONE)
    _same_words("ONNX example 1", got, [1, 11, 3, 10, 9, 6, 7, 12])
    words.extend(got^)
    got = _scatter(ex, [0, 0, 0, 0], [4], [1, 1, 2], [3, 1], [5, 6, 7], [3], SCT_ND_NONE)
    _same_words("repeated row, last wins", got, [0, 6, 7, 0])
    words.extend(got^)
    got = _scatter(ex, [0, 1, 2, 3], [4], [-1], [1, 1], [9], [1], SCT_ND_NONE)
    _same_words("negative position", got, [0, 1, 2, 9])
    words.extend(got^)
    got = _scatter(ex, [0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 2], [0, 1, 1, 0], [2, 2], [1, 2, 3, 4], [2, 2], SCT_ND_NONE)
    _same_words("k = 2 slices", got, [0, 0, 1, 2, 3, 4, 0, 0])
    words.extend(got^)
    print("SCATTER_ND_NMS none digest", _digest(words))
    return words^


def run_scatter_add[E: Exec](mut ex: E) raises -> List[Float32]:
    var got = _scatter(ex, [0, 7], [2], [0, 0, 0], [3, 1], [1, 1.0e8, -1.0e8], [3], SCT_ND_ADD)
    _same_words("add in ascending update order", got, [0, 7])
    print("SCATTER_ND_NMS add digest", _digest(got))
    return got^


def run_scatter_fold[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var got = _scatter(ex, [2, 2, 2], [3], [1, 1], [2, 1], [3, 4], [2], SCT_ND_MUL)
    _same_words("mul", got, [2, 24, 2])
    words.extend(got^)
    var nan = Float32(0.0) / Float32(0.0)
    got = _scatter(ex, [5, 5, 5], [3], [0, 0, 0, 2], [4, 1], [3, nan, 1, 6], [4], SCT_ND_MIN)
    _require(isnan(got[0]), "min: a NaN update propagates (np.minimum), got " + String(got[0]))
    _require(got[1] == 5 and got[2] == 5, "min: the other cells")
    words.extend(got^)
    got = _scatter(ex, [1, 1, 1], [3], [2, 2, 2], [3, 1], [4, 9, 2], [3], SCT_ND_MAX)
    _same_words("max", got, [1, 1, 9])
    words.extend(got^)
    print("SCATTER_ND_NMS fold digest", _digest(words))
    return words^


def _refused[E: Exec](mut ex: E, idx: List[Float32], upd: List[Float32], udims: List[Int], kind: Int,
                      words: String) raises:
    var ok = False
    try:
        _ = _scatter(ex, [0, 0, 0, 0], [4], idx, [len(idx), 1], upd, udims, kind)
    except e:
        ok = words in String(e)
        if not ok:
            _fail("refusal '" + words + "' expected, got: " + String(e))
    _require(ok, "no refusal for '" + words + "'")


def run_scatter_refusals[E: Exec](mut ex: E) raises -> List[Float32]:
    _refused(ex, [4], [1], [1], SCT_ND_NONE, "names a position outside")
    _refused(ex, [1.5], [1], [1], SCT_ND_NONE, "names a position outside")
    _refused(ex, [1], [1, 2], [2], SCT_ND_NONE, "updates must have the shape")
    _refused(ex, [1], [1], [1], 5, "reduction kind must be")
    var words: List[Float32] = [1]
    return words^


# ---------------------------------------------------------------- NonMaxSuppression
def _boxes(batches: Int, center: Bool) -> List[Float32]:
    """ONNX's six test boxes, corners [y1, x1, y2, x2] or [x_center, y_center, w, h], for every batch."""
    var corners: List[Float32] = [0, 0, 1, 1, 0, 0.1, 1, 1.1, 0, -0.1, 1, 0.9, 0, 10, 1, 11, 0, 10.1, 1, 11.1,
                                  0, 100, 1, 101]
    var centers: List[Float32] = [0.5, 0.5, 1, 1, 0.5, 0.6, 1, 1, 0.5, 0.4, 1, 1, 0.5, 10.5, 1, 1, 0.5, 10.6, 1, 1,
                                  0.5, 100.5, 1, 1]
    var out = List[Float32]()
    for _ in range(batches):  # small-loop(fixture)
        out.extend((centers if center else corners).copy())
    return out^


def _nms[E: Exec](mut ex: E, boxes: List[Float32], scores: List[Float32], B: Int, C: Int, N: Int, mo: Int,
                  iou: Float32, thr: Float32, has_thr: Bool, center: Int, want: List[Int], name: String,
                  mut words: List[Float32]) raises:
    var tape = Tape()
    var b = _t(tape, ex, boxes, [B, N, 4])
    var s = _t(tape, ex, scores, [B, C, N])
    var sel = nms_select(tape, ex, b, s, mo, iou, thr, has_thr, center)
    var cnt = nms_count(tape, ex, sel)
    var got = tape.values(ex, sel)
    var gc = tape.values(ex, cnt)
    tape.release(ex)
    _same_ints(name, got, want)
    var kept = 0
    for r in range(len(want) // 3):  # small-loop(fixture)
        if want[r * 3] >= 0:
            kept += 1
    var wc: List[Int] = [kept]
    _same_ints(name + " count", gc, wc)
    words.extend(got^)
    words.extend(gc^)


def run_nms_onnx[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var sc: List[Float32] = [0.9, 0.75, 0.6, 0.95, 0.5, 0.3]
    var other: List[Float32] = [0.1, 0.1, 0.1, 0.95, 0.1, 0.1]
    # two batches x two classes (class 1 keeps one box above 0.4)
    var scores = List[Float32]()
    for _ in range(2):  # small-loop(fixture)
        scores.extend(sc.copy())
        scores.extend(other.copy())
    _nms(ex, _boxes(2, False), scores, 2, 2, 6, 3, 0.5, 0.4, True, 0,
         [0, 0, 3, 0, 0, 0, 0, 1, 3, 1, 0, 3, 1, 0, 0, 1, 1, 3,
          -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
         "two batches, two classes", words)
    _nms(ex, _boxes(1, True), sc, 1, 1, 6, 3, 0.5, 0.0, True, 1, [0, 0, 3, 0, 0, 0, 0, 0, 5], "center point",
         words)
    _nms(ex, _boxes(1, False), sc, 1, 1, 6, 3, 0.5, 0.0, False, 0, [0, 0, 3, 0, 0, 0, 0, 0, 5],
         "no score threshold", words)
    _nms(ex, _boxes(1, False), sc, 1, 1, 6, 0, 0.5, 0.0, False, 0, [-1, -1, -1], "max_output 0", words)
    print("SCATTER_ND_NMS onnx digest", _digest(words))
    return words^


def _disjoint(n: Int) -> List[Float32]:
    """n unit boxes far apart (no two intersect)."""
    var out = List[Float32]()
    for i in range(n):  # small-loop(fixture)
        out.append(0)
        out.append(Float32(10 * i))
        out.append(1)
        out.append(Float32(10 * i + 1))
    return out^


def run_nms_nan[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var nan = Float32(0.0) / Float32(0.0)
    var sc: List[Float32] = [nan, 0.9, 0.8]
    _nms(ex, _disjoint(3), sc, 1, 1, 3, 3, 0.5, 0.5, True, 0, [0, 0, 1, 0, 0, 2, -1, -1, -1], "NaN, threshold",
         words)
    _nms(ex, _disjoint(3), sc, 1, 1, 3, 3, 0.5, 0.0, False, 0, [0, 0, 0, 0, 0, 1, 0, 0, 2], "NaN first", words)
    print("SCATTER_ND_NMS nan digest", _digest(words))
    return words^


def run_nms_ties[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var sc: List[Float32] = [0.5, 0.7, 0.5, 0.5]
    _nms(ex, _disjoint(4), sc, 1, 1, 4, 3, 0.5, 0.0, False, 0, [0, 0, 1, 0, 0, 0, 0, 0, 2], "ties", words)
    print("SCATTER_ND_NMS ties digest", _digest(words))
    return words^


# ---------------------------------------------------------------- tests
comptime _UNITS = 7


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    var t0 = perf_counter_ns()
    var words: List[Float32]
    if unit == 0:
        words = run_scatter_none(ex)
    elif unit == 1:
        words = run_scatter_add(ex)
    elif unit == 2:
        words = run_scatter_fold(ex)
    elif unit == 3:
        words = run_scatter_refusals(ex)
    elif unit == 4:
        words = run_nms_onnx(ex)
    elif unit == 5:
        words = run_nms_nan(ex)
    else:
        words = run_nms_ties(ex)
    print("SCATTER_ND_NMS unit", unit, "seconds", Float64(perf_counter_ns() - t0) * 1.0e-9)
    return words^


def test_scatter_nd_nms() raises:
    # Independent units: on the host column each runs on its own HostExec across host cores; the device column
    # then runs them in order on the one device and requires the host words.
    var failed = List[Int](length=_UNITS, fill=0)
    var host_words = List[List[Float32]](length=_UNITS, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp}:
        try:
            var host = HostExec()
            wp[unit] = _run_unit(host, unit)
        except error:
            print("FAIL SCATTER_ND_NMS unit", unit, error)
            fp[unit] = 1
    host_parallelize(task, _UNITS)
    for u in range(_UNITS):  # small-loop(_UNITS: failure flags)
        if failed[u] != 0:
            _fail("unit " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for unit in range(_UNITS):  # driver-loop: over the units on the one device
            var dev = DeviceExec()
            var dw = _run_unit(dev, unit)
            _same_words("unit " + String(unit) + " host vs device", host_words[unit], dw)
    _ = failed^
    _ = host_words^
    print("PASS SCATTER_ND_NMS units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
