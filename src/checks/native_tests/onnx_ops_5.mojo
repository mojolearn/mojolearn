# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane onnx-ops-5 (2026-11-29): the kernels it added. autograd/nms.mojo's bitmask form (autograd/nms_ops.mojo
OP_NMS_EXTENTS, OP_NMS_MASK, OP_NMS_SCAN) and its float-value result (OP_NMS_WRITE_F); ScatterND's VJP for
reductions none and add (autograd/nn_scatter.mojo nn_scatter_nd_vjp, tag 207 through ImportRules); the seeded
Bernoulli draw (autograd/special_api.mojo spf_bernoulli, OP_SPF_BERNOULLI).

One test, test_onnx_ops_5, runs three independent units across host cores (each on its own HostExec):
  - unit 0, NonMaxSuppression: 2 batches x 3 classes x 70 generated boxes (70 boxes span three 32-bit mask words,
    so a line's chain crosses word boundaries), with and without a score threshold, corner and center-point
    boxes: the bitmask form's words equal the per-line sweep's word for word (the sweep is the reference the
    greedy rule defines), and the float-value result holds the same integers as the int32 words.
  - unit 1, ScatterND gradients of sum(w * y): reduction none with a repeated row (the overwritten update and the
    replaced data rows take 0) and add (d data = w, d updates = w at their rows), every expected word written here.
  - unit 2, Bernoulli: p = 0 draws 0, p = 1 draws 1, every draw is 0 or 1, the same (seed, counter) gives the same
    words, another counter other words, and the mean of 1024 draws at p = 0.5 lies in [0.4, 0.6].
  - one `ONNX_OPS_5 <unit> digest` line over each unit's words.

Columns: the CPU column runs on HostExec. The device column runs each unit on DeviceExec AND HostExec and requires
the same words.
"""
from std.memory import bitcast
from std.testing import TestSuite
from std.time import perf_counter_ns
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_as_shape, rn_shape
from autograd.import_rules import ImportRules
from autograd.nn_scatter import nn_scatter_nd
from autograd.nn_scatter_ops import SCT_ND_NONE, SCT_ND_ADD
from autograd.nms import nms_select, nms_count
from autograd.special_api import spf_bernoulli
from autograd.ops import AXIS_ALL
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD


def _fail(message: String) raises:
    print("FAIL ONNX_OPS_5", message)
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


def _lcg(mut state: UInt64) -> Float64:
    """A value in [0, 1) from a 64-bit LCG (fixture data only)."""
    state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return Float64(Int(state >> UInt64(40))) / 16777216.0


def _t[E: Exec](mut tape: Tape, mut ex: E, values: List[Float32], dims: List[Int], grad: Bool) raises -> Tensor:
    """A tensor of `dims` holding `values` (row-major)."""
    var t = tape.tensor(ex, values, len(values), 1, grad)
    return rn_as_shape(tape, ex, t, rn_shape(dims, "fixture"))


# ---------------------------------------------------------------- NonMaxSuppression
comptime _B = 2
comptime _C = 3
comptime _N = 70


def _gen_boxes(seed: UInt64) -> List[Float32]:
    """_B x _N boxes in a 10 x 10 field, sides 1 .. 4 (many overlaps at many IoUs), as four words each."""
    var state = seed
    var out = List[Float32]()
    for _ in range(_B * _N):  # small-loop(fixture)
        var y = Float32(_lcg(state) * 10.0)
        var x = Float32(_lcg(state) * 10.0)
        var h = Float32(1.0 + _lcg(state) * 3.0)
        var w = Float32(1.0 + _lcg(state) * 3.0)
        out.append(y)
        out.append(x)
        out.append(y + h)
        out.append(x + w)
    return out^


def _nms_words[E: Exec](mut ex: E, boxes: List[Float32], scores: List[Float32], mo: Int, iou: Float32, thr: Float32,
                        has_thr: Bool, center: Int, as_float: Bool, sweep: Bool) raises -> List[Float32]:
    var tape = Tape()
    var b = _t(tape, ex, boxes, [_B, _N, 4], False)
    var s = _t(tape, ex, scores, [_B, _C, _N], False)
    var sel = nms_select(tape, ex, b, s, mo, iou, thr, has_thr, center, as_float, sweep)
    var got = tape.values(ex, sel)
    if not as_float:
        var cnt = nms_count(tape, ex, sel)
        got.extend(tape.values(ex, cnt))
    tape.release(ex)
    return got^


def run_nms_forms[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    var boxes = _gen_boxes(UInt64(20261129))
    var state = UInt64(5)
    var scores = List[Float32]()
    for _ in range(_B * _C * _N):  # small-loop(fixture)
        scores.append(Float32(_lcg(state)))
    for which in range(4):  # small-loop(four fixture cases)
        var has_thr = which % 2 == 0
        var center = which // 2
        var mo = 9 if which < 2 else 40
        var iou = Float32(0.3) if which % 2 == 0 else Float32(0.5)
        var thr = Float32(0.2)
        var name = "case " + String(which)
        var mask = _nms_words(ex, boxes, scores, mo, iou, thr, has_thr, center, False, False)
        var sweep = _nms_words(ex, boxes, scores, mo, iou, thr, has_thr, center, False, True)
        _same_words(name + ": the bitmask form against the sweep", mask, sweep)
        var fl = _nms_words(ex, boxes, scores, mo, iou, thr, has_thr, center, True, False)
        _require(len(fl) == len(mask) - 1, name + ": the float form's row count")
        var kept = 0
        for i in range(len(fl)):  # small-loop(fixture)
            var iv = Int(bitcast[DType.int32](mask[i]))
            _require(fl[i] == Float32(iv), name + ": float word " + String(i) + " is " + String(fl[i])
                     + ", the int32 word " + String(iv))
            if i % 3 == 0 and iv >= 0:
                kept += 1
        _require(kept == Int(bitcast[DType.int32](mask[len(mask) - 1])), name + ": the count")
        _require(kept > 0, name + ": the fixture keeps boxes")
        if mo == 40:
            # 40 of 70 overlapping boxes per line: the suppression must drop some (the fixture tests it)
            _require(kept < len(fl) // 3, name + ": the suppression dropped no box")
        words.extend(mask^)
        words.extend(fl^)
    print("ONNX_OPS_5 nms digest", _digest(words))
    return words^


# ---------------------------------------------------------------- ScatterND gradients
def _scatter_grads[E: Exec](mut ex: E, kind: Int) raises -> List[Float32]:
    """data (4, 2), indices rows [1, 1, 2] (row 1 twice), updates (3, 2); loss sum(w * y): the forward words, then
    d data and d updates."""
    var tape = Tape()
    var data: List[Float32] = [1, 2, 3, 4, 5, 6, 7, 8]
    var upd: List[Float32] = [10, 20, 30, 40, 50, 60]
    var w: List[Float32] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    var rows: List[Float32] = [1, 1, 2]
    var d = tape.tensor(ex, data, 4, 2, True)
    var i = tape.tensor(ex, rows, 3, 1, False)
    var u = tape.tensor(ex, upd, 3, 2, True)
    var y = nn_scatter_nd(tape, ex, d, i, u, kind)
    var out = tape.values(ex, y)
    var ym = rn_as_shape(tape, ex, y, ShapeN.matrix(4, 2))
    var wt = tape.tensor(ex, w, 4, 2, False)
    var loss = tape.sum(ex, tape.multiply(ex, ym, wt), AXIS_ALL)
    tape.backward_scalar_with_rules(ex, loss, ImportRules())
    out.extend(tape.gradients(ex, d))
    out.extend(tape.gradients(ex, u))
    tape.release(ex)
    return out^


def run_scatter_grads[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    # none: row 1 takes the second update (30, 40), row 2 the third; d data is w on rows 0 and 3, 0 on rows 1 and
    # 2; d updates: row 0 was overwritten (0), rows 1 and 2 take w of rows 1 and 2
    var got = _scatter_grads(ex, SCT_ND_NONE)
    _same_words("none", got, [1, 2, 30, 40, 50, 60, 7, 8,
                              0.5, 1.5, 0, 0, 0, 0, 6.5, 7.5,
                              0, 0, 2.5, 3.5, 4.5, 5.5])
    words.extend(got^)
    # add: row 1 = 3 + 10 + 30, 4 + 20 + 40; row 2 = 5 + 50, 6 + 60; d data = w; d updates = w of their rows
    got = _scatter_grads(ex, SCT_ND_ADD)
    _same_words("add", got, [1, 2, 43, 64, 55, 66, 7, 8,
                             0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
                             2.5, 3.5, 2.5, 3.5, 4.5, 5.5])
    words.extend(got^)
    print("ONNX_OPS_5 scatter_grad digest", _digest(words))
    return words^


# ---------------------------------------------------------------- Bernoulli
def _draw[E: Exec](mut ex: E, p: List[Float32], seed: UInt64, counter: Int) raises -> List[Float32]:
    var tape = Tape()
    var t = tape.tensor(ex, p, 1, len(p), False)
    var y = spf_bernoulli(tape, ex, t, seed, counter)
    var got = tape.values(ex, y)
    tape.release(ex)
    return got^


def run_bernoulli[E: Exec](mut ex: E) raises -> List[Float32]:
    var p = List[Float32]()
    for _ in range(1024):  # small-loop(fixture)
        p.append(Float32(0.5))
    p[0] = 0
    p[1] = 1
    var a = _draw(ex, p, UInt64(7), 0)
    var b = _draw(ex, p, UInt64(7), 0)
    var c = _draw(ex, p, UInt64(7), 1)
    _same_words("the same seed and counter", a, b)
    _require(a[0] == 0 and a[1] == 1, "p = 0 draws 0 and p = 1 draws 1")
    var ones = 0
    var differ = 0
    for k in range(len(a)):  # small-loop(fixture)
        _require(a[k] == 0 or a[k] == 1, "draw " + String(k) + " is " + String(a[k]))
        if a[k] == 1:
            ones += 1
        if a[k] != c[k]:
            differ += 1
    _require(ones >= 410 and ones <= 615, "1024 draws near p = 0.5 hold " + String(ones) + " ones")
    _require(differ > 0, "another counter gives other draws")
    print("ONNX_OPS_5 bernoulli digest", _digest(a))
    a.extend(c^)
    return a^


# ---------------------------------------------------------------- tests
comptime _UNITS = 3


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    var t0 = perf_counter_ns()
    var words: List[Float32]
    if unit == 0:
        words = run_nms_forms(ex)
    elif unit == 1:
        words = run_scatter_grads(ex)
    else:
        words = run_bernoulli(ex)
    print("ONNX_OPS_5 unit", unit, "seconds", Float64(perf_counter_ns() - t0) * 1.0e-9)
    return words^


def test_onnx_ops_5() raises:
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
            print("FAIL ONNX_OPS_5 unit", unit, error)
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
    print("PASS ONNX_OPS_5 units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
