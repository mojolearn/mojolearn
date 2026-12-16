# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""token_cross_entropy's ignore_index (lane p090n-bytelm2, 2026-12-01): the masked form of the fused LM head
(autograd/lm_head_ignore.mojo), after the head's forward, on hand-written row statistics.

Case 1, four rows, codes [-100, 3, -100, 1], row losses [7.0, 0.5, 9.0, 1.25], denominators [2.0, 3.0, 4.0, 5.0]:
the ignored rows' losses become +0.0 and their denominators +inf; kept = 2; the loss is (0.5 + 1.25) / 2 = 0.875
(exact); the VJP factor for upstream 3.0 is 3.0 * (4 / 2) = 6.0 (exact).
Case 2, 600 rows (three leaves of 256 rows, so the tree runs): every row's loss 1.0, every third code ignored
(rows 0, 3, ...): kept = 400, the loss exactly 1.0.
Columns: the CPU column runs the host form; the device column runs the device form AND the host form and requires
the same words. Fault arms: coverage-autograd-lm_ignore_mean_cpu / _gpu (the mean over one token more)."""
from std.math import inf
from std.memory import bitcast
from std.testing import TestSuite
from autograd.lm_head_ignore import (
    lmi_scratch_floats, lm_head_ignore_forward_host, lm_head_ignore_factor_host,
    lm_head_ignore_forward_device, lm_head_ignore_factor_device,
)
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD


def _fail(message: String) raises:
    print("FAIL LM_HEAD_IGNORE", message)
    raise Error(message)


def _bits(v: Float32) -> UInt32:
    return bitcast[DType.uint32](v)


def _p(values: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


struct _Case(Movable):
    var codes: List[Float32]
    var row_loss: List[Float32]
    var denom: List[Float32]

    def __init__(out self, which: Int):
        if which == 1:
            self.codes = [-100.0, 3.0, -100.0, 1.0]
            self.row_loss = [7.0, 0.5, 9.0, 1.25]
            self.denom = [2.0, 3.0, 4.0, 5.0]
        else:
            self.codes = List[Float32](length=600, fill=Float32(2.0))
            self.row_loss = List[Float32](length=600, fill=Float32(1.0))
            self.denom = List[Float32](length=600, fill=Float32(3.0))
            for r in range(0, 600, 3):  # small-loop(the check's 200 ignored rows)
                self.codes[r] = Float32(-100.0)


def _host(which: Int) raises -> List[Float32]:
    """[loss, kept, factor, row_loss..., denom...] by the host form."""
    var c = _Case(which)
    var rows = len(c.codes)
    var loss = List[Float32](length=1, fill=Float32(-1))
    var scratch = List[Float32](length=lmi_scratch_floats(rows), fill=Float32(-1))
    var up: List[Float32] = [3.0]
    lm_head_ignore_forward_host(_p(c.codes), _p(c.denom), _p(c.row_loss), _p(loss), _p(scratch), rows,
                                Float32(-100.0))
    lm_head_ignore_factor_host(_p(scratch) + 1, _p(scratch), _p(up), rows)
    var out: List[Float32] = [loss[0], scratch[0], scratch[1]]
    for r in range(rows):  # small-loop(the check's rows)
        out.append(c.row_loss[r])
    for r in range(rows):  # small-loop(the check's rows)
        out.append(c.denom[r])
    _ = up^
    return out^


def _device(which: Int) raises -> List[Float32]:
    """The same words by the device form. Lane native-fix (2026-12-08): the body sits under `comptime if not
    CPU_COLUMN_BUILD` (as xneighbors_member_fold's `_device_case`): a non-generic def is compiled even when its only
    call is in a comptime-false arm, and the device launches failed the CPU column's build with "target 'unknown' is
    not supported by this build". The CPU column never calls it (test_lm_head_ignore_columns)."""
    var words = List[Float32]()
    comptime if not CPU_COLUMN_BUILD:
        var c = _Case(which)
        var rows = len(c.codes)
        var ex = DeviceExec()
        var dc = ex.alloc(rows)
        var dr = ex.alloc(rows)
        var dd = ex.alloc(rows)
        var dl = ex.alloc(1)
        var ds = ex.alloc(lmi_scratch_floats(rows))
        var du = ex.alloc(1)
        var up: List[Float32] = [3.0]
        ex.upload(dc, _p(c.codes), rows)
        ex.upload(dr, _p(c.row_loss), rows)
        ex.upload(dd, _p(c.denom), rows)
        ex.upload(du, _p(up), 1)
        lm_head_ignore_forward_device(ex, dc, dd, dr, dl, ds, rows, Float32(-100.0))
        lm_head_ignore_factor_device(ex, ds + 1, ds, du, rows)
        ex.sync()
        var head = List[Float32](length=2, fill=Float32(-1))
        var loss = List[Float32](length=1, fill=Float32(-1))
        ex.download(_p(loss), dl, 1)
        ex.download(_p(head), ds, 2)
        ex.download(_p(c.row_loss), dr, rows)
        ex.download(_p(c.denom), dd, rows)
        ex.sync()
        words.append(loss[0])
        words.append(head[0])
        words.append(head[1])
        for r in range(rows):  # small-loop(the check's rows)
            words.append(c.row_loss[r])
        for r in range(rows):  # small-loop(the check's rows)
            words.append(c.denom[r])
        _ = up^
        _ = head^
        _ = loss^
    else:
        _ = which
        raise Error("lm_head_ignore: the device form is not built for the CPU column")
    return words^


def _expect(got: List[Float32], which: Int, what: String) raises:
    var rows = (len(got) - 3) // 2
    var loss = Float32(0.875) if which == 1 else Float32(1.0)
    var kept = Float32(2.0) if which == 1 else Float32(400.0)
    var factor = Float32(6.0) if which == 1 else Float32(4.5)  # 3 * (600 / 400)
    if _bits(got[0]) != _bits(loss):
        _fail(what + ": loss " + String(got[0]) + ", want " + String(loss))
    if _bits(got[1]) != _bits(kept):
        _fail(what + ": kept " + String(got[1]) + ", want " + String(kept))
    if _bits(got[2]) != _bits(factor):
        _fail(what + ": factor " + String(got[2]) + ", want " + String(factor))
    for r in range(rows):  # small-loop(the check's rows)
        var ignored = (which == 1 and r % 2 == 0) or (which == 2 and r % 3 == 0)
        if ignored and (_bits(got[3 + r]) != _bits(Float32(0.0)) or got[3 + rows + r] != inf[DType.float32]()):
            _fail(what + ": ignored row " + String(r) + " kept its loss or denominator")


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    for i in range(len(a)):  # small-loop(the check's words)
        if _bits(a[i]) != _bits(b[i]):
            _fail(what + ": word " + String(i) + " differs between the device and the host")


def test_lm_head_ignore_columns() raises:
    for which in range(1, 3):  # small-loop(the two cases)
        var host = _host(which)
        _expect(host, which, "the host, case " + String(which))
        comptime if not CPU_COLUMN_BUILD:
            var dev = _device(which)
            _expect(dev, which, "the device, case " + String(which))
            _same(dev, host, "case " + String(which))
    print("PASS LM_HEAD_IGNORE", 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
