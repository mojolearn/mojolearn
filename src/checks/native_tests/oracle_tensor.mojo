# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The tensor-op library against its pinned PyTorch fixtures (lane tensor-ops, 2026-12-04).

Every Session operation of autograd/tensor_ops.mojo has one file under checks/oracle_fixtures/tensor/ (written once,
offline, by tools/oracle/gen_tensor.py from torch; the file names the reference and its version). Each case names
the TYPED entry (`tns_*`, the function the Python door calls after its UNPACK) and its words; this check uploads the
case's inputs into a recording session, calls that typed entry directly (no Python), compares the forward outputs
and their shape, then runs the backward of sum(out * seed) (seed[i] = ((7 i) mod 11 - 5) / 4) and compares the
gradient of every input the case marks GRAD with torch.autograd's. A refusal case must raise the stated text.

Columns: the CPU column runs every case on HostExec. The device column runs every case on DeviceExec AND on
HostExec and requires the same words for every output and gradient (the identity contract of the operations
the entries record), then compares the device words with the fixture.

Serial by nature: each case opens sessions through the process-wide session table (autograd/ops_api.mojo
`_OPS_SESSIONS`, unlocked lists), as test_nn_qkv says; the files are run one after the other.

    pixi run mojo run -I . checks/native_tests/oracle_tensor.mojo
"""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.ops_api import OpsSession, ops_session, ops_session_open, ops_session_close, OPS_HOST, OPS_DEVICE
from autograd.rankn import ShapeN
from autograd.tensor_ops import (
    tns_einsum, tns_stack, tns_slice, tns_index_select, tns_roll, tns_tile, tns_repeat_interleave, tns_tri,
    tns_masked_fill, tns_clamp, tns_logical_xor, tns_one_hot, tns_min, tns_argmin, tns_var, tns_sort,
    tns_cumulative, tns_scatter, tns_neg, tns_square, tns_rsqrt, tns_outer, tns_arange, tns_eye,
    TNS_CUMPROD, TNS_CUMMAX, TNS_CUMMIN,
)
from core.cast_in import CastIn, CAST_KIND_SIGNED
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.ops_higher_common import tensor, total, gradient, values
from autograd.rankn_api import rn_dims
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, check_cases_serial, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from autograd.ops_api import OPS_MUL

#: One file per Session operation of the library (sort and argsort, tril and triu, var and std each two).
comptime TENSOR_ORACLE_FILES = 29


struct _Words(Movable):
    """A case's words read in order: per input its rank and dims, the flags, the call's integers and floats."""
    var ranks: List[Int]
    var dims: List[List[Int]]
    var ids: List[Bool]
    var grad: List[Bool]
    var a: List[Int]
    var ax: List[Int]
    var sh: List[Int]
    var eq: String
    var f: List[Float64]
    var od: List[Int]
    var nout: Int
    var oids: List[Bool]

    def __init__(out self, c: OracleCase) raises:
        self.ranks = List[Int]()
        self.dims = List[List[Int]]()
        self.ids = List[Bool]()
        self.grad = List[Bool]()
        self.a = List[Int]()
        self.ax = List[Int]()
        self.sh = List[Int]()
        self.eq = String("")
        self.f = c.float_values.copy()
        self.od = List[Int]()
        self.nout = 1
        self.oids = List[Bool](length=4, fill=False)
        var pending = 0
        for k in range(len(c.word_names)):  # small-loop(a case's named words)
            var n = c.word_names[k]
            var v = c.word_values[k]
            if n == "R":
                self.ranks.append(v)
                self.dims.append(List[Int]())
                self.ids.append(False)
                self.grad.append(False)
                pending = v
            elif n == "D":
                require(pending > 0, c.label() + ": a dim before its rank")
                self.dims[len(self.dims) - 1].append(v)
                pending -= 1
            elif n == "IDS":
                self.ids[v] = True
            elif n == "GRAD":
                self.grad[v] = True
            elif n == "A":
                self.a.append(v)
            elif n == "AX":
                self.ax.append(v)
            elif n == "SH":
                self.sh.append(v)
            elif n == "EQ":
                self.eq += chr(v)
            elif n == "OD":
                self.od.append(v)
            elif n == "NOUT":
                self.nout = v
            elif n == "OIDS":
                self.oids[v] = True
            else:
                raise Error(c.label() + ": unknown word " + n)


def _count(d: List[Int]) -> Int:
    var n = 1
    for k in range(len(d)):  # small-loop(at most 8 axes)
        n *= d[k]
    return n


def _upload[E: Exec & Movable & Deinitable](mut s: OpsSession[E], c: OracleCase, w: _Words, k: Int) raises -> Int:
    """Input slot k: an ids tensor of int32 words, or float32 values (trainable when GRAD)."""
    var d = w.dims[k].copy()
    if w.ids[k]:
        var words = List[Int32](length=c.ins[k].count, fill=0)
        for i in range(c.ins[k].count):  # driver-loop: over one fixture input's words (test data preparation)
            words[i] = Int32(c.ins[k].words[i])
        var cols = d[len(d) - 1]
        var src = CastIn(Int(words.unsafe_ptr()), CAST_KIND_SIGNED, 4, len(words) // cols, cols, cols * 4, 4)
        var h = s.upload_ids(src, ShapeN.of(d))
        _ = len(words)  # keep-alive past the upload
        return h
    return tensor(s, c.ins[k].words, d, w.grad[k])


def _call[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], op: String, w: _Words, hs: List[Int],
) raises -> List[Int]:
    """The case's typed entry; its forward outputs."""
    var out = List[Int]()
    if op == "TNS_EINSUM":
        out.append(tns_einsum(s, w.eq, hs))
    elif op == "TNS_STACK":
        out.append(tns_stack(s, hs, w.a[0]))
    elif op == "TNS_SLICE":
        out.append(tns_slice(s, hs[0], w.a[0], w.a[1], w.a[2], w.a[3]))
    elif op == "TNS_INDEX_SELECT":
        out.append(tns_index_select(s, hs[0], w.a[0], hs[1]))
    elif op == "TNS_ROLL":
        out.append(tns_roll(s, hs[0], w.sh, w.ax))
    elif op == "TNS_TILE":
        out.append(tns_tile(s, hs[0], w.a))
    elif op == "TNS_REPEAT_INTERLEAVE":
        out.append(tns_repeat_interleave(s, hs[0], w.a[0], w.a[1]))
    elif op == "TNS_TRIL" or op == "TNS_TRIU":
        out.append(tns_tri(s, hs[0], w.a[0], op == "TNS_TRIU"))
    elif op == "TNS_MASKED_FILL":
        out.append(tns_masked_fill(s, hs[0], hs[1], w.f[0]))
    elif op == "TNS_CLAMP":
        out.append(tns_clamp(s, hs[0], hs[1], hs[2]))
    elif op == "TNS_LOGICAL_XOR":
        out.append(tns_logical_xor(s, hs[0], hs[1]))
    elif op == "TNS_ONE_HOT":
        out.append(tns_one_hot(s, hs[0], w.a[0]))
    elif op == "TNS_MIN":
        out.append(tns_min(s, hs[0], w.ax, w.a[0]))
    elif op == "TNS_ARGMIN":
        out.append(tns_argmin(s, hs[0], w.a[0], w.a[1] == 1, False))
    elif op == "TNS_VAR" or op == "TNS_STD":
        out.append(tns_var(s, hs[0], w.ax, w.a[0], w.a[1], op == "TNS_STD"))
    elif op == "TNS_SORT" or op == "TNS_ARGSORT":
        var r = tns_sort(s, hs[0], w.a[0], w.a[1] == 1)
        if op == "TNS_SORT":
            out.append(r[0])
        out.append(r[1])
    elif op == "TNS_CUMPROD" or op == "TNS_CUMMAX" or op == "TNS_CUMMIN":
        var kind = TNS_CUMPROD if op == "TNS_CUMPROD" else (TNS_CUMMAX if op == "TNS_CUMMAX" else TNS_CUMMIN)
        out.append(tns_cumulative(s, hs[0], w.a[0], kind, w.a[1] == 1))
    elif op == "TNS_SCATTER":
        out.append(tns_scatter(s, hs[0], w.a[0], hs[1], hs[2], w.a[1]))
    elif op == "TNS_NEG":
        out.append(tns_neg(s, hs[0]))
    elif op == "TNS_SQUARE":
        out.append(tns_square(s, hs[0]))
    elif op == "TNS_RSQRT":
        out.append(tns_rsqrt(s, hs[0]))
    elif op == "TNS_OUTER":
        out.append(tns_outer(s, hs[0], hs[1]))
    elif op == "TNS_ARANGE":
        out.append(tns_arange(s, w.f[0], w.f[1], w.f[2]))
    elif op == "TNS_EYE":
        out.append(tns_eye(s, w.a[0], w.a[1]))
    else:
        raise Error("unknown tensor operation " + op)
    return out^


def _read[E: Exec & Movable & Deinitable](mut s: OpsSession[E], h: Int, as_ids: Bool) raises -> List[Float64]:
    """Session.numpy(h) widened to float64 (an ids tensor's int32 words read as integers)."""
    var raw = values(s, h, rn_dims(s.shape_nd(h)))
    var out = List[Float64](length=len(raw), fill=0)
    for i in range(len(raw)):  # driver-loop: over one result's words (test read-back)
        if as_ids:
            out[i] = Float64(Int(bitcast[DType.int32](raw[i])))
        else:
            out[i] = Float64(raw[i])
    return out^


def _run[E: Exec & Movable & Deinitable, KIND: Int](var ex: E, c: OracleCase) raises -> List[List[Float64]]:
    """One case on a fresh recording session over `ex`: the forward outputs, then the gradients (in GRAD order),
    each widened; a refusal is checked against the case and gives an empty list."""
    var w = _Words(c)
    var rid = ops_session_open[E, KIND](ex^, True)
    var got = List[List[Float64]]()
    try:
        var s = ops_session[E, KIND](rid)
        var hs = List[Int]()
        for k in range(len(w.ranks)):  # driver-loop: over the case's inputs
            hs.append(_upload(s[], c, w, k))
        var outs = List[Int]()
        try:
            outs = _call(s[], c.op, w, hs)
        except e:
            oracle_refused(c, String(e))
            ops_session_close[E, KIND](rid)
            return got^
        oracle_answered(c)
        require(len(outs) == w.nout, c.label() + ": " + String(len(outs)) + " outputs, expected " + String(w.nout))
        require(s[].shape_nd(outs[0]).same(ShapeN.of(w.od)), c.label() + ": the first output's shape differs")
        for k in range(len(outs)):  # driver-loop: over the case's outputs
            got.append(_read(s[], outs[k], w.oids[k]))
        var any_grad = False
        for k in range(len(w.grad)):  # driver-loop: over the case's inputs
            if w.grad[k]:
                any_grad = True
        if any_grad:
            var n = _count(w.od)
            var seed = List[Float32](length=n, fill=0)
            for i in range(n):  # driver-loop: over the seed's words (test data preparation)
                seed[i] = Float32(Float64(((7 * i) % 11) - 5) / 4.0)
            var seed_dims = w.od.copy()
            if len(seed_dims) == 0:  # (a 0-dim answer, einsum's number: its one seed)
                seed_dims = [1, 1]
            var hseed = tensor(s[], seed, seed_dims)
            var hsl: List[Int] = [outs[0], hseed]
            var loss = total(s[], s[].op(OPS_MUL, hsl, List[Int](), List[Float32]()))
            s[].backward(loss, False)
            for k in range(len(w.grad)):  # driver-loop: over the case's inputs
                if w.grad[k]:
                    var g = gradient(s[], hs[k], w.dims[k])
                    var wide = List[Float64](length=len(g), fill=0)
                    for i in range(len(g)):  # driver-loop: over one gradient's words (test read-back)
                        wide[i] = Float64(g[i])
                    got.append(wide^)
        ops_session_close[E, KIND](rid)
    except e:
        ops_session_close[E, KIND](rid)
        raise e
    return got^


def _compare(c: OracleCase, got: List[List[Float64]]) raises:
    if c.refuse.byte_length() > 0:
        return
    require(len(got) == len(c.outs), c.label() + ": " + String(len(got)) + " slots, the fixture has "
            + String(len(c.outs)))
    for k in range(len(got)):  # driver-loop: over the case's output slots
        oracle_check_out(c, k, got[k])


def _same(a: List[List[Float64]], b: List[List[Float64]], what: String) raises:
    require(len(a) == len(b), what + ": slot count")
    for k in range(len(a)):  # driver-loop: over the slots
        require(len(a[k]) == len(b[k]), what + ": extent")
        for i in range(len(a[k])):  # driver-loop: over one slot's words (an identity comparison)
            require(bitcast[DType.uint64](a[k][i]) == bitcast[DType.uint64](b[k][i]),
                    what + ": slot " + String(k) + " differs at " + String(i))


def _tensor_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("tensor")
    var fx = oracle_read(paths[unit], "tensor")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            comptime if CPU_COLUMN_BUILD:
                _compare(fx.cases[k], _run[HostExec, OPS_HOST](HostExec(), fx.cases[k]))
            else:
                var dev = _run[DeviceExec, OPS_DEVICE](DeviceExec(), fx.cases[k])
                var host = _run[HostExec, OPS_HOST](HostExec(), fx.cases[k])
                _same(dev, host, fx.cases[k].label() + ": device and host")
                _compare(fx.cases[k], dev)
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_tensor_oracle() raises:
    var n = len(oracle_index("tensor"))
    require(n == TENSOR_ORACLE_FILES, "src/checks/oracle_fixtures/tensor/INDEX lists " + String(n) + " files, expected "
            + String(TENSOR_ORACLE_FILES))
    check_cases_serial("tensor oracle", n, _tensor_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
