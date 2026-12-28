# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence optimizers and layer norm against their pinned reference fixtures (lane oracle-G2, 2026-12-04).

Ten public names, one file each under checks/oracle_fixtures/sequence/ (written once, offline, by
tools/oracle/gen_sequence.py from torch; each file names its reference and version): `RMSprop`, `Adagrad`, `Lion`,
`Adamax`, `NAdam`, `Adafactor`, `LAMB`, `layer_norm_forward`, `layer_norm_backward`, `LayerNorm`.

The optimizers run through the CPU binding's sequence optimizer entry (sequence/opt_entry_host.mojo
`seq_opt_host_operation`: SO_INIT once, then SO_STEP / SO_LAMB_STEP / SO_ADAFACTOR_STEP per step) with the words
bindings/sequence_optimizer_native_door.mojo `seq_construct` / `seq_step` build: the state words, the per-tensor
addresses, the stored option floats in the door's order, the state slots (Adagrad's accumulator filled with its
initial value) and the carried scalars (1.0). Layer norm runs sequence/layer_ops_impl.mojo `layer_norm_impl` on a
`HostExec` (the host column's sequence op). The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_sequence.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from sequence.exec import HostExec
from sequence.layer_ops_impl import layer_norm_impl
from sequence.opt_entry_abi import SO_INIT, SO_STEP, SO_LAMB_STEP, SO_ADAFACTOR_STEP
from sequence.opt_entry_host import seq_opt_host_operation
from sequence.opt_public import N_WORDS

#: One file per public name of the family.
comptime SEQUENCE_ORACLE_FILES = 10
#: Adafactor's eps1 when the caller passes None (the door's float32 epsilon).
comptime _F32_EPS: Float64 = 1.1920928955078125e-7


def _ints(values: List[Float32]) -> List[Int]:
    var out = List[Int](length=len(values), fill=0)
    for i in range(len(values)):  # driver-loop: over one slot's integer words (a conversion copy)
        out[i] = Int(values[i])
    return out^


def _window(values: List[Float32], start: Int, count: Int) -> List[Float32]:
    """values[start : start + count] (one step's gradients)."""
    var out = List[Float32](length=max(count, 1), fill=Float32(0))
    for i in range(count):  # driver-loop: over one step's fixture words (a copy)
        out[i] = values[start + i]
    return out^


struct _Tensors(Movable):
    """The caller's parameter tensors (one buffer each) and a step's gradient tensors."""
    var p: List[List[Float32]]
    var sizes: List[Int]

    def __init__(out self, flat: List[Float32], var sizes: List[Int]):
        self.p = List[List[Float32]]()
        var at = 0
        for k in range(len(sizes)):  # driver-loop: over parameter tensors
            var t = List[Float32](length=max(sizes[k], 1), fill=Float32(0))
            for e in range(sizes[k]):  # driver-loop: over one tensor's fixture words (a copy)
                t[e] = flat[at + e]
            at += sizes[k]
            self.p.append(t^)
        self.sizes = sizes^

    def flat(self) -> List[Float64]:
        var n = 0
        for k in range(len(self.sizes)):  # driver-loop: over tensors
            n += self.sizes[k]
        var out = List[Float64](length=n, fill=0.0)
        var at = 0
        for k in range(len(self.sizes)):  # driver-loop: over tensors (a widening copy)
            for e in range(self.sizes[k]):  # driver-loop: over one tensor's cells
                out[at + e] = Float64(self.p[k][e])
            at += self.sizes[k]
        return out^


def _init(mut words: List[Int64], mode: Int, sizes: List[Int], var extra: List[Int]) raises:
    var p: List[Int] = [Int(words.unsafe_ptr()), mode, len(sizes)]
    p.extend(sizes.copy())
    p.extend(extra^)
    _ = seq_opt_host_operation(SO_INIT, List[Int](), p, List[Float64]())


def _step_words(words: List[Int64], handles: List[Int64], sizes: List[Int]) -> List[Int]:
    """[words, handles, J, dev 0, a host gradient kind per tensor, sizes]: seq_step's p before the mode's words."""
    var p: List[Int] = [Int(words.unsafe_ptr()), Int(handles.unsafe_ptr()), len(sizes), 0]
    for _ in range(len(sizes)):  # driver-loop: over tensors (gradient kinds)
        p.append(0)
    p.extend(sizes.copy())
    return p^


def _opt(c: OracleCase) raises -> List[List[Float64]]:
    """RMSprop, Adagrad, Lion, Adamax, NAdam: seq_construct's words, then STEPS element-wise steps."""
    var kind = c.word("KIND", 0)
    var sizes = _ints(c.ins[0].words)
    var params = _Tensors(c.ins[1].words, sizes.copy())
    var grads = c.ins[2].words.copy()
    var n = len(c.ins[1].words)
    var steps = c.word("STEPS", 1)
    # the door's stored floats: fp = [f1, f2, eps, weight_decay, f7, initial accumulator]
    var fp = List[Float64](length=6, fill=0.0)
    var flags = 0
    fp[3] = c.real("WD", 0.0)
    if kind == 0:
        fp[1] = c.real("ALPHA", 0.99)
        fp[2] = c.real("EPS", 1e-8)
        fp[4] = c.real("MOMENTUM", 0.0)
        flags = c.word("CENTERED", 0)
    elif kind == 1:
        fp[0] = c.real("LR_DECAY", 0.0)
        fp[2] = c.real("EPS", 1e-10)
        fp[5] = c.real("INIT_ACC", 0.0)
    else:
        fp[0] = c.real("BETA1", 0.9)
        fp[1] = c.real("BETA2", 0.999)
        if kind != 2:
            fp[2] = c.real("EPS", 1e-8)
        if kind == 4:
            fp[4] = c.real("MOMENTUM_DECAY", 4e-3)
            flags = c.word("DECOUPLED", 0)
    var opt_kind = 3 if kind == 0 else (4 if kind == 1 else kind + 5)
    var words = List[Int64](length=N_WORDS, fill=Int64(0))
    var handles = List[Int64](length=1, fill=Int64(-1))
    _init(words, 0, sizes, List[Int]())
    var s1 = List[Float32](length=n, fill=Float32(0))
    var s2 = List[Float32](length=n, fill=Float32(fp[5]) if kind == 1 else Float32(0))
    var s3 = List[Float32](length=n, fill=Float32(0))
    var sc = List[Float32](length=3, fill=Float32(1.0))
    for s in range(steps):  # driver-loop: over optimizer steps (each depends on the last)
        var g = _Tensors(_window(grads, s * n, n), sizes.copy())
        var a = List[Int]()
        for k in range(len(sizes)):  # driver-loop: over parameter tensors
            a.append(Int(params.p[k].unsafe_ptr()))
        for k in range(len(sizes)):  # driver-loop: over gradient tensors
            a.append(Int(g.p[k].unsafe_ptr()))
        a.append(Int(s1.unsafe_ptr()))
        a.append(Int(s2.unsafe_ptr()))
        a.append(Int(s3.unsafe_ptr()))
        a.append(Int(sc.unsafe_ptr()))
        var p = _step_words(words, handles, sizes)
        p.append(opt_kind)
        p.append(flags)
        var f: List[Float64] = [c.real("LR", 1e-2)]
        f.extend(fp.copy())
        _ = seq_opt_host_operation(SO_STEP, a, p, f)
        _ = len(g.p)
    _ = len(words)
    _ = len(handles)
    _ = len(sc)
    var res = List[List[Float64]]()
    res.append(params.flat())
    res.append(widen(s1))
    res.append(widen(s2))
    res.append(widen(s3))
    return res^


def _lamb(c: OracleCase) raises -> List[List[Float64]]:
    var sizes = _ints(c.ins[0].words)
    var params = _Tensors(c.ins[1].words, sizes.copy())
    var grads = c.ins[2].words.copy()
    var n = len(c.ins[1].words)
    var max_norm = c.real("MAX_NORM", 1.0)
    var has_max = max_norm >= 0.0
    var words = List[Int64](length=N_WORDS, fill=Int64(0))
    var handles = List[Int64](length=1, fill=Int64(-1))
    _init(words, 1, sizes, [c.word("TRUST_CLIP", 0), c.word("ALWAYS_ADAPT", 0), c.word("GRAD_AVERAGING", 1),
                            c.word("BIAS_CORRECTION", 1), 1 if has_max else 0])
    var m = List[Float32](length=n, fill=Float32(0))
    var v = List[Float32](length=n, fill=Float32(0))
    var sc = List[Float32](length=2, fill=Float32(1.0))
    for s in range(c.word("STEPS", 1)):  # driver-loop: over optimizer steps (each depends on the last)
        var g = _Tensors(_window(grads, s * n, n), sizes.copy())
        var a = List[Int]()
        for k in range(len(sizes)):  # driver-loop: over parameter tensors
            a.append(Int(params.p[k].unsafe_ptr()))
        for k in range(len(sizes)):  # driver-loop: over gradient tensors
            a.append(Int(g.p[k].unsafe_ptr()))
        a.append(Int(m.unsafe_ptr()))
        a.append(Int(v.unsafe_ptr()))
        a.append(Int(sc.unsafe_ptr()))
        var f: List[Float64] = [c.real("LR", 1e-3), c.real("BETA1", 0.9), c.real("BETA2", 0.999),
                                c.real("EPS", 1e-6), c.real("WD", 0.01), max_norm if has_max else 1.0]
        _ = seq_opt_host_operation(SO_LAMB_STEP, a, _step_words(words, handles, sizes), f)
        _ = len(g.p)
    _ = len(words)
    _ = len(handles)
    _ = len(sc)
    var res = List[List[Float64]]()
    res.append(params.flat())
    res.append(widen(m))
    res.append(widen(v))
    return res^


def _adafactor(c: OracleCase) raises -> List[List[Float64]]:
    var shape = _ints(c.ins[0].words)
    var J = len(shape) // 2
    var sizes = List[Int]()
    var rows = List[Int]()
    var cols = List[Int]()
    for k in range(J):  # driver-loop: over parameter tensors (their shapes)
        rows.append(shape[2 * k])
        cols.append(shape[2 * k + 1])
        sizes.append(shape[2 * k] * shape[2 * k + 1] if shape[2 * k + 1] > 0 else shape[2 * k])
    var params = _Tensors(c.ins[1].words, sizes.copy())
    var grads = c.ins[2].words.copy()
    var n = len(c.ins[1].words)
    var words = List[Int64](length=N_WORDS, fill=Int64(0))
    var handles = List[Int64](length=max(J, 1), fill=Int64(-1))
    _init(words, 2, sizes, [c.word("MAXIMIZE", 0)])
    var first = List[List[Float32]]()
    var second = List[List[Float32]]()
    for k in range(J):  # driver-loop: over parameter tensors (their second-moment state)
        first.append(List[Float32](length=rows[k] if cols[k] > 0 else sizes[k], fill=Float32(0)))
        second.append(List[Float32](length=max(cols[k], 1), fill=Float32(0)))
    var eps1 = c.real("EPS1", -1.0)
    var f: List[Float64] = [c.real("LR", 1e-2), c.real("BETA2_DECAY", -0.8), eps1 if eps1 >= 0.0 else _F32_EPS,
                            c.real("EPS2", 1e-3), c.real("D", 1.0), c.real("WD", 0.0)]
    for s in range(c.word("STEPS", 1)):  # driver-loop: over optimizer steps (each depends on the last)
        var g = _Tensors(_window(grads, s * n, n), sizes.copy())
        var a = List[Int]()
        for k in range(J):  # driver-loop: over parameter tensors
            a.append(Int(params.p[k].unsafe_ptr()))
        for k in range(J):  # driver-loop: over gradient tensors
            a.append(Int(g.p[k].unsafe_ptr()))
        for k in range(J):  # driver-loop: over first state slots
            a.append(Int(first[k].unsafe_ptr()))
        for k in range(J):  # driver-loop: over second state slots (a vector's is its variance again)
            a.append(Int(second[k].unsafe_ptr()) if cols[k] > 0 else Int(first[k].unsafe_ptr()))
        var p = _step_words(words, handles, sizes)
        p.extend(rows.copy())
        p.extend(cols.copy())
        _ = seq_opt_host_operation(SO_ADAFACTOR_STEP, a, p, f.copy())
        _ = len(g.p)
    _ = len(words)
    _ = len(handles)
    _ = len(first)
    _ = len(second)
    var res = List[List[Float64]]()
    res.append(params.flat())
    return res^


def _layer_norm(c: OracleCase) raises -> List[List[Float64]]:
    var m = c.word("M", 1)
    var d = c.word("D", 1)
    var hw = c.word("HAS_W", 0)
    var hb = c.word("HAS_B", 0)
    var bwd = c.word("BWD", 0)
    var x = c.ins[0].words.copy()
    var w = c.ins[1].words.copy()
    var b = c.ins[2].words.copy()
    var dy = c.ins[3].words.copy()
    var y = List[Float32](length=m * d, fill=Float32(0))
    var dx = List[Float32](length=m * d, fill=Float32(0))
    var dw = List[Float32](length=d, fill=Float32(0))
    var db = List[Float32](length=d, fill=Float32(0))
    var addrs: List[Int] = [Int(x.unsafe_ptr()), Int(w.unsafe_ptr()) if hw != 0 else 0,
                            Int(b.unsafe_ptr()) if hb != 0 else 0, Int(y.unsafe_ptr()) if bwd == 0 else 0,
                            Int(dy.unsafe_ptr()) if bwd != 0 else 0, Int(dx.unsafe_ptr()) if bwd != 0 else 0,
                            Int(dw.unsafe_ptr()) if bwd != 0 else 0, Int(db.unsafe_ptr()) if bwd != 0 else 0]
    var ip: List[Int] = [m, d, hw, hb, bwd]
    var fp: List[Float64] = [c.real("EPS", 1e-5)]
    var ex = HostExec()
    _ = layer_norm_impl(ex, addrs, ip, fp)
    _ = len(x)
    _ = len(w)
    _ = len(b)
    _ = len(dy)
    var res = List[List[Float64]]()
    if bwd == 0:
        res.append(widen(y))
    else:
        res.append(widen(dx))
        res.append(widen(dw))
        res.append(widen(db))
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "SEQ_OP_OPT":
        return _opt(c)
    if c.op == "SEQ_OP_LAMB":
        return _lamb(c)
    if c.op == "SEQ_OP_ADAFACTOR":
        return _adafactor(c)
    if c.op == "SEQ_OP_LN":
        return _layer_norm(c)
    raise Error("unknown sequence operation " + c.op)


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


def _sequence_file(unit: Int) raises:
    var paths = oracle_index("sequence")
    var fx = oracle_read(paths[unit], "sequence")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_sequence_oracle() raises:
    var n = len(oracle_index("sequence"))
    require(n == SEQUENCE_ORACLE_FILES, "src/checks/oracle_fixtures/sequence/INDEX lists " + String(n)
            + " files, expected " + String(SEQUENCE_ORACLE_FILES) + " (one per public name)")
    check_cases("sequence oracle", n, _sequence_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
