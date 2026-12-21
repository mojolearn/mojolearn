# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The training family against its pinned reference fixtures (lane oracle-G2, 2026-12-04).

Nineteen public names, one file each under checks/oracle_fixtures/training/ (written once, offline, by
tools/oracle/gen_training.py from torch; each file names its reference and version): the schedules `StepLR`,
`ExponentialLR`, `OneCycleLR`, `training.ConstantLR`, `WarmupLinearLR`, `WarmupCosineLR`; the optimizers `SGD`,
`Adam`, `AdamW`; `clip_grad_norm_`; `cross_entropy`; and the primitives `training.linear_forward` / `_backward`,
`rms_norm_forward` / `_backward`, `embedding_forward` / `_backward`, `accumulate_grads`, `chunked_lm_head_loss`.

Each case calls the RUN the CPU door hands its admitted words to:
- a schedule: the constructor's typed admission (training/optimizer_schedule_plan.mojo
  `optimizer_warmup_schedule` / `optimizer_decay_schedule` / `optimizer_cycle_schedule`, with the stored spec the
  door reads back, bindings/optimizer_public_door.mojo `_schedule_spec_read`), then `OptimizerScheduleEvaluation`'s
  `fill` (sequence/lr_table.mojo `lr_spec_fill` and the door's refusal wording);
- an optimizer: training/host/optimizer_public_host.mojo `public_step_host` (the CPU kernels' `step`), STEPS times
  over caller-owned tensors and host state arrays, as `opt.step(grads, max_norm)`;
- `clip_grad_norm_`: `public_clip_host`;
- `cross_entropy`: autograd/ce_classes_call.mojo `ce_classes_call` on the host executor (the one cross-entropy body
  the CPU column's entry runs, Session.cross_entropy's; lane w601a);
- the primitives: training/host/native_primitive_dispatch.mojo `host_primitive_operation` (the CPU provider table,
  operations 0, 1, 2, 3, 4, 5, 9, 11).
The fixture words are gen_training.py's (its docstring). The files are independent units across the host cores
(`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_training.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from sequence.lr_table import LrSpec
from training.optimizer_schedule_plan import (
    optimizer_warmup_schedule, optimizer_decay_schedule, optimizer_cycle_schedule, OptimizerScheduleEvaluation,
)
from training.optimizer_public_common import PublicStep, OptHyper
from training.host.optimizer_public_host import public_step_host, public_clip_host
from autograd.ce_classes_call import ce_classes_call
from sequence.exec import HostExec
from training.host.native_primitive_dispatch import host_primitive_operation

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: One file per public name of the family.
comptime TRAINING_ORACLE_FILES = 19


def _ints(values: List[Float32]) -> List[Int32]:
    """Integer words (ids, targets, sizes) stored as float32 in the fixture."""
    var out = List[Int32](length=len(values), fill=Int32(0))
    for i in range(len(values)):  # driver-loop: over one slot's integer words (a conversion copy)
        out[i] = Int32(Int(values[i]))
    return out^


def _zeros(n: Int) -> List[Float32]:
    return List[Float32](length=max(n, 1), fill=Float32(0))


# ------------------------------------------------------------------------------------------------- schedules

def _schedule(c: OracleCase) raises -> List[List[Float64]]:
    """The schedule's constructor admission, then its values at steps T0 .. T0 + items - 1."""
    var kind = c.word("KIND", 0)
    var spec: LrSpec
    if kind < 3:
        # the door: ConstantLR passes total None and min_lr 0.0 (`_warmup_unpack`)
        var total = c.word("TOTAL", -1)
        var has_total = kind != 0 and total >= 0
        var low = 0.0 if kind == 0 else c.real("LOW", 0.0)
        spec = optimizer_warmup_schedule(kind, c.real("PEAK", 0.0), low, c.word("WARMUP", 0), total, has_total)
    elif kind < 5:
        var label = String("StepLR: ") if kind == 3 else String("ExponentialLR: ")
        var step = 1 if kind == 4 else c.word("STEP_SIZE", 1)
        spec = optimizer_decay_schedule(kind, c.real("BASE", 0.0), step, c.real("GAMMA", 0.0), label)
    else:
        var anneal = String("linear") if c.word("LINEAR", 0) != 0 else String("cos")
        var built = optimizer_cycle_schedule(c.real("MAX_LR", 0.0), c.word("TOTAL", 0), c.real("PCT", 0.3), anneal,
                                             c.real("DIV", 25.0), c.real("FDIV", 1e4))
        # the stored settings the door reads back (`_schedule_spec_read`), three_phase among them
        spec = LrSpec(built.kind, built.a, c.word("THREE", 0), built.c, built.f0, built.f1, built.f2, built.f3)
    var n = c.items
    var dst = _zeros(n)
    var style = 0 if kind < 3 else (1 if kind < 5 else 2)
    OptimizerScheduleEvaluation(spec, c.word("T0", 1), n, style).fill(
        _F32P(unsafe_from_address=Int(dst.unsafe_ptr())))
    var out = List[List[Float64]]()
    out.append(widen(dst))
    return out^


# ------------------------------------------------------------------------------------------------- optimizers

def _step(c: OracleCase) raises -> List[List[Float64]]:
    """`opt.step(grads, max_norm)` STEPS times: params, the two states and the pre-clip norms."""
    var sizes = _ints(c.ins[0].words)
    var j = len(sizes)
    var flat0 = c.ins[1].words.copy()
    var grads = c.ins[2].words.copy()
    var n = len(flat0)
    var steps = c.word("STEPS", 1)
    # the caller's tensors: one buffer each (so the registry gathers and scatters them)
    var params = List[List[Float32]]()
    var at = 0
    for k in range(j):  # driver-loop: over parameter tensors
        var t = List[Float32](length=max(Int(sizes[k]), 1), fill=Float32(0))
        for e in range(Int(sizes[k])):  # driver-loop: over one tensor's fixture words (a copy)
            t[e] = flat0[at + e]
        at += Int(sizes[k])
        params.append(t^)
    var m = _zeros(n)
    var v = _zeros(n)
    var offsets = List[Int32](length=j + 1, fill=Int32(0))
    for k in range(j):  # driver-loop: over parameter tensors
        offsets[k + 1] = offsets[k] + sizes[k]
    var init = List[Int32](length=max(j, 1), fill=Int32(0))
    var norms = List[Float64](length=steps, fill=0.0)
    var hyper = OptHyper(c.word("KIND", 0), c.word("NESTEROV", 0), c.word("MAXIMIZE", 0) != 0, c.real("LR", 1e-3),
                         c.real("BETA1", 0.9), c.real("BETA2", 0.999), c.real("EPS", 1e-8), c.real("WD", 0.0),
                         c.real("MOMENTUM", 0.0), c.real("DAMPENING", 0.0), c.real("MAX_NORM", 0.0))
    for s in range(steps):  # driver-loop: over optimizer steps (each depends on the last)
        var g = List[List[Float32]]()
        var gat = s * n
        for k in range(j):  # driver-loop: over gradient tensors
            var t = List[Float32](length=max(Int(sizes[k]), 1), fill=Float32(0))
            for e in range(Int(sizes[k])):  # driver-loop: over one tensor's fixture words (a copy)
                t[e] = grads[gat + e]
            gat += Int(sizes[k])
            g.append(t^)
        var req = PublicStep()
        req.j = j
        req.t = s
        req.hyper = hyper
        req.n_total = n
        req.offsets = Int(offsets.unsafe_ptr())
        req.init = Int(init.unsafe_ptr())
        for k in range(j):  # driver-loop: over parameter tensors (their addresses)
            req.p_addr.append(Int(params[k].unsafe_ptr()))
            req.p_bytes.append(4 * Int(sizes[k]))
            req.g_addr.append(Int(g[k].unsafe_ptr()))
            req.g_bytes.append(4 * Int(sizes[k]))
        req.resident_wanted = 0
        req.pristine = s == 0
        req.m_addr = Int(m.unsafe_ptr())
        req.v_addr = Int(v.unsafe_ptr())
        var out = public_step_host(req)
        if out.clip_ran:
            norms[s] = Float64(out.total_norm)
        _ = len(g)
    _ = len(offsets)
    _ = len(init)
    var final = List[Float64](length=n, fill=0.0)
    at = 0
    for k in range(j):  # driver-loop: over parameter tensors (a widening copy)
        for e in range(Int(sizes[k])):  # driver-loop: over one tensor's cells
            final[at + e] = Float64(params[k][e])
        at += Int(sizes[k])
    var res = List[List[Float64]]()
    res.append(final^)
    res.append(widen(m))
    res.append(widen(v))
    res.append(norms^)
    return res^


def _clip(c: OracleCase) raises -> List[List[Float64]]:
    """`clip_grad_norm_(grads, max_norm)`: the total norm and the scaled gradients."""
    var sizes = _ints(c.ins[0].words)
    var flat = c.ins[1].words.copy()
    var tensors = List[List[Float32]]()
    var addrs = List[Int]()
    var nbytes = List[Int]()
    var at = 0
    for k in range(len(sizes)):  # driver-loop: over gradient tensors
        var t = List[Float32](length=max(Int(sizes[k]), 1), fill=Float32(0))
        for e in range(Int(sizes[k])):  # driver-loop: over one tensor's fixture words (a copy)
            t[e] = flat[at + e]
        at += Int(sizes[k])
        tensors.append(t^)
    for k in range(len(sizes)):  # driver-loop: over gradient tensors (their addresses)
        addrs.append(Int(tensors[k].unsafe_ptr()))
        nbytes.append(4 * Int(sizes[k]))
    var r = public_clip_host(addrs, nbytes, Float32(c.real("MAX_NORM", 1.0)))
    var scaled = List[Float64](length=at, fill=0.0)
    at = 0
    for k in range(len(sizes)):  # driver-loop: over gradient tensors (a widening copy)
        for e in range(Int(sizes[k])):  # driver-loop: over one tensor's cells
            scaled[at + e] = Float64(tensors[k][e])
        at += Int(sizes[k])
    var res = List[List[Float64]]()
    var total: List[Float64] = [Float64(r[0])]
    res.append(total^)
    res.append(scaled^)
    return res^


# ------------------------------------------------------------------------------------------------- the loss

def _ce(c: OracleCase) raises -> List[List[Float64]]:
    """`cross_entropy`: the reduced loss, the per-row losses ('none') and dlogits (return_grad)."""
    var n = c.word("N", 1)
    var vocab = c.word("V", 1)
    var reduction = c.word("REDUCTION", 2)
    var want = c.word("GRAD", 0)
    var logits = c.ins[0].words.copy()
    var targets = _ints(c.ins[1].words)
    var loss = _zeros(1)
    var rows = _zeros(n)
    var dl = _zeros(n * vocab if want != 0 else 1)
    # lane w601a: the endpoint's ONE BODY (autograd/ce_classes_call.mojo, what training/fn_entry_nn2b.mojo
    # _cross_entropy runs on the CPU column; was the primitive table's ce_loss_host_into); WEIGHTED cases carry the
    # class weights as their third input. The fixture's reduction words 0 none, 1 sum, 2 mean; the body's 3, 1, 0.
    var weights = List[Float32]()
    if c.word("WEIGHTED", 0) != 0:
        weights = c.ins[2].words.copy()
    var body_reduction = 3 if reduction == 0 else (1 if reduction == 1 else 0)
    var host = HostExec()
    ce_classes_call(host, Int(logits.unsafe_ptr()), Int(targets.unsafe_ptr()),
                    Int(weights.unsafe_ptr()) if len(weights) > 0 else 0, n, vocab, c.word("IGNORE", -100),
                    body_reduction, c.word("NUM_ITEMS", 0), Float32(c.real("SMOOTH", 0.0)), want != 0,
                    Int(loss.unsafe_ptr()), Int(rows.unsafe_ptr()), Int(dl.unsafe_ptr()))
    _ = len(logits)
    _ = len(targets)
    _ = len(weights)
    var res = List[List[Float64]]()
    res.append(widen(loss))
    res.append(widen(rows))
    res.append(widen(dl))
    return res^


# ------------------------------------------------------------------------------------------------- primitives

def _prim(op: Int, var a: List[Int], var p: List[Int], var f: List[Float64]) raises:
    _ = host_primitive_operation(op, a, p, f)


def _primitive(c: OracleCase) raises -> List[List[Float64]]:
    var res = List[List[Float64]]()
    if c.op == "TRAIN_OP_LINEAR_FWD" or c.op == "TRAIN_OP_LINEAR_BWD":
        var m = c.word("M", 1)
        var n = c.word("N", 1)
        var k = c.word("K", 1)
        if c.op == "TRAIN_OP_LINEAR_FWD":
            var a = c.ins[0].words.copy()
            var w = c.ins[1].words.copy()
            var y = _zeros(m * n)
            _prim(4, [Int(y.unsafe_ptr()), Int(a.unsafe_ptr()), Int(w.unsafe_ptr())], [m, n, k], List[Float64]())
            _ = len(a)
            _ = len(w)
            res.append(widen(y))
        else:
            var dc = c.ins[0].words.copy()
            var a = c.ins[1].words.copy()
            var w = c.ins[2].words.copy()
            var da = _zeros(m * k)
            var dw = _zeros(n * k)
            _prim(5, [Int(da.unsafe_ptr()), Int(dw.unsafe_ptr()), Int(dc.unsafe_ptr()), Int(a.unsafe_ptr()),
                      Int(w.unsafe_ptr())], [m, n, k], List[Float64]())
            _ = len(dc)
            _ = len(a)
            _ = len(w)
            res.append(widen(da))
            res.append(widen(dw))
        return res^
    if c.op == "TRAIN_OP_RMS_FWD" or c.op == "TRAIN_OP_RMS_BWD":
        var m = c.word("M", 1)
        var d = c.word("D", 1)
        var eps: List[Float64] = [c.real("EPS", 1e-6)]
        if c.op == "TRAIN_OP_RMS_FWD":
            var x = c.ins[0].words.copy()
            var w = c.ins[1].words.copy()
            var y = _zeros(m * d)
            _prim(2, [Int(y.unsafe_ptr()), Int(x.unsafe_ptr()), Int(w.unsafe_ptr())], [m, d], eps^)
            _ = len(x)
            _ = len(w)
            res.append(widen(y))
        else:
            var dy = c.ins[0].words.copy()
            var x = c.ins[1].words.copy()
            var w = c.ins[2].words.copy()
            var dx = _zeros(m * d)
            var dw = _zeros(d)
            _prim(3, [Int(dx.unsafe_ptr()), Int(dw.unsafe_ptr()), Int(dy.unsafe_ptr()), Int(x.unsafe_ptr()),
                      Int(w.unsafe_ptr())], [m, d], eps^)
            _ = len(dy)
            _ = len(x)
            _ = len(w)
            res.append(widen(dx))
            res.append(widen(dw))
        return res^
    if c.op == "TRAIN_OP_EMB_FWD" or c.op == "TRAIN_OP_EMB_BWD":
        var n = c.word("N", 1)
        var vocab = c.word("V", 1)
        var d = c.word("D", 1)
        var src = c.ins[0].words.copy()
        var ids = _ints(c.ins[1].words)
        var y = _zeros(n * d if c.op == "TRAIN_OP_EMB_FWD" else vocab * d)
        _prim(0 if c.op == "TRAIN_OP_EMB_FWD" else 1, [Int(y.unsafe_ptr()), Int(src.unsafe_ptr()),
                                                        Int(ids.unsafe_ptr())], [n, vocab, d], List[Float64]())
        _ = len(src)
        _ = len(ids)
        res.append(widen(y))
        return res^
    if c.op == "TRAIN_OP_ACCUMULATE":
        var n = c.word("N", 1)
        var parts = c.ins[0].words.copy()
        var y = _zeros(n)
        _prim(9, [Int(y.unsafe_ptr()), Int(parts.unsafe_ptr())], [n, c.word("A", 1), c.word("TOKENS", -1)], List[Float64]())
        _ = len(parts)
        res.append(widen(y))
        return res^
    if c.op == "TRAIN_OP_LM_HEAD":
        var rows = c.word("ROWS", 1)
        var vocab = c.word("V", 2)
        var d = c.word("D", 1)
        var h = c.ins[0].words.copy()
        var w = c.ins[1].words.copy()
        var t = _ints(c.ins[2].words)
        var loss = _zeros(1)
        var row_max = _zeros(rows)
        var row_denom = _zeros(rows)
        var dh = _zeros(rows * d)
        var dw = _zeros(vocab * d)
        _prim(11, [Int(loss.unsafe_ptr()), Int(row_max.unsafe_ptr()), Int(row_denom.unsafe_ptr()),
                   Int(dh.unsafe_ptr()), Int(dw.unsafe_ptr()), Int(h.unsafe_ptr()), Int(w.unsafe_ptr()),
                   Int(t.unsafe_ptr())], [rows, vocab, d], List[Float64]())
        _ = len(h)
        _ = len(w)
        _ = len(t)
        _ = len(row_max)
        _ = len(row_denom)
        res.append(widen(loss))
        res.append(widen(dh))
        res.append(widen(dw))
        return res^
    raise Error("unknown training operation " + c.op)


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "TRAIN_OP_SCHEDULE":
        return _schedule(c)
    if c.op == "TRAIN_OP_STEP":
        return _step(c)
    if c.op == "TRAIN_OP_CLIP":
        return _clip(c)
    if c.op == "TRAIN_OP_CE":
        return _ce(c)
    return _primitive(c)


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


def _training_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("training")
    var fx = oracle_read(paths[unit], "training")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_training_oracle() raises:
    var n = len(oracle_index("training"))
    require(n == TRAINING_ORACLE_FILES, "src/checks/oracle_fixtures/training/INDEX lists " + String(n)
            + " files, expected " + String(TRAINING_ORACLE_FILES) + " (one per public name)")
    check_cases("training oracle", n, _training_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
