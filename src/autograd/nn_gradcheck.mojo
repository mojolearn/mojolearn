# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.ops.gradcheck`, the whole check in Mojo (sub-lane p090n-gradcheck, 2026-12-01).

The door (providers/python/autograd_ops_frontend_pyapi_door.mojo, group p090n-gradcheck) reads the Python
arguments once (the two programs' descriptions, the input arrays uploaded into the recording session the Python
wrapper opened, saved / outputs / expected, eps, atol, rtol, seed) and calls `gradcheck_session`; it packs the
returned `GradcheckResult` (the verdict, the message, one entry per float input). No Python object reaches this file
and nothing here calls back into Python.

What it computes (the former python/mojolearn/_gradcheck.py, the same semantics, like
`torch.autograd.gradcheck(..., fast_mode=True)`):

  1. The rule's vector-Jacobian products, through the session's tape as in training: the custom operation is bound
     (`OpsSession.cbw_define`, the checks of autograd/nn_cbw.mojo cbw_bind) and called on the inputs; a seeded
     standard-normal upstream gradient v_k of each returned output (Session.randn_like, counter k) weights the loss
     L = sum_k sum(v_k * y_k); one scalar backward gives the rule's J_i^T v of every float input i.
  2. Then, without recording, for each float input i a direction d_i uniform in (-1, 1) (erf(z / sqrt 2) of a
     seeded standard normal z, counter n_out + i), either
       - the central difference of the forward along d_i, (L(x_i + eps d_i) - L(x_i - eps d_i)) / (2 eps), the other
         inputs held, against analytical_i = sum((J_i^T v) * d_i); input i agrees when
         |analytical - numerical| <= atol + rtol * max(|analytical|, |numerical|) + noise, where
         noise = (2 + ceil(log2 n)) * 2^-24 * sum_k sum(|v_k * y_k|) / eps bounds the float32 rounding of the two
         forward evaluations (n returned output elements); or
       - with an expected rule (a deliberate surrogate gradient), the expected program run on (x..., v...) and the
         rule's gradients compared elementwise: |rule - expected| <= atol + rtol * |expected|, with the largest
         difference, the largest |expected| and the worst element (the flat position of the largest excess) reported.

Every tensor computation is a session operation on the session's executor (the same kernels on the host column and
every device, so the same bits); the host reads back a few scalars per input and does the comparisons in Float64.
The loop over inputs is a driver loop: two forward replays per input along one direction (fast mode), never one per
element. The two replays of an input are not batched into one call: a forward program's operations are captured for
its input shapes and need not act row by row (a sum over rows, a matmul from the left), so stacking x + eps d and
x - eps d along a new axis would change what the forward computes.
"""
from sequence.exec_trait import Exec
from autograd.ops_api import (
    OpsSession, OPS_ADD, OPS_SUB, OPS_MUL, OPS_SCALE, OPS_RESHAPE, OPS_SUM_N, OPS_MAX, OPS_ABS, OPS_ERF, OPS_ARGMAX,
)
from autograd.special_session import OPS_SPF_RANDN_LIKE
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT, PROGRAM_IN_IDS, same_shape, shape_text
from autograd.nn_cbw import OPS_CUSTOM_VJP, _split_nodes
from autograd.rankn import ShapeN
from autograd.program_io import ProgramInput
from checks.numerics import identical_mul64

# float32 unit roundoff (2 ** -24): the rounding of one float32 operation
comptime _GC_FLOAT32_ROUNDOFF = Float64(5.9604644775390625e-08)
# 1 / sqrt(2): erf(z / sqrt 2) of a standard normal z is uniform in (-1, 1)
comptime _GC_INV_SQRT2 = Float32(0.70710678118654752)
# the scan, checkpoint and scan-checkpoint session codes (autograd/nn_scan.mojo OPS_SCAN, autograd/nn_ckpt.mojo
# OPS_CHECKPOINT, OPS_SCAN_CKPT): an expected program holding one is refused, as custom_op refuses them
comptime _GC_SCAN_CODE = 118
comptime _GC_CKPT_CODE = 119
comptime _GC_SCAN_CKPT_CODE = 120


struct GradcheckEntry(Copyable, Movable):
    """One float input's comparison. `analytical` / `numerical` (the finite difference) or `difference` /
    `expected_max` / `worst` (an expected rule) are the device values read back; `difference` and `tolerance` the
    host comparison."""
    var input_index: Int
    var shape: ShapeN
    var analytical: Float32
    var numerical: Float32
    var difference: Float64
    var tolerance: Float64
    var expected_max: Float32
    #: the flat position of the element furthest beyond the tolerance (an expected rule), -1 otherwise
    var worst: Int
    var agrees: Bool

    def __init__(out self, input_index: Int, shape: ShapeN):
        self.input_index = input_index
        self.shape = shape
        self.analytical = Float32(0)
        self.numerical = Float32(0)
        self.difference = Float64(0)
        self.tolerance = Float64(0)
        self.expected_max = Float32(0)
        self.worst = -1
        self.agrees = True


struct GradcheckResult(Movable):
    """The verdict: every float input agrees (`passed`), whether the check was against an expected rule, one entry
    per float input in input order, and the message naming each input that disagrees (empty when passed)."""
    var passed: Bool
    var against_expected: Bool
    var entries: List[GradcheckEntry]
    var message: String

    def __init__(out self):
        self.passed = True
        self.against_expected = False
        self.entries = List[GradcheckEntry]()
        self.message = String("")


def _gc_run[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], mut temps: List[Int],
) raises -> Int:
    """One session operation (not logged), its handle kept in `temps` to be dropped with them."""
    var h = s.run_op(code, hs, ints, fs)
    temps.append(h)
    return h


def _gc_two[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], code: Int, a: Int, b: Int, mut temps: List[Int],
) raises -> Int:
    var hs: List[Int] = [a, b]
    return _gc_run(s, code, hs, List[Int](), List[Float32](), temps)


def _gc_one[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], code: Int, a: Int, mut temps: List[Int],
) raises -> Int:
    var hs: List[Int] = [a]
    return _gc_run(s, code, hs, List[Int](), List[Float32](), temps)


def _gc_scale[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], a: Int, factor: Float32, mut temps: List[Int],
) raises -> Int:
    var hs: List[Int] = [a]
    var fs: List[Float32] = [factor]
    return _gc_run(s, OPS_SCALE, hs, List[Int](), fs, temps)


def _gc_reduce[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], code: Int, a: Int, mut temps: List[Int],
) raises -> Int:
    """Session.sum(a) / Session.max(a): every element into a (1, 1) tensor (keepdims default, no axes)."""
    var hs: List[Int] = [a]
    var ints: List[Int] = [-1]
    return _gc_run(s, code, hs, ints, List[Float32](), temps)


def _gc_randn[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], like: Int, seed: UInt64, counter: Int, mut temps: List[Int],
) raises -> Int:
    """Session.randn_like(like, seed, counter): standard-normal words, a pure function of (seed, counter, element)."""
    var hs: List[Int] = [like]
    var ints: List[Int] = [Int(seed & UInt64(0xFFFFFFFF)), Int(seed >> UInt64(32)), counter]
    return _gc_run(s, OPS_SPF_RANDN_LIKE, hs, ints, List[Float32](), temps)


def _gc_weighted_sum[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], ys: List[Int], vs: List[Int], absolute: Bool, mut temps: List[Int],
) raises -> Int:
    """sum_k sum(v_k * y_k) (or of |v_k * y_k|) as a (1, 1) tensor, the outputs added in order."""
    var total = 0
    for k in range(len(ys)):  # driver-loop: over the operation's returned outputs
        var term = _gc_two(s, OPS_MUL, ys[k], vs[k], temps)
        if absolute:
            term = _gc_one(s, OPS_ABS, term, temps)
        term = _gc_reduce(s, OPS_SUM_N, term, temps)
        if k == 0:
            total = term
        else:
            total = _gc_two(s, OPS_ADD, total, term, temps)
    return total


def _gc_custom[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], op_id: Int, hs: List[Int], mut temps: List[Int],
) raises -> List[Int]:
    """Session.custom(op, *hs): one handle per returned output."""
    var ys = s.cbw_call(op_id, hs)
    for k in range(len(ys)):  # driver-loop: over the operation's returned outputs
        temps.append(ys[k])
    return ys^


def _gc_bit_length(value: Int) -> Int:
    """The number of bits of a non-negative integer (ceil(log2(count)) of `count - 1`), exact, no libm."""
    var depth = 0
    var m = value
    while m > 0:  # small-loop(bits: at most 63): an integer's bit length
        depth += 1
        m >>= 1
    return depth


def _gc_check_expected(p: OpsProgram, fwd: OpsProgram, n_out: Int, n_float: Int) raises:
    """The expected program's signature against the forward's: (x_0 .. x_{n-1}, g_0 .. g_{m-1}) -> one gradient per
    float input; no parameters, and none of the operations a custom operation's own programs may not hold."""
    if len(p.params) != 0:
        raise Error("ValueError: gradcheck: the expected program reads " + String(len(p.params))
                    + " session tensors as parameters; capture it with every tensor it reads as an input")
    for k in range(len(p.outs)):  # driver-loop: over the expected program's outputs
        if p.outs[k] < 0:
            raise Error("ValueError: gradcheck: the expected program returns a parameter")
    for k in range(p.n_nodes()):  # driver-loop: over the expected program's nodes (codes)
        var code = p.code[k]
        if code == OPS_CUSTOM_VJP or code == _GC_SCAN_CODE or code == _GC_CKPT_CODE or code == _GC_SCAN_CKPT_CODE:
            raise Error("ValueError: gradcheck: the expected program holds a custom operation, a scan or a checkpoint"
                        + " (node " + String(k) + "); build it from other operations")
    if p.n_in != fwd.n_in + n_out:
        raise Error("ValueError: gradcheck: the expected program takes " + String(p.n_in) + " inputs; it must take "
                    + String(fwd.n_in + n_out) + " (the forward's " + String(fwd.n_in)
                    + " inputs, then one incoming gradient per output)")
    for k in range(fwd.n_in):  # driver-loop: over the forward's inputs
        if p.in_kinds[k] != fwd.in_kinds[k]:
            raise Error("ValueError: gradcheck: expected program input " + String(k)
                        + " must be of the forward input's kind (float or ids)")
    for k in range(n_out):  # driver-loop: over the incoming gradients
        if p.in_kinds[fwd.n_in + k] != PROGRAM_IN_FLOAT:
            raise Error("ValueError: gradcheck: expected program input " + String(fwd.n_in + k)
                        + " (the gradient of output " + String(k) + ") must be a float input, not ids")
    if len(p.outs) != n_float:
        raise Error("ValueError: gradcheck: the expected program returns " + String(len(p.outs))
                    + " gradients; it must return " + String(n_float) + ", one per float input")


def _gc_run_program[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], p: OpsProgram, inputs: List[Int], mut temps: List[Int],
) raises -> List[Int]:
    """Program `p`'s operations on the session handles `inputs`, as a custom operation runs its forward (the
    nested operation instance: no custom operation, scan or checkpoint branch); its output handles."""
    var p_ints = List[List[Int]]()
    var p_fs = List[List[Float32]]()
    _split_nodes(p, p_ints, p_fs)
    var values = List[Int](capacity=p.n_in + p.n_nodes())
    for k in range(len(inputs)):  # driver-loop: over the program's inputs
        values.append(inputs[k])
    var args = List[Int]()
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes
        args.clear()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(args: a node's input refs): handle lookup
            args.append(values[p.args[j]])
        var h = s._program_op[nested=True](k, p.code[k], args, p_ints[k], p_fs[k])
        temps.append(h)
        values.append(h)
    var outs = List[Int](capacity=len(p.outs))
    for k in range(len(p.outs)):  # driver-loop: over the program's outputs
        outs.append(values[p.outs[k]])
    return outs^


def _gc_fd_message(r: GradcheckResult) -> String:
    var names = String("")
    var lines = String("")
    for k in range(len(r.entries)):  # driver-loop: over the checked inputs (message text)
        if r.entries[k].agrees:
            continue
        if names.byte_length() > 0:
            names += ", "
        names += "input " + String(r.entries[k].input_index)
        lines += "\n  input " + String(r.entries[k].input_index) + " (shape " + shape_text(r.entries[k].shape)
        lines += "): analytical " + String(r.entries[k].analytical) + ", numerical " + String(r.entries[k].numerical)
        lines += ", difference " + String(r.entries[k].difference) + " > tolerance " + String(r.entries[k].tolerance)
    return "gradcheck: the backward rule disagrees with the finite difference of the forward for " + names + lines


def _gc_expected_message(r: GradcheckResult, rtol: Float64) -> String:
    var names = String("")
    var lines = String("")
    for k in range(len(r.entries)):  # driver-loop: over the checked inputs (message text)
        if r.entries[k].agrees:
            continue
        if names.byte_length() > 0:
            names += ", "
        names += "input " + String(r.entries[k].input_index)
        lines += "\n  input " + String(r.entries[k].input_index) + " (shape " + shape_text(r.entries[k].shape)
        lines += "): largest |rule - expected| = " + String(r.entries[k].difference) + " exceeds atol "
        lines += String(r.entries[k].tolerance) + " + rtol " + String(rtol) + " * |expected| (largest |expected| "
        lines += String(r.entries[k].expected_max) + "); worst at element " + String(r.entries[k].worst)
    return "gradcheck: the backward rule disagrees with the expected rule for " + names + lines


def gradcheck_session[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], var forward: OpsProgram, var backward: OpsProgram, saved: List[Int], n_out: Int,
    var expected: OpsProgram, has_expected: Bool, inputs: List[Int], eps: Float64, atol: Float64, rtol: Float64,
    seed: UInt64,
) raises -> GradcheckResult:
    """Check the backward rule `backward` of `forward` (as Session.custom_op takes them: `saved`, `n_out`) at the
    session tensors `inputs` (one per forward input, the float ones uploaded with requires_grad; `s` records).
    With `has_expected`, against the expected program; otherwise against central differences of step `eps`."""
    if not s.recording():
        raise Error("ValueError: gradcheck: the check runs in a recording session")
    if not (eps > Float64(0)) or eps - eps != Float64(0):
        raise Error("ValueError: gradcheck: eps must be a positive finite number, got " + String(eps))
    if len(inputs) != forward.n_in:
        raise Error("ValueError: gradcheck: the forward program takes " + String(forward.n_in) + " inputs, got "
                    + String(len(inputs)))
    var floats = List[Int]()
    for i in range(forward.n_in):  # driver-loop: over the forward's inputs (kinds)
        if forward.in_kinds[i] == PROGRAM_IN_FLOAT:
            floats.append(i)
    if has_expected:
        _gc_check_expected(expected, forward, n_out, len(floats))
    var op_id = s.cbw_define(forward^, backward^, saved, n_out)
    var result = GradcheckResult()
    result.against_expected = has_expected
    var temps = List[Int]()
    var step_temps = List[Int]()
    try:
        # 1. the rule's J^T v, recorded: y = custom(x), L = sum_k sum(v_k * y_k), one backward
        var ys = _gc_custom(s, op_id, inputs, temps)
        var vs = List[Int](capacity=len(ys))
        for k in range(len(ys)):  # driver-loop: over the returned outputs (their upstream gradients)
            vs.append(_gc_randn(s, ys[k], seed, k, temps))
        var loss = _gc_weighted_sum(s, ys, vs, False, temps)
        s.backward(loss, False)
        var rule = List[Int](capacity=len(floats))
        for j in range(len(floats)):  # driver-loop: over the float inputs (their rule gradients)
            # the first-order backward above records nothing, so the gradient is copied as a constant (grad_handle
            # reads a RECORDED backward's tensors and refused every case: "no recorded gradient"); the vjp's
            # create_graph=False form (autograd/ops_api.mojo OpsSession.vjp)
            var h = inputs[floats[j]]
            var gshape = s.shape_nd(h)
            var gbuf = s.tape.gradient(s.tensor(h))
            var g = s._copy_constant_nd(gbuf, gshape)
            temps.append(g)
            rule.append(g)
        # 2. the comparisons, not recorded
        s.tape.no_grad()
        if has_expected:
            var given = inputs.copy()
            for k in range(len(vs)):  # driver-loop: over the incoming gradients (the expected program's last inputs)
                given.append(vs[k])
            for k in range(len(given)):  # driver-loop: over the expected program's inputs (kinds)
                if s.is_integer(given[k]) != (expected.in_kinds[k] == PROGRAM_IN_IDS):
                    raise Error("ValueError: gradcheck: expected program input " + String(k)
                                + " does not take this tensor's kind (float or ids)")
            var want = _gc_run_program(s, expected, given, temps)
            for j in range(len(floats)):  # driver-loop: over the float inputs
                var i = floats[j]
                step_temps.clear()
                var got = rule[j]
                var target = want[j]
                var sh = s.shape_nd(got)
                var target_shape = s.shape_nd(target)
                if not same_shape(sh, target_shape):
                    raise Error("ValueError: gradcheck: expected gradient " + String(j) + " has shape "
                                + shape_text(target_shape) + "; input " + String(i) + " has shape "
                                + shape_text(sh))
                if s.is_integer(target):
                    raise Error("ValueError: gradcheck: expected gradient " + String(j)
                                + " holds integer words, not float values")
                var entry = GradcheckEntry(i, sh)
                # one session operation per statement: no call that takes the session mutably is nested in another
                var gap = _gc_two(s, OPS_SUB, got, target, step_temps)
                var diff = _gc_one(s, OPS_ABS, gap, step_temps)
                var target_abs = _gc_one(s, OPS_ABS, target, step_temps)
                var allowed = _gc_scale(s, target_abs, Float32(rtol), step_temps)
                var excess = _gc_two(s, OPS_SUB, diff, allowed, step_temps)
                var largest_h = _gc_reduce(s, OPS_MAX, diff, step_temps)
                var excess_h = _gc_reduce(s, OPS_MAX, excess, step_temps)
                var magnitude_h = _gc_reduce(s, OPS_MAX, target_abs, step_temps)
                var largest = s.scalar(largest_h)
                var worst_excess = s.scalar(excess_h)
                entry.expected_max = s.scalar(magnitude_h)
                # the worst element: the flat position of the largest excess (a NaN is larger than any number)
                var flat_hs: List[Int] = [excess]
                var flat_ints: List[Int] = [1, sh.count()]
                var flat = _gc_run(s, OPS_RESHAPE, flat_hs, flat_ints, List[Float32](), step_temps)
                var pos_hs: List[Int] = [flat]
                var pos_ints: List[Int] = [-1, 1, 1]
                var pos = _gc_run(s, OPS_ARGMAX, pos_hs, pos_ints, List[Float32](), step_temps)
                var worst_at = s.scalar(pos)
                entry.worst = Int(worst_at)
                entry.difference = Float64(largest)
                entry.tolerance = atol
                entry.agrees = Float64(worst_excess) <= atol  # a NaN disagrees
                if not entry.agrees:
                    result.passed = False
                result.entries.append(entry^)
                s.drop_temps(step_temps)
                step_temps.clear()  # dropped: a later failure must not retire their slots again
        else:
            var magnitude_h = _gc_weighted_sum(s, ys, vs, True, temps)
            var magnitude = Float64(s.scalar(magnitude_h))
            var count = 0
            for k in range(len(ys)):  # driver-loop: over the returned outputs (element counts)
                count += s.shape_nd(ys[k]).count()
            var depth = _gc_bit_length(max(count, 1) - 1)
            var noise = (Float64(2) + Float64(depth)) * _GC_FLOAT32_ROUNDOFF * magnitude / eps
            var half_over_eps = Float32(Float64(0.5) / eps)
            for j in range(len(floats)):  # driver-loop: over the float inputs, two forward replays each
                var i = floats[j]
                step_temps.clear()
                var sh = s.shape_nd(inputs[i])
                var entry = GradcheckEntry(i, sh)
                # the direction d_i, uniform in (-1, 1)
                var z = _gc_randn(s, inputs[i], seed, len(ys) + i, step_temps)
                var z_scaled = _gc_scale(s, z, _GC_INV_SQRT2, step_temps)
                var d = _gc_one(s, OPS_ERF, z_scaled, step_temps)
                var step = _gc_scale(s, d, Float32(eps), step_temps)
                var plus = inputs.copy()
                plus[i] = _gc_two(s, OPS_ADD, inputs[i], step, step_temps)
                var minus = inputs.copy()
                minus[i] = _gc_two(s, OPS_SUB, inputs[i], step, step_temps)
                # the two replays of the forward (the operation's own forward program, not recorded)
                var ys_up = _gc_custom(s, op_id, plus, step_temps)
                var up = _gc_weighted_sum(s, ys_up, vs, False, step_temps)
                var ys_down = _gc_custom(s, op_id, minus, step_temps)
                var down = _gc_weighted_sum(s, ys_down, vs, False, step_temps)
                var central = _gc_two(s, OPS_SUB, up, down, step_temps)
                var numerical_h = _gc_scale(s, central, half_over_eps, step_temps)
                var product = _gc_two(s, OPS_MUL, rule[j], d, step_temps)
                var analytical_h = _gc_reduce(s, OPS_SUM_N, product, step_temps)
                entry.numerical = s.scalar(numerical_h)
                entry.analytical = s.scalar(analytical_h)
                var a = Float64(entry.analytical)
                var n = Float64(entry.numerical)
                entry.difference = abs(a - n)
                # CONTRACTION CENSUS (lane w95-census-b, 2026-12-14, box job cpc1-0018: fused 1 on host, sm_89, gfx942):
                # the product is pinned so the reported tolerance and the verdict do not rest on a contraction choice
                entry.tolerance = atol + identical_mul64(rtol, max(abs(a), abs(n))) + noise
                entry.agrees = entry.difference <= entry.tolerance  # a NaN disagrees
                if not entry.agrees:
                    result.passed = False
                result.entries.append(entry^)
                s.drop_temps(step_temps)
                step_temps.clear()  # dropped: a later failure must not retire their slots again
    finally:
        s.tape.record()
        s.drop_temps(step_temps)
        s.drop_temps(temps)
    if not result.passed:
        if has_expected:
            result.message = _gc_expected_message(result, rtol)
        else:
            result.message = _gc_fd_message(result)
    return result^


def gradcheck_inputs[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], var forward: OpsProgram, var backward: OpsProgram, saved: List[Int], n_out: Int,
    var expected: OpsProgram, has_expected: Bool, inputs: List[ProgramInput], eps: Float64, atol: Float64,
    rtol: Float64, seed: UInt64,
) raises -> GradcheckResult:
    """`gradcheck_session` at host inputs: each admitted input (one per forward input, of its kind and captured
    rank) uploaded into the recording session `s` first, in input order, one upload each (an ids input as ids, a
    float one with requires_grad, as Session.ids / Session.tensor). The caller keeps `inputs` (and the arrays they
    address) alive through the call. Moved unchanged out of the ops door
    (providers/python/autograd_ops_frontend_pyapi_door.mojo `_gradcheck_py`, lane typed-core-L11 wave 6, FW-OPT)."""
    var handles = List[Int](capacity=len(inputs))
    for k in range(len(inputs)):  # driver-loop: over the forward program's inputs (one upload each)
        if forward.in_kinds[k] == PROGRAM_IN_IDS:
            handles.append(s.upload_ids(inputs[k].src, inputs[k].shape))
        else:
            handles.append(s.upload_nd(inputs[k].src, inputs[k].shape, True))
    return gradcheck_session(s, forward^, backward^, saved, n_out, expected^, has_expected, handles, eps, atol,
                             rtol, seed)
