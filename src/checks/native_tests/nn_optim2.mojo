# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The optimizers, schedules and training words Sequential.compile gained in lane p090n-optim (2026-12-01;
autograd/nn_optim.mojo, autograd/nn_optim_ops.mojo).

- Steps: nadam (L2 and decoupled weight decay), adamax, radam (L2 and decoupled; beta2 0.99, so steps 1 to 5 are
  unrectified and 6 to 8 rectified) and adadelta run eight steps on a 37-word parameter vector through the fit's
  own step (nn_opt_step for nadam and adamax, nn_opt2_step for radam and adadelta) against a float64 reference
  written here from torch.optim.NAdam, Adamax, RAdam and Adadelta: parameters and both state buffers within 3e-5
  relative (+1e-6 absolute).
- Training words: NnTrainLane.before_step over five batches with accumulation_steps 2 (groups of 2, 2, 1),
  clip_grad_norm 0.5 and clip_grad_value 0.3: which batches step, and the stepped gradient against the float64
  mean of the group's gradients, scaled by min(1, 0.5 / (norm + 1e-6)) and clamped, 1e-5 relative.
- Schedules: linear, constant_factor and polynomial at every epoch of a fit (nn_epoch_lr), cyclic in its three
  modes and warmup_cosine at every step (nn_step_lrs) against torch's LinearLR, ConstantLR, PolynomialLR and
  CyclicLR formulas and the warmup-then-cosine rule written here, 1e-6 relative; the admission refuses a bad
  argument of each.
Columns: the CPU column runs everything on HostExec, the step cases across host cores. The device column also
runs the steps and the training words on DeviceExec and requires the host column's words.
"""
from std.math import cos, floor, sqrt
from std.memory import bitcast
from std.testing import TestSuite
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.ops import FP
from sequence.recurrent import OptConfig, OptState
from autograd.nn_optim import (
    NN_CYCLIC_EXP_RANGE, NN_CYCLIC_TRIANGULAR, NN_CYCLIC_TRIANGULAR2, NN_OPT_ADADELTA, NN_OPT_ADAMAX, NN_OPT_NADAM,
    NN_OPT_RADAM, NN_SCHED_ARGS, NN_SCHED_CONSTANT_FACTOR, NN_SCHED_CYCLIC, NN_SCHED_LINEAR, NN_SCHED_POLYNOMIAL,
    NN_SCHED_WARMUP_COSINE, NnLamb, NnTrainLane, nn_epoch_lr, nn_opt2_step, nn_opt_step, nn_optim_admit,
    nn_step_lrs, nn_train_admit,
)
from checks.native_tests.core_ops_common import normal
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD
from checks.native_tests.kit import same_words
from core.host_parallel import host_parallelize

comptime _PI = 3.141592653589793
comptime _N = 37
comptime _STEPS = 8


def _fail(message: String) raises:
    print("FAIL NN_OPTIM2", message)
    raise Error(message)


def _close(what: String, got: Float64, want: Float64, rel: Float64, absol: Float64 = 0.0) raises:
    if not (got == got) or abs(got - want) > rel * abs(want) + absol:
        _fail(what + ": got " + String(got) + " want " + String(want))


def _grad(k: Int, i: Int) -> Float64:
    """Step k's gradient of parameter i: fixed, mixed signs, a few large."""
    var v = Float64(((i * 7 + k * 13) % 23) - 11) / 8.0
    if (i + k) % 9 == 0:
        v *= 6.0
    return v


def _powi(b: Float64, k: Int) -> Float64:
    var r = Float64(1)
    for _ in range(k):  # small-loop(exponent)
        r *= b
    return r


# ---------------------------------------------------------------- steps
@fieldwise_init
struct _StepCase(Copyable, Movable):
    var name: String
    var cfg: OptConfig
    var lr: Float32


def _step_cases() -> List[_StepCase]:
    var c = List[_StepCase]()
    # OptConfig(kind, flags, f1, f2, eps, wd, f7)
    c.append(_StepCase("nadam", OptConfig(NN_OPT_NADAM, 0, 0.9, 0.999, 1e-8, 0.01, 0.004), 0.01))
    c.append(_StepCase("nadam decoupled", OptConfig(NN_OPT_NADAM, 1, 0.8, 0.99, 1e-8, 0.1, 0.01), 0.01))
    c.append(_StepCase("adamax", OptConfig(NN_OPT_ADAMAX, 0, 0.9, 0.999, 1e-8, 0.01, 0.0), 0.02))
    c.append(_StepCase("radam", OptConfig(NN_OPT_RADAM, 0, 0.9, 0.99, 1e-8, 0.01, 0.0), 0.01))
    c.append(_StepCase("radam decoupled", OptConfig(NN_OPT_RADAM, 1, 0.8, 0.99, 1e-6, 0.1, 0.0), 0.02))
    c.append(_StepCase("adadelta", OptConfig(NN_OPT_ADADELTA, 0, 0.0, 0.9, 1e-6, 0.01, 0.0), 1.0))
    return c^


def _reference(tc: _StepCase, mut p: List[Float64], mut s1: List[Float64], mut s2: List[Float64]):
    """torch.optim.NAdam / Adamax / RAdam / Adadelta in float64, _STEPS steps (s1, s2 the saved buffers: the first
    moment and the second (adamax: the infinity norm), adadelta's accumulated update and square average)."""
    var cfg = tc.cfg
    var lr = Float64(tc.lr)
    var b1 = Float64(cfg.f1)
    var b2 = Float64(cfg.f2)
    var eps = Float64(cfg.eps)
    var wd = Float64(cfg.wd)
    var decoupled = (cfg.flags & 1) != 0
    var mu_prod = Float64(1)
    for k in range(_STEPS):  # small-loop(reference steps)
        var t = k + 1
        var mu = 0.0
        var mu_next = 0.0
        if cfg.kind == NN_OPT_NADAM:
            var md = Float64(cfg.f7)
            mu = b1 * (1.0 - 0.5 * (0.96 ** (Float64(t) * md)))
            mu_next = b1 * (1.0 - 0.5 * (0.96 ** (Float64(t + 1) * md)))
            mu_prod *= mu
        for i in range(_N):  # small-loop(reference parameters)
            var g = _grad(k, i)
            if cfg.kind == NN_OPT_ADADELTA:
                g += wd * p[i]
                s2[i] = Float64(cfg.f2) * s2[i] + (1.0 - Float64(cfg.f2)) * g * g
                var std = sqrt(s2[i] + eps)
                var delta = sqrt(s1[i] + eps) / std * g
                s1[i] = Float64(cfg.f2) * s1[i] + (1.0 - Float64(cfg.f2)) * delta * delta
                p[i] -= lr * delta
                continue
            if wd != 0.0:
                if decoupled and cfg.kind != NN_OPT_ADAMAX:
                    p[i] *= 1.0 - lr * wd
                else:
                    g += wd * p[i]
            s1[i] = b1 * s1[i] + (1.0 - b1) * g
            if cfg.kind == NN_OPT_ADAMAX:
                s2[i] = max(b2 * s2[i], abs(g) + eps)
                p[i] -= lr / (1.0 - _powi(b1, t)) * s1[i] / s2[i]
                continue
            s2[i] = b2 * s2[i] + (1.0 - b2) * g * g
            var bc2 = 1.0 - _powi(b2, t)
            if cfg.kind == NN_OPT_NADAM:
                var den = sqrt(s2[i] / bc2) + eps
                p[i] -= lr * (1.0 - mu) / (1.0 - mu_prod) * g / den
                p[i] -= lr * mu_next / (1.0 - mu_prod * mu_next) * s1[i] / den
                continue
            # radam
            var bc1 = 1.0 - _powi(b1, t)
            var rho_inf = 2.0 / (1.0 - b2) - 1.0
            var rho_t = rho_inf - 2.0 * Float64(t) * _powi(b2, t) / bc2
            if rho_t > 5.0:
                var rect = sqrt((rho_t - 4.0) * (rho_t - 2.0) * rho_inf / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
                p[i] -= s1[i] / bc1 * lr * (sqrt(bc2) / (sqrt(s2[i]) + eps)) * rect
            else:
                p[i] -= s1[i] / bc1 * lr


def run_step_case[E: Exec](mut ex: E, tc: _StepCase) raises -> List[Float32]:
    """_STEPS steps of the fit's step from p = normal(_N); checks the float64 reference and returns (p, s1, s2)."""
    var p0 = normal(_N, 31)
    var P = ex.alloc(_N)
    var Gr = ex.alloc(_N)
    var s1 = ex.alloc(_N)
    var s2 = ex.alloc(_N)
    var s3 = ex.alloc(_N)
    var zero = List[Float32](length=_N, fill=Float32(0))
    ex.upload(P, FP(unsafe_from_address=Int(p0.unsafe_ptr())), _N)
    ex.upload(s1, FP(unsafe_from_address=Int(zero.unsafe_ptr())), _N)
    ex.upload(s2, FP(unsafe_from_address=Int(zero.unsafe_ptr())), _N)
    ex.upload(s3, FP(unsafe_from_address=Int(zero.unsafe_ptr())), _N)
    var offsets: List[Int] = [0, _N]
    var lamb = NnLamb(ex, tc.cfg, offsets, _N)
    var st = OptState()
    var g = List[Float32](length=_N, fill=Float32(0))
    var two = tc.cfg.kind == NN_OPT_RADAM or tc.cfg.kind == NN_OPT_ADADELTA
    for k in range(_STEPS):  # driver-loop: over optimizer steps
        for i in range(_N):  # small-loop(fixture gradient)
            g[i] = Float32(_grad(k, i))
        ex.upload(Gr, FP(unsafe_from_address=Int(g.unsafe_ptr())), _N)
        if two:
            nn_opt2_step(ex, tc.cfg, k + 1, tc.lr, P, Gr, s1, s2, _N)
        else:
            nn_opt_step(ex, tc.cfg, st, k + 1, tc.lr, P, Gr, s1, s2, s3, _N, lamb)
        ex.sync()
    var words = List[Float32](length=3 * _N, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())), P, _N)
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())) + _N, s1, _N)
    ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())) + 2 * _N, s2, _N)
    ex.sync()
    lamb.release(ex)
    ex.free(P)
    ex.free(Gr)
    ex.free(s1)
    ex.free(s2)
    ex.free(s3)
    _ = g^
    _ = zero^
    var rp = List[Float64](length=_N, fill=0)
    for i in range(_N):  # small-loop(fixture)
        rp[i] = Float64(p0[i])
    var r1 = List[Float64](length=_N, fill=0)
    var r2 = List[Float64](length=_N, fill=0)
    _reference(tc, rp, r1, r2)
    for i in range(_N):  # small-loop(compared words)
        _close(tc.name + " param " + String(i), Float64(words[i]), rp[i], 3e-5, 1e-6)
        _close(tc.name + " state1 " + String(i), Float64(words[_N + i]), r1[i], 3e-5, 1e-6)
        _close(tc.name + " state2 " + String(i), Float64(words[2 * _N + i]), r2[i], 3e-5, 1e-6)
    return words^


# ---------------------------------------------------------------- training words
comptime _BATCHES = 5


def run_train_lane[E: Exec](mut ex: E) raises -> List[Float32]:
    """NnTrainLane over _BATCHES batches, accumulation_steps 2, clip_grad_norm 0.5, clip_grad_value 0.3: the
    stepping batches must be 1, 3 and 4 (zero-based), each stepped gradient the clipped group mean. Returns the
    three stepped gradients' words."""
    # lane w995: the clip takes the parameter tensors' offsets (the norm of the per-tensor norms, the contract's order):
    # three tensors of 5, 20 and 12 words; the reference below is the same number in real arithmetic
    var tensor_offs: List[Int] = [0, 5, 25]
    var lane = NnTrainLane(ex, NN_OPT_NADAM, Float32(0.5), Float32(0.3), 2, _N, _BATCHES, tensor_offs)
    if lane.plan.tensors != 3:
        _fail("NnTrainLane: the clip must read three parameter tensors")
    if not lane.on or lane.kind_on or lane.per_epoch != 3:
        _fail("NnTrainLane: on, kind and steps an epoch are wrong")
    var Gr = ex.alloc(_N)
    var g = List[Float32](length=_N, fill=Float32(0))
    var got = List[Float32](length=3 * _N, fill=Float32(0))
    var steps = 0
    var group_sum = List[Float64](length=_N, fill=0.0)
    var group_n = 0
    for bi in range(_BATCHES):  # driver-loop: over the fixture batches
        for i in range(_N):  # small-loop(fixture gradient)
            g[i] = Float32(_grad(bi, i))
            group_sum[i] += Float64(g[i])
        group_n += 1
        ex.upload(Gr, FP(unsafe_from_address=Int(g.unsafe_ptr())), _N)
        var stepping = lane.before_step(ex, Gr, _N, bi, _BATCHES)
        var want = bi == 1 or bi == 3 or bi == 4
        if stepping != want:
            _fail("NnTrainLane: batch " + String(bi) + " stepping " + String(stepping))
        if lane.step_of(0, bi) != bi // 2 + 1:
            _fail("NnTrainLane: batch " + String(bi) + " has optimizer step " + String(lane.step_of(0, bi)))
        if stepping:
            ex.download(FP(unsafe_from_address=Int(got.unsafe_ptr())) + steps * _N, Gr, _N)
            ex.sync()
            var norm = 0.0
            for i in range(_N):  # small-loop(reference norm)
                var m = group_sum[i] / Float64(group_n)
                norm += m * m
            var coef = min(1.0, 0.5 / (sqrt(norm) + 1e-6))
            for i in range(_N):  # small-loop(compared words)
                var w = max(-0.3, min(0.3, coef * group_sum[i] / Float64(group_n)))
                _close("NnTrainLane step " + String(steps) + " word " + String(i), Float64(got[steps * _N + i]),
                       w, 1e-5, 1e-7)
            steps += 1
            for i in range(_N):  # small-loop(group reset)
                group_sum[i] = 0.0
            group_n = 0
    lane.release(ex)
    ex.free(Gr)
    _ = g^
    return got^


# ---------------------------------------------------------------- schedules
def _args(*values: Float64) -> List[Float64]:
    var a = List[Float64](length=NN_SCHED_ARGS, fill=0.0)
    for k in range(len(values)):  # small-loop(at most 8 argument words)
        a[k] = values[k]
    return a^


def _torch_cyclic(it: Int, base: Float64, mx: Float64, up: Float64, down: Float64, mode: Int, gamma: Float64) -> Float64:
    """torch CyclicLR.get_lr at last_epoch = it."""
    var total = up + down
    var ratio = up / total
    var cycle = floor(1.0 + Float64(it) / total)
    var x = 1.0 + Float64(it) / total - cycle
    var scale = x / ratio if x <= ratio else (x - 1.0) / (ratio - 1.0)
    var height = (mx - base) * scale
    if mode == NN_CYCLIC_TRIANGULAR2:
        return base + height * (1.0 / (2.0 ** (cycle - 1.0)))
    if mode == NN_CYCLIC_EXP_RANGE:
        return base + height * (gamma ** Float64(it))
    return base + height


def _refuses(what: String, sched: Int, args: List[Float64]) raises:
    var refused = False
    try:
        nn_optim_admit(NN_OPT_NADAM, 0, 0.9, 0.999, 1e-8, 0.0, 0.004, sched, args)
    except:
        refused = True
    if not refused:
        _fail("admission took " + what)


def check_schedules() raises -> Int:
    var lr = Float32(0.1)
    var lr64 = Float64(lr)
    var n = 0
    # LinearLR(start_factor=0.25, end_factor=0.75, total_iters=4)
    var lin = _args(0.25, 0.75, 4.0)
    for e in range(7):  # small-loop(epochs)
        var f = 0.25 + (0.75 - 0.25) * Float64(min(4, e)) / 4.0
        _close("linear epoch " + String(e), Float64(nn_epoch_lr(NN_SCHED_LINEAR, lr, lin, e)), lr64 * f, 1e-6)
        n += 1
    # ConstantLR(factor=0.5, total_iters=3)
    var cf = _args(0.5, 3.0)
    for e in range(6):  # small-loop(epochs)
        var f = 0.5 if e < 3 else 1.0
        _close("constant_factor epoch " + String(e), Float64(nn_epoch_lr(NN_SCHED_CONSTANT_FACTOR, lr, cf, e)),
               lr64 * f, 1e-6)
        n += 1
    # PolynomialLR(total_iters=5, power=2)
    var po = _args(5.0, 2.0)
    for e in range(8):  # small-loop(epochs)
        var f = (1.0 - Float64(min(5, e)) / 5.0) ** 2.0
        _close("polynomial epoch " + String(e), Float64(nn_epoch_lr(NN_SCHED_POLYNOMIAL, lr, po, e)), lr64 * f,
               1e-6, 1e-12)
        n += 1
    # CyclicLR, every mode, base_lr given and base_lr = lr (-1)
    for mode in range(3):  # small-loop(the three modes)
        var cy = _args(0.01, 0.1, 3.0, 2.0, Float64(mode), 0.9)
        var rates = nn_step_lrs(NN_SCHED_CYCLIC, lr, cy, 1, 20)
        for k in range(20):  # small-loop(steps)
            _close("cyclic mode " + String(mode) + " step " + String(k + 1), Float64(rates[k]),
                   _torch_cyclic(k, 0.01, 0.1, 3.0, 2.0, mode, 0.9), 1e-6)
            n += 1
    var cy_lr = nn_step_lrs(NN_SCHED_CYCLIC, Float32(0.02), _args(-1.0, 0.1, 4.0, 4.0, Float64(NN_CYCLIC_TRIANGULAR), 1.0), 3, 6)
    for k in range(6):  # small-loop(steps)
        _close("cyclic base_lr=lr step " + String(k + 3), Float64(cy_lr[k]),
               _torch_cyclic(k + 2, Float64(Float32(0.02)), 0.1, 4.0, 4.0, NN_CYCLIC_TRIANGULAR, 1.0), 1e-6)
        n += 1
    # warmup_cosine: lr t / w for t <= w, then eta_min + (lr - eta_min)(1 + cos(pi (t - w) / (T - w))) / 2
    var wc = _args(3.0, 10.0, 0.001)
    var wr = nn_step_lrs(NN_SCHED_WARMUP_COSINE, lr, wc, 1, 14)
    for k in range(14):  # small-loop(steps)
        var t = k + 1
        var want: Float64
        if t <= 3:
            want = lr64 * Float64(t) / 3.0
        elif t >= 10:
            want = 0.001
        else:
            want = 0.001 + (lr64 - 0.001) * (1.0 + cos(_PI * Float64(t - 3) / 7.0)) / 2.0
        _close("warmup_cosine step " + String(t), Float64(wr[k]), want, 1e-6)
        n += 1
    # the admission refuses a bad argument of each
    _refuses("linear start_factor 0", NN_SCHED_LINEAR, _args(0.0, 1.0, 5.0))
    _refuses("constant_factor factor 2", NN_SCHED_CONSTANT_FACTOR, _args(2.0, 5.0))
    _refuses("polynomial total_iters 0", NN_SCHED_POLYNOMIAL, _args(0.0, 1.0))
    _refuses("cyclic max_lr 0", NN_SCHED_CYCLIC, _args(-1.0, 0.0, 10.0, 10.0, 0.0, 1.0))
    _refuses("cyclic mode 3", NN_SCHED_CYCLIC, _args(-1.0, 0.1, 10.0, 10.0, 3.0, 1.0))
    _refuses("warmup_cosine warmup >= total", NN_SCHED_WARMUP_COSINE, _args(5.0, 5.0, 0.0))
    var refused = False
    try:
        nn_train_admit(0.0, 0.0, 0)
    except:
        refused = True
    if not refused:
        _fail("admission took accumulation_steps 0")
    return n


# ---------------------------------------------------------------- tests
def test_nn_optim2_steps() raises:
    var cases = _step_cases()
    var n = len(cases)
    var failed = List[Int](length=n, fill=0)
    var host_words = List[List[Float32]](length=n, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    var cp = cases.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp, imm cp}:
        try:
            var host = HostExec()
            wp[unit] = run_step_case(host, cp[unit])
        except error:
            print("FAIL NN_OPTIM2 step", unit, error)
            fp[unit] = 1
    host_parallelize(task, n)
    for u in range(n):  # small-loop(failure flags)
        if failed[u] != 0:
            _fail("step case " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for k in range(n):  # driver-loop: over the step cases on the one device
            var dev = DeviceExec()
            same_words[DType.float32](host_words[k], run_step_case(dev, cases[k]), cases[k].name)
    _ = failed^
    _ = host_words^
    _ = cases^
    print("PASS NN_OPTIM2 steps", n)


def test_nn_optim2_train_lane() raises:
    var host = HostExec()
    var words = run_train_lane(host)
    comptime if not CPU_COLUMN_BUILD:
        var dev = DeviceExec()
        same_words[DType.float32](words, run_train_lane(dev), "train lane")
    print("PASS NN_OPTIM2 accumulation and clip")


def test_nn_optim2_schedules() raises:
    var n = check_schedules()
    print("PASS NN_OPTIM2 schedules", n, "values")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
