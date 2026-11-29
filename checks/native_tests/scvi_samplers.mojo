# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Lane scvi-2 (2026-11-29): the shared special scalars, the count samplers and Program.fit's schedule word.

One test, test_scvi_samplers, runs four independent units across host cores (each on its own HostExec):
  - unit 0, core/special_scalar.mojo against float64 references at 0.5, 1, 2, 3.5, 7.5, 40: lgamma within 4e-6
    absolute plus 4e-7 relative, digamma within 2e-6 absolute plus 1e-6 relative, trigamma within 2e-6 absolute
    plus 2e-6 relative; the `_pos` and checked forms give the same words on (0, inf); the decomposition and
    preprocessing families' entries (x_decomp/cells.mojo lgamma / digamma, x_prep lgammaf / digammaf) give the
    checked form's words, and 0 for x <= 0 in the decomposition family.
  - unit 1, gamma_sample: 4096 draws at (alpha, rate) = (0.4, 2), (3, 0.5) and (40, 1) have means within 5 % and
    variances within 15 % of alpha / rate and alpha / rate^2; the same (seed, counter) gives the same words.
  - unit 2, poisson_sample: 4096 draws at rates 0.5, 4 (inversion), 25 and 400 (PTRS) are whole numbers >= 0 with
    means within 4 % and variances within 12 % of the rate; rate 0 gives 0.
  - unit 3, autograd/program_runtime.mojo fit_schedule_value: scvi-tools' _compute_kl_weight at epochs 0, 1, 399,
    400 and 1000 of a 400-epoch warm-up from 0 to 1 (0, 0.0025, 0.9975, 1, 1) and with warm-up 0 (always 1).
  - one `SCVI_SAMPLERS <unit> digest` line over each unit's words.
Columns: the CPU column runs on HostExec; the device column runs units 1 and 2 on DeviceExec too and requires the
host words.
"""
from std.math import log, lgamma as lgamma64
from std.memory import bitcast
from std.testing import TestSuite
from core.host_parallel import host_parallelize
from core.special_scalar import (
    special_lgamma, special_digamma, special_trigamma, special_lgamma_pos, special_digamma_pos,
)
from x_decomp.cells import lgamma as decomp_lgamma, digamma as decomp_digamma
from x_prep.stats import lgammaf
from x_prep.mutual_info import digammaf
from autograd.tape import Tape
from autograd.rankn import ShapeN
from autograd.special_api import spf_gamma_sample, spf_poisson_sample
from autograd.program_runtime import fit_schedule_value
from sequence.ops import FP, Args, OP_FILL
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD

comptime _UNITS = 4
comptime _N = 4096


def _fail(message: String) raises:
    print("FAIL SCVI_SAMPLERS", message)
    raise Error(message)


def _require(ok: Bool, message: String) raises:
    if not ok:
        _fail(message)


def _digest(words: List[Float32]) -> UInt64:
    var d = UInt64(1469598103934665603)
    for i in range(len(words)):  # small-loop(check digest): fixture-sized, no product work
        d = (d ^ UInt64(bitcast[DType.uint32](words[i]))) * UInt64(1099511628211)
    return d


def _close(name: String, got: Float32, want: Float64, abs_tol: Float64, rel_tol: Float64) raises:
    var g = Float64(got)
    if abs(g - want) > abs_tol + rel_tol * abs(want):
        _fail(name + ": got " + String(g) + ", want " + String(want))


def _digamma64(x_in: Float64) -> Float64:
    var x = x_in
    var acc = 0.0
    while x < 10.0:  # small-loop(float64 oracle recurrence, at most ten steps)
        acc -= 1.0 / x
        x += 1.0
    var i2 = 1.0 / (x * x)
    return acc + log(x) - 0.5 / x - i2 * (1.0 / 12.0 - i2 * (1.0 / 120.0 - i2 * (1.0 / 252.0 - i2 / 240.0)))


def _trigamma64(x_in: Float64) -> Float64:
    var x = x_in
    var acc = 0.0
    while x < 10.0:  # small-loop(float64 oracle recurrence, at most ten steps)
        acc += 1.0 / (x * x)
        x += 1.0
    var i = 1.0 / x
    var i2 = i * i
    return acc + i + 0.5 * i2 + i * i2 * (1.0 / 6.0 - i2 * (1.0 / 30.0 - i2 * (1.0 / 42.0 - i2 / 30.0)))


def run_scalars() raises -> List[Float32]:
    var pts: List[Float64] = [0.5, 1.0, 2.0, 3.5, 7.5, 40.0]
    var out = List[Float32]()
    for k in range(len(pts)):  # small-loop(six check points)
        var x = Float32(pts[k])
        var lg = special_lgamma(x)
        var dg = special_digamma(x)
        var tg = special_trigamma(x)
        _close("lgamma(" + String(pts[k]) + ")", lg, lgamma64(pts[k]), 4e-6, 4e-7)
        _close("digamma(" + String(pts[k]) + ")", dg, _digamma64(pts[k]), 2e-6, 1e-6)
        _close("trigamma(" + String(pts[k]) + ")", tg, _trigamma64(pts[k]), 2e-6, 2e-6)
        _require(special_lgamma_pos(x) == lg and special_digamma_pos(x) == dg, "the _pos and checked forms differ")
        _require(decomp_lgamma(x) == lg and decomp_digamma(x) == dg, "the decomposition family's entries differ")
        _require(lgammaf(x) == lg and digammaf(x) == dg, "the preprocessing family's entries differ")
        out.append(lg)
        out.append(dg)
        out.append(tg)
    _require(decomp_lgamma(Float32(0)) == Float32(0) and decomp_digamma(Float32(-1)) == Float32(0),
             "the decomposition family's domain guard (x <= 0 gives 0) moved")
    return out^


def _moments(words: List[Float32]) -> Tuple[Float64, Float64]:
    var s = 0.0
    for i in range(len(words)):  # small-loop(check moments over the fixture's draws)
        s += Float64(words[i])
    var m = s / Float64(len(words))
    var v = 0.0
    for i in range(len(words)):  # small-loop(check moments over the fixture's draws)
        v += (Float64(words[i]) - m) * (Float64(words[i]) - m)
    return (m, v / Float64(len(words)))


def _filled[E: Exec](mut tape: Tape, mut ex: E, value: Float32) raises -> FP:
    var buf = ex.alloc(_N)
    var a = Args()
    a.p0 = buf
    a.f0 = value
    ex.launch[OP_FILL](a, _N)
    return buf


def _read[E: Exec](mut ex: E, src: FP) raises -> List[Float32]:
    var w = List[Float32](length=_N, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(w.unsafe_ptr())), src, _N)
    return w^


def run_gamma[E: Exec](mut ex: E) raises -> List[Float32]:
    var alphas: List[Float32] = [0.4, 3.0, 40.0]
    var rates: List[Float32] = [2.0, 0.5, 1.0]
    var out = List[Float32]()
    var tape = Tape()
    tape.no_grad()
    for k in range(3):  # small-loop(three settings)
        var ab = _filled(tape, ex, alphas[k])
        var rb = _filled(tape, ex, rates[k])
        var at = tape.variable_nd(ex, ab, ShapeN.matrix(_N, 1), False)
        var rt = tape.variable_nd(ex, rb, ShapeN.matrix(_N, 1), False)
        var d1 = _read(ex, tape.value_of(ex, spf_gamma_sample(tape, ex, at, rt, UInt64(9), 1)))
        var d2 = _read(ex, tape.value_of(ex, spf_gamma_sample(tape, ex, at, rt, UInt64(9), 1)))
        for i in range(_N):  # small-loop(check draws)
            _require(d1[i] == d2[i], "gamma_sample: the same (seed, counter) drew other words")
        var mv = _moments(d1)
        var mean = Float64(alphas[k]) / Float64(rates[k])
        var var_ = mean / Float64(rates[k])
        _require(abs(mv[0] - mean) <= 0.05 * mean, "gamma_sample mean " + String(mv[0]) + " vs " + String(mean))
        _require(abs(mv[1] - var_) <= 0.15 * var_, "gamma_sample variance " + String(mv[1]) + " vs " + String(var_))
        for i in range(16):  # small-loop(the digest's sample of the draws)
            out.append(d1[i])
        ex.free(ab)
        ex.free(rb)
        tape.reset()
    return out^


def run_poisson[E: Exec](mut ex: E) raises -> List[Float32]:
    var rates: List[Float32] = [0.5, 4.0, 25.0, 400.0, 0.0]
    var out = List[Float32]()
    var tape = Tape()
    tape.no_grad()
    for k in range(len(rates)):  # small-loop(five rates)
        var rb = _filled(tape, ex, rates[k])
        var rt = tape.variable_nd(ex, rb, ShapeN.matrix(_N, 1), False)
        var d = _read(ex, tape.value_of(ex, spf_poisson_sample(tape, ex, rt, UInt64(5), 2)))
        for i in range(_N):  # small-loop(check draws)
            _require(d[i] >= Float32(0) and Float32(Int(d[i])) == d[i], "poisson_sample: not a whole count")
        var mv = _moments(d)
        var lam = Float64(rates[k])
        if lam == 0.0:
            _require(mv[0] == 0.0, "poisson_sample: rate 0 gave a count")
        else:
            _require(abs(mv[0] - lam) <= 0.04 * lam, "poisson_sample mean " + String(mv[0]) + " vs " + String(lam))
            _require(abs(mv[1] - lam) <= 0.12 * lam, "poisson_sample variance " + String(mv[1]) + " vs " + String(lam))
        for i in range(16):  # small-loop(the digest's sample of the draws)
            out.append(d[i])
        ex.free(rb)
        tape.reset()
    return out^


def run_schedule() raises -> List[Float32]:
    var us: List[Int] = [0, 1, 399, 400, 1000]
    var want: List[Float32] = [0.0, 0.0025, 0.9975, 1.0, 1.0]
    var out = List[Float32]()
    for k in range(len(us)):  # small-loop(five clocks)
        var v = fit_schedule_value(0.0, 1.0, 400, us[k])
        _require(v == want[k], "schedule at " + String(us[k]) + ": " + String(v))
        out.append(v)
    _require(fit_schedule_value(0.0, 1.0, 0, 0) == Float32(1), "a zero warm-up is the end value")
    return out^


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    var w: List[Float32]
    if unit == 0:
        w = run_scalars()
    elif unit == 1:
        w = run_gamma(ex)
    elif unit == 2:
        w = run_poisson(ex)
    else:
        w = run_schedule()
    print("SCVI_SAMPLERS", unit, _digest(w))
    return w^


def test_scvi_samplers() raises:
    var failed = List[Int](length=_UNITS, fill=0)
    var host_words = List[List[Float32]](length=_UNITS, fill=List[Float32]())
    var fp = failed.unsafe_ptr()
    var wp = host_words.unsafe_ptr()
    def task(unit: Int) {imm fp, imm wp}:
        try:
            var host = HostExec()
            wp[unit] = _run_unit(host, unit)
        except error:
            print("FAIL SCVI_SAMPLERS unit", unit, error)
            fp[unit] = 1
    host_parallelize(task, _UNITS)
    for u in range(_UNITS):  # small-loop(_UNITS: failure flags)
        if failed[u] != 0:
            _fail("unit " + String(u) + " failed on the host column")
    comptime if not CPU_COLUMN_BUILD:
        for unit in range(1, 3):  # driver-loop: over the sampler units on the one device
            var dev = DeviceExec()
            var dw = _run_unit(dev, unit)
            if len(dw) != len(host_words[unit]):
                _fail("unit " + String(unit) + ": host and device word counts differ")
            for i in range(len(dw)):  # small-loop(compare words)
                if bitcast[DType.uint32](dw[i]) != bitcast[DType.uint32](host_words[unit][i]):
                    _fail("unit " + String(unit) + " host vs device word " + String(i))
    _ = failed^
    _ = host_words^
    print("PASS SCVI_SAMPLERS units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
