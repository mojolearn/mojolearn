# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  - unit 4 (lane scvi-3), autograd/special_api.mojo spf_csr_rows_into: a (5, 6) CSR matrix with a duplicate
    column (summed) and an empty row, its rows 2, 4, 0 through a row table and an order: the dense words exactly.
  - unit 5, spf_take_cols_into: columns 4 and 1 of a (3, 5) block, word for word.
  - unit 6, spf_ln_mean_into: the mean of 50 logistic-normal draws of two rows of three, against the host
    restatement (core/philox_neural.mojo neural_normal_at at index ((cell 50) + d) 3 + k, the tape's softmax body,
    the ascending sum times 1 / 50) word for word; each row sums to 1 within 1e-5.
  - one `SCVI_SAMPLERS <unit> digest` line over each unit's words.
Columns: the CPU column runs on HostExec; the device column runs units 1, 2, 4, 5 and 6 on DeviceExec too and
requires the host words.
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
from autograd.special_api import SpfCsr, spf_csr_rows_into, spf_take_cols_into, spf_ln_mean_into
from core.philox_neural import neural_normal_at
from checks.numerics import ftz, identical_sqrt, identical_div, identical_mul, identical_exp
from autograd.program_runtime import fit_schedule_value
from sequence.ops import FP, Args, OP_FILL
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD

comptime _UNITS = 7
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


def _put[E: Exec](mut ex: E, words: List[Float32]) raises -> FP:
    var buf = ex.alloc(len(words))
    ex.upload(buf, FP(unsafe_from_address=Int(words.unsafe_ptr())), len(words))
    _ = len(words)  # keep-alive past the upload
    return buf


def _get[E: Exec](mut ex: E, src: FP, n: Int) raises -> List[Float32]:
    var w = List[Float32](length=n, fill=Float32(0))
    ex.download(FP(unsafe_from_address=Int(w.unsafe_ptr())), src, n)
    return w^


def _i32_words(values: List[Int]) -> List[Float32]:
    var w = List[Float32]()
    for i in range(len(values)):  # small-loop(fixture index words)
        w.append(bitcast[DType.float32](Int32(values[i])))
    return w^


def run_csr_rows[E: Exec](mut ex: E) raises -> List[Float32]:
    # rows: 0 [1 at 0, 2 at 5], 1 [3 at 2], 2 [1.5 at 3, 4 at 1, 2 at 3 (a duplicate)], 3 empty, 4 [7 at 4]
    var indptr: List[Int] = [0, 2, 3, 6, 6, 7]
    var indices: List[Int] = [0, 5, 2, 3, 1, 3, 4]
    var data: List[Float32] = [1.0, 2.0, 3.0, 1.5, 4.0, 2.0, 7.0]
    var table: List[Float32] = [4.0, 0.0, 2.0]
    var order: List[Float32] = [2.0, 0.0, 1.0]
    var want: List[Float32] = [
        0.0, 4.0, 0.0, 3.5, 0.0, 0.0,   # order[0] = 2 -> table[2] = row 2 (1.5 + 2 at column 3)
        0.0, 0.0, 0.0, 0.0, 7.0, 0.0,   # order[1] = 0 -> table[0] = row 4
        1.0, 0.0, 0.0, 0.0, 0.0, 2.0,   # order[2] = 1 -> table[1] = row 0
    ]
    var ip = _put(ex, _i32_words(indptr))
    var ix = _put(ex, _i32_words(indices))
    var dv = _put(ex, data)
    var tb = _put(ex, table)
    var od = _put(ex, order)
    var dst = ex.alloc(18)
    spf_csr_rows_into(ex, SpfCsr(ip, ix, dv, 5, 6, 7), tb, 0, True, od, True, 0, 3, dst)
    var got = _get(ex, dst, 18)
    for i in range(18):  # small-loop(check words)
        _require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i]),
                 "csr rows word " + String(i) + ": " + String(got[i]) + " vs " + String(want[i]))
    # the plain form: rows 3 and 4 in order (no table, no order); row 3 is empty
    spf_csr_rows_into(ex, SpfCsr(ip, ix, dv, 5, 6, 7), tb, 0, False, od, False, 3, 2, dst)
    var plain = _get(ex, dst, 12)
    for i in range(12):  # small-loop(check words)
        _require(plain[i] == (Float32(7) if i == 10 else Float32(0)), "csr rows plain word " + String(i))
    ex.free(ip)
    ex.free(ix)
    ex.free(dv)
    ex.free(tb)
    ex.free(od)
    ex.free(dst)
    for i in range(12):  # small-loop(the digest's words)
        got.append(plain[i])
    return got^


def run_take_cols[E: Exec](mut ex: E) raises -> List[Float32]:
    var src = List[Float32]()
    for i in range(15):  # small-loop(fixture words)
        src.append(Float32(i) + Float32(0.25))
    var cols: List[Float32] = [4.0, 1.0]
    var sb = _put(ex, src)
    var cb = _put(ex, cols)
    var dst = ex.alloc(6)
    spf_take_cols_into(ex, sb, 5, cb, 2, 3, dst)
    var got = _get(ex, dst, 6)
    for r in range(3):  # small-loop(check rows)
        _require(got[2 * r] == src[5 * r + 4] and got[2 * r + 1] == src[5 * r + 1], "take cols row " + String(r))
    ex.free(sb)
    ex.free(cb)
    ex.free(dst)
    return got^


def _ln_oracle(q_m: List[Float32], q_v: List[Float32], rows: Int, k_dim: Int, draws: Int, first: Int,
               seed: UInt64, stream: Int) -> List[Float32]:
    """The host restatement of op_spf_ln_mean (module docstring, unit 6)."""
    var lo = UInt32(seed & UInt64(0xFFFFFFFF))
    var hi = UInt32(seed >> UInt64(32))
    var out = List[Float32](length=rows * k_dim, fill=Float32(0))
    var z = List[Float32](length=k_dim, fill=Float32(0))
    for r in range(rows):  # small-loop(oracle rows)
        var cell = first + r
        for d in range(draws):  # small-loop(oracle draws, ascending)
            var top = Float32(0)
            for k in range(k_dim):  # small-loop(oracle coordinates)
                var e = neural_normal_at(lo, hi, UInt32(stream), (cell * draws + d) * k_dim + k, Float32(0), Float32(1))
                var sd = ftz(identical_sqrt(ftz(q_v[r * k_dim + k])))
                z[k] = ftz(ftz(q_m[r * k_dim + k]) + ftz(identical_mul(sd, ftz(e))))
                top = z[k] if k == 0 else max(top, z[k])
            # the softmax written out (audit lane w530-t5a: not a call of core/lse_line.mojo, the body this oracle
            # checks): each exp(z - top) once, their sum in the fold32 order (slot k % 32 adds k ascending from +0.0,
            # then the slots' tree at offsets 16, 8, 4, 2, 1), then each exp over the sum
            var sl = List[Float32](length=32, fill=Float32(0))
            for k in range(k_dim):  # small-loop(oracle coordinates)
                z[k] = ftz(identical_exp(ftz(z[k] - top)))
                sl[k % 32] = ftz(sl[k % 32] + z[k])
            var off = 16
            while off >= 1:
                for l in range(off):  # small-loop(oracle tree level)
                    sl[l] = ftz(sl[l] + sl[l + off])
                off //= 2
            for k in range(k_dim):  # small-loop(oracle coordinates)
                z[k] = ftz(identical_div(z[k], sl[0]))
            for k in range(k_dim):  # small-loop(oracle sum)
                out[r * k_dim + k] = ftz(out[r * k_dim + k] + z[k])
    var inv = ftz(identical_div(Float32(1), Float32(draws)))
    for i in range(rows * k_dim):  # small-loop(oracle mean)
        out[i] = ftz(identical_mul(out[i], inv))
    return out^


def run_ln_mean[E: Exec](mut ex: E) raises -> List[Float32]:
    var q_m: List[Float32] = [0.5, -1.0, 2.0, 0.0, 0.25, -0.75]
    var q_v: List[Float32] = [1.0, 0.2, 0.05, 2.5, 0.01, 1.0]
    var mb = _put(ex, q_m)
    var vb = _put(ex, q_v)
    var dst = ex.alloc(6)
    var s1 = ex.alloc(6)
    var s2 = ex.alloc(6)
    spf_ln_mean_into(ex, mb, vb, 2, 3, 50, 7, UInt64(21), 0x4C4E, dst, s1, s2)
    var got = _get(ex, dst, 6)
    var want = _ln_oracle(q_m, q_v, 2, 3, 50, 7, UInt64(21), 0x4C4E)
    for i in range(6):  # small-loop(check words)
        _require(bitcast[DType.uint32](got[i]) == bitcast[DType.uint32](want[i]),
                 "ln mean word " + String(i) + ": " + String(got[i]) + " vs " + String(want[i]))
    for r in range(2):  # small-loop(check rows)
        var total = Float64(got[3 * r]) + Float64(got[3 * r + 1]) + Float64(got[3 * r + 2])
        _require(abs(total - 1.0) <= 1e-5, "ln mean row " + String(r) + " sums to " + String(total))
    ex.free(mb)
    ex.free(vb)
    ex.free(dst)
    ex.free(s1)
    ex.free(s2)
    return got^


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    var w: List[Float32]
    if unit == 0:
        w = run_scalars()
    elif unit == 1:
        w = run_gamma(ex)
    elif unit == 2:
        w = run_poisson(ex)
    elif unit == 3:
        w = run_schedule()
    elif unit == 4:
        w = run_csr_rows(ex)
    elif unit == 5:
        w = run_take_cols(ex)
    else:
        w = run_ln_mean(ex)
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
        var device_units: List[Int] = [1, 2, 4, 5, 6]
        for which in range(len(device_units)):  # driver-loop: over the executor units on the one device
            var unit = device_units[which]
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
