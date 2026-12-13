# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The special-function family of lane scvi-1 (2026-11-29): autograd/special_fn.mojo's bodies through the tape ops
of autograd/special_api.mojo and their rules (SpecialRules, reached from ImportRules).

One test, test_special_fn, runs five independent units across host cores (each on its own HostExec):
  - unit 0, lgamma and digamma at known values (0.001, 0.5, 1, 2, 3, 7.5, 10, 100) against their closed forms or
    tabulated float64 values; lgamma(0) = inf, digamma(0) = -inf, lgamma(-1) and digamma(NaN) NaN. This unit
    states the FP32 accuracy: lgamma within 4e-6 absolute plus 4e-7 relative, digamma within 2e-6 absolute plus
    1e-6 relative.
  - unit 1, the gradients: d lgamma = digamma and d digamma = trigamma at the same points (trigamma against
    pi^2 / 6, pi^2 / 2 and pi^2 / 6 - sum_{k<10} 1/k^2 and a float64 series elsewhere).
  - unit 2, nb_log_prob, zinb_log_prob (zero and positive counts) and poisson_log_prob of a (3, 4) block against
    a float64 oracle written here from the scvi-tools formulas; their gradients against the float64 analytic
    derivatives and central differences of the oracle.
  - unit 3, randn_like: the same (seed, counter) gives the same words, another counter other words; 4096 draws
    have mean within 0.08 of 0 and variance within 0.12 of 1; the draw takes no gradient.
  - unit 4, the refusals in words (operands of another shape, a wrong operand count, a counter of 2^32, an eps
    of 1).
  - one `SPECIAL_FN <unit> digest` line over each unit's words.

Columns: the CPU column runs on HostExec. The device column runs each unit on DeviceExec AND HostExec and requires
the same words.
"""
from std.math import log, exp, sqrt
from std.memory import bitcast
from std.testing import TestSuite
from core.host_parallel import host_parallelize
from autograd.tape import Tape, Tensor
from autograd.ops import AXIS_ALL
from autograd.import_api import ImportRules
from autograd.special_fn import SPF_LGAMMA, SPF_DIGAMMA, SPF_NB, SPF_ZINB, SPF_POISSON
from autograd.special_api import spf_unary, spf_randn_like, spf_count_log_prob, SPF_EPS_DEFAULT
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD

comptime _UNITS = 5
comptime _PI: Float64 = 3.141592653589793
comptime _EULER: Float64 = 0.5772156649015329


def _fail(message: String) raises:
    print("FAIL SPECIAL_FN", message)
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


def _close(name: String, got: Float32, want: Float64, abs_tol: Float64, rel_tol: Float64) raises:
    if not (abs(Float64(got) - want) <= abs_tol + rel_tol * abs(want)):
        _fail(name + ": " + String(got) + ", want " + String(want))


# ---------------------------------------------------------------- float64 oracles (independent of the bodies)
def _lgamma64(x_in: Float64) -> Float64:
    """log Gamma(x), x > 0: the recurrence to 15 (logs of the factors), Stirling to 1/(1680 z^7)."""
    var x = x_in
    var shift = 0.0
    while x < 15.0:  # small-loop(oracle): at most fifteen terms
        shift += log(x)
        x += 1.0
    var inv = 1.0 / x
    var inv2 = inv * inv
    var series = inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
    return (x - 0.5) * log(x) - x + 0.5 * log(2.0 * _PI) + series - shift


def _digamma64(x_in: Float64) -> Float64:
    var x = x_in
    var acc = 0.0
    while x < 15.0:  # small-loop(oracle)
        acc -= 1.0 / x
        x += 1.0
    var inv = 1.0 / x
    var inv2 = inv * inv
    var tail = inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0)))
    return acc + log(x) - 0.5 * inv - tail


def _trigamma64(x_in: Float64) -> Float64:
    var x = x_in
    var acc = 0.0
    while x < 15.0:  # small-loop(oracle)
        acc += 1.0 / (x * x)
        x += 1.0
    var inv = 1.0 / x
    var inv2 = inv * inv
    return acc + inv * (1.0 + inv * (0.5 + inv * (1.0 / 6.0 + inv2 * (-1.0 / 30.0 + inv2 * (1.0 / 42.0 - inv2 / 30.0)))))


def _softplus64(v: Float64) -> Float64:
    if v > 30.0:
        return v
    return log(1.0 + exp(v))


def _count64(kind: Int, x: Float64, mu: Float64, theta: Float64, pi: Float64, eps: Float64) -> Float64:
    """scvi-tools log_nb_positive / log_zinb_positive and torch's Poisson log_prob, in float64."""
    if kind == SPF_POISSON:
        var lp = 0.0 if x == 0.0 else x * log(mu)
        return lp - mu - _lgamma64(x + 1.0)
    var lte = log(theta + eps)
    var ltme = log(theta + mu + eps)
    var lg = _lgamma64(x + theta) - _lgamma64(theta) - _lgamma64(x + 1.0)
    if kind == SPF_NB:
        return theta * (lte - ltme) + x * (log(mu + eps) - ltme) + lg
    var s = _softplus64(-pi)
    var a = -pi + theta * (lte - ltme)
    if x < eps:
        return _softplus64(a) - s
    return -s + a + x * (log(mu + eps) - ltme) + lg


# ---------------------------------------------------------------- unit 0: lgamma, digamma values
def _points() -> List[Float32]:
    var p: List[Float32] = [0.001, 0.5, 1.0, 2.0, 3.0, 7.5, 10.0, 100.0]
    return p^


def _lgamma_table() -> List[Float64]:
    var t: List[Float64] = [6.907178885383853, 0.5723649429247001, 0.0, 0.0, 0.6931471805599453,
                            7.534364236758733, 12.801827480081469, 359.1342053695754]
    return t^


def _digamma_table() -> List[Float64]:
    var t: List[Float64] = [-1000.5755719318103, -_EULER - 2.0 * log(Float64(2.0)), -_EULER, 1.0 - _EULER,
                            1.5 - _EULER, 1.946757484245, 2.251752589066721, 4.600161852738087]
    return t^


def run_values[E: Exec](mut ex: E) raises -> List[Float32]:
    var p = _points()
    var tape = Tape()
    var xt = tape.tensor(ex, p, 1, len(p), False)
    var lg = tape.values(ex, spf_unary(tape, ex, xt, SPF_LGAMMA))
    var dg = tape.values(ex, spf_unary(tape, ex, xt, SPF_DIGAMMA))
    var lt = _lgamma_table()
    var dt = _digamma_table()
    for i in range(len(p)):  # small-loop(fixture)
        _close("lgamma(" + String(p[i]) + ")", lg[i], lt[i], 4.0e-6, 4.0e-7)
        _close("lgamma(" + String(p[i]) + ") against the float64 oracle", lg[i], _lgamma64(Float64(p[i])),
               4.0e-6, 4.0e-7)
        _close("digamma(" + String(p[i]) + ")", dg[i], dt[i], 2.0e-6, 1.0e-6)
        _close("digamma(" + String(p[i]) + ") against the float64 oracle", dg[i], _digamma64(Float64(p[i])),
               2.0e-6, 1.0e-6)
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var edges: List[Float32] = [0.0, -1.0, nan]
    var et = tape.tensor(ex, edges, 1, 3, False)
    var le = tape.values(ex, spf_unary(tape, ex, et, SPF_LGAMMA))
    var de = tape.values(ex, spf_unary(tape, ex, et, SPF_DIGAMMA))
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    _require(le[0] == inf, "lgamma(0) is " + String(le[0]) + ", want inf")
    _require(de[0] == -inf, "digamma(0) is " + String(de[0]) + ", want -inf")
    _require(le[1] != le[1] and de[1] != de[1], "lgamma(-1) and digamma(-1) must be NaN")
    _require(le[2] != le[2] and de[2] != de[2], "lgamma(NaN) and digamma(NaN) must be NaN")
    tape.release(ex)
    var words = lg^
    words.extend(dg^)
    words.extend(le^)
    words.extend(de^)
    return words^


# ---------------------------------------------------------------- unit 1: gradients
def run_grads[E: Exec](mut ex: E) raises -> List[Float32]:
    var p = _points()
    var n = len(p)
    var w: List[Float32] = [1.0, -0.5, 2.0, 0.25, -1.0, 0.75, 1.5, -2.0]
    var tape = Tape()
    var xt = tape.tensor(ex, p, 1, n, True)
    var wt = tape.tensor(ex, w, 1, n, False)
    var lgl = tape.sum(ex, tape.multiply(ex, spf_unary(tape, ex, xt, SPF_LGAMMA), wt), AXIS_ALL)
    tape.backward_scalar_with_rules(ex, lgl, ImportRules())
    var gl = tape.gradients(ex, xt)
    tape.release(ex)
    var tape2 = Tape()
    var xt2 = tape2.tensor(ex, p, 1, n, True)
    var wt2 = tape2.tensor(ex, w, 1, n, False)
    var dgl = tape2.sum(ex, tape2.multiply(ex, spf_unary(tape2, ex, xt2, SPF_DIGAMMA), wt2), AXIS_ALL)
    tape2.backward_scalar_with_rules(ex, dgl, ImportRules())
    var gd = tape2.gradients(ex, xt2)
    tape2.release(ex)
    var dt = _digamma_table()
    for i in range(n):  # small-loop(fixture)
        var wi = Float64(w[i])
        _close("d lgamma at " + String(p[i]), gl[i], wi * dt[i], 2.0e-6 * abs(wi), 1.0e-6)
        _close("d digamma at " + String(p[i]), gd[i], wi * _trigamma64(Float64(p[i])), 2.0e-6 * abs(wi), 2.0e-6)
    _close("trigamma(1)", gd[2], 2.0 * _PI * _PI / 6.0, 4.0e-6, 2.0e-6)
    _close("trigamma(0.5)", gd[1], -0.5 * _PI * _PI / 2.0, 4.0e-6, 2.0e-6)
    _close("trigamma(10)", gd[6], 1.5 * 0.1051663356816856, 4.0e-6, 2.0e-6)
    var words = gl^
    words.extend(gd^)
    return words^


# ---------------------------------------------------------------- unit 2: count log-likelihoods
def _counts() -> List[Float32]:
    var c: List[Float32] = [0.0, 0.0, 1.0, 3.0, 7.0, 20.0, 150.0, 0.0, 2.0, 5.0, 0.0, 1.0]
    return c^


def _mus() -> List[Float32]:
    var c: List[Float32] = [0.1, 2.5, 1.0, 4.0, 6.5, 18.0, 120.0, 0.5, 0.3, 9.0, 30.0, 0.05]
    return c^


def _thetas() -> List[Float32]:
    var c: List[Float32] = [0.05, 1.0, 10.0, 0.5, 2.0, 3.5, 0.8, 7.0, 0.2, 1.5, 4.0, 0.3]
    return c^


def _pis() -> List[Float32]:
    var c: List[Float32] = [-3.0, 0.5, -1.0, 2.0, -0.25, 1.0, -2.0, 0.0, 1.5, -1.5, -0.5, 0.75]
    return c^


def _count_case[E: Exec](mut ex: E, kind: Int, mut words: List[Float32]) raises:
    var xs = _counts()
    var ms = _mus()
    var ts = _thetas()
    var ps = _pis()
    var ws: List[Float32] = [1.0, -1.0, 0.5, 2.0, -0.5, 1.0, 0.25, -2.0, 1.5, -1.0, 0.75, 1.0]
    var tape = Tape()
    var xt = tape.tensor(ex, xs, 3, 4, False)
    var mt = tape.tensor(ex, ms, 3, 4, True)
    var tt = tape.tensor(ex, ts, 3, 4, True)
    var pt = tape.tensor(ex, ps, 3, 4, True)
    var wt = tape.tensor(ex, ws, 3, 4, False)
    var ops = List[Tensor]()
    ops.append(xt)
    ops.append(mt)
    if kind != SPF_POISSON:
        ops.append(tt)
    if kind == SPF_ZINB:
        ops.append(pt)
    var eps = SPF_EPS_DEFAULT if kind != SPF_POISSON else Float32(0)
    var l = spf_count_log_prob(tape, ex, kind, ops, eps)
    var lv = tape.values(ex, l)
    var loss = tape.sum(ex, tape.multiply(ex, l, wt), AXIS_ALL)
    tape.backward_scalar_with_rules(ex, loss, ImportRules())
    var gm = tape.gradients(ex, mt)
    var gt = List[Float32](length=12, fill=Float32(0))
    var gp = List[Float32](length=12, fill=Float32(0))
    if kind != SPF_POISSON:
        gt = tape.gradients(ex, tt)
    if kind == SPF_ZINB:
        gp = tape.gradients(ex, pt)
    tape.release(ex)
    var e64 = Float64(eps)
    var name = String("nb") if kind == SPF_NB else (String("zinb") if kind == SPF_ZINB else String("poisson"))
    for i in range(12):  # small-loop(fixture)
        var x = Float64(xs[i])
        var m = Float64(ms[i])
        var t = Float64(ts[i])
        var q = Float64(ps[i])
        var want = _count64(kind, x, m, t, q, e64)
        # the lgammas of counts up to 150 cancel: an absolute error of a few ulps (6e-5) of lgamma(150 + theta) ~ 600
        _close(name + " log-likelihood " + String(i), lv[i], want, 1.0e-3, 2.0e-6)
        var h = 1.0e-5
        var w = Float64(ws[i])
        var dm = (_count64(kind, x, m + h, t, q, e64) - _count64(kind, x, m - h, t, q, e64)) / (2.0 * h)
        _close(name + " d mu " + String(i), gm[i], w * dm, 2.0e-4 * abs(w), 1.0e-4)
        if kind != SPF_POISSON:
            var ht = 1.0e-5 * (1.0 + t)
            var dtt = (_count64(kind, x, m, t + ht, q, e64) - _count64(kind, x, m, t - ht, q, e64)) / (2.0 * ht)
            _close(name + " d theta " + String(i), gt[i], w * dtt, 5.0e-4 * abs(w), 2.0e-4)
        if kind == SPF_ZINB:
            var dp = (_count64(kind, x, m, t, q + h, e64) - _count64(kind, x, m, t, q - h, e64)) / (2.0 * h)
            _close(name + " d pi " + String(i), gp[i], w * dp, 2.0e-5 * abs(w), 1.0e-4)
    words.extend(lv^)
    words.extend(gm^)
    words.extend(gt^)
    words.extend(gp^)


def run_counts[E: Exec](mut ex: E) raises -> List[Float32]:
    var words = List[Float32]()
    _count_case(ex, SPF_NB, words)
    _count_case(ex, SPF_ZINB, words)
    _count_case(ex, SPF_POISSON, words)
    return words^


# ---------------------------------------------------------------- unit 3: randn_like
def run_randn[E: Exec](mut ex: E) raises -> List[Float32]:
    var tape = Tape()
    var shape_src = tape.tensor(ex, List[Float32](length=4096, fill=Float32(3.0)), 64, 64, False)
    var a = tape.values(ex, spf_randn_like(tape, ex, shape_src, UInt64(7), 0))
    var b = tape.values(ex, spf_randn_like(tape, ex, shape_src, UInt64(7), 0))
    var c = tape.values(ex, spf_randn_like(tape, ex, shape_src, UInt64(7), 1))
    var r = spf_randn_like(tape, ex, shape_src, UInt64(7), 2)
    _require(not tape.requires_grad(r), "randn_like must take no gradient")
    _same_words("randn_like at one (seed, counter)", a, b)
    var moved = 0
    var mean = 0.0
    for i in range(len(a)):  # small-loop(fixture)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](c[i]):
            moved += 1
        mean += Float64(a[i])
    mean /= Float64(len(a))
    var var_ = 0.0
    for i in range(len(a)):  # small-loop(fixture)
        var d = Float64(a[i]) - mean
        var_ += d * d
    var_ /= Float64(len(a))
    _require(moved > 4000, "randn_like: another counter moved only " + String(moved) + " of 4096 words")
    _require(abs(mean) < 0.08, "randn_like: the mean of 4096 draws is " + String(mean))
    _require(abs(var_ - 1.0) < 0.12, "randn_like: the variance of 4096 draws is " + String(var_))
    tape.release(ex)
    var words = List[Float32]()
    for i in range(64):  # small-loop(fixture): the first words of both streams
        words.append(a[i])
        words.append(c[i])
    return words^


# ---------------------------------------------------------------- unit 4: refusals
def _refused(what: String, err: String, want: String) raises:
    if want not in err:
        _fail(what + ": the refusal reads '" + err + "', want '" + want + "'")


def run_refusals[E: Exec](mut ex: E) raises -> List[Float32]:
    var tape = Tape()
    var x = tape.tensor(ex, _counts(), 3, 4, False)
    var m = tape.tensor(ex, _mus(), 3, 4, False)
    var row = tape.tensor(ex, List[Float32](length=4, fill=Float32(1.0)), 1, 4, False)
    var bad = List[Tensor]()
    bad.append(x)
    bad.append(m)
    bad.append(row)
    try:
        _ = spf_count_log_prob(tape, ex, SPF_NB, bad, SPF_EPS_DEFAULT)
        _fail("a theta of another shape was not refused")
    except e:
        _refused("nb shape", String(e), "nb_log_prob: every operand must have x's shape")
    var two = List[Tensor]()
    two.append(x)
    two.append(m)
    try:
        _ = spf_count_log_prob(tape, ex, SPF_ZINB, two, SPF_EPS_DEFAULT)
        _fail("zinb with two operands was not refused")
    except e:
        _refused("zinb count", String(e), "zinb_log_prob takes 4 tensors, got 2")
    try:
        _ = spf_count_log_prob(tape, ex, SPF_POISSON, two, Float32(1.0))
        _fail("an eps of 1 was not refused")
    except e:
        _refused("eps", String(e), "poisson_log_prob: eps must be in [0, 1)")
    try:
        _ = spf_randn_like(tape, ex, x, UInt64(0), 1 << 32)
        _fail("a counter of 2^32 was not refused")
    except e:
        _refused("counter", String(e), "randn_like: counter must be in [0, 2^32)")
    tape.release(ex)
    return List[Float32](length=1, fill=Float32(1.0))


def _run_unit[E: Exec](mut ex: E, unit: Int) raises -> List[Float32]:
    var words: List[Float32]
    if unit == 0:
        words = run_values(ex)
    elif unit == 1:
        words = run_grads(ex)
    elif unit == 2:
        words = run_counts(ex)
    elif unit == 3:
        words = run_randn(ex)
    else:
        words = run_refusals(ex)
    print("SPECIAL_FN unit", unit, "digest", _digest(words))
    return words^


def test_special_fn() raises:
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
            print("FAIL SPECIAL_FN unit", unit, error)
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
    print("PASS SPECIAL_FN units", _UNITS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
