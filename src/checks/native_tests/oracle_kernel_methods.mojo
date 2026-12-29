# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The kernel methods against their pinned reference fixtures (lane oracle-G5b, 2026-12-04).

`KernelRidge` and `Nystroem` each have one file under checks/oracle_fixtures/kernel_methods/ (written once, offline,
by tools/oracle/gen_kernel_methods.py from scikit-learn 1.9.1; the family's words are in its docstring). Each case
runs the host column's native bodies the host descriptor entry (kernel_methods/descriptor_host.mojo
`km_host_operation`, operations 0, 1, 8 and 10) runs through kernel_methods/host/km_host_impl.mojo:

    KernelRidge   kmh_kernel_ridge_fit (the weights as the entry makes them: `kmh_sqrt_weights` of the float64
                  sample weights; alpha rounded to float32 as the entry hands it), kmh_kernel_ridge_predict
    Nystroem      kmh_nystroem_fit with n_components = n_samples (seed 0), kmh_nystroem_transform of the held-out
                  rows and of X; the Gram transform(Xh) transform(X)^T against scikit-learn's kernel K(Xh, X)

Each file is an independent unit across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_kernel_methods.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from std.math import cos, exp, sqrt
from kernel_methods.host.km_host_oracle import (
    kmh_kernel_ridge_fit, kmh_kernel_ridge_predict, kmh_nystroem_fit, kmh_nystroem_transform, kmh_rbf_sampler_fit,
    kmh_rbf_sampler_transform,
)
from kernel_methods.host.km_host_impl import kmh_sqrt_weights

#: One file per public name of the family.
comptime KERNEL_METHODS_ORACLE_FILES = 2


def _krr(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var t = c.word("T", 1)
    var m = c.word("M", 0)
    var kernel = c.word("KERNEL", 0)
    var degree = c.word("DEGREE", 3)
    var gamma = c.real("GAMMA", 1.0)
    var coef0 = c.real("COEF0", 1.0)
    var sw = List[Float32]()
    if c.word("WEIGHTED", 0) != 0:
        var w = c.ins[3].wide.copy()
        sw = kmh_sqrt_weights(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(w.unsafe_ptr())), n)
        _ = len(w)  # alive past the read
    var info = 0
    var dual = kmh_kernel_ridge_fit(c.ins[0].words, c.ins[1].words, n, d, t, kernel, degree, gamma, coef0,
        Float32(c.real("ALPHA", 1.0)), sw, info, List[Float32]())
    if info != 0:
        raise Error("KernelRidge fixture: the matrix did not factor (info " + String(info) + ")")
    var pred = kmh_kernel_ridge_predict(c.ins[0].words, dual, n, d, t, kernel, degree, gamma, coef0, c.ins[2].words,
        m)
    var out = List[List[Float64]]()
    out.append(widen(dual))
    out.append(widen(pred))
    return out^


def _nystroem_gram(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var d = c.word("D", 0)
    var m = c.word("M", 0)
    var kernel = c.word("KERNEL", 2)
    var degree = c.word("DEGREE", 3)
    var gamma = c.real("GAMMA", 1.0)
    var coef0 = c.real("COEF0", 1.0)
    var model = kmh_nystroem_fit(c.ins[0].words, n, d, kernel, degree, gamma, coef0, n, UInt64(0))
    var zh = kmh_nystroem_transform(model.components, model.normalization, n, d, kernel, degree, gamma, coef0,
        c.ins[1].words, m)
    var zx = kmh_nystroem_transform(model.components, model.normalization, n, d, kernel, degree, gamma, coef0,
        c.ins[0].words, n)
    var gram = List[Float64](length=m * n, fill=0.0)
    for i in range(m):  # small-loop(oracle: the held-out rows)
        for j in range(n):  # small-loop(oracle: the fitted rows)
            var acc = 0.0
            for k in range(n):  # small-loop(oracle: the n_components features, float64 dot)
                acc += Float64(zh[i * n + k]) * Float64(zx[j * n + k])
            gram[i * n + j] = acc
    var out = List[List[Float64]]()
    out.append(gram^)
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "KM_OP_KRR":
        return _krr(c)
    if c.op == "KM_OP_NYSTROEM_GRAM":
        return _nystroem_gram(c)
    raise Error("unknown kernel methods operation " + c.op)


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


def _km_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("kernel_methods")
    var fx = oracle_read(paths[unit], "kernel_methods")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one fit and its answers)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_kernel_methods_oracle() raises:
    var n = len(oracle_index("kernel_methods"))
    require(n == KERNEL_METHODS_ORACLE_FILES, "src/checks/oracle_fixtures/kernel_methods/INDEX lists " + String(n)
            + " files, expected " + String(KERNEL_METHODS_ORACLE_FILES) + " (one per public name)")
    check_cases("kernel methods oracle", n, _km_file)


# oracle-invariant: mojolearn.RBFSampler
def test_rbf_sampler_invariants() raises:
    """RBFSampler has no pinnable reference (scikit-learn draws its weights from NumPy's generator; ours are the seeded
    integer draws of kernel_methods/checks/random_features.mojo). Its documented behaviour is checked instead, on
    the host bodies the host descriptor entry runs (operations 11 and 12): the transform is the closed form
    sqrt(2 / n_components) cos(X W + b) of the fitted W and b (float64 recomputation, atol 2e-5: float32 dot of
    3 terms and cos); scale_ = sqrt(2 / n_components) and sigma_ = sqrt(2 gamma) (rtol 1e-6); the weights have
    mean 0 and variance 2 gamma (12,288 draws: |mean| < 4 sigma / sqrt(N), variance within 8%); the offsets lie in
    [0, 2 pi); and the features' inner products approximate the RBF kernel exp(-gamma |x - y|^2) (4096 features:
    mean absolute error below 0.03, largest below 0.1, about six of their standard deviations)."""
    var d = 3
    var q = 4096
    var m = 8
    var gamma = Float32(0.5)
    var model = kmh_rbf_sampler_fit(d, q, gamma, UInt64(7))
    require(abs(Float64(model.scale) - sqrt(2.0 / Float64(q))) <= 1e-6 * sqrt(2.0 / Float64(q)), "scale_")
    require(abs(Float64(model.sigma) - 1.0) <= 1e-6, "sigma_ = sqrt(2 gamma)")
    var x = List[Float32](length=m * d, fill=0)
    for i in range(m):  # small-loop(oracle: a fixed 8 x 3 input)
        for f in range(d):  # small-loop(oracle: the features)
            x[i * d + f] = Float32(Float64((i * 7 + f * 3) % 11 - 5) * 0.15)
    var z = kmh_rbf_sampler_transform(model.weights, model.offset, d, q, model.scale, x, m)
    for i in range(m):  # small-loop(oracle: the rows)
        for j in range(q):  # small-loop(oracle: the features)
            var dot = 0.0
            for f in range(d):  # small-loop(oracle: the dot)
                dot += Float64(x[i * d + f]) * Float64(model.weights[f * q + j])
            var want = Float64(model.scale) * cos(dot + Float64(model.offset[j]))
            require(abs(Float64(z[i * q + j]) - want) <= 2e-5, "transform cell " + String(i) + ", " + String(j)
                    + ": " + String(z[i * q + j]) + " expected " + String(want))
    var count = d * q
    var mean = 0.0
    var sq = 0.0
    for k in range(count):  # small-loop(oracle: the weight draws)
        mean += Float64(model.weights[k])
        sq += Float64(model.weights[k]) * Float64(model.weights[k])
    mean /= Float64(count)
    var variance = sq / Float64(count) - mean * mean
    require(abs(mean) < 4.0 / sqrt(Float64(count)), "weights' mean " + String(mean))
    require(abs(variance - 1.0) < 0.08, "weights' variance " + String(variance) + ", expected 2 gamma = 1")
    for j in range(q):  # small-loop(oracle: the offsets)
        require(model.offset[j] >= 0 and Float64(model.offset[j]) < 6.283185307179586 + 1e-6, "offset outside [0, 2 pi)")
    var total = 0.0
    var worst = 0.0
    var pairs = 0
    for i in range(m):  # small-loop(oracle: the row pairs)
        for k in range(i, m):  # small-loop(oracle: the row pairs)
            var approx = 0.0
            var dist = 0.0
            for j in range(q):  # small-loop(oracle: the features' inner product)
                approx += Float64(z[i * q + j]) * Float64(z[k * q + j])
            for f in range(d):  # small-loop(oracle: the squared distance)
                var e = Float64(x[i * d + f]) - Float64(x[k * d + f])
                dist += e * e
            var err = abs(approx - exp(-Float64(gamma) * dist))
            total += err
            worst = max(worst, err)
            pairs += 1
    require(total / Float64(pairs) < 0.03 and worst < 0.1, "the RBF kernel approximation: mean error "
            + String(total / Float64(pairs)) + ", largest " + String(worst))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
