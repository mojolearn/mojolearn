# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BayesianGaussianMixture.sample and GaussianMixture.sample on the C library's own routes of this column
(core/member_route_resolve.mojo `member_route`: the CPU column's host entries, a GPU column's device entries).

  EACH TYPE      BayesianGaussianMixture(n_components=2, random_state=5) fitted with covariance_type 'full', 'tied',
                 'diag' and 'spherical' on 32 rows of two groups, then sample(n_samples=40)
                 (x_cluster/xcluster_member.mojo `_bgmm_sample`). Per type:
                   - precisions_cholesky_ in the type's shape (block f[14]) is the fit's full factors f[3] (tied: every
                     component's block equal to it; diag and spherical: zero off the diagonal, the diagonal equal to
                     it), so the full factors are the type's own;
                   - the rows and components are, bit for bit, the host sample body's (mixture/checks/sample.mojo
                     `gmm_sample_host`) over weights_ f[0], means_ f[1] and f[3] with seed 5: on a GPU column the
                     device draws equal the host's;
                   - a GaussianMixture made with random_state 5 and given the same weights, means, covariances,
                     precision factors, log constants and scalars (IMPORT) draws the same rows and components;
                   - the components are in [0, 2) and grouped ascending.
  SEEDS          random_state None (NEW word 12 = int64 -1): two calls draw different rows; a seed: two calls draw
                 the same rows; n_samples 0 is refused in scikit-learn's words; an unfitted state is refused.
  WORKERS        the host body over a hand-written 3-component, 3-feature model with full factors (n = 257) equals a
                 serial row-by-row run of the same row body (`gmm_sample_row`) over components recomputed one draw
                 after another: the parallel split changes no bit at any worker count.

Fault arm (tools/identity_lanes/native_faults.checks, "bgmm-sample-factors"): x_cluster/sabotage/
bgmm_sample_covariances.patch hands the covariances f[2] to the sample entry for the precision factors; EACH TYPE
fails.
Cost: four BayesianGaussianMixture fits of 32 x 3 (max_iter 50), five draws of 40 rows, one host draw of 257 rows.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, MEMBER_I32, MEMBER_F32, MEMBER_F64,
    MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
)
from core.member_families import MEMBER_FAMILY_XCLUSTER, MEMBER_FAMILY_MIXTURE
from core.member_route_resolve import member_route, MEMBER_ROUTE_KIND_NONE
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.philox import philox4x32_10
from mixture.checks.sample import (
    gmm_sample_host, gmm_sample_row, gmm_sample_key, gmm_sample_unit, GMM_SAMPLE_COMPONENT_TAG,
)

comptime _ROWS = 32
comptime _D = 3
comptime _K = 2
comptime _N = 40
comptime _SEED = 5
#: x_cluster kind 5 (BayesianGaussianMixture)
comptime _KIND_BGMM = 5
#: the sample query of both mixtures (core/schema/mixture.json and xcluster.json query 70)
comptime _SAMPLE = MEMBER_BLOCK_FAMILY + 6
#: kind 5's entry blocks f[j] are MEMBER_BLOCK_FAMILY + 8 + j
comptime _F = MEMBER_BLOCK_FAMILY + 8


def _next(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _fixture() -> List[Float32]:
    """32 x 3: rows 0..15 uniform in [0, 1), rows 16..31 the same plus 6 (two groups, full rank)."""
    var state = UInt64(20261216)
    var out = List[Float32](capacity=_ROWS * _D)
    for r in range(_ROWS):  # driver-loop: over the fixture's rows (small)
        for _ in range(_D):
            var u = Float32(Float64(_next(state) >> 11) * (1.0 / 9007199254740992.0))
            out.append(u + Float32(6.0) if r >= _ROWS // 2 else u)
    return out^


def _bgmm_plan() raises -> MemberPlan:
    return member_route(MEMBER_FAMILY_XCLUSTER, _KIND_BGMM, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)


def _gmm_plan() raises -> MemberPlan:
    return member_route(MEMBER_FAMILY_MIXTURE, MEMBER_ROUTE_KIND_NONE, MEMBER_ROUTE_DEVICE_DEFAULT,
                        MEMBER_ROUTE_MODE_DEFAULT, -1)


def _new(plan: MemberPlan, var words: List[Float64]) raises -> Int:
    var call = MemberCall(plan.route)
    call.params = Int(words.unsafe_ptr())
    call.param_count = len(words)
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(words)
    return call.state


def _bgmm_new(plan: MemberPlan, covariance_type: Int, seed: Int) raises -> Int:
    """kind 5's 13 NEW words: n_components 2, the type, init 'kmeans', 'dirichlet_process', the three priors None,
    reg_covar 1e-6, tol 1e-3, max_iter 50, n_init 1, random_state as int64 bits (-1 None)."""
    var words: List[Float64] = [Float64(_KIND_BGMM), Float64(_K), Float64(covariance_type), 0.0, 1.0, -1.0, -1.0,
        -1.0, 1e-6, 1e-3, 50.0, 1.0, bitcast[DType.float64](Int64(seed))]
    return _new(plan, words^)


def _free(plan: MemberPlan, state: Int) raises:
    var call = MemberCall(plan.route)
    call.state = state
    _ = member_call(plan.member, MEMBER_OP_FREE, call)


def _fit(plan: MemberPlan, state: Int, x: List[Float32]) raises:
    var call = MemberCall(plan.route)
    call.state = state
    call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
    _ = member_call(plan.member, MEMBER_OP_FIT, call)
    _ = len(x)


def _sample(plan: MemberPlan, state: Int, n: Int, mut xs: List[Float32], mut ys: List[Int32]) raises:
    """sample(n_samples=n) as the C library calls it: the PREDICT family query with its option word."""
    xs = List[Float32](length=max(n, 1) * _D, fill=Float32(-7.0))
    ys = List[Int32](length=max(n, 1), fill=Int32(-7))
    var options: List[Float64] = [Float64(n)]
    var call = MemberCall(plan.route)
    call.state = state
    call.flags = MEMBER_FAMILY_QUERY | MEMBER_FIT_OPTIONS
    call.block = _SAMPLE
    call.params = Int(options.unsafe_ptr())
    call.param_count = 1
    call.dst = MemberMatrix(Int(xs.unsafe_ptr()), n, _D)
    call.y = MemberMatrix(Int(ys.unsafe_ptr()), n, 1, MEMBER_I32)
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    _ = len(options)
    _ = len(xs)  # written through their addresses by the call above
    _ = len(ys)


def _sample_refusal(plan: MemberPlan, state: Int, n: Int) -> String:
    var xs = List[Float32]()
    var ys = List[Int32]()
    try:
        _sample(plan, state, n, xs, ys)
    except error:
        return String(error)
    return String("")


def _export_f32(plan: MemberPlan, state: Int, block: Int) raises -> List[Float32]:
    var call = MemberCall(plan.route)
    call.state = state
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.rows * call.dst.cols
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var out = List[Float32](capacity=count)
    for i in range(count):  # driver-loop: over one exported block's words (small)
        out.append(src[i])
    return out^


def _export_f64(plan: MemberPlan, state: Int, block: Int) raises -> List[Float64]:
    var call = MemberCall(plan.route)
    call.state = state
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var count = call.dst.rows * call.dst.cols
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var out = List[Float64](capacity=count)
    for i in range(count):  # driver-loop: over the scalars block (small)
        out.append(src[i])
    return out^


def _import(plan: MemberPlan, state: Int, block: Int, data: Int, rows: Int, cols: Int, dtype: Int,
            done: Bool) raises:
    var call = MemberCall(plan.route)
    call.state = state
    call.block = block
    call.x = MemberMatrix(data, rows, cols, dtype)
    if done:
        call.flags = MEMBER_IMPORT_DONE
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)


def _same_bits(a: List[Float32], b: List[Float32], label: String) raises:
    require(len(a) == len(b), label + ": " + String(len(a)) + " values, not " + String(len(b)))
    for i in range(len(a)):  # driver-loop: over the drawn words (small)
        require(bitcast[DType.uint32](a[i]) == bitcast[DType.uint32](b[i]), label + ": word " + String(i) + " is "
            + String(a[i]) + ", not " + String(b[i]))


def _same_ints(a: List[Int32], b: List[Int32], label: String) raises:
    require(len(a) == len(b), label + ": " + String(len(a)) + " components, not " + String(len(b)))
    for i in range(len(a)):  # driver-loop: over the drawn components (small)
        require(a[i] == b[i], label + ": component " + String(i) + " is " + String(a[i]) + ", not " + String(b[i]))


def _factors_are_the_types(ct: Int, full: List[Float32], typed: List[Float32], label: String) raises:
    """precisions_cholesky_ in the type's shape (f[14]) against the fit's full factors (f[3])."""
    comptime dd = _D * _D
    require(len(full) == _K * dd, label + ": f[3] holds " + String(len(full)) + " values")
    for c in range(_K):  # driver-loop: over the components (two)
        for i in range(_D):
            for j in range(_D):
                var got = full[c * dd + i * _D + j]
                var want = Float32(0.0)
                var zero = (ct == 2 or ct == 3) and i != j
                if ct == 0:
                    want = typed[c * dd + i * _D + j]
                elif ct == 1:
                    want = typed[i * _D + j]
                elif i == j:
                    want = typed[c * _D + i] if ct == 2 else typed[c]
                # off the diagonal of a diag or spherical factor: zero by value (a -0.0 there is the same factor)
                var same = (got == Float32(0.0)) if zero else (bitcast[DType.uint32](got) == bitcast[DType.uint32](want))
                require(same, label + ": full factor ["
                    + String(c) + ", " + String(i) + ", " + String(j) + "] is " + String(got) + ", the type's "
                    + String(want))


def test_bgmm_sample_each_covariance_type() raises:
    var x = _fixture()
    var bgmm = _bgmm_plan()
    var gmm = _gmm_plan()
    var names: List[String] = ["full", "tied", "diag", "spherical"]
    for ct in range(4):  # driver-loop: over the four covariance types
        var label = "BayesianGaussianMixture(covariance_type='" + names[ct] + "')"
        var state = _bgmm_new(bgmm, ct, _SEED)
        try:
            _fit(bgmm, state, x)
            var xs = List[Float32]()
            var ys = List[Int32]()
            _sample(bgmm, state, _N, xs, ys)
            var weights = _export_f32(bgmm, state, _F)
            var means = _export_f32(bgmm, state, _F + 1)
            var covariances = _export_f32(bgmm, state, _F + 2)
            var factors = _export_f32(bgmm, state, _F + 3)
            var log_det = _export_f32(bgmm, state, _F + 12)
            var typed = _export_f32(bgmm, state, _F + 14)
            var scalars = _export_f64(bgmm, state, MEMBER_BLOCK_SCALARS)
            _factors_are_the_types(ct, factors, typed, label)
            # the host body's draw over the same words (on a GPU column: the device draws equal the host's)
            var want_y = List[Int32](length=_N, fill=Int32(-1))
            var want_x = gmm_sample_host(weights, means, factors, _K, _D, _N, UInt64(_SEED), want_y)
            _same_bits(xs, want_x, label + ".sample x against the host body")
            _same_ints(ys, want_y, label + ".sample y against the host body")
            for r in range(_N):  # driver-loop: over the drawn components (small)
                require(ys[r] >= 0 and ys[r] < _K and (r == 0 or ys[r - 1] <= ys[r]),
                    label + ": component " + String(r) + " is " + String(ys[r]) + " (in [0, 2), ascending)")
            # a GaussianMixture given the same model words draws the same rows
            var gm_words: List[Float64] = [Float64(_K), 100.0, 1e-3, 1e-6, bitcast[DType.float64](Int64(_SEED)), 0.0]
            var gm = _new(gmm, gm_words^)
            try:
                _import(gmm, gm, MEMBER_BLOCK_FAMILY + 1, Int(means.unsafe_ptr()), _K, _D, MEMBER_F32, False)
                _import(gmm, gm, MEMBER_BLOCK_FAMILY, Int(weights.unsafe_ptr()), 1, _K, MEMBER_F32, False)
                _import(gmm, gm, MEMBER_BLOCK_FAMILY + 4, Int(log_det.unsafe_ptr()), 1, _K, MEMBER_F32, False)
                _import(gmm, gm, MEMBER_BLOCK_FAMILY + 2, Int(covariances.unsafe_ptr()), 1, len(covariances),
                        MEMBER_F32, False)
                _import(gmm, gm, MEMBER_BLOCK_FAMILY + 3, Int(factors.unsafe_ptr()), 1, len(factors), MEMBER_F32,
                        False)
                # this member's scalars are [n_iter, converged, lower_bound]; kind 5's [lower_bound, n_iter, ...]
                var gm_scalars: List[Float64] = [scalars[1], scalars[2], scalars[0]]
                _import(gmm, gm, MEMBER_BLOCK_SCALARS, Int(gm_scalars.unsafe_ptr()), 1, 3, MEMBER_F64, True)
                _ = len(gm_scalars)
                var gx = List[Float32]()
                var gy = List[Int32]()
                _sample(gmm, gm, _N, gx, gy)
                _same_bits(xs, gx, label + ".sample x against GaussianMixture.sample of the same model")
                _same_ints(ys, gy, label + ".sample y against GaussianMixture.sample of the same model")
            finally:
                _free(gmm, gm)
            _ = len(weights) + len(means) + len(covariances) + len(factors) + len(log_det)
        finally:
            _free(bgmm, state)
    _ = len(x)


def test_bgmm_sample_seeds_and_refusals() raises:
    var x = _fixture()
    var bgmm = _bgmm_plan()
    var unseeded = _bgmm_new(bgmm, 2, -1)
    try:
        require(_sample_refusal(bgmm, unseeded, 3).find("not fitted") >= 0,
            "an unfitted state's sample is refused: " + _sample_refusal(bgmm, unseeded, 3))
        _fit(bgmm, unseeded, x)
        var a = List[Float32]()
        var ay = List[Int32]()
        var b = List[Float32]()
        var by = List[Int32]()
        _sample(bgmm, unseeded, _N, a, ay)
        _sample(bgmm, unseeded, _N, b, by)
        var differ = False
        for i in range(len(a)):  # driver-loop: over the drawn words (small)
            if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
                differ = True
        require(differ, "random_state None: two sample calls draw different rows")
        var refused = _sample_refusal(bgmm, unseeded, 0)
        require(refused == "ValueError: Invalid value for 'n_samples': 0 . The sampling requires at least one sample.",
            "n_samples 0: " + refused)
    finally:
        _free(bgmm, unseeded)
    var seeded = _bgmm_new(bgmm, 2, _SEED)
    try:
        _fit(bgmm, seeded, x)
        var a = List[Float32]()
        var ay = List[Int32]()
        var b = List[Float32]()
        var by = List[Int32]()
        _sample(bgmm, seeded, _N, a, ay)
        _sample(bgmm, seeded, _N, b, by)
        _same_bits(a, b, "random_state 5: the second call's rows")
        _same_ints(ay, by, "random_state 5: the second call's components")
    finally:
        _free(bgmm, seeded)
    _ = len(x)


def test_host_rows_any_worker_count() raises:
    comptime K = 3
    comptime N = 257
    var weights: List[Float32] = [0.25, 0.5, 0.25]
    var means: List[Float32] = [0.0, 1.0, -1.0, 4.0, 4.5, 5.0, -3.0, -2.0, 8.0]
    # upper-triangular full factors, row-major per component
    var factors: List[Float32] = [2.0, 0.5, -0.25, 0.0, 1.5, 0.75, 0.0, 0.0, 4.0,
                                  1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                                  0.5, -1.0, 2.0, 0.0, 3.0, 0.125, 0.0, 0.0, 0.75]
    var seed = UInt64(0x123456789)
    var labels = List[Int32](length=N, fill=Int32(-1))
    var parallel = gmm_sample_host(weights, means, factors, K, _D, N, seed, labels)
    # the components, one draw after another (DEVIATION 2791's categorical draw, written again here as the oracle)
    var key = gmm_sample_key(seed)
    var cum = List[Float32](length=K, fill=Float32(0.0))
    var acc = Float32(0.0)
    for j in range(K):  # driver-loop: three weights
        acc = acc + weights[j]
        cum[j] = acc
    var counts = List[Int](length=K, fill=0)
    for i in range(N):  # driver-loop: the serial oracle's draws (small)
        var ctr = SIMD[DType.uint32, 4](UInt32(i), UInt32(0), UInt32(0), GMM_SAMPLE_COMPONENT_TAG)
        var u = gmm_sample_unit(philox4x32_10(ctr, key)[0])
        var comp = K - 1
        for j in range(K - 1):
            if u < cum[j]:
                comp = j
                break
        counts[comp] += 1
    var rows = List[Int32](capacity=N)
    for j in range(K):  # driver-loop: three components
        for _ in range(counts[j]):
            rows.append(Int32(j))
    _same_ints(labels, rows, "the host components against one draw after another")
    var serial = List[Float32](length=N * _D, fill=Float32(0.0))
    var sp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(serial.unsafe_ptr()))
    var mp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(means.unsafe_ptr()))
    var fp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(factors.unsafe_ptr()))
    for r in range(N):  # driver-loop: the serial oracle's rows (small)
        gmm_sample_row(sp, mp, fp, key, r, Int(rows[r]), _D)
    _ = len(means) + len(factors)
    _same_bits(parallel, serial, "the host rows against one row after another")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
