# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The hidden Markov models' host column (lane nf-particle-hmm, 2026-12-01) against values derived in the test.

ENUMERATION. A 3-state categorical model over 5 observations has 243 state paths; the test sums every path's
probability in float64 (the likelihood), the probability of each state at each time (the posteriors) and finds
the most probable path (Viterbi; the model is chosen so no two paths tie). The host column, run through a request
exactly as the door writes one (seqmc/run.mojo `run_host`), must agree to float32 rounding (1e-5 relative).
ONE GAUSSIAN STATE. With K = 1 the log-likelihood is the sum of the normal log-densities, in closed form.
BAUM-WELCH never lowers the likelihood: the recorded history is non-decreasing (to 1e-4 relative).
TIES. Uniform transitions and emissions make every Viterbi choice a tie: the path is all state 0 (the pinned rule).
THE TREE ORDER. tree_sum([2^-24, 1, 2^-24, 2^-24]) is 1 + 2^-23 (a left-to-right sum gives 1).
THE STREAM. A draw is a pure function of (seed, stream, index); the normals' mean and variance over 20000 draws.

Reusable bodies only: `run_checks()`; the standalone `main()` is seqmc/checks/hmm_check.mojo.
"""
from std.math import exp, log, sqrt
from checks.native_tests.testsuite_cases import require
from seqmc.arith import f32p, tree_sum
from seqmc.streams import seq_uniform, seq_normal, seq_stream, SEQ_MOVE
from seqmc.words import Words
from seqmc.run import run_host
from seqmc.hmm import EMIT_CATEGORICAL, EMIT_GAUSSIAN
from seqmc.hmm_run import RUN_HMM_FIT, RUN_HMM_POSTERIOR, RUN_HMM_VITERBI
from seqmc.hmm_em import HMM_P_START, HMM_P_TRANS, HMM_P_EMIT


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


struct _Case(Movable):
    """A request's buffers, kept alive by the test through the run."""
    var kind: Int
    var k: Int
    var dm: Int
    var x: List[Float32]
    var sym: List[Int32]
    var off: List[Int32]
    var lens: List[Int32]
    var pi: List[Float32]
    var a: List[Float32]
    var emit: List[Float32]
    var var_: List[Float32]
    var loglik: List[Float32]
    var post: List[Float32]
    var path: List[Int32]
    var mapsum: List[Float32]
    var total: List[Float32]

    def __init__(out self, kind: Int, k: Int, dm: Int, n: Int, s: Int):
        self.kind = kind
        self.k = k
        self.dm = dm
        self.x = List[Float32](length=max(n * dm, 1), fill=Float32(0.0))
        self.sym = List[Int32](length=max(n, 1), fill=Int32(0))
        self.off = List[Int32](length=s, fill=Int32(0))
        self.lens = List[Int32](length=s, fill=Int32(0))
        self.pi = List[Float32](length=k, fill=Float32(0.0))
        self.a = List[Float32](length=k * k, fill=Float32(0.0))
        self.emit = List[Float32](length=k * dm, fill=Float32(0.0))
        self.var_ = List[Float32](length=k * dm, fill=Float32(1.0))
        self.loglik = List[Float32](length=s, fill=Float32(0.0))
        self.post = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
        self.path = List[Int32](length=max(n, 1), fill=Int32(0))
        self.mapsum = List[Float32](length=1, fill=Float32(0.0))
        self.total = List[Float32](length=1, fill=Float32(0.0))

    def header(mut self, mut w: Words, n: Int, want_map: Bool):
        w.put(self.kind)
        w.put(self.k)
        w.put(self.dm)
        w.put(len(self.lens))
        w.put(n)
        w.put(Int(self.x.unsafe_ptr()) if self.kind == EMIT_GAUSSIAN else 0)
        w.put(Int(self.sym.unsafe_ptr()) if self.kind == EMIT_CATEGORICAL else 0)
        w.put(Int(self.off.unsafe_ptr()))
        w.put(Int(self.lens.unsafe_ptr()))
        w.put(Int(self.pi.unsafe_ptr()))
        w.put(Int(self.a.unsafe_ptr()))
        w.put(Int(self.emit.unsafe_ptr()))
        w.put(Int(self.var_.unsafe_ptr()) if self.kind == EMIT_GAUSSIAN else 0)
        w.put(Int(self.loglik.unsafe_ptr()))
        w.put(Int(self.post.unsafe_ptr()))
        w.put(Int(self.path.unsafe_ptr()))
        w.putb(want_map)
        w.put(Int(self.mapsum.unsafe_ptr()))
        w.put(Int(self.total.unsafe_ptr()))


def _model3() -> _Case:
    """3 states, 2 symbols, one sequence of 5: 0 1 1 0 1."""
    var c = _Case(EMIT_CATEGORICAL, 3, 2, 5, 1)
    c.lens[0] = 5
    var obs: List[Int32] = [0, 1, 1, 0, 1]
    for t in range(5):  # small-loop(the fixture's five observations)
        c.sym[t] = obs[t]
    var pi: List[Float32] = [0.5, 0.3, 0.2]
    var a: List[Float32] = [0.6, 0.3, 0.1, 0.2, 0.5, 0.3, 0.25, 0.25, 0.5]
    var e: List[Float32] = [0.9, 0.1, 0.35, 0.65, 0.05, 0.95]
    c.pi = pi^
    c.a = a^
    c.emit = e^
    return c^


def _path_prob(c: _Case, states: List[Int]) -> Float64:
    var p = Float64(c.pi[states[0]]) * Float64(c.emit[states[0] * 2 + Int(c.sym[0])])
    for t in range(1, 5):  # small-loop(the fixture's times)
        p *= Float64(c.a[states[t - 1] * 3 + states[t]]) * Float64(c.emit[states[t] * 2 + Int(c.sym[t])])
    return p


def test_enumeration() raises:
    var c = _model3()
    var w = Words(RUN_HMM_POSTERIOR)
    c.header(w, 5, False)
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    var total = 0.0
    var marg = List[Float64](length=15, fill=0.0)
    var best = -1.0
    var best_code = 0
    for code in range(243):  # small-loop(every one of the 3^5 state paths)
        var states = List[Int](length=5, fill=0)
        var v = code
        for t in range(5):  # small-loop(times)
            states[t] = v % 3
            v //= 3
        var p = _path_prob(c, states)
        total += p
        for t in range(5):  # small-loop(times)
            marg[t * 3 + states[t]] += p
        if p > best:
            best = p
            best_code = code
    require(_near(Float64(c.total[0]), log(total), 1.0e-5), "log-likelihood " + String(c.total[0]) + " vs "
            + String(log(total)))
    for i in range(15):  # small-loop(5 times x 3 states)
        require(abs(Float64(c.post[i]) - marg[i] / total) <= 2.0e-6, "posterior " + String(i))
    var vw = Words(RUN_HMM_VITERBI)
    c.header(vw, 5, False)
    run_host(vw.address(), vw.count())
    _ = vw^  # the request words outlive the call (Mojo frees a local at its last named use)
    var v = best_code
    for t in range(5):  # small-loop(times)
        require(Int(c.path[t]) == v % 3, "Viterbi state at " + String(t))
        v //= 3
    require(_near(Float64(c.total[0]), log(best), 1.0e-5), "Viterbi log-probability")


def test_gaussian_one_state() raises:
    var c = _Case(EMIT_GAUSSIAN, 1, 2, 4, 2)
    var x: List[Float32] = [0.5, -1.0, 1.5, 2.0, -0.25, 0.75, 3.0, 1.0]
    c.x = x^
    c.off[1] = 3
    c.lens[0] = 3
    c.lens[1] = 1
    c.pi[0] = 1.0
    c.a[0] = 1.0
    c.emit[0] = 0.5
    c.emit[1] = 1.0
    c.var_[0] = 2.0
    c.var_[1] = 0.5
    var w = Words(RUN_HMM_POSTERIOR)
    c.header(w, 4, False)
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    var want = 0.0
    for i in range(4):  # small-loop(rows)
        for d in range(2):  # small-loop(features)
            var r = Float64(c.x[i * 2 + d]) - Float64(c.emit[d])
            var v = Float64(c.var_[d])
            want += -0.5 * (log(2.0 * 3.141592653589793 * v) + r * r / v)
    require(_near(Float64(c.total[0]), want, 1.0e-5), "one-state Gaussian log-likelihood")


def test_baum_welch_monotone() raises:
    var c = _Case(EMIT_CATEGORICAL, 2, 3, 60, 2)
    for t in range(60):  # small-loop(the fixture's rows)
        c.sym[t] = Int32((t * 7 + t // 5) % 3)
    c.off[1] = 35
    c.lens[0] = 35
    c.lens[1] = 25
    var hist = List[Float32](length=8, fill=Float32(0.0))
    var ints = List[Int64](length=2, fill=Int64(0))
    var w = Words(RUN_HMM_FIT)
    c.header(w, 60, False)
    w.put(8)
    w.putf(-1.0)  # a tol no gain falls below: all eight iterations run
    w.put(HMM_P_START | HMM_P_TRANS | HMM_P_EMIT)
    w.put(HMM_P_START | HMM_P_TRANS | HMM_P_EMIT)
    w.put(5)
    for _ in range(3):  # small-loop(start, transition, emission priors)
        w.putf(1.0)
    for _ in range(5):  # small-loop(the Gaussian priors and min_covar: unused)
        w.putf(0.0)
    w.putb(False)
    w.put(Int(hist.unsafe_ptr()))
    w.put(Int(ints.unsafe_ptr()))
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    require(Int(ints[0]) == 8, "eight iterations")
    for i in range(1, 8):  # small-loop(iterations)
        require(Float64(hist[i]) >= Float64(hist[i - 1]) - 1.0e-4 * abs(Float64(hist[i - 1])),
                "Baum-Welch lowered the likelihood at iteration " + String(i))
    for i in range(2):  # small-loop(states)
        var row = Float64(c.a[i * 2]) + Float64(c.a[i * 2 + 1])
        require(abs(row - 1.0) <= 1.0e-6, "transition row sums to one")


def test_viterbi_ties() raises:
    var c = _Case(EMIT_CATEGORICAL, 3, 2, 6, 1)
    c.lens[0] = 6
    for t in range(6):  # small-loop(rows)
        c.sym[t] = Int32(t % 2)
    for i in range(3):  # small-loop(states)
        c.pi[i] = Float32(1.0) / Float32(3.0)
        c.emit[i * 2] = 0.5
        c.emit[i * 2 + 1] = 0.5
        for j in range(3):  # small-loop(states)
            c.a[i * 3 + j] = Float32(1.0) / Float32(3.0)
    var w = Words(RUN_HMM_VITERBI)
    c.header(w, 6, False)
    run_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)
    for t in range(6):  # small-loop(rows)
        require(Int(c.path[t]) == 0, "a tie keeps the lowest state index")
    var m = Words(RUN_HMM_POSTERIOR)
    c.header(m, 6, True)
    run_host(m.address(), m.count())
    _ = m^  # the request words outlive the call (Mojo frees a local at its last named use)
    for t in range(6):  # small-loop(rows)
        require(Int(c.path[t]) == 0, "a MAP tie keeps the lowest state index")


def test_tree_order() raises:
    var v: List[Float32] = [5.9604644775390625e-08, 1.0, 5.9604644775390625e-08, 5.9604644775390625e-08]
    var got = tree_sum(f32p(Int(v.unsafe_ptr())), 4)
    _ = v^
    require(got == Float32(1.00000011920928955078125), "tree order: " + String(got))


def test_stream() raises:
    var a = seq_uniform(UInt64(3), seq_stream(2, SEQ_MOVE), UInt64(12345))
    var b = seq_uniform(UInt64(3), seq_stream(2, SEQ_MOVE), UInt64(12345))
    require(a == b and a >= Float32(0.0) and a < Float32(1.0), "a draw is a pure function in [0, 1)")
    var s1 = 0.0
    var s2 = 0.0
    for i in range(20000):  # small-loop(the moments' draws)
        var z = Float64(seq_normal(UInt64(9), seq_stream(0, SEQ_MOVE), UInt64(i)))
        s1 += z
        s2 += z * z
    var mean = s1 / 20000.0
    var var_ = s2 / 20000.0 - mean * mean
    require(abs(mean) < 0.03, "normal mean " + String(mean))
    require(abs(var_ - 1.0) < 0.05, "normal variance " + String(var_))


def run_checks() raises:
    test_enumeration()
    test_gaussian_one_state()
    test_baum_welch_monotone()
    test_viterbi_ties()
    test_tree_order()
    test_stream()
