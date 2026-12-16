# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host resampling bodies' public relations (audit parity-tests E, chunk 1, 2026-12-09; from e8b04101e1^
bindings/mojolearn/tests/test_cpu_training_misc.py `test_bootstrap_runs_on_the_host_when_built`).

The entries are resample/host/resample_host.mojo `host_bootstrap`, `host_permutation_test` and
`host_monte_carlo_integrate`, the bodies the CPU column's resample calls run. The sample is 300 dyadic float32
values ((7919 i) mod 601 - 300) / 128 (the old test drew 300 normals; the relations hold for any sample).

  0  bootstrap(mean, 64 resamples, seed 5) twice: the same distribution words
  1  bootstrap(mean, 16 resamples, seed 5, r_first 8) is replicates [8, 24) of the 64-resample run, word for word
  2  the 64-resample run's sorted_distribution is ascending and holds the distribution's words
  3  permutation_test(diff_means, x[:40] against x[40:90], 32 resamples, seed 1): 0 < p <= 1
  4  monte_carlo_integrate('const', [0, 0] to [1, 2], 1000 samples): integral 2.0 and volume 2.0 exactly
     (the closed form; the python conformance case checks the 'product' integrand's closed_form and volume)

Each case is an independent unit across the host cores (`check_cases`).
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from resample.host.resample_host import host_bootstrap, host_permutation_test, host_monte_carlo_integrate
from resample.resample_intervals import METHOD_PERCENTILE, ALT_TWO_SIDED
from resample.resample_statistics import STAT_MEAN, STAT_DIFF_MEANS, MC_F_CONST

comptime PARITY_RESAMPLE_CASES = 5
comptime _N = 300


def _sample() -> List[Float32]:
    var out = List[Float32](capacity=_N)
    for i in range(_N):  # small-loop(the 300 fixture values)
        out.append(Float32((i * 7919) % 601 - 300) / Float32(128))
    return out^


def _same_words(a: List[Float32], a0: Int, b: List[Float32], count: Int, what: String) raises:
    require(len(b) >= count and len(a) >= a0 + count, what + ": lengths " + String(len(a)) + ", " + String(len(b)))
    for i in range(count):  # small-loop(one distribution's words)
        if bitcast[DType.uint32](a[a0 + i]) != bitcast[DType.uint32](b[i]):
            raise Error(what + ": word " + String(i) + " is " + String(b[i]) + ", expected " + String(a[a0 + i]))


def _boot(n_resamples: Int, r_first: Int) raises -> List[Float32]:
    var x = _sample()
    var res = host_bootstrap(x, _N, 1, STAT_MEAN, n_resamples, UInt64(5), METHOD_PERCENTILE, Float32(0.95),
                             ALT_TWO_SIDED, Float32(0.5), r_first)
    return res.distribution.copy()


def resample_case(unit: Int) raises:
    if unit == 0:
        var a = _boot(64, 0)
        var b = _boot(64, 0)
        require(len(a) == 64, "bootstrap distribution holds " + String(len(a)) + " replicates, not 64")
        _same_words(a, 0, b, 64, "bootstrap twice")
    elif unit == 1:
        var whole = _boot(64, 0)
        var part = _boot(16, 8)
        require(len(part) == 16, "r_first bootstrap holds " + String(len(part)) + " replicates, not 16")
        _same_words(whole, 8, part, 16, "bootstrap r_first 8 against replicates [8, 24)")
    elif unit == 2:
        var x = _sample()
        var res = host_bootstrap(x, _N, 1, STAT_MEAN, 64, UInt64(5), METHOD_PERCENTILE, Float32(0.95),
                                 ALT_TWO_SIDED, Float32(0.5), 0)
        var s = res.sorted_distribution.copy()
        require(len(s) == 64, "sorted_distribution holds " + String(len(s)) + " values, not 64")
        for i in range(1, len(s)):  # small-loop(64 sorted replicates)
            require(s[i] >= s[i - 1], "sorted_distribution descends at " + String(i))
        # the same multiset: every sorted word is a distribution word (counted)
        for i in range(len(s)):  # small-loop(64 sorted replicates)
            var in_dist = 0
            var in_sorted = 0
            for j in range(len(s)):  # small-loop(64 replicates)
                if bitcast[DType.uint32](res.distribution[j]) == bitcast[DType.uint32](s[i]):
                    in_dist += 1
                if bitcast[DType.uint32](s[j]) == bitcast[DType.uint32](s[i]):
                    in_sorted += 1
            require(in_dist == in_sorted, "sorted_distribution word " + String(i) + " is not the distribution's")
    elif unit == 3:
        var x = _sample()
        var left = List[Float32]()
        var right = List[Float32]()
        for i in range(40):  # small-loop(first sample)
            left.append(x[i])
        for i in range(40, 90):  # small-loop(second sample)
            right.append(x[i])
        var p = host_permutation_test(left, right, STAT_DIFF_MEANS, 32, UInt64(1), ALT_TWO_SIDED, 0)
        require(p.pvalue.p > Float32(0.0) and p.pvalue.p <= Float32(1.0),
                "permutation p-value " + String(p.pvalue.p) + " is outside (0, 1]")
    else:
        var lower: List[Float32] = [0.0, 0.0]
        var upper: List[Float32] = [1.0, 2.0]
        var m = host_monte_carlo_integrate[MC_F_CONST](lower, upper, 1000, UInt64(0), 0)
        require(m.integral == Float32(2.0), "const integral " + String(m.integral) + ", expected 2.0")
        require(m.volume == Float32(2.0), "box volume " + String(m.volume) + ", expected 2.0")


def test_resample_host_relations() raises:
    check_cases("parity_resample", PARITY_RESAMPLE_CASES, resample_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
