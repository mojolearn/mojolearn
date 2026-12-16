# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""get_marginal_ll's per-chunk reduction (lane ref-gaps-1, 2026-11-29; autograd/scvi_model.mojo
`scvi_marginal_reduce`) on the host executor, against float64 restatements. NOT RUN by the lane.

  cells 2, samples 3, the sample-major stage [[-1, 0.5], [-2, 0.5], [-3, 0.5]] (sample s of cell c at s * 2 + c):
  cell 0's estimate is log(e^-1 + e^-2 + e^-3), cell 1's (three equal weights) 0.5 + log 3; within 2e-6.
  return_mean: the one total word is their sum (the caller scales by 1 / n).
"""
from std.math import log, exp
from std.testing import TestSuite
from autograd.ops_api import OpsSession
from autograd.scvi_model import scvi_marginal_reduce
from sequence.ops import FP, Args, OP_FILL
from sequence.exec import HostExec
from checks.native_tests.testsuite_cases import require


def test_marginal_reduce() raises:
    var s = OpsSession[HostExec](HostExec(), False)
    var words: List[Float32] = [-1.0, 0.5, -2.0, 0.5, -3.0, 0.5]
    var stage = s.ex.alloc(6)
    var stage_t = s.ex.alloc(6)
    var total = s.ex.alloc(1)
    s.ex.upload(stage, FP(unsafe_from_address=Int(words.unsafe_ptr())), 6)
    var z = Args()
    z.p0 = total
    z.f0 = Float32(0)
    s.ex.launch[OP_FILL](z, 1)
    var out = List[Float32](length=2, fill=Float32(0))
    scvi_marginal_reduce(s, stage, stage_t, 3, 2, total, False, Int(out.unsafe_ptr()))
    var want0 = log(exp(-1.0) + exp(-2.0) + exp(-3.0))
    var want1 = 0.5 + log(3.0)
    require(abs(Float64(out[0]) - want0) < 2e-6, "cell 0: " + String(out[0]) + " vs " + String(want0))
    require(abs(Float64(out[1]) - want1) < 2e-6, "cell 1: " + String(out[1]) + " vs " + String(want1))
    s.tape.reset()
    scvi_marginal_reduce(s, stage, stage_t, 3, 2, total, True, 0)
    var t = List[Float32](length=1, fill=Float32(0))
    s.ex.download(FP(unsafe_from_address=Int(t.unsafe_ptr())), total, 1)
    require(abs(Float64(t[0]) - (want0 + want1)) < 4e-6, "total: " + String(t[0]))
    _ = len(words)
    s.ex.free(stage)
    s.ex.free(stage_t)
    s.ex.free(total)
    s.close()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
