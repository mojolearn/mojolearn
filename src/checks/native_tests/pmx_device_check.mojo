# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
"""The device column of the pharmacometric diagnostics (pmx/device.mojo) against the host column (pmx/host.mojo),
bit for bit, on small generated fixtures (lane nlme-sim-1, 2026-11-29). The cases share the one device context, so
they run in order (`check_cases_serial`).

    unit 0  vpc: 40 replicates of 60 observations, equal-count bins, two strata, prediction correction, an LLOQ:
            every output word equal
    unit 1  npde: 12 subjects of 5 observations, 80 replicates, both decorrelations, an LLOQ: pd, pde, npd, npde
            and both test blocks equal
    unit 2  npde with subjects of 40, 5 and 36 observations (the block form of a large subject, lane devices-gaps-a):
            every output equal
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.numerics import _nd_inf
from pmx.words import PMX_TEST_SLOTS
from pmx.request import PmxVpcArgs
from pmx.device import pmx_vpc_device, pmx_npde_device, pmx_strata_device
from pmx.host import pmx_vpc_host, pmx_npde_host, pmx_strata_host

comptime PMXD_UNITS = 3


def _a(v: List[Float32]) -> Int:
    return Int(v.unsafe_ptr())


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths")
    for i in range(len(a)):  # small-loop(over one output's words)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            raise Error(what + ": word " + String(i) + " differs (device " + String(a[i]) + ", host " + String(b[i]) + ")")


def _normals(n: Int, unit: Int) -> List[Float32]:
    """n fixture values in (-2, 2): the sum of four splitmix64 uniforms, centred (any fixed stream will do; both
    columns read the same words)."""
    var v = List[Float32](length=n, fill=Float32(0))
    var state = UInt64(0x9E3779B97F4A7C15) * UInt64(unit + 1)
    for i in range(n):  # small-loop(over the fixture)
        var acc = Float32(0)
        for _ in range(4):  # small-loop(four uniforms)
            state += UInt64(0x9E3779B97F4A7C15)
            var z = state
            z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
            z = z ^ (z >> 31)
            acc += Float32(Int(z >> 40)) * Float32(5.9604644775390625e-08)
        v[i] = acc - Float32(2)
    return v^


def _vpc_args(x: List[Float32], y: List[Float32], sim: List[Float32], pred: List[Float32], strata: List[Int32],
              pi: List[Float32], ci: List[Float32], mut outs: List[List[Float32]], mut count: List[Int32]) -> PmxVpcArgs:
    var a = PmxVpcArgs()
    a.x = _a(x)
    a.y = _a(y)
    a.sim = _a(sim)
    a.pred = _a(pred)
    a.strata = Int(strata.unsafe_ptr())
    a.pi = _a(pi)
    a.ci = _a(ci)
    a.n = 60
    a.n_rep = 40
    a.n_strata = 2
    a.n_bins = 4
    a.n_pi = 3
    a.n_ci = 3
    a.correct = True
    a.lower = Float32(-10)
    a.lloq = Float32(-1.5)
    a.uloq = _nd_inf()
    a.edges_out = _a(outs[0])
    a.count_out = Int(count.unsafe_ptr())
    a.mid_out = _a(outs[1])
    a.obs_q_out = _a(outs[2])
    a.sim_q_out = _a(outs[3])
    a.ci_q_out = _a(outs[4])
    a.obs_blq_out = _a(outs[5])
    a.blq_ci_out = _a(outs[6])
    a.pred_bin_out = _a(outs[7])
    return a^


def _vpc_outs() -> List[List[Float32]]:
    var G = 8
    var sizes: List[Int] = [5, G, G * 3, 40 * G * 3, G * 9, G, G * 3, G]
    var outs = List[List[Float32]]()
    for s in sizes:  # small-loop(over the fixed outputs)
        outs.append(List[Float32](length=s, fill=Float32(0)))
    return outs^


def _unit_vpc() raises:
    var x = List[Float32](length=60, fill=Float32(0))
    var strata = List[Int32](length=60, fill=Int32(0))
    for j in range(60):  # small-loop(over the fixture)
        x[j] = Float32(j % 12) * Float32(0.5)
        strata[j] = Int32(j % 2)
    var y = _normals(60, 1)
    var sim = _normals(40 * 60, 2)
    var pred = List[Float32](length=60, fill=Float32(0))
    for j in range(60):  # small-loop(over the fixture)
        pred[j] = Float32(1) + Float32(j % 12) * Float32(0.1)
    var pi: List[Float32] = [0.05, 0.5, 0.95]
    var ci: List[Float32] = [0.05, 0.5, 0.95]
    require(pmx_strata_device(Int(strata.unsafe_ptr()), 60) == 2 and pmx_strata_host(Int(strata.unsafe_ptr()), 60) == 2, "strata")
    var od = _vpc_outs()
    var oh = _vpc_outs()
    var cd = List[Int32](length=8, fill=Int32(0))
    var ch = List[Int32](length=8, fill=Int32(0))
    require(pmx_vpc_device(_vpc_args(x, y, sim, pred, strata, pi, ci, od, cd)) == 0, "device vpc")
    require(pmx_vpc_host(_vpc_args(x, y, sim, pred, strata, pi, ci, oh, ch)) == 0, "host vpc")
    for i in range(len(od)):  # small-loop(over the fixed outputs)
        _same(od[i], oh[i], "vpc output " + String(i))
    for g in range(8):  # small-loop(over the bins)
        require(cd[g] == ch[g], "vpc bin count " + String(g))
    # (audit lane cxb-checks, 2026-12-11) the host vpc reads the inputs through the addresses _vpc_args took: named
    # after it, or they are freed at their last named use (the argument list) before the call runs (AGENTS.md part 6)
    _ = x^
    _ = y^
    _ = sim^
    _ = pred^
    _ = strata^
    _ = pi^
    _ = ci^


def _unit_npde() raises:
    var n = 60
    var k = 80
    var ids = List[Int32](length=n, fill=Int32(0))
    for j in range(n):  # small-loop(over the fixture)
        ids[j] = Int32(j // 5)
    var y = _normals(n, 3)
    var sim = _normals(k * n, 4)
    for method in range(2):  # small-loop(over the two decorrelations)
        var outs_d = List[List[Float32]]()
        var outs_h = List[List[Float32]]()
        for _ in range(4):  # small-loop(over the fixed outputs)
            outs_d.append(List[Float32](length=n, fill=Float32(0)))
            outs_h.append(List[Float32](length=n, fill=Float32(0)))
        var td = List[Float32](length=2 * PMX_TEST_SLOTS, fill=Float32(0))
        var th = List[Float32](length=2 * PMX_TEST_SLOTS, fill=Float32(0))
        require(pmx_npde_device(_a(y), _a(sim), Int(ids.unsafe_ptr()), n, k, method, Float32(-2), _a(outs_d[0]),
                                _a(outs_d[1]), _a(outs_d[2]), _a(outs_d[3]), _a(td)) == 0, "device npde")
        require(pmx_npde_host(_a(y), _a(sim), Int(ids.unsafe_ptr()), n, k, method, Float32(-2), _a(outs_h[0]),
                              _a(outs_h[1]), _a(outs_h[2]), _a(outs_h[3]), _a(th)) == 0, "host npde")
        for i in range(4):  # small-loop(over the fixed outputs)
            _same(outs_d[i], outs_h[i], "npde output " + String(i) + " method " + String(method))
        _same(td, th, "npde tests method " + String(method))
    _ = ids^  # (audit lane cxb-checks, 2026-12-11) the last host npde reads them through their addresses
    _ = y^
    _ = sim^


def _unit_npde_large() raises:
    """Lane devices-gaps-a: subjects of 40, 5 and 36 observations (two at or above PMX_BLOCK_MIN_OBS, so the device
    runs them in the block form, one below, by its thread), 120 replicates, both decorrelations, an LLOQ: every
    output word equal to the host's unit per subject."""
    var sizes: List[Int] = [40, 5, 36]
    var n = 81
    var k = 120
    var ids = List[Int32](length=n, fill=Int32(0))
    var at = 0
    for s in range(len(sizes)):  # small-loop(over the fixture's subjects)
        for _ in range(sizes[s]):  # small-loop(over one subject's rows)
            ids[at] = Int32(s)
            at += 1
    var y = _normals(n, 5)
    var sim = _normals(k * n, 6)
    for method in range(2):  # small-loop(over the two decorrelations)
        var outs_d = List[List[Float32]]()
        var outs_h = List[List[Float32]]()
        for _ in range(4):  # small-loop(over the fixed outputs)
            outs_d.append(List[Float32](length=n, fill=Float32(0)))
            outs_h.append(List[Float32](length=n, fill=Float32(0)))
        var td = List[Float32](length=2 * PMX_TEST_SLOTS, fill=Float32(0))
        var th = List[Float32](length=2 * PMX_TEST_SLOTS, fill=Float32(0))
        require(pmx_npde_device(_a(y), _a(sim), Int(ids.unsafe_ptr()), n, k, method, Float32(-1.9), _a(outs_d[0]),
                                _a(outs_d[1]), _a(outs_d[2]), _a(outs_d[3]), _a(td)) == 0, "device npde (large)")
        require(pmx_npde_host(_a(y), _a(sim), Int(ids.unsafe_ptr()), n, k, method, Float32(-1.9), _a(outs_h[0]),
                              _a(outs_h[1]), _a(outs_h[2]), _a(outs_h[3]), _a(th)) == 0, "host npde (large)")
        for i in range(4):  # small-loop(over the fixed outputs)
            _same(outs_d[i], outs_h[i], "large npde output " + String(i) + " method " + String(method))
        _same(td, th, "large npde tests method " + String(method))
    _ = ids^  # (audit lane cxb-checks, 2026-12-11) the last host npde reads them through their addresses
    _ = y^
    _ = sim^


def pmxd_unit(unit: Int) raises:
    if unit == 0:
        _unit_vpc()
    elif unit == 1:
        _unit_npde()
    else:
        _unit_npde_large()


def test_pmx_device() raises:
    check_cases_serial("pmx_device", PMXD_UNITS, pmxd_unit)


def main() raises:
    var suite = TestSuite()
    suite.test[test_pmx_device]()
    suite^.run()
