# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
"""The device column of the pharmacometric diagnostics (pmx/device.mojo) against the host column (pmx/host.mojo),
bit for bit, on small generated fixtures (lane nlme-sim-1, 2026-11-29). The cases share the one device context, so
they run in order (`check_cases_serial`).

    unit 0  simulate_random_effects: ETA (3 replicates x 17 subjects x 2) and EPS (3 x 41 x 1) words equal
    unit 1  vpc: 40 replicates of 60 observations, equal-count bins, two strata, prediction correction, an LLOQ:
            every output word equal
    unit 2  npde: 12 subjects of 5 observations, 80 replicates, both decorrelations, an LLOQ: pd, pde, npd, npde
            and both test blocks equal
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.numerics import _nd_inf
from pmx.words import PMX_KIND_EPS, PMX_TEST_SLOTS, pmx_normal
from pmx.request import PmxVpcArgs
from pmx.device import pmx_draws_device, pmx_vpc_device, pmx_npde_device, pmx_strata_device
from pmx.host import pmx_draws_host, pmx_vpc_host, pmx_npde_host, pmx_strata_host

comptime PMXD_UNITS = 3


def _a(v: List[Float32]) -> Int:
    return Int(v.unsafe_ptr())


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths")
    for i in range(len(a)):  # small-loop(over one output's words)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            raise Error(what + ": word " + String(i) + " differs (device " + String(a[i]) + ", host " + String(b[i]) + ")")


def _normals(n: Int, unit: Int) -> List[Float32]:
    var v = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(over the fixture)
        v[i] = pmx_normal(UInt64(99), 0, unit, PMX_KIND_EPS, i)
    return v^


def _unit_draws() raises:
    var omega: List[Float32] = [0.09, 0.02, 0.02, 0.04]
    var sigma: List[Float32] = [0.01]
    var ed = List[Float32](length=3 * 17 * 2, fill=Float32(0))
    var pd = List[Float32](length=3 * 41, fill=Float32(0))
    var eh = List[Float32](length=3 * 17 * 2, fill=Float32(0))
    var ph = List[Float32](length=3 * 41, fill=Float32(0))
    require(pmx_draws_device(_a(omega), 2, _a(sigma), 1, 17, 41, 3, UInt64(5), _a(ed), _a(pd)) == 0, "device draws")
    require(pmx_draws_host(_a(omega), 2, _a(sigma), 1, 17, 41, 3, UInt64(5), _a(eh), _a(ph)) == 0, "host draws")
    _same(ed, eh, "eta")
    _same(pd, ph, "eps")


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


def pmxd_unit(unit: Int) raises:
    if unit == 0:
        _unit_draws()
    elif unit == 1:
        _unit_vpc()
    else:
        _unit_npde()


def test_pmx_device() raises:
    check_cases_serial("pmx_device", PMXD_UNITS, pmxd_unit)


def main() raises:
    var suite = TestSuite()
    suite.test[test_pmx_device]()
    suite^.run()
