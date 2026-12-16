# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FlowSOM's consensus metaclustering on the device column equals the host column word for word (lane
devices-gaps-b, 2026-11-29: `fs_cc_merge_kernel` runs one block per repetition, its picks the block minimum of the
pieces the host column runs serially, x_cluster/flowsom_bodies.mojo `fs_cc_row_key` and its siblings).

Claims, per case, `DeviceOps.fs_consensus` == `HostOps.fs_consensus` on every consensus and distance word:
  case 0: 40 codes x 3 features, 12 repetitions of 30 drawn codes, 4 clusters, average linkage;
  case 1: the same codes, ward linkage (squared dissimilarities, Lance-Williams' ward row);
  case 2: 300 codes x 2 features (more drawn codes than the block's 256 threads: rows and columns stride), 3
          repetitions of 280, 5 clusters, complete linkage.
Data: a SplitMix64 stream, uniform [0, 4). Light: well under a second per case.
Sabotage: in `fs_cc_merge_kernel` skip `fs_cc_merge_relabel` for q >= 1 -> every case fails (the labels of merged
codes stay their own).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, CPU_COLUMN_BUILD, require
from x_cluster.bodies import LINK_AVERAGE, LINK_COMPLETE, LINK_WARD
from x_cluster.device_ops import DeviceOps
from x_cluster.host.host_ops import HostOps


def _codes(m: Int, d: Int, seed: UInt64) -> List[Float32]:
    var out = List[Float32](capacity=m * d)
    var s = seed
    for _ in range(m * d):  # small-loop(fixture)
        s += UInt64(0x9E3779B97F4A7C15)
        var z = s
        z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        z = z ^ (z >> 31)
        out.append(Float32(Float64(z >> 11) * (4.0 / 9007199254740992.0)))
    return out^


def _case(which: Int) raises:
    var m = 40
    var d = 3
    var reps = 12
    var ms = 30
    var k = 4
    var linkage = LINK_AVERAGE
    if which == 1:
        linkage = LINK_WARD
    elif which == 2:
        m = 300
        d = 2
        reps = 3
        ms = 280
        k = 5
        linkage = LINK_COMPLETE
    var codes = _codes(m, d, UInt64(17 + which))
    var host = HostOps()
    var hc = host.put(codes)
    var h_cons = host.zeros(m * m)
    var h_dist = host.zeros(m * m)
    host.fs_consensus(hc, m, d, reps, ms, k, linkage, UInt64(5), h_cons, h_dist)
    var want_c = host.get(h_cons, m * m)
    var want_d = host.get(h_dist, m * m)
    var dev = DeviceOps()
    var dc = dev.put(codes)
    var d_cons = dev.zeros(m * m)
    var d_dist = dev.zeros(m * m)
    dev.fs_consensus(dc, m, d, reps, ms, k, linkage, UInt64(5), d_cons, d_dist)
    var got_c = dev.get(d_cons, m * m)
    var got_d = dev.get(d_dist, m * m)
    for i in range(m * m):  # small-loop(compared words)
        require(got_c[i] == want_c[i], "case " + String(which) + ": consensus word " + String(i) + " device "
                + String(got_c[i]) + " host " + String(want_c[i]))
        require(got_d[i] == want_d[i], "case " + String(which) + ": distance word " + String(i))


def test_consensus_device_equals_host() raises:
    comptime if not CPU_COLUMN_BUILD:
        def body(which: Int) raises:
            _case(which)

        check_cases_serial("flowsom consensus device", 3, body)


def main() raises:
    var suite = TestSuite()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_consensus_device_equals_host]()
    suite^.run()
