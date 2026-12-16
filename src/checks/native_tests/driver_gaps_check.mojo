# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.DistributedProgram.join
"""THE WHOLE-GROUP FOLD of a joined DistributedProgram (lane driver-gaps, 2026-12-08): the cross-vendor protocol's
version 2 (core/cross_vendor_native_run.mojo CROSS_PROTOCOL_V2), the fold every member computes from the relayed
words (autograd/distributed_program.mojo, autograd/loss_fold.mojo) and the checkpoint record's version 3
(autograd/distributed_checkpoint.mojo). Host bookkeeping only: no socket (the group's descriptors are -1, as in
checks/native_tests/cross_vendor_run.mojo), no device.

  0  ADMISSION. A group of two version-2 peers owning shards {0, 1} and {2} is admitted and relays denominators;
     a version-1 group is admitted without them; a group mixing the versions is refused in words naming both
     peers and both versions; a peer of an unknown version is refused naming it.
  1  THE FOLD FROM THE RELAYED WORDS. A two-output program's three shards (loss sums 2, 3, 5; denominators 1, 2, 1),
     folded in logical shard order as a joined member folds the apply frame's words: the minibatch's gradient
     scale is 1 / (1 + 2 + 1) = 0.25 and the epoch's loss 10 / 4 = 2.5, exactly the in-process fold of the same
     words; the built-in losses' form (means 2, 1.5, 5 over 1, 2, 1 rows) gives the same 10 / 4 = 2.5.
  2  THE RECORD VERSIONS. A version-3 record and a version-2 record at an epoch boundary read their 16 header
     words; a version-2 record standing inside an epoch is refused in words (its carried fold may be one joined
     process's); version 4 is refused naming the versions this Mojolearn reads.

FAIL-PROOF EDIT (registered fault arm, tools/identity_lanes/native_faults.checks): core/sabotage/
driver_gaps_mixed_protocols.patch admits a group whose peers speak different versions: unit 0 fails.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from training.cross_vendor_native_run import (
    CROSS_PROTOCOL, CROSS_PROTOCOL_V2, CROSS_DEFECT_NONE, CrossCoordinatorState, cross_coordinator_clear,
    cross_coordinator_admit,
)
from autograd.loss_fold import LossFold
from sequence.exec import HostExec
from training.checkpoint import Checkpoint, CKPT_SECTION_DISTRIBUTED_PROGRAM
from autograd.distributed_checkpoint import distributed_header_words

comptime CHECK_CASES = 3


def _group(mut c: CrossCoordinatorState):
    c.workers = 2
    c.shards = 3
    c.chained = False
    c.max_bytes = 1024
    c.n_total = 4
    c.completed = 0
    cross_coordinator_clear(c)


def _peer(mut c: CrossCoordinatorState, name: String, protocol: String, ids: List[Int]):
    c.fds.append(-1)
    c.timeouts.append(Float64(-1))
    c.names.append(name)
    c.protocols.append(protocol)
    c.defects.append(CROSS_DEFECT_NONE)
    c.same.append(7)
    c.peer_chained.append(False)
    for id in ids:  # metadata: one peer's declared shard ids
        c.ids.append(id)
    c.starts.append(len(c.ids))


def _admit(first: String, second: String, mut dens: Bool) -> String:
    var c = CrossCoordinatorState()
    _group(c)
    _peer(c, "a", first, [0, 1])
    _peer(c, "b", second, [2])
    try:
        cross_coordinator_admit(c)
    except problem:
        return String(problem)
    dens = c.dens_on
    return String("")


def _record(version: Int, batch: Int) -> Checkpoint:
    var ck = Checkpoint()
    ck.section_kind = CKPT_SECTION_DISTRIBUTED_PROGRAM
    ck.ext_ints = List[Int64](length=16, fill=Int64(0))
    ck.ext_ints[0] = Int64(version)
    ck.ext_ints[13] = Int64(batch)
    return ck^


def _header(version: Int, batch: Int) -> String:
    try:
        return String(distributed_header_words(_record(version, batch)))
    except problem:
        return String(problem)


def run_case(which: Int) raises:
    if which == 0:
        var dens = False
        require(_admit(String(CROSS_PROTOCOL_V2), String(CROSS_PROTOCOL_V2), dens) == "" and dens,
                "a version-2 group is admitted and relays denominators")
        dens = True
        require(_admit(String(CROSS_PROTOCOL), String(CROSS_PROTOCOL), dens) == "" and not dens,
                "a version-1 group is admitted without denominators")
        var mixed = _admit(String(CROSS_PROTOCOL_V2), String(CROSS_PROTOCOL), dens)
        require(mixed.find("protocol mismatch: a speaks mojolearn.cross-vendor.v2 and b speaks "
                           + "mojolearn.cross-vendor.v1") >= 0, "a mixed group is refused naming both, got '"
                + mixed + "'")
        var unknown = _admit(String("mojolearn.cross-vendor.v3"), String("mojolearn.cross-vendor.v3"), dens)
        require(unknown.find("a speaks mojolearn.cross-vendor.v3") >= 0,
                "an unknown version is refused naming it, got '" + unknown + "'")
    elif which == 1:
        # a two-output program's shards: weight 1 each, then 1 / (sum of every shard's denominator)
        var sums: List[Float32] = [2.0, 3.0, 5.0]
        var dens: List[Float32] = [1.0, 2.0, 1.0]
        var fold = LossFold(False, 3, Float32(0))
        var epoch = LossFold(False, 0, Float32(0))
        for s in range(3):  # driver-loop: over the relayed shards, logical order
            require(fold.weight[HostExec](dens[s]) == Float32(1), "a numerator shard is sent with weight 1")
            fold.add_sum(sums[s], dens[s])
            epoch.add_sum(sums[s], dens[s])
        require(fold.final_scale[HostExec]() == Float32(0.25), "the joined total's scale is 1 / 4")
        require(epoch.mean() == Float32(2.5), "the epoch's loss is 10 / 4")
        # the built-in losses: each shard's mean over its rows, weight rows / batch, the epoch fold by means
        var means: List[Float32] = [2.0, 1.5, 5.0]
        var builtin = LossFold(True, 3, Float32(4))
        var curve = LossFold(True, 0, Float32(0))
        for s in range(3):  # driver-loop: over the relayed shards, logical order
            require(builtin.weight[HostExec](dens[s]) == dens[s] / Float32(4), "a mean shard's weight is rows / 4")
            curve.add_mean(means[s], dens[s])
        require(builtin.final_scale[HostExec]() == Float32(1), "the built-in losses' total takes no scale")
        require(curve.mean() == Float32(2.5), "the built-in epoch loss over every shard is 10 / 4")
    else:
        require(_header(3, 5) == "16", "a version-3 record inside an epoch reads 16 header words")
        require(_header(2, 0) == "16", "a version-2 record at an epoch boundary reads 16 header words")
        var inside = _header(2, 5)
        require(inside.find("record version 2") >= 0 and inside.find("taken inside an epoch") >= 0,
                "a version-2 record inside an epoch is refused in words, got '" + inside + "'")
        var future = _header(4, 0)
        require(future.find("reads versions 1 to 3") >= 0, "version 4 is refused naming the versions read, got '"
                + future + "'")


def test_driver_gaps() raises:
    def task(unit: Int) raises:
        run_case(unit)

    check_cases("driver_gaps_check", CHECK_CASES, task)


def main() raises:
    var suite = TestSuite()
    suite.test[test_driver_gaps]()
    suite^.run()
