# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The width admission and the bounds of a partition over devices (RUN), read by the several-device drivers
(parallel/parallel_drive.mojo, parallel_devices_shard.mojo, parallel_devices_kept.mojo) once per call."""


# (lane lock-fix2, 2026-12-10) DELETED, no caller in src, tools or the build lists (their only callers were the
# deleted Python shard door and verifier switch): the transport negative control (SHARD_FAULT_*, `shard_faults_arm`,
# `shard_transport_fault`, `shard_fault_mark`, `shard_faults_take`, `shard_fault_action`), the store-token counter
# (`shard_store_token`) and `shard_sabotage_arm`, with the counters' `faults`, `stored_calls` and `transport_fault`
# words: unlocked process words written by every caller. Recoverable at 7389456f98. The driver's read shift, the last
# of them, is the fault arm parallel/sabotage/w1084_owner_reads_one_early.patch.


def shard_width_admit(exact: Bool, width: Int, name: String) raises:
    """`exact`: the width is an exact int."""
    if not exact or width < 1:
        raise Error("ValueError: " + name + " must be a positive integer")


def shard_bounds(count: Int, width: Int, empty_message: String) raises -> List[Int]:
    """The shard bounds [lo0, hi0, lo1, hi1, ...] of `range(0, count, width)`
    with `min(start + width, count)` ends, for an admitted `width`."""
    if count < 1 and empty_message != "":
        raise Error("ValueError: " + empty_message)
    var bounds = List[Int]()
    var i = 0
    while i < count:  # driver-loop: over the shard boundaries for the device pool
        bounds.append(i)
        bounds.append(min(i + width, count))
        i += width
    return bounds^
