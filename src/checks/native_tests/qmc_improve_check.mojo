# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimization='random-cd' is one walk, however many exchanges are judged at once (lane w949; randstreams/qmc_improve.mojo).

The answer wanted is the serial walk, written out here: exchange 0, 1, 2, .. judged one at a time against the points as they
stand, made where it helps, until 100 in a row do not or 10,000 are judged. Against it, word for word:
  the CPU build    the host's walk at worker ceilings set inside the check (its rounds follow the ceiling, so each cuts the walk
                   otherwise);
  the GPU build    the same, and the kernels' walk, whose rounds judge all that may follow, 100 at most.
Five samples: two points (half the exchanges draw one point twice); 40, whose 100 exchanges are too little work to split, so
the host must judge exactly the exchanges the serial walk judges at every ceiling, 32 among them; 257, two blocks of points an
exchange's sum; 1,500, split from a round of fifteen exchanges on; and 6,000 of four dimensions, where at a ceiling of seven
every round is split, the one after a help too (five exchanges).

The judge of one exchange (`cd_sum_at`, `cd_helps`) is the product's; what it must answer is verify's
identity.judged.qmc-random-cd, worked by hand.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, assert_same_words, check_cases_serial, require
from core.host_predict_threads import HOST_MIN_TASK_WORK, _HOST_THREAD_POLICY
from max.gpu.host import DeviceContext
from randstreams.qmc_improve import (
    CD_BLOCK, CD_EXCHANGES, CD_UNCHANGED, QMC_RANDOM_CD, QiF32P, QiU64P, RS_TAG_IMPROVE, cd_helps, cd_sum_at, qmc_improve_device,
    _improve_cd_host,
)
from randstreams.stream import rs_integer_at, rs_stream

comptime CASES = 5
comptime WIDE = 4  # the sample of 6,000: a second a walk on one core, so one ceiling, and not on the device
comptime SEED = UInt64(949)
comptime CALL = UInt64(5)


def _shape(which: Int) -> Tuple[Int, Int]:
    """The points and the coordinates of sample `which`."""
    if which == 0:
        return (2, 3)
    if which == 1:
        return (40, 2)
    if which == 2:
        return (257, 3)
    if which == 3:
        return (1500, 3)
    return (6000, 4)


def _points(which: Int) -> List[Float32]:
    """Points of the unit cube by a small integer recurrence."""
    var shape = _shape(which)
    var count = shape[0] * shape[1]
    var x = List[Float32](capacity=count)
    var state = UInt32(which + 1) * UInt32(2654435761) + UInt32(12345)
    for _ in range(count):
        state = state * UInt32(1664525) + UInt32(1013904223)
        x.append(Float32(Int(state >> 12)) / Float32(1048576.0))
    return x^


def _at(ref x: List[Float32]) -> QiF32P:
    return QiF32P(unsafe_from_address=Int(x.unsafe_ptr()))


def _walk_alone(which: Int, mut judged: Int) raises -> List[Float32]:
    """The serial walk: one exchange judged at a time, no round, no worker count. Serial by nature: each exchange is judged
    against the points the ones before it left. `judged`: how many there were."""
    var shape = _shape(which)
    var n = shape[0]
    var d = shape[1]
    var x = _points(which)
    var xp = _at(x)
    var s = rs_stream(SEED, RS_TAG_IMPROVE + CALL)
    var blocks = (n + CD_BLOCK - 1) // CD_BLOCK
    var sums = List[UInt64](length=blocks, fill=UInt64(0))
    var sp = QiU64P(unsafe_from_address=Int(sums.unsafe_ptr()))
    var unhelped = 0
    var made = 0
    judged = 0
    for p in range(CD_EXCHANGES):
        if unhelped == CD_UNCHANGED:
            break
        judged += 1
        for b in range(blocks):
            sp.unsafe_store(b, cd_sum_at(xp, n, d, s, p, b * CD_BLOCK, min(n, (b + 1) * CD_BLOCK)))
        if not cd_helps(xp, n, d, s, p, sp, blocks):
            unhelped += 1
            continue
        var k = Int(rs_integer_at(s, UInt64(3 * p), Int64(0), UInt64(d)))
        var one = Int(rs_integer_at(s, UInt64(3 * p + 1), Int64(0), UInt64(n))) * d + k
        var two = Int(rs_integer_at(s, UInt64(3 * p + 2), Int64(0), UInt64(n))) * d + k
        var held = xp.unsafe_load(one)
        xp.unsafe_store(one, xp.unsafe_load(two))
        xp.unsafe_store(two, held)
        unhelped = 0
        made += 1
    _ = len(sums)  # read and written through its address above
    _ = len(x)
    # a walk that makes no exchange would be the same whatever the rounds: the samples of more than two points make some
    require(n == 2 or made > 2, "sample " + String(which) + " makes " + String(made) + " exchanges")
    return x^


def _ceiling(workers: Int) raises -> Int:
    """Set the worker ceiling of this process (the policy every split reads, made once a process) and answer the one it had
    (host_grain_check.mojo's, which a file with a `main` cannot lend)."""
    var policy = _HOST_THREAD_POLICY.get_or_create_ptr()
    var before = policy[].workers
    policy[].workers = workers
    return before


def _host_case(which: Int) raises:
    var alone = 0
    var want = _walk_alone(which, alone)
    var shape = _shape(which)
    var ceilings: List[Int] = [1, 2, 3, 7, 32]
    if which == WIDE:
        ceilings = [7]
    # 16 operations a point and coordinate: whether even a round of all 100 exchanges is under the least split
    var serial = CD_UNCHANGED * shape[0] * shape[1] * 16 < 2 * HOST_MIN_TASK_WORK
    require(serial == (which < 2), "sample " + String(which) + " is on the other side of the grain rule's least split")
    for c in range(len(ceilings)):
        var workers = ceilings[c]
        var what = "sample " + String(which) + " on the host at a ceiling of " + String(workers)
        var x = _points(which)
        var before = _ceiling(workers)
        var judged = _improve_cd_host[True](_at(x), shape[0], shape[1], SEED, CALL)
        _ = _ceiling(before)
        assert_same_words(x, want, what)
        if serial or workers == 1:
            require(judged == alone, what + ": " + String(judged) + " exchanges judged, not " + String(alone))
        else:
            require(judged >= alone, what + ": fewer exchanges judged than the walk has")


def test_host_walk() raises:
    # serial on purpose: the ceiling is the process's
    check_cases_serial("random-cd host", CASES, _host_case)


def test_device_walk() raises:
    comptime if not CPU_COLUMN_BUILD:
        var ctx = DeviceContext()

        def one(which: Int) raises {imm ctx}:
            var judged = 0
            var want = _walk_alone(which, judged)
            var shape = _shape(which)
            var x = _points(which)
            var home = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(x.unsafe_ptr()))
            var words = ctx.enqueue_create_buffer[DType.float32](len(x))
            ctx.enqueue_copy(dst_buf=words, src_ptr=home)
            qmc_improve_device(ctx, QMC_RANDOM_CD, words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), shape[0], shape[1],
                               SEED, CALL)
            ctx.enqueue_copy(dst_ptr=home, src_buf=words)
            ctx.synchronize()
            _ = words^
            assert_same_words(x, want, "sample " + String(which) + " on the device")

        check_cases_serial("random-cd device", WIDE, one)


def main() raises:
    # the tests are named: discovery would build the device's for the host (bf16_conversion.mojo's note)
    var suite = TestSuite()
    suite.test[test_host_walk]()
    comptime if not CPU_COLUMN_BUILD:
        suite.test[test_device_walk]()
    suite^.run()
