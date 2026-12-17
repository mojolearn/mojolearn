# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STREAM LOCK WORD ACROSS A FORK (randstreams/stream_member.mojo `_turn_lock`, A FORKED PROCESS): the word holds
the process id of its holder, so a child forked while a thread of its parent held it (that thread does not exist in the
child) takes the word over instead of spinning forever. The public calls cannot stage a held word at a fork (a draw
holds it for a few loads), so the check takes the word itself.

  test_word_of_a_gone_holder_is_taken  a word holding another process id is taken over at once: the lock returns with
                                       this process id in the word, and the unlock frees it
  test_fork_while_held                 this process holds the word and forks: the child's lock takes it over and the
                                       child exits 0 (an alarm of 5 s kills a child that spins: killed by a signal
                                       fails the check); the parent's word still holds the parent's id

Light: one word, one fork; serial by nature (the point is one held word and one child)."""
from std.testing import TestSuite
from std.ffi import c_int, external_call
from checks.native_tests.testsuite_cases import require
from randstreams.stream_member import _turn_lock, _turn_unlock


def _me() -> Int64:
    return Int64(Int(external_call["getpid", c_int]()))


def test_word_of_a_gone_holder_is_taken() raises:
    var cell = List[Int64](length=1, fill=Int64(0))
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(cell.unsafe_ptr()))
    # a process id no live thread of this process holds (a parent that forked us, long gone)
    word[] = _me() + Int64(1000003)
    _turn_lock(word)
    require(word[] == _me(), "the lock did not take over a word held by another process id: " + String(word[]))
    _turn_unlock(word)
    require(word[] == Int64(0), "the unlock did not free the word")
    _ = len(cell)  # read through `word` above


def test_fork_while_held() raises:
    var cell = List[Int64](length=1, fill=Int64(0))
    var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(cell.unsafe_ptr()))
    _turn_lock(word)  # this process holds the word when it forks
    var parent = _me()
    var pid = Int(external_call["fork", c_int]())
    if pid == 0:
        # the child: an alarm ends a child that spins; the lock must take the parent's word over
        _ = external_call["alarm", UInt32](UInt32(5))
        _turn_lock(word)
        var taken = word[] == _me()
        _turn_unlock(word)
        external_call["_exit", NoneType](c_int(0 if taken else 3))
    require(pid > 0, "fork failed")
    var status = List[c_int](length=1, fill=c_int(0))
    _ = external_call["waitpid", c_int](c_int(pid), status.unsafe_ptr(), c_int(0))
    var s = Int(status[0])
    require((s & 0x7F) == 0, "the forked child did not exit (killed by signal " + String(s & 0x7F)
            + "; 14 is the alarm: it spun on its parent's word)")
    require(((s >> 8) & 0xFF) == 0, "the forked child's word did not hold its own id after its lock: exit "
            + String((s >> 8) & 0xFF))
    require(word[] == parent, "the child's takeover reached the parent's word")
    _turn_unlock(word)
    _ = len(cell)  # read through `word` above


def main() raises:
    var suite = TestSuite()
    suite.test[test_word_of_a_gone_holder_is_taken]()
    suite.test[test_fork_while_held]()
    suite^.run()
