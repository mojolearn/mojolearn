# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TABLE OF CAPTURED STATES of a program record: its words (lane w1098, 2026-12-29). A leaf: words in, words out, no
state is made here (autograd/program_states.mojo makes them), so a reader that needs the record alone
(usermodel/lower.mojo) compiles nothing of a session.

A record of version 4 is
    [4, n, n entries, the record of autograd/program.mojo `program_words` (version 1, 2 or 3) to the end]
and an entry
    [kind, m, m words]
      PROGRAM_STATE_SAVED 1    an estimator (or any state of the library), in the library's own saved form:
      PROGRAM_STATE_OBJECT 2   the same, of an estimator the program CHANGES when it runs (one entry an object):
                               [class byte count, the class's bytes, saved byte count, the saved bytes]
      PROGRAM_STATE_PROGRAM 3  a program an argument named by its file:
                               [n ints, the ints, n floats, their bits, n parameter words, their bits]
bytes eight a word, the first the lowest. A function node of the record names entry k as {"@captured": k}. A record that
captured nothing is written without a table, word for word as before (versions 1 to 3), and those versions still load.

EVERY COUNT COMES FROM A FILE: each is held to the words that remain before it is used, and no sum is formed that a huge
count could wrap. Serial by nature: one pass over one file's words, once per save or load."""
from std.memory import bitcast

#: the version word of a record that begins with a table
comptime PROGRAM_RECORD_VERSION_STATES = 4
comptime PROGRAM_STATE_SAVED = 1
comptime PROGRAM_STATE_OBJECT = 2
comptime PROGRAM_STATE_PROGRAM = 3


def _table_damaged(what: String, why: String) -> Error:
    return Error(what + ": the program's table of captured states is damaged: " + why)


def program_record_start(xi: List[Int64], what: String) raises -> Int:
    """Where the program's own record begins: 0 for one without a table (one compare), else past the table, every
    entry's length held to the words that remain."""
    if len(xi) < 1 or xi[0] != Int64(PROGRAM_RECORD_VERSION_STATES):
        return 0
    if len(xi) < 2 or xi[1] < 1 or xi[1] > Int64(len(xi)):
        raise _table_damaged(what, "its count of entries")
    var at = 2
    for k in range(Int(xi[1])):  # driver-loop: over the captured states
        if len(xi) - at < 2:
            raise _table_damaged(what, "it ends before entry " + String(k))
        if xi[at + 1] < 0 or xi[at + 1] > Int64(len(xi) - at - 2):
            raise _table_damaged(what, "the length of entry " + String(k) + " is not inside the file")
        at += 2 + Int(xi[at + 1])
    if at >= len(xi) or xi[at] == Int64(PROGRAM_RECORD_VERSION_STATES):
        raise _table_damaged(what, "no program follows it")
    return at


def program_record_tail(xi: List[Int64], start: Int) -> List[Int64]:
    """The words from `start` on."""
    var words = List[Int64](capacity=len(xi) - start + 1)
    for k in range(start, len(xi)):  # driver-loop: over the record's words, once per load of a file with a table
        words.append(xi[k])
    return words^


def table_put_bytes(mut xi: List[Int64], bytes: List[UInt8]):
    """[n, the n bytes, eight a word]."""
    var n = len(bytes)
    xi.append(Int64(n))
    for w in range((n + 7) // 8):  # driver-loop: over one saved state's words, once per save
        var word = UInt64(0)
        for b in range(min(8, n - 8 * w)):  # small-loop(one word's bytes)
            word |= UInt64(bytes[8 * w + b]) << UInt64(8 * b)
        xi.append(bitcast[DType.int64](word))


def table_take_count(xi: List[Int64], mut at: Int, end: Int, what: String, name: String) raises -> Int:
    """The count at `at`, of words that must fit before `end`; `at` moves past the count."""
    if at >= end or xi[at] < 0 or xi[at] > Int64(end - at - 1):
        raise _table_damaged(what, "the count of " + name)
    at += 1
    return Int(xi[at - 1])


def table_take_bytes(xi: List[Int64], mut at: Int, end: Int, what: String, name: String) raises -> List[UInt8]:
    """The bytes `table_put_bytes` wrote; `at` moves past them. Refused when they do not fit before `end`."""
    if at >= end or xi[at] < 0 or xi[at] > Int64(8) * Int64(end - at - 1):
        raise _table_damaged(what, "the length of " + name)
    var n = Int(xi[at])
    at += 1
    var bytes = List[UInt8](capacity=n + 8)
    for i in range(n):  # driver-loop: over one saved state's bytes, once per load
        bytes.append(UInt8((bitcast[DType.uint64](xi[at + i // 8]) >> UInt64(8 * (i % 8))) & UInt64(255)))
    at += (n + 7) // 8
    return bytes^
