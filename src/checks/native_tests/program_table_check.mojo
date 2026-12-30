# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# native-check: cpu
"""THE TABLE OF CAPTURED STATES OF A PROGRAM FILE, word by word (lane w1098; autograd/program_table.mojo,
autograd/program_states.mojo). The words are written out by hand; no estimator is made and no library is asked.

  test_a_state_is_captured_once        two nodes that name one saved state [3, 197121] (197121 = 0x030201: the bytes 1, 2,
                                       3) give one entry; the record begins [4, 1, 1, ..] and reads back as the same program
  test_the_lowest_word                 the word -9223372036854775808 is seven bytes 0 and one 128 (-0.0's bytes)
  test_the_callers_data_is_left_alone  a mapping with a key "@own" that makes no object is no reference
  test_damaged_tables_are_refused      each count that is not inside the file, in words
  test_references_are_held             an entry past the table; a handle in a file; an entry of another class or kind
  test_a_state_of_another_release_is_refused   the version, or the class whose schema is another, named before anything is
                                       made
  test_a_files_own_key_is_not_taken    a node's key is made from its own words at a load
  test_a_state_that_two_programs_share         freed with the last program that uses it; a pinned one at the session's close
Serial: a handful of words."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from autograd.function_node import FnNodes, OPS_FUNCTION, fn_words_of
from autograd.program import OpsProgram, program_words
from autograd.program_states import CapturedState, ProgramStates
from autograd.program_table import (
    PROGRAM_STATE_OBJECT, PROGRAM_STATE_SAVED, program_record_start, table_put_bytes, table_take_bytes,
)
from autograd.rankn import ShapeN
from core.column_forward import COLUMN_FORWARD_ABI_VERSION
from core.member_schema_cache import schema_estimator_ref, schema_find_cached

comptime TWO_SCALERS = "{\"@state\": {\"@make\": \"PCA\", \"@state\": [3, 197121]}, \"X\": {\"@input\": 0}}"


def _program(nodes: List[String]) raises -> OpsProgram:
    """A chain of PCA.transform nodes with these arguments, over one input of two rows."""
    var dims: List[Int] = [2, 1]
    var p = OpsProgram()
    p.n_in = 1
    p.in_shapes.append(ShapeN.of(dims))
    p.in_kinds.append(0)
    for k in range(len(nodes)):  # small-loop(a check's nodes)
        p.code.append(OPS_FUNCTION)
        p.args.append(k)
        var words = fn_words_of(String("PCA.transform"), List[UInt8](nodes[k].as_bytes()))
        p.ints.extend(Span(words))
        p.end_node()
    p.outs.append(len(nodes))
    p.out_shapes.append(ShapeN.of(dims))
    return p^


def _arguments(p: OpsProgram, node: Int) raises -> String:
    """The arguments' text of a node: past [format, key, key, n, the path's n bytes], [m, the m bytes]."""
    var at = p.i_at[node] + 3
    at += 1 + p.ints[at]
    var bytes = List[UInt8]()
    for i in range(p.ints[at]):  # small-loop(a check's text)
        bytes.append(UInt8(p.ints[at + 1 + i]))
    return String(from_utf8=Span(bytes))


def _one(text: String) -> List[String]:
    var nodes: List[String] = [text.copy()]
    return nodes^


def test_a_state_is_captured_once() raises:
    var nodes: List[String] = [String(TWO_SCALERS), String(TWO_SCALERS)]
    var p = _program(nodes)
    var states = ProgramStates()
    var q = states.captured(p)
    require(len(states.entries) == 1, "one state named twice is " + String(len(states.entries)) + " entries")
    ref e = states.entries[0]
    require(e.kind == PROGRAM_STATE_SAVED and e.name == "PCA" and len(e.bytes) == 3, "the entry is not PCA's three bytes")
    require(e.bytes[0] == 1 and e.bytes[1] == 2 and e.bytes[2] == 3, "the entry's bytes are not 1, 2, 3")
    var want = "{\"@state\": {\"@make\": \"PCA\", \"@state\": {\"@captured\": 0}}, \"X\": {\"@input\": 0}}"
    for k in range(2):  # small-loop(two nodes)
        require(_arguments(q, k) == want, "node " + String(k) + " holds " + _arguments(q, k))
        require(_arguments(p, k) == TWO_SCALERS, "the capture changed the live program")
    var words = states.words(q)
    # [4, one entry, kind 1, its 4 words: 3 bytes "PCA", 3 bytes 1 2 3], then the record's version 3
    var head: List[Int] = [4, 1, 1, 4, 3, 80 + 67 * 256 + 65 * 65536, 3, 197121, 3]
    for i in range(len(head)):  # small-loop(the table's words)
        require(Int(words[0][i]) == head[i], "word " + String(i) + " of the file is " + String(Int(words[0][i])) + ", want "
                + String(head[i]))
    var back = ProgramStates()
    var r = back.read_record(words[0], words[1], String("check"))
    require(len(back.entries) == 1 and back.entries[0].name == "PCA" and len(back.entries[0].bytes) == 3
            and back.entries[0].bytes[2] == 3, "the table does not read back")
    require(r.n_nodes() == 2 and _arguments(r, 1) == want, "the program after the table does not read back")
    # a program that names no state is written word for word as before
    var plain = _program(_one(String("{\"X\": {\"@input\": 0}}")))
    var none = ProgramStates()
    var same = none.words(none.captured(plain))
    var before = program_words(plain)
    require(len(same[0]) == len(before[0]) and same[0][0] == before[0][0], "a program without a state gained words")


def test_the_lowest_word() raises:
    var states = ProgramStates()
    _ = states.captured(_program(_one(String(
        "{\"@state\": {\"@make\": \"PCA\", \"@state\": [8, -9223372036854775808]}, \"X\": {\"@input\": 0}}"))))
    ref bytes = states.entries[0].bytes
    require(len(bytes) == 8 and bytes[0] == 0 and bytes[6] == 0 and bytes[7] == 128, "the lowest int64 is not its bytes")


def test_the_callers_data_is_left_alone() raises:
    var text = String("{\"weights\": {\"@own\": 3, \"program\": \"a\"}, \"X\": {\"@input\": 0}}")
    var states = ProgramStates()
    var q = states.captured(_program(_one(text)))
    require(len(states.entries) == 0 and _arguments(q, 0) == text, "a mapping of the caller's own was taken for a state")


def _refusal(xi: List[Int64]) -> String:
    try:
        _ = program_record_start(xi, String("check"))
    except error:
        return String(error)
    return String("")


def test_damaged_tables_are_refused() raises:
    var no_entry: List[Int64] = [4, 0, 1, 1]
    require("its count of entries" in _refusal(no_entry), "a table without an entry: " + _refusal(no_entry))
    var many: List[Int64] = [4, 9223372036854775807, 1, 1]
    require("its count of entries" in _refusal(many), "a count past the file: " + _refusal(many))
    var long: List[Int64] = [4, 1, 1, 3, 0, 0]
    require("the length of entry 0" in _refusal(long), "an entry longer than the file: " + _refusal(long))
    var below: List[Int64] = [4, 1, 1, -1, 0, 0]
    require("the length of entry 0" in _refusal(below), "a negative length: " + _refusal(below))
    var bare: List[Int64] = [4, 1, 1, 2, 0, 0]
    require("no program follows" in _refusal(bare), "a table and no program: " + _refusal(bare))
    # a saved state's own length: 9 bytes said, one word there
    var bytes: List[UInt8] = [7, 8, 9]
    var xi = List[Int64]()
    table_put_bytes(xi, bytes)
    var at = 0
    var got = table_take_bytes(xi, at, len(xi), String("check"), String("a saved state"))
    require(len(got) == 3 and got[0] == 7 and got[2] == 9 and at == 2, "three bytes do not read back")
    xi[0] = 9
    at = 0
    var said = String("")
    try:
        _ = table_take_bytes(xi, at, len(xi), String("check"), String("a saved state"))
    except error:
        said = String(error)
    require("the length of a saved state" in said, "nine bytes in one word: " + said)


def _bound_refusal(mut states: ProgramStates, text: String) raises -> String:
    """What a file whose one node holds `text` is refused with; its table is `states`, whose states are taken as made."""
    states.built = True
    try:
        _ = states.bound(_program(_one(text)), String("check"))
    except error:
        return String(error)
    return String("")


def test_references_are_held() raises:
    var none = ProgramStates()
    var past = _bound_refusal(none, String("{\"@state\": {\"@make\": \"PCA\", \"@state\": {\"@captured\": 0}}}"))
    require("names captured state 0, and the file's table holds 0" in past, "an entry past the table: " + past)
    var own = _bound_refusal(none, String("{\"@state\": {\"@make\": \"PCA\", \"@own\": 4294967297}}"))
    require("names a state by a handle" in own, "a handle in a file: " + own)
    var rebuilt = _bound_refusal(none, String("{\"@state\": {\"@make\": \"PCA\", \"@state\": {\"@rebuilt\": 4294967297}}}"))
    require("names a state by a handle" in rebuilt, "a rebuilt state's handle in a file: " + rebuilt)
    var table = ProgramStates()
    table.entries.append(CapturedState(PROGRAM_STATE_SAVED, String("Ridge")))
    table.entries.append(CapturedState(PROGRAM_STATE_OBJECT, String("PCA")))
    var other = _bound_refusal(table, String("{\"@state\": {\"@make\": \"PCA\", \"@state\": {\"@captured\": 0}}}"))
    require("of a Ridge" in other, "an entry of another class: " + other)
    var kind = _bound_refusal(table, String("{\"@state\": {\"@make\": \"PCA\", \"@state\": {\"@captured\": 1}}}"))
    require("asks for the saved state of a PCA" in kind, "an object the program changes, given for a shared state: " + kind)


def _versions_refusal(version: Int, held: String) raises -> String:
    """What a file is refused with whose one state is a PCA's, written with C API version `version` (bytes 40 .. 47, the
    lowest first), its class's schema word 2 (at 48) and its class's TEXT at 56 (3, "PCA", padding to 72). With `held`, PCA's
    word is this library's, and the class `held` (at most 8 letters) stands inside with the word 2."""
    var table = ProgramStates()
    var e = CapturedState(PROGRAM_STATE_SAVED, String("PCA"))
    e.bytes = List[UInt8](length=112, fill=UInt8(0))
    for b in range(8):  # small-loop(one word's bytes)
        e.bytes[40 + b] = UInt8((version >> (8 * b)) & 255)
    e.bytes[48] = 2
    e.bytes[56] = 3
    var own: List[UInt8] = [80, 67, 65]  # "PCA"
    for b in range(3):  # small-loop(a class's name)
        e.bytes[64 + b] = own[b]
    if held.byte_length() > 0:
        var word = schema_estimator_ref(schema_find_cached(String("PCA")))[].schema_word
        for b in range(8):  # small-loop(one word's bytes)
            e.bytes[48 + b] = UInt8((word >> (8 * b)) & 255)
        e.bytes[72] = 1  # one other class: its TEXT at 80, its word at 96
        e.bytes[80] = UInt8(held.byte_length())
        var name = held.as_bytes()
        for b in range(len(name)):  # small-loop(a class's name)
            e.bytes[88 + b] = name[b]
        e.bytes[96] = 2
    table.entries.append(e^)
    var said = String("")
    try:
        _ = table.bound(_program(_one(String("{\"@state\": {\"@make\": \"PCA\", \"@state\": {\"@captured\": 0}}}"))),
                        String("check"))
    except error:
        said = String(error)
    require(not table.built, "a state was asked for before the versions were read")
    return said^


def test_a_state_of_another_release_is_refused() raises:
    """By the C interface version, by the schema of the state's own class, and by that of a class inside it."""
    var version = _versions_refusal(1, String(""))
    require("calls a PCA whose state was saved with C API version 1 " in version, "another version's: " + version)
    require("load it with that release, or capture and save the program again" in version, "what to do: " + version)
    var schema = _versions_refusal(COLUMN_FORWARD_ABI_VERSION, String(""))
    require("calls a PCA whose state was saved with another schema of PCA (2;" in schema, "another schema's: " + schema)
    var inside = _versions_refusal(COLUMN_FORWARD_ABI_VERSION, String("Ridge"))
    require("calls a PCA whose state was saved with another schema of Ridge (2;" in inside, "a class inside: " + inside)
    var unknown = _versions_refusal(COLUMN_FORWARD_ABI_VERSION, String("Nothing"))
    require("holds a Nothing, a class this library does not describe" in unknown, "an unknown class: " + unknown)


def test_a_files_own_key_is_not_taken() raises:
    """A node's key (its words 1 and 2) is made from its text at a load: a plan is found by it."""
    var p = _program(_one(String("{\"X\": {\"@input\": 0}}")))
    var one = p.ints[1]
    var two = p.ints[2]
    p.ints[1] = one + 1
    var none = ProgramStates()
    var q = none.bound(p, String("check"))
    require(q.ints[1] == one and q.ints[2] == two, "a node kept the key that the file gave it")


def test_a_state_that_two_programs_share() raises:
    """State 7 is used by programs 1 and 2, state 8 by program 2 alone; 9 is program 3's, which a scan takes in."""
    var nodes = FnNodes()
    nodes.keep_state(0, 7, 1)
    nodes.keep_state(0, 7, 2)
    nodes.keep_state(0, 8, 2)
    nodes.keep_state(0, 9, 3)
    nodes.pin_states(3)
    nodes.free_program(1)
    require(len(nodes.kept_states) == 3 and nodes.kept_states[0] == 7, "a state another program uses was let go")
    nodes.free_program(2)
    nodes.free_program(3)
    require(len(nodes.kept_states) == 1 and nodes.kept_states[0] == 9, "the states left are not the pinned one alone")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
