# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SAVED PROGRAM CARRIES THE STATES ITS NODES NAME (lane w1098, 2026-12-29; Andrew, 2027-01-01: "Programs that directly
reference mutable estimator objects owned by the calling process have serialization restrictions. Those references cannot
safely be transferred to another process without capturing their state"). A function node names a state of the library in
its arguments' JSON text (autograd/function_args.mojo). This module is the ONE place where those names are turned into
what a file may hold, and back:

  in a live program                                        in a file
  {"@make": "PCA", "@state": [n, w0, ..]}                  {"@make": "PCA", "@state": {"@captured": k}}
  {"@make": "PCA", "@state": {"@rebuilt": h}}              the same
  "PCA" {"@state": [..]} or {"@state": {"@rebuilt": h}}    "PCA" {"@state": {"@captured": k}}
  {"@make": "PCA", "@own": h}                              {"@make": "PCA", "@own": {"@captured": k}}
  {"@make": "UserObjective", "program": "<path>"}          {"@make": "UserObjective", "program": {"@captured": k}}

THE SAVE writes entry k of the file's table (autograd/program_table.mojo): the state in the library's own saved form
(core/verify_c.mojo `verify_c_saved_bytes`: a nested estimator, a Pipeline's steps, a search's best, are inside it), ONCE a
distinct state however many nodes name it; an object the program CHANGES (a fit called on an estimator of the caller's
own) once an object, as it is at the save; a program an argument names by its file, by its words, so the file it was
read from may be gone. It is a SNAPSHOT: nothing the caller does to the original afterwards reaches the file. A state the
library does not save, and an estimator freed before the save, are refused in words that name the node and what to do,
before anything is written.

THE LOAD rebuilds each entry ONCE, on the loading library's own column, and writes its handle where the file said
{"@captured": k}: the session holds the rebuilt states until the program is freed, or it closes, each freed once however
many nodes and programs of the file share it (autograd/function_node.mojo `FnNodes.keep_state`). A program of the same
session that takes the loaded one in (a scan's cell, a checkpoint's segment) names the same states, so they then stay until
the session closes (`FnNodes.pin_states`).
A node then runs through the bound state exactly as one made in the session: nothing is looked up at a run. An object the
program changes is the loaded program's own: the first run starts from the snapshot, and each run goes on from the last, as
the caller's object does under the program that was saved.
A REFERENCE IN A FILE IS NEVER FOLLOWED UNCHECKED: k is held to the table, the entry's kind and class to what the node asks
for, and a file that holds a handle (a number of another process) is refused in words.

NESTED PROGRAMS (a scan's cell, a checkpointed segment, a custom operation's two programs) hold their words inside one
node's words. One that holds a function node is decoded, rewritten by the same body and encoded again; its references
name the one table of the file.

A PROGRAM THAT CALLS A PROGRAM (lane w1098a): "Program.run" called on a Program of the caller's own names it as any
estimator is named, by its saved words (autograd/member_node.mojo `member_fitted_text`), and entry k then holds the whole
program, its parameters and its own table of states within it (autograd/session_member.mojo `_export_saved`); the loaded one
runs in a session of its own. Each distinct one is written once. NO CYCLE CAN BE WRITTEN: a program is given as it is then,
by value, so it is whole before the one that calls it exists. A file nested past a cap is refused in words
(session_member.mojo `_PROGRAM_NEST_MAX`).

A PATH THAT IS NOT A PROGRAM'S STAYS A PATH: a data file an argument names (import_model, read_h5ad) and a UserStateSpace's
two programs are read where the call runs; the documentation of Program.save says so.

A FILE OF ANOTHER RELEASE: a state's bytes name the C interface version and schema of the library that wrote them, and are
refused by every other one before anything is made of them (core/member_meta_archive.mojo `meta_state_load`). A load asks
that of every entry first (`_versions_held`), so nothing is made when one is refused.

A PROGRAM GIVEN TO ANOTHER SESSION (`program_carried`: distribute, partition, a scan's cell, a checkpoint's segment, a custom
operation captured elsewhere) takes its rebuilt states along by their words, so it never names a state that the session it
came from frees at its close, and no two workers share one.

COST: a program without a function node or a nested program pays one compare a node at a save and at a load, and is
written word for word as before. A function node's argument bytes are read once a save and once a load. Nothing at a run.
State: none (a save or a load makes a `ProgramStates` and drops it). Serial by nature: one pass over one program's words;
each state's own save and load is the library's. Unsafe memory operations: none."""
from std.memory import bitcast
from core.json_schema_value import json_number_value
from core.native_json_value import (
    JsonDoc, JsonReader, _json_peek, _json_text, _json_ws, json_count, json_item, json_parse,
)
from core.column_forward import COLUMN_FORWARD_ABI_VERSION
from core.member_state_entry import member_state_find
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_DEVICE
from core.package_version_read import schema_hash
from core.saved_parts import saved_blob_versions
from core.verify_c import verify_c_free, verify_c_loaded, verify_c_saved_bytes, verify_c_state_on_gpu
from autograd.function_args import FN_CAPTURED_MARK, FN_MAKE_MARK, FN_OWN_MARK, FN_REBUILT_MARK, FN_STATE_MARK
from autograd.function_node import FnNodes, FN_NODE_FORMAT, OPS_FUNCTION, _fn_text, fn_words_of
from autograd.member_node import _words_text, member_state_words
from autograd.nn_cbw import OPS_CUSTOM_VJP, _fnv, cbw_bind, cbw_from_words
from autograd.nn_ckpt import OPS_CHECKPOINT, ckpt_decode, ckpt_encode
from autograd.nn_scan import OPS_SCAN, OPS_SCAN_CKPT, scan_decode, scan_encode
from autograd.program import OpsProgram, program_from_words, program_words
from autograd.program_table import (
    PROGRAM_RECORD_VERSION_STATES, PROGRAM_STATE_OBJECT, PROGRAM_STATE_PROGRAM, PROGRAM_STATE_SAVED, _table_damaged,
    program_record_start, program_record_tail, table_put_bytes, table_take_bytes, table_take_count,
)
from training.checkpoint import CKPT_SECTION_PROGRAM, read_checkpoint_unchecked

#: what a place in a node's arguments holds (StateSite.kind)
comptime _SITE_WORDS = 0
comptime _SITE_REBUILT = 1
comptime _SITE_OWN = 2
comptime _SITE_PATH = 3
comptime _SITE_RECORD = 4
comptime _SITE_CAPTURED = 5
#: the key a value stands under (StateSite.under)
comptime _UNDER_NONE = 0
comptime _UNDER_STATE = 1
comptime _UNDER_OWN = 2
comptime _UNDER_PROGRAM = 3
#: what a rewriting does with the places it finds
comptime _TO_FILE = 0
comptime _FROM_FILE = 1
comptime _TO_SESSION = 2
#: as `_TO_SESSION`, for programs that several workers run: a caller's own object is refused
comptime _TO_WORKERS = 3
comptime _DEPTH = 128


# ------------------------------------------------------------------ the places of one node's arguments


struct StateSite(Copyable, Movable):
    """One place of a node's arguments that names a state: the bytes [first, end) of its value, what they are, the key
    they stand under, the class the object around them makes, and the number (a handle, an entry) or text (a path)."""
    var kind: Int
    var first: Int
    var end: Int
    var under: Int
    var made: String
    var number: Int
    var text: String
    #: the object around it has not ended yet (its "@make" may follow)
    var open: Bool

    def __init__(out self, kind: Int, first: Int, end: Int, under: Int, number: Int, var text: String):
        self.kind = kind
        self.first = first
        self.end = end
        self.under = under
        self.made = String("")
        self.number = number
        self.text = text^
        self.open = True


def _whole(raw: List[UInt8], mut reader: JsonReader) raises -> Int:
    """The whole number at the reader, every int64 (the lowest too, which the JSON reader's own refuses: a saved state's
    word may be it, -0.0's bits); the reader moves past it."""
    var negative = _json_peek(raw, reader) == 45
    if negative:
        reader.at += 1
    var from_digit = reader.at
    var value = 0  # (kept below zero: the lowest int64 has no positive twin)
    while reader.at < len(raw):  # small-loop(one number's digits)
        var d = Int(raw[reader.at]) - 48
        if d < 0 or d > 9:
            break
        if value < -922337203685477580 or (value == -922337203685477580 and d > 8):
            raise Error("ValueError: a number in a function node's arguments is out of range")
        value = value * 10 - d
        reader.at += 1
    if reader.at == from_digit or (not negative and value == Int.MIN):
        raise Error("ValueError: a function node's arguments hold something else where a whole number stands")
    return value if negative else -value


def _sites_in(raw: List[UInt8], mut reader: JsonReader, mut sites: List[StateSite], under: Int, depth: Int,
              path: String) raises:
    """The value at the reader, which moves past it: the places in it that name a state appended to `sites`. `under`: the
    key it stands under. `path`: the node's path, which is the class of a state the mapping itself holds. One pass of
    the bytes; a key is compared decoded, so an escaped mark is found too."""
    if depth > _DEPTH:
        raise Error("ValueError: a function node's arguments nest deeper than " + String(_DEPTH))
    _json_ws(raw, reader)
    var start = reader.at
    var c = _json_peek(raw, reader)
    if c == 34:  # a text
        var text = _json_text(raw, reader)
        if under == _UNDER_PROGRAM:
            sites.append(StateSite(_SITE_PATH, start, reader.at, under, 0, text^))
        return
    if c == 91:  # a list
        reader.at += 1
        _json_ws(raw, reader)
        if _json_peek(raw, reader) == 93:
            reader.at += 1
            return
        var count = 0
        var numbers = True
        var lists = True
        var form = False  # ([form, program]: a derived form of a program, usermodel/lower.mojo)
        while True:  # small-loop(one list's items; a saved state's words)
            _json_ws(raw, reader)
            var d = _json_peek(raw, reader)
            if count == 0:
                form = d == 34
            numbers = numbers and (d == 45 or (d >= 48 and d <= 57))
            lists = lists and d == 91
            var inner = _UNDER_PROGRAM if (under == _UNDER_PROGRAM and form and count == 1) else _UNDER_NONE
            _sites_in(raw, reader, sites, inner, depth + 1, path)
            count += 1
            _json_ws(raw, reader)
            var e = _json_peek(raw, reader)
            reader.at += 1
            if e == 93:
                break
            if e != 44:
                raise Error("ValueError: a function node's arguments are damaged at byte " + String(reader.at))
        if under == _UNDER_STATE and numbers:
            sites.append(StateSite(_SITE_WORDS, start, reader.at, under, 0, String("")))
        elif under == _UNDER_PROGRAM and lists and count == 3:
            sites.append(StateSite(_SITE_RECORD, start, reader.at, under, 0, String("")))
        return
    if c == 123:  # a mapping
        reader.at += 1
        _json_ws(raw, reader)
        if _json_peek(raw, reader) == 125:
            reader.at += 1
            return
        var from_site = len(sites)
        var made = String("")
        var mark = -1
        var number = 0
        var count = 0
        while True:  # small-loop(one mapping's members)
            _json_ws(raw, reader)
            if _json_peek(raw, reader) != 34:
                raise Error("ValueError: a function node's arguments are damaged at byte " + String(reader.at))
            var key = _json_text(raw, reader)
            _json_ws(raw, reader)
            if _json_peek(raw, reader) != 58:
                raise Error("ValueError: a function node's arguments are damaged at byte " + String(reader.at))
            reader.at += 1
            _json_ws(raw, reader)
            count += 1
            if key == FN_MAKE_MARK and _json_peek(raw, reader) == 34:
                made = _json_text(raw, reader)
            elif under != _UNDER_NONE and (key == FN_REBUILT_MARK or key == FN_CAPTURED_MARK):
                mark = _SITE_REBUILT if key == FN_REBUILT_MARK else _SITE_CAPTURED
                number = _whole(raw, reader)
            else:
                var inner = _UNDER_NONE
                if key == FN_STATE_MARK:
                    inner = _UNDER_STATE
                elif key == FN_OWN_MARK:
                    inner = _UNDER_OWN
                elif key == "program":
                    inner = _UNDER_PROGRAM
                _sites_in(raw, reader, sites, inner, depth + 1, path)
            _json_ws(raw, reader)
            var e = _json_peek(raw, reader)
            reader.at += 1
            if e == 125:
                break
            if e != 44:
                raise Error("ValueError: a function node's arguments are damaged at byte " + String(reader.at))
        for j in range(from_site, len(sites)):  # small-loop(the states this mapping names)
            if not sites[j].open:
                continue
            sites[j].open = False
            if made.byte_length() > 0:
                sites[j].made = made.copy()
            elif depth == 0 and sites[j].under == _UNDER_STATE:
                sites[j].made = path.copy()  # ("PCA" with {"@state": ..}: a saved state as a node)
        if mark >= 0 and count == 1:
            sites.append(StateSite(mark, start, reader.at, under, number, String("")))
        return
    if under == _UNDER_OWN:
        var number = _whole(raw, reader)
        sites.append(StateSite(_SITE_OWN, start, reader.at, under, number, String("")))
        return
    while reader.at < len(raw):  # small-loop(one number's or word's bytes)
        var d = Int(raw[reader.at])
        if d == 44 or d == 93 or d == 125 or d == 32 or d == 10 or d == 13 or d == 9:
            break
        reader.at += 1
    if reader.at == start:
        raise Error("ValueError: a function node's arguments are damaged at byte " + String(start))


def state_sites(raw: List[UInt8], path: String) raises -> List[StateSite]:
    """The places of the arguments `raw` of node `path` that name a state, in their order. A mapping of the caller's own
    data that has a key of the same spelling makes no object of the library, and is left alone."""
    var reader = JsonReader()
    var found = List[StateSite]()
    _sites_in(raw, reader, found, _UNDER_NONE, 0, path)
    var sites = List[StateSite]()
    for k in range(len(found)):  # small-loop(the states one node names: none for most)
        if found[k].made.byte_length() == 0:
            continue
        if found[k].under == _UNDER_PROGRAM and found[k].made != "UserObjective" and found[k].made != "UserModel":
            continue
        sites.append(found[k].copy())
    return sites^


def _state_bytes(raw: List[UInt8], site: StateSite, path: String) raises -> List[UInt8]:
    """The bytes the words [n, w0, w1, ..] of a saved state hold (autograd/member_node.mojo `_saved_bytes`' rule)."""
    var reader = JsonReader()
    reader.at = site.first + 1
    var n = 0
    var bytes = List[UInt8]()
    var count = 0
    while reader.at < site.end:  # driver-loop: over one saved state's words, once per save
        _json_ws(raw, reader)
        var word = _whole(raw, reader)
        if count == 0:
            n = word
        else:
            for b in range(8):  # small-loop(one word's bytes)
                bytes.append(UInt8((word >> (8 * b)) & 255))
        count += 1
        _json_ws(raw, reader)
        reader.at += 1  # (the comma, or the list's end: `_sites_in` read the list whole)
    if n <= 0 or len(bytes) < n or len(bytes) - n > 7:
        raise Error("ValueError: Program.save: " + path + ": \"@state\" does not hold the words of a saved state")
    while len(bytes) > n:  # small-loop(the last word's padding)
        _ = bytes.pop()
    return bytes^


# ------------------------------------------------------------------ the states of one file


struct CapturedState(Copyable, Movable):
    """One entry of the table: a state's class and saved bytes, or a program's words; and, while a file is written or
    read, the live state it was taken from or made into, and the text that stands for it in a loaded node."""
    var kind: Int
    var name: String
    var bytes: List[UInt8]
    var key: Int
    var ints: List[Int64]
    var floats: List[Float32]
    var params: List[Float32]
    var family: Int
    var handle: Int
    var text: String

    def __init__(out self, kind: Int, var name: String):
        self.kind = kind
        self.name = name^
        self.bytes = List[UInt8]()
        self.key = 0
        self.ints = List[Int64]()
        self.floats = List[Float32]()
        self.params = List[Float32]()
        self.family = 0
        self.handle = 0
        self.text = String("")


def _bytes_key(bytes: List[UInt8]) -> Int:
    var h = UInt64(0xCBF29CE484222325)
    for i in range(len(bytes)):  # driver-loop: over one saved state's bytes, once per captured state
        h = _fnv(h, UInt64(bytes[i]))
    return Int(bitcast[DType.int64](h))


def _same_bytes(a: List[UInt8], b: List[UInt8]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # driver-loop: over one saved state's bytes, once per state with an equal key
        if a[i] != b[i]:
            return False
    return True


def _same_ints(a: List[Int64], b: List[Int64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small program's words, once per program named)
        if a[i] != b[i]:
            return False
    return True


def _same_floats(a: List[Float32], b: List[Float32]) -> Bool:
    """The same words, by their bits."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small program's numbers, once per program named)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            return False
    return True


def _float_text(v: Float32) -> String:
    """A float32 as a JSON number that reads back as it (core/json_schema_value.mojo `json_number_value`)."""
    if v != v:
        return String("NaN")
    if v - v != Float32(0.0):
        return String("Infinity") if v > Float32(0.0) else String("-Infinity")
    return String(Float64(v))


def _record_text(e: CapturedState) -> String:
    """A program's words as the value of `program`: [[ints], [floats], [parameters]] (bayes/bayes_schema.mojo
    `bayes_program_record`)."""
    var text = String("[[")
    for k in range(len(e.ints)):  # driver-loop: over a small program's words, once per load
        text += (", " if k > 0 else "") + String(Int(e.ints[k]))
    text += "], ["
    for k in range(len(e.floats)):  # small-loop(the program's float arguments)
        text += (", " if k > 0 else "") + _float_text(e.floats[k])
    text += "], ["
    for k in range(len(e.params)):  # driver-loop: over the program's parameter words, once per load
        text += (", " if k > 0 else "") + _float_text(e.params[k])
    return text + "]]"


def _live_bytes(handle: Int, path: String, mut name: String) raises -> List[UInt8]:
    """The saved form of the live state `handle`, its class into `name`; refused in words that name the node."""
    var family = 0
    try:
        var entry = member_state_find(handle)
        family = entry[].family
        name = entry[].record.name.copy()
    except:
        raise Error("ValueError: Program.save: the estimator that this program's call " + path + " is made on no longer "
            + "exists, so its state cannot be written into the file. Save the program before the estimator is freed, or "
            + "make the estimator in the session")
    try:
        return verify_c_saved_bytes(family, handle, True)
    except error:
        raise Error("ValueError: Program.save: this program's call " + path + " is made on a " + name + " whose state "
            + "has no saved form (" + String(error) + "), so a file cannot carry it. Make the " + name + " in the session "
            + "(the node of its class) and call the method on the object that node returns: the program then holds its "
            + "settings, and makes and fits it again at each run")


def _made_here(bytes: List[UInt8], name: String, mut family: Int) raises -> Int:
    """The state of a file made on THIS library's column, the one the loading session runs on. A saved state whose settings
    name a device (`device='cpu'`, or 'gpu' in a file a CPU library reads) is made there by the library's own load, so it
    is asked for again on this column by name; a class that takes no device stays where the library runs it. The bits are
    the same on every column. Once per captured state per load."""
    var state = 0
    try:
        state = verify_c_loaded(bytes, name, True, family)
    except first:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            try:
                return verify_c_loaded(bytes, name, True, family, MEMBER_ROUTE_DEVICE)
            except:
                pass
        raise first^
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var on_gpu = True
        try:
            on_gpu = verify_c_state_on_gpu(family, state)
        except:
            pass
        if not on_gpu:
            var other_family = 0
            try:
                var other = verify_c_loaded(bytes, name, True, other_family, MEMBER_ROUTE_DEVICE)
                verify_c_free(family, state)
                family = other_family
                return other
            except:
                pass  # (it takes no device, or this column has no kernel of it)
    return state


struct ProgramStates(Movable):
    """The captured states of one file, being written or read (module note)."""
    var entries: List[CapturedState]
    #: a load: the states were rebuilt, and are this struct's until `keep_in` hands them to a session
    var built: Bool

    def __init__(out self):
        self.entries = List[CapturedState]()
        self.built = False

    def holds_objects(self) -> Bool:
        """Whether a captured state is an object the program changes when it runs."""
        for k in range(len(self.entries)):  # small-loop(the captured states)
            if self.entries[k].kind == PROGRAM_STATE_OBJECT:
                return True
        return False

    # -------------------------------------------------------------- the save

    def _of_handle(self, kind: Int, handle: Int) -> Int:
        for k in range(len(self.entries)):  # small-loop(the captured states)
            if self.entries[k].kind == kind and self.entries[k].handle == handle:
                return k
        return -1

    def _add_saved(mut self, name: String, var bytes: List[UInt8], handle: Int) -> Int:
        """The entry of a state no node changes: an equal one that is there already, or a new one."""
        var key = _bytes_key(bytes)
        for k in range(len(self.entries)):  # small-loop(the captured states)
            if (self.entries[k].kind == PROGRAM_STATE_SAVED and self.entries[k].key == key
                    and self.entries[k].name == name and _same_bytes(self.entries[k].bytes, bytes)):
                if self.entries[k].handle == 0:
                    self.entries[k].handle = handle  # (the next node that names it is found by its handle)
                return k
        var e = CapturedState(PROGRAM_STATE_SAVED, name.copy())
        e.bytes = bytes^
        e.key = key
        e.handle = handle
        self.entries.append(e^)
        return len(self.entries) - 1

    def _add_program(mut self, var e: CapturedState) -> Int:
        for k in range(len(self.entries)):  # small-loop(the captured states)
            if (self.entries[k].kind == PROGRAM_STATE_PROGRAM and _same_ints(self.entries[k].ints, e.ints)
                    and _same_floats(self.entries[k].floats, e.floats)
                    and _same_floats(self.entries[k].params, e.params)):
                return k
        self.entries.append(e^)
        return len(self.entries) - 1

    def _capture(mut self, raw: List[UInt8], site: StateSite, path: String) raises -> String:
        """Entry k of the table for one place of a node, as the file names it."""
        var k = -1
        if site.kind == _SITE_WORDS:
            k = self._add_saved(site.made, _state_bytes(raw, site, path), 0)
        elif site.kind == _SITE_REBUILT:
            k = self._of_handle(PROGRAM_STATE_SAVED, site.number)
            if k < 0:
                var name = String("")
                var bytes = _live_bytes(site.number, path, name)
                k = self._add_saved(name, bytes^, site.number)
        elif site.kind == _SITE_OWN:
            k = self._of_handle(PROGRAM_STATE_OBJECT, site.number)
            if k < 0:
                var name = String("")
                var bytes = _live_bytes(site.number, path, name)
                var e = CapturedState(PROGRAM_STATE_OBJECT, name^)
                e.bytes = bytes^
                e.handle = site.number
                self.entries.append(e^)
                k = len(self.entries) - 1
        elif site.kind == _SITE_PATH:
            k = self._add_program(_program_at(site.text, path))
        elif site.kind == _SITE_RECORD:
            k = self._add_program(_program_given(raw, site))
        else:
            raise Error("ValueError: Program.save: " + path + ": \"" + String(FN_CAPTURED_MARK) + "\" names an entry of a "
                + "program file; a call in a session has none")
        return String("{\"") + String(FN_CAPTURED_MARK) + "\": " + String(k) + "}"

    def captured(mut self, p: OpsProgram) raises -> OpsProgram:
        """`p` as a file holds it: every state its nodes name taken into the table. `p` itself when it names none."""
        return _rewritten(p, _TO_FILE, self, 0, String("Program.save"))

    def words(self, p: OpsProgram) -> Tuple[List[Int64], List[Float32]]:
        """The record of `p` (as `captured` answered it) with the table before it; without an entry, `program_words`."""
        var inner = program_words(p)
        if len(self.entries) == 0:
            return inner^
        var xi: List[Int64] = [Int64(PROGRAM_RECORD_VERSION_STATES), Int64(len(self.entries))]
        for k in range(len(self.entries)):  # driver-loop: over the captured states
            ref e = self.entries[k]
            xi.append(Int64(e.kind))
            var at = len(xi)
            xi.append(Int64(0))
            if e.kind == PROGRAM_STATE_PROGRAM:
                xi.append(Int64(len(e.ints)))
                xi.extend(Span(e.ints))
                _put_floats(xi, e.floats)
                _put_floats(xi, e.params)
            else:
                table_put_bytes(xi, List[UInt8](e.name.as_bytes()))
                table_put_bytes(xi, e.bytes)
            xi[at] = Int64(len(xi) - at - 1)
        xi.extend(Span(inner[0]))
        return (xi^, inner[1].copy())

    # -------------------------------------------------------------- the load

    def read_record(mut self, xi: List[Int64], xf: List[Float32], what: String) raises -> OpsProgram:
        """The program of a file's record, its table (if it has one) into this struct: every length held to the file
        (autograd/program_table.mojo). Nothing is made yet, and the nodes still name entries: `bound` binds them."""
        var start = program_record_start(xi, what)
        if start == 0:
            return program_from_words(xi, xf, what)
        if len(self.entries) > 0:
            raise _table_damaged(what, "the file holds two")
        var at = 2
        for k in range(Int(xi[1])):  # driver-loop: over the captured states
            var kind = Int(xi[at])
            var end = at + 2 + Int(xi[at + 1])
            at += 2
            if kind == PROGRAM_STATE_PROGRAM:
                var e = CapturedState(kind, String(""))
                var n = table_take_count(xi, at, end, what, "a program's words")
                e.ints.extend(Span(xi)[at : at + n])
                at += n
                e.floats = _take_floats(xi, at, end, what)
                e.params = _take_floats(xi, at, end, what)
                self.entries.append(e^)
            elif kind == PROGRAM_STATE_SAVED or kind == PROGRAM_STATE_OBJECT:
                var name = table_take_bytes(xi, at, end, what, "a class's name")
                var e = CapturedState(kind, String(from_utf8=Span(name)))
                e.bytes = table_take_bytes(xi, at, end, what, "a saved state")
                self.entries.append(e^)
            else:
                raise _table_damaged(what, "entry " + String(k) + " has the unknown kind " + String(kind))
            if at != end:
                raise _table_damaged(what, "entry " + String(k) + " holds extra words")
        return program_from_words(program_record_tail(xi, start), xf, what)

    def _versions_held(self, what: String) raises:
        """Every captured state was written by a library of this one's C interface version and schema (module note A FILE OF
        ANOTHER RELEASE), asked before any is made. Two words a state, once per load of a file with a table."""
        var library_schema = 0
        var asked = False
        for k in range(len(self.entries)):  # small-loop(the captured states)
            if self.entries[k].kind == PROGRAM_STATE_PROGRAM:
                continue
            if not asked:
                library_schema = schema_hash()
                asked = True
            var abi = 0
            var schema = 0
            if not saved_blob_versions(self.entries[k].bytes, abi, schema):
                continue  # (too short: refused by its own load)
            if abi != COLUMN_FORWARD_ABI_VERSION or schema != library_schema:
                raise Error("ValueError: " + what + ": the program calls a " + self.entries[k].name + " whose state was saved "
                    + "with C API version " + String(abi) + " and schema " + String(schema) + ", and this library has C API "
                    + "version " + String(COLUMN_FORWARD_ABI_VERSION) + " and schema " + String(library_schema) + ". A "
                    + "program file that carries estimators loads only with the Mojolearn release that wrote it: load it "
                    + "with that release, or capture and save the program again with this one")

    def _build(mut self, what: String) raises:
        """Every captured state made, once, on this library's column; a refusal frees those made before it."""
        if self.built:
            return
        self._versions_held(what)
        self.built = True
        for k in range(len(self.entries)):  # driver-loop: over the captured states
            if self.entries[k].kind == PROGRAM_STATE_PROGRAM:
                self.entries[k].text = _record_text(self.entries[k])
                continue
            try:
                var family = 0
                self.entries[k].handle = _made_here(self.entries[k].bytes, self.entries[k].name, family)
                self.entries[k].family = family
            except error:
                self.release()
                var said = String(error)
                if said.find("in the program's table (entry ") >= 0 or said.find("nest too deeply") >= 0:
                    raise Error(said)  # (a program inside this one refused: its own words, not one more frame a level)
                raise Error("ValueError: " + what + ": the saved " + self.entries[k].name + " in the program's table "
                    + "(entry " + String(k) + ") cannot be made again: " + said)
            if self.entries[k].kind == PROGRAM_STATE_SAVED:
                self.entries[k].text = String("{\"") + String(FN_REBUILT_MARK) + "\": " + String(self.entries[k].handle) + "}"
            else:
                self.entries[k].text = String(self.entries[k].handle)
            self.entries[k].bytes = List[UInt8]()  # (made: its bytes are not read again)

    def _bind(self, site: StateSite, path: String, what: String) raises -> String:
        """What stands in a loaded node for one place of the file's; "": the place as it is."""
        if site.kind == _SITE_REBUILT or site.kind == _SITE_OWN:
            raise Error("ValueError: " + what + ": the call " + path + " names a state by a handle, a number of the "
                + "process that wrote the file; a program file names the states of its own table (a damaged file)")
        if site.kind != _SITE_CAPTURED:
            return String("")
        if site.number < 0 or site.number >= len(self.entries):
            raise Error("ValueError: " + what + ": the call " + path + " names captured state " + String(site.number)
                + ", and the file's table holds " + String(len(self.entries)) + " (a damaged file)")
        ref e = self.entries[site.number]
        var want = PROGRAM_STATE_PROGRAM
        if site.under == _UNDER_STATE:
            want = PROGRAM_STATE_SAVED
        elif site.under == _UNDER_OWN:
            want = PROGRAM_STATE_OBJECT
        if e.kind != want or (want != PROGRAM_STATE_PROGRAM and e.name != site.made):
            raise Error("ValueError: " + what + ": the call " + path + " asks for the saved state of a " + site.made
                + ", and entry " + String(site.number) + " of the file's table is "
                + ("a program" if e.kind == PROGRAM_STATE_PROGRAM else "of a " + e.name) + " (a damaged file)")
        return e.text.copy()

    def bound(mut self, p: OpsProgram, what: String) raises -> OpsProgram:
        """`p` (as `read_record` answered it) with every node bound to its rebuilt state. A refusal frees what was made. The
        states are the caller's to `keep_in` a session, or to `release`."""
        self._build(what)
        try:
            return _rewritten(p, _FROM_FILE, self, 0, what)
        except error:
            self.release()
            raise error^

    def keep_in(self, mut nodes: FnNodes, pid: Int):
        """The rebuilt states given to the session that runs program `pid`: it frees them when the last program they were
        given for is freed, or at its close. Once a program of the file (a control flow's file holds two or three); then
        `kept`."""
        if not self.built:
            return
        for k in range(len(self.entries)):  # small-loop(the captured states)
            if self.entries[k].handle != 0:
                nodes.keep_state(self.entries[k].family, self.entries[k].handle, pid)

    def kept(mut self):
        """A session has the rebuilt states now (`keep_in`): `release` frees none of them."""
        for k in range(len(self.entries)):  # small-loop(the captured states)
            self.entries[k].handle = 0

    def release(mut self):
        """The rebuilt states no session took, freed. Never raises. (A save's handles are the caller's: nothing.)"""
        if not self.built:
            return
        for k in range(len(self.entries)):  # small-loop(the captured states)
            if self.entries[k].handle != 0:
                try:
                    verify_c_free(self.entries[k].family, self.entries[k].handle)
                except:
                    pass
                self.entries[k].handle = 0

    # -------------------------------------------------------------- one node

    def _carry(self, site: StateSite, path: String, mode: Int, what: String) raises -> String:
        """What stands for one place in a program given to another session."""
        if site.kind == _SITE_REBUILT:
            var family = member_state_find(site.number)[].family
            return _words_text(member_state_words(family, site.number))
        if site.kind == _SITE_OWN and mode == _TO_WORKERS:
            raise Error("ValueError: " + what + ": this program's call " + path + " changes an estimator that is one "
                + "object, and several workers cannot change it at once. Make the estimator in the session (the node of "
                + "its class) and call the method on the object that node returns: each worker then makes its own")
        return String("")

    def replaced(mut self, raw: List[UInt8], path: String, sites: List[StateSite], mode: Int,
                 what: String) raises -> List[UInt8]:
        """The arguments of node `path` with each of `sites` written as `mode` says."""
        var made = List[UInt8](capacity=len(raw))
        var at = 0
        for s in range(len(sites)):  # small-loop(the states one node names)
            var text = String("")
            if mode == _TO_FILE:
                text = self._capture(raw, sites[s], path)
            elif mode == _FROM_FILE:
                text = self._bind(sites[s], path, what)
            else:
                text = self._carry(sites[s], path, mode, what)
            if text.byte_length() == 0:
                continue
            made.extend(Span(raw)[at : sites[s].first])
            made.extend(text.as_bytes())
            at = sites[s].end
        made.extend(Span(raw)[at : len(raw)])
        return made^


def _put_floats(mut xi: List[Int64], values: List[Float32]):
    xi.append(Int64(len(values)))
    for k in range(len(values)):  # driver-loop: over a captured program's float words, once per save
        xi.append(Int64(Int(bitcast[DType.uint32](values[k]))))


def _take_floats(xi: List[Int64], mut at: Int, end: Int, what: String) raises -> List[Float32]:
    var n = table_take_count(xi, at, end, what, "a program's numbers")
    var values = List[Float32](capacity=n)
    for k in range(n):  # driver-loop: over a captured program's float words, once per load
        var word = Int(xi[at + k])
        if word < 0 or word > 0xFFFFFFFF:
            raise _table_damaged(what, "a program's number is no float32")
        values.append(bitcast[DType.float32](UInt32(word)))
    at += n
    return values^


def _program_at(file: String, path: String) raises -> CapturedState:
    """The program saved at `file`, which an argument of node `path` names. Read once per place that names it."""
    try:
        var ck = read_checkpoint_unchecked(file)
        if ck.section_kind != CKPT_SECTION_PROGRAM:
            raise Error("it is not a saved program")
        var e = CapturedState(PROGRAM_STATE_PROGRAM, String(""))
        e.ints = program_record_tail(ck.ext_ints, program_record_start(ck.ext_ints, String("'") + file + "'"))
        swap(e.floats, ck.ext_floats)
        swap(e.params, ck.param)
        return e^
    except error:
        raise Error("ValueError: Program.save: this program's call " + path + " is given the program saved at '" + file
            + "', which the file to write must carry, and it cannot be read: " + String(error))


def _program_given(raw: List[UInt8], site: StateSite) raises -> CapturedState:
    """The program whose words [[ints], [floats], [parameters]] stand in a node (a loaded one's)."""
    var part = List[UInt8]()
    part.extend(Span(raw)[site.first : site.end])
    var doc = JsonDoc()
    var root = json_parse(doc, part)
    var e = CapturedState(PROGRAM_STATE_PROGRAM, String(""))
    var ints = json_item(doc, root, 0)
    for k in range(json_count(doc, ints)):  # driver-loop: over a small program's words, once per save
        var reader = JsonReader()
        e.ints.append(Int64(_whole(List[UInt8](doc.text[json_item(doc, ints, k)].as_bytes()), reader)))
    for which in range(1, 3):  # small-loop(the floats and the parameters)
        var values = json_item(doc, root, which)
        for k in range(json_count(doc, values)):  # driver-loop: over a small program's numbers, once per save
            var v = Float32(json_number_value(doc.text[json_item(doc, values, k)].copy()))
            if which == 1:
                e.floats.append(v)
            else:
                e.params.append(v)
    return e^


# ------------------------------------------------------------------ a program


def _nests(code: Int) -> Bool:
    """A node whose words hold a program's."""
    return code == OPS_SCAN or code == OPS_SCAN_CKPT or code == OPS_CHECKPOINT or code == OPS_CUSTOM_VJP


def program_calls_functions(p: OpsProgram) -> Bool:
    """Whether a node of `p` may name a state: one compare chain a node."""
    for k in range(len(p.code)):  # driver-loop: over the program's nodes
        if p.code[k] == OPS_FUNCTION or _nests(p.code[k]):
            return True
    return False


def _rewritten(p: OpsProgram, mode: Int, mut table: ProgramStates, depth: Int, what: String) raises -> OpsProgram:
    """`p` with the states its nodes name written as `mode` says, and nothing else changed. It reaches itself for a node
    that holds a program, and no other function of this module does (AGENTS.md part 6: no mutual recursion)."""
    var out = p.copy()
    if not program_calls_functions(p):
        return out^
    if depth > _DEPTH:
        raise Error("ValueError: " + what + ": programs nest too deeply")
    var ints = List[Int](capacity=len(p.ints))
    var i_at: List[Int] = [0]
    for k in range(p.n_nodes()):  # driver-loop: over the program's nodes, once per save or load
        var code = p.code[k]
        var node = List[Int](capacity=p.i_at[k + 1] - p.i_at[k] + 1)
        node.extend(Span(p.ints)[p.i_at[k] : p.i_at[k + 1]])
        if code == OPS_FUNCTION and len(node) >= 5 and node[0] == FN_NODE_FORMAT:
            var at = 3
            var path = _fn_text(node, at, "the function's path")
            var arguments = _fn_text(node, at, "the arguments")
            var raw = List[UInt8](arguments.as_bytes())
            var sites = state_sites(raw, path)
            # (a file's node gets its key from its own words here: a plan is found by the key, so a key of the file's own
            # would let a damaged node run as another call)
            if len(sites) > 0 or mode == _FROM_FILE:
                node = fn_words_of(path, table.replaced(raw, path, sites, mode, what))
        elif _nests(code) and OPS_FUNCTION in node:
            # (a nested program's node codes stand among the words, so one without this number holds no function node)
            var fs = List[Float32]()
            fs.extend(Span(p.fs)[p.f_at[k] : p.f_at[k + 1]])
            if code == OPS_CUSTOM_VJP:
                var op = cbw_from_words(node, fs)
                var forward = _rewritten(op.forward, mode, table, depth + 1, what)
                var backward = _rewritten(op.backward, mode, table, depth + 1, what)
                node = cbw_bind(forward^, backward^, op.saved, op.n_out).words.copy()
            elif code == OPS_CHECKPOINT:
                var segment = ckpt_decode(node, fs)
                var inner = _rewritten(segment.program, mode, table, depth + 1, what)
                node = ckpt_encode(inner, segment.recompute, node[len(node) - 1])[0].copy()
            else:
                var scan = scan_decode(node, fs)
                var inner = _rewritten(scan.cell, mode, table, depth + 1, what)
                node = scan_encode(inner, scan.reverse, scan.has_lengths, node[len(node) - 1], scan.every)[0].copy()
        ints.extend(Span(node))
        i_at.append(len(ints))
    out.ints = ints^
    out.i_at = i_at^
    return out^


def program_read_checked(p: OpsProgram, what: String) raises -> OpsProgram:
    """A program read from a file that has no table (a distributed or a partitioned program's checkpoint, whose states are
    written by their words: `program_carried`): one that names a state by a handle or by an entry is refused in words.
    Once per load."""
    var none = ProgramStates()
    return none.bound(p, what)


def program_carried(var p: OpsProgram, what: String, workers: Bool = False) raises -> OpsProgram:
    """`p`, about to run in another session, with the states its own session rebuilt from a file written into it by their
    words (module note A PROGRAM GIVEN TO ANOTHER SESSION). `workers`: several sessions will run it, so one that changes
    an estimator of the caller's own is refused in words. Once per distribute, partition, scan or custom operation; a
    program without a function node pays one compare a node."""
    if not program_calls_functions(p):
        return p^
    var none = ProgramStates()
    return _rewritten(p, _TO_WORKERS if workers else _TO_SESSION, none, 0, what)
