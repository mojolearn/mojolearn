# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STAMP OF A CALL: what the planner is told of a public function's node beside the node's own words (lane w1251,
2026-12-31; autograd/op_declared.mojo WHAT THE PLANNER IS TOLD OF A CALL BESIDE ITS WORDS, OPN_*).

A call of a public function reaches a Program as the one code 310 (autograd/function_node.mojo): its words are the
function's path and the JSON text of its arguments. What the call does to its operands' storage is in those words
(`op_function_lifetime`). Whether two equal calls answer the same words is not: it is the FUNCTION's, and the library
says it in two places a caller can ask, which are asked here and nowhere else in the planner:
  the function's description   mojolearn_function_describe's flags: it reads or writes the process's state
                               (MOJOLEARN_FUNCTION_PROCESS_STATE, the schema's "process_state"); it writes an array in
                               place (MOJOLEARN_FUNCTION_WRITES_IN_PLACE, an array spec's "inplace")
  the function's signature     mojolearn_function_signature: the names of its parameters. A function that draws takes
                               its seed or its generator by a parameter (AGENTS.md "Defaults are deterministic":
                               core/seed_none.mojo is the one reader of entropy and the one meaning of a None seed, and
                               core/default_stream.mojo the one sequence that moves between calls; both are reached
                               through a seed or generator parameter alone: random_state, seed, rng, random_seed, qrng,
                               generator)

`call_stamps` answers ONE WORD A NODE (OPN_READ; OPN_REPEATABLE; OPN_WORLD):
  OPN_REPEATABLE   every mark of the call's arguments names something the function READS ("@input", "@value",
                   "@complex", "@sparse", "@array", "@dtype", "@shape", "@text", "@table": no tensor to write, no state,
                   no object made or held, no estimator), the front knows the function, it reads and writes no process
                   state and no array in place, and no parameter of its signature holds one of the words a seed or a
                   generator is named by (seed, random, rng, generator). A function that takes a seed is NOT repeatable
                   even where the call gives one: a splitter given no seed draws a new one each call, and a seed's
                   kind is the function's own to read. The safe side throughout: a function the stamp does not prove is
                   never merged.
  OPN_WORLD        the front's process-state flag: the planner starts duplicate elimination anew behind such a call
                   (a profile it sets may change what the operations behind it compute).
  OPN_READ alone   the node was read and is neither: it is never merged and bars nothing.
A function the front does not know, a damaged record, and a process whose image publishes no C functions (a native
check of host words) answer OPN_READ alone: the run refuses such a node in its own words when it reaches it.

NOTHING IS CALLED BUT THE FRONT'S THREE DESCRIBING ENTRIES (find, describe, signature: what autograd/function_node.mojo
`fn_plan_build` asks when the node first runs, and autograd/program_validate.mojo `_function_flags`): no function runs,
no plan of the session is made, no object is constructed, no state of the session is touched.

CARE. Once a plan (autograd/program_optimize.mojo `_duplicates`: once a program and form, once a set of trained
parameters), never in a run: a program without a call pays one walk of its codes; one with calls three questions of the
front a call node. State: none. Unsafe memory operations: the two word lists the front writes through their addresses
(`_flags_of`: the form of autograd/program_validate.mojo `_function_flags`)."""
from std.sys.compile import is_defined
from core.column_forward import column_call7
from core.verify_c import verify_c_function_find, verify_c_function_signature, VERIFY_C_FUNCTION_DESCRIBE, _entry
from autograd.op_declared import (
    op_function_lifetime, OPC_FUNCTION, OPL_UNDECLARED, OPN_READ, OPN_REPEATABLE, OPN_WORLD,
)
from autograd.program import OpsProgram

#: lane w1251: TWO EQUAL CALLS OF A PURE FUNCTION ARE ONE (autograd/program_optimize.mojo `_merge_equal` reads the stamps
#: this file makes). DEFAULT ON BY JUDGMENT (Fable, lane w1251, 2026-12-31; AGENTS.md "Fable judges the optimizer's
#: switches"; no A/B owed): -D MOJOLEARN_GRAPH_FUNCTION_REPEATS_OFF=1 ends it (no stamp is made, no call is merged, and
#: no call bars a merge: the planner of lane w1233). THE REASONING. It removes a whole call (its admission, its launches,
#: its RESULT) and adds none; what it relies on is stated by the library itself (the module note: the two flags, and the
#: closed lists of who reads entropy and who moves the process's sequence), and the stamp takes the safe side wherever a
#: fact is not stated. WHAT WOULD CHANGE IT: a function that answers differently on equal operands and words, has no
#: seed or generator parameter and no process-state flag: then that function's schema is wrong, and the flag is the fix.
#: (It needs the planner to read a call's words at all: lane w1233's switch, autograd/program_optimize.mojo
#: GRAPH_FUNCTION_DECLARED, whose define is read here because that file imports this one.)
comptime GRAPH_FUNCTION_REPEATS = (not is_defined["MOJOLEARN_GRAPH_FUNCTION_REPEATS_OFF"]()
                                   and not is_defined["MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF"]())

#: core/function_call.mojo FUNCTION_PROCESS_STATE and FUNCTION_WRITES_IN_PLACE, restated (the planner compiles nothing of
#: a call; capi/mojolearn_core.h MOJOLEARN_FUNCTION_PROCESS_STATE, MOJOLEARN_FUNCTION_WRITES_IN_PLACE)
comptime _PROCESS_STATE = 536870912
comptime _WRITES_IN_PLACE = 1073741824


def _occurrences(text: String, word: String) -> Int:
    """How many times the bytes of `word` stand in `text`. Once a call node of a plan, over a few hundred bytes."""
    var hay = text.as_bytes()
    var needle = word.as_bytes()
    var n = len(hay)
    var m = len(needle)
    var found = 0
    var at = 0
    while at + m <= n:  # small-loop(the bytes of one node's arguments or of one signature)
        var same = True
        for j in range(m):  # small-loop(a word of at most ten bytes)
            if hay[at + j] != needle[j]:
                same = False
                break
        if same:
            found += 1
        at += 1
    return found


def call_reads_alone(arguments: String) -> Bool:
    """Whether every mark of a call's arguments (a name that begins with "@") is one of the nine that name something
    the function READS (the module note). A text VALUE that spells another mark is read as that mark: the safe side."""
    var marks = _occurrences(arguments, String("\"@"))
    if marks == 0:
        return True
    var plain = (_occurrences(arguments, String("\"@input\"")) + _occurrences(arguments, String("\"@value\""))
                 + _occurrences(arguments, String("\"@complex\"")) + _occurrences(arguments, String("\"@sparse\""))
                 + _occurrences(arguments, String("\"@array\"")) + _occurrences(arguments, String("\"@dtype\""))
                 + _occurrences(arguments, String("\"@shape\"")) + _occurrences(arguments, String("\"@text\""))
                 + _occurrences(arguments, String("\"@table\"")))
    return plain == marks


def signature_takes_seed(signature: String) -> Bool:
    """Whether a parameter of a function's signature is named as a seed or a generator is (the module note): one of the
    four words stands in the signature's text. More than the parameters' names is read (the answers' too): the safe
    side."""
    return (_occurrences(signature, String("seed")) > 0 or _occurrences(signature, String("random")) > 0
            or _occurrences(signature, String("rng")) > 0 or _occurrences(signature, String("generator")) > 0)


def call_stamp_of(reads_alone: Bool, flags: Int, takes_seed: Bool) -> Int:
    """THE ONE RULE (the module note): the stamp of a call the front knows, from the three facts. Host words; a native
    check states it by hand (src/checks/native_tests/autograd_function_calls.mojo)."""
    var stamp = OPN_READ
    if (flags & _PROCESS_STATE) != 0:
        stamp |= OPN_WORLD
    if reads_alone and (flags & (_PROCESS_STATE | _WRITES_IN_PLACE)) == 0 and not takes_seed:
        stamp |= OPN_REPEATABLE
    return stamp


def _text_at(ints: List[Int], mut at: Int, stop: Int) raises -> String:
    """The text at `at` of a function node's words (its byte count, then its bytes, one a word); `at` moves past it.
    A count or a byte that is none raises: the caller answers OPN_READ alone and the run refuses the record."""
    if at >= stop:
        raise Error("a damaged function node record")
    var n = ints[at]
    at += 1
    if n < 0 or n > stop - at:
        raise Error("a damaged function node record")
    var bytes = List[UInt8](capacity=max(n, 1))
    for i in range(n):  # small-loop(one text's bytes, once a call node of a plan)
        var b = ints[at + i]
        if b < 0 or b > 255:
            raise Error("a damaged function node record")
        bytes.append(UInt8(b))
    at += n
    return String(from_utf8=Span(bytes))


def _flags_of(function: Int) raises -> Int:
    """The flags word of function `function` (mojolearn_function_describe); 0 where the front does not answer."""
    var words = List[Int64](length=1, fill=Int64(0))
    var rc = column_call7(_entry(VERIFY_C_FUNCTION_DESCRIBE), function, 0, 0, 0, 0, 0, Int(words.unsafe_ptr()))
    var flags = Int(words[0])
    _ = len(words)  # written through its address above
    if rc != 0:
        raise Error("the front does not describe the function")
    return flags


def _stamp(ints: List[Int], first: Int, stop: Int) raises -> Int:
    """The stamp of the call whose words are ints[first : stop] (autograd/function_node_words.mojo `fn_words_of`:
    [format 1, key low, key high, the path's byte count, its bytes, the arguments' byte count, their bytes])."""
    var at = first + 3
    var path = _text_at(ints, at, stop)
    var arguments = _text_at(ints, at, stop)
    var function = verify_c_function_find(path)
    var flags = _flags_of(function)
    var signature = verify_c_function_signature(function)
    return call_stamp_of(call_reads_alone(arguments), flags, signature_takes_seed(signature))


def call_stamps(p: OpsProgram) -> List[Int]:
    """By node of `p`: THE STAMP of each call (code 310), 0 for every other node; EMPTY for a program that holds no
    call, and in a build with the off switch. Once a plan (the module note, CARE)."""
    var stamps = List[Int]()
    comptime if GRAPH_FUNCTION_REPEATS:
        var some = False
        for k in range(p.n_nodes()):  # driver-loop: over the operations, once a plan
            if p.code[k] == OPC_FUNCTION:
                some = True
        if not some:
            return stamps^
        stamps = List[Int](length=p.n_nodes(), fill=0)
        for k in range(p.n_nodes()):  # driver-loop: over the operations, once a plan
            if p.code[k] != OPC_FUNCTION:
                continue
            stamps[k] = OPN_READ
            if p.i_at[k + 1] - p.i_at[k] < 5 or op_function_lifetime(p.ints, p.i_at[k], p.i_at[k + 1]) == OPL_UNDECLARED:
                continue  # (a tensor to write, or a state: the node's own words bar it from every merge)
            try:
                stamps[k] = _stamp(p.ints, p.i_at[k], p.i_at[k + 1])
            except:
                stamps[k] = OPN_READ  # (the module note: the run refuses such a node in its own words)
    return stamps^
