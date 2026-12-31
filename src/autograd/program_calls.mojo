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

AUDIT w1251a (Fable, 2026-12-31, the second judge), THE STAMP RESTS ON A POSITIVE FACT OF THE SCHEMA, NEVER ON A NAME.
Lane w1251 stamped a call repeatable where nothing spoke against it: no process-state flag, no array written, and no
parameter whose NAME holds seed / random / rng / generator. That last test is a closed list of spellings: a function
written tomorrow that draws through a parameter named otherwise (a key, a stream, a state number), or that reads
entropy or a moving sequence with no parameter at all, is in neither list and would be made one with its twin: a wrong
answer, silently. A fact that is absent is not a fact. So:
  THE FUNCTION'S OWN DECLARATION decides: its schema row says "repeatable": true (two calls with equal arguments
    answer equal words and do nothing else), which mojolearn_function_describe's flags carry as
    MOJOLEARN_FUNCTION_REPEATABLE; and "elementwise": true (each element of its answer depends on the same element of
    its array arguments and on nothing else of them: MOJOLEARN_FUNCTION_ELEMENTWISE). A function whose row says
    neither is stamped neither: never merged, never replayed over many points at once.
  THE OLD TESTS STAY AS FENCES behind the declaration (a row that says repeatable and holds a process-state flag or a
    seed's name is stamped nothing: the generator refuses such a row too, and one whose every call writes an array).
  THE SCHEMA CARRIES THE TWO KEYS since lane w1260 (the generator, the layout, describe and the header:
    ~/mojolearn-evidence/w1251a/for_the_merge.txt part A, applied there). Before, describe wrote 0 for both and no
    call was merged. An array written in place is the CALL's fact now, not the function's: lane w1263's note below.

LANE w1263 (Fable, 2026-12-31, the third read), THE STAMP IS OF THE CALL, BY THE CALL'S OWN WORDS. Lane w1260 put the two
keys in the schema (4,332 rows declare "repeatable"; describe carries both bits), and found that the stamp still refused
every function whose description holds MOJOLEARN_FUNCTION_WRITES_IN_PLACE: describe sets that bit where ANY array of the
function is "inplace", an OPTIONAL out= too, so special.erf and every ufunc with an out= was declared and never stamped,
though its call was given nothing to write. Whether a call writes is the CALL's, not the function's:
  a call that PASSES an array to write is never merged, never elementwise, and nothing behind it is one before it;
  a call that passes none is as repeatable as the function's row says.
HOW A CALL SAYS IT, AND THE FENCE BEHIND THE WORD. The session's binding writes "@inplace" beside every tensor given for an
array the function writes (autograd/function_bind.mojo `_put_written`), which `call_reads_alone` and `op_function_lifetime`
read. But the saved form may be written by hand (a C caller's own mapping, a loaded program), and the session lends a
tensor named WITHOUT the mark as it lends any input (autograd/ops_api.mojo `_function_lend_input`): the function then
writes it and no word of the node says so. So the mark is not the proof. THE PROOF is the function's signature, which the
generator writes (tools/ops/gen_function_schema.py `signature_text`): an array the function writes in place stands in it as
">@x" / ">@+x" (an argument of the reference's), or, where it is no argument of the reference's or an item of one, under
"-", "(" or "%"; a plain "@x" entry is never one. `call_names_written` answers True where the call's text holds the quoted
name of ANY entry of those four kinds (a text VALUE that spells one is read as the name: the safe side). Such a call is
stamped OPN_WORLD (the merge starts anew behind it, as behind an operation that writes in place) and never
OPN_REPEATABLE. Asked only of a function whose description says it writes an array at all: one more question of the
front (its signature) a call node of such a function, once a plan.
WHAT IS NOT CLOSED HERE, AND WHERE IT IS (~/mojolearn-evidence/w1263/for_the_merge.txt part A): such an unmarked call still
declares OPL_LENDS by its words (`op_function_lifetime`: a leaf that asks no front), so the passes that read `written`
alone do not know its write. The door must refuse the form (one test an array argument, once a node a session): then
"a function whose schema writes an array takes a tensor there only under the mark" is enforced, not assumed.

`call_stamps` answers ONE WORD A NODE (OPN_READ; OPN_REPEATABLE; OPN_WORLD; OPN_ELEMENTWISE):
  OPN_REPEATABLE   THE FUNCTION DECLARES IT (the flag above), and: every mark of the call's arguments names something the function READS ("@input", "@value",
                   "@complex", "@sparse", "@array", "@dtype", "@shape", "@text", "@table": no tensor to write, no state,
                   no object made or held, no estimator), the front knows the function, it reads and writes no process
                   state, THE CALL names no array the function writes in place (lane w1263: `call_names_written`; the
                   function may have an out= the call leaves out), and no parameter of its signature holds one of the words a seed or a
                   generator is named by (seed, random, rng, generator). A function that takes a seed is NOT repeatable
                   even where the call gives one: a splitter given no seed draws a new one each call, and a seed's
                   kind is the function's own to read. The safe side throughout: a function the stamp does not prove is
                   never merged.
  OPN_WORLD        the front's process-state flag: the planner starts duplicate elimination anew behind such a call
                   (a profile it sets may change what the operations behind it compute). Lane w1263: and a call that
                   names an array its function writes in place, whatever its marks say (`call_names_written`).
  OPN_ELEMENTWISE  the call is OPN_REPEATABLE and THE FUNCTION DECLARES that it is elementwise in its arrays (the flag
                   above). `program_elementwise` reads it: a program every node of which is elementwise may be replayed
                   over many points in one run (usermodel/replay.mojo, MANY POINTS).
  OPN_READ alone   the node was read and is neither: it is never merged and bars nothing.
A function the front does not know, a damaged record, and a process whose image publishes no C functions (a native
check of host words) answer OPN_READ alone: the run refuses such a node in its own words when it reaches it.

NOTHING IS CALLED BUT THE FRONT'S THREE DESCRIBING ENTRIES (find, describe, signature: what autograd/function_node.mojo
`fn_plan_build` asks when the node first runs, and autograd/program_validate.mojo `_function_flags`): no function runs,
no plan of the session is made, no object is constructed, no state of the session is touched.

CARE. Once a plan (autograd/program_optimize.mojo `_duplicates`: once a program and form, once a set of trained
parameters), never in a run: a program without a call pays one walk of its codes; one with calls two questions of the
front a call node (find, describe), and the third (signature) for a function that declares itself repeatable or writes
an array. Nothing is kept past the plan: a row that loses its declaration is read without it by the next plan. State: none. Unsafe memory operations: the two word lists the front writes through their addresses
(`_flags_of`: the form of autograd/program_validate.mojo `_function_flags`)."""
from std.sys.compile import is_defined
from core.column_forward import column_call7
from core.verify_c import verify_c_function_find, verify_c_function_signature, VERIFY_C_FUNCTION_DESCRIBE, _entry
from autograd.op_declared import (
    op_function_lifetime, OPC_FUNCTION, OPL_UNDECLARED, OPN_READ, OPN_REPEATABLE, OPN_WORLD,
)
# audit w1251a: the elementwise stamp, and what a tensor operation declares of itself (`program_elementwise`)
from autograd.op_declared import OPN_ELEMENTWISE, op_chain_step, CHAIN_STEP_NONE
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

#: LANE w1263's JUDGMENT (Fable, 2026-12-31, the third judge of equal calls; AGENTS.md "Fable judges the optimizer's
#: switches"): THE STAMPS ARE MADE AND THE BARRIERS STAND BY DEFAULT (GRAPH_FUNCTION_REPEATS above: a call of the
#: process's state, and a call that names an array its function writes, start the merge anew behind them: that only
#: keeps operations apart). WHAT A "repeatable" DECLARATION GAINS IS OFF, FOR ONE NAMED DOUBT, WITH ITS RUN:
#:   two equal calls made one (`_merge_equal`), and a program of calls replayed over many points at once
#:   (`program_elementwise`), are taken only with -D MOJOLEARN_GRAPH_FUNCTION_MERGE=1.
#: THE PASS IS PROVED (read through by three judges: the calls' words byte for byte and their operands, the merged
#: value held to its last reader by THE LIFETIME RULE, `_read_together`, a call that passes out= never one with
#: another). ITS PREMISE IS NOT: 4,332 rows declare "repeatable" and 2,192 "elementwise" since lane w1260, and their
#: audit (w1260a) read every declared name's signature and searched the rows for draws, files, clocks and state; it did
#: NOT read most bodies. WHAT ONE FALSE DECLARATION DOES: two calls that answer differently become one, and the second
#: reader is handed the first one's words: A WRONG ANSWER, silently, the same on every vendor (so no identity check
#: sees it); a false "elementwise" hands a solver the wrong rows. WHAT IT GAINS: one call fewer, in a program that
#: makes the same call twice on the same operands, which few programs do. A wrong number against a rare saving, on
#: declarations nobody has yet run twice: not turned on by reading. THE RUN THAT DECIDES IT (the CPU box, generated;
#: its exact form: ~/mojolearn-evidence/w1263/needs.txt line 1): every function that declares "repeatable" called
#: twice with its default example, the two answers compared byte for byte, and an "elementwise" one once more with its
#: array arguments stacked twice. When it passes for every row (a row it fails loses its key, and the generator's
#: check gains the case), this line becomes `GRAPH_FUNCTION_REPEATS and not is_defined["MOJOLEARN_GRAPH_FUNCTION_MERGE_OFF"]()`
#: and nothing else is owed.
comptime GRAPH_FUNCTION_MERGE = GRAPH_FUNCTION_REPEATS and is_defined["MOJOLEARN_GRAPH_FUNCTION_MERGE"]()

#: core/function_call.mojo FUNCTION_PROCESS_STATE and FUNCTION_WRITES_IN_PLACE, restated (the planner compiles nothing of
#: a call; capi/mojolearn_core.h MOJOLEARN_FUNCTION_PROCESS_STATE, MOJOLEARN_FUNCTION_WRITES_IN_PLACE)
comptime _PROCESS_STATE = 536870912
comptime _WRITES_IN_PLACE = 1073741824
#: audit w1251a: the two bits a function's own schema row sets (the module note; core/function_call.mojo
#: FUNCTION_REPEATABLE and FUNCTION_ELEMENTWISE, which lane w1260 put there with the schema's two keys: 2^27 and 2^26,
#: below MOJOLEARN_GIL_FREE's 2^28; mojolearn_function_describe writes them from the function's layout)
comptime _REPEATABLE = 134217728
comptime _ELEMENTWISE = 67108864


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


def call_names_written(arguments: String, signature: String) raises -> Bool:
    """Whether a call's arguments NAME an array its function may write in place (lane w1263; the module note, THE STAMP
    IS OF THE CALL): the quoted name of an entry of the signature's first part that begins ">" (an out=, an array the
    function writes), or of an array ("@") inside an entry that begins "-", "(" or "%" (an array that is no argument of
    the reference's, or an item of one: the generator marks no write there, so each may be one), stands in the
    arguments' text. A plain "@x" entry is never written (tools/ops/gen_function_schema.py `signature_text` tests
    "inplace" before it). Once a call node of a function that writes an array, of a plan: one walk of the signature's
    bytes and one search of the arguments' a fenced name."""
    var text = signature.as_bytes()
    var n = len(text)
    var at = 0
    while at < n:  # small-loop(the entries of one signature's first part)
        var stop = at
        while stop < n and Int(text[stop]) != 44 and Int(text[stop]) != 59:  # small-loop(one entry's bytes: to "," or ";")
            stop += 1
        var lead = Int(text[at]) if stop > at else 0
        if lead == 62 or lead == 45 or lead == 40 or lead == 37:  # ">", "-", "(", "%"
            var piece = at
            while piece < stop:  # small-loop(the names of one entry, ":" between them)
                var to = piece
                while to < stop and Int(text[to]) != 58:  # small-loop(one name's bytes)
                    to += 1
                # the marks before the name; an array where one of them is "@" (every name of a ">" or "%" entry counts)
                var from_at = piece
                var array = lead == 62 or lead == 37
                while from_at < to:  # small-loop(a name's leading marks: at most four)
                    var c = Int(text[from_at])
                    if c == 64:
                        array = True
                    if not (c == 62 or c == 45 or c == 40 or c == 37 or c == 63 or c == 33 or c == 64 or c == 43
                            or c == 124 or c == 38 or c == 42):  # > - ( % ? ! @ + | & *
                        break
                    from_at += 1
                if array and to > from_at:
                    var quoted = List[UInt8](capacity=to - from_at + 2)
                    quoted.append(UInt8(34))
                    for i in range(from_at, to):  # small-loop(one name's bytes)
                        quoted.append(text[i])
                    quoted.append(UInt8(34))
                    if _occurrences(arguments, String(from_utf8=Span(quoted))) > 0:
                        return True
                piece = to + 1
        if stop >= n or Int(text[stop]) == 59:
            break  # (the first part ends at the first ";")
        at = stop + 1
    return False


def call_stamp_of(reads_alone: Bool, flags: Int, takes_seed: Bool, names_written: Bool) -> Int:
    """THE ONE RULE (the module note): the stamp of a call the front knows, from the four facts. Host words; a native
    check states it by hand (src/checks/native_tests/autograd_function_calls.mojo).

    Lane w1263: `names_written` (`call_names_written`: the CALL names an array its function writes in place) took the
    place of the function's MOJOLEARN_FUNCTION_WRITES_IN_PLACE bit in the fence: a function with an optional out= is
    as repeatable as its row says wherever the call leaves the out= out. A call that names one is stamped OPN_WORLD:
    nothing behind it is one before it."""
    var stamp = OPN_READ
    if (flags & _PROCESS_STATE) != 0 or names_written:
        stamp |= OPN_WORLD
    # (audit w1251a: the function's own declaration first; the tests behind it are fences, not the reason)
    if ((flags & _REPEATABLE) != 0 and reads_alone and (flags & _PROCESS_STATE) == 0 and not names_written
            and not takes_seed):
        stamp |= OPN_REPEATABLE
        if (flags & _ELEMENTWISE) != 0:
            stamp |= OPN_ELEMENTWISE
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
    var may_write = (flags & _WRITES_IN_PLACE) != 0
    if (flags & _REPEATABLE) == 0 and not may_write:
        # (audit w1251a: the function does not declare itself, and (lane w1263) writes no array: nothing more is asked
        # of the front; the rule answers READ, with WORLD where the flag says so, whatever the other facts are)
        return call_stamp_of(False, flags, True, False)
    var signature = verify_c_function_signature(function)
    # lane w1263: whether THIS CALL names an array the function writes (asked of a function that writes one at all)
    var names_written = may_write and call_names_written(arguments, signature)
    if (flags & _REPEATABLE) == 0:
        return call_stamp_of(False, flags, True, names_written)
    return call_stamp_of(call_reads_alone(arguments), flags, signature_takes_seed(signature), names_written)


def call_stamps(p: OpsProgram) -> List[Int]:
    """By node of `p`: THE STAMP of each call (code 310), 0 for every other node; EMPTY for a program that holds no
    call, and in a build with the off switch. Once a plan (the module note, CARE)."""
    var stamps = List[Int]()
    comptime if GRAPH_FUNCTION_REPEATS:
        var some = False
        for k in range(p.n_nodes()):  # driver-loop: over the operations, once a plan
            if p.code[k] == OPC_FUNCTION:
                some = True
        # (audit w1251a: ONE way out of the function, after the compile-time branch)
        if some:
            stamps = List[Int](length=p.n_nodes(), fill=0)
            for k in range(p.n_nodes()):  # driver-loop: over the operations, once a plan
                if p.code[k] != OPC_FUNCTION:
                    continue
                stamps[k] = OPN_READ
                if (p.i_at[k + 1] - p.i_at[k] < 5
                        or op_function_lifetime(p.ints, p.i_at[k], p.i_at[k + 1]) == OPL_UNDECLARED):
                    continue  # (a tensor to write, or a state: the node's own words bar it from every merge)
                try:
                    stamps[k] = _stamp(p.ints, p.i_at[k], p.i_at[k + 1])
                except:
                    stamps[k] = OPN_READ  # (the module note: the run refuses such a node in its own words)
    return stamps^


def program_elementwise(p: OpsProgram) -> Bool:
    """Whether EVERY node of `p` is elementwise in its array operands (audit w1251a; the one statement of it, which the
    solvers' replay door asks before it replays a program over many points in one run: usermodel/replay.mojo MANY
    POINTS). A node is elementwise when
      it is one of the session's own elementwise operations with words the session admits: a map of one operand or a
        pair of two, by the operation's own declaration (autograd/op_declared.mojo `op_chain_step`: output word t is a
        function of word t of each operand, an operand that broadcasts aside); or
      it is a call whose function DECLARES it (the stamp, OPN_ELEMENTWISE: the schema's "elementwise": true).
    Nothing is inferred: a view, a reduction, a product of matrices, one more output of a call, a call of a function
    whose row says nothing, and every operation that was not read answer False for the whole program. A program of no
    node (its outputs are its inputs) is elementwise. False in a build with the stamps' off switch.
    Once a program at the door (one walk of the nodes; three questions of the front a call node, two where the
    function does not declare itself repeatable), never in a replay."""
    var stamps = call_stamps(p)
    for k in range(p.n_nodes()):  # driver-loop: over the operations, once a program
        if p.code[k] == OPC_FUNCTION:
            # (lane w1263: a declaration's gain is taken with GRAPH_FUNCTION_MERGE alone: its note)
            if not GRAPH_FUNCTION_MERGE or k >= len(stamps) or (stamps[k] & OPN_ELEMENTWISE) == 0:
                return False
            continue
        var ni = p.i_at[k + 1] - p.i_at[k]
        var nf = p.f_at[k + 1] - p.f_at[k]
        var first = p.ints[p.i_at[k]] if ni > 0 else 0
        var f0 = p.fs[p.f_at[k]] if nf > 0 else Float32(0)
        var f1 = p.fs[p.f_at[k] + 1] if nf > 1 else Float32(0)
        if op_chain_step(p.code[k], p.a_at[k + 1] - p.a_at[k], ni, first, nf, f0, f1) == CHAIN_STEP_NONE:
            return False
    return True
