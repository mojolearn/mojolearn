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
HOW A CALL SAYS IT: THE MARK, AND THE MARK ALONE (lane w1267, 2026-12-31). The session's binding writes "@inplace" beside
every tensor given for an array the function writes (autograd/function_bind.mojo `_put_written`), which `call_reads_alone`
and `op_function_lifetime` read. A node whose words name such an array WITHOUT the mark (a program file nobody of this
library wrote) was lent the tensor as any input is, and the function wrote it with no word saying so. Lane w1263 fenced
the stamp against that from the function's signature (`call_names_written`: a second source, read by the merge alone,
while the views, the hoist, the chains, the memory plan and the solvers' replay read the mark). The cause is closed where
it was: the node's plan REFUSES the form before anything runs (autograd/function_node.mojo `fn_plan_marks`, one question
of the front an unmarked array argument, once a node a session; every executor of a program's words makes its plans
there). So a call that runs and writes an operand carries the mark, the mark is OPL_UNDECLARED, and such a node is never
handed to `_stamp` (`call_stamps`) and bars every merge behind it by its own lifetime (autograd/program_optimize.mojo
`_merge_equal`). REMOVED with it (lane w1267): `call_names_written`, the fourth fact of `call_stamp_of`, and the
signature asked of a function that writes an array and declares nothing.

`call_stamps` answers ONE WORD A NODE (OPN_READ; OPN_REPEATABLE; OPN_WORLD; OPN_ELEMENTWISE):
  OPN_REPEATABLE   THE FUNCTION DECLARES IT (the flag above), and: every mark of the call's arguments names something the function READS ("@input", "@value",
                   "@complex", "@sparse", "@array", "@dtype", "@shape", "@text", "@table": no tensor to write, no state,
                   no object made or held, no estimator), the front knows the function, it reads and writes no process
                   state (the function may have an out=: a call that is given one carries "@inplace" and never comes
                   here; one that leaves it out writes nothing), and no parameter of its signature holds one of the words a seed or a
                   generator is named by (seed, random, rng, generator). A function that takes a seed is NOT repeatable
                   even where the call gives one: a splitter given no seed draws a new one each call, and a seed's
                   kind is the function's own to read. The safe side throughout: a function the stamp does not prove is
                   never merged.
  OPN_WORLD        the front's process-state flag: the planner starts duplicate elimination anew behind such a call
                   (a profile it sets may change what the operations behind it compute).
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
front a call node (find, describe), and the third (signature) for a function that declares itself repeatable. Nothing is kept past the plan: a row that loses its declaration is read without it by the next plan. State: none. Unsafe memory operations: the two word lists the front writes through their addresses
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

#: WHAT A DECLARATION GAINS, AND THE TWO RUNS THAT TURN IT ON (lane w1263's judgment, Fable, 2026-12-31, kept by lane
#: w1267, the fourth judge; AGENTS.md "Fable judges the optimizer's switches"). THE STAMPS ARE MADE AND THE BARRIER
#: STANDS BY DEFAULT (GRAPH_FUNCTION_REPEATS above: a call of the process's state starts the merge anew behind it,
#: which only keeps operations apart). The two GAINS are each OFF for one named doubt:
#:   GRAPH_FUNCTION_MERGE    two equal calls of a function whose row says "repeatable" are one call (`_merge_equal`)
#:   GRAPH_FUNCTION_POINTS   a program of calls whose rows say "elementwise" is replayed over many points in one run
#:                           (`program_elementwise`; usermodel/replay.mojo MANY POINTS)
#: THE PASSES ARE PROVED (read through by four judges: the calls' words byte for byte and their operands, the merged
#: value held to its last reader by THE LIFETIME RULE, `_read_together`, a call that is given an out= never one with
#: another; the door's proof of the same bits a point: autograd/program_slots.mojo). THEIR PREMISES ARE NOT: 4,332 rows
#: declare "repeatable" and 2,192 "elementwise" since lane w1260, and their audit (w1260a) read every declared name's
#: signature and searched the rows for draws, files, clocks and state; it did NOT read most bodies. WHAT ONE FALSE
#: DECLARATION DOES: two calls that answer differently become one and the second reader is handed the first one's
#: words, or a solver is handed another point's row: A WRONG ANSWER, silently, the same on every vendor (so no identity
#: check sees it). That is a doubt reading cannot settle and a run can, so it is not turned on by reading.
#: THE RUNS, ONE A PREMISE (lane w1267 wrote both; the commands: ~/mojolearn-evidence/w1267/needs.txt):
#:   "repeatable"    tools/ops/declared_twice_cases.py: every declared function's own default-settings case called
#:                   twice, and once more after another function ran between, every field of the three answers the
#:                   same bits (the C program's member-case replay; no build define needed)
#:   "elementwise"   tools/ops/elementwise_door_check.py + src/checks/replay_points_check.mojo: every declared function
#:                   through the solvers' door at a, at b and at [a, b], the bits compared (a library built with
#:                   -D MOJOLEARN_GRAPH_FUNCTION_MERGE=1, which takes both gains before the flips)
#: WHAT DECIDES EACH FLIP (the judgment, made now): a run on the CPU library and on one GPU library in which every
#: declared function is OK. A function that DIFFERS loses its key (and tools/ops/gen_function_schema.py
#: `check_declared` gains the case that would have refused it); a declared function with NO CASE has shown nothing and
#: loses its key too, or gets a case. With no line left but OK, the premise's word below becomes True: ONE LINE, and
#: nothing else is owed: no A/B (the gain removes a call, or P - 1 replays of P; it adds one compare a call node of a
#: plan). The two flips are independent: a clean "repeatable" run turns the merge on whatever the door's run says.
#: AFTER A FLIP -D MOJOLEARN_GRAPH_FUNCTION_MERGE_OFF=1 / -D MOJOLEARN_GRAPH_FUNCTION_POINTS_OFF=1 end the gain;
#: BEFORE IT -D MOJOLEARN_GRAPH_FUNCTION_MERGE=1 takes both (the form every check and command written so far uses).
#: LANE w1376 (Fable, 2026-12-31, the fifth judge; Andrew: on where obviously right, off only with a named doubt written
#: beside the switch). BOTH STAY OFF, EACH FOR THE ONE DOUBT NAMED ABOVE, and nothing else is owed for either: the passes
#: were read through again and are right given their premises; the premises are 4,332 and 2,192 rows' declarations,
#: whose bodies were not read one by one, and a false one is a wrong answer that is the same on every vendor. Neither
#: deciding run has been made (no library of this wave's families was built when this was written). What this lane adds:
#:   A THIRD GAIN UNDER THE MERGE'S WORD: a call that is repeatable and reads only what a fit (or a loop's call) does not
#:     write is constant for the fit and is not run after its first step (autograd/program_optimize.mojo
#:     `fold_nodes_stamped`, A CALL). Its premise is the merge's, a row's "repeatable", so it takes the merge's word and
#:     the merge's run: _REPEATABLE_ROWS_RUN_TWICE turns both on, -D MOJOLEARN_GRAPH_FUNCTION_MERGE=1 takes them before.
#:   MORE EVIDENCE UNDER THE PREMISES, no proof of them and no build define: tools/ops/gen_gradient_checks.py calls every
#:     function that has a derivative rule, at its default case, through a saved program's replay at the points of a
#:     stencil. A function whose answer there is no function of its arguments alone leaves a numerical derivative whose
#:     error does not fall. The two runs above stay the deciders.
comptime _REPEATABLE_ROWS_RUN_TWICE = False  # THE ONE LINE OF THE MERGE'S FLIP (the twice check clean: True)
comptime _ELEMENTWISE_ROWS_RUN_AT_THE_DOOR = False  # THE ONE LINE OF THE POINTS' FLIP (the door check clean: True)
comptime GRAPH_FUNCTION_MERGE = (GRAPH_FUNCTION_REPEATS and not is_defined["MOJOLEARN_GRAPH_FUNCTION_MERGE_OFF"]()
                                 and (_REPEATABLE_ROWS_RUN_TWICE or is_defined["MOJOLEARN_GRAPH_FUNCTION_MERGE"]()))
comptime GRAPH_FUNCTION_POINTS = (GRAPH_FUNCTION_REPEATS and not is_defined["MOJOLEARN_GRAPH_FUNCTION_POINTS_OFF"]()
                                  and (_ELEMENTWISE_ROWS_RUN_AT_THE_DOOR or is_defined["MOJOLEARN_GRAPH_FUNCTION_MERGE"]()))

#: core/function_call.mojo FUNCTION_PROCESS_STATE, restated (the planner compiles nothing of a call;
#: capi/mojolearn_core.h MOJOLEARN_FUNCTION_PROCESS_STATE)
comptime _PROCESS_STATE = 536870912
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


def call_stamp_of(reads_alone: Bool, flags: Int, takes_seed: Bool) -> Int:
    """THE ONE RULE (the module note): the stamp of a call the front knows, from the three facts. Host words; a native
    check states it by hand (src/checks/native_tests/autograd_function_calls.mojo).

    The function's MOJOLEARN_FUNCTION_WRITES_IN_PLACE bit is no part of it (lane w1263): a function with an optional
    out= is as repeatable as its row says wherever the call leaves the out= out, and a call that is given one never
    comes here (lane w1267: it carries "@inplace", or its node's plan is refused; the module note)."""
    var stamp = OPN_READ
    if (flags & _PROCESS_STATE) != 0:
        stamp |= OPN_WORLD
    # (audit w1251a: the function's own declaration first; the tests behind it are fences, not the reason)
    if (flags & _REPEATABLE) != 0 and reads_alone and (flags & _PROCESS_STATE) == 0 and not takes_seed:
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
    if (flags & _REPEATABLE) == 0:
        # (audit w1251a: the function does not declare itself: nothing more is asked of the front; the rule answers
        # READ, with WORLD where the flag says so, whatever the other facts are)
        return call_stamp_of(False, flags, True)
    return call_stamp_of(call_reads_alone(arguments), flags,
                         signature_takes_seed(verify_c_function_signature(function)))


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
            # (lane w1263: a declaration's gain is taken behind its own word; lane w1267: the points' word)
            if not GRAPH_FUNCTION_POINTS or k >= len(stamps) or (stamps[k] & OPN_ELEMENTWISE) == 0:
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
