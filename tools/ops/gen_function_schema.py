#!/usr/bin/env python3
"""THE FUNCTION SCHEMA GENERATOR (lane R2 GEN-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md section 4, with
the CALL LAYOUT lane F0 FUNCTION-CORE implemented: ~/mojolearn-evidence/briefs-20261205/p3-f0-RESULT.md CONTRACT
DEVIATIONS 1-2 and SHARED NEEDS "R2"; the structs are core/function_call.mojo's).

core/schema/functions/<group>.json is the single source of truth of a public FUNCTION's C form, as core/schema/*.json
is of an estimator's: its named values (the estimator grammar's params), its arrays, its outputs, its shape symbols
and the core entry it calls. A file is named by its GROUP (the lane that writes it); several files may carry one
`module`; a public path given twice is refused. This tool reads every file (imports nothing of the package, compiles
nothing) and writes:

    core/function_schema_table.mojo        what core/function_route.mojo reads (lane F0): FUNCTION_SCHEMA_COUNT,
                                           `function_schema_path(i)`, `function_schema_params(i)`
                                           (an ordinary SchemaEstimator: the params, packed into the request's words)
                                           and `function_schema_layout(i)` (a FunctionLayout: the entry, the request's
                                           counts, the shape symbols, the arrays, the outputs). It imports no entry
                                           file (the route rows do). Lane w55-fn-verify-tables (2026-12-13): it is the
                                           INDEX of a PACKED table held per library unit (the note at `mojo_text`):
    core/function_schema_rows_<owner>.mojo each unit's (and the front's) functions as packed rows
    core/function_schema_rows.mojo         their single-library form, and its split form
    capi/split/front/core/function_schema_rows.mojo
    core/function_layout_decode.mojo       the one decoder of a packed call layout
    capi/mojolearn_functions.h             documentation of each function's values, arrays and outputs (no symbol per
                                           function: the C caller finds a function once by its public path)
    capi/tests/conformance.d/              THE ONE SET OF CASES every runner and tool reads, one file a unit and an
                                           index, C included (function_smoke.c
                                           through capi/tests/function_cases_load.h; the tools through
                                           tools/ops/conformance_cases.py `read_cases_file`): gen_member_schema.py's
                                           member conformance records, built in memory, and one generic case per
                                           function (spec 4.5, the X records): its lanes' cases INLINE (values,
                                           arrays as data, expectations; at most CASE_ELEMENTS_MAX elements a case;
                                           lane P3-W1B) or "owes_case", its oracle fixture as `source` (provenance,
                                           never a file a runner opens), the refusal the schema states, the unknown
                                           keyword, the data outputs; then the default-settings cases, one per
                                           public function and method (conformance_cases.py `default_records`,
                                           each function output's presence at the defaults from
                                           `call_presence`; capi/tests/default_cases_listed.json the operations
                                           without one and why). (lane cases-one, 2026-12-10: the two JSON
                                           documents it was written from, capi/tests/conformance.json and
                                           function_conformance.json, are in-memory only: no file)
    (the manifest's "functions" array is written by tools/ops/gen_member_schema.py, which calls `load_functions`:
    one writer per file, and the schema hash covers the functions)

    python3 tools/ops/gen_function_schema.py            write them
    python3 tools/ops/gen_function_schema.py --check    rc 1 when a file differs from what the JSON gives, a JSON
                                                        breaks rule zero, or a command-line function names a
                                                        command or flag the shipped adapter lacks

RULE ZERO (as tools/ops/gen_member_schema.py): every unknown key at every level, every unknown value of an enumerated
key, every unknown {placeholder} and every value of the wrong JSON shape is refused, naming file, function, param /
array / output and key; every problem of every file is collected before the run stops.

THE REQUEST (F0): a descriptor entry takes `addresses`, `ints` and `floats` words, a words entry one list of `words`
Int64 words. Every value, shape symbol, array, output, capacity and fixed word names the word it goes to; GEN refuses a
word outside the request and two things in one word. The params' words become the SchemaEstimator's NEW words (F0
reads the packed list AS the request's int and float spans): {"int": k} -> SCHEMA_PACK_WORD_BITS k; {"float": k} ->
SCHEMA_PACK_WORD ints + k; {"word": k} -> WORD_BITS (an integer reading) or WORD (a float reading); {"address": k}
-> SCHEMA_PACK_AUX k.

THE ENTRY CHECK (spec 4.3): `entry.host` / `entry.device` name "<file>.mojo <function>" (the function exists);
`entry.table` is the `comptime <PREFIX>_ABI = "<table>"` (or `_ABI_NAME`) of that file or of a file it imports from;
the operation is listed by `<PREFIX>_OPERATIONS` (the machine-read "code name ...;" line, or a count) or below
`<PREFIX>_OPERATION_COUNT`; a descriptor entry's counts are its `<PREFIX>_ADDRESSES` / `_INTS` / `_FLOATS` (given in the
JSON too, they must agree).

The files are independent units but the outputs are four small files: serial by nature (well under a second).
"""
import argparse
import ast
import importlib.util
import json
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import function_schema_file  # noqa: E402  (tools/ops: a file's "shared" words)
import program_compositions  # noqa: E402  (tools/ops, lane w1473: what a "composed" row may say)

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"  # the Mojo import root (2026-12-09): the schema, the outputs and the refs it reads are under it
FUNCTION_DIR = SRC / "core" / "schema" / "functions"
MOJO_OUT = SRC / "core" / "function_schema_table.mojo"
C_OUT = SRC / "capi" / "mojolearn_functions.h"
CASES_DIR = SRC / "capi" / "tests"
# lane adapters-thin (Layer 3): the one line-format set of cases (lane cases-one, 2026-12-10: written from the member and
# function conformance documents built in memory; function_conformance.json and conformance.json are no files): the index;
# the parts, one a unit, lie beside it (tools/ops/conformance_cases.py ONE PART A UNIT)
LINE_CASES_OUT = SRC / "capi" / "tests" / "conformance.d" / "case_index.cases"

# ---- RULE ZERO: the allow-lists (spec 4.3 with F0's call layout)

FILE_KEYS = {"module", "functions", "source", "note",
             # lane w656 (SCIPY_NUMPY_ALIGNMENT T9, decision D4: frozen distributions, an additional form under "The
             # interface hierarchy" point 4): {"holds": [names], "doc": text, "note"?}: the module is ALSO a frozen
             # distribution, scipy.stats.norm(loc, scale): an object that holds these arguments of every function of
             # the file (each function's signature has exactly these names in this order, and its own arguments,
             # none, one or several, among them; lane w705b: was one, the first) and whose methods are the file's
             # functions called with them. Manifest only: each function's
             # entry carries "frozen" ({"holds", "doc"}); every adapter renders the object over the same function
             # calls (no entry, no body of its own: `frozen_problems`)
             "frozen",
             # lane w779: the module's OBJECTS that hold a fit (scipy.interpolate's classes): `attach_objects`' note
             "objects",
             # lane w705b: what the file's functions have in common, written out by tools/ops/function_schema_file.py
             "shared",
             # lane w1260: which of the file's functions are "repeatable" and "elementwise" (FUNCTION_KEYS), by their names,
             # written out by the same file
             "declares",
             # lane w745: the file is a row of core/schema/function_templates/<template>.json (the same module)
             "template", "row"}
#: lane w656: a file's "frozen" object's keys
FROZEN_KEYS = {"holds", "doc", "note"}
#: lane w779: the keys of a file's "objects" entry, of its methods and of its rules (`attach_objects`)
OBJECT_KEYS = {"name", "doc", "note", "makes", "signature", "fit", "keeps", "defaults", "methods", "statics", "tuples",
               "varargs", "operators", "operand"}
OBJECT_METHOD_KEYS = {"name", "function", "signature", "names", "answers", "sets", "varargs", "needs", "apart", "drops", "in_place",
                      "returns"}
#: lane w805: the further keys of a row with methods and of a method (`object_stand_ins`). Lane w823 (the merge of lanes
#: w805 and w813): "stands_for" is the ONE key for the held array an object is where a function takes an array; lane
#: w813's "given", the same thing under a second name, is this key's "array" with "all_languages": true
OBJECT_KEYS |= {"stands_for", "takes_frozen"}
OBJECT_METHOD_KEYS |= {"operators", "property"}
#: lane w813: an object's "operators" by their symbols: the methods they are ("reflected": of a value on the left)
OBJECT_OPERATOR_KEYS = {"object", "value", "reflected", "alone"}
OBJECT_RULE_KEYS = {"param", "value", "when"}
#: lane w1188: the symbols of that table that Python alone has (A @ B, A @ x, A ** p of a LinearOperator): the "value" form of
#: "@" is a method that answers no object. Kept in the record as "python_operators", which the other languages do not read:
#: they call the methods
OBJECT_PYTHON_OPERATORS = ("@", "**")
#: lane w1232a (numpy.poly1d's p[k], p == q, p(q)): the symbols of that table that are no arithmetic, each with its one form.
#: They, and a "/" of two objects whose method answers no object (p / q is the quotient and the remainder), are kept in the
#: record as "spellings", which every language reads that has a natural spelling for them (`object_operators`)
OBJECT_SPELLINGS = {"[]": "value", "==": "object", "()": "object"}
#: audit w1000a: where a call answers an object among other values (Rotation.align_vectors: the rotation, then numbers), or
#: only for one value of an argument (RotationSpline's __call__ at order 0): "wraps", {"output", "object"} of a static and
#: {"argument", "value", "object"} of a method (`object_wraps`). Python's; the other languages answer the outputs
OBJECT_STATIC_KEYS = {"name", "function", "source", "wraps"}
OBJECT_METHOD_KEYS |= {"wraps"}
#: audit w1105a: a method whose reference answers further outputs beside the object when asked (Rotation.reduce's
#: return_indices): "python_beside", {"param": the function's argument that asks, "outputs": {an output: the method's own
#: argument it is of; None stands for the output of one not given}} (`object_beside`). Python's; a language whose method
#: answers one type has the function itself for it, which stays public there (tools/ops/method_bodies.py)
OBJECT_METHOD_KEYS |= {"python_beside"}
#: lane w1232a (audit w1239a's hunk, scipy.odr): "ready": true, of a row that makes another's object and needs no argument: the
#: module holds the object itself (odr.unilinear is a Model), whose fit is called when it is first used. A value in Python,
#: Julia, R and MATLAB; a call without arguments in C++, Rust, Go, Mojo and Lean, whose module-level values are made before
#: the library is loaded, or have no error to answer
OBJECT_KEYS |= {"ready"}
#: "remembers" of a method that answers no object, {an optional argument of the object's methods: the output of this one it is
#: when it is not given} (ODR.restart's last_work, the work of the last Output of run or restart). Every language's method
#: takes the argument; Python, whose objects change, keeps the last answer as `output` and gives it by itself
OBJECT_METHOD_KEYS |= {"remembers"}
#: lane w1330 (NumPyro's SVI.run(rng_key, num_steps, *args, stable_update=False)): "python_args", the method's own optional array that
#: the reference takes as *args: Python's def has it so, several arrays go as their numbers one behind another, and every argument
#: after it goes by name. The other languages take the one array under its name
OBJECT_METHOD_KEYS |= {"python_args"}
#: lane w1338 (NumPoly's poly(1, q1=[0, 1, 2])): "python_names" of a method with "varargs", the stem of the names its several
#: arguments go by in Python: "q" takes each in its place or as q0, q1, ..
OBJECT_METHOD_KEYS |= {"python_names"}
#: lane S13 (an equation written as D(x) == v): "python_symbols" of an in_place method of an object that is declared by names:
#: "answers": Python's method answers the symbol of the name its first argument gives, whose operators write the text of an expression
#: (_runtime.py `_Symbol`); "takes": its one argument, a list of texts, is written in Python as several arguments, each a text or
#: what two symbols make with ==. The class then has D and symbol too. The other languages write the texts themselves
OBJECT_METHOD_KEYS |= {"python_symbols"}
#: lane w1305 (scipy.sparse's sparray and spmatrix, isspmatrix and the isspmatrix_<format> tests): "family", the name of the
#: base class a reference has the object's class under, for its users' isinstance; "family_tests", the reference's functions that
#: say of a value whether it is of this class, or of one of several. Which class of a language a value is of is no argument of a C
#: function, so they are data of the object, for a language to write its own way: Python has both, as public names of the module
OBJECT_KEYS |= {"family", "family_tests"}
#: lane w1449: an object is an operation of the catalog with a line of its own, so it has the two words that the catalog alone reads
#: (gen_member_schema.py `check_catalog_words`), as a function and an estimator have. In no record: no language sees them
OBJECT_KEYS |= {"keywords", "since"}
FUNCTION_KEYS = {"name", "doc", "signature",
                 # lane legacy-py (2026-12-10): the command line of a function whose public operation is a
                 # `python -m mojolearn` command (COMMAND_RE, cli_problems); was the CLI form of the retired "python"
                 # key, whose other forms (the old package's defining file, a public path) were provenance only
                 "command", "devices", "modes", "entry", "arrays", "params", "outputs",
                 "takes_estimator", "fixture", "conformance", "c_pending", "note",
                 # lane fixtures-fast (2026-12-08): why the function's verify lane keeps an iteration count above
                 # tools/ops/verify_fixture_cost.py's budget (read by that tool only)
                 "cost_allow",
                 # F0 (p3-f0-RESULT.md CONTRACT DEVIATIONS 1-2)
                 "dims", "result_object", "mismatch_text", "fixed", "mode_word",
                 # the F0 audit's contract table (p3-f0-audit-RESULT.md; lane RECONCILE): a shape symbol a param gives,
                 # a TEXT param lent by address, the element count of a value lent by address
                 "dim_params", "texts", "aux_counts",
                 # W2-GEN (the function audits' settled names, ONE spelling each): the entry mints the RESULT
                 # (audit-p3-f3b SN2), the entry's size call (audit-p3-f6b SN-SIZE), a DICT lent with its text keys
                 # (p3-f2b S-DICT), an INTEGERS value lent exact (audit-p3-f2a S-EXACT), a symbol chosen by a flag
                 # (p3-f3a N7)
                 "entry_result", "sizes", "aux_keys", "aux_exact", "dim_select",
                 # lane w998 (lane w930's need 14): {"int": k}, the int slot the call writes 1 into for a caller that
                 # keeps device answers (core/function_call.mojo FUNCTION_KEEPS_THERE; FunctionLayout.answers_slot)
                 "device_answers",
                 # lane w1026 (lane w917a's need 5): {"int": k, "field": "<name>"}, the int slot the call writes 1 into
                 # for a caller that keeps the function's kept output and the field the entry then adds to its RESULT
                 # (core/function_call.mojo FUNCTION_KEEPS_OUTPUT; FunctionLayout.kept_slot / kept_field)
                 "kept_output",
                 # (lane w1277: WHICH VALUES MAY BE TENSORS THAT STAY ON THE DEVICE is a PARAM's key, "device_value", which
                 # `check_function` takes out of the params before the estimator grammar reads them: `check_device_values`)
                 # lane fnfix: the function reads or writes process state (core/function_call.mojo
                 # FUNCTION_PROCESS_STATE, mojolearn_function_describe's *flags)
                 "process_state",
                 # lane w1260 (audit w1251a): what the function DECLARES to the planner (autograd/program_calls.mojo), true or
                 # left out. "repeatable": its answer is a function of its arguments' values alone, and a call that is given no
                 # array to write does nothing else. "elementwise", never without it: each element of every answer depends on
                 # the same element of the array arguments alone. Decided from what the function computes, never from its name;
                 # one that nobody is sure of says neither (`check_declared`). A file may state both as lists of names: its
                 # "declares" (function_schema_file.py)
                 # WHAT "repeatable" MEANS, AND WHAT IT DOES NOT (lane w1301c, Fable's judgment on the solver rows; lane
                 # w1301b's doubt 18). It is the PLANNER's fact: TWO CALLS WHOSE WORDS ARE EQUAL MAY BE MADE ONE CALL
                 # (autograd/program_calls.mojo: the merge of equal calls, and what "elementwise" builds on). Its premise is
                 # that the call's WORDS hold everything the answer depends on. A row that takes an OBJECT cannot state it
                 # (`check_declared` refuses it): the object's state is not in the call's words. THE SOLVER ROWS
                 # (optimize.root, optimize.minimize, integrate.solve_ivp, least_squares, curve_fit and every function
                 # given a UserObjective or a callable's program) THEREFORE LEAVE THE KEY OUT, AND THAT IS THEIR RIGHT
                 # STATE, not a gap to fill: such a call names a saved program by its file, which may be written again
                 # between two calls, and makes an object from it ("@make") that two merged calls would share. Leaving
                 # the key out costs a solver nothing it should have: no planner merges two solves, which is right.
                 # It is NOT the condition for running a call once A UNIT of a mapped program (Program.vmap's rule e,
                 # autograd/program_vmap.mojo `_call_units`). A mapped program holds the recorded call once a unit in the
                 # units' order, the same calls as the unmapped program run a unit at a time: nothing is merged, so
                 # nothing of "repeatable" is asked; only what would make the units depend on each other is refused,
                 # each a positive fact (a tensor written, a state taken, "process_state", a seed or a generator among
                 # the parameters, an object answered). And it is not "batched" (below), which a solver's row states
                 # where its body takes many problems in one call: that fact is read from the body, and needs no
                 # "repeatable". So for a solver: "repeatable" never; "batched" where the body was read to keep the
                 # problems apart; and rule e serves the rest.
                 "repeatable", "elementwise",
                 # lane w1301: THE FUNCTION HAS A BODY OF MANY PROBLEMS (core/function_call.mojo FUNCTION_BATCHED; read by
                 # Program.vmap, autograd/program_vmap.mojo RULE_D). true: EVERY array may carry one more leading axis of B
                 # problems and every visible answer then carries it, unit b the answer of the call given problem b alone,
                 # the same bits. Or {"arrays": [the arrays that may carry it; every other is shared by the problems],
                 # "outputs": [the answers that then carry it], "needs": [arguments that must be given for that form],
                 # "without": [arguments that must be left out or None for it],
                 # "unless": {an argument, or "options.<key>": [the values the form is not served with]}} (solve_ivp's y0
                 # with t_eval, minimize's and root's x0). Lane w1341: a body that takes ONE problems' axis and no more
                 # states "ranks": {each of the arrays: its axes for one problem}, so that a call that has a batch already
                 # and is mapped again is written once a unit and never refused; with "axes": "any" the arrays may carry
                 # any number of such axes that they agree on (cde.cdeint). Decided by reading the body, never from a doc line
                 # (`check_batched`); it needs no "repeatable": a function given an object (a solver's program) may state it
                 "batched",
                 # lane w1473: THE FUNCTION'S ANSWER IS A PROGRAM ("composed"): {"writer": [the files under src/ that put the
                 # program's operations], "classes": [the classes of operations they put], "passes": [the graph passes that may
                 # rewrite such a program]}. Written by the function's author and CHECKED against those sources
                 # (tools/ops/program_compositions.py `check_mark`): one that is not what they say is refused. What follows from
                 # it is derived and nobody writes it: gen_verify_table.py decides test by test whether a GPU column's bits follow
                 # from the composition tests (`inherited`). It tells the product nothing. OR THE FUNCTION'S BODY IS A STORED PROGRAM that
                 # src/composed runs: {"body": the file under src/ that holds its text, "program": the text's name there, "word": "f32",
                 # "f64" or "f32+f64", "classes": [..]}, each held to the text and to the function's entry (`check_body`)
                 "composed",
                 # lane w1453 (audit w1445, F1): "unseeded": "fixed": a call that gives none of the function's seeds and
                 # generators draws from a fixed number, where the params do not say so themselves (a seed whose default is
                 # null with no "none" code, read by a body that asks core/seed_none.mojo `seed_of_none` with a group whose
                 # None is fixed: SEARCH, MODEL, SOLVER, SAMPLER). Decided by reading the body. Never on a splitter's row
                 # (its None is a new seed a call) nor where generator=None draws from the process's moving sequence. A row
                 # whose every seed has a number for a default, a "none" code or "same_answer" needs no word: the layout
                 # gets the fact from them (`unseeded_fixed`; core/function_call.mojo FUNCTION_UNSEEDED_FIXED)
                 "unseeded",
                 # lane w520-s5a: the schema estimators the function's entry makes by name and runs inside its call
                 # (preprocessing.scale runs StandardScaler's fit_transform): tools/ops/gen_verify_table.py writes them
                 # into the REACH LINES of the function's verify table, so a change of that class's unit re-keys the
                 # function's verify verdict in the split build (tools/ops/capi_split.py `_reached_units`)
                 "runs",
                 # lane core9 (nn-gaps2 FOR orchestrator 2): the function's own refusal of an unknown keyword, "{key}"
                 # the keyword (SchemaEstimator.unknown_text of its params; core/function_call.mojo)
                 "unknown_text",
                 # lane wire-gen (wave 1, docs/plans/WIRE_WAVE1_CONTRACT.md G0 / G2): the Python class of the RESULT
                 # (ONE object form, misc-b / misc-a / causal W8: {"name", "doc", "fields", "parts", "note"});
                 # the names Python requires that the C form defaults (lack-b W3; manifest only)
                 "result_class", "python_required",
                 # lane wire-gen2 (lack-b2 W7; manifest only): a Python argument that is a PAIR of two arrays of the C
                 # form ({python name: [lower array, upper array]}: portfolio's weight_bounds=(0, 1))
                 "python_pair",
                 # lane parity-wiring (wave 3; manifest only): Python's **kwds are a nested estimator's keywords, sent
                 # as the C-only state param ({"param": <c_only estimator param>, "class": <its class>}:
                 # rank_genes_groups' LogisticRegression, parity-large-b PW-2); the function returns the argument it
                 # was given as this param (the 13 parallel_classical.fit_* return their estimator: "returns_param":
                 # "estimator", allowed with no visible output); the RESULT presented as Python's dict / namespace of
                 # its fields ("python_result": "dict" | "namespace": cross_validate, vpc, npde, split_descriptor,
                 # mcrisk, pharmadev)
                 "python_kwargs_to", "returns_param", "python_result",
                 # lane wiring-core (manifest only): Python returns a list of tuples of these outputs' items, item by
                 # item (supported_ops' (op, subset): parity-main G19 W2; default_folds' (train, test): G18 W3)
                 "python_zip",
                 # manifest only: {"form": "dict" | "namespace", "outputs": [names], "also": [names]}: these outputs are
                 # ONE item of Python's tuple, a dict or an object of them, at the first one's place (fmin_l_bfgs_b's d,
                 # fsolve's infodict, brentq's RootResults); "also" names outputs the item repeats (its root). The call
                 # answers the item when the first of them is there (full_output=True); with "always": true every call
                 # does, the item holding those that are there (lane w1215a: find_peaks' properties, {} without a condition)
                 "python_gather",
                 # lane w1241 (manifest only): {output: the output that is its mask}: Python answers the two as one
                 # numpy.ma.MaskedArray, as scipy.stats.mstats does; every other language reads both by name
                 "python_masked",
                 # lane wiring-core (parity-main G01 W4; manifest only): the number param whose value is the answer
                 # when the result is undefined: a value that is no number (a str, None, a bool, any object) is not
                 # sent, and the caller's own object is returned when the core answers the undefined NaN
                 # (cohen_kappa_score's replace_undefined_by)
                 "undefined_returns",
                 # (w5-python: "python_kwargs_ignored", G02 W11's `**_ignored`, deleted: an unknown keyword is refused)
                 # lane wiring-core (parity-main G05 W2): {"array": <the data array>, "names": <the names param>}: a
                 # dict of arrays is one call per key. Lane thin5-core (D3): read by the CORE (FunctionLayout.per_key /
                 # per_key_names; was python_capi `_per_key`); the squeeze of a (chain, draw[, *shape]) array is the
                 # array's "fold_tail" and its outputs' "tail_of"
                 "python_dict_data",
                 # lane wiring-core (parity-main G08 W3; manifest only): {"name": <class>, "tuple": [outputs]}: scipy's
                 # tuple-bunch result (ks_2samp's KstestResult); lane old-python-core r2 F4: an optional "methods"
                 # {method: {"function", "arrays": [the bunch's fields lent as the function's first arrays], "carry":
                 # [the call's own arguments kept on the bunch and passed again by name]}} (TtestResult's
                 # confidence_interval: ttest_confidence_interval over df / standard_error / estimate, alternative).
                 # Lane w816, a method's optional "with" {"param", "place", "array", "of", "carry"}: when its caller gives
                 # `param`, the call's own arrays `of` are lent again as the list `array`, with its arguments `carry`
                 # (pearsonr's x and y for confidence_interval(method=BootstrapMethod())); "given": true: those of
                 # "arrays" the answer does not hold are the ones the call was given (sobol_indices' f_A, f_B, f_AB);
                 # "keeps": {argument: [names]}: the bunch holds the method's last answer and lends these parts of it to
                 # the next call (SobolResult.bootstrap's distributions, to which a second call adds)
                 "python_bunch",
                 # lane leftovers-b (parity-main G03 W8; manifest only): the estimator class Python answers, made by
                 # name from the one JSON output's fields that are its parameters (a nested value as its JSON text):
                 # models.plan_for answers a ModelPlan, as origin/main's config.py plan_for
                 "python_class",
                 # lane api-fix (via core10, its FOR orchestrator 3; manifest only): the record class Python answers
                 # (functions/lowbit.json)
                 "python_record_class",
                 # lane owed-py (manifest only; the old package's lu_factor -> lu_solve chain, _decomp_linalg.py:41 at
                 # e8b04101e1^): {"name": <class>, "tuple": [outputs]}: Python's answer is a tuple of these outputs
                 # (lu, piv) that KEEPS the call's RESULT handle until it dies, the other outputs its attributes; given
                 # back as a value it is that handle (lu_solve's lu_and_piv: the refinement / device solve)
                 "python_kept",
                 # lane owed-py (manifest only): {"param": <a value param>, "arrays": [arrays]}: a plain Python tuple or
                 # list given as that param is its items as those arrays, the param then None (lu_solve((lu, piv), b):
                 # scipy's plain pair, no refinement)
                 "python_unpack",
                 # lane w1437 (manifest only): true: the result_class object owns the call's RESULT (its arrays read the RESULT's own
                 # bytes, no second copy), so that a function may be given the object back (splu's SuperLU)
                 "python_holds",
                 # lane w1437 (manifest only): {"param": <a value param>}: an object that owns its RESULT ("python_holds") given as
                 # that param is sent as the RESULT handle (splu_solve's factor)
                 "python_held",
                 # lane w818 (manifest only): {"transposed": <the function's path that does the same to the transpose>,
                 # "reorders"?: true}: Python writes the one output back into the first array and returns nothing
                 # (scikit-learn's inplace_row_scale; a CSC matrix is the CSR of its transpose). Every other language
                 # lends a sparse matrix read-only, so it returns the changed one, as the function's doc says
                 "python_in_place",
                 # lane w844 (manifest only): {"output": <an entry_omits output of rows>, "fields": [a name per column],
                 # "whole": [the fields that are integers]}: when the call answers it, Python returns the pair (the
                 # result_class record, the rows as a list of records): to_tree's rd=True
                 "python_second",
                 # lane w844 (manifest only): {"param": <an array of vectors, one a row>, "vector", "image": their places in
                 # Python's pairs, "images": <the adapter_filled array of the last rows' images>, "outputs": [the two left],
                 # "imaged_first"?: true}: Python takes a list of pairs, which the call changes in place (lgmres' outer_v)
                 "python_carry",
                 # lane w844 (manifest only): {"rows": <the first array, answered under its name when incremental>, "added":
                 # <the adapter_filled array of rows added>, "method": Python's name, "beside"?: [arrays given again]}: the
                 # result_class object adds rows by one more call (ConvexHull(incremental=True).add_points)
                 "python_grows",
                 # lane w818 (manifest only): {"columns", "dtypes", "words": [dtype params]}: a language with a data frame
                 # type takes one in the place of the column names, and reads its names and dtypes (Python, R, MATLAB,
                 # Julia: compose.column_selection)
                 "python_frame",
                 # lane w813 (manifest only): {argument: {"state": param} | {"array": array}}: SciPy's value object given
                 # where Python takes it: a specification given as `argument` (or one among the items of a list) goes as
                 # `param` (minimize's constraints=NonlinearConstraint(...)); an object of the module's "objects" as the
                 # array `array`, by the held array it stands for (its row's "stands_for": minimize's hess=BFGS(...) is
                 # hess_strategy); a str given in the place of an array goes as the param `text` (gausspulse's t='cutoff',
                 # lane w829). The other languages name the params themselves
                 "python_given",
                 # lane w813 (manifest only): {"field", "object", "when", "holds", "outputs"}: Python's result has one more
                 # field, an object of the module's made from the call's own arguments and the outputs named (solve_ivp's
                 # sol, an OdeSolution), None unless the argument `when` is true
                 "python_object_field",
                 # read by the catalog alone (gen_member_schema.py `check_catalog_words`): other words a user looks for it by,
                 # and the version that first had it. In no table, manifest or hash
                 "keywords", "since"}
#: lane parity-wiring: a function's "python_result" forms
FUNCTION_PYTHON_RESULTS = ("dict", "namespace")
#: lane wire-gen: a "result_class" object's keys, and each of its "parts" (a nested object of named fields: osqp's
#: results.info, misc-a W-OPT-1)
RESULT_CLASS_KEYS = {"name", "doc", "fields", "parts", "note",
                     # lane wiring-core (parity-main G08 W2; manifest only): {method: output}, a zero-argument method
                     # of the class answering that field (LogitInferenceResults.cov_params / conf_int)
                     "methods",
                     # audit w743a: the name of an "entry_omits" output: the answer is the class only when the RESULT
                     # holds it, else the tuple of the outputs (make_classification(return_X_y=False)'s Bunch)
                     "when"}
RESULT_PART_KEYS = {"attribute", "class", "doc", "fields"}
#: lane wire-gen (nn2b W9 / D3): the function output kinds and their core/function_call.mojo FUNCTION_OUTPUT_* codes
#: (the member grammar's OUTPUT_KINDS are the methods'; a function's own table is kept here so a method-only kind never
#: reaches a function, and "state" (a new state of this library the caller owns, minted by the entry) never reaches a
#: method's out_kinds through this table)
FUNCTION_OUTPUT_KINDS = {"scalar": 0, "array": 1, "data": 2, "state": 3}
#: lane wire-gen: a state output's keys beside the common ones (the family and the class of the state it mints)
STATE_OUTPUT_KEYS = {"family", "kind_name"}
#: lane wire-gen (p1a W3): an estimator case (capi/tests/function_estimator_cases_<lane>.json), its make, its prefit
#: and its plain twin; (p1a W4) a case's column ("gpu": replayed by a GPU library only)
ESTIMATOR_CASE_FILE_KEYS = {"cases", "source", "note", "form", "fixtures"}
ESTIMATOR_CASE_KEYS = {"function", "fixture", "column", "make", "prefit", "values", "arrays", "same_as", "note",
                       # genfix (round 4): the twin is another function (check_estimator_case)
                       "same_as_function"}
ESTIMATOR_MAKE_KEYS = {"estimator", "construct"}
ESTIMATOR_CONSTRUCT_KEYS = {"param", "kind", "value", "cols"}
ESTIMATOR_SAME_KEYS = {"method", "arrays", "keywords", "outputs"}
#: (lane wire5-gen, fast-refusals WIRING (2): "gpu_identical" a case of a GPU column's IDENTICAL library only: a fast
#: library admits what it refuses; every case runner skips it on a fast library)
#: (lane wire6, fast-kernels2's fast-only cases: "gpu_fast" a case of a GPU column's FAST library only (an identical
#: library refuses the option it opens); "gpu_fast_cuda_hip" of a FAST NVIDIA / AMD library only (float64 on the
#: device: Apple's fast library refuses it). capi/tests/function_smoke.c skips each, counted, elsewhere)
CASE_COLUMNS = {"any": 0, "gpu": 1, "gpu_identical": 2, "gpu_fast": 3, "gpu_fast_cuda_hip": 4}
FUNCTION_REQUIRED = ("name", "doc", "signature", "devices", "modes", "entry", "arrays", "params", "outputs")
ENTRY_KEYS = {"table", "operation", "host", "device", "layout", "addresses", "ints", "floats", "words"}
#: core/function_call.mojo FUNCTION_LAYOUT_*
LAYOUTS = {"descriptor": 0, "words": 1}
#: each layout's pack kinds for a param ("address": a value lent as an array, descriptor only)
PARAM_PACKS = {"descriptor": ("int", "float", "address"), "words": ("word",)}
ARRAY_KEYS = {"name", "role", "dtypes", "shape", "optional", "cast", "pack", "dtype_pack", "finite_text", "dtype_text",
              "shape_text", "doc",
              # the F0 audit (lane RECONCILE): the dtypes the core casts, the emptiness rule, an array written in place
              "cast_from", "min_rows", "inplace",
              # lane w3-audit: the int the entry sets to 1 when it left a cast in-place array unchanged (not written back)
              "unchanged_pack",
              # lane w682a: an in-place array the entry writes whole and never reads (FunctionArraySpec.overwrite)
              "overwrite",
              # lane w701b: an in-place array the entry also writes in DEVICE memory (FunctionArraySpec.device_write)
              "device_write",
              # lane w880: the dtypes of an array the entry also READS in DEVICE memory (FunctionArraySpec.device_read)
              "device_read",
              # lane w1416: of a "device_read" array that is a record (an agent, a policy, a model): how many copies the entry makes of its
              # settings, which the host lays the launches out by (core/device_lent.mojo `lent_home`, each counted); 0: none. Read by the
              # generator of the residency tests alone (tools/ops/gen_residency_tests.py); no layout row holds it
              "head_home",
              # pass 3 wave 1 (wired by W1C-GEN): the entry takes the matrix column-major (audit-p3-f9 SN A), the int
              # receiving the caller's rank (lane P3-F9 SN 7), the array's own mismatch words (lane P3-F1 S3)
              "order", "rank_pack", "mismatch_text",
              # W2-GEN (one spelling each): the eight ints receiving an any-rank array's extents (audit-p3-f3b SN1); a
              # sparse descriptor taken (audit-p3-f7 R2-1 / audit-p3-f2a S-CSR: {"rule": "kernel" | "densify"});
              # THE ARRAY LIST (audit-p3-f3a L1 + audit-p3-f6a N6' + audit-p3-f8 R2-F8e'); an optional array Python
              # takes positionally with no default (audit-p3-f4 SN-NP); a C-only part of another argument (p3-f3a
              # N3); a note (documentation)
              "extents_pack", "sparse", "list", "named", "any_rank", "same_rows", "min_items", "max_items", "min_text",
              "none_positional", "part_of", "note",
              # lane w779 (manifest only): an ARRAY LIST that is mostly ONE array: an adapter takes one array itself, or its
              # language's tuple of arrays (SciPy's xi: points (..., D), or a tuple of D coordinate arrays)
              "or_array",
              # an optional array that also takes ONE NUMBER, its default a number ("default_python"): an
              # orbit's constants (mu=GM_EARTH). A typed language offers it as the named number, and the array beside it
              # (adapter_templates/plan.py `numbers_named`); the core gets an array of rank 0, or the named number from C
              # (FunctionArraySpec.or_number)
              "or_number",
              # (manifest only) an optional array a function gained after its callers wrote it (pde.heat's coefficient): C++ and
              # Go, which give optional arrays their places among the positional arguments, offer it by its name alone
              "by_name",
              # lane thin5-core (D3; was python_capi `_chains`): a "[a,b] or [a,b,c]" array taken at ANY rank 2 .. 8,
              # its axes past the second folded into c (their product; 1 for rank 2) (FunctionArraySpec.fold_tail)
              "fold_tail",
              # (2026-12-16) row positions the caller gives, in the call's index base (FunctionArraySpec.positions);
              # (w408a) their -1 kept as "no position" (FunctionArraySpec.positions_none)
              "positions", "positions_none",
              # lane wire-gen2 (p1b2 W-TUPLE; manifest only): this array is item `item` of the Python tuple argument
              # `param` (eval_set=(X_eval, y_eval[, group_id]))
              "python_tuple",
              # W2-GEN (V6 validation: mcrisk's q=0.0, linprog's bounds=(0, None), pbpk_simulate's rate arrays): an
              # optional array whose Python default is a value, not None (its text; the signature check compares it)
              "default_python",
              # lane integ2 (misc-b2 W-DIGEST): a C-only array an adapter fills from the named public argument
              "adapter_filled",
              # lane parity-wiring round 2 (manifest only; layout, never arithmetic): the array is lent as its RAW BYTES
              # (count * itemsize, U8: pretokenize's any-buffer data, G01 W6) with the words refusing a non-buffer;
              # an ARRAY LIST's None item refused in these words before the call (signal.waverec, G10 W5). (lane w711:
              # "flatten", Python's own ravel of auc's x / y, deleted: the core takes the rank or refuses it)
              "as_bytes", "as_bytes_text", "none_item_text",
              # lane old-python-core r2 F2 (manifest only; layout, never arithmetic): Python's argument is a list of
              # shards, each a list of arrays ({"counts": <the c_only int_list param that receives each shard's array
              # count>, "shards_text": <the refusal of an outer value that is no list / tuple>, "tensors_text": <of an
              # inner one>}): the adapter flattens it into this ARRAY LIST, shard after shard, and fills `counts`
              # (parallel_training.ordered_sum_gradients' parts, the old bindings/parallel_mlp_native_door.mojo:151-170)
              "python_shards",
              # lane wiring-core (parity-main G08 W1; manifest only): a dict / result object given for this array is
              # read at this field ("_binning" / "_points": woe_binning's and scorecard_points' results)
              "from_result",
              # lane deleted-api-audit (manifest only; Python's signature, never arithmetic): this ARRAY LIST is ONE
              # positional list in Python, as the old package's f(data, *, ...) took it (cross_vendor.ordered_fold's
              # gradients, parallel_classical.bootstrap's data at e8b04101e1^), never *args
              "python_list",
              # lane w1241 (manifest only; layout, never arithmetic): this optional array is the MASK of the array it names
              # (scipy.stats.mstats: 1 where a value does not count); for an ARRAY LIST, one mask an item. Every language
              # gives both arrays by name; Python also splits a numpy.ma.MaskedArray given as that array into the two
              "mask_of",
              # audit w1235a (manifest only; Python's form, never arithmetic): SciPy's args: one value given alone is this
              # ARRAY LIST's one item (args=2.0 for args=(2.0,))
              "python_one_alone"}
#: core/function_call.mojo FUNCTION_DTYPE_*: the dtypes an array's entry takes AS GIVEN, a mask (W2-GEN: THE ONE dtype
#: table, audit-p3-f3a D1 with audit-p3-n-prophet's codes: bit 1 << MOJOLEARN_DTYPE code; "labels" is a kind of array)
ARRAY_DTYPE_MASK = {"F32": 1, "F64": 2, "I32": 4, "I64": 8, "U8": 16, "text": 32, "labels": 64, "BF16": 128,
                    "U32": 512, "I8": 1024, "C64": 2048, "C128": 4096,
                    # genfix (2026-12-07): core/function_call.mojo FUNCTION_DTYPE_F16 = 8192 (`_mask_of` answers it for
                    # code 6, whose 1 << 6 is labels): ops.gradcheck's inputs take a float16 array as given
                    "F16": 8192,
                    # lane wiring-rows (parity-main G08 W8): core/function_call.mojo FUNCTION_DTYPE_I16 / _U16 / _U64
                    # (1 << 14 .. 1 << 16: codes 17 .. 19 lie past the word's low bits), cast sources only
                    "I16": 16384, "U16": 32768, "U64": 65536,
                    # audit doors-data I: core/function_call.mojo FUNCTION_DTYPE_BOOL (1 << 17): bool taken as given
                    "BOOL": 131072,
                    # lane caps2-core: core/function_call.mojo FUNCTION_DTYPE_DATETIME_NS (1 << 18): int64 nanoseconds
                    # (MOJOLEARN_DTYPE_DATETIME_NS 15) taken as given (resample's datetime column)
                    "DATETIME_NS": 262144,
                    # lane w8-core: core/function_call.mojo FUNCTION_DTYPE_DATETIME (1 << 19): int64 ticks of the
                    # descriptor's unit, MOJOLEARN_DTYPE_DATETIME 20 and _TIMEDELTA 23, taken as given WITH their unit
                    # (resample keeps datetime64[s] / timedelta64[ms] in their unit: the field's unit word)
                    "DATETIME": 524288}
#: the MEMBER dtype codes (core/member_abi.mojo) of a cast target and of an output
MEMBER_DTYPES = ("F32", "F64", "I32", "I64")
#: W2-GEN: a cast target may also be complex64 (a C128 array cast once to it: audit-p3-f3b SN4); a cast SOURCE may also
#: be U8 (read unsigned: audit-p3-f4 MI-U8-CAST) or C128
CAST_TARGETS = MEMBER_DTYPES + ("C64", "I8")  # I8 (lane w3-core): int32 / int64 codes into an int8 input, range-checked once in core
CAST_SOURCES = MEMBER_DTYPES + ("U8", "C128",
                                # lane wiring-core (parity-main G08 W8): int8 (signed) and uint32 (unsigned) sources
                                "I8", "U32",
                                # lane wiring-rows (parity-main G08 W8, the rest): float16, int16 (signed), uint16 and
                                # uint64 (unsigned) sources, as origin/main's _typed_kind took them
                                "F16", "I16", "U16", "U64",
                                # lane w649 (item 0): bool (one byte 0 / 1), cast as its truth (core/function_call.mojo
                                # CAST_KIND_BOOL): ndimage's binary images, the special functions' bool input (T8)
                                "BOOL")
#: an OUTPUT's dtypes: the four, U8 (MEMBER_U8 4: bytes, a text's UTF-8 or a JSON document; lane P3-F9 SN 5, the
#: FORMATS lane's SN 1; core/result_store.mojo `result_item_bytes` answers 1 for it, P3-F9 SN 6); W2-GEN: U32 (audit-p3-f6b
#: SN-U32), I8 / BF16 (p3-f3a N1), C64 / C128 (audit-p3-f3b SN4, audit-p3-f4 S-SIG-4), TEXT (W1C-CORE decision (a):
#: a RESULT field of NUL-ended values; audit-p3-f8 R2-F8d', a data output's bound is then BYTES) and "as_item" (a
#: per_item output of an ARRAY LIST takes its item's dtype: -1); lane GENFIX: "entry" (an entry output whose dtype the
#: entry decides per call, as Python's own types do: metrics' int64 count or float score, float32 or float64 by route;
#: audit-p3-f1b's agreed spelling, wiring-contracts NEEDED #1; -1, core/function_call.mojo FunctionOutputSpec dtype -1:
#: the minted field carries its own dtype)
OUTPUT_DTYPES = MEMBER_DTYPES + ("U8", "U32", "I8", "BF16", "C64", "C128", "TEXT", "as_item", "entry")
#: the dtype code of each name (THE ONE dtype table; gen_member_schema.py DTYPE_CODES); "as_item" / "entry" -1
OUTPUT_CODES = {"U8": 4, "TEXT": 5, "BF16": 7, "U32": 9, "I8": 10, "C64": 11, "C128": 12, "as_item": -1, "entry": -1}
#: an output's "text" (lane P3-F9 SN 5): how an adapter decodes its U8 bytes ("json": a JSON document; lane wire-gen,
#: lm1 G2 / lack-b W4: "utf8" a text already valid UTF-8, "bool" Python's bool (a scalar) or bool array (a dtype view
#: of the bytes, no arithmetic), "uint8" the U8 array as Python returns it)
OUTPUT_TEXTS = ("json", "utf8", "bool", "uint8",
                # lane wiring-core (parity-main G03 W7): a JSON array Python returns as a tuple (numeric_profiles); every
                # other language reads it as "json" (plan.text_outputs)
                "json_tuple")
#: core/function_call.mojo FUNCTION_RANK_MAX (ABI 9's array words: a rank 0-8 and a shape; lane RECONCILE)
RANK_MAX = 8
#: core/function_call.mojo FUNCTION_RANK_1_OR_2 ("[n] or [n,k]"): outside 0 .. RANK_MAX (it was 3, now a real rank)
RANK_1_OR_2 = 12
#: W2-GEN: FUNCTION_RANK_ANY ("[...]": any rank 0 .. RANK_MAX, the entry reads rank_pack / extents_pack; audit-p3-f3b SN1,
#: used by f3b / f4 / f5) and FUNCTION_RANK_2_OR_3 ("[a,b] or [a,b,c]", audit-p3-f6a N5, which wrote 13: renumbered 14,
#: one table; wiring-contracts.md W2-GEN / W2-CAPI)
RANK_ANY = 13
RANK_2_OR_3 = 14
#: audit doors-data I: FUNCTION_RANK_LEAD ("[n,...]": rank 1 .. RANK_MAX, its first axis binding n, the rest nothing;
#: ResampleRows of any rank). An array form only: an output never takes it
RANK_LEAD = 15
OUTPUT_KEYS = {"name", "kind", "dtype", "shape", "pack", "result", "capacity", "elements", "bound", "count",
               "count_minus", "hidden", "doc",
               # the F0 audit (lane RECONCILE): the output exists only while a packed int param holds a value
               "when",
               # lane P3-F9 SN 5 (wired by W1C-GEN): a U8 output's text form, carried to the manifest
               "text",
               # W2-GEN: a field of the RESULT the entry mints (audit-p3-f3b SN2); a list of fields <name>_0 ..
               # (audit-p3-f4 S-SIG-1); one field per ARRAY LIST item (L1 / N6'); a CSR field (audit-p3-f7
               # SN-RESULT); the axis a data output's count sizes (new-csp 2); rows + one more symbol (audit-new-biomed
               # SN-1); an ARRAY output of another array's full shape (audit-p3-f3a S-SHAPE-OF); the position mark of
               # decision (m)
               "entry", "list", "per_item", "sparse", "count_axis", "bound_plus", "shape_of", "positions",
               # lane thin5-core (D3; was python_capi `_unchain`): a "[c]" array output answered in the shape of a
               # "fold_tail" array's axes past the second (a scalar for a rank-2 array) (FunctionOutputSpec.tail_of)
               "tail_of",
               # lane w649 (item 2; numpy's matmul stacks): ["a", "b"], two any_rank inputs of rank-2 shape: the "[m,n]"
               # ARRAY output gains, in front of its axes, the NumPy broadcast of the two inputs' leading axes (all but
               # their last two), and those inputs bind their symbols from their LAST two axes (FunctionOutputSpec
               # lead_a / lead_b, FunctionArraySpec.lead_axes). The call sizes and allocates it before the entry runs;
               # a rank-2 call has no leading axes and is the plain form, unchanged
               "lead_of",
               # audit-p3-f1b THE ONE LIST row 2 (W2-CORE's FunctionOutputSpec notice_bits / _categories / _texts): the
               # notices an I64 "result" word's bits stand for, left on the RESULT ("notices", "notice_categories")
               "notices",
               # lane wire6 (fast-kernels2 W2): {"array": <an input array>, "int": <an int word>}: the ARRAY output is
               # float64 when that input is (FunctionOutputSpec.dtype_follows / dtype_word; linalg.matmul's product)
               "dtype_follows",
               # lane parity-wiring (wave 3; manifest only, plan.container_of): THE CONTAINER the output is presented
               # in: "container" tuple / list / dict with "item_types" (Python types, cycled) and "container_rows";
               # "split_by": the LENGTHS output (minus "split_minus" each) that cuts this flat output into a list of
               # per-item arrays, that lengths output then left out of the public result (Andrew's list form:
               # woe_binning splits / categories / category_bins, CSI edges; parity-large-b PW-1)
               "container", "item_types", "container_rows", "split_by", "split_minus",
               # lane wiring-core (manifest only; layout, never arithmetic): "split_ends": true, the split_by output
               # holds each item's END (cumulative), not its length (cross_validate's indices_*_ends, default_folds'
               # train_ends / test_ends: parity-main G09 W4, G18 W3); "state_family": the output whose int64 words are
               # the member family of each state handle this output holds (cross_validate's estimator: the adapter
               # answers its language's fitted estimator objects, which own the handles; that family output then
               # leaves the public result); "python_in": [key, subkey] the place of this output in Python's dict
               # result (cross_validate's indices: {"indices": {"train": ..., "test": ...}}); "python_fields": the
               # names of the elements of a fixed-length output, Python's dict of floats (npde's tests, G18 W5);
               # "none_when_result": the int value of the RESULT word output named by "result_word" that means
               # Python's None for this output (catboost_auto_learning_rate, G18 W1); "optional": an absent output
               # keeps its place in the tuple as None (the *_backward bias gradients, G14 W5); "given_param": a state
               # output that is the handle the caller passed as this param answers the caller's own object
               # (check_cv / get_scorer, G18 W4)
               "split_ends", "state_family", "python_in", "python_fields", "none_when_result", "result_word",
               "optional", "given_param", "python_nested",
               # "python_one" (manifest only, layout): a state_family output of one row is Python's one object, not a
               # list of one (host_model's model)
               "python_one",
               # lane core11 (api-fix FOR core10 2; was the old package's digest rows): a TEXT output the CORE writes
               # after the call, the digest of the listed visible outputs (`mojolearn.digest` of their values, in name
               # order): digest_ / training_digest_ of an optimize result (FunctionOutputSpec.digest_of)
               "digest",
               # lane core11 (api-fix FOR core10 3): on a per_item output, ONE list item given unnamed is answered as
               # itself (the field "<output>"), not a LIST of one: resample(X), as scikit-learn's
               # (FunctionOutputSpec.one_item_itself)
               "one_item_itself",
               # lane old-python-core: {"name": <class>, "fields": [names]}: a fixed-length output as Python's named
               # tuple of floats (stats.bootstrap's confidence_interval: scipy's ConfidenceInterval(low, high), as
               # the old bindings/mojolearn/resample.py:65)
               "python_namedtuple",
               # lane wiring-core (G18 W4): the member family (a MEMBER_FAMILY_ suffix) of the state handle a scalar I64
               # output answers (check_cv's splitter, get_scorer's specification): the adapter answers its object (0:
               # None); with given_param, the caller's own object when the handle is the one it gave
               "handle_of",
               # lane owed-py (audit fix-py-conf: zf, pts_rest, lu_factor's a): true on an entry output of an
               # entry_result function that the ENTRY writes for some calls only (whether it does is known only after
               # the entry ran: zi given, pts against 'rest', a refinement pair). The core marks it absent in the
               # RESULT's "@present" when the entry's RESULT holds no such field (FunctionOutputSpec.entry_may_omit);
               # any other output the RESULT lacks is a core omission the adapters refuse, never read as absent
               "entry_omits",
               # lane w7-core, generalized by lane w27-core (was "mapping": the one form of a nested entry output): true
               # on an entry output of an entry_result function that the ENTRY may answer NESTED in the dotted grammar
               # (core/result_store.mojo), its fields "<output>.<key>[.<...>]" and its forms in "@nesting": a MAPPING
               # keyed by the data (keys written as core/result_keys.mojo's segments; classification_report's
               # output_dict dict) or a LIST of per-item values ("<output>.<i>"; cross_val_predict's per-output
               # predict_proba arrays of a multi-output classifier). Read nested by every adapter (manifest
               # "core_nested"); found present by its prefix
               "entry_nested",
               # lane w1424 (read by tools/ops/residency_recipes.py alone): true on an entry output that is a RECORD the entry
               # always answers in host memory, whatever it was lent on the device: the words by which the host lays later calls
               # out (an operator's plan, a model's table). A later function that reads it on the host brings nothing home
               "host_record",
               # lane owed-py (manifest only): true: Python's answer leaves this output out (solve's singular: numpy's
               # solve returns x; the singular matrix is the call's RuntimeWarning, its RESULT notice)
               "python_hidden"} | STATE_OUTPUT_KEYS
#: lane thin2-core (row 32; core/function_call.mojo FUNCTION_TEXT_*): a U8 output's "text" form the core answers itself:
#: one TEXT value (its trailing NULs dropped) or the bytes as BOOL; "uint8" stays the bytes
TEXT_FORM_CODES = {"utf8": 1, "json": 1, "json_tuple": 1, "bool": 2}
#: lane thin6-core (item 1; FunctionOutputSpec.container_form): a function output's container as the RESULT nesting
#: form (core/result_store.mojo RESULT_FORM_LIST 1, RESULT_FORM_TUPLE 2)
OUTPUT_CONTAINER_FORMS = {"list": 1, "tuple": 2}
#: the item class each output dtype's elements are (a container's stated item types must be it)
ITEM_CLASS_OF_DTYPE = {"I64": "int", "I32": "int", "U8": "int", "U32": "int", "I8": "int", "F64": "float",
                       "F32": "float", "BOOL": "bool"}


def nested_container(o):
    """True for a function output the core answers nested by `_contain_outputs` (lane thin6-core, item 1): a tuple /
    list container (not a split output's), a split output's parts as tuples ("python_nested"), or a fixed-length output
    as a mapping ("python_fields")."""
    return bool((o.get("container") in OUTPUT_CONTAINER_FORMS and "split_by" not in o)
                or (o.get("python_nested") == "tuple" and isinstance(o.get("split_by"), str))
                or o.get("python_fields")
                or o.get("entry_nested") is True)  # lane w7-core / w27-core: the entry's own mapping or list
#: the notice categories (capi mojolearn_estimator_notice / mojolearn_result_notice: 1 UserWarning, 2 RuntimeWarning,
#: 3 UndefinedMetricWarning; lane w805: 12 SciPy's DegenerateDataWarning, core/member_notice_category.mojo)
NOTICE_CATEGORIES = {"user": 1, "runtime": 2, "undefined_metric": 3, "data_conversion": 4, "degenerate_data": 12}
#: spec 4.2 / F0: before any array is read (construct, fit), after the shapes (fit_x, fit_xy), after the contents
FUNCTION_STAGES = ("construct", "fit", "fit_x", "fit_xy", "fit_data")
#: estimator-param keys that name NEW words or core functions an estimator has and a function does not (W2-GEN:
#: none_flag_word / _bit / _value are a function param's too, audit-p3-f3b SN5 / audit-p3-f2b SN1: the request's int)
ESTIMATOR_ONLY = ("pack_also", "fresh_word")
#: the placeholders of the call surface's texts (core/function_call.mojo `_fill`); lane P3-F1 S1: the F0 audit's
#: mismatch shapes; W2-GEN: {dtype_name} (p3-f3a N4) and {lengths} (an ARRAY LIST's rows, audit-p3-f8 R2-F8e')
SURFACE_PLACEHOLDERS = {"fn", "name", "dim", "expected", "got", "dtype", "expected_shape", "got_shape", "dtype_name",
                        "lengths"}
# lane VERIFY-COVER: "verify_none", the one sentence why the core verify has no lane for the function (read by
# tools/ops/gen_verify_table.py through capi/tests/conformance.d' X records)
#: (lane wire-gen, nn1 W9 / misc-a W-VERIFY-1: "verify", the function's own core-verify lane that makes states and
#: calls methods first: {"makes": [{"estimator", "construct": {param: value}}], "calls": [{"on": make index, "method",
#: "values": [case values or {"key", "ref"}], "arrays": [case arrays], "as": name}], "values": [case values or {"key",
#: "ref": a call's "as" or "make:<k>"}], "arrays": [case arrays], "digest": "result" | "make:<k>"}; the p1a estimator
#: cases are the other source of such lanes, capi/tests/function_estimator_cases_<lane>.json)
CONFORMANCE_KEYS = {"refusal", "note", "verify_none", "verify"}
VERIFY_FN_KEYS = {"makes", "calls", "values", "arrays", "digest", "column", "note",
                  # lane fixtures-fast: why the lane keeps an iteration count above the cost tool's budget (tool only)
                  "cost_allow",
                  # lane integ2 (misc-a2 W-VERIFY-SKIP): RESULT fields left out of the digest (seconds, not bits)
                  "skip_fields",
                  # lane wire5-gen (leftovers3 W-LO10): the lane's own files ([{name, text}], written into its scratch
                  # directory; a tamper changes the first), the result-object fields that are STATES, and the
                  # multi-call form run on that state after the call ("on" -1 the state; the call with "digest")
                  "files", "state_fields", "after"}
#: (lane integ2, misc-a2 W-VERIFY-SAVE: a make fitted on its own light arrays before the function's call; lane
#: wire5-gen, W-LO10: "construct_of", the construct of that estimator's own conformance_verify, copied here)
VERIFY_FN_MAKE_KEYS = {"estimator", "construct", "fit", "fit_arrays", "construct_of"}
#: audit w684a (2026-12-23): "expect", the after call's own expectation list (judged on that call's RESULT fields:
#: tools/ops/gen_verify_table.py `function_verify_lines`, core/verify_run.mojo `_after_expectations`)
VERIFY_FN_AFTER_KEYS = {"on", "method", "values", "arrays", "as", "digest", "keywords", "note", "expect"}
VERIFY_FN_CALL_KEYS = {"on", "method", "values", "arrays", "as"}
REFUSAL_KEYS = {"param", "kind", "value", "text"}
SYMBOL_RE = re.compile(r"^[a-z][a-z0-9_]*$")
#: "[]" (rank 0), "[a]" .. "[a,b,c,...]" (rank 1 .. RANK_MAX), or "[n] or [n,k]" (RANK_1_OR_2)
SHAPE_RE = re.compile(r"^\[((?:[a-z][a-z0-9_]*)(?:,[a-z][a-z0-9_]*)*)?\]$")
SHAPE_OR_RE = re.compile(r"^\[([a-z][a-z0-9_]*)\] or \[([a-z][a-z0-9_]*),([a-z][a-z0-9_]*)\]$")
#: W2-GEN: "[...]" (RANK_ANY) and "[a,b] or [a,b,c]" (RANK_2_OR_3)
SHAPE_ANY_RE = re.compile(r"^\[\.\.\.\]$")
#: audit doors-data I: "[n,...]" (RANK_LEAD)
SHAPE_LEAD_RE = re.compile(r"^\[([a-z][a-z0-9_]*),\.\.\.\]$")
SHAPE_OR3_RE = re.compile(r"^\[([a-z][a-z0-9_]*),([a-z][a-z0-9_]*)\] or \[([a-z][a-z0-9_]*),([a-z][a-z0-9_]*),"
                          r"([a-z][a-z0-9_]*)\]$")
#: "<count>", or "<symbol>[ * m][ // d][ + a]" (the F0 audit's divisor: rfft's "n // 2 + 1"); W2-GEN (audit-p3-f8
#: R2-F8c): the multiplier may be a SYMBOL ("n * k": FunctionOutputSpec.bound_mul_dim)
BOUND_RE = re.compile(r"^(?:(\d+)|([a-z][a-z0-9_]*)(?: \* (\d+|[a-z][a-z0-9_]*))?(?: // (\d+))?(?: \+ (\d+))?)$")
#: lane GENFIX: an ARRAY output of a fixed length, "[11]" (pharmacometrics.npde's eleven test values): rank 1, no
#: symbol (dim0 -1), its rows the count (bound_add; core/function_call.mojo `function_output_shape`: dim0 -1 answers
#: bound_add rows)
FIXED_SHAPE_RE = re.compile(r"^\[([1-9][0-9]*)\]$")
#: a function's name: an identifier, or "Class.method" (lane wire-gen, nn1's BatchSource.seal)
FUNCTION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$")
#: (lane legacy-py, 2026-12-10: PYTHON_FILE_RE and PUBLIC_PATH_RE, the provenance forms of the retired "python" key,
#: are deleted with it)
#: genfix3 (lane core-verify-commands, its doubt D2): THE COMMAND-LINE FORM of a function whose old public operation is a
#: `python -m mojolearn` command, not a Python def ("python -m mojolearn verify --tamper-test", "python -m mojolearn
#: conformance export"): its subcommand words and its flag. `cli_problems` checks that each subcommand and the flag
#: are the shipped adapter's (`_cli_words`): a command that does not exist is a problem. The params' names are the C
#: form's. (Lane legacy-py: the form is now the "command" key's.)
COMMAND_RE = re.compile(r"^python -m mojolearn((?: [a-z][a-z0-9-]*)+)( --[a-z][a-z0-9-]*)?$")
MODULE_RE = re.compile(r"^([a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*)?$")
# the lanes' conformance cases (F0 SHARED NEEDS "R2": capi/tests/function_smoke.c `mojolearn_function_case`)
#: (lane w745: "distributions", rows tools/ops/function_schema_file.py `expand_cases` writes out into cases)
#: (lane w765: "calls", one row a case of any function, written out by the same function)
#: (lane w831: "grid", what an accuracy grid's methods are held to, the same function)
#: (lane w1345: "located", the laws at arrays of loc and scale, derived from their stated answers: tools/ops/located_cases.py)
CASE_FILE_KEYS = {"cases", "source", "note", "distributions", "calls", "grid", "located"}
#: (lane wire-gen, p1a W4: "column" "any" (the default) or "gpu", a case only a GPU library replays; the cases of
#: capi/tests/function_gpu_cases_<lane>.json are "gpu" without the key)
CASE_KEYS = {"function", "fixture", "values", "arrays", "expect", "refusal", "note", "column"}
#: (W2-GEN: "texts" a list of texts, MOJOLEARN_VALUE_TEXTS: audit-p3-f4 S-SIG-CASE / audit-p3-f5 S7; "integers" exact
#: int64 elements, MOJOLEARN_VALUE_INTEGERS: audit-p3-f6b SN-INTS)
CASE_VALUE_KEYS = {"key", "kind", "number", "integer", "text", "tuple", "texts", "integers", "dict",
                   # lane w560-array-params: a numbers / integers value's own shape (1 .. 8 extents) and element type,
                   # passed as one strided descriptor (capi/tests/function_cases_load.h `fcl_shaped`)
                   "shape", "dtype"}
#: (W2-GEN: "shape" the array's extents, rank 0 .. 8, rows / cols its flat view: audit-p3-f6b SN-CASE-RANK)
#: (lane w793: no sparse array here. A function call with one is a member case, capi/tests/member_cases_<lane>.json
#: {"calls": [{"function": .., "arrays": [{"key": .., "sparse": {..}}]}]}, or a verify lane's "csr" array: these cases
#: are read by capi/tests/function_cases_load.h, whose own sparse reader would be a second copy of member_cases_run.h's
#: `mc_sparse_of` in hand-written C)
CASE_ARRAY_KEYS = {"key", "dtype", "rows", "cols", "data", "shape"}
#: (W2-GEN: "text" a TEXT field's exact value (p3-f3a N10, audit-p3-f1b ONE LIST 5), "dtype" the field's dtype name
#: (audit-p3-f4 S-SIG-CASE), "shape" its extents (audit-p3-f5 S7))
#: (lane w831: "rtol", a relative tolerance beside the absolute one, as the member cases have it: a value is right within
#: tolerance + rtol |want|)
CASE_EXPECT_KEYS = {"name", "values", "tolerance", "rtol", "text", "dtype", "shape",
                    # lane thin7-core (cases-m FOR, csmoke T / X-SUB): a TEXT field CONTAINING this text
                    # (read_nmtran's long texts: smoke_recipe.h / smoke_p3nlme.h move here); a runner checks a substring
                    "contains"}
#: lane P3-W1B: a case's array elements plus expected values, at most (the cases travel inline in
#: capi/tests/conformance.d, which every language's runner reads: small cases only)
CASE_ELEMENTS_MAX = 4096
#: MOJOLEARN_VALUE_* of a case value's kind (capi/mojolearn_core.h)
#: (audit w530-t3a, 2026-12-20: "dict", MOJOLEARN_VALUE_DICT, the member cases' form {"key", "kind": "dict", "dict":
#: {text key: number | bool | text}}, laid out by capi/tests/function_cases_load.h as member_cases_run.h lays it)
CASE_KINDS = {"int": 0, "float": 1, "bool": 2, "str": 3, "None": 4, "numbers": 5, "integers": 11, "texts": 12, "dict": 7}
CASE_C_TYPES = {"F32": ("float", "%rf"), "F64": ("double", "%r"), "I32": ("int32_t", "%d"), "I64": ("int64_t", "%dLL"),
                # W2-GEN (THE ONE dtype table): byte / 16-bit / unsigned codes as integers; a complex array's data is
                # its (re, im) parts, 2 x the elements (C64 float parts, C128 double parts); TEXT its values (below)
                "U8": ("uint8_t", "%d"), "BF16": ("uint16_t", "%d"), "U32": ("uint32_t", "%d"), "I8": ("int8_t", "%d"),
                "C64": ("float", "%rf"), "C128": ("double", "%r"), "TEXT": ("uint8_t", "%d"),
                # audit doors-data I / J: a bool array (MOJOLEARN_DTYPE_BOOL), one byte 0 / 1 an element
                "BOOL": ("uint8_t", "%d"),
                # lane caps2-core: int64 nanoseconds since 1970 (MOJOLEARN_DTYPE_DATETIME_NS)
                "DATETIME_NS": ("int64_t", "%dLL"),
                # lane w10-glcm: float16 (MOJOLEARN_DTYPE_F16) written as its VALUES, as F32 is; each runner encodes the
                # IEEE half bits once (models.safetensors.widen_f16's verify-lane case, verify_lane_case)
                "F16": ("uint16_t", "%r")}
#: the MOJOLEARN_DTYPE_ code of a case dtype (the generated header writes the name; capi/mojolearn_core.h defines it)
CASE_DTYPE_PARTS = {"C64": 2, "C128": 2}


def conformance_cases():
    """tools/ops/conformance_cases.py, loaded beside this file (once)."""
    found = sys.modules.get("conformance_cases")
    if found is None:
        spec = importlib.util.spec_from_file_location("conformance_cases",
                                                      Path(__file__).resolve().parent / "conformance_cases.py")
        found = importlib.util.module_from_spec(spec)
        sys.modules["conformance_cases"] = found
        spec.loader.exec_module(found)
    return found


def case_outputs(gen, estimators, functions, member_json_text, function_json_text):
    """{path: text} of capi/tests/conformance.d: tools/ops/conformance_cases.py `case_files` with the unit that serves each
    class and each function (`schema_owners`, `function_owners`: the units their rows modules are written by), and
    `call_presence` of every function at its defaults, by path: the default-settings cases."""
    owners = {"estimators": {estimators[i]["name"]: unit for unit, held in gen.schema_owners(estimators) for i in held},
              "functions": {functions[i]["_path"]: unit for unit, held in function_owners(gen, functions) for i in held}}
    files = conformance_cases().case_files(
        member_json_text, function_json_text, owners,
        defaults={f["_path"]: call_presence(f) for f in functions if "c_pending" not in f})
    return {LINE_CASES_OUT.parent / name: text for name, text in files.items()}


def stale_cases(outputs):
    """The case files in the tree this run does not write: a part of a unit that serves no record any more, and the one
    file the parts replaced."""
    old = REPO / conformance_cases().OLD_REL
    return sorted(p for p in LINE_CASES_OUT.parent.glob("*.cases") if p not in outputs) + ([old] if old.exists() else [])


#: a case value (tools/ops/conformance_cases.py's call form) that this reading takes as a plain value: its kind and how
#: its value reads
_GIVEN_PLAIN = {"bool": lambda v: bool(v.get("integer", 0)), "int": lambda v: v.get("integer"),
                "float": lambda v: v.get("number"), "str": lambda v: v.get("text"), "None": lambda v: None}
#: no plain value (a reference, a saved path, a list, a state): the words it writes are not known here
_UNREAD = object()


def _given_value(v):
    """The plain value a call gives in case value `v` ({key, kind, integer | number | text}), or _UNREAD for a value of
    another form (a reference to a make or an earlier answer, a saved path, a list, an array)."""
    if not isinstance(v, dict) or any(k in v for k in ("ref", "refs", "saved", "from")):
        return _UNREAD
    read = _GIVEN_PLAIN.get(v.get("kind"))
    return _UNREAD if read is None else read(v)


def _param_words(p, d):
    """The request ints function param `p` writes when the call passes it the value `d` (its default when the call
    leaves it out), as far as the schema states them: {int index: value}. A truthy param the value's truth (1 / 0; a
    bool, a number or None only); an enum the value's spelling code; an integer param (not read as a float) the
    integer; a union at None the words of its "none" form. Any other value, or a value _UNREAD, writes words this
    reading does not know (nothing)."""
    kind_of = p.get("type")
    out = {}
    if d is _UNREAD:
        return out
    pack = p.get("pack")
    if isinstance(pack, dict) and len(pack) == 1:
        kind, index = next(iter(pack.items()))
        value = None
        if kind_of == "truthy":
            value = 1 if d else 0
        elif kind_of == "enum" and isinstance(d, str) and isinstance(p.get("spellings"), dict):
            value = p["spellings"].get(d)
        elif kind_of == "number" and isinstance(d, bool):
            value = int(d)
        elif kind_of == "number" and isinstance(d, int) and not float_reading(p):
            value = d
        if kind in ("int", "word") and isinstance(index, int) and isinstance(value, int) \
                and not isinstance(value, bool):
            out[index] = value
    if kind_of == "union" and d is None:
        for form in p.get("forms") or []:
            if isinstance(form, dict) and form.get("accept") == "none":
                for key, value in (form.get("words") or {}).items():
                    if str(key).isdigit() and isinstance(value, int) and not isinstance(value, bool):
                        out.setdefault(int(key), value)
                break
    return out


def call_presence(f, values=None, bound=None):
    """THE PRESENCE OF EACH OUTPUT FOR ONE CALL: each visible output of function `f` (a schema function, as
    core/schema/functions/*.json states it) for a call that passes the case values `values` ({key, kind, integer |
    number | text}: tools/ops/conformance_cases.py's call form) and leaves every other setting at its default:
    {name: {"present": True / False / None, "param": the param whose int its `when` reads, or None, "why": None or the
    word why not known}}. The one reading of a `when` for every generated expectation: the default-settings cases
    (values None: every setting at its default, conformance_cases.py `default_records`) and the verify tests'
    structure (tools/ops/gen_verify_table.py `schema_expectations`, the test's own values). An output without `when` or
    `entry_omits` is present; one whose `when` reads an int a param writes for the value it has in the call
    (`_param_words`) is present exactly when that int meets the condition (absent when it does not, entry_omits or
    not); one the entry decides (entry_omits, why "entry"), whose `when` reads an int a given value of no plain reading
    writes (why "given"), or an int no value states (a shape symbol's, a param this reading does not know; why
    "unknown"), is None: not checked. `bound` ({shape symbol: extent}, the call's arrays bind them): a `when` on a
    shape symbol's int reads that extent (the schema's "dims" name the int each symbol is packed in)."""
    given = {}
    for v in values or []:
        if isinstance(v, dict) and isinstance(v.get("key"), str):
            given[v["key"]] = _given_value(v)
    words, owner, unread = {}, {}, set()
    for p in f.get("params") or []:
        if not isinstance(p, dict):
            continue
        d = p.get("default")
        if p.get("name") in given:
            d = given[p["name"]]
            if p.get("type") == "truthy" and isinstance(d, str):
                d = _UNREAD  # (a text's truth is the entry's reading, not stated here)
            if d is _UNREAD and isinstance(p.get("pack"), dict):
                unread |= {i for i in p["pack"].values() if isinstance(i, int)}
        for index, value in _param_words(p, d).items():
            if index not in words:
                words[index], owner[index] = value, p.get("name")
    dim_of = {next(iter(d.values())): sym for sym, d in (f.get("dims") or {}).items()
              if isinstance(d, dict) and len(d) == 1}
    out = {}
    for o in f.get("outputs") or []:
        if not isinstance(o, dict) or o.get("hidden"):
            continue
        when = o.get("when")
        present, why = (None, "entry") if o.get("entry_omits") is True else (True, None)
        param = None
        if isinstance(when, dict):
            index = when.get("int", when.get("word"))
            value = words.get(index) if index not in dim_of else (bound or {}).get(dim_of[index])
            param = owner.get(index)
            if value is None:
                present, why = None, ("given" if index in unread else "unknown")
            elif ("equals" in when and value != when["equals"]) or ("not" in when and value == when["not"]):
                present, why = False, None
        out[o["name"]] = {"present": present, "param": param, "why": why}
    return out


def member_schema():
    """tools/ops/gen_member_schema.py (the estimator grammar's checks and emitters, its rule-zero problem list)."""
    found = sys.modules.get("gen_member_schema")
    if found is not None:
        return found
    spec = importlib.util.spec_from_file_location("gen_member_schema",
                                                  Path(__file__).resolve().parent / "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen_member_schema"] = module
    spec.loader.exec_module(module)
    return module


#: the schema estimators by name, set once per load (`load_functions`)
_ESTIMATORS = {}


# ---- loading (called by tools/ops/gen_member_schema.py `load_all`, with that module's names as `gen`)


def load_functions(gen, estimators, abi):
    """Every function of core/schema/functions/*.json, rule zero applied (problems go to `gen`'s list); each
    function dict gains "_module", "_path" (the public path: "metrics.r2_score", a top-level function its bare name),
    "_file", "_conds", "_request" (the request facts), "_manifest" (its manifest entry)."""
    out = []
    # lane wire-gen: the estimators by name (a state output's kind_name, an estimator case's make)
    _ESTIMATORS.clear()
    _ESTIMATORS.update({e["name"]: e for e in estimators if isinstance(e, dict) and isinstance(e.get("name"), str)})
    if not FUNCTION_DIR.exists():
        return out
    paths = {}
    objects = []  # lane w779: (file, module, its "objects")
    for path in sorted(FUNCTION_DIR.glob("*.json")):
        doc = gen.parse_json(path)
        where = "functions/" + path.name
        if doc is None or not gen._keys(doc, FILE_KEYS, where):
            continue
        # lane w705b: the file's "shared" words written out into its functions, which rule zero then checks whole
        wrong = []
        doc = function_schema_file.expand(doc, wrong)
        for text in wrong:
            gen.problem(where, text)
        module = doc.get("module")
        if not isinstance(module, str) or not MODULE_RE.match(module):
            gen.problem(where, "module is the public module (\"metrics\", \"linalg_fast\", \"\" the top level)")
            continue
        if not isinstance(doc.get("functions"), list):
            gen.problem(where, "functions is a list")
            continue
        holds = frozen_problems(gen, doc, where)
        if "objects" in doc:
            objects.append((where, module, doc["objects"]))
        for f in doc["functions"]:
            if not isinstance(f, dict):
                gen.problem(where, "a function is an object")
                continue
            if holds is not None:
                # lane w656: the names the module's frozen object holds and its doc line (manifest only)
                f["_frozen"] = {"holds": list(holds), "doc": doc["frozen"].get("doc", "")}
            f["_file"] = path.name
            f["_module"] = module
            f["_path"] = (module + "." if module else "") + str(f.get("name"))
            if f["_path"] in paths:
                gen.problem(where, "the public path %s is given twice (also in %s)" % (f["_path"], paths[f["_path"]]))
                continue
            paths[f["_path"]] = path.name
            if check_function(gen, f):
                out.append(f)
    if not gen._PROBLEMS:
        for f in out:
            gen.seed_param_docs(f.get("params", []), "call")
            f["_manifest"] = manifest_function(gen, f)
        for where, module, rows in objects:
            attach_objects(gen, out, module, rows, where)
        out = function_table_order(gen, out)  # (lane w1435: THE FUNCTION TABLE'S ORDER IS APPEND-ONLY, below)
    return out


# lane w1435 (2027-01-01; AGENTS.md "Where a body lives": "identifiers and file order never renumber existing
# operations"): THE FUNCTION TABLE'S ORDER IS APPEND-ONLY, as the estimators' is (tools/ops/gen_member_schema.py
# `table_order`, core/schema/table_order.txt). The table was in schema-file order, so a function added in any file but
# the last moved the index of every function after it: the index words of core/function_schema_table.mojo, the owners'
# and the rows' digits of core/function_schema_rows.mojo, and with them the verify key of every unit that can ask for a
# later function (tools/ops/front_names.py: an entry holds its index). core/schema/function_table_order.txt is the
# estimators' form: `base N` (the N functions it does not name keep file order), then one public path a line, in
# table order. A function added is appended there by its path; one in no line while the count is over the base, a
# path listed twice and a path no schema states are rule-zero problems. No file (a test's schema directory; this tree
# until `--write-order` has run once): file order, as before. `--write-order` writes the first file, `base <today's
# count>` and no name: no index moves by it. Every generated table takes its order from `load_functions`, so all read
# the same one; the tools that walk the schema files themselves (the catalog, the parameter tests, the cost model)
# key by path and hold no index.
FUNCTION_ORDER_NAME = "function_table_order.txt"  # beside FUNCTION_DIR (read at the call: a test's has none)


def function_order_path():
    return FUNCTION_DIR.parent / FUNCTION_ORDER_NAME


def function_table_order(gen, functions, path=None):
    """`functions` in table order (the note above); unchanged, with a rule-zero problem, when the order file does not
    describe them."""
    path = function_order_path() if path is None else path
    base, appended = gen.read_table_order(path)
    where = "core/schema/" + FUNCTION_ORDER_NAME
    if appended is None:
        return functions
    if base is None:
        gen.problem(where, "no `base <n>` line (the count of the functions kept in file order)")
        return functions
    if len(set(appended)) != len(appended):
        gen.problem(where, "a path is listed twice: %s" % sorted({n for n in appended if appended.count(n) > 1}))
        return functions
    by_path = {f["_path"]: f for f in functions}
    missing = [n for n in appended if n not in by_path]
    if missing:
        gen.problem(where, "%s: no schema function of that path (a function listed here that is removed or renamed: "
                    "remove or rename its line; the base does not change)" % ", ".join(missing[:8]))
        return functions
    listed = set(appended)
    head = [f for f in functions if f["_path"] not in listed]
    if len(head) != base:
        gen.problem(where, "%d functions are in no line of it and its base is %d: append the public path of every "
                    "function added to the end of this file (added only in its schema file, it moves the table index of "
                    "every function after it, and the verify key of every unit that can ask for one of them); only when "
                    "a function of the base was removed (the indexes after it move, once) is the base set to %d"
                    % (len(head), base, len(head)))
        return functions
    return head + [by_path[n] for n in appended]


def function_order_text(count):
    """The first order file (`--write-order`): the functions there are keep file order, so no index moves."""
    return ("# THE FUNCTION TABLE'S ORDER (tools/ops/gen_function_schema.py `function_table_order`): `base N`, the functions\n"
            "# kept in schema-file order; then the public path of every function added since, one a line, in the order\n"
            "# they were added. A NEW FUNCTION GOES AT THE END OF THIS FILE (\"stats.norm.pdf\"; a top-level one its name).\n"
            "# A function removed or renamed: remove or rename its line. '#' lines are notes.\n"
            "base %d\n" % count)


def _object_rules(gen, rows, names, where):
    """A "defaults" or "sets" list, checked: {"param": a name, "value": a constant, "when"?: {a name: the text it has}}."""
    made = []
    for r in rows or []:
        if not isinstance(r, dict) or not gen._keys(r, OBJECT_RULE_KEYS, where):
            continue
        when = r.get("when") or {}
        if r.get("param") not in names or not isinstance(when, dict) or len(when) > 1 \
                or any(k not in names or not isinstance(v, str) for k, v in when.items()) \
                or not isinstance(r.get("value"), (bool, int, str)):
            gen.problem(where, "a rule is {\"param\": one of %s, \"value\": a bool, an int or a text, \"when\"?: {a name: a text}}: "
                        "%s" % (sorted(names), r))
            continue
        made.append({"param": r["param"], "value": r["value"], "when": list(next(iter(when.items()))) if when else None})
    return made


def attach_objects(gen, functions, module, rows, where):
    """lane w779: a functions file's "objects": scipy.interpolate's classes, an additional form of the module's functions
    ("The interface hierarchy" point 4), as "frozen" is for a distribution. An object HOLDS what a fit answered and some of
    its constructor's arguments, and its methods are the module's functions called with them: no entry, no arithmetic. Each
    row, in the order the languages write them (kept with the function of `__call__`, or of the first method where the
    object is not called):

      name       the class's name
      signature  the constructor's arguments, the reference's names and order ("*": the ones after it by name); absent:
                 the fit's own
      fit        the function called once at construction with the arguments of its names ("" / absent: none)
      keeps      the outputs of the fit that the object holds; an output that a method's function takes as a VALUE (a
                 spline's degree k) is one integer and is held as that value
      makes      the row whose methods it has (CubicSpline makes a PPoly); absent: itself, and it states "methods". It holds
                 every value those methods take and every array one of them cannot do without; an array that is optional in
                 all of them it may lack (aslinearoperator's args), and they are then called without it
      defaults   [{param, value, when?}]: what a held argument is that was not given: the first row whose "when" (a
                 constructor argument given as that text) holds. The reference's defaults that differ by class
      methods    [{name, function, signature, names?, answers?, sets?}]: the function called with the method's own
                 arguments (`signature`; `names` {method's name: the function's} where they differ) and every held name it
                 takes. An own argument that is also held stands for the held one when it is given. `answers` the object the
                 outputs make, its other held arguments the same, `sets` rules on them ("when" a held value); of a method
                 that answers none, `sets` says what an own argument is that was not given, where the method's default
                 is not the function's (derivative(x) is of order 1). `varargs`
                 the method's first argument, an "or_array" list: several positional arguments are its arrays (SciPy's
                 interp(X, Y)), in the languages whose calls take any number, and its values go by name. `needs` the function's arguments that the
                 method cannot do without though the function can (set_smoothing_factor's s). `apart` its own optional
                 arguments that mean another thing than the held ones of the same name, and fall to the function's default
                 when they are not given (SparseLinearDML.effect_interval's alpha, a level, beside the lasso's that the
                 object holds: lane w1422). Of a method that answers an
                 object (lane w785): every output the object holds replaces what is held (add_xi's nodes, values and
                 weights), and so does an own argument it holds (set_yi's yi); `drops` the held arguments it does not get
                 (a derivative has no data); `in_place` the reference changes the object itself and answers nothing
                 (extend, set_smoothing_factor): so does Python's; a language of values answers the changed object
      statics    [{name, function, source?}]: the reference's constructors and functions under the class's own name
                 (PPoly.from_spline), for a language that has them: the module's function `function`, and what `source`
                 ({name, holds}) names is an object, or a tuple, of the held arguments `holds`, given for them. A name
                 alone (construct_fast) is the class's own constructor, of arrays with their first axis in front
      tuples     {name: held names}: the reference's attribute that is several held ones (BSpline.tck), likewise
      operators  lane w813: {"*" | "+" | "-" | "/": {object?, value?, reflected?, alone?}}: the reference's operators as
                 methods of this object: `object` with another object of its class on the right, `value` with a number or an
                 array there, `reflected` with one on the left, `alone` the unary form. A language with operators renders
                 them (Python, C++, Rust, Mojo, Lean, Julia, R); Go and MATLAB have the methods. `operand`: {held name: the
                 method's argument}, what an `object` method is given of the other object. "@" and "**" (lane w1188) are
                 Python's alone (OBJECT_PYTHON_OPERATORS). "[]" {value}, "==" {object}, "()" {object} and a "/" of two
                 objects that answers none (lane w1232a, OBJECT_SPELLINGS; the record's "spellings"): p[k], p == q, p(q) and
                 p / q, written where a language's own syntax can say them (Python, C++, Mojo, Julia, R all four; Lean p[k]
                 and p / q, since its == and its application answer no IO; Rust p / q, since its Index answers a reference
                 and its == no Result)
      stands_for {"array", "with"?, "all_languages"?} (lanes w805 and w813, one key since their merge, lane w823; lane
                 w813 wrote it "given"): the held array that stands for the object where a function's array argument is
                 given the object itself (stats.truncate(X, 0); minimize(hess_strategy=BFGS(...))), and the values `with`
                 that go with it (CensoredData as fit's data says censored=True); a value {"held": name} is another array
                 the object holds (a control path's knots go with its coefficients: cde.cdeint(X, ...), lane w1311).
                 `object_stand_ins` checks it and says which languages convert
      ready      true (lane w1232a): the module holds the object itself, scipy.odr.unilinear; a method's `remembers`: the last
                 answer that a later method goes on from, scipy.odr's ODR.run and restart (OBJECT_KEYS, OBJECT_METHOD_KEYS)
      family     the base class the reference has the class under, and `family_tests`, its functions that ask for the class
                 (spmatrix; isspmatrix, isspmatrix_csr)
      (a method's `returns`: of an `in_place` one in Python, "self" or the held name the reference answers: ode.integrate's
      y; the languages of values answer the changed object)

      a method's "operators" and "property": `object_stand_ins`; takes_frozen: `object_takes_frozen`; a method's
      "python_beside": `object_beside`

    Checked here (a problem stops the generators), then written whole into the manifest entry of the `__call__`'s function,
    "objects": every language renders the same record (adapter_templates/plan.py `objects`)."""
    by_name = {f["name"]: f for f in functions if f.get("_module") == module}
    if not isinstance(rows, list) or not module:
        gen.problem(where, "objects is a list of a module's objects")
        return
    kinds, made = {}, []
    for order, row in enumerate(rows):
        if not isinstance(row, dict) or not gen._keys(row, OBJECT_KEYS, where + " objects"):
            continue
        at = "%s object %s" % (where, row.get("name"))
        gen.check_catalog_words(row, at)
        fit = by_name.get(row.get("fit")) if row.get("fit") else None
        if row.get("fit") and fit is None:
            gen.problem(at, "its fit %s is no function of the module" % row["fit"])
            continue
        given = row.get("signature") or (fit or {}).get("signature")
        if not isinstance(row.get("name"), str) or not row.get("doc") or not isinstance(given, list):
            gen.problem(at, "an object has a name, a doc and a signature (or a fit)")
            continue
        star = given.index("*") if "*" in given else len(given)
        signature = [{"name": n, "keyword_only": k > star} for k, n in enumerate(given) if n != "*"]
        names = [s["name"] for s in signature]
        keeps = list(row.get("keeps") or [])
        answers = {o.get("name") for o in (fit or {}).get("outputs") or []}
        if (fit is None) != (not keeps) or any(k not in answers for k in keeps):
            gen.problem(at, "keeps names outputs of its fit: %s" % keeps)
            continue
        if fit is not None:
            missing = [s for s in required_names(fit) if s not in names]
            if missing:
                gen.problem(at, "its fit requires %s, which the constructor does not take" % missing)
        kind = kinds.get(row["makes"]) if row.get("makes") else None
        if bool(row.get("makes")) == bool(row.get("methods")) or (row.get("makes") and kind is None):
            gen.problem(at, "an object states its methods, or makes one stated before it")
            continue
        ruled = [r.get("param") for r in row.get("defaults") or [] if isinstance(r, dict)]
        if kind is None:
            kind = object_kind(gen, by_name, row, set(names) | set(keeps) | set(ruled), at)
            if kind is None:
                continue
            kinds[row["name"]] = kind
            kind["kept"] = keeps
        # (lane w1222: an array every method's function can do without may lack: an operator made of a matrix has no `args`)
        lacking = [h for h in kind["arrays"] + kind["values"] if h not in keeps and h not in names and h not in ruled
                   and h not in kind["may_lack"]]
        if lacking:
            gen.problem(at, "its methods need %s, which it does not hold" % lacking)
        held = [n for n in names if n in kind["arrays"] + kind["values"] and n not in keeps]
        used = set(held) | set((fit or {}).get("signature") or [])
        idle = [n for n in names if n not in used]
        if idle:
            gen.problem(at, "its arguments %s go nowhere" % idle)
        record = {"name": row["name"], "doc": row["doc"], "module": module, "order": order,
                  "makes": row.get("makes") or row["name"], "signature": signature,
                  "fit": fit["_path"] if fit else None,
                  "fit_takes": [n for n in names if fit and n in fit["signature"]],
                  "keeps": [{"name": k, "value": k in kind["values"]} for k in keeps], "holds": held,
                  "defaults": _object_rules(gen, row.get("defaults"), set(names) | set(kind["values"]), at)}
        if "ready" in row:
            if row["ready"] is not True or not row.get("makes") or not fit or fit["name"] == row["name"] or required_names(fit):
                gen.problem(at, "ready is true, of a row that makes another's object by a fit that needs no argument")
            record["ready"] = True
        if row.get("family") is not None or row.get("family_tests") is not None:
            tests = row.get("family_tests") or []
            if not isinstance(row.get("family"), str) or not isinstance(tests, list) or any(
                    not isinstance(n, str) or not n.isidentifier() or n in by_name for n in [row["family"], *tests]):
                gen.problem(at, "family is the name of a base class and family_tests a list of names, none a function of the module")
            else:
                record.update(family=row["family"], family_tests=list(tests))
        late = None if row.get("varargs") else object_late_required(by_name, fit, kind, keeps, signature)
        if late:
            gen.problem(at, "its required argument %s stands after %s, which has a default: no language with positional "
                            "defaults has that order (state the reference's signature: what its fit answers under a name is "
                            "never required)" % late)
        if row.get("varargs"):  # (lane w804: the constructor's first argument, a list of arrays: Rbf(x, y, d) in Python)
            if names[:1] != [row["varargs"]] or not any(a["name"] == row["varargs"] and a.get("list") for f in (
                    [fit] if fit else [by_name[m["function"].rsplit(".", 1)[-1]] for m in kind["methods"]]) for a in f["arrays"]):
                gen.problem(at, "varargs names the constructor's first argument, a list of arrays")
            record["varargs"] = row["varargs"]
        if row.get("methods"):
            record.update(arrays=kind["arrays"], values=kind["values"], methods=kind["methods"],
                          statics=object_statics(gen, by_name, row, kind, at), tuples=dict(row.get("tuples") or {}))
            record["operators"], record["operand"], spellings = object_operators(gen, by_name, row, kind, at)
            if spellings:  # (lane w1232a; in the record only where stated)
                record["spellings"] = spellings
            python = {s: record["operators"].pop(s) for s in OBJECT_PYTHON_OPERATORS if s in record["operators"]}
            if python:  # (lane w1188; in the record only where stated)
                record["python_operators"] = python
            # (lane w819: an array the constructor always takes, a k-d tree's points, is always held, as one its fit makes is)
            always = keeps + [h for h in held if h in kind["arrays"] and any(
                h in required_names(by_name[m["function"].rsplit(".", 1)[-1]]) for m in kind["methods"])]
            wrong = [t for t, items in record["tuples"].items() if set(items) - set(kind["arrays"] + kind["values"])]
            if wrong:
                gen.problem(at, "tuples: %s are not all held" % wrong)
            object_stand_ins(gen, row, kind, record, always, at)
        elif row.get("statics") or row.get("tuples") or row.get("operators") or row.get("stands_for"):
            gen.problem(at, "statics, tuples, operators and stands_for belong to an object with methods of its own")
        if row.get("takes_frozen") is not None:
            object_takes_frozen(gen, row["takes_frozen"], fit, record, at)
        made.append((kind["call"], record))
    for name, m in [(name, m) for name, k in kinds.items() for m in k["methods"]]:
        object_answer(gen, by_name, kinds, name, m, where)
        if m.get("wraps") is not None:
            object_wraps(gen, by_name, kinds, m, {"argument", "value", "object"}, where)
        if m.get("python_beside") is not None:
            object_beside(gen, by_name, m, where)
    for _call, record in made:
        for s in record.get("statics") or []:
            if s.get("wraps") is not None:
                object_wraps(gen, by_name, kinds, s, {"output", "object"}, where)
    for call, record in made:
        by_name[call]["_manifest"].setdefault("objects", []).append(record)


def object_late_required(by_name, fit, kind, keeps, signature):
    """(audit w1104a) (a required argument, the optional one before it) of a constructor whose positional arguments have
    that order, or None. Required is as plan.py `object_spec` reads it, the one reading of every language: by the first of
    its functions that takes the name, or by a method that needs what is held under it, unless the fit answers it (a
    spline's degree k, held whether it was given or not)."""
    calls = [by_name[m["function"].rsplit(".", 1)[-1]] for m in kind["methods"]]
    needed = {n for m, f in zip(kind["methods"], calls) for n in required_names(f) if n in m["held"] and n not in keeps}
    optional = None
    for s in signature:
        if s["keyword_only"]:
            return None
        first = next((f for f in ([fit] if fit else []) + calls if s["name"] in f["signature"]), None)
        if s["name"] in needed or (first is not None and s["name"] in (
                required_names(first) + list(first.get("python_required") or [])
                + [a["name"] for a in first["arrays"] if a.get("none_positional")])):
            if optional is not None:
                return s["name"], optional
        else:
            optional = optional or s["name"]
    return None


def object_answer(gen, by_name, kinds, name, m, where):
    """What the object that method `m` of the object `name` answers takes from the call (`attach_objects`): "keeps", the
    outputs it holds, and of each own argument "replaces", whether it stands for a held one from then on. Neither for a
    method that answers none."""
    m["keeps"] = []
    for a in m["own"]:
        a["replaces"] = False
    if not m["answers"]:
        if m["drops"] or m["in_place"]:
            gen.problem(where, "the method %s answers no object: it drops nothing and changes none" % m["name"])
        return
    if m["answers"] not in kinds:
        gen.problem(where, "the method %s answers %s, which is no object with methods" % (m["name"], m["answers"]))
        return
    if m["in_place"] and m["answers"] != name:
        gen.problem(where, "the method %s changes its object in place, so it answers a %s" % (m["name"], name))
    kind = kinds[m["answers"]]
    # (lane w813: an attribute that no method takes, ShortTimeFFT's fac_psd, is held as well, and changes with its object)
    held = list(dict.fromkeys(kind["arrays"] + kind["values"] + kind["kept"]))
    f = next(f for f in by_name.values() if f["_path"] == m["function"])
    m["keeps"] = [{"name": o["name"], "value": o["name"] in kind["values"]} for o in f.get("outputs") or []
                  if o["name"] in held]
    for a in m["own"]:
        a["replaces"] = a["argument"] in held
    if not m["keeps"]:
        gen.problem(where, "the method %s answers a %s, which holds none of its outputs" % (m["name"], m["answers"]))
    if set(m["drops"]) - set(held) or set(m["drops"]) & {k["name"] for k in m["keeps"]}:
        gen.problem(where, "the method %s drops what is not held, or what it answers: %s" % (m["name"], m["drops"]))


def object_wraps(gen, by_name, kinds, row, keys, where):
    """The "wraps" of a static or a method, checked, and the array its object holds put in it ("holds"): an object with
    methods of the module that keeps exactly one output of its fit, that output an array; a static's "output" an output of
    its function, not the only one; a method's "argument" one of its own, its "value" an int or a text."""
    wraps = row["wraps"]
    f = next((f for f in by_name.values() if f["_path"] == row["function"]), None)
    kind = kinds.get(wraps.get("object")) if isinstance(wraps, dict) else None
    kept = kind["kept"] if kind else []
    outputs = [o.get("name") for o in (f or {}).get("outputs") or []]
    fine = (kind is not None and set(wraps) == keys and len(kept) == 1 and kept[0] not in kind["values"] and f is not None)
    if fine and "output" in keys:
        fine = wraps["output"] in outputs and len(outputs) > 1
    elif fine:
        fine = (wraps["argument"] in [a["name"] for a in row["own"]] and isinstance(wraps["value"], (int, str))
                and not row["answers"] and len(outputs) == 1)
    if not fine:
        gen.problem(where, "wraps of %s is %s: {\"output\" (a static's), or \"argument\" and \"value\" (a method's), \"object\": "
                           "an object with methods that keeps one array}" % (row.get("name"), wraps))
        row["wraps"] = None
        return
    row["wraps"] = dict(wraps, holds=kept[0])


def object_beside(gen, by_name, m, where):
    """The "python_beside" of a method, checked: the method answers an object that keeps its function's first output alone,
    no argument of its own has the name of the one that asks, and "outputs" names every other output of the function, in
    order, each with an own array of the method's."""
    beside = m["python_beside"]
    f = next(f for f in by_name.values() if f["_path"] == m["function"])
    outputs = [o.get("name") for o in f.get("outputs") or []]
    arrays = {a["name"] for a in m["own"] if a["array"]}
    if not (isinstance(beside, dict) and set(beside) == {"param", "outputs"} and isinstance(beside["outputs"], dict)
            and m["answers"] and not m["in_place"] and [k["name"] for k in m["keeps"]] == outputs[:1]
            and beside["param"] in {p["name"] for p in f["params"]} - {a["argument"] for a in m["own"]}
            and list(beside["outputs"]) == outputs[1:] and set(beside["outputs"].values()) <= arrays):
        gen.problem(where, "python_beside of %s is %s: {\"param\": the function's argument that asks for the further outputs, "
                           "\"outputs\": {each output after the first: the method's own array it is of}}, of a method that "
                           "answers an object of the first" % (m["name"], beside))
        m["python_beside"] = None


#: lane w805: the operators a method may stand for, by Python's names of them
OBJECT_OPERATORS = {"__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
                    "__pow__", "__rpow__", "__neg__", "__abs__"}


def object_stand_ins(gen, row, kind, record, always, at):
    """lane w805 (scipy.stats' distributions): an object's "stands_for", {array, with?}, and its methods' "operators",
    checked. An object given where a function takes an array stands for the held array `array`, and the values `with` go with
    it (truncate(X, 0) and X.truncate(0) are one call; CensoredData given as fit's data says censored=True): in Python, where
    a value has no declared type; elsewhere the held array itself is passed. Lane w823 (the merge of this with lane w813's
    "given", the same statement under another name; what differed is a parameter of the one key): with "all_languages":
    true every language converts (lanes w813 and w819: a quasi-Newton strategy, a k-d tree's points; C++ and Rust and
    Lean implicitly, Go as an Array, R, Julia and MATLAB where arrays are read, Mojo by `given()`: plan.py
    `object_stands_for`; Python as above, and an argument that is no array by "python_given"), and then `array` is one of
    `always`, an array its fit makes or its constructor always takes, that is no value: a conversion written into a type
    never lends an array that may not be there. What goes `with` it goes in every language (lane w1325, a control path's
    knots and interpolation: plan.py `object_stands_with`; the array of the call carries it, and the runtime's one function
    call puts each where the call does not give that argument itself). Without "all_languages" `array`
    is any array a method takes of what the object holds, or one of `always`. `operators` names what a method answers for
    in a language with operators on its objects (X + 1 is X.add(1)): Python's; an object states its operators one way,
    here or by the row's own "operators" (`object_operators`), which every language with operators renders. Kept in the
    record, and in it only where stated.
    A method with "property" is the reference's property (Covariance.rank): Python's too, a method without arguments elsewhere."""
    stands = row.get("stands_for")
    if stands is not None:
        formed = (isinstance(stands, dict) and not set(stands) - {"array", "with", "all_languages"}
                  and isinstance(stands.get("with") or {}, dict) and stands.get("all_languages", True) is True)
        array = stands.get("array") if formed else None
        whole = array in always and array not in kind["values"]
        everywhere = formed and "all_languages" in stands
        # (lane w1311: what goes with it that is an array of the object's own, always held and no value)
        beside = [v for v in ((stands.get("with") or {}) if formed else {}).values() if isinstance(v, dict)]
        astray = [v for v in beside if set(v) != {"held"} or v["held"] not in always or v["held"] in kind["values"]]
        if not formed or astray or not (array in kind["arrays"] or whole) or (everywhere and not whole):
            gen.problem(at, "stands_for is {\"array\": a held array, \"with\"?: {an argument: a value, or {\"held\": an array "
                            "that is always held}}, \"all_languages\"?: true (then of an array its fit makes or its "
                            "constructor always takes)}")
        else:
            record["stands_for"] = {"array": array, "with": dict(stands.get("with") or {}), "all_languages": everywhere}
    taken = set()
    for m in kind["methods"]:
        wrong = [n for n in m.get("operators") or [] if n not in OBJECT_OPERATORS or n in taken]
        if wrong or (m.get("operators") and len(m["own"]) > 1):
            gen.problem(at, "method %s: operators %s, each of a method with at most one argument and named once"
                        % (m["name"], wrong or m["operators"]))
        taken |= set(m.get("operators") or [])
    if taken and row.get("operators"):
        gen.problem(at, "operators are stated one way: by the row's table, or method by method")


def object_takes_frozen(gen, takes, fit, record, at):
    """lane w805 (scipy.stats.make_distribution(stats.gamma)): a row's "takes_frozen", {text, shapes, needs}, checked. Its fit
    takes a distribution by name, in `text`, and the shape parameters in the arrays `shapes`, in order; a frozen form
    (FILE_KEYS' "frozen") of a module beside this one that has a function `needs` may be given in the name's place: the
    name, what it holds beside loc, scale and device as the shapes, and those under their own names. An object of the kind
    the row makes is answered as it is. Every language reads plan.py `frozen_laws`."""
    arrays = {a["name"] for a in (fit or {}).get("arrays") or []}
    texts = {p["name"] for p in (fit or {}).get("params") or [] if p.get("value") == "str"}
    if not isinstance(takes, dict) or set(takes) != {"text", "shapes", "needs"} or takes["text"] not in texts \
            or not isinstance(takes["shapes"], list) or set(takes["shapes"]) - arrays or not isinstance(takes["needs"], str):
        gen.problem(at, "takes_frozen is {\"text\": a text of its fit, \"shapes\": arrays of its fit, \"needs\": a function's name}")
        return
    record["takes_frozen"] = {"text": takes["text"], "shapes": list(takes["shapes"]), "needs": takes["needs"]}


def object_operators(gen, by_name, row, kind, at):
    """lane w813: an object's "operators" and "operand" (`attach_objects`), checked: every method they name is one of the
    object's that answers an object of its class, a `value` or `reflected` one takes one argument, an `object` one the
    operand's. (operators, operand, spellings): lane w1232a, OBJECT_SPELLINGS: "[]" is a method of one value that answers no
    object, "==" one whose one output is a bool, "()" one that answers the class beside an object's `__call__`; a "/" of two
    objects may answer none, and is then a spelling too, {"/": {"object": method}}, its other forms staying operators."""
    operators, operand, spellings = {}, dict(row.get("operand") or {}), {}
    methods = {m["name"]: m for m in kind["methods"]}
    for symbol, forms in (row.get("operators") or {}).items():
        only = {OBJECT_SPELLINGS[symbol]} if symbol in OBJECT_SPELLINGS else OBJECT_OPERATOR_KEYS
        if symbol not in ("*", "+", "-", "/", *OBJECT_PYTHON_OPERATORS, *OBJECT_SPELLINGS) or not isinstance(forms, dict) \
                or not forms or not set(forms) <= only:
            gen.problem(at, "operators is {\"*\" | \"+\" | \"-\" | \"/\" | \"@\" | \"**\": {object, value, reflected, alone: a "
                            "method}, \"[]\": {value}, \"==\" | \"()\": {object}}")
            continue
        for form, name in forms.items():
            m = methods.get(name)
            own = (m or {}).get("own", [])
            names = [a["name"] for a in own]
            answers = {row["name"]}
            if symbol in ("[]", "==") or symbol == "@" and form != "object":  # (A @ x is an array)
                answers = {None}
            elif symbol == "/" and form == "object":
                answers = {row["name"], None}
            wrong = m is None or m["answers"] not in answers or m["in_place"] or bool(m.get("property"))
            if form == "object":
                # (what the other object lends, and nothing that the operator could not give)
                wrong = wrong or not operand or not set(operand.values()) <= set(names) or any(
                    a["required"] and a["name"] not in operand.values() for a in own)
            elif form in ("value", "reflected"):
                wrong = wrong or len(own) != 1
            else:
                wrong = wrong or bool(own)
            if not wrong and symbol == "[]":
                wrong = own[0]["array"]
            if not wrong and symbol == "==":
                outputs = by_name[m["function"].rsplit(".", 1)[-1]].get("outputs") or []
                wrong = len(outputs) != 1 or outputs[0].get("text") != "bool"
            if not wrong and symbol == "()":
                wrong = "__call__" not in methods
            if wrong:
                gen.problem(at, "operator %s: %s is no method for its %r form" % (symbol, name, form))
                continue
            spelled = symbol in OBJECT_SPELLINGS or symbol == "/" and m["answers"] is None
            (spellings if spelled else operators).setdefault(symbol, {})[form] = name
    if set(operand) - set(kind["arrays"] + kind["values"]):
        gen.problem(at, "operand names what the object does not hold: %s" % sorted(operand))
    return operators, operand, spellings


def object_statics(gen, by_name, row, kind, at):
    """An object's "statics" (`attach_objects`), checked."""
    made = []
    for s in row.get("statics") or []:
        if not isinstance(s, dict) or not gen._keys(s, OBJECT_STATIC_KEYS, at + " static"):
            continue
        if set(s) == {"name"} and isinstance(s["name"], str):  # (construct_fast: the class's own constructor)
            made.append({"name": s["name"], "function": None, "source": None})
            continue
        f = by_name.get(s.get("function"))
        source = s.get("source")
        if f is None or not isinstance(s.get("name"), str):
            gen.problem(at, "static %s calls %s, which is no function of the module" % (s.get("name"), s.get("function")))
            continue
        if source is not None and (not isinstance(source, dict) or set(source) != {"name", "holds"} or any(
                n not in f["signature"] for n in source["holds"])):
            gen.problem(at, "static %s: source is {name, holds: arguments of its function}" % s["name"])
            continue
        made.append({"name": s["name"], "function": f["_path"], "source": source})
        if s.get("wraps") is not None:
            made[-1]["wraps"] = s["wraps"]
    return made


def required_names(f):
    """The arguments a function cannot be called without."""
    return [a["name"] for a in f.get("arrays") or [] if not a.get("optional")] + \
        [p["name"] for p in f.get("params") or [] if p.get("required")]


def object_kind(gen, by_name, row, available, at):
    """What an object with methods holds, from the functions they call (`attach_objects`): its arrays and values, the
    methods' records and the function of `__call__`."""
    arrays, values, methods, call = [], [], [], None
    for m in row["methods"]:
        if not isinstance(m, dict) or not gen._keys(m, OBJECT_METHOD_KEYS, at + " method"):
            return None
        f = by_name.get(m.get("function"))
        if f is None or not isinstance(m.get("signature"), list):
            gen.problem(at, "method %s calls %s, which is no function of the module" % (m.get("name"), m.get("function")))
            return None
        takes = [s for s in f["signature"] if s != "*"]
        own = {n: (m.get("names") or {}).get(n, n) for n in m["signature"]}
        wrong = [n for n, target in own.items() if target not in takes]
        if wrong or set(m.get("names") or {}) - set(own):
            gen.problem(at, "method %s: %s takes no %s" % (m["name"], f["name"], wrong or m.get("names")))
            return None
        is_array = {a["name"] for a in f["arrays"]}
        needs = list(m.get("needs") or [])
        if set(needs) - set(own.values()):
            gen.problem(at, "method %s: needs names arguments of its own: %s" % (m["name"], needs))
        always = set(required_names(f)) | set(needs)
        apart = list(m.get("apart") or [])
        if set(apart) - {n for n, target in own.items() if n == target and n in available} or set(apart) & always:
            gen.problem(at, "method %s: apart names optional arguments of its own that the object holds too: %s" % (m["name"], apart))
        # (an own argument that is always given is no held one's stand-in: UnivariateSpline's x at a call is not its data's)
        held = [n for n in takes if n in available and (
            n not in own.values() or own.get(n) == n and n not in always and n not in apart)]
        missing = [n for n in required_names(f) if n not in own.values() and n not in held]
        if missing:
            gen.problem(at, "method %s: %s requires %s" % (m["name"], f["name"], missing))
            return None
        for n in held:
            into = arrays if n in is_array else values
            if n in (values if n in is_array else arrays):
                gen.problem(at, "%s is an array of one method's function and a value of another's" % n)
            if n not in into:
                into.append(n)
        if m.get("varargs") and (list(own)[:1] != [m["varargs"]] or not any(
                a["name"] == own[m["varargs"]] and a.get("or_array") for a in f["arrays"])
                or any(t in is_array for t in list(own.values())[1:])):
            gen.problem(at, "varargs names the method's first argument, an or_array list, and its only array")
        methods.append({"name": m["name"], "function": f["_path"], "varargs": bool(m.get("varargs")),
                        "own": [{"name": n, "argument": target, "array": target in is_array,
                                 "required": target in always, "held": target in held} for n, target in own.items()],
                        "held": held, "answers": m.get("answers"), "sets": m.get("sets") or [],
                        "drops": list(m.get("drops") or []), "in_place": bool(m.get("in_place")),
                        "returns": m.get("returns")})
        if m.get("returns") is not None and not (m.get("in_place") and isinstance(m["returns"], str)):
            gen.problem(at, "method %s: returns is an in_place method's: \"self\" or a held name" % m["name"])
        if m.get("operators"):
            methods[-1]["operators"] = list(m["operators"])
        if m.get("wraps") is not None:
            methods[-1]["wraps"] = m["wraps"]
        if m.get("python_beside") is not None:
            methods[-1]["python_beside"] = m["python_beside"]
        if m.get("remembers") is not None:
            methods[-1]["remembers"] = m["remembers"]
        if m.get("python_args") is not None:
            star = next((a for a in methods[-1]["own"] if a["name"] == m["python_args"]), None)
            behind = methods[-1]["own"][methods[-1]["own"].index(star) + 1:] if star else []
            if star is None or not star["array"] or star["required"] or star["held"] or m.get("varargs") or any(
                    a["required"] for a in behind):
                gen.problem(at, "method %s: python_args names an optional array of its own that it does not hold, and no "
                                "argument after it is required" % m["name"])
            else:
                methods[-1]["python_args"] = m["python_args"]
        if m.get("python_names") is not None:
            if not (m.get("varargs") and isinstance(m["python_names"], str) and m["python_names"].isalpha() and len(own) == 1):
                gen.problem(at, "method %s: python_names is the letters that the names of varargs begin with, its only argument"
                            % m["name"])
            else:
                methods[-1]["python_names"] = m["python_names"]
        if m.get("python_symbols") is not None:
            first = next(iter(methods[-1]["own"]), None)
            if m["python_symbols"] not in ("answers", "takes") or not m.get("in_place") or first is None or first["array"] \
                    or not first["required"] or (m["python_symbols"] == "takes" and len(own) != 1):
                gen.problem(at, "method %s: python_symbols is \"answers\" or \"takes\", of an in_place method whose first argument "
                                "is a required text (or list of texts, its only one)" % m["name"])
            else:
                methods[-1]["python_symbols"] = m["python_symbols"]
        if m.get("property"):
            # (lane w1188: it may answer an object, LinearOperator.H, but changes none)
            if own or m.get("in_place") or m["name"] == "__call__":
                gen.problem(at, "method %s: a property takes no argument and changes no object" % m["name"])
            methods[-1]["property"] = True
        if m["name"] == "__call__":
            call = f["name"]
    if call is None:  # (lane w804: an object that is not called, a solver with step(): its first method's function)
        if not methods:
            gen.problem(at, "an object has a method")
            return None
        call = by_name[row["methods"][0]["function"]]["name"]
    for m in methods:
        free = {a["argument"] for a in m["own"] if not (a["array"] or a["required"] or a["held"])}
        kept = m.get("remembers")
        if kept is not None:
            outputs = by_name[m["function"].rsplit(".", 1)[-1]].get("outputs") or []
            optional = {a["argument"] for other in methods for a in other["own"] if not (a["required"] or a["held"])}
            if not isinstance(kept, dict) or not kept or m["answers"] or not set(kept) <= optional or len(outputs) < 2 \
                    or not set(kept.values()) <= {o.get("name") for o in outputs}:
                gen.problem(at, "method %s: remembers is {an optional argument of a method: an output of this one's function}, of "
                                "a method that answers several outputs and no object" % m["name"])
                del m["remembers"]
        if not m["answers"] and any(isinstance(r, dict) and r.get("when") for r in m["sets"]):
            gen.problem(at, "method %s: a rule on its own argument has no \"when\"" % m["name"])
        m["sets"] = _object_rules(gen, m["sets"], set(values) if m["answers"] else free, at)
    needed = {n for m in methods for n in required_names(by_name[m["function"].rsplit(".", 1)[-1]])}
    return {"arrays": arrays, "values": values, "methods": methods, "call": call,
            "may_lack": [n for n in arrays if n not in needed]}


def frozen_problems(gen, doc, where):
    """lane w656 (T9): the held names of a file's "frozen" object (FILE_KEYS' note), or None when the file has none.
    Refused (problems): an unknown key, no doc, holds not a nonempty list of distinct names, a module at the top level,
    or a function whose signature is not (lane w705b) the method's own required arrays, then the held names in their
    order with the method's own optional arguments after the last positional one (rvs' size, stats' moments), any of
    them none: so every method of the frozen object is that function called with its own first arguments, the held ones
    as they were given, and its own optional ones by name."""
    fz = doc.get("frozen")
    if fz is None:
        return None
    if not isinstance(fz, dict) or not gen._keys(fz, FROZEN_KEYS, where + " frozen"):
        gen.problem(where, "frozen is an object {\"holds\", \"doc\", \"note\"}")
        return None
    holds = fz.get("holds")
    if (not isinstance(holds, list) or not holds or not all(isinstance(h, str) and h != "*" for h in holds)
            or len(set(holds)) != len(holds)):
        gen.problem(where, "frozen.holds is a nonempty list of distinct argument names")
        return None
    if not isinstance(fz.get("doc"), str) or not fz["doc"]:
        gen.problem(where, "frozen.doc is the frozen object's doc line")
    if not doc.get("module"):
        gen.problem(where, "a top-level module has no frozen form (frozen names the module itself as the class)")
    for f in doc["functions"]:
        if not isinstance(f, dict) or not isinstance(f.get("signature"), list):
            continue  # check_function reports it
        sig = [s for s in f["signature"] if s != "*"]
        if [s for s in sig if s in holds] != holds:
            gen.problem(where, "function %s: frozen holds %s, but its signature is %s" % (f.get("name"), holds, sig))
            continue
        needed = {s.get("name") for kind in ("arrays", "params") for s in f.get(kind) or [] if isinstance(s, dict)
                  and (s.get("required") or (kind == "arrays" and not s.get("optional")))}
        late = [s for s in sig[sig.index(holds[0]):] if s in needed and s not in holds]
        if late:
            gen.problem(where, "function %s: its required argument %s stands after the held %s" % (
                f.get("name"), late[0], holds[0]))
        positional = f["signature"][:f["signature"].index("*")] if "*" in f["signature"] else sig
        last = max([positional.index(h) for h in holds if h in positional] or [0])
        between = [s for s in positional[positional.index(holds[0]):last] if s not in holds] \
            if holds[0] in positional else []
        if between:
            gen.problem(where, "function %s: its own argument %s stands between held ones" % (f.get("name"), between[0]))
    return holds


def as_estimator(f):
    """The estimator-shaped view of a function the estimator grammar's checks read: its params, its cond list, its
    name (the refusal texts' {estimator})."""
    return {"name": f.get("name"), "params": f.get("params", []), "_conds": f.setdefault("_conds", []),
            "_file": f.get("_file"), "words": 0}


def check_function(gen, f):
    """Every rule of one function; True when it may be emitted (problems are collected either way)."""
    where = "functions/%s %s" % (f.get("_file"), f.get("_path"))
    if "_device_values" not in f:
        # lane w1277: a param's "device_value" (`check_device_values`) is the function's word about its request and no
        # word of the estimator grammar: taken out of the params here, once, before that grammar's checks read them
        f["_device_values"] = [dict(p.pop("device_value"), param=p.get("name")) if isinstance(p["device_value"], dict)
                               else {"param": p.get("name"), "_form": p.pop("device_value")}
                               for p in f.get("params") or [] if isinstance(p, dict) and "device_value" in p]
    if not gen._keys(f, FUNCTION_KEYS, where):
        return False
    gen.check_unknown_text(f, where)  # lane core9: the function's own unknown-keyword words
    gen.check_catalog_words(f, where)
    for key in FUNCTION_REQUIRED:
        if key not in f:
            gen.problem(where, "no %r" % key)
            return False
    if not isinstance(f["name"], str) or not FUNCTION_NAME_RE.match(f["name"]):
        gen.problem(where, "name is the public name (an identifier, or \"Class.method\" for a class's static method)")
        return False
    if "runs" in f and (not isinstance(f["runs"], list) or not f["runs"]
                        or not all(isinstance(c, str) and c in _ESTIMATORS for c in f["runs"])):
        # lane w520-s5a: the classes the entry makes by name (gen_verify_table's REACH LINES read them)
        gen.problem(where, "runs is a nonempty list of schema estimators the function's entry makes by name")
    if "command" in f and (not isinstance(f["command"], str) or not COMMAND_RE.match(f["command"])):
        gen.problem(where, "command is the command line (\"python -m mojolearn <subcommand ...> [--flag]\")")
    if not isinstance(f["doc"], str) or not f["doc"]:
        gen.problem(where, "a doc line is required")
    for key, allowed in (("devices", gen.DEVICE_BITS), ("modes", gen.MODE_BITS)):
        v = f[key]
        if not isinstance(v, list) or not v or not set(v) <= set(allowed) or len(set(v)) != len(v):
            gen.problem(where, "%s is a nonempty list of %s" % (key, " / ".join(allowed)))
    if not isinstance(f["params"], list) or not isinstance(f["arrays"], list) or not isinstance(f["outputs"], list):
        gen.problem(where, "params, arrays and outputs are lists")
        return False
    e = as_estimator(f)
    if "python_dict_data" in f:
        # lane thin5-core (D3): the core loops the dict's keys (FunctionLayout.per_key): the array a plain one of the
        # function, the names param (if any) one of its params
        dd = f["python_dict_data"]
        array_names = [a.get("name") for a in f["arrays"] if isinstance(a, dict)]
        param_names = [p.get("name") for p in f["params"] if isinstance(p, dict)]
        if (not isinstance(dd, dict) or not set(dd) <= {"array", "names"} or dd.get("array") not in array_names
                or (dd.get("names") is not None and dd["names"] not in param_names)):
            gen.problem(where, "python_dict_data is {\"array\": <an array of the function>, \"names\": <a param of it>}")
        elif any(isinstance(a, dict) and a.get("name") == dd["array"] and a.get("list") for a in f["arrays"]):
            gen.problem(where, "python_dict_data's array is a plain array (the core sends each key's array as it)")
    for key in ("c_pending", "mismatch_text"):
        if key in f:
            gen.check_text(f[key], "%s %s" % (where, key), e, SURFACE_PLACEHOLDERS if key == "mismatch_text" else ())
    if "note" in f and not isinstance(f["note"], str):
        gen.problem(where, "note is text")
    if "result_object" in f and not isinstance(f["result_object"], bool):
        gen.problem(where, "result_object is true / false (a Python result object: every visible output kept in the "
                           "RESULT)")
    if "result_class" in f:
        check_result_class(gen, f, f["result_class"], where + " result_class")
    if "python_required" in f:
        # lack-b W3: the names (params or arrays of the function) Python's signature requires where the C form gives a
        # default; the template takes them with no default and passes the value as given (manifest only)
        known = [p.get("name") for p in f["params"] if isinstance(p, dict)] + \
                [a.get("name") for a in f["arrays"] if isinstance(a, dict)]
        pr = f["python_required"]
        # (an EMPTY list is a function's own statement that it requires none, over its file's shared list:
        # integrate.ode_dense_output has no `fun`, which integrate_solvers.json's shared block requires)
        if not isinstance(pr, list) or not all(x in known for x in pr) or len(set(pr)) != len(pr):
            gen.problem(where, "python_required lists params or arrays of the function, each once")
    # lane parity-wiring (wave 3)
    pnames = {p.get("name"): p for p in f["params"] if isinstance(p, dict)}
    if "python_kwargs_to" in f:
        kt = f["python_kwargs_to"]
        if (not isinstance(kt, dict) or set(kt) != {"param", "class"} or not isinstance(kt.get("class"), str)
                or not (pnames.get(kt.get("param")) or {}).get("c_only")
                or (pnames.get(kt.get("param")) or {}).get("type") != "estimator"):
            gen.problem(where, "python_kwargs_to is {\"param\": a c_only estimator param, \"class\": its class}")
    if "returns_param" in f:
        rp = pnames.get(f["returns_param"]) or {}
        if rp.get("type") not in ("estimator", "estimator_list") or any(
                isinstance(o, dict) and not o.get("hidden") for o in f["outputs"]):
            gen.problem(where, "returns_param names an estimator param, on a function with no visible output")
    if "python_carry" in f:
        pc = f["python_carry"]
        held = {a.get("name"): a for a in f["arrays"] if isinstance(a, dict)}
        shown = {o.get("name") for o in f["outputs"] if isinstance(o, dict) and o.get("entry_omits") is True}
        if (not isinstance(pc, dict) or set(pc) - {"imaged_first"} != {"param", "vector", "image", "images", "outputs"}
                or pc["param"] not in held or held.get(pc["images"], {}).get("adapter_filled") != pc["param"]
                or {pc["vector"], pc["image"]} != {0, 1} or not set(pc["outputs"]) <= shown
                or not any(isinstance(p, dict) and p.get("name") == "return_vectors" for p in f["params"])):
            gen.problem(where, "python_carry is {\"param\": an array, \"vector\", \"image\": 0 and 1, \"images\": the array "
                               "adapter_filled from it, \"outputs\": two entry_omits outputs, \"imaged_first\"?: true}, on a "
                               "function with return_vectors")
    if "python_grows" in f:
        pg = f["python_grows"]
        held = {a.get("name"): a for a in f["arrays"] if isinstance(a, dict)}
        if (not isinstance(pg, dict) or set(pg) - {"beside"} != {"rows", "added", "method"} or "result_class" not in f
                or not {pg["rows"], pg["added"], *pg.get("beside", ())} <= set(held) or not pg["method"].isidentifier()
                or held[pg["added"]].get("adapter_filled") != "incremental"
                or not any(isinstance(o, dict) and o.get("name") == pg["rows"] and o.get("entry_omits") is True
                           for o in f["outputs"])):
            gen.problem(where, "python_grows is {\"rows\": an array also answered as an entry_omits output, \"added\": the "
                               "array adapter_filled from incremental, \"method\": a name, \"beside\"?: [arrays]}, on a "
                               "function with a result_class")
    if "python_second" in f:
        ps = f["python_second"]
        if (not isinstance(ps, dict) or set(ps) != {"output", "fields", "whole"} or "result_class" not in f
                or not isinstance(ps["fields"], list) or not set(ps["whole"]) <= set(ps["fields"])
                or not any(isinstance(o, dict) and o.get("name") == ps["output"] and o.get("entry_omits") is True
                           for o in f["outputs"])):
            gen.problem(where, "python_second is {\"output\": <an entry_omits output>, \"fields\": [..], \"whole\": [some of "
                               "them]}, on a function with a result_class")
    if "python_in_place" in f:
        ip = f["python_in_place"]
        shown = [o for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
        if (not isinstance(ip, dict) or not isinstance(ip.get("transposed"), str) or set(ip) - {"transposed", "reorders"}
                or ip.get("reorders", True) is not True or not f["arrays"] or len(shown) != 1):
            gen.problem(where, "python_in_place is {\"transposed\": a function's path, \"reorders\"?: true}, on a function "
                               "of one output that takes an array")
    if "python_frame" in f:
        pf = f["python_frame"]
        if (not isinstance(pf, dict) or set(pf) != {"columns", "dtypes", "words"} or not isinstance(pf["words"], list)
                or any(n not in pnames for n in [pf["columns"], pf["dtypes"]] + pf["words"])):
            gen.problem(where, "python_frame is {\"columns\", \"dtypes\", \"words\": [..]}, each a param of the function")
    if "python_result" in f and f["python_result"] not in FUNCTION_PYTHON_RESULTS:
        gen.problem(where, "python_result is one of %s" % " / ".join(FUNCTION_PYTHON_RESULTS))
    if "python_class" in f:
        visible = [o for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
        if (not isinstance(f["python_class"], str) or not f["python_class"] or "python_result" in f
                or len(visible) != 1 or visible[0].get("text") != "json"):
            gen.problem(where, "python_class names an estimator class, on a function of one visible JSON output "
                               "(no python_result with it)")
    if "undefined_returns" in f:
        ur = pnames.get(f["undefined_returns"]) or {}
        if ur.get("type") != "number" or ur.get("default_number") != "nan" or len(
                [o for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]) != 1:
            gen.problem(where, "undefined_returns names a number param whose default is nan, on a function of one "
                               "visible output")
    if "python_zip" in f:
        visible = [o.get("name") for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
        pz = f["python_zip"]
        if (not isinstance(pz, list) or len(pz) < 2 or not all(x in visible for x in pz)
                or "python_result" in f):
            gen.problem(where, "python_zip lists two or more visible outputs (no python_result with it)")
    if "python_gather" in f:
        visible = [o.get("name") for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
        pg = f["python_gather"]
        if (not isinstance(pg, dict) or not {"form", "outputs"} <= set(pg) <= {"form", "outputs", "also", "always"}
                or pg.get("always", True) is not True
                or pg["form"] not in ("dict", "namespace") or not isinstance(pg["outputs"], list)
                # (a dict of one output has its own meaning, the key a reader asks for: POT's log of emd2_1d is {"G": plan})
                or not isinstance(pg.get("also", []), list) or len(pg["outputs"]) < (1 if pg["form"] == "dict" else 2)
                or not all(x in visible for x in pg["outputs"] + pg.get("also", []))
                or any(x in pg["outputs"] for x in pg.get("also", [])) or f.get("result_object")
                or any(k in f for k in ("python_result", "python_bunch", "python_zip", "python_class", "python_kept",
                                        "result_class"))):
            gen.problem(where, "python_gather is {\"form\": \"dict\" or \"namespace\", \"outputs\": [visible outputs, one or "
                               "more for a dict, two or more for a namespace], \"also\": [other visible outputs], "
                               "\"always\": true} (no other Python result form with it)")
    if "python_masked" in f:
        visible = {o.get("name"): o.get("shape") for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")}
        pm = f["python_masked"]
        if (not isinstance(pm, dict) or not pm or not all(k in visible and v in visible and k != v for k, v in pm.items())
                or len(set(pm.values())) != len(pm) or set(pm) & set(pm.values())
                or any(visible[k] != visible[v] for k, v in pm.items())):
            gen.problem(where, "python_masked is {a visible output: the visible output of its shape that is its mask}")
    if "python_kept" in f:
        # lane owed-py: the kept RESULT's tuple (lu_factor's pair)
        visible = [o.get("name") for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
        pk = f["python_kept"]
        if (not isinstance(pk, dict) or set(pk) != {"name", "tuple"} or not isinstance(pk["name"], str)
                or not pk["name"].isidentifier() or not isinstance(pk["tuple"], list) or not pk["tuple"]
                or not all(x in visible for x in pk["tuple"]) or f.get("entry_result") is not True
                or any(k in f for k in ("python_result", "python_bunch", "python_zip", "python_class"))):
            gen.problem(where, "python_kept is {\"name\": <class>, \"tuple\": [visible outputs]}, on an entry_result "
                               "function (no other Python result form with it)")
    if "python_unpack" in f:
        # lane owed-py: a plain tuple given as a value param is its items as these arrays (lu_solve's lu_and_piv)
        pu = f["python_unpack"]
        arrays = [a.get("name") for a in f["arrays"] if isinstance(a, dict)]
        params = [p.get("name") for p in f["params"] if isinstance(p, dict)]
        if (not isinstance(pu, dict) or set(pu) != {"param", "arrays"} or pu.get("param") not in params
                or not isinstance(pu["arrays"], list) or len(pu["arrays"]) < 2
                or not all(x in arrays for x in pu["arrays"])):
            gen.problem(where, "python_unpack is {\"param\": <a param>, \"arrays\": [two or more arrays]}")
    if "python_holds" in f and (f["python_holds"] is not True or "result_class" not in f or f.get("entry_result") is not True):
        gen.problem(where, "python_holds is true, on an entry_result function with a result_class")
    if "python_held" in f:
        held = f["python_held"]
        params = [p.get("name") for p in f["params"] if isinstance(p, dict)]
        if not isinstance(held, dict) or set(held) != {"param"} or held["param"] not in params:
            gen.problem(where, "python_held is {\"param\": <a param>}")
    if "python_given" in f:
        # lane w813: SciPy's value objects as the C params (FUNCTION_KEYS' note)
        names = {x.get("name") for x in list(f["arrays"]) + list(f["params"]) if isinstance(x, dict)}
        for argument, how in (f["python_given"].items() if isinstance(f["python_given"], dict) else [("", None)]):
            if argument not in names or not isinstance(how, dict) or len(how) != 1 or not set(how) <= {
                    "state", "array", "text"} or not set(how.values()) <= names:
                gen.problem(where, "python_given is {<argument>: {\"state\": <param>}, {\"array\": <array>} or "
                                   "{\"text\": <param>}}, of this function's names")
    if "python_pair" in f:
        # lack-b2 W7 (lane wire-gen2): {python name: [lower, upper]}, two arrays of the function each
        arrays = [a.get("name") for a in f["arrays"] if isinstance(a, dict)]
        pp = f["python_pair"]
        if not isinstance(pp, dict) or not pp or not all(
                isinstance(v, list) and len(v) == 2 and all(x in arrays for x in v) for v in pp.values()):
            gen.problem(where, "python_pair is {<Python argument>: [<lower array>, <upper array>]} (arrays of the "
                               "function)")
    # (parity-classic W8, lane parity: a param may be a tuple's item too: optimize.minimize's args_2)
    for a in (f["arrays"] if isinstance(f.get("arrays"), list) else []) + (
            f["params"] if isinstance(f.get("params"), list) else []):
        if isinstance(a, dict) and "python_tuple" in a:
            pt = a["python_tuple"]
            # (lane w746) "alone": true: a value that is not a tuple is item 0 by itself (scipy.linalg's c_or_cr, a first
            # column c or the pair (c, r)); "each" (lane w819): it is every item (count_neighbors' weights: one array for
            # both trees); without it the value is always read as the tuple
            if not isinstance(pt, dict) or not {"param", "item"} <= set(pt) <= {"param", "item", "alone"} \
                    or not isinstance(pt.get("param"), str) or not isinstance(pt.get("item"), int) or pt["item"] < 0 \
                    or not (pt.get("alone", True) is True or pt["alone"] == "each"):
                gen.problem(where + " " + str(a.get("name")), "python_tuple is {\"param\": <the Python tuple argument>, "
                                                               "\"item\": <its index>} (p1b2 W-TUPLE), with \"alone\": "
                                                               "true where a value that is no tuple is item 0, \"each\" "
                                                               "where it is every item")
    # lane old-python-core r2 F2: an ARRAY LIST Python takes as a list of shards of arrays
    for a in (f["arrays"] if isinstance(f.get("arrays"), list) else []):
        if isinstance(a, dict) and "python_shards" in a:
            ps = a["python_shards"]
            counts = next((p for p in (f["params"] if isinstance(f.get("params"), list) else [])
                           if isinstance(p, dict) and isinstance(ps, dict) and p.get("name") == ps.get("counts")), None)
            # (audit w1000a: "none_block", true: a None among a shard's arrays is an array of shape (0, 0), scipy.sparse's
            # empty block in block_array and bmat)
            if not isinstance(ps, dict) or set(ps) - {"none_block"} != {"counts", "shards_text", "tensors_text"} \
                    or ps.get("none_block", True) is not True or not isinstance(ps.get("shards_text"), str) or not isinstance(ps.get("tensors_text"), str) \
                    or counts is None or counts.get("type") != "int_list" or not counts.get("c_only") \
                    or a.get("list") is not True or a.get("named"):
                gen.problem(where + " " + str(a.get("name")), "python_shards is {\"counts\": <a c_only int_list param>, "
                            "\"shards_text\", \"tensors_text\"} on an unnamed ARRAY LIST")
    if "entry_result" in f and f["entry_result"] is not True:
        # audit-p3-f3b SN2 (W2-GEN, ONE spelling: F3a's {"address": k} form is converted): the entry mints the RESULT
        gen.problem(where, "entry_result takes true (the entry mints the RESULT and returns its handle as the result "
                           "word; every visible output \"entry\": true)")
    if "process_state" in f and f["process_state"] is not True:
        # lane fnfix: one spelling; a pure function says nothing
        gen.problem(where, "process_state takes true (the function reads or writes process state: two equal calls may "
                           "answer differently; a pure function leaves the key out)")
    if "unseeded" in f:
        # lane w1453: one spelling; a row that says nothing is read from its seeds' params (`unseeded_fixed`)
        if f["unseeded"] != "fixed":
            gen.problem(where, "unseeded takes \"fixed\" (a call that gives no seed draws from a fixed number; a row "
                               "whose unseeded call draws anew leaves the key out)")
        if "process_state" in f:
            gen.problem(where, "unseeded and process_state exclude each other")
    check_declared(gen, f, where)
    check_batched(gen, f, where)  # lane w1301
    check_composed(gen, f, where)  # lane w1473
    req = Request(gen, where, check_entry(gen, f, where))
    f["_request"] = req.facts
    check_dims(gen, f, where, req)
    for j, p in enumerate(f["params"]):
        w = "%s param %s" % (where, p.get("name") if isinstance(p, dict) else j)
        if not isinstance(p, dict):
            gen.problem(w, "a param is an object")
            continue
        gen.check_param(e, p, j, w, {"method": None, "params": f["params"], "pending": False,
                                     "pack_kinds": PARAM_PACKS.get(req.layout, ())})
        if p.get("stage") not in FUNCTION_STAGES:
            gen.problem(w, "a function param's stage is %s (spec 4.2: before the arrays, after their shapes, after "
                           "their contents)" % " / ".join(FUNCTION_STAGES))
        if p.get("type") == "hook":
            gen.problem(w, "a function param has no hook (its entry reads the value)")
        if any(isinstance(form, dict) and "fit_flag" in form for form in (p.get("forms") or [])):
            gen.problem(w, "a function param's form has no fit_flag")
        for key in ESTIMATOR_ONLY:
            if key in p:
                gen.problem(w, "%s is an estimator param's (NEW words)" % key)
        for kind, index in gen.param_packs(p):
            req.take(kind, index, "param " + str(p.get("name")))
        ints = req.facts.get("ints")
        if req.layout == "descriptor" and gen._is_int(ints):
            # lane GENFIX3 (AUDIT-W2-CORE: SchemaEstimator.int_words = the entry's ints, set by the core once per
            # plan): a union form word below "ints" is an int slot, written as the Int64 of the value (a float
            # truncated); a number form's "value" word must be a float slot (>= ints). expm_multiply's start / stop
            # / t / endpoint named the old float words 16 .. 23 after ints became 71: input A's rank and extents.
            for form in p.get("forms") or []:
                for word, what in ((form.get("words") or {}) if isinstance(form, dict) else {}).items():
                    if what == "shape" and re.match(r"^\d+$", str(word)):
                        # audit w742a: an array form's rank and extents, as an array's rank_pack and extents_pack
                        if int(word) + RANK_MAX >= ints:
                            gen.problem(w, "a \"shape\" word and the %d after it are int slots (the entry's ints are "
                                           "%d)" % (RANK_MAX, ints))
                        for j in range(RANK_MAX + 1):
                            req.take("int", int(word) + j, "param %s shape" % p.get("name"))
                if not isinstance(form, dict) or form.get("accept") != "number":
                    continue
                # run r36 (lane w836): a form with "words" writes those and nothing else, so a number whose words name no
                # "value" never reached the param's own float (gaussian_kde's bw_method=0.5 was read as 0)
                if form.get("words") and "float" in (p.get("pack") or {}) and "value" not in form["words"].values():
                    gen.problem(w, "a number form of a param packed at a float writes no \"value\" word: its number is lost "
                                   "(name the float's word, %s)" % (ints + p["pack"]["float"]))
                for word, what in (form.get("words") or {}).items():
                    if what == "value" and re.match(r"^\d+$", str(word)) and int(word) < ints:
                        gen.problem(w, "a number form's value word %s is an int slot (the entry's ints are %d): a "
                                       "float value goes to a word >= %d" % (word, ints, ints))
        if "none_flag_word" in p:
            # audit-p3-f3b SN5 / audit-p3-f2b SN1 (W2-GEN): the absent-value flag is an int slot of the request
            req.take("word" if req.layout == "words" else "int", p["none_flag_word"],
                     "param %s none_flag_word" % p.get("name"))
        if "dst_of" in p:
            # audit-p3-f3a S-DST-OF (W2-GEN): Python's out= is an ARRAY output's dst in every adapter
            target = next((o for o in f["outputs"] if isinstance(o, dict) and o.get("name") == p["dst_of"]), None)
            if target is None or target.get("kind") != "array":
                gen.problem(w, "dst_of names an array output of %s (the caller's array is that output's dst)" % f["name"])
        if "json_text" in p:
            # misc-b W4 (lane wire-gen): an "ignored" text param the adapter json-encodes from the language's dict /
            # list / bool ONCE at the call (the core reads the JSON text: check's data, fit_params, recipe's parameters)
            if p["json_text"] is not True or p.get("type") != "ignored":
                gen.problem(w, "json_text takes true, on an \"ignored\" param (the adapter lends its value's JSON text)")
            elif not any(isinstance(t, dict) and t.get("param") == name
                         for t in (f.get("texts") or []) for name in [p.get("name")]):
                gen.problem(w, "a json_text param is lent as a TEXT: give it a \"texts\" entry")
        if "lent_text" in p:
            # lane integ2 (nn2b2 W2): an integer an adapter also lends as its decimal text (a seed >= 2**63 that no
            # int64 word holds: residual_dropout's seed); the number pack stays for the ordinary values
            if p["lent_text"] is not True or p.get("type") != "number" or not any(
                    isinstance(t, dict) and t.get("param") == p.get("name") for t in (f.get("texts") or [])):
                gen.problem(w, "lent_text takes true, on a number param with a \"texts\" entry (its decimal text)")
        if "adapter_filled" in p and not (isinstance(p["adapter_filled"], str) and p["adapter_filled"] in (
                f.get("signature") or [])):
            # lane integ2 (misc-b2 W-DIGEST): a C-only param an adapter fills from the named public argument
            gen.problem(w, "adapter_filled names the public signature argument the adapter fills it from")
        if "adapter_language" in p and (p["adapter_language"] is not True or p.get("required") or p.get("default") is not None
                                        or p.get("value") != "str|None"):
            gen.problem(w, "adapter_language takes true, on an optional param of the value \"str|None\" whose default is null")
    check_fixed(gen, f, where, req)
    check_dim_params(gen, f, where, req)
    check_texts_lent(gen, f, where, req)
    check_aux_counts(gen, f, where, req)
    names = [a.get("name") for a in f["arrays"] if isinstance(a, dict)]
    for k, a in enumerate(f["arrays"]):
        check_array(gen, f, a, "%s array %s" % (where, a.get("name") if isinstance(a, dict) else k), req)
    outs = [o.get("name") for o in f["outputs"] if isinstance(o, dict)]
    for k, o in enumerate(f["outputs"]):
        check_output(gen, f, o, "%s output %s" % (where, o.get("name") if isinstance(o, dict) else k), req, outs)
        # lane parity-wiring: the container forms (plan.container_of)
        if isinstance(o, dict):
            w = "%s output %s" % (where, o.get("name"))
            if "container" in o and o["container"] not in ("tuple", "list", "dict"):
                gen.problem(w, "container is tuple / list / dict")
            if "item_types" in o and (not isinstance(o["item_types"], list) or not o["item_types"]
                                      or not all(t in ("int", "float", "bool", "str") for t in o["item_types"])):
                gen.problem(w, "item_types is a nonempty list of int / float / bool / str")
            if "container_rows" in o and o["container_rows"] is not True:
                gen.problem(w, "container_rows takes true")
            # lane thin6-core (item 1): the core answers a tuple / list output's items in the output's own dtype
            # (`_contain_outputs`), so the stated item types must be that dtype's class; a dict output is refused (no
            # core form: its keys are another read's values)
            if o.get("container") == "dict" and "split_by" not in o:
                gen.problem(w, "a function output's container is tuple or list (the core answers it nested)")
            for t in o.get("item_types") or () if o.get("container") in OUTPUT_CONTAINER_FORMS else ():
                if t != ITEM_CLASS_OF_DTYPE.get(o.get("dtype")):
                    gen.problem(w, "item type %r is not the class of the output's dtype %s (the core answers the "
                                   "items in that dtype)" % (t, o.get("dtype")))
            if "split_by" in o and (o["split_by"] not in outs or o["split_by"] == o.get("name")):
                gen.problem(w, "split_by names another output of the function (its lengths)")
            if "split_minus" in o and (not gen._is_int(o["split_minus"]) or "split_by" not in o):
                gen.problem(w, "split_minus is an int, with split_by")
            # lane wiring-core (manifest only)
            if "split_ends" in o and (o["split_ends"] not in (True, "offsets") or "split_by" not in o
                                      or "split_minus" in o):
                gen.problem(w, "split_ends takes true (each item's end) or \"offsets\" (a leading 0, then each "
                               "item's end: CSR offsets), with split_by and no split_minus")
            if "python_nested" in o and (o["python_nested"] != "tuple" or "split_by" not in o):
                gen.problem(w, "python_nested takes \"tuple\" (Python's tuple of tuples of ints), with split_by")
            if "state_family" in o and (o["state_family"] not in outs or o["state_family"] == o.get("name")
                                        or o.get("dtype") != "I64"):
                gen.problem(w, "state_family names another output (the families) of an I64 output of handles")
            # lane old-python-core r2 F12 (manifest only, layout): a subkey that is an int k >= 0 places the output at
            # position k of a TUPLE under key (ranking_report's roc_curve / precision_recall_curve, the old
            # bindings/metrics_exp_curve_door.mojo:540-549); the positions of one key are 0 .. m-1, each once
            # lane w816: on a function whose python_result is namespace, the names of the nested objects down to this
            # output (SciPy's BootstrapSobolResult: first_order.confidence_interval.low)
            if "python_in" in o and f.get("python_result") == "namespace":
                place = o["python_in"]
                if not isinstance(place, list) or len(place) < 2 or not all(
                        isinstance(k, str) and k.isidentifier() for k in place):
                    gen.problem(w, "python_in on a namespace is two or more names, the outermost first")
            elif "python_in" in o and (not isinstance(o["python_in"], list) or len(o["python_in"]) != 2
                                     or not (isinstance(o["python_in"][0], str) and o["python_in"][0])
                                     or not ((isinstance(o["python_in"][1], str) and o["python_in"][1])
                                             or (gen._is_int(o["python_in"][1]) and o["python_in"][1] >= 0))
                                     or f.get("python_result") != "dict"):
                gen.problem(w, "python_in is [key, subkey] (a str subkey: a nested dict; an int: a tuple position), on "
                               "a function whose python_result is dict")
            elif "python_in" in o and gen._is_int(o["python_in"][1]):
                places = [x["python_in"][1] for x in f["outputs"]
                          if isinstance(x, dict) and isinstance(x.get("python_in"), list)
                          and len(x["python_in"]) == 2 and x["python_in"][0] == o["python_in"][0]]
                if not all(gen._is_int(p) for p in places) or sorted(places) != list(range(len(places))):
                    gen.problem(w, "python_in tuple positions of %r are 0 .. m-1, each once, all ints (got %s)"
                                % (o["python_in"][0], places))
            if "python_fields" in o and (not isinstance(o["python_fields"], list) or not o["python_fields"]
                                         or not all(isinstance(x, str) and x for x in o["python_fields"])):
                gen.problem(w, "python_fields is a nonempty list of names")
            pn = o.get("python_namedtuple")
            if pn is not None and (not isinstance(pn, dict) or set(pn) != {"name", "fields"}
                                   or not isinstance(pn["name"], str) or not pn["name"].isidentifier()
                                   or not isinstance(pn["fields"], list) or not pn["fields"]
                                   or not all(isinstance(x, str) and x.isidentifier() for x in pn["fields"])):
                gen.problem(w, "python_namedtuple is {\"name\": <class>, \"fields\": [names]}")
            if ("none_when_result" in o) != ("result_word" in o) or ("none_when_result" in o and (
                    not gen._is_int(o["none_when_result"]) or o["result_word"] not in outs
                    or o["result_word"] == o.get("name"))):
                gen.problem(w, "none_when_result (an int) goes with result_word (another output: the word)")
            if "optional" in o and o["optional"] is not True:
                gen.problem(w, "optional takes true")
            if "python_hidden" in o and o["python_hidden"] is not True:
                gen.problem(w, "python_hidden takes true")  # lane owed-py
            if "digest" in o and (o.get("dtype") != "TEXT" or not isinstance(o["digest"], list) or not o["digest"]
                                  or not all(isinstance(x, str) and x in outs and x != o.get("name")
                                             for x in o["digest"])
                                  or any("digest" in x for x in f["outputs"]
                                         if isinstance(x, dict) and x.get("name") in o["digest"])):
                # lane core11 (api-fix FOR core10 2): the core's digest of other outputs, written after the call
                gen.problem(w, "digest lists other visible outputs (no digest output) on a TEXT output")
            if "one_item_itself" in o and (o["one_item_itself"] is not True or "per_item" not in o):
                gen.problem(w, "one_item_itself takes true, on a per_item output")
            if "given_param" in o and ("handle_of" not in o or o["given_param"] not in
                                       {p.get("name") for p in f["params"] if isinstance(p, dict)}):
                gen.problem(w, "given_param names a param of the function, on a handle_of output")
            if "given_param" in o and o.get("kind") == "scalar" and f.get("result_object") is not True:
                # audit adopt-rust-mojo (R17): core/function_call.mojo `_given_marks` marks a handle it finds as a RESULT
                # field; a scalar output is a field only in a result object (else it goes into `values` alone), so a
                # scalar given_param elsewhere would never be marked and every adapter would free the caller's own
                # state. Refused here, at build time (every such output today is a result object's: check_cv, get_scorer,
                # lm_corpus's two), in place of a run-time branch in the call body for a form no function has.
                gen.problem(w, "given_param on a scalar output needs the function's result_object (the mark reads a field)")
    for what, items in (("array", names), ("output", outs)):
        twice = sorted({n for n in items if items.count(n) > 1})
        if twice:
            gen.problem(where, "%s names appear twice: %s" % (what, twice))
    # W2-GEN: the entry-minted RESULT (audit-p3-f3b SN2: every visible output "entry" exactly when "entry_result"), the
    # entry's size call (audit-p3-f6b SN-SIZE), a DICT's text keys (p3-f2b S-DICT), an exact INTEGERS value (audit-p3-f2a
    # S-EXACT), a symbol chosen by a flag (p3-f3a N7)
    visible = [o for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
    # (lanes w906, w910) a function that reads an array on the device may keep an output its buffer ("pack" with an address): the
    # entry writes there in an ordinary call and answers a device field of that name when it was lent an array
    # (core/function_call.mojo `_answered_there`)
    lends = any(isinstance(a, dict) and "device_read" in a for a in f.get("arrays") or [])
    if f.get("entry_result") and not all(o.get("entry") or (lends and "pack" in o) for o in visible):
        gen.problem(where, "with entry_result every visible output is \"entry\": true (the entry mints the RESULT), or, in "
                           "a function with a device_read array, has a \"pack\" address")
    if any(o.get("entry") for o in visible) and not f.get("entry_result"):
        gen.problem(where, "an \"entry\" output is a field of the RESULT the entry mints: give \"entry_result\": true")
    check_sizes(gen, f, where, req)
    check_device_answers(gen, f, where, req)
    check_kept_output(gen, f, where, req)
    check_aux_keys(gen, f, where, req)
    check_aux_exact(gen, f, where, req)
    check_device_values(gen, f, where, req)
    check_dim_select(gen, f, where, req)
    check_signature_names(gen, f, where)
    # (lane w741: a union's "estimator" form reads one too: the function of brentq, least_squares, solve_ivp)
    takes = any(isinstance(p, dict) and (p.get("type") in ("estimator", "estimator_list") or any(
        isinstance(form, dict) and form.get("accept") == "estimator" for form in (p.get("forms") or [])))
        for p in f["params"])
    if f.get("takes_estimator", False) is not takes:
        gen.problem(where, "takes_estimator is true exactly when a param reads an estimator (spec 4.3, 3.6)")
    if "fixture" in f:
        fx = f["fixture"]
        if not isinstance(fx, str) or not re.match(r"^checks/oracle_fixtures/[A-Za-z0-9_./-]+$", fx):
            gen.problem(where, "fixture is the oracle fixture's path, checks/oracle_fixtures/<family>/<name>.oracle")
        elif not (SRC / fx).exists():
            gen.problem(where, "fixture %s does not exist (leave \"fixture\" out: the case owes one)" % fx)
    if "conformance" in f:
        check_conformance(gen, f, where)
    return req.layout is not None and "table" in req.facts


#: lane w1260: the words a parameter that seeds, names or continues a draw is named by, in any part of its name (the planner's
#: own fence reads the same four in the signature: autograd/program_calls.mojo `signature_takes_seed`)
DRAW_WORDS = ("seed", "random", "rng", "generator")
#: audit w1260a: whole names of parameters that only a function that draws has, where its seed goes by a name DRAW_WORDS does
#: not know or by none (a word alone would refuse image.resize's `resample`, a filter, and signal.wiener's `noise`, a power)
DRAW_PARAMS = ("shuffle", "bootstrap", "n_init", "jitter", "stream", "n_resamples", "n_bootstraps", "n_perms", "n_permutations",
               "n_simulations", "n_mc_samples", "reps", "data_rvs", "data_sampler", "qmc_engine")
#: audit w1260a: the words of a choice that draws (KMeans' init='random', quadratic_assignment's 'randomized')
DRAW_CHOICES = ("random", "bootstrap", "shuffle")
#: lane w1260: the param types that take an object: a state of the library, an estimator, a splitter, a scorer, a program
OBJECT_PARAM_TYPES = ("estimator", "estimator_list", "state", "cv", "scorer", "program", "param_grid", "hook")


#: lane w1453 (audit w1445, F1): the whole names a seed's or a generator's parameter has (autograd/program_derive.mojo
#: `_seed_named` reads the same seven in a call's words)
UNSEEDED_NAMES = ("random_state", "seed", "rng", "random_seed", "sampling_seed", "qrng", "generator")


def unseeded_fixed(f):
    """Whether a call of the function that gives none of its seeds draws from a fixed number (FUNCTION_UNSEEDED_FIXED):
    the row says so ("unseeded": "fixed"), or it has a seed and EVERY one has a number for its default, a "none" code
    (None becomes that number before the body runs, and the body is not told: no "none_flag_word", no "fresh_word") or
    "same_answer". Never with "process_state"."""
    if f.get("process_state"):
        return False
    if f.get("unseeded") == "fixed":
        return True
    seeds = [p for p in f.get("params", []) if isinstance(p, dict) and p.get("name") in UNSEEDED_NAMES]
    if not seeds:
        return False
    for p in seeds:
        if p.get("same_answer") is True:
            continue
        # a body that is TOLD that None was given ("none_flag_word": conformal's split functions) or asks a fresh seed
        # ("fresh_word") may draw a new one a call: such a row says "unseeded": "fixed" itself when its body was read
        if "none_flag_word" in p or "fresh_word" in p:
            return False
        # (lane w1455) a union whose None writes words of its own tells the body too: a default that is a number says nothing
        # of what an explicit None draws, and the flag speaks of both (permutation_test_score's row says it: lane w1460)
        told = any(isinstance(form, dict) and form.get("accept") == "none" for form in p.get("forms") or [])
        if told and "none" not in p:
            return False
        default = p.get("default")
        number = isinstance(default, (int, float)) and not isinstance(default, bool)
        if not (number or "none" in p):
            return False
    return True


def takes_object(p):
    """Whether a param reads an object of the library: by its type, or by one of a union's forms (brentq's f)."""
    return p.get("type") in OBJECT_PARAM_TYPES or any(
        isinstance(form, dict) and form.get("accept") in OBJECT_PARAM_TYPES for form in (p.get("forms") or []))


def drawing_choices(p):
    """The spellings of a param, its own or a union form's, that name a draw (DRAW_CHOICES)."""
    held = [p] + [form for form in (p.get("forms") or []) if isinstance(form, dict)]
    return sorted({word for x in held for word in (x.get("spellings") or {}) if any(d in word.lower() for d in DRAW_CHOICES)})


def check_declared(gen, f, where):
    """lane w1260 (audit w1251a): "repeatable" and "elementwise" (FUNCTION_KEYS). A wrong one is a wrong ANSWER (the planner
    makes two calls one, a solver runs many points in one call), so what the row itself says against it is refused here:
    process state, a parameter a draw is seeded or counted by, a choice that draws, a file's path, an object taken or
    answered, an array the call always writes. An optional
    array to write (a ufunc's out=) is no such thing: a node that is given one says so in its own words ("@inplace",
    autograd/op_declared.mojo `op_function_lifetime`) and is never stamped."""
    for word in ("repeatable", "elementwise"):
        if word in f and f[word] is not True:
            gen.problem(where, "%s takes true (a function that does not declare it leaves the key out)" % word)
    if "elementwise" in f and "repeatable" not in f:
        gen.problem(where, "elementwise needs repeatable (what is elementwise is a function of its arguments)")
    if "repeatable" not in f:
        return
    params = [p for p in f["params"] if isinstance(p, dict)]
    arrays = [a for a in f["arrays"] if isinstance(a, dict)]
    outputs = [o for o in f["outputs"] if isinstance(o, dict)]
    if "process_state" in f:
        gen.problem(where, "repeatable and process_state exclude each other")
    # (every name the caller gives: a param, an array, a name of Python's own)
    named = [str(x.get("name")) for x in params + arrays] + [n for n in f["signature"] if isinstance(n, str)]
    for name in sorted(set(named)):
        if name in gen.SEED_PARAMS or any(word in name.lower() for word in DRAW_WORDS):
            gen.problem(where, "repeatable: the function takes %s, which a draw is seeded by" % name)
        elif name in DRAW_PARAMS:
            gen.problem(where, "repeatable: the function takes %s, a setting of a draw" % name)
    for p in params:
        for word in drawing_choices(p):
            gen.problem(where, "repeatable: %s=%r draws" % (p.get("name"), word))
        if "path" in p:
            gen.problem(where, "repeatable: %s is a file, whose bytes are not in the call's words" % p.get("name"))
        if takes_object(p):
            gen.problem(where, "repeatable: %s takes an object, whose state is not in the call's words" % p.get("name"))
    for a in arrays:
        if a.get("inplace") and not a.get("optional"):
            gen.problem(where, "repeatable: every call writes the array %s in place" % a.get("name"))
    for o in outputs:
        if o.get("kind") == "state" or "state_family" in o or "handle_of" in o:
            gen.problem(where, "repeatable: the output %s is an object the caller owns: two calls make two" % o.get("name"))
    if "elementwise" in f:
        # (a map of elements takes and answers arrays of ANY shape: what a solver relies on when it gives many points a
        # leading axis; an array of a stated rank, a list of named axes, is no such thing)
        if not arrays or not outputs:
            gen.problem(where, "elementwise: the function takes no array, or answers nothing")
        for x in arrays + [o for o in outputs if not o.get("hidden")]:
            if x.get("shape") != "[...]":
                gen.problem(where, "elementwise: %s has the shape %s, not [...]" % (x.get("name"), x.get("shape")))


#: lane w1301: the keys of a function's "batched" mapping (`check_batched`)
BATCHED_KEYS = {"arrays", "outputs", "needs", "without", "unless", "ranks", "axes"}


def batched_says(f):
    """lane w1301: what a function's "batched" mapping names, as the texts the layout holds and a transform asks by
    (core/function_call.mojo FunctionLayout.batched_says): "array:<name>", "output:<name>", "needs:<name>",
    "without:<name>", "unless:<name>=<the value's JSON text>" and (lane w1341) "rank:<name>=<axes>" and "axes:any", in that
    order. Empty for "batched": true (every array, every answer)."""
    said = f.get("batched")
    if not isinstance(said, dict):
        return []
    texts = ["array:%s" % name for name in said.get("arrays") or []]
    texts += ["output:%s" % name for name in said.get("outputs") or []]
    texts += ["needs:%s" % name for name in said.get("needs") or []]
    texts += ["without:%s" % name for name in said.get("without") or []]
    for name in sorted(said.get("unless") or {}):
        texts += ["unless:%s=%s" % (name, json.dumps(value)) for value in said["unless"][name]]
    texts += ["rank:%s=%s" % (name, rank) for name, rank in sorted((said.get("ranks") or {}).items())]
    if "axes" in said:
        texts.append("axes:%s" % said["axes"])
    return texts


def check_composed(gen, f, where):
    """lane w1473: "composed" (FUNCTION_KEYS) against the sources it names. A function that says it must answer the program's words,
    which its tests state (`program_compositions.inherited`)."""
    if "composed" not in f:
        return
    try:
        program_compositions.check_mark(REPO / "src", f["composed"], f)
    except program_compositions.Refused as why:
        gen.problem(where, "composed: %s" % why)
    # (a function whose body is a stored program answers numbers)
    stored = isinstance(f["composed"], dict) and "body" in f["composed"]
    if not stored and "int_words" not in [o.get("name") for o in f["outputs"] if isinstance(o, dict)]:
        gen.problem(where, "composed: the function answers no int_words, a program's nodes")


def check_batched(gen, f, where):
    """lane w1301: "batched" (FUNCTION_KEYS). A wrong one is a wrong ANSWER (a mapped program hands unit b the words of a
    call that mixed the problems), so what the row itself says against it is refused here: process state, a parameter a
    draw is seeded or counted by, a choice that draws, a file's path, an array every call writes, an object answered.
    An object TAKEN is no such thing (a solver's program is given to every problem alike), which is why the key does not
    ask for "repeatable". What the row cannot say (that the body keeps the problems apart, bit for bit) is the reading
    of the body by whoever states the key."""
    if "batched" not in f:
        return
    said = f["batched"]
    params = [p for p in f["params"] if isinstance(p, dict)]
    arrays = [a for a in f["arrays"] if isinstance(a, dict)]
    outputs = [o for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
    array_names = [a.get("name") for a in arrays]
    output_names = [o.get("name") for o in outputs]
    param_names = [p.get("name") for p in params]
    if said is not True and not isinstance(said, dict):
        gen.problem(where, "batched takes true, or a mapping of %s (a function that does not declare it leaves the key out)"
                    % ", ".join(sorted(BATCHED_KEYS)))
        return
    if not arrays or not outputs:
        gen.problem(where, "batched: the function takes no array, or answers nothing")
    if "process_state" in f:
        gen.problem(where, "batched and process_state exclude each other")
    named = [str(x.get("name")) for x in params + arrays] + [n for n in f["signature"] if isinstance(n, str)]
    for name in sorted(set(named)):
        if name in gen.SEED_PARAMS or any(word in name.lower() for word in DRAW_WORDS):
            gen.problem(where, "batched: the function takes %s, which a draw is seeded by" % name)
        elif name in DRAW_PARAMS:
            gen.problem(where, "batched: the function takes %s, a setting of a draw" % name)
    for p in params:
        for word in drawing_choices(p):
            gen.problem(where, "batched: %s=%r draws" % (p.get("name"), word))
        if "path" in p:
            gen.problem(where, "batched: %s is a file, whose bytes are not in the call's words" % p.get("name"))
    for a in arrays:
        if a.get("inplace") and not a.get("optional"):
            gen.problem(where, "batched: every call writes the array %s in place" % a.get("name"))
    for o in outputs:
        if o.get("kind") == "state" or "state_family" in o or "handle_of" in o:
            gen.problem(where, "batched: the output %s is an object the caller owns, not an array of the problems" % o.get("name"))
    if said is True:
        return
    if not set(said) <= BATCHED_KEYS or not said.get("arrays") or not said.get("outputs"):
        gen.problem(where, "batched's mapping names \"arrays\" and \"outputs\" (lists of names), and may name \"needs\", "
                           "\"without\", \"unless\", \"ranks\" and \"axes\"")
        return
    # lane w1341: the axes of one problem's arrays, stated for every array of a body that takes one problems' axis and no more
    ranks = said.get("ranks")
    if "ranks" in said and (not isinstance(ranks, dict) or set(ranks) != set(map(str, said["arrays"]))
                            or not all(type(r) is int and 0 <= r <= 7 for r in ranks.values())):
        gen.problem(where, "batched: ranks gives each array of \"arrays\" the count of its axes for one problem, 0 to 7")
    if "axes" in said and (said["axes"] != "any" or not isinstance(ranks, dict)):
        gen.problem(where, "batched: axes takes \"any\", beside ranks (the arrays then agree on any number of problems' axes)")
    for key, known, what in (("arrays", array_names, "array"), ("outputs", output_names, "visible output"),
                             ("needs", array_names + param_names, "array or param"),
                             ("without", array_names + param_names, "array or param")):
        names = said.get(key, [])
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
            gen.problem(where, "batched: %s is a list of names, each once" % key)
            continue
        for name in names:
            if name not in known:
                gen.problem(where, "batched: %s names %s, which is no %s of the function" % (key, name, what))
    unless = said.get("unless", {})
    if not isinstance(unless, dict):
        gen.problem(where, "batched: unless is a mapping, an argument's name to the list of its values that exclude the form")
        return
    for name, values in sorted(unless.items()):
        if name.split(".")[0] not in array_names + param_names:
            gen.problem(where, "batched: unless names %s, which is no argument of the function" % name)
        if (not isinstance(values, list) or not values
                or not all(v is None or isinstance(v, (bool, int, float, str)) for v in values)):
            gen.problem(where, "batched: unless's values of %s are a list of numbers, texts, true, false or null" % name)


class Request:
    """The request's words as GEN checks them: each target (kind, index) once, inside the request's counts."""

    def __init__(self, gen, where, facts):
        self.gen = gen
        self.where = where
        self.facts = facts
        self.layout = facts.get("layout")
        self.used = {}

    def space(self, kind):
        """The word space of a target kind and its size (None: unknown)."""
        f = self.facts
        if self.layout == "words":
            return ("word", f.get("words")) if kind in ("word", "int") else (kind, None)
        return {"int": ("int", f.get("ints")), "float": ("float", f.get("floats")),
                "address": ("address", f.get("addresses"))}.get(kind, (kind, None))

    def take(self, kind, index, who, when=None):
        """Take target (kind, index) for `who`. `when` (lane P3-F1 S2): (int, value, equals) of an output's
        condition; two outputs whose conditions are complementary on one int (one "equals" v, the other "not" v:
        r2_score's score / scores, dpss' window / windows) may share their pack address and capacity int."""
        if not self.gen._is_int(index) or index < 0:
            return
        space, size = self.space(kind)
        key = (space, index)
        # W2-GEN (audit-new-csp / NEW-SIGNAL: tfr_array_multitaper's six outputs on one address under int 8 equals 0 ..
        # 5): every earlier taker of the word is kept, and the new one shares it only when its condition excludes each
        # of theirs on the same int (equals v / not v, or equals two different values)
        for other, other_when in self.used.get(key, []):
            shared = (when is not None and other_when is not None and when[0] == other_when[0]
                      and ((when[1] == other_when[1] and when[2] != other_when[2])
                           or (when[2] and other_when[2] and when[1] != other_when[1])))
            if not shared:
                self.gen.problem(self.where, "%s and %s both go to %s word %d" % (other, who, space, index))
        self.used.setdefault(key, []).append((who, when))
        if size is not None and index >= size:
            self.gen.problem(self.where, "%s goes to %s word %d; the request has %d" % (who, space, index, size))


def check_entry(gen, f, where):
    """The entry object (spec 4.3 + F0's counts) and its facts in the entry files: {table, operation, layout, host,
    device, addresses, ints, floats, words, prefix} ({} on a problem that leaves nothing to check)."""
    entry = f["entry"]
    w = where + " entry"
    if not gen._keys(entry, ENTRY_KEYS, w):
        return {}
    layout = entry.get("layout")
    if layout not in LAYOUTS:
        gen.problem(w, "layout %r (%s)" % (layout, " | ".join(LAYOUTS)))
        return {}
    for key in ("addresses", "ints", "floats", "words"):
        if key in entry and (not gen._is_int(entry[key]) or entry[key] < 0):
            gen.problem(w, "%s is a word count" % key)
    if layout == "words":
        for key in ("addresses", "ints", "floats"):
            if key in entry:
                gen.problem(w, "%s is a descriptor entry's count (a words entry has \"words\")" % key)
        if not gen._is_int(entry.get("words")) or entry["words"] < 1:
            gen.problem(w, "a words entry gives its request's word count, \"words\"")
    elif "words" in entry:
        gen.problem(w, "words is a words entry's count")
    if not isinstance(entry.get("table"), str) or not entry["table"].startswith("mojolearn."):
        gen.problem(w, "table is the entry's ABI name (\"mojolearn.<family>.v<N>\")")
        return {"layout": layout}
    operation = entry.get("operation")
    if not gen._is_int(operation) or operation < 0:
        gen.problem(w, "operation is the entry's operation code")
        return {"layout": layout}
    refs = []
    for side in ("host", "device"):
        if side in entry:
            ref = gen.function_ref(entry[side], w, side)
            if ref is not None:
                refs.append(ref[0])
    if not ("host" in entry or "device" in entry):
        gen.problem(w, "an entry names its host and / or device \"<file>.mojo <function>\"")
    facts = {"layout": layout}
    if not refs:
        return facts
    found = entry_facts(refs, entry["table"])
    if found is None:
        gen.problem(w, "no `comptime <PREFIX>_ABI = \"%s\"` (or _ABI_NAME) in %s or a file it imports from" % (
            entry["table"], " / ".join(refs)))
        return facts
    ops = found.get("operations")
    if isinstance(ops, str):
        codes = {int(x.strip().split(" ")[0]) for x in ops.split(";") if re.match(r"^\d+ ", x.strip() + " ")}
        if operation not in codes:
            gen.problem(w, "operation %d is not listed by %s_OPERATIONS" % (operation, found["prefix"]))
    elif isinstance(ops, int) and operation >= ops:
        gen.problem(w, "operation %d is not below %s's operation count %d" % (operation, found["prefix"], ops))
    elif ops is None:
        gen.problem(w, "%s declares no _OPERATIONS / _OPERATION_COUNT (docs/plans/PYTHON_OUT_OF_CORE.md \"How a "
                       "family lists its operations\")" % found["prefix"])
    facts.update(table=entry["table"], operation=operation, host="host" in entry, device="device" in entry,
                 prefix=found["prefix"])
    if layout == "descriptor":
        for what in ("addresses", "ints", "floats"):
            line = found.get(what.upper())
            given = entry.get(what)
            if line is None and given is None:
                gen.problem(w, "the request's %s: no %s_%s line, none in the JSON" % (what, found["prefix"],
                                                                                   what.upper()))
            elif line is not None and given is not None and line != given:
                gen.problem(w, "%s %d, the entry file's %s_%s %d" % (what, given, found["prefix"], what.upper(), line))
            facts[what] = given if given is not None else line
    else:
        facts.update(addresses=0, ints=entry.get("words"), floats=0, words=entry.get("words"))
    return facts


def _imports(path):
    """The repo files a .mojo file imports from (`from a.b import ...` -> a/b.mojo), one level."""
    out = []
    for m in re.finditer(r"^from ([a-z_][a-z0-9_.]*) import", path.read_text(), re.M):
        cand = SRC / (m.group(1).replace(".", "/") + ".mojo")
        if cand.exists():
            out.append(cand)
    return out


def entry_facts(refs, table):
    """{prefix, operations (a "code name;..." text, a count, or None), ADDRESSES, INTS, FLOATS} of the entry whose
    ABI comptime holds `table`, read from the entry files and the files they import from; None when none holds it."""
    files = []
    for rel in refs:
        path = SRC / rel
        if path.exists() and path not in files:
            files.append(path)
            files += [p for p in _imports(path) if p not in files]
    text = "\n".join(p.read_text() for p in files)
    found = re.search(r'^comptime (\w+?)_ABI(?:_NAME)?(?:: \w+)? = "%s"' % re.escape(table), text, re.M)
    if not found:
        return None
    prefix = found.group(1)
    facts = {"prefix": prefix}
    # the counts may carry a shorter prefix (ASTRO_NATIVE_ABI_NAME beside ASTRO_OPERATIONS): drop trailing words
    words = prefix.split("_")
    for n in range(len(words), 0, -1):
        p = "_".join(words[:n])
        # (lane w1434: the list may stand in a comment, `# comptime <PREFIX>_OPERATIONS = "..."`: it is this tool's alone, and a
        # library's key reads no comment, so an operation added for one range of the laws rebuilds no other range's unit)
        ops = re.search(r'^(?:# )?comptime %s_OPERATIONS(?:: \w+)? = "([^"]*)"' % p, text, re.M)
        count = re.search(r"^comptime %s_OPERATION(?:S|_COUNT)(?:: \w+)? = (\d+)" % p, text, re.M)
        if "operations" not in facts and (ops or count):
            facts["operations"] = ops.group(1) if ops else int(count.group(1))
            facts["prefix"] = p
        for what in ("ADDRESSES", "INTS", "FLOATS"):
            got = re.search(r"^comptime %s_%s(?:: \w+)? = (\d+)" % (p, what), text, re.M)
            if got and facts.get(what) is None:
                facts[what] = int(got.group(1))
    facts.setdefault("operations", None)
    for what in ("ADDRESSES", "INTS", "FLOATS"):
        facts.setdefault(what, None)
    return facts


def int_target(gen, pack, w, req, who, when=None):
    """An int / word target ({"int": k}; {"word": k} with the words layout): its index (-1 on a problem). `when`:
    an output's condition (`Request.take`, lane P3-F1 S2)."""
    kind = "word" if req.layout == "words" else "int"
    if not isinstance(pack, dict) or set(pack) != {kind} or not gen._is_int(pack[kind]) or pack[kind] < 0:
        gen.problem(w, "%s is {\"%s\": k}" % (who, kind))
        return -1
    req.take(kind, pack[kind], who, when)
    return pack[kind]


def output_when(o):
    """An output's condition as `Request.take` compares it: (int, value, equals) or None (lane P3-F1 S2)."""
    c = o.get("when") if isinstance(o, dict) else None
    if not isinstance(c, dict):
        return None
    return (c.get("int", c.get("word")), c.get("equals", c.get("not")), "equals" in c)


def check_dims(gen, f, where, req):
    """`dims` (F0): {symbol: {"int": k} (the int, or word, its value is packed into) or null}, in order."""
    dims = f.get("dims", {})
    if not isinstance(dims, dict):
        gen.problem(where, "dims is {symbol: {\"int\": k} or null}")
        return
    for sym, pack in dims.items():
        if not SYMBOL_RE.match(sym):
            gen.problem(where, "dims: %r is not a shape symbol (a lower-case name)" % sym)
        if pack is not None:
            int_target(gen, pack, where + " dims", req, "dim " + sym)


def check_fixed(gen, f, where, req):
    """`fixed` (F0: the request's constant words): [{"int" | "float" | "word": k, "value": number}]; `mode_word`:
    {"int" | "word": k, "identical": number, "fast": number} (the run's mode word)."""
    fixed = f.get("fixed", [])
    if not isinstance(fixed, list):
        gen.problem(where, "fixed is a list of {\"int\" | \"float\" | \"word\": k, \"value\": number}")
        fixed = []
    for k, x in enumerate(fixed):
        w = "%s fixed[%d]" % (where, k)
        kinds = [key for key in ("int", "float", "word") if isinstance(x, dict) and key in x]
        if not isinstance(x, dict) or len(kinds) != 1 or set(x) != {kinds[0], "value"} \
                or not gen._is_int(x[kinds[0]]) or not gen._is_num(x["value"]):
            gen.problem(w, "is {\"int\" | \"float\" | \"word\": k, \"value\": number}")
            continue
        allowed = ("word",) if req.layout == "words" else ("int", "float")
        if kinds[0] not in allowed:
            gen.problem(w, "a %s entry's fixed word is %s" % (req.layout, " / ".join("{\"%s\": k}" % a
                                                                                     for a in allowed)))
        if kinds[0] in ("int",) and not gen._is_int(x["value"]):
            gen.problem(w, "an int word's value is an integer")
        req.take(kinds[0], x[kinds[0]], "fixed[%d]" % k)
    if "mode_word" in f:
        mw = f["mode_word"]
        kind = "word" if req.layout == "words" else "int"
        if not isinstance(mw, dict) or set(mw) != {kind, "identical", "fast"} or not gen._is_int(mw.get(kind)) \
                or not gen._is_num(mw.get("identical")) or not gen._is_num(mw.get("fast")):
            gen.problem(where, "mode_word is {\"%s\": k, \"identical\": number, \"fast\": number}" % kind)
        else:
            req.take(kind, mw[kind], "mode_word")


def shape_dims(shape):
    """(rank, [the symbol of each axis]) of an array / output shape (ABI 9 ranks, lane RECONCILE): "[]" (0, []),
    "[n]" (1, [n]), "[n,d]" (2, [n, d]), "[n,h,w,c]" (4, [n, h, w, c]) up to RANK_MAX axes, "[n] or [n,k]"
    (RANK_1_OR_2, [n, k]), "[a,b] or [a,b,c]" (RANK_2_OR_3, [a, b, c]), "[...]" (RANK_ANY, []); None when it is none
    of them."""
    if not isinstance(shape, str):
        return None
    if SHAPE_ANY_RE.match(shape):
        return RANK_ANY, []  # W2-GEN (audit-p3-f3b SN1): any rank; binds no symbol
    m = SHAPE_LEAD_RE.match(shape)
    if m:
        return RANK_LEAD, [m.group(1)]  # audit doors-data I: rank 1 .. RANK_MAX, the first axis binds its symbol
    m = SHAPE_OR3_RE.match(shape)
    if m:
        # W2-GEN (audit-p3-f6a N5): "[a,b] or [a,b,c]": rank 2 binds c to 1
        a, b, a2, b2, c = m.groups()
        return (RANK_2_OR_3, [a, b, c]) if (a, b) == (a2, b2) else None
    m = SHAPE_OR_RE.match(shape)
    if m:
        a, c, d = m.groups()
        return (RANK_1_OR_2, [a, d]) if c == a else None
    m = SHAPE_RE.match(shape)
    if not m:
        return None
    symbols = m.group(1).split(",") if m.group(1) else []
    if len(symbols) > RANK_MAX:
        return None
    return len(symbols), symbols


def axis_symbol(dims, k):
    """Axis k's symbol of a `shape_dims` answer (None past its axes)."""
    return dims[1][k] if dims is not None and k < len(dims[1]) else None


def check_texts(gen, x, w, f, keys):
    for key in keys:
        if key in x:
            gen.check_text(x[key], "%s %s" % (w, key), as_estimator(f), SURFACE_PLACEHOLDERS)


def check_array(gen, f, a, w, req):
    """One array (spec 4.3 + F0): name, role, the dtypes the entry takes AS GIVEN, the cast target otherwise, the
    shape over the dims' symbols, optional, its address (a word with the words layout), the word receiving the
    caller's dtype (labels), its refusal texts."""
    if not gen._keys(a, ARRAY_KEYS, w):
        return
    if not isinstance(a.get("name"), str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", a["name"]):
        gen.problem(w, "name is the Python argument's name")
    if not isinstance(a.get("role"), str) or not re.match(r"^[a-z_][a-z0-9_]*$", a["role"]):
        gen.problem(w, "role is a role word (x, y_true, y_pred, labels, weights, data, ...)")
    dtypes = a.get("dtypes")
    if not isinstance(dtypes, list) or not dtypes or not set(dtypes) <= set(ARRAY_DTYPE_MASK) \
            or len(set(dtypes)) != len(dtypes):
        gen.problem(w, "dtypes is a nonempty list of %s (what the entry takes as given)" % ", ".join(ARRAY_DTYPE_MASK))
        dtypes = []
    dims = shape_dims(a.get("shape"))
    if dims is None:
        gen.problem(w, "shape is \"[]\", \"[n]\", \"[n,d]\", ... (at most %d axes), \"[n] or [n,k]\", \"[a,b] or "
                       "[a,b,c]\", \"[n,...]\" (rank 1 or more, its rows n) or \"[...]\" (any rank) over the dims' "
                       "symbols" % RANK_MAX)
    else:
        for sym in dims[1]:
            if sym not in (f.get("dims") or {}):
                gen.problem(w, "shape names %r, not a symbol of dims" % sym)
        # 2026-12-22 (merge of lane w669a): digest's `value` takes a text array beside the numeric dtypes; its row
        # carries `rank_pack`, so the core is told the caller's rank and reads [values, bytes] without guessing
        if "text" in dtypes and not (dims[0] == 2
                                     or (dims[0] == RANK_1_OR_2 and ("labels" in dtypes or a.get("rank_pack")))
                                     or (dims[0] == RANK_LEAD and a.get("list"))):
            # audit-p3-f6b SN-TEXT: a TEXT array is rows values x cols bytes; a labels array may take TEXT too, its shape
            # then "[m] or [m,t]" (audit-p3-f2a, audit-p3-f7 SN-TEXT); lane caps2-core: an "[n,...]" ARRAY LIST's
            # item may be TEXT, given [values, bytes] (resample's text column)
            gen.problem(w, "a text array's shape is \"[m,t]\" (values, bytes), or \"[m] or [m,t]\" beside labels, or "
                           "\"[n,...]\" in an array list")
    if "text" in dtypes and "cast" in a and a["cast"] not in dtypes:
        # (lane w1108: an array that takes texts beside numbers, cross_val_score's X, is cast when it is numbers; its texts
        # are borrowed as given, core/function_call.mojo `_admit_view`)
        gen.problem(w, "a text array is never cast (borrowed as given)")
    if "optional" in a and not isinstance(a["optional"], bool):
        gen.problem(w, "optional is true / false")
    if "cast" in a and a["cast"] not in CAST_TARGETS:
        gen.problem(w, "cast is the dtype the core casts any other array to once (%s)" % " / ".join(CAST_TARGETS))
    # the F0 audit (core/function_call.mojo FunctionArraySpec cast_from / min_rows / inplace; lane RECONCILE)
    if "cast_from" in a:
        cf = a["cast_from"]
        if "cast" not in a:
            gen.problem(w, "cast_from goes with cast (the dtypes the core casts to it)")
        if not isinstance(cf, list) or not cf or not set(cf) <= set(CAST_SOURCES) or len(set(cf)) != len(cf):
            gen.problem(w, "cast_from is a nonempty list of %s (the dtypes cast; any other is refused with "
                           "dtype_text)" % " / ".join(CAST_SOURCES))
    if "min_rows" in a and (not gen._is_int(a["min_rows"]) or a["min_rows"] < 0):
        gen.problem(w, "min_rows is a row count (fewer rows refused with shape_text)")
    if "inplace" in a:
        # (audit-p3-f3b SN3, W2-GEN: an inplace array may be optional: fft's out=None, written when given)
        if a["inplace"] is not True:
            gen.problem(w, "inplace takes true (the entry writes the caller's buffer)")
        # (lane w3-core, 2026-12-12: an inplace array MAY be cast: the core casts it in once and writes the result
        # back into the caller's own buffer after the call, core/function_call.mojo `_Held.back`; R holds only doubles)
        # (lane w3-audit: but never from complex128: `_admit_view` writes back no complex cast and refuses it, so a
        # schema declaring one would promise a form every call refuses)
        elif "C128" in (a.get("cast_from") or []):
            gen.problem(w, "an inplace array is never cast from C128 (no complex write-back): drop C128 from cast_from")
    if "overwrite" in a:
        # lane w682a: an in-place array the entry writes WHOLE and never reads (nn.init's tensor): the core lends it a
        # buffer of the entry's dtype and order without converting the caller's values in, and writes it back once
        # (core/function_call.mojo FunctionArraySpec.overwrite); with "unchanged_pack" it would leave the caller's
        # values unconverted AND unwritten
        if a["overwrite"] is not True or a.get("inplace") is not True:
            gen.problem(w, "overwrite takes true, on an inplace array the entry writes whole and never reads")
        elif "unchanged_pack" in a or a.get("optional") or a.get("list") or a.get("named"):
            gen.problem(w, "an overwrite array is one required array the entry always writes whole: no "
                           "unchanged_pack, optional, list or named")
    if "device_write" in a:
        # lane w701b: a caller's CUDA / ROCm tensor is admitted for this array and written where it lies
        # (core/function_call.mojo `_device_views`, core/device_write.mojo): the entry learns it from the array's dtype
        # word, so a plain array packs it (a list's items carry theirs in the list's table)
        if a["device_write"] is not True or a.get("inplace") is not True:
            gen.problem(w, "device_write takes true, on an inplace array the entry writes in device memory too")
        elif "dtype_pack" not in a and not a.get("list"):
            gen.problem(w, "a device_write array gives dtype_pack (the word whose device bit tells the entry)")
    if "device_read" in a:
        # lane w880: the entry reads this array where it lies on the device in the listed dtypes and answers its RESULT
        # there (core/function_call.mojo `_device_views`, core/device_result.mojo). The core reads no element of it, so
        # a finite rule of the schema would be skipped without a word: the entry's own device check, or no device_read
        reads = a["device_read"]
        if (not isinstance(reads, list) or not reads or len(set(map(str, reads))) != len(reads)
                or not set(map(str, reads)) <= (
                    set(dtypes) | set(a.get("cast_from") or [])
                    | ({"F32"} if a.get("cast") == "F64" and not a.get("sparse") else set())
                    | ({"I32", "I64"} if a.get("sparse") else set())
                    | ({"F32", "F64", "I32", "I64"} if "labels" in dtypes else set())) - {"text", "labels"}):
            # (a sparse array's index parts are int32 or int64 whatever its values are; an array taking "labels" takes the
            # four dtypes of numeric labels as given. Lanes w923a, w928: a dtype the call casts from on the host, and
            # float32 where it casts to float64, may be lent too: the array is lent as it is, its dtype word says which, and
            # the entry widens it on the device (core/lent_operand.mojo `words_up`), exactly as the host's cast is)
            gen.problem(w, "device_read lists dtypes of the array's own dtypes, or ones it is cast from, each once (what the "
                           "entry reads in device memory)")
        elif a.get("inplace"):
            gen.problem(w, "device_read is for an array the entry only reads (device_write: one it writes)")
        elif "dtype_pack" not in a and not a.get("list"):
            gen.problem(w, "a device_read array gives dtype_pack (the word whose device bit tells the entry)")
        elif "finite_text" in a and not set(map(str, reads)) <= {"F32", "C64"}:
            gen.problem(w, "a device_read array with a finite_text is read there as F32 or C64 (what the core tests where it "
                           "lies, core/function_call.mojo `_lent_finite`)")
        elif "gpu" not in (f.get("devices") or []):
            gen.problem(w, "device_read is for a function served on the gpu")
    if "head_home" in a and (type(a["head_home"]) is not int or a["head_home"] < 0 or "device_read" not in a):
        gen.problem(w, "head_home takes a count, of a device_read array whose settings the entry reads on the host: the copies a call")
    if "positions" in a:
        # (2026-12-16) an integer array of row positions the caller gives: a 1-based caller's are taken to 0 by the core
        # (core/function_call.mojo `_arrays_from_base`), which reads int32 / int64 elements only. (w408a) It may also
        # take other dtypes (refine's candidates: a float array its entry refuses) or cast them to an integer dtype
        # (correct_peaks' peak_inds): what reaches `_arrays_from_base` in another dtype is refused there in words for a
        # 1-based caller, never passed on unshifted
        if a["positions"] is not True:
            gen.problem(w, "positions takes true (the caller's row positions, in its index base)")
        elif (not set(a.get("dtypes") or []) & {"I32", "I64"} or ("cast" in a and a["cast"] not in ("I32", "I64"))
              or a.get("inplace") or a.get("list")):
            gen.problem(w, "a positions array takes int32 / int64 (any cast is to one of them), and is neither inplace "
                           "nor a list")
    if "positions_none" in a and (a["positions_none"] is not True or a.get("positions") is not True):
        # (w408a) -1 is the array's "no position", kept in every base (FunctionArraySpec.positions_none)
        gen.problem(w, "positions_none takes true, on a positions array whose -1 means no position")
    if "unchanged_pack" in a:
        # lane w3-audit: {"int": k}, set to 1 by the entry when the call left this in-place array as it was; the core
        # then writes no cast back (core/function_call.mojo FunctionArraySpec.unchanged_slot)
        if a.get("inplace") is not True or "cast" not in a:
            gen.problem(w, "unchanged_pack goes with inplace and cast (it skips a cast array's write-back)")
        int_target(gen, a["unchanged_pack"], w, req, "array %s unchanged_pack" % a.get("name"))
    if "extents_pack" in a:
        # audit-p3-f3b SN1 (W2-GEN): ints k .. k + RANK_MAX - 1 receive the array's extents (0 past its rank)
        k = int_target(gen, a["extents_pack"], w, req, "array %s extents_pack" % a.get("name"))
        kind = "word" if req.layout == "words" else "int"
        for j in range(1, RANK_MAX) if k >= 0 else ():
            req.take(kind, k + j, "array %s extents_pack" % a.get("name"))
    if "sparse" in a:
        # audit-p3-f7 R2-1 / audit-p3-f2a S-CSR (W2-GEN, ONE spelling): a CSR descriptor is taken as given; the rule
        # says what the entry does with it (its own kernel, or one densify)
        sp = a["sparse"]
        if not isinstance(sp, dict) or set(sp) != {"rule"} or sp["rule"] not in ("kernel", "densify"):
            gen.problem(w, "sparse is {\"rule\": \"kernel\" | \"densify\"} (a CSR descriptor is taken as given)")
    if "any_rank" in a and a["any_rank"] is not True:
        gen.problem(w, "any_rank takes true")
    if "fold_tail" in a:
        fold_dims = shape_dims(a["shape"]) if isinstance(a.get("shape"), str) else None
        if a["fold_tail"] is not True or fold_dims is None or fold_dims[0] != RANK_2_OR_3 or a.get("list"):
            gen.problem(w, "fold_tail takes true, on a plain \"[a,b] or [a,b,c]\" array (its axes past the second "
                           "fold into c)")
    if a.get("any_rank") and not a.get("list") and not ("rank_pack" in a and "extents_pack" in a):
        # p3-f3a N9 as W2-CORE fixed it: a plain any-rank array keeps its declared shape (its symbols bind when the given
        # rank equals it) and hands the entry its rank and extents (FunctionArraySpec.any_rank, rank_slot, extents_slot)
        gen.problem(w, "a plain any_rank array gives rank_pack and extents_pack (the entry reads its rank and extents)")
    list_keys = [k for k in ("named", "same_rows", "min_items", "max_items", "min_text", "none_item_text", "or_array",
                               "python_one_alone") if k in a]
    if "list" in a or list_keys:
        # THE ARRAY LIST (audit-p3-f3a L1, audit-p3-f6a N6', audit-p3-f8 R2-F8e'; W2-GEN)
        if a.get("list") is not True:
            gen.problem(w, "%s belong to an ARRAY LIST (\"list\": true)" % list_keys)
        if "or_array" in a and (a["or_array"] is not True or a.get("named") or a.get("min_items", 1) != 1):
            gen.problem(w, "or_array takes true, on an unnamed list of 1 or more (one array given is its one item)")
        if "python_one_alone" in a and (a["python_one_alone"] is not True or a.get("named") or a.get("or_array")):
            gen.problem(w, "python_one_alone takes true, on an unnamed list that is not or_array")
        for key in ("named", "same_rows"):
            if key in a and not isinstance(a[key], bool):
                gen.problem(w, "%s is true / false" % key)
        lo = a.get("min_items", 1)
        if not gen._is_int(lo) or lo < 0 or (lo == 0 and not a.get("optional")):
            gen.problem(w, "min_items is a count (0 only with \"optional\": true: no table when none is given)")
        if "max_items" in a and (not gen._is_int(a["max_items"]) or not gen._is_int(lo) or a["max_items"] < lo):
            gen.problem(w, "max_items is a count at least min_items")
        if "min_text" in a:
            gen.check_text(a["min_text"], w + " min_text", as_estimator(f), SURFACE_PLACEHOLDERS)
        if "none_item_text" in a:
            gen.check_text(a["none_item_text"], w + " none_item_text", as_estimator(f), SURFACE_PLACEHOLDERS)
        if "rank_pack" in a or "extents_pack" in a:
            gen.problem(w, "a list's items carry their own rank in the table (no rank_pack / extents_pack)")
        # (nn2b W7, lane wire-gen: a list may be written in place, item by item: the entry writes the caller's own
        # buffers, clip_grad_norm_'s grads; lane w3-core: a cast item is written back after the call, never from C128)
    if "default_python" in a and (not isinstance(a["default_python"], str) or not a.get("optional")):
        gen.problem(w, "default_python is the Python default's text, on an optional array")
    if "or_number" in a and (a["or_number"] is not True or not a.get("optional") or a.get("shape") != "[...]"
                             or "default_python" not in a or any(k in a for k in ("list", "inplace", "sparse", "part_of"))):
        gen.problem(w, "or_number takes true, on an optional \"[...]\" array the entry only reads, whose default_python is "
                       "its number (one number is an array of rank 0)")
    if "by_name" in a and (a["by_name"] is not True or not a.get("optional")
                           or any(k in a for k in ("list", "inplace", "part_of", "or_number", "none_positional"))):
        gen.problem(w, "by_name takes true, on one optional array the entry only reads (an or_number one is by its name already)")
    if "none_positional" in a and (a["none_positional"] is not True or not a.get("optional")):
        # audit-p3-f4 SN-NP: Python takes it positionally with no default and accepts None
        gen.problem(w, "none_positional takes true, on an optional array")
    if "part_of" in a:
        # p3-f3a N3: a C-only part of another argument's Python value (the codes' exponents): not in Python's signature
        # (lane GENFIX: or of a PARAM's: pharmacometrics.simulate's term_shapes / term_indices / term_values are the C
        # form of `terms`' (kind, indices, values) tuples, whose kinds `terms` lends as a TEXT list)
        others = [x.get("name") for x in f["arrays"] if isinstance(x, dict) and x is not a] + \
                 [p.get("name") for p in f["params"] if isinstance(p, dict)]
        if a["part_of"] not in others or not a.get("optional"):
            gen.problem(w, "part_of names another array or a param of the function, on an optional array")
    if "mask_of" in a:
        held = {x.get("name"): x for x in f["arrays"] if isinstance(x, dict) and x is not a}
        # (audit w1241a: or a param with an array form: mstats.kstest's data2, a distribution's name or a second sample)
        held.update({p.get("name"): {} for p in f["params"] if isinstance(p, dict) and any(
            isinstance(form, dict) and form.get("accept") == "array" for form in p.get("forms") or [])})
        of = held.get(a["mask_of"])
        if of is None or not a.get("optional") or bool(of.get("list")) != bool(a.get("list")) or "mask_of" in of:
            gen.problem(w, "mask_of names another array of the function (a list, for a list), or a param with an array form, on an "
                           "optional array")
    if "note" in a and not isinstance(a["note"], str):
        gen.problem(w, "note is text")
    if "order" in a:
        # audit-p3-f9 SN A3: the entry takes the matrix column-major (core/function_call.mojo column_major)
        if a["order"] not in ("C", "F"):
            gen.problem(w, 'order is "C" (row-major, the default) or "F" (the entry takes the matrix column-major)')
        elif a["order"] == "F" and a.get("inplace"):
            gen.problem(w, 'an inplace array is written in the caller\'s own order: no order "F"')
    if "rank_pack" in a:
        # lane P3-F9 SN 7: the int receiving the caller's array rank (core/function_call.mojo rank_slot)
        int_target(gen, a["rank_pack"], w, req, "array %s rank_pack" % a.get("name"))
    if "mismatch_text" in a:
        # lane P3-F1 S3: the array's own mismatch words, one text or {shape symbol: text}
        mt = a["mismatch_text"]
        if isinstance(mt, dict):
            symbols = dims[1] if dims is not None else []
            for sym, text in mt.items():
                if sym not in symbols:
                    gen.problem(w, "mismatch_text names %r, not a symbol of the array's shape" % sym)
                gen.check_text(text, "%s mismatch_text[%s]" % (w, sym), as_estimator(f), SURFACE_PLACEHOLDERS)
        else:
            gen.check_text(mt, w + " mismatch_text", as_estimator(f), SURFACE_PLACEHOLDERS)
    if "doc" in a and not isinstance(a["doc"], str):
        gen.problem(w, "doc is text")
    check_texts(gen, a, w, f, ("finite_text", "dtype_text", "shape_text"))
    kind = "word" if req.layout == "words" else "address"
    pack = a.get("pack")
    if not isinstance(pack, dict) or set(pack) != {kind} or not gen._is_int(pack[kind]) or pack[kind] < 0:
        gen.problem(w, "packs its address: {\"%s\": k}" % kind)
    else:
        req.take(kind, pack[kind], "array " + str(a.get("name")))
    if "dtype_pack" in a:
        int_target(gen, a["dtype_pack"], w, req, "array %s dtype_pack" % a.get("name"))
    elif "labels" in dtypes:
        gen.problem(w, "an array taking labels gives dtype_pack (the word receiving the caller's dtype)")


def check_output(gen, f, o, w, req, outs):
    """One output (spec 4.3 + F0): name, kind (scalar to `values`, array to a caller dst sized by the dims, data to
    the RESULT at its bound with its count), dtype, shape, its address or the entry's result word, capacity,
    elements, bound, count, count_minus, hidden."""
    if not gen._keys(o, OUTPUT_KEYS, w):
        return
    # (W2-GEN, audit-p3-f7 R2-4 / p3-f3a N2: Python's field names: "I", "F_stat", Q, R, U, S, Vh)
    if not isinstance(o.get("name"), str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", o["name"]):
        gen.problem(w, "name is an identifier (the Python return / field name)")
    kind = o.get("kind")
    if kind not in FUNCTION_OUTPUT_KINDS:
        gen.problem(w, "kind %r (%s)" % (kind, " | ".join(FUNCTION_OUTPUT_KINDS)))
        return
    if kind == "state" or set(o) & STATE_OUTPUT_KEYS:
        # nn2b W9 / D3 (lane wire-gen; WIRE_WAVE1_CONTRACT.md G3): a NEW state of this library the caller owns
        # (mojolearn_member_free), minted by the entry: a field of the RESULT the entry mints, int64 [family, handle]
        if kind != "state" or set(o) & STATE_OUTPUT_KEYS != STATE_OUTPUT_KEYS:
            gen.problem(w, "a state output is {\"kind\": \"state\", \"family\": <MEMBER_FAMILY_ suffix>, \"kind_name\": "
                           "<its class>, \"dtype\": \"I64\", \"entry\": true}")
            return
        try:
            gen.family_of(o["family"])
        except gen.SchemaError as err:
            gen.problem(w, str(err))
        made = _ESTIMATORS.get(o["kind_name"])
        if made is None or made.get("_family_name") != o["family"]:
            gen.problem(w, "kind_name %r is no schema estimator of family %s" % (o["kind_name"], o["family"]))
        if o.get("dtype") != "I64" or o.get("entry") is not True or "shape" in o:
            gen.problem(w, "a state output is dtype I64, \"entry\": true (a field [family, handle] of the RESULT the "
                           "entry mints) and has no shape")
        for key in ("pack", "result", "capacity", "bound", "count", "count_minus", "elements", "text", "list",
                    "sparse", "per_item", "shape_of", "when"):
            if key in o:
                gen.problem(w, "a state output has no %s" % key)
        return
    dtype = o.get("dtype")
    if dtype not in OUTPUT_DTYPES or (kind == "scalar" and dtype not in MEMBER_DTYPES) \
            or (dtype in ("TEXT", "as_item", "entry") and kind != "data") \
            or (dtype == "entry" and o.get("entry") is not True):
        gen.problem(w, "dtype %r: the dtype the entry writes (%s; a scalar one of %s; TEXT / as_item a data output's; "
                       "entry an entry output's whose dtype the entry decides per call)"
                    % (dtype, " / ".join(OUTPUT_DTYPES), " / ".join(MEMBER_DTYPES)))
    if "text" in o and (o["text"] not in OUTPUT_TEXTS or dtype != "U8") and not (
            # lane wiring-core (parity-main G14 W3): "bool" on a scalar I64 flag (has_bf16, is_packed): Python's bool
            o["text"] == "bool" and kind == "scalar" and dtype == "I64"):
        gen.problem(w, "text is %s, on a U8 output (how an adapter decodes its bytes), or \"bool\" on a scalar I64"
                    % " / ".join(OUTPUT_TEXTS))
    if "handle_of" in o and (kind != "scalar" or dtype != "I64"):
        gen.problem(w, "handle_of (the family of the state handle this scalar answers) is on a scalar I64 output")
    elif "handle_of" in o:
        try:
            gen.family_of(o["handle_of"])
        except gen.SchemaError as err:
            gen.problem(w, str(err))
    entry = o.get("entry")
    if "entry" in o:
        # audit-p3-f3b SN2 (W2-GEN): a field of the RESULT the entry mints: no buffer of the call's (a "when" stays as
        # documentation of when the entry writes it: audit-p3-f7 SN-RESULT)
        if entry is not True or kind != "data":
            gen.problem(w, "entry takes true, on a data output (a field of the RESULT the entry mints)")
        for key in ("pack", "result", "capacity", "bound", "count", "count_minus", "elements", "bound_plus",
                    "count_axis"):
            if key in o:
                gen.problem(w, "an entry output has no %s (the entry sizes and mints the field)" % key)
    if "entry_omits" in o and (o["entry_omits"] is not True or entry is not True or f.get("entry_result") is not True
                               or o.get("list") or o.get("sparse") or "per_item" in o):
        # lane owed-py: the presence of a field of the entry's own RESULT (FunctionOutputSpec.entry_may_omit)
        gen.problem(w, "entry_omits takes true, on a plain entry output of an entry_result function (a field the entry "
                       "writes for some calls only)")
    if "entry_nested" in o and (o["entry_nested"] is not True or entry is not True
                                or f.get("entry_result") is not True or o.get("list") or o.get("sparse")
                                or "per_item" in o or "container" in o):
        # lane w7-core / w27-core: the entry writes the nested value's fields (and its "@nesting") into its own RESULT
        gen.problem(w, "entry_nested takes true, on a plain entry output of an entry_result function (a mapping keyed "
                       "by the data or a list of per-item values, written nested by the entry)")
    if "host_record" in o and (o["host_record"] is not True or entry is not True):
        gen.problem(w, "host_record takes true, on an entry output (a record the entry always answers in host memory)")
    for key in ("list", "sparse", "positions"):
        if key in o and o[key] is not True:
            gen.problem(w, "%s takes true" % key)
    if ("list" in o or "sparse" in o) and not entry:
        # audit-p3-f4 S-SIG-1 (fields <name>_0 ..), audit-p3-f7 SN-RESULT (NAME.indptr / .indices / .data / .shape)
        gen.problem(w, "list / sparse are an entry output's (fields the entry mints)")
    if "per_item" in o:
        # THE ARRAY LIST's per-item outputs (audit-p3-f6a N6' / audit-p3-f8 R2-F8e'; audit-p3-f4 SN-PER-ITEM-NAMED: an
        # entry output names its fields by the items' names)
        lists = [x.get("name") for x in f["arrays"] if isinstance(x, dict) and x.get("list") is True]
        # (Deleted, lane w630a 2026-12-23: a per_item naming an earlier entry TEXT output, the "fields by key" form of
        # genfix4 whose one row was read_h5ad's `elements`; read_h5ad answers a SingleCellData now, task L7, and no
        # other row used it: every per_item row names an ARRAY LIST.)
        if o["per_item"] not in lists or kind != "data":
            gen.problem(w, "per_item names an ARRAY LIST (\"list\": true) of the function, on a data output")
        if not entry and ("pack" in o or "capacity" in o):
            gen.problem(w, "a per_item output's addresses and capacities are in its list's table (no pack / capacity)")
    elif dtype == "as_item":
        gen.problem(w, "dtype as_item is a per_item output's (its item's dtype)")
    if "dtype_follows" in o:
        # lane wire6 (fast-kernels2 W2): float64 when the named input array is float64, the dtype written into an int
        df = o["dtype_follows"]
        if (not isinstance(df, dict) or set(df) != {"array", "int"} or kind != "array"
                or df.get("array") not in [x.get("name") for x in f["arrays"] if isinstance(x, dict)]
                or not isinstance(df.get("int"), int) or isinstance(df.get("int"), bool) or df["int"] < 0):
            gen.problem(w, "dtype_follows is {\"array\": <an array of the function>, \"int\": <the int word the entry "
                           "reads the dtype from>}, on an array output")
    if "tail_of" in o:
        # lane thin5-core (D3): a "[c]" array output laid out in a fold_tail array's axes past the second
        folds = [x for x in f["arrays"] if isinstance(x, dict) and x.get("name") == o["tail_of"] and x.get("fold_tail")]
        tail_dims = shape_dims(o.get("shape")) if isinstance(o.get("shape"), str) else None
        if (not folds or kind != "array" or tail_dims is None or tail_dims[0] != 1
                or tail_dims[1] != [shape_dims(folds[0]["shape"])[1][2]]):
            gen.problem(w, "tail_of names a fold_tail array, on an array output of shape \"[c]\" (c its folded axis)")
    if "shape_of" in o:
        # audit-p3-f3a S-SHAPE-OF: an ARRAY output of that array's full shape, any rank
        if o["shape_of"] not in [x.get("name") for x in f["arrays"] if isinstance(x, dict)] or kind != "array" \
                or "shape" in o or "bound" in o or "pack" not in o:
            gen.problem(w, "shape_of names an array of the function, on an array output with a pack and no shape / "
                           "bound of its own")
    if "lead_of" in o:
        # lane w649 (item 2): the broadcast of two inputs' leading axes in front of a plain "[m,n]" packed output
        lo = o["lead_of"]
        named = {x.get("name"): x for x in f["arrays"] if isinstance(x, dict)}
        if (not isinstance(lo, list) or len(lo) != 2 or lo[0] == lo[1] or not all(n in named for n in lo)
                or not all(named[n].get("any_rank") is True and (shape_dims(named[n].get("shape") or "") or (0,))[0] == 2
                           for n in lo)
                or kind != "array" or entry or "pack" not in o or "shape_of" in o or "tail_of" in o
                or "per_item" in o or not isinstance(o.get("shape"), str)
                or (shape_dims(o["shape"]) or (0,))[0] != 2):
            gen.problem(w, "lead_of is [<array>, <array>], two any_rank inputs of a rank-2 shape, on a packed \"[m,n]\" "
                           "array output (no entry, shape_of, tail_of or per_item)")
    shape = o.get("shape")
    if kind == "scalar" and shape is not None:
        gen.problem(w, "a scalar output has no shape (it goes to `values`)")
    dims = None
    fixed = isinstance(shape, str) and FIXED_SHAPE_RE.match(shape) is not None
    if fixed:
        # lane GENFIX: a fixed-length array output (its count is its rows; no bound of its own)
        if kind != "array" or entry or "bound" in o:
            gen.problem(w, "a count shape \"[k]\" is an array output's with no bound (its rows are k)")
        dims = (1, [])
    elif shape is not None or (kind == "array" and "shape_of" not in o):
        dims = shape_dims(shape)
        # (an entry output may be rank 0 "[]" or any rank "[...]": the entry decides its fields' shapes)
        if dims is None or dims[0] in (RANK_1_OR_2, RANK_2_OR_3, RANK_LEAD) or (dims[0] in (0, RANK_ANY) and not entry):
            gen.problem(w, "an %s output's shape is \"[a]\", \"[a,b]\", ... (at most %d axes) over the dims' symbols "
                           "(an entry output's may be \"[]\" or \"[...]\")" % (kind, RANK_MAX))
            dims = None
        else:
            for sym in dims[1]:
                if sym not in (f.get("dims") or {}):
                    gen.problem(w, "shape names %r, not a symbol of dims" % sym)
    if "count_axis" in o:
        # new-csp SHARED NEED 2 f: the axis a data output's count sizes (0 the rows)
        rank = dims[0] if dims is not None and dims[0] <= RANK_MAX else 0
        if kind != "data" or not gen._is_int(o["count_axis"]) or not 0 <= o["count_axis"] < max(rank, 1):
            gen.problem(w, "count_axis is the axis a data output's count sizes, 0 .. rank - 1")
    if entry or "per_item" in o or "shape_of" in o:
        return check_output_tail(gen, f, o, w, req, outs, kind, dims, entry)
    if ("pack" in o) == ("result" in o):
        gen.problem(w, "an output goes to its \"pack\" ({\"address\": k}) or to the entry's \"result\" word, one of "
                       "them")
    check_output_tail(gen, f, o, w, req, outs, kind, dims, entry)


def check_output_tail(gen, f, o, w, req, outs, kind, dims, entry):
    """The rest of `check_output` (an output's pack, capacity, bound, count, when; W2-GEN: split so that an entry,
    per-item or shape_of output skips the pack-or-result rule only)."""
    if "pack" in o and "per_item" in o and not entry:
        gen.problem(w, "a per_item output packs nothing (its list's table holds its address)")
    if "result" in o and o["result"] is not True:
        gen.problem(w, "result takes true")
    if "pack" in o:
        pk = "word" if req.layout == "words" else "address"
        pack = o["pack"]
        if not isinstance(pack, dict) or set(pack) != {pk} or not gen._is_int(pack[pk]) or pack[pk] < 0:
            gen.problem(w, "pack is {\"%s\": k}" % pk)
        else:
            req.take(pk, pack[pk], "output " + str(o.get("name")), output_when(o))
    if "capacity" in o:
        int_target(gen, o["capacity"], w, req, "output %s capacity" % o.get("name"), output_when(o))
    if "elements" in o and (not gen._is_int(o["elements"]) or o["elements"] < 1 or kind == "array"):
        gen.problem(w, "elements is a count, of a scalar or hidden output")
    if "hidden" in o and o["hidden"] is not True:
        gen.problem(w, "hidden takes true")
    if kind == "data" and not entry:
        if "bound" not in o:
            gen.problem(w, "a data output gives its \"bound\" (\"n + 1\": the rows it is allocated at)")
        if "count" not in o:
            gen.problem(w, "a data output gives its \"count\" ({\"output\": <hidden output>, \"at\": i} or "
                           "\"result\")")
    for key in ("count", "count_minus"):
        if key in o and kind != "data":
            gen.problem(w, "%s belongs to a data output" % key)
    if "bound" in o and kind not in ("data", "array"):
        gen.problem(w, "bound belongs to a data output (its rows' bound) or an array output (its rows from its first "
                       "symbol)")
    symbols = f.get("dims") or {}
    if "bound" in o:
        m = BOUND_RE.match(o["bound"]) if isinstance(o["bound"], str) else None
        mul = m.group(3) if m else None
        if not m:
            gen.problem(w, "bound is \"<symbol>\", \"<symbol> * m // d + a\" (m a count or a symbol) or a count")
        elif m.group(2) and m.group(2) not in symbols:
            gen.problem(w, "bound names %r, not a symbol of dims" % m.group(2))
        elif mul is not None and not mul.isdigit() and (mul not in symbols or kind != "data"):
            # audit-p3-f8 R2-F8c: "n * k", a data output's rows (FunctionOutputSpec.bound_mul_dim)
            gen.problem(w, "bound's multiplier %r is a count, or a symbol of dims on a data output" % mul)
        elif m.group(4) is not None and int(m.group(4)) < 1:
            gen.problem(w, "bound's divisor is at least 1")
        elif kind == "array" and (not m.group(2) or m.group(2) != axis_symbol(dims, 0)):
            # core/function_call.mojo `function_output_shape`: an ARRAY's rows are dims[dim0] * mul // div + add
            gen.problem(w, "an array output's bound names its shape's first symbol (rfft: shape \"[m]\", bound "
                           "\"m // 2 + 1\")")
    if "notices" in o:
        # audit-p3-f1b ONE LIST row 2: [{"bit": b, "category": user | runtime | undefined_metric, "text": ...}] on an
        # I64 output of the entry's result word
        ns = o["notices"]
        if o.get("result") is not True or o.get("dtype") != "I64" or not isinstance(ns, list) or not ns:
            gen.problem(w, "notices is a nonempty list, on an I64 \"result\": true output")
        else:
            bits = []
            for k, n in enumerate(ns):
                wn = "%s notices[%d]" % (w, k)
                if not isinstance(n, dict) or set(n) != {"bit", "category", "text"} or not gen._is_int(n.get("bit")) \
                        or not 0 <= n["bit"] < 63 or n.get("category") not in NOTICE_CATEGORIES or n["bit"] in bits:
                    gen.problem(wn, "is {\"bit\": 0 .. 62 (once), \"category\": %s, \"text\"}"
                                % " | ".join(NOTICE_CATEGORIES))
                    continue
                bits.append(n["bit"])
                gen.check_text(n["text"], wn + " text", as_estimator(f), SURFACE_PLACEHOLDERS)
    if "bound_plus" in o:
        # audit-new-biomed SN-1: rows = the bound + the named symbol (FunctionOutputSpec.bound_dim2)
        if kind != "data" or "bound" not in o:
            gen.problem(w, "bound_plus belongs to a data output with a bound (its rows: bound + the named symbol)")
        elif o["bound_plus"] not in symbols:
            gen.problem(w, "bound_plus names %r, not a symbol of dims" % (o["bound_plus"],))
    if "when" in o:
        check_when(gen, f, o["when"], w, req)
    if "count" in o:
        c = o["count"]
        if c != "result" and not (isinstance(c, dict) and set(c) == {"output", "at"} and c.get("output") in outs
                                  and gen._is_int(c.get("at")) and c["at"] >= 0):
            gen.problem(w, "count is \"result\" or {\"output\": <a hidden output>, \"at\": i}")
        elif isinstance(c, dict):
            src = next((x for x in f["outputs"] if isinstance(x, dict) and x.get("name") == c["output"]), {})
            if not src.get("hidden") or src.get("kind") == "data" or "result" in src \
                    or c["at"] >= src.get("elements", 1):
                gen.problem(w, "count names a hidden, non-data output on the call's frame holding element %d" % c["at"])
    if "count_minus" in o and (not gen._is_int(o["count_minus"]) or o["count_minus"] < 0):
        gen.problem(w, "count_minus is a count")
    if "doc" in o and not isinstance(o["doc"], str):
        gen.problem(w, "doc is text")


def param_int_slots(gen, f, req):
    """{int slot (or word): param name} of the params packed into an int target ({"int": k}; {"word": k} with the
    words layout): what `when` and `dim_params` may read (core/function_call.mojo: the slot is read after the
    params are packed, so it must be a param's, never one a dim, an output or a route word writes)."""
    kind = "word" if req.layout == "words" else "int"
    out = {}
    for p in f["params"]:
        if isinstance(p, dict):
            for k, index in gen.param_packs(p):
                if k == kind and gen._is_int(index):
                    out[index] = p.get("name")
            if gen._is_int(p.get("none_flag_word")):
                # W2-GEN (audit-p3-f3b SN5): a param's absent-value flag is a param's int too (dpss' window / windows)
                out[p["none_flag_word"]] = p.get("name")
            ints = req.facts.get("ints")
            if kind == "int" and req.layout == "descriptor" and gen._is_int(ints):
                # parity-wiring (genfix3-RESULT 6 / 7): a union form's numeric "words" key below "ints" is an int slot
                # this param writes (as the Int64 bits of the word, as an {"int": k} pack: core/member_schema.mojo
                # `_pack_union` at_word < e.int_words), so an output's `when` may read it (the regression metrics'
                # multioutput code at int 2, its weights lent at {"address": 3})
                for form in p.get("forms") or []:
                    if not isinstance(form, dict):
                        continue
                    for word in (form.get("words") or {}):
                        if re.match(r"^\d+$", str(word)) and int(word) < ints:
                            out.setdefault(int(word), p.get("name"))
    return out


def check_when(gen, f, when, w, req):
    """An output's `when` (the F0 audit): {"int": k, "equals": v} or {"int": k, "not": v} ({"word": k} with the
    words layout): the output exists in a call only while that param's packed int equals (or differs from) v."""
    kind = "word" if req.layout == "words" else "int"
    ops = [x for x in ("equals", "not") if isinstance(when, dict) and x in when]
    if not isinstance(when, dict) or len(ops) != 1 or set(when) != {kind, ops[0]} or not gen._is_int(when.get(kind)) \
            or not gen._is_int(when[ops[0]]):
        gen.problem(w, "when is {\"%s\": k, \"equals\": v} or {\"%s\": k, \"not\": v}" % (kind, kind))
        return
    if when[kind] not in param_int_slots(gen, f, req):
        gen.problem(w, "when reads %s %d, which no param packs (an output's condition reads a param's int)"
                    % (kind, when[kind]))


def check_dim_params(gen, f, where, req):
    """`dim_params` (the F0 audit): {symbol: {"int": k, "fallback": symbol or null}}: the symbol takes the param's
    packed int at k when it is >= 0, else the fallback symbol's value (fft's n: the input's length)."""
    dp = f.get("dim_params", {})
    kind = "word" if req.layout == "words" else "int"
    symbols = f.get("dims") or {}
    if not isinstance(dp, dict):
        gen.problem(where, "dim_params is {symbol: {\"%s\": k, \"fallback\": symbol}}" % kind)
        return
    slots = param_int_slots(gen, f, req)
    # audit-p3-f6a N2 (W2-GEN): a dim_params int may also be a `fixed` int word or an `aux_counts` count int
    for x in f.get("fixed", []) if isinstance(f.get("fixed"), list) else []:
        if isinstance(x, dict) and gen._is_int(x.get(kind)):
            slots[x[kind]] = "fixed"
    for c in f.get("aux_counts", []) if isinstance(f.get("aux_counts"), list) else []:
        if isinstance(c, dict) and isinstance(c.get("count"), dict) and gen._is_int(c["count"].get(kind)):
            slots[c["count"][kind]] = "aux count"
    for sym, spec in dp.items():
        w = "%s dim_params %s" % (where, sym)
        if sym not in symbols:
            gen.problem(w, "%r is not a symbol of dims" % sym)
        if isinstance(spec, dict) and set(spec) == {"fallback"}:
            # audit-p3-f6a N4 (W2-GEN): a symbol of an OPTIONAL array that takes another symbol's value when absent
            fb = spec.get("fallback")
            if fb not in symbols or fb == sym:
                gen.problem(w, "fallback %r is another symbol of dims" % (fb,))
            continue
        if not isinstance(spec, dict) or not set(spec) <= {kind, "fallback"} or not gen._is_int(spec.get(kind)):
            gen.problem(w, "is {\"%s\": k, \"fallback\": symbol or null} or {\"fallback\": symbol}" % kind)
            continue
        if spec[kind] not in slots:
            gen.problem(w, "reads %s %d, which no param, fixed word or aux count packs" % (kind, spec[kind]))
        fb = spec.get("fallback")
        if fb is not None and (fb not in symbols or fb == sym):
            gen.problem(w, "fallback %r is another symbol of dims" % (fb,))


def check_texts_lent(gen, f, where, req):
    """`texts` (the F0 audit): [{"param": <a TEXT param>, "address": k, "length": {"int": j}}] (words layout:
    {"word": k}, {"word": j}): the param's UTF-8 bytes lent by address and their byte count."""
    lent = f.get("texts", [])
    if not isinstance(lent, list):
        gen.problem(where, "texts is a list of {\"param\", \"address\", \"length\"}")
        return
    names = {p.get("name"): p for p in f["params"] if isinstance(p, dict)}
    at = "word" if req.layout == "words" else "address"
    ik = "word" if req.layout == "words" else "int"
    for k, t in enumerate(lent):
        w = "%s texts[%d]" % (where, k)
        # (W2-GEN, audit-p3-f2b SN5 S-TEXTCOUNT: "count": {"int": j} the item count of a TEXTS value, FunctionTextSpec
        # count_slot)
        if not isinstance(t, dict) or not set(t) <= {"param", at, "length", "count", "given", "offsets"} \
                or at not in t or "param" not in t:
            gen.problem(w, "is {\"param\": name, \"%s\": k, \"length\": {\"%s\": j}, \"count\": {\"%s\": i}, "
                           "\"given\": {\"%s\": f, \"value\": v}}" % (at, ik, ik, ik))
            continue
        if "given" in t:
            # genfix3 (core-admission W-ADM5, wire5-gen A6 owed: check's result_class): A GIVEN TEXT. Lent ONLY when
            # its param is given (a value, not None): then its bytes go to (address, length) and `value` to int f
            # (the entry's form word: recipe/check_entry.mojo ints[10] CHECK_FORM_RESULT_OBJECT); not given, it writes
            # nothing. So it may share its (address, length) with ONE plain text listed BEFORE it, which the entry
            # reads in the other form (check's library). Both given: refused by the core in words (core/function_call.mojo
            # FunctionTextSpec.given_slot). The rule stays: any other sharing of a text's words is a problem.
            g = t["given"]
            p = names.get(t["param"])
            if not isinstance(g, dict) or set(g) != {ik, "value"} or not gen._is_int(g.get(ik)) \
                    or not gen._is_int(g.get("value")) or g["value"] == 0 or "count" in t or "length" not in t \
                    or p is None or p.get("default") is not None or p.get("required") or estimator_text(p):
                gen.problem(w, "given is {\"%s\": the form word, \"value\": its nonzero value}, on a plain TEXT whose "
                               "param defaults to None (lent only when given)" % ik)
                continue
            int_target(gen, {ik: g[ik]}, w, req, "text %s given form" % t["param"])
            for space, index in ((at, t[at]), (ik, (t["length"] or {}).get(ik) if isinstance(t["length"], dict)
                                               else None)):
                takers = [who for who, _ in req.used.get((req.space(space)[0], index), [])]
                if not gen._is_int(index) or index < 0:
                    gen.problem(w, "%s is a word index" % space)
                elif takers and (len(takers) != 1 or not takers[0].startswith("text ")
                                 or any(x.get("param") == takers[0].split(" ", 2)[1] and "given" in x
                                        for x in lent[:k] if isinstance(x, dict))):
                    gen.problem(w, "a given text shares its %s word %d with one plain text listed before it only "
                                   "(taken by %s)" % (space, index, ", ".join(takers)))
                elif takers:
                    req.used[(req.space(space)[0], index)].append(("text %s (given)" % t["param"], None))
                else:
                    req.take(space, index, "text %s" % t["param"])
            if "str" not in set(str(p.get("value", "")).split("|")):
                gen.problem(w, "param %r takes no str" % t["param"])
            continue
        if "count" in t:
            int_target(gen, t["count"], w, req, "text %s count" % t.get("param"))
        if "offsets" in t:
            # lane w663 (task L2: native string columns; core/function_call.mojo FunctionTextSpec.offsets_slot /
            # width_slot): a list of str lent as a TEXT COLUMN read in place: its offsets' address and their width's
            # word, beside the bytes (the text's own address), the byte span ("length") and the value count ("count")
            o = t["offsets"]
            if not isinstance(o, dict) or set(o) != {at, "width"} or not gen._is_int(o.get(at)) or o[at] < 0 \
                    or not isinstance(o.get("width"), dict) or "count" not in t or "given" in t:
                gen.problem(w, "offsets is {\"%s\": k, \"width\": {\"%s\": j}} on a text with \"count\" (a list of "
                               "str lent as a column)" % (at, ik))
            else:
                req.take(at, o[at], "text %s offsets" % t["param"])
                int_target(gen, o["width"], w, req, "text %s offsets width" % t["param"])
        p = names.get(t["param"])
        if p is None:
            gen.problem(w, "param %r is not a param of the function" % (t["param"],))
        elif p.get("json_text") or estimator_text(p):
            # lane wire-gen: a json_text param lends its value's JSON text (misc-b W4); an estimator param whose TEXT
            # kind text is "" takes a TEXT (lm1 G7: a path, or a record's JSON) lent here
            if estimator_text(p) == "texts":
                # lm1 G7: a pair (Python's (encoder_json, vocab_bpe) tuple) is a TEXTS value of two items lent as two
                # texts: this entry's (address a, length int k) and (address a + 1, length int k + 1)
                if "count" in t or "length" not in t:
                    gen.problem(w, "an estimator param's text pair is lent as (address, length) and the next two words")
                elif gen._is_int(t[at]) and isinstance(t["length"], dict) and gen._is_int(t["length"].get(ik)):
                    req.take(at, t[at] + 1, "text %s second item" % t["param"])
                    req.take(ik, t["length"][ik] + 1, "text %s second item length" % t["param"])
        elif p.get("lent_text"):
            pass  # lane integ2 (nn2b2 W2): a number param whose exact value an adapter lends as its decimal text
        elif "str" not in set(str(p.get("value", "")).split("|")) and not (
                "count" in t and set(str(p.get("value", "")).split("|")) & {"list", "tuple"}):
            # (lane GENFIX: a lent TEXTS value, "count" given, is a list of str: a list / tuple param's too)
            gen.problem(w, "param %r takes no str (a lent text is a TEXT value; a TEXTS one, with \"count\", a list "
                           "or tuple of str)" % t["param"])
        if not gen._is_int(t[at]) or t[at] < 0:
            gen.problem(w, "%s is a word index" % at)
        else:
            req.take(at, t[at], "text %s" % t["param"])
        if "length" in t:
            int_target(gen, t["length"], w, req, "text %s length" % t["param"])


def estimator_text(p):
    """lm1 G7 (lane wire-gen): None, or the text form an "estimator" param also takes: "text" when its TEXT kind text
    (kind_texts[3]) is "" (a path, or a record's JSON: the core reads it; lm_corpus' vocab / model / vocabulary), "texts"
    when it also takes a tuple (Python's (encoder_json, vocab_bpe) pair: a TEXTS value of two items)."""
    if not isinstance(p, dict) or p.get("type") != "estimator":
        return None
    texts = p.get("kind_texts")
    if not isinstance(texts, list) or len(texts) < 4 or texts[3] != "":
        return None
    return "texts" if "tuple" in set(str(p.get("value", "")).split("|")) else "text"


def check_aux_counts(gen, f, where, req):
    """`aux_counts` (the F0 audit): [{"address": k, "count": {"int": j}}]: the element count of the value a param
    lends at address k ({"address": k} pack), into int j (descriptor layout only)."""
    counts = f.get("aux_counts", [])
    if not isinstance(counts, list):
        gen.problem(where, "aux_counts is a list of {\"address\": k, \"count\": {\"int\": j}}")
        return
    lent = {index for p in f["params"] if isinstance(p, dict) for k, index in gen.param_packs(p) if k == "address"}
    for k, c in enumerate(counts):
        w = "%s aux_counts[%d]" % (where, k)
        if req.layout != "descriptor":
            gen.problem(w, "a words entry lends no value by address")
            continue
        if not isinstance(c, dict) or set(c) != {"address", "count"} or not gen._is_int(c.get("address")):
            gen.problem(w, "is {\"address\": k, \"count\": {\"int\": j}}")
            continue
        if c["address"] not in lent:
            gen.problem(w, "address %d is no param's {\"address\": k} pack" % c["address"])
        int_target(gen, c["count"], w, req, "aux_counts[%d] count" % k)


def check_sizes(gen, f, where, req):
    """`sizes` (audit-p3-f6b SN-SIZE, W2-GEN): {"address": k}, a descriptor entry's size call (the entry decides the
    dims only it can compute; FunctionLayout.sizes_slot)."""
    if "sizes" not in f:
        return
    s = f["sizes"]
    if req.layout != "descriptor" or not isinstance(s, dict) or set(s) != {"address"} or not gen._is_int(s["address"]) \
            or s["address"] < 0:
        gen.problem(where, "sizes is {\"address\": k} of a descriptor entry (its size call's dims block)")
        return
    req.take("address", s["address"], "sizes")


def check_device_answers(gen, f, where, req):
    """`device_answers` (lane w998, lane w930's need 14): {"int": k}, a free int of the request of a function whose
    entry mints its RESULT: the call writes 1 there for a caller that keeps device answers (a Session's function node of
    a device session), and the entry then answers its arrays as device fields (FunctionLayout.answers_slot)."""
    if "device_answers" not in f:
        return
    s = f["device_answers"]
    # lane w1009 (lane w1001's train_test_split): or of a function WITHOUT "entry_result" that has a list's per-item
    # output in its item's dtype ("as_item"): the piece of an item lent on the device is then left to the entry, which
    # makes it there (core/function_call.mojo FUNCTION_LATE_PIECES); the int is the slot's mark and no call writes it
    pieces = any(isinstance(o, dict) and o.get("per_item") and o.get("dtype") == "as_item" and not o.get("entry")
                 for o in f.get("outputs") or [])
    if not (f.get("entry_result") or pieces) or not isinstance(s, dict) or set(s) != {"int"} \
            or not gen._is_int(s["int"]) or s["int"] < 0:
        gen.problem(where, "device_answers is {\"int\": k} of a function with \"entry_result\": true (the int the call "
                           "writes 1 into for a caller that keeps device answers), or of one with an \"as_item\" "
                           "per-item output (the pieces of an item lent on the device are left to its entry)")
        return
    req.take("int", s["int"], "device_answers")


def check_kept_output(gen, f, where, req):
    """`kept_output` (lane w1026, lane w917a's need 5): {"int": k, "field": "<name>"}, a free int of the request of a
    function whose entry mints its RESULT, and the name of the field the entry adds to that RESULT when the int is not 0:
    an array the function makes on its way and its own derivative reads (welch's spectra of the segments). The call writes
    1 there for a caller that keeps it (a Session's recording function node) and names the field for that caller
    (FunctionLayout.kept_slot / kept_field). The field is no output of the function: no output may have its name."""
    if "kept_output" not in f:
        return
    s = f["kept_output"]
    if not f.get("entry_result") or not isinstance(s, dict) or set(s) != {"int", "field"} or not gen._is_int(s["int"]) \
            or s["int"] < 0 or not isinstance(s["field"], str) or not s["field"] or s["field"].startswith("@"):
        gen.problem(where, "kept_output is {\"int\": k, \"field\": \"<name>\"} of a function with \"entry_result\": true "
                           "(the int the call writes 1 into for a caller that keeps the kept output, and the field the "
                           "entry then adds)")
        return
    if any(isinstance(o, dict) and o.get("name") == s["field"] for o in f.get("outputs") or []):
        gen.problem(where, "kept_output's field %r is an output of the function: a kept output is none" % (s["field"],))
        return
    req.take("int", s["int"], "kept_output")


def check_aux_keys(gen, f, where, req):
    """`aux_keys` (p3-f2b S-DICT, W2-GEN): [{"address": k (a param's {"address": k} pack, a DICT), "keys": {"address":
    j}, "length": {"int": l}}]: the dict's text keys joined by chr(31), their address and byte count."""
    items = f.get("aux_keys", [])
    if not isinstance(items, list):
        gen.problem(where, "aux_keys is a list of {\"address\", \"keys\", \"length\"}")
        return
    lent = {index for p in f["params"] if isinstance(p, dict) for k, index in gen.param_packs(p) if k == "address"}
    for k, c in enumerate(items):
        w = "%s aux_keys[%d]" % (where, k)
        if req.layout != "descriptor" or not isinstance(c, dict) or set(c) != {"address", "keys", "length"} \
                or not gen._is_int(c.get("address")) or not isinstance(c.get("keys"), dict) \
                or set(c["keys"]) != {"address"} or not gen._is_int(c["keys"]["address"]):
            gen.problem(w, "is {\"address\": k, \"keys\": {\"address\": j}, \"length\": {\"int\": l}} (descriptor)")
            continue
        if c["address"] not in lent:
            gen.problem(w, "address %d is no param's {\"address\": k} pack" % c["address"])
        req.take("address", c["keys"]["address"], "aux_keys[%d] keys" % k)
        int_target(gen, c["length"], w, req, "aux_keys[%d] length" % k)
    # (lane w812: optimize.shgo lent its options' numbers and no keys, and its entry read a dict of nothing)
    keyed = {c.get("address") for c in items if isinstance(c, dict)}
    for p in f["params"]:
        if isinstance(p, dict) and p.get("type") == "dict" and p.get("dict_keys") == "text":
            for kind, index in gen.param_packs(p):
                if kind == "address" and index not in keyed:
                    gen.problem(where, "param %s lends a dict of text keys at address %d without its aux_keys"
                                % (p.get("name"), index))


def check_aux_exact(gen, f, where, req):
    """`aux_exact` (audit-p3-f2a S-EXACT, W2-GEN): [{"address": k, "flag": {"int": j}}]: a value lent at address k is
    lent as its exact int64 elements when it is an INTEGERS value, int j set to 1 then."""
    items = f.get("aux_exact", [])
    if not isinstance(items, list):
        gen.problem(where, "aux_exact is a list of {\"address\", \"flag\"}")
        return
    lent = {index for p in f["params"] if isinstance(p, dict) for k, index in gen.param_packs(p) if k == "address"}
    for k, c in enumerate(items):
        w = "%s aux_exact[%d]" % (where, k)
        if req.layout != "descriptor" or not isinstance(c, dict) or set(c) != {"address", "flag"} \
                or not gen._is_int(c.get("address")):
            gen.problem(w, "is {\"address\": k, \"flag\": {\"int\": j}} (descriptor)")
            continue
        if c["address"] not in lent:
            gen.problem(w, "address %d is no param's {\"address\": k} pack" % c["address"])
        int_target(gen, c["flag"], w, req, "aux_exact[%d] flag" % k)


#: the dtypes an entry may read a value in on the device (`check_device_values`): a session's float tensor, the float64
#: field an earlier function answered there, a session's tensor of whole numbers
DEVICE_VALUE_DTYPES = ("F32", "F64", "I32")


def device_value_stand(p, v):
    """The number the host's checks read in the place of a value lent on the device (`check_device_values`): the
    entry's "stand", else the param's default; None when neither is a finite number."""
    stand = v.get("stand", p.get("default"))
    if isinstance(stand, bool) or not isinstance(stand, (int, float)) or stand != stand or stand in (float("inf"), -float("inf")):
        return None
    return float(stand)


def check_device_values(gen, f, where, req):
    """A PARAM's "device_value" (lane w1277; core/function_call.mojo A VALUE LENT ON THE DEVICE), WHICH VALUES MAY BE
    TENSORS THAT STAY ON THE DEVICE. A param of a function states
        "device_value": {"address": a, "dtype": {"int": j}}                        a NUMBER: a tensor of one element
        "device_value": {"address": a, "dtype": {"int": j}, "count": {"int": c}}   a LIST OF NUMBERS: no axis or one
    (`check_function` has taken the key out of the params into the function's own list, each entry with its "param")
    with, optional, "dtypes" (of F32, F64, I32: what the entry reads there; F32 when left out) and "stand" (the number
    the host's checks read in the place of a lent value; the param's default when left out, and one of the two is a
    finite number that passes the param's own checks). When a device Session gives a tensor for the param, the call
    writes the tensor's device address into address a, its dtype word (the dtype's code with the device bit) into int j
    and its element count into int c; the entry's kernel reads the word there. Given a number, the three stay 0 and the
    entry reads the param's packed word as before.
      - a NUMBER is a param of type "number" whose "value" has "float", packed as one float, never truncated: `a` is a
        free address of the request.
      - a LIST is a param of type "number_list", or a union with an "array" form (a solver's args), packed by address:
        `a` is that same address (the tensor's words take the place of the host list), and `c` may be the int its
        "aux_counts" entry already names. The host's reader is given the stand-in as one number for a tensor of no
        axis and as an array of as many elements for one with an axis, so the param's own words (a union's form word, a
        list's count) say what they say for such a value read on the host.
      - WHAT IS REFUSED HERE, AND WHY: any other param. A value that decides a shape or a count on the host (an order, a
        length, a size, a number of steps, a seed, a flag, a word of an enum) is read on the host, because the host sizes
        the answer and plans the launches from it before any kernel runs: a tensor given for it comes home once a call,
        counted in the session's record, and the function's doc says which value that is.
    A descriptor entry of a function served on the gpu."""
    items = f.get("_device_values") or []
    form = "device_value is {\"address\": a, \"dtype\": {\"int\": j}} with, optional, \"count\": {\"int\": c}, \"dtypes\", \"stand\""
    params = {p.get("name"): p for p in f["params"] if isinstance(p, dict)}
    counted = {c.get("address"): c["count"].get("int") for c in f.get("aux_counts") or []
               if isinstance(c, dict) and isinstance(c.get("count"), dict)}
    seen = set()
    for k, v in enumerate(items):
        w = "%s param %s device_value" % (where, v.get("param") if isinstance(v, dict) else k)
        if req.layout != "descriptor" or "gpu" not in (f.get("devices") or []):
            gen.problem(w, "is for a descriptor entry of a function served on the gpu")
            continue
        if not isinstance(v, dict) or not {"param", "address", "dtype"} <= set(v) \
                or not set(v) <= {"param", "address", "dtype", "count", "dtypes", "stand"} \
                or not gen._is_int(v.get("address")) or v["address"] < 0:
            gen.problem(w, form)
            continue
        p = params.get(v["param"])
        if p is None or v["param"] in seen:
            gen.problem(w, "is the key of one param of the function")
            continue
        seen.add(v["param"])
        packs = list(gen.param_packs(p))
        if "count" in v:
            lines = p.get("type") == "number_list" or (p.get("type") == "union" and any(
                isinstance(form, dict) and form.get("accept") == "array" for form in p.get("forms") or []))
            if not lines or packs != [("address", v["address"])]:
                gen.problem(w, "with \"count\": a number_list param, or a union with an \"array\" form (a solver's args), "
                               "packed by address, and \"address\" is that address")
                continue
            if not isinstance(v["count"], dict) or counted.get(v["address"]) != v["count"].get("int"):
                int_target(gen, v["count"], w, req, "device_values[%d] count" % k)
        else:
            if p.get("type") != "number" or p.get("truncate") or "float" not in str(p.get("value", "")).split("|") \
                    or len(packs) != 1 or packs[0][0] != "float":
                gen.problem(w, "names a real number (type \"number\", \"value\" with float, packed as one float, not "
                               "truncated), or with \"count\" a number_list: a value that decides a shape or a count is "
                               "read on the host")
                continue
            req.take("address", v["address"], "device_values[%d]" % k)
        int_target(gen, v["dtype"], w, req, "device_values[%d] dtype" % k)
        dtypes = v.get("dtypes", ["F32"])
        if not isinstance(dtypes, list) or not dtypes or len(set(dtypes)) != len(dtypes) \
                or not all(d in DEVICE_VALUE_DTYPES for d in dtypes):
            gen.problem(w, "dtypes lists %s, each once" % ", ".join(DEVICE_VALUE_DTYPES))
        if device_value_stand(p, v) is None:
            gen.problem(w, "the param has no number default: give \"stand\", a finite number that passes its checks")


def check_dim_select(gen, f, where, req):
    """`dim_select` (p3-f3a N7, W2-GEN): {symbol: {"int": k, "of": [s0, s1]}}: the symbol is s1's value when the
    param packed at int k is nonzero, else s0's (matmul's m with transpose_a)."""
    ds = f.get("dim_select", {})
    kind = "word" if req.layout == "words" else "int"
    symbols = f.get("dims") or {}
    if not isinstance(ds, dict):
        gen.problem(where, "dim_select is {symbol: {\"%s\": k, \"of\": [s0, s1]}}" % kind)
        return
    slots = param_int_slots(gen, f, req)
    for sym, spec in ds.items():
        w = "%s dim_select %s" % (where, sym)
        if sym not in symbols:
            gen.problem(w, "%r is not a symbol of dims" % sym)
        if not isinstance(spec, dict) or set(spec) != {kind, "of"} or not gen._is_int(spec.get(kind)) \
                or not isinstance(spec.get("of"), list) or len(spec["of"]) != 2 \
                or not all(s in symbols and s != sym for s in spec["of"]):
            gen.problem(w, "is {\"%s\": k, \"of\": [two other symbols of dims]}" % kind)
            continue
        if spec[kind] not in slots:
            gen.problem(w, "reads %s %d, which no param packs" % (kind, spec[kind]))


def check_signature_names(gen, f, where):
    """The JSON signature names exactly the arrays and the params (one "*" at most: keyword-only after it). (W2-GEN: a
    `part_of` array is a C-only part of another argument: not in Python's signature, p3-f3a N3.)"""
    sig = f["signature"]
    if not isinstance(sig, list) or not all(isinstance(x, str) for x in sig):
        gen.problem(where, "signature is the Python signature's names in order (\"*\": keyword-only after it)")
        return
    names = [x for x in sig if x != "*"]
    # (lane integ2, misc-b2 W-DIGEST: an "adapter_filled" array or param is C-only too: the adapter fills it from the
    # public argument it names)
    given = [a.get("name") for a in f["arrays"] if isinstance(a, dict) and "part_of" not in a
             and "adapter_filled" not in a] + \
            [p.get("name") for p in f["params"] if isinstance(p, dict) and "adapter_filled" not in p]
    if sig.count("*") > 1 or sorted(names) != sorted(str(x) for x in given) or len(set(names)) != len(names):
        gen.problem(where, "signature %s names other values than the arrays and params" % sig)


IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _split_refs(gen, values, w, names):
    """(plain case values, [(key, ref)]) of a verify form's values: a {"key", "ref"} names a call's "as" or
    "make:<k>"; anything else is a case value."""
    plain, refs = [], []
    if not isinstance(values, list):
        gen.problem(w, "values is a list")
        return plain, refs
    for v in values:
        if isinstance(v, dict) and "ref" in v:
            if set(v) != {"key", "ref"} or not isinstance(v.get("key"), str) or v.get("ref") not in names:
                gen.problem(w, "a reference is {\"key\", \"ref\": an earlier call's \"as\" or \"make:<k>\"}")
            else:
                refs.append((v["key"], v["ref"]))
        elif isinstance(v, dict) and "saved" in v:
            # lane integ2 (misc-a2 W-VERIFY-SAVE): the path of a fitted make saved by the core verify's own save
            if set(v) != {"key", "saved"} or not isinstance(v.get("key"), str) or v.get("saved") not in names:
                gen.problem(w, "a saved make is {\"key\", \"saved\": \"make:<k>\"}")
            else:
                refs.append((v["key"], v["saved"]))
        else:
            plain.append(v)
    check_case_values(gen, plain, w)
    return plain, refs


def check_verify_form(gen, f, v, w):
    """A function's `conformance.verify` (nn1 W9, misc-a W-VERIFY-1; lane wire-gen): states made by name, calls on
    them (a call's output named by "as": a tensor id, a state, a RESULT), then the function's call whose values may
    reference them; its digest the RESULT's or a made state's. Stored as given in conformance.d' X records, read by
    tools/ops/gen_verify_table.py."""
    if not isinstance(v, dict) or not gen._keys(v, VERIFY_FN_KEYS, w):
        if not isinstance(v, dict):
            gen.problem(w, "verify is {\"makes\", \"calls\", \"values\", \"arrays\", \"digest\"}")
        return
    names = set()
    makes = v.get("makes", [])
    if not isinstance(makes, list):
        gen.problem(w, "makes is a list")
        makes = []
    for k, mk in enumerate(makes):
        wm = "%s makes[%d]" % (w, k)
        if not isinstance(mk, dict) or not gen._keys(mk, VERIFY_FN_MAKE_KEYS, wm) \
                or mk.get("estimator") not in _ESTIMATORS or not isinstance(mk.get("construct", {}), dict):
            gen.problem(wm, "a make is {\"estimator\": a schema estimator, \"construct\": {param: value}}")
            continue
        if "construct_of" in mk:
            # lane wire5-gen (leftovers3 W-LO10): another estimator's own verify construct, copied into the make (the
            # stored conformance holds the values; gen_verify_table reads "construct" only)
            of = (_ESTIMATORS.get(mk["construct_of"]) or {}).get("conformance_verify")
            if "construct" in mk or not isinstance(of, dict) or not isinstance(of.get("construct"), dict):
                gen.problem(wm, "construct_of names an estimator whose conformance_verify has a \"construct\", and "
                                "replaces construct")
                continue
            mk["construct"] = dict(of["construct"])
            del mk["construct_of"]
        if ("fit" in mk or "fit_arrays" in mk) and (mk.get("fit") is not True or not mk.get("fit_arrays")):
            gen.problem(wm, "fit takes true, with \"fit_arrays\" (case arrays X and y the make is fitted on)")
        elif "fit_arrays" in mk:
            check_case_arrays(gen, mk["fit_arrays"], wm)
        names.add("make:%d" % k)
    skip = v.get("skip_fields", [])
    outputs = [o.get("name") for o in f["outputs"] if isinstance(o, dict)]
    if not isinstance(skip, list) or not all(x in outputs for x in skip):
        gen.problem(w, "skip_fields lists outputs of %s left out of the digest" % f.get("name"))
    for k, call in enumerate(v.get("calls", []) if isinstance(v.get("calls", []), list) else []):
        wc = "%s calls[%d]" % (w, k)
        if not isinstance(call, dict) or not gen._keys(call, VERIFY_FN_CALL_KEYS, wc) \
                or not gen._is_int(call.get("on")) or not 0 <= call["on"] < len(makes) \
                or not isinstance(call.get("method"), str):
            gen.problem(wc, "a call is {\"on\": a make's index, \"method\", \"values\", \"arrays\", \"as\"}")
            continue
        est = _ESTIMATORS.get(makes[call["on"]].get("estimator"), {})
        if call["method"] not in [m.get("name") for m in est.get("methods", []) if isinstance(m, dict)]:
            gen.problem(wc, "method %r is no method of %s" % (call["method"], est.get("name")))
        _split_refs(gen, call.get("values", []), wc, names)
        check_case_arrays(gen, call.get("arrays", []), wc)
        if "as" in call:
            if not isinstance(call["as"], str) or not IDENT_RE.match(call["as"]) or call["as"] in names:
                gen.problem(wc, "as is a new identifier naming the call's output")
            else:
                names.add(call["as"])
    plain, refs = _split_refs(gen, v.get("values", []), w, names)
    params = {p.get("name") for p in f["params"] if isinstance(p, dict)}
    for key, _ref in refs:
        if key not in params:
            gen.problem(w, "the reference's key %r is no param of %s" % (key, f.get("name")))
    check_case_arrays(gen, v.get("arrays", []), w)
    digest = v.get("digest", "result")
    if digest != "result" and digest not in {n for n in names if n.startswith("make:")}:
        gen.problem(w, "digest is \"result\" or \"make:<k>\"")
    if v.get("column", "any") not in CASE_COLUMNS:
        gen.problem(w, "column is %s" % " / ".join(CASE_COLUMNS))
    # lane wire5-gen (leftovers3 W-LO10)
    files = v.get("files", [])
    if not isinstance(files, list) or not all(isinstance(x, dict) and set(x) == {"name", "text"}
                                              and isinstance(x["name"], str) and x["name"] and "/" not in x["name"]
                                              and isinstance(x["text"], str) for x in files):
        gen.problem(w, "files is [{\"name\": a file name in the lane's directory, \"text\": its text}]")
    state_fields = v.get("state_fields", [])
    if not isinstance(state_fields, list) or not all(x in outputs for x in state_fields):
        gen.problem(w, "state_fields lists outputs of %s that are STATES" % f.get("name"))
    after = v.get("after")
    if after is not None:
        if not state_fields or not isinstance(after, list) or not after:
            gen.problem(w, "after is a nonempty list of calls run on the state_fields' state")
        else:
            seen = set()
            digests = 0
            for k, call in enumerate(after):
                wc = "%s after[%d]" % (w, k)
                if not isinstance(call, dict) or not gen._keys(call, VERIFY_FN_AFTER_KEYS, wc) \
                        or not isinstance(call.get("method"), str):
                    gen.problem(wc, "an after call is {\"on\": -1 or \"$name\", \"method\", \"values\", \"as\", "
                                    "\"digest\"}")
                    continue
                on = call.get("on", -1)
                if not (on == -1 or (isinstance(on, str) and on in seen)):
                    gen.problem(wc, "on is -1 (the state) or an earlier after call's \"as\"")
                if isinstance(call.get("as"), str):
                    seen.add(call["as"])
                if call.get("digest"):
                    digests += 1
            if digests != 1:
                gen.problem(w, "exactly one after call has \"digest\": true")


def check_result_class(gen, f, rc, w):
    """lane wire-gen (WIRE_WAVE1_CONTRACT.md G0: ONE form, misc-b's string spelling respelled): {"name": the Python class
    of the RESULT (an identifier), "doc", "fields": the RESULT fields it carries (a list of
    output names, or {attribute: output} when Python's names differ), "parts": [{"attribute", "class", "doc", "fields"}]
    (a nested object of named fields: osqp's results.info), "note"}. The function keeps every visible output in the
    RESULT (result_object or entry_result)."""
    if not isinstance(rc, dict) or not gen._keys(rc, RESULT_CLASS_KEYS, w):
        if not isinstance(rc, dict):
            gen.problem(w, "result_class is {\"name\": <Python class>, \"doc\", \"fields\", \"parts\"}")
        return
    if not isinstance(rc.get("name"), str) or not IDENT_RE.match(rc["name"]):
        gen.problem(w, "name is the Python class's name (an identifier)")
    for key in ("doc", "note"):
        if key in rc and not isinstance(rc[key], str):
            gen.problem(w, "%s is text" % key)
    if not (f.get("result_object") or f.get("entry_result")):
        gen.problem(w, "a result_class names the class of the RESULT: give result_object or entry_result")
    outs = [o.get("name") for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
    if "when" in rc and rc["when"] not in [o.get("name") for o in f["outputs"]
                                           if isinstance(o, dict) and o.get("entry_omits") is True]:
        gen.problem(w, "when names an entry_omits output of %s" % f.get("name"))

    def fields_ok(fields):
        if isinstance(fields, list):
            return all(isinstance(x, str) for x in fields)
        if isinstance(fields, dict):
            return all(isinstance(k, str) and IDENT_RE.match(k) and isinstance(v, str) for k, v in fields.items())
        return False

    def fields_outputs(fields):
        return list(fields.values()) if isinstance(fields, dict) else list(fields)

    if "fields" in rc:
        if not fields_ok(rc["fields"]):
            gen.problem(w, "fields is a list of RESULT field names, or {attribute: field}")
        else:
            for x in fields_outputs(rc["fields"]):
                if x not in outs:
                    gen.problem(w, "field %r is no visible output of %s" % (x, f.get("name")))
    for k, part in enumerate(rc.get("parts") or []):
        wp = "%s parts[%d]" % (w, k)
        if not isinstance(part, dict) or not gen._keys(part, RESULT_PART_KEYS, wp):
            if not isinstance(part, dict):
                gen.problem(wp, "a part is {\"attribute\", \"class\", \"doc\", \"fields\"}")
            continue
        if not isinstance(part.get("attribute"), str) or not IDENT_RE.match(part["attribute"]) \
                or not isinstance(part.get("class"), str) or not IDENT_RE.match(part["class"]):
            gen.problem(wp, "attribute and class are identifiers")
        if not fields_ok(part.get("fields")):
            gen.problem(wp, "fields is a list of RESULT field names, or {attribute: field}")
        else:
            for x in fields_outputs(part["fields"]):
                if x not in outs:
                    gen.problem(wp, "field %r is no visible output of %s" % (x, f.get("name")))
    if "parts" in rc and not isinstance(rc["parts"], list):
        gen.problem(w, "parts is a list")


def check_conformance(gen, f, where):
    c = f["conformance"]
    w = where + " conformance"
    if not gen._keys(c, CONFORMANCE_KEYS, w):
        return
    if "verify_none" in c and (not isinstance(c["verify_none"], str) or not c["verify_none"].strip()
                               or "\n" in c["verify_none"] or not c["verify_none"].endswith(".")):
        gen.problem(w, "verify_none is the one sentence (ending with a period) why the core verify has no lane for it")
    if "verify" in c:
        if "verify_none" in c:
            gen.problem(w, "verify and verify_none: one of them")
        check_verify_form(gen, f, c["verify"], w + " verify")
    if "refusal" in c:
        r = c["refusal"]
        if gen._keys(r, REFUSAL_KEYS, w + " refusal"):
            names = [p.get("name") for p in f["params"] if isinstance(p, dict)]
            if r.get("param") not in names:
                gen.problem(w, "refusal.param names a param of the function")
            if r.get("kind") not in ("int", "float", "bool", "str", "None"):
                gen.problem(w, "refusal.kind is int / float / bool / str / None")
            if not isinstance(r.get("text"), str) or not r["text"]:
                gen.problem(w, "refusal.text is the exact refusal (from the Python function's source)")


# ---- the params' estimator form (F0 CONTRACT DEVIATIONS 2)


def float_reading(p):
    """Does the param pack a float (its float64 bits) rather than an integer's bits into a {"word": k} target?"""
    parts = set(str(p.get("value", "")).split("|"))
    return p.get("type") == "number" and "float" in parts and not p.get("truncate")


def estimator_pack(p, req):
    """The estimator pack of a function param's request target (F0): int -> word_bits k, float -> word ints + k,
    word -> word_bits / word (its reading), address -> aux k."""
    packs = []
    for kind, index in [next(iter(x.items())) for x in ([p["pack"]] if isinstance(p.get("pack"), dict) else [])]:
        if kind == "int":
            packs.append({"word_bits": index})
        elif kind == "float":
            packs.append({"word": req["ints"] + index})
        elif kind == "word":
            packs.append({"word": index} if float_reading(p) else {"word_bits": index})
        else:
            packs.append({"aux": index})
    return packs[0] if packs else None


def param_words(req):
    """The SchemaEstimator's word count: ints + floats (descriptor) or words (F0 `function_plan_make`)."""
    return req["ints"] + (req["floats"] if req["layout"] == "descriptor" else 0)


# ---- the manifest entry (written into capi/mojolearn_api.json "functions" by gen_member_schema.py)


def manifest_function(gen, f):
    """The adapter-facing view of a function (spec 4.5 and F0: name, params, arrays with dtypes / rank / optional,
    the VISIBLE outputs with kind / dtype / rank, devices, modes, takes_estimator, result_object); no text but the
    docs, no word number."""
    by_name = {p["name"]: p for p in f["params"]}
    arrays = {a["name"]: a for a in f["arrays"]}
    signature = []
    keyword_only = False
    params = []
    for name in f["signature"]:
        if name == "*":
            keyword_only = True
            continue
        if name in by_name:
            entry = gen.manifest_param(by_name[name], keyword_only)
            form = estimator_text(by_name[name])
            if form is not None and any(isinstance(t, dict) and t.get("param") == name for t in f.get("texts") or []):
                # lm1 G7 (lane wire-gen): an estimator param that also takes a TEXT (a path, a record's JSON) or a
                # TEXTS pair: the adapter passes the language's str / (str, str) as that value
                entry["text_forms"] = ["text"] if form == "text" else ["text", "texts"]
            if by_name[name].get("json_text"):
                entry["json_text"] = True  # misc-b W4: the adapter lends json.dumps(value) (once, at the call)
            if by_name[name].get("lent_text"):
                entry["lent_text"] = True  # lane integ2 (nn2b2 W2): an int beyond int64 is lent as its decimal text
            if by_name[name].get("ints_exact"):
                # lane wire5-gen (leftovers3 W-LO12): a list of ints only is sent as INTEGERS, any float item NUMBERS
                entry["ints_exact"] = True
            if isinstance(by_name[name].get("python_tuple"), dict):
                entry["python_tuple"] = dict(by_name[name]["python_tuple"])  # parity-classic W8 (lane parity)
            params.append(entry)
        signature.append({"name": name, "array": name in arrays, "keyword_only": keyword_only})
    for p in f["params"]:
        if "adapter_filled" in p:
            # lane integ2 (misc-b2 W-DIGEST): a C-only param the adapter fills from the public argument it names
            entry = gen.manifest_param(p, True)
            entry["adapter_filled"] = p["adapter_filled"]
            params.append(entry)
    out = {"name": f["name"], "module": f["_module"], "path": f["_path"], "doc": f["doc"],
            "devices": list(f["devices"]), "modes": list(f["modes"]), "c_pending": f.get("c_pending"),
            "signature": signature, "params": params,
            "arrays": [manifest_array(a) for a in f["arrays"]],
            "outputs": [manifest_output(gen, f, o) for o in f["outputs"] if not o.get("hidden")],
            "takes_estimator": bool(f.get("takes_estimator")), "result_object": bool(f.get("result_object")),
            # W2-GEN (audit-p3-f3b SN2): every visible output is a field of the RESULT the entry mints
            "entry_result": bool(f.get("entry_result")),
            "fixture": f.get("fixture")}
    # lane wire-gen (WIRE_WAVE1_CONTRACT.md G2 "Function entry"): the Python class of the RESULT (its note left out),
    # the names Python requires, and a class's static method ("Class.method": the class it is laid out on)
    if "result_class" in f:
        out["result_class"] = {k: v for k, v in f["result_class"].items() if k != "note"}
    if "python_required" in f:
        out["python_required"] = list(f["python_required"])
    if "python_pair" in f:
        out["python_pair"] = {k: list(v) for k, v in f["python_pair"].items()}  # lack-b2 W7 (lane wire-gen2)
    for key in ("python_kwargs_to", "returns_param", "python_result", "python_zip", "python_gather", "undefined_returns",
                "python_dict_data", "python_bunch", "python_class", "python_record_class",
                "python_kept", "python_unpack",  # (lane owed-py: these two)
                "python_holds", "python_held",  # (lane w1437)
                "python_in_place", "python_frame",  # (lane w818)
                "python_second", "python_carry", "python_grows",  # (lane w844)
                "python_masked",  # (lane w1241)
                "python_given", "python_object_field"):  # (lane w813)
        if key in f:
            out[key] = dict(f[key]) if isinstance(f[key], dict) else f[key]  # lane parity-wiring (manifest only)
    if f.get("unknown_text"):
        # lane owed-py (audit fix-py-conf: clip_grad_norm_'s bogus= was refused in Python's words): the core refuses
        # an unknown keyword of this function in its own words, so an adapter whose language refuses unknown keywords
        # itself sends them to the core instead (Python: **kwargs passed on as named values)
        out["core_unknown"] = True
    for key in ("repeatable", "elementwise", "batched"):  # lane w1260, w1301: what the function declares (the catalog's facets read them)
        if f.get(key):
            out[key] = True
    if "." in f["name"]:
        out["method_of"] = f["name"].split(".")[0]
    if f.get("_frozen"):
        # lane w656 (T9): {"holds": the names the module's frozen object holds, "doc": its doc line} (FILE_KEYS'
        # "frozen"); the function is a method of that object, called with them
        out["frozen"] = {"holds": list(f["_frozen"]["holds"]), "doc": f["_frozen"]["doc"]}
    return out


def output_exists_for(gen, f, o):
    """{"param", "values"}: the values of the ONE yes-or-no or enumerated argument for which an output with a "when"
    exists (return_predecessors: [True]; output: ["ba"]), read from the int that argument packs; None where the
    condition is another's (a number, a union form, an enumerated argument whose default None is spelled nowhere).
    Manifest only: a typed signature says the answer's form per value (adapter_templates/python_stubs.py)."""
    when = o.get("when")
    if not isinstance(when, dict):
        return None
    slot = next(((kind, when[kind]) for kind in ("int", "word") if kind in when), None)
    p = next((p for p in f["params"] if isinstance(p, dict) and gen.param_packs(p) == [slot]), None)
    if p is None:
        return None
    if p.get("type") == "truthy":
        codes = {False: 0, True: 1}
    elif p.get("type") == "enum" and p.get("default") in (p.get("spellings") or {}):
        codes = p["spellings"]
    else:
        return None
    equal = "equals" in when
    wanted = when["equals"] if equal else when["not"]
    return {"param": p["name"], "values": [v for v, code in codes.items() if (code == wanted) == equal]}


def manifest_output(gen, f, o):
    """An output's manifest entry (W2-GEN: the entry / list / per-item / sparse / count-axis / shape-of / positions
    marks the adapters read; rank "any" when the call decides it)."""
    out = {"name": o["name"], "kind": o["kind"], "dtype": o["dtype"], "shape": o.get("shape"),
           "rank": output_rank(o), "conditional": "when" in o or o.get("entry_omits") is True}
    if o.get("doc"):
        out["doc"] = o["doc"]  # (lane w846) the output's user text, as a method's output carries it
    if o.get("entry_omits") is True:
        # lane owed-py: an adapter reads "@present" for it (the entry decides it; the sizing cannot)
        out["entry_omits"] = True
    exists_for = output_exists_for(gen, f, o)
    if exists_for:
        out["exists_for"] = exists_for
    siblings = {x.get("name"): x.get("doc") for x in f.get("outputs") or [] if isinstance(x, dict)}
    mark = conformance_cases().nonfinite_mark(o.get("doc"), siblings)
    if mark is not None:
        # (2026-12-15) the output's doc states it may hold NaN or an infinity: no generated expectation judges it
        # finite (tools/ops/conformance_cases.py `_output_expect`); "constant_feature" where the doc states NaN only for
        # a constant feature: judged finite on a call whose X shows no constant tested column; manifest only
        out["nonfinite"] = mark
    if "text" in o:
        out["text"] = o["text"]  # lane P3-F9 SN 5: how an adapter decodes a U8 output's bytes ("json")
    for key in ("entry", "list", "sparse", "positions"):
        if o.get(key):
            out[key] = True
    if "per_item" in o:
        out["per_item"] = o["per_item"]
    for key in ("count_axis", "shape_of", "tail_of", "lead_of"):  # (lane thin5-core: tail_of; lane w649: lead_of)
        if key in o:
            out[key] = o[key]
    if o["kind"] == "array" and isinstance(o.get("bound"), str):
        # (2026-12-15) an array output's rows over its shape's first symbol ("m + 1": read_smiles' atom_ptr; "m // 2 +
        # 1": rfft), as core/function_call.mojo `function_output_shape` sizes it: the generated expectations read its
        # extent from it (tools/ops/conformance_cases.py `_bound_rows`); manifest only
        out["bound"] = o["bound"]
    if "dtype_follows" in o:
        out["dtype_follows"] = o["dtype_follows"]["array"]  # lane wire6: the adapter allocates the product in its dtype
    if o["kind"] == "state":
        # lane wire-gen (D3): the new state's family and class (the adapter wraps the handle as that class's object)
        out["family"] = o["family"]
        out["kind_name"] = o["kind_name"]
    # lane parity-wiring (plan.container_of): the container the output is presented in, and the lengths cutting it
    for key in ("container", "item_types", "container_rows", "split_by", "split_minus",
                # lane wiring-core (manifest only)
                "split_ends", "state_family", "python_in", "python_fields", "none_when_result", "result_word",
                "optional", "given_param", "python_nested", "python_namedtuple",
                "python_hidden",  # lane owed-py
                "python_one",  # a state_family output of one row: Python's one object (host_model's model)
                # lane core11: how the core answers it (no adapter decides it; documentation for the templates)
                "one_item_itself", "digest"):
        if key in o:
            out[key] = list(o[key]) if isinstance(o[key], list) else o[key]
    if nested_container(o):
        # lane thin6-core (item 1): the core answers this output nested (core/function_call.mojo `_contain_outputs`: a
        # container, a split output's tuple parts, a mapping by name); every adapter reads it with its one nested
        # reader by the output's name, gives it no dst and wraps nothing (plan.output_plan "nested")
        out["core_nested"] = True
    if "handle_of" in o:
        out["handle_family"] = gen.family_of(o["handle_of"])  # lane wiring-core (G18 W4): the state's family number
    # an output whose lengths cut another (split_by) is that output's layout, not a public result of its own
    if any(isinstance(x, dict) and x.get("split_by") == o["name"] for x in f["outputs"]):
        out["split_lengths"] = True
    # lane wiring-core: an output that is another's state families, or another's None word, is that output's layout
    if any(isinstance(x, dict) and (x.get("state_family") == o["name"] or x.get("result_word") == o["name"])
           for x in f["outputs"]):
        out["layout_of"] = True
    return out


def manifest_array(a):
    """An array's manifest entry: its rank an int 0 .. RANK_MAX, or [1, 2] for "[n] or [n,k]" (the NN surface's
    C54 form: docs/plans/C_LIBRARY_NN_SURFACE.md), [2, 3] for "[a,b] or [a,b,c]", "any" for "[...]" (W2-GEN),
    `inplace` (the call writes the caller's buffer) and the dtypes the core casts (`cast_from`, default all four when
    `cast` is given); W2-GEN: the ARRAY LIST marks, the sparse rule, none_positional, part_of."""
    rank = shape_dims(a["shape"])[0]
    out = {"name": a["name"], "role": a["role"], "dtypes": list(a["dtypes"]), "cast": a.get("cast"),
           "cast_from": list(a.get("cast_from", MEMBER_DTYPES)) if "cast" in a else [],
           "shape": a["shape"],
           # (audit doors-data I: "[n,...]" is "any" to an adapter, which passes the array at its own rank)
           "rank": {RANK_1_OR_2: [1, 2], RANK_2_OR_3: [2, 3], RANK_ANY: "any", RANK_LEAD: "any"}.get(rank, rank),
           "optional": bool(a.get("optional")), "inplace": bool(a.get("inplace")),
           # audit-p3-f9 SN A3: R / Julia / Fortran-order callers pass their native matrices with no copy
           "order": a.get("order", "C")}
    if a.get("doc"):
        out["doc"] = a["doc"]  # (lane w846) the array's user text, as a method's array carries it
    if a.get("any_rank"):
        out["any_rank"] = True
    if a.get("fold_tail"):
        # lane thin5-core (D3): any rank 2 .. 8, the core folds the axes past the second (an adapter passes it as held)
        out["fold_tail"] = True
        out["rank"] = "any"
    if a.get("list"):
        out["list"] = True
        out["named"] = bool(a.get("named"))
        out["same_rows"] = a.get("same_rows", True)
        out["min_items"] = a.get("min_items", 1)
        if a.get("or_array"):
            out["or_array"] = True
        if "max_items" in a:
            out["max_items"] = a["max_items"]
    if "sparse" in a:
        out["sparse"] = dict(a["sparse"])
    if a.get("none_positional"):
        out["none_positional"] = True
    if a.get("or_number"):
        out["or_number"] = True  # (an adapter: its named number, or the array)
    if a.get("by_name"):
        out["by_name"] = True  # (C++ and Go: no positional argument)
    if a.get("positions"):
        out["positions"] = True  # (2026-12-16) row positions the caller gives, in its index base; the core takes them
    if a.get("positions_none"):
        out["positions_none"] = True  # (w408a) -1 kept as "no position" in every base
    if "adapter_filled" in a:
        out["adapter_filled"] = a["adapter_filled"]  # lane integ2 (misc-b2 W-DIGEST): filled from that argument
    if "default_python" in a:
        out["default_python"] = a["default_python"]  # an adapter passes nothing for it: the C default is Python's
    if "part_of" in a:
        out["part_of"] = a["part_of"]
    if "mask_of" in a:
        out["mask_of"] = a["mask_of"]  # (lane w1241)
    if "python_tuple" in a:
        out["python_tuple"] = dict(a["python_tuple"])  # p1b2 W-TUPLE (lane wire-gen2): item of a Python tuple
    if "python_shards" in a:
        out["python_shards"] = dict(a["python_shards"])  # lane old-python-core r2 F2: a list of shards of arrays
    for key in ("as_bytes", "as_bytes_text", "none_item_text", "from_result"):
        if key in a:
            out[key] = a[key]  # lane parity-wiring round 2 (layout forms of an array argument)
    if a.get("python_list") is True:
        out["python_list"] = True  # lane deleted-api-audit: one positional list in Python, not *args
    if a.get("python_one_alone") is True:
        out["python_one_alone"] = True  # audit w1235a: SciPy's args
    if a.get("overwrite") is True:
        # lane w682b: an in-place array the entry writes whole and never reads (nn.init's tensor): an adapter whose
        # language never lends the caller's own array (R, MATLAB, Lean) lends a fresh buffer of its shape and type
        # with nothing copied in; any other in-place array is copied in once
        out["overwrite"] = True
    return out


def output_rank(o):
    if o["kind"] == "scalar":
        return 0
    if o["kind"] == "state":
        return 1  # lane wire-gen (D3): the field [family, handle], two int64 words
    if o.get("shape") is None:
        # (W2-GEN: an entry output with no shape, or a shape_of output: its rank is the call's)
        # (and a per_item output's: its item's rank)
        return "any" if o.get("entry") or "shape_of" in o or "per_item" in o else 1
    if FIXED_SHAPE_RE.match(o["shape"]):
        return 1  # lane GENFIX: "[k]", a fixed-length vector
    rank = shape_dims(o["shape"])[0]
    return "any" if rank == RANK_ANY else rank


# ---- THE TABLE (core/function_schema_table.mojo; F0 SHARED NEEDS "R2")

#: the dtype mask words of core/function_call.mojo (F0's, named by a layout's statements, never declared here; their
#: VALUES are read from that module when the statements are packed: `FunctionPacking.names`. Lane w55-fn-verify-tables,
#: 2026-12-13: the statement table's HEAD and `function_imports`, which imported the words a table named, are deleted
#: with the statement table; a word core/function_call.mojo does not declare is refused when its statement is packed)
ARRAY_DTYPE_NAMES = {"F32": "FUNCTION_DTYPE_F32", "F64": "FUNCTION_DTYPE_F64", "I32": "FUNCTION_DTYPE_I32",
                     "I64": "FUNCTION_DTYPE_I64", "labels": "FUNCTION_DTYPE_LABELS", "U8": "FUNCTION_DTYPE_U8",
                     "text": "FUNCTION_DTYPE_TEXT", "BF16": "FUNCTION_DTYPE_BF16", "U32": "FUNCTION_DTYPE_U32",
                     "I8": "FUNCTION_DTYPE_I8", "C64": "FUNCTION_DTYPE_C64", "C128": "FUNCTION_DTYPE_C128",
                     "F16": "FUNCTION_DTYPE_F16",  # (genfix: core/function_call.mojo declares it, 8192)
                     # lane wiring-rows (parity-main G08 W8): cast sources only (core/function_call.mojo declares them)
                     "I16": "FUNCTION_DTYPE_I16", "U16": "FUNCTION_DTYPE_U16", "U64": "FUNCTION_DTYPE_U64",
                     "BOOL": "FUNCTION_DTYPE_BOOL",  # (audit doors-data I)
                     "DATETIME_NS": "FUNCTION_DTYPE_DATETIME_NS",  # (lane caps2-core)
                     "DATETIME": "FUNCTION_DTYPE_DATETIME"}  # (lane w8-core: any unit, kept)


def array_mask(dtypes):
    """An array's dtypes as F0's mask expression ("FUNCTION_DTYPE_F64 | FUNCTION_DTYPE_LABELS")."""
    return " | ".join(ARRAY_DTYPE_NAMES[d] for d in dtypes)


def bits_value(gen, value):
    """A fixed int word's value as F0 reads it: the float64 bitcast of its Int64."""
    return "bitcast[DType.float64](Int64(%d))" % int(value)


def params_lines(gen, i, f, texts):
    req = f["_request"]
    e = dict(as_estimator(f), name="FN_%s" % path_name(gen, f))
    # lane schema-compact: the owner word of the kind-text slots is the name the SchemaEstimator below is built with
    # (its e.name), never the constant-name prefix above (gen_member_schema.py `mojo_param`, `Texts.kind`)
    e["_mojo_name"] = f["name"]
    e["_conds"] = []
    out = ["", "", "def _params_%d() -> SchemaEstimator:" % i,
           '    """%s: its params (core/schema/functions/%s)."""' % (f["_path"], f["_file"]),
           "    var e = SchemaEstimator(%s, -1, 0, %d)" % (gen.mojo_str(f["name"]), param_words(req)),
           # "" (C_LIBRARY_PASS3_SPEC.md 9.3, orchestrator's call): the reader's own key words then read as a
           # function's ("r2_score() ..."), never "r2_score.r2_score() ..."; F0 checks keys itself first
           '    e.function = String("")',
           "    e.devices = %d" % gen.mask_of(f["devices"], gen.DEVICE_BITS),
           "    e.modes = %d" % gen.mask_of(f["modes"], gen.MODE_BITS)]
    if not gen.tree_params_of(f["params"]):
        # lane wire5-gen (WIRE_MOVE_CONTRACT.md A4, the CARE flag): no json_text / dict-lift / grid param, so the
        # function call skips the TREE pass
        out.append("    e.tree_params = False")
    if gen.unknown_text_line("e", f):
        out.append(gen.unknown_text_line("e", f))  # lane core9: the function's own unknown-keyword words
    fixed = []
    for x in f.get("fixed", []):
        kind = next(k for k in ("int", "float", "word") if k in x)
        if kind == "float":
            fixed.append((req["ints"] + x["float"], gen.mojo_float(x["value"])))
        elif kind == "word" and not gen._is_int(x["value"]):
            fixed.append((x["word"], gen.mojo_float(x["value"])))
        else:
            fixed.append((x[kind], bits_value(gen, x["value"])))
    for index, shown in sorted(fixed):
        out.append("    e.fixed_index.append(%d)" % index)
        out.append("    e.fixed_value.append(%s)" % shown)
    if "mode_word" in f:
        mw = f["mode_word"]
        out += ["    e.mode_word = %d" % mw.get("int", mw.get("word")),
                "    e.mode_identical = %s" % bits_value(gen, mw["identical"]),
                "    e.mode_fast = %s" % bits_value(gen, mw["fast"])]
    body = []
    # lane leftovers-a (rt-classical X): the params before "*" in the Python signature are positional; a missing one
    # is refused as "missing ... required positional argument" (cross_val_score(estimator, X, y, *, ...))
    sig = f.get("signature") or []
    before_star = set(sig[:sig.index("*")]) if "*" in sig else set(sig)
    for j, p in enumerate(f["params"]):
        body.append("    # %s" % p["name"])
        q = dict(p)
        if p["name"] in before_star:
            q["_positional"] = True
        if f.get("undefined_returns") == p["name"]:
            q["undefined_any"] = True  # lane core10 (mechanism 5): any value; no number reads as the default NaN
        pack = estimator_pack(p, req)
        if pack is None:
            q.pop("pack", None)
        else:
            q["pack"] = pack
        gen.mojo_param(body, q, "p%d" % j, e, j, texts, "e.params", [])
    gen.emit_cond_table(out, e)
    out += body
    out.append("    return e^")
    return out


def signature_star(f):
    """The ARRAY LIST the reference takes as *args (train_test_split(*arrays)), or None: the rule of
    adapter_templates/python_template.py `star_list`, on the schema row."""
    arrays = {a["name"]: a for a in f["arrays"]}
    names = f["signature"][:f["signature"].index("*")] if "*" in f["signature"] else f["signature"]
    a = arrays.get(names[-1]) if names else None
    if a is None or not a.get("list") or any(a.get(k) for k in ("part_of", "python_shards", "python_list", "or_array",
                                                               "inplace")):
        return None
    if a.get("named") and not any(o.get("per_item") == a["name"] and o.get("one_item_itself") for o in f["outputs"]):
        return None
    return a["name"]


def signature_text(f):
    """THE SIGNATURE THE CORE BINDS A CALL'S ARGUMENTS BY (lane w885; FunctionLayout.signature, read by
    autograd/function_bind.mojo `fn_signature`, whose module note is the grammar): "arguments;answer;dropped;given".

    arguments  the names in the reference's order, "," between them, "*" where the rest are keyword-only:
               n            a value                    @x   an array           @+x  a list of arrays
               @|x          one array or a tuple of them                       @&x  arrays by name (a mapping)
               @*x          every array left, positional (*arrays)             >x   the dst of an output (out=)
               >@x, >@+x    an ARRAY, or a list of them, that the function writes in place (lane w998: torch.nn.init's
                            tensor, clip_grad_norm_'s gradients, an out= that is an array of the call)
               (b:@lo:@hi   one argument whose items are the C names after it; (?c:.. it may be its first item alone;
                            (!w:.. one value given alone is every item; %p:n a list of lists of arrays, n their counts
               -x, -@x      a C name that is no argument of the reference's (taken by name)
               ~p:Class     any other keyword is one of a Class made for parameter p
    answer     the outputs the answer unpacks into, when they are not all of them (a tuple-bunch result)
    dropped    the outputs the reference's answer leaves out
    given      name=param: an object given as argument `name` goes as `param`; name~param: a text does; name^array: an
               object that stands for the array it holds does (minimize's hess=BFGS(): hess_strategy)
    states     (lane w998) a FIFTH part, only for a function that has one: the visible outputs that are states (kind
               "state", or "handle_of"), which a Session's function node answers as states of the session"""
    arrays = {a["name"]: a for a in f["arrays"]}
    params = {p["name"]: p for p in f["params"]}
    by_key = f["python_dict_data"]["array"] if isinstance(f.get("python_dict_data"), dict) else None

    def core(name):
        a = arrays.get(name)
        if a is None:
            return name
        if a.get("named") or name == by_key:
            return "@&" + name
        if a.get("or_array"):
            return "@|" + name
        return ("@+" if a.get("list") else "@") + name

    items = {}  # a C name that is an item of one argument: (the argument, the item's place)
    alone = {}
    for name, pair in (f.get("python_pair") or {}).items():
        for k, n in enumerate(pair):
            items[n] = (name, k)
    for x in list(f["arrays"]) + list(f["params"]):
        t = x.get("python_tuple")
        if isinstance(t, dict):
            items[x["name"]] = (t["param"], t["item"])
            if t.get("alone"):
                alone[t["param"]] = "!" if t["alone"] == "each" else "?"
    star = signature_star(f)
    kwds = f.get("python_kwargs_to") if isinstance(f.get("python_kwargs_to"), dict) else {}
    out, placed, met = [], set(), set()
    for name in f["signature"]:
        if name == "*":
            out.append("*")
            continue
        if name not in arrays and name not in params:
            continue
        placed.add(name)
        shards = arrays.get(name, {}).get("python_shards")
        if arrays.get(name, {}).get("part_of") or name == kwds.get("param"):
            placed.discard(name)
        elif arrays.get(name, {}).get("inplace"):
            # lane w998: an ARRAY the function writes in place (torch.nn.init's tensor, clip_grad_norm_'s gradients, an
            # out= that is an array of the call), told from the dst of an output: a Session writes a tensor given there
            # (autograd/function_bind.mojo `_put_written`)
            out.append((">@+" if arrays[name].get("list") else ">@") + name)
        elif params.get(name, {}).get("dst_of"):
            out.append(">" + name)
        elif name == star:
            out.append("@*" + name)
        elif isinstance(shards, dict):
            out.append("%%%s:%s" % (name, shards["counts"]))
            placed.add(shards["counts"])
        elif name in items:
            whole = items[name][0]
            if whole not in met:
                met.add(whole)
                parts = sorted((k, n) for n, (w, k) in items.items() if w == whole)
                out.append("(%s%s:%s" % (alone.get(whole, ""), whole, ":".join(core(n) for _, n in parts)))
        else:
            out.append(core(name))
    counts = {a["python_shards"]["counts"] for a in f["arrays"] if isinstance(a.get("python_shards"), dict)}
    out = [t for t in out if t not in counts]
    for name in list(arrays) + list(params):
        if name not in placed and name not in items and name != kwds.get("param"):
            out.append("-" + core(name))
    if kwds:
        out.append("~%s:%s" % (kwds["param"], kwds["class"]))
    bunch = f.get("python_bunch") if isinstance(f.get("python_bunch"), dict) else {}
    words = {o["result_word"] for o in f["outputs"] if isinstance(o.get("result_word"), str)}
    dropped = [o["name"] for o in f["outputs"] if not o.get("hidden") and (o.get("python_hidden") or o["name"] in words)]
    given = []
    for name, how in (f.get("python_given") or {}).items():
        for key, mark in (("state", "="), ("text", "~"), ("array", "^")):
            if how.get(key):
                given.append("%s%s%s" % (name, mark, how[key]))
    # (lane w1362: a bunch that is one "list", tensor_train's, is the output itself: no tuple of a Session's either)
    parts = [",".join(out), "" if bunch.get("list") else ",".join(bunch.get("tuple") or []), ",".join(dropped), ",".join(given)]
    # lane w998: a fifth part, only for a function that has one: the visible outputs that are STATES (kind "state":
    # import_model's program; "handle_of": check_cv's splitter, a state answered as a number). A Session's function node
    # answers each as a state of the session (autograd/function_node.mojo `fn_plan_build`); the kind word of
    # mojolearn_function_output says neither
    states = [o["name"] for o in f["outputs"] if not o.get("hidden") and (o["kind"] == "state" or "handle_of" in o)]
    if states:
        parts.append(",".join(states))
    return ";".join(parts)


def layout_lines(gen, i, f, abi, texts):
    req = f["_request"]
    dims = list((f.get("dims") or {}).keys())
    tname = "SCHEMA_TEXT_FN_%s" % path_name(gen, f)
    out = ["", "", "def _layout_%d() -> FunctionLayout:" % i,
           '    """%s: its call layout (core/schema/functions/%s)."""' % (f["_path"], f["_file"]),
           "    var lay = FunctionLayout(String(%s), String(%s), String(%s), %d, %d, %d, %d, %d)" % (
               gen.mojo_str(f["name"]), gen.mojo_str(f["_path"]), gen.mojo_str(req["table"]), req["operation"],
               LAYOUTS[req["layout"]], req["addresses"], req["ints"], req["floats"])]
    for sym in dims:
        pack = f["dims"][sym]
        out.append("    lay.dims.append(String(%s))" % gen.mojo_str(sym))
        out.append("    lay.dim_slots.append(%d)" % (next(iter(pack.values())) if pack else -1))
    if f.get("dim_params"):
        # the F0 audit: a symbol a packed int param gives (else its fallback symbol's value); one entry per symbol
        # (audit-p3-f6a N4: {"fallback": sym} alone gives slot -1 with the fallback)
        for sym in dims:
            spec = f["dim_params"].get(sym)
            slot = spec.get("word" if req["layout"] == "words" else "int", -1) if spec else -1
            fb = spec.get("fallback") if spec else None
            out.append("    lay.dim_param_slots.append(%d)" % slot)
            out.append("    lay.dim_fallback.append(%d)" % (dims.index(fb) if fb is not None else -1))
    if f.get("dim_select"):
        # p3-f3a N7 (W2-GEN; FunctionLayout.dim_select_slot / _first / _second, one entry per symbol, -1 none)
        ik = "word" if req["layout"] == "words" else "int"
        for sym in dims:
            spec = f["dim_select"].get(sym)
            out.append("    lay.dim_select_slot.append(%d)" % (spec[ik] if spec else -1))
            out.append("    lay.dim_select_first.append(%d)" % (dims.index(spec["of"][0]) if spec else -1))
            out.append("    lay.dim_select_second.append(%d)" % (dims.index(spec["of"][1]) if spec else -1))
    for k, a in enumerate(f["arrays"]):
        rank, symbols = shape_dims(a["shape"])
        v = "a%d" % k
        out.append("    var %s = FunctionArraySpec(String(%s), %s, %d, %s, %d)" % (
            v, gen.mojo_str(a["name"]), array_mask(a["dtypes"]),
            gen.dtype_code(abi, a["cast"]) if "cast" in a else -1,
            rank_word(rank), next(iter(a["pack"].values()))))
        out.append("    %s.role = String(%s)" % (v, gen.mojo_str(a["role"])))
        if a.get("optional"):
            out.append("    %s.optional = True" % v)
        out += axes_lines(v, symbols, dims)
        if "dtype_pack" in a:
            out.append("    %s.dtype_slot = %d" % (v, next(iter(a["dtype_pack"].values()))))
        for key in ("finite_text", "dtype_text", "shape_text"):
            if key in a:
                out.append("    %s.%s = %s" % (v, key, texts.add("%s_%s_%s" % (tname, gen._what(a["name"]),
                                                                               key.upper()), a[key])))
        if "cast_from" in a:
            out.append("    %s.cast_from = %s" % (v, array_mask(a["cast_from"])))
        if a.get("min_rows"):
            out.append("    %s.min_rows = %d" % (v, a["min_rows"]))
        if a.get("inplace"):
            out.append("    %s.inplace = True" % v)
        if a.get("overwrite"):
            out.append("    %s.overwrite = True" % v)  # lane w682a (FunctionArraySpec.overwrite)
        if a.get("device_write"):
            out.append("    %s.device_write = True" % v)  # lane w701b (FunctionArraySpec.device_write)
        if a.get("device_read"):
            out.append("    %s.device_read = %s" % (v, array_mask(a["device_read"])))  # lane w880
        if "unchanged_pack" in a:
            # lane w3-audit: the int the entry sets when it left the in-place array unchanged (no cast write-back)
            out.append("    %s.unchanged_slot = %d" % (v, next(iter(a["unchanged_pack"].values()))))
        if a.get("order") == "F":
            out.append("    %s.column_major = True" % v)  # audit-p3-f9 SN A3 (FunctionArraySpec.column_major)
        if any(isinstance(o, dict) and a["name"] in (o.get("lead_of") or []) for o in f.get("outputs") or []):
            # lane w649 (item 2): an input whose leading axes an output broadcasts binds its symbols from its LAST two
            # axes (FunctionArraySpec.lead_axes; numpy's matmul stacks)
            out.append("    %s.lead_axes = True" % v)
            if any(isinstance(o, dict) and isinstance(o.get("lead_of"), list) and len(o["lead_of"]) == 2
                   and o["lead_of"][1] == a["name"] for o in f.get("outputs") or []):
                # audit w649a: the SECOND input (numpy's matmul's right operand): a 1-D one is promoted to a column
                # (k, 1), the first to a row (1, k); the product drops that axis (FunctionArraySpec.lead_right)
                out.append("    %s.lead_right = True" % v)
        if "rank_pack" in a:
            out.append("    %s.rank_slot = %d" % (v, next(iter(a["rank_pack"].values()))))  # P3-F9 SN 7
        if "extents_pack" in a:
            out.append("    %s.extents_slot = %d" % (v, next(iter(a["extents_pack"].values()))))  # audit-p3-f3b SN1
        if "sparse" in a:
            out.append("    %s.sparse = True" % v)  # audit-p3-f7 R2-1 / audit-p3-f2a S-CSR
        if a.get("any_rank"):
            # p3-f3a N9 (W2-CORE's FunctionArraySpec.any_rank): a list's items carry their shape block; a plain array
            # binds its declared shape's symbols only when the given rank equals it
            out.append("    %s.any_rank = True" % v)
        if a.get("fold_tail"):
            out.append("    %s.fold_tail = True" % v)  # lane thin5-core (D3; FunctionArraySpec.fold_tail)
        if a.get("positions"):
            out.append("    %s.positions = True" % v)  # (2026-12-16; FunctionArraySpec.positions)
        if a.get("positions_none"):
            out.append("    %s.positions_none = True" % v)  # (w408a; FunctionArraySpec.positions_none)
        if a.get("or_number"):
            # a named number given for this array is the array, of rank 0 (core/function_call.mojo `function_numbers_split`)
            out.append("    %s.or_number = True" % v)
        if a.get("list"):
            # THE ARRAY LIST (audit-p3-f3a L1, audit-p3-f6a N6', audit-p3-f8 R2-F8e'; FunctionArraySpec, W2-CORE)
            out.append("    %s.list = True" % v)
            if a.get("named"):
                out.append("    %s.named = True" % v)
            if a.get("same_rows", True) is False:
                out.append("    %s.same_rows = False" % v)
            if a.get("min_items", 1) != 1:
                out.append("    %s.min_items = %d" % (v, a["min_items"]))
            if "max_items" in a:
                out.append("    %s.max_items = %d" % (v, a["max_items"]))
            if "min_text" in a:
                out.append("    %s.min_text = %s" % (v, texts.add("%s_%s_MIN" % (tname, gen._what(a["name"])),
                                                                  a["min_text"])))
            if "none_item_text" in a:
                # lane core11 (py-thin R7; was python_capi `_no_none_items`): an item given as no array (NULL data)
                # refused by the core in these words, before any param is read (FunctionArraySpec.none_item_text)
                out.append("    %s.none_item_text = %s" % (v, texts.add("%s_%s_NONE" % (tname, gen._what(a["name"])),
                                                                        a["none_item_text"])))
        if "mismatch_text" in a:
            # lane P3-F1 S3 (FunctionArraySpec.mismatch_text / mismatch_dims / mismatch_texts)
            mt = a["mismatch_text"]
            base = "%s_%s_MISMATCH" % (tname, gen._what(a["name"]))
            if isinstance(mt, dict):
                for sym, text in mt.items():
                    out.append("    %s.mismatch_dims.append(%d)" % (v, dims.index(sym)))
                    out.append("    %s.mismatch_texts.append(%s)" % (v, texts.add("%s_%s" % (base, gen._what(sym)),
                                                                                  text)))
            else:
                out.append("    %s.mismatch_text = %s" % (v, texts.add(base, mt)))
        out.append("    lay.arrays.append(%s^)" % v)
    names = [o["name"] for o in f["outputs"]]
    for k, o in enumerate(f["outputs"]):
        v = "o%d" % k
        dims_o = shape_dims(o["shape"]) if o.get("shape") is not None else None
        rank_o = output_rank(o)
        out.append("    var %s = FunctionOutputSpec(String(%s), %d, %d, %s, %d)" % (
            v, gen.mojo_str(o["name"]), FUNCTION_OUTPUT_KINDS[o["kind"]], output_code(gen, abi, o["dtype"]),
            # (W2-GEN: a rank the call decides, an entry field's "[...]" or a shape_of output: FUNCTION_RANK_ANY)
            "FUNCTION_RANK_ANY" if rank_o == "any" else str(rank_o),
            next(iter(o["pack"].values())) if "pack" in o else -1))
        if o.get("result"):
            out.append("    %s.from_result = True" % v)
        if o.get("entry"):
            out.append("    %s.by_entry = True" % v)  # audit-p3-f3b SN2 (FunctionOutputSpec.by_entry)
        if o["kind"] == "state":
            # nn2b W9 / D3 (lane wire-gen; FunctionOutputSpec.state_family / state_kind, WIRE_WAVE1_CONTRACT.md G3):
            # the family and kind of the state the entry mints (the C library checks the minted handle against them)
            out.append("    %s.state_family = %d" % (v, gen.family_of(o["family"])))
            out.append("    %s.state_kind = %d" % (v, _ESTIMATORS[o["kind_name"]]["kind"]))
        if "capacity" in o:
            out.append("    %s.capacity_slot = %d" % (v, next(iter(o["capacity"].values()))))
        if dims_o is not None and dims_o[0] != RANK_ANY:
            out += axes_lines(v, dims_o[1], dims)
        fixed_o = FIXED_SHAPE_RE.match(o["shape"]) if isinstance(o.get("shape"), str) else None
        if fixed_o:
            # lane GENFIX: "[k]": no symbol (dim0 -1), k rows (function_output_shape: dim0 -1 answers bound_add rows)
            out.append("    %s.bound_add = %d" % (v, int(fixed_o.group(1))))
        if "elements" in o:
            out.append("    %s.elements = %d" % (v, o["elements"]))
        if "bound" in o:
            m = BOUND_RE.match(o["bound"])
            if m.group(1):
                out.append("    %s.bound_add = %d" % (v, int(m.group(1))))
            else:
                if o["kind"] == "data":
                    # an ARRAY's rows come from its dim0 (`function_output_shape`), a DATA output's from bound_dim
                    out.append("    %s.bound_dim = %d" % (v, dims.index(m.group(2))))
                if m.group(3) and m.group(3).isdigit():
                    out.append("    %s.bound_mul = %d" % (v, int(m.group(3))))
                elif m.group(3):
                    # audit-p3-f8 R2-F8c (FunctionOutputSpec.bound_mul_dim): "n * k", a symbol multiplier
                    out.append("    %s.bound_mul_dim = %d" % (v, dims.index(m.group(3))))
                if m.group(4):
                    out.append("    %s.bound_div = %d" % (v, int(m.group(4))))
                if m.group(5):
                    out.append("    %s.bound_add = %d" % (v, int(m.group(5))))
        if "bound_plus" in o:
            # audit-new-biomed SN-1 (FunctionOutputSpec.bound_dim2): rows + dims[bound_dim2]
            out.append("    %s.bound_dim2 = %d" % (v, dims.index(o["bound_plus"])))
        if o.get("count_axis"):
            out.append("    %s.count_axis = %d" % (v, o["count_axis"]))  # new-csp 2 (FunctionOutputSpec.count_axis)
        if o.get("positions"):
            # lane wiring-core (no adapter shifts an index): the C library adds the call's index base to this output
            out.append("    %s.positions = True" % v)
        if "none_when_result" in o and any(x.get("name") == o.get("result_word") and x.get("result")
                                           for x in f.get("outputs", []) if isinstance(x, dict)):
            # lane core10 (core-audit mechanism 12; was python_capi `_function_call`'s sentinel map): the output does
            # not exist in this call when the entry's result word (the "result": true output result_word names) is
            # this value: absent ("@present" 0, NaN in values), as a `when_slot` output is
            out.append("    %s.none_when_word = True" % v)
            out.append("    %s.none_value = %d" % (v, int(o["none_when_result"])))
        if o.get("entry_omits") is True:
            # lane owed-py: absent ("@present" 0) when the entry's RESULT holds no field of this name
            out.append("    %s.entry_may_omit = True" % v)
        if "digest" in o:
            # lane core11 (api-fix FOR core10 2): the core writes this TEXT output after the call, the digest of these
            # outputs' values (FunctionOutputSpec.digest_of; core/function_digest.mojo)
            for name in o["digest"]:
                out.append("    %s.digest_of.append(String(%s))" % (v, gen.mojo_str(name)))
        if o.get("one_item_itself"):
            out.append("    %s.one_item_itself = True" % v)  # lane core11: one unnamed item answered as itself
        if "per_item" in o:
            # THE ARRAY LIST (FunctionOutputSpec.per_item: the list array's index; dtype -1 "as_item")
            out.append("    %s.per_item = %d" % (v, [a["name"] for a in f["arrays"]].index(o["per_item"])))
        if "shape_of" in o:
            # audit-p3-f3a S-SHAPE-OF (FunctionOutputSpec.shape_of: the array's index)
            out.append("    %s.shape_of = %d" % (v, [a["name"] for a in f["arrays"]].index(o["shape_of"])))
        if "tail_of" in o:
            # lane thin5-core (D3; FunctionOutputSpec.tail_of: the fold_tail array's index)
            out.append("    %s.tail_of = %d" % (v, [a["name"] for a in f["arrays"]].index(o["tail_of"])))
        if "lead_of" in o:
            # lane w649 (item 2; FunctionOutputSpec.lead_a / lead_b: the two inputs whose leading axes broadcast)
            out.append("    %s.lead_a = %d" % (v, [a["name"] for a in f["arrays"]].index(o["lead_of"][0])))
            out.append("    %s.lead_b = %d" % (v, [a["name"] for a in f["arrays"]].index(o["lead_of"][1])))
        if "dtype_follows" in o:
            # lane wire6 (fast-kernels2 W2; FunctionOutputSpec.dtype_follows / dtype_word)
            out.append("    %s.dtype_follows = %d" % (v, [a["name"] for a in f["arrays"]].index(
                o["dtype_follows"]["array"])))
            out.append("    %s.dtype_word = %d" % (v, o["dtype_follows"]["int"]))
        # lane adapters-thin (rows 2, 20; THE CORE FORMS): an entry's "list" output ("<out>_<i>" fields) answered as
        # "<out>.<i>" with "<out>" a LIST, and an output cut by its sizes output (FunctionOutputSpec.list_items /
        # split_by / split_form / split_minus: core/function_call.mojo `_nest_outputs`)
        if o.get("list") and o.get("entry"):
            out.append("    %s.list_items = True" % v)
        # lane thin2-core (THE RESULT CONTAINERS, rows 16-17, 32; core/function_call.mojo `_nest_outputs`): an output of
        # state handles answered as (family, handle) rows, its families output left out; a U8 output's text form
        if isinstance(o.get("state_family"), str) and o["state_family"] in names:
            out.append("    %s.families_of = %d" % (v, names.index(o["state_family"])))
        if isinstance(o.get("given_param"), str) and o["given_param"]:
            # lane core-forms (R17): the call marks the handle the caller GAVE as this param ("@given.<output>";
            # FunctionOutputSpec.given_param, core/function_call.mojo `_given_marks`)
            out.append("    %s.given_param = String(%s)" % (v, gen.mojo_str(o["given_param"])))
        if o.get("dtype") == "U8" and o.get("text") in TEXT_FORM_CODES:
            out.append("    %s.text_form = %d" % (v, TEXT_FORM_CODES[o["text"]]))
        elif o.get("kind") == "scalar" and o.get("text") == "bool":
            # lane thin6-core (item 1): a scalar flag the core answers as MOJOLEARN_DTYPE_BOOL (function_route.mojo
            # sizing, function_call.mojo's result-object field); was every adapter's bool_outputs map
            out.append("    %s.text_form = %d" % (v, TEXT_FORM_CODES["bool"]))
        if isinstance(o.get("split_by"), str) and o["split_by"] in names:
            out.append("    %s.split_by = %d" % (v, names.index(o["split_by"])))
            ends = o.get("split_ends")
            out.append("    %s.split_form = %d" % (v, 2 if ends == "offsets" else (1 if ends else 0)))
            if o.get("split_minus"):
                out.append("    %s.split_minus = %d" % (v, int(o["split_minus"])))
        # lane thin6-core (item 1; core/function_call.mojo `_contain_outputs`): a function output's container, its rows,
        # a split output's parts as tuples and a fixed-length output's names, answered nested by the core
        if o.get("container") in OUTPUT_CONTAINER_FORMS and "split_by" not in o:
            out.append("    %s.container_form = %d" % (v, OUTPUT_CONTAINER_FORMS[o["container"]]))
            if o.get("container_rows"):
                out.append("    %s.container_rows = True" % v)
        if o.get("python_nested") == "tuple" and isinstance(o.get("split_by"), str):
            out.append("    %s.parts_tuple = True" % v)
        for name in o.get("python_fields") or ():
            out.append("    %s.field_names.append(String(%s))" % (v, json.dumps(name)))
        for j, n in enumerate(o.get("notices", [])):
            # audit-p3-f1b ONE LIST row 2 (W2-CORE's FunctionOutputSpec notice_bits / notice_categories / notice_texts)
            out.append("    %s.notice_bits.append(%d)" % (v, n["bit"]))
            out.append("    %s.notice_categories.append(%d)" % (v, NOTICE_CATEGORIES[n["category"]]))
            out.append("    %s.notice_texts.append(String(%s))" % (v, texts.add("%s_%s_NOTICE%d" % (
                tname, gen._what(o["name"]), j), n["text"])))
        if "when" in o:
            w = o["when"]
            slot = next(w[key] for key in ("int", "word") if key in w)
            out.append("    %s.when_slot = %d" % (v, slot))
            out.append("    %s.when_value = %d" % (v, w["equals"] if "equals" in w else w["not"]))
            if "not" in w:
                out.append("    %s.when_equal = False" % v)
        if "count" in o:
            if o["count"] == "result":
                out.append("    %s.count_output = -1" % v)
            else:
                out.append("    %s.count_output = %d" % (v, names.index(o["count"]["output"])))
                out.append("    %s.count_at = %d" % (v, o["count"]["at"]))
        if o.get("count_minus"):
            out.append("    %s.count_minus = %d" % (v, o["count_minus"]))
        if o.get("hidden"):
            out.append("    %s.hidden = True" % v)
        out.append("    lay.outputs.append(%s^)" % v)
    if any((o.get("list") and o.get("entry")) or isinstance(o.get("split_by"), str)
           or "per_item" in o
           or isinstance(o.get("state_family"), str)  # lane thin2-core: rows 16-17, 32 run in `_nest_outputs` too
           or nested_container(o)  # lane thin6-core (item 1): `_contain_outputs` runs inside `_nest_outputs`
           or (o.get("dtype") == "U8" and o.get("text") in TEXT_FORM_CODES) for o in f["outputs"]):
        out.append("    lay.nested_outputs = True")  # lane adapters-thin: `_nest_outputs` runs for this function only
    if f.get("result_object"):
        out.append("    lay.result_object = True")
    out += ["    lay.devices = %d" % gen.mask_of(f["devices"], gen.DEVICE_BITS),
            "    lay.modes = %d" % gen.mask_of(f["modes"], gen.MODE_BITS)]
    if "c_pending" in f:
        out.append("    lay.c_pending = %s" % texts.add(tname + "_CPENDING", f["c_pending"]))
    if "mismatch_text" in f:
        out.append("    lay.mismatch_text = %s" % texts.add(tname + "_MISMATCH", f["mismatch_text"]))
    if f.get("takes_estimator"):
        out.append("    lay.takes_estimator = True")
    at = "word" if req["layout"] == "words" else "address"
    ik = "word" if req["layout"] == "words" else "int"
    params_by_name = {p["name"]: p for p in f["params"]}
    for k, t in enumerate(f.get("texts", [])):
        # the F0 audit: a TEXT param lent by address (core/function_call.mojo FunctionTextSpec(param, slot, length))
        if estimator_text(params_by_name.get(t["param"])) == "texts":
            # lm1 G7 (lane wire-gen; FunctionTextSpec.pair, WIRE_WAVE1_CONTRACT.md G3): an estimator param's TEXTS
            # value of two items, lent as (slot, length) and (slot + 1, length + 1)
            out.append("    var t%d = FunctionTextSpec(String(%s), %d, %d)" % (
                k, gen.mojo_str(t["param"]), t[at], t["length"][ik]))
            out.append("    t%d.pair = True" % k)
            out.append("    lay.texts.append(t%d^)" % k)
        elif "count" in t:
            # audit-p3-f2b SN5 (FunctionTextSpec.count_slot): the item count of a TEXTS value
            out.append("    var t%d = FunctionTextSpec(String(%s), %d, %d)" % (
                k, gen.mojo_str(t["param"]), t[at], t["length"][ik] if "length" in t else -1))
            out.append("    t%d.count_slot = %d" % (k, t["count"][ik]))
            if "offsets" in t:
                # lane w663 (FunctionTextSpec.offsets_slot / width_slot): the list of str lent as a TEXT COLUMN
                out.append("    t%d.offsets_slot = %d" % (k, t["offsets"][at]))
                out.append("    t%d.width_slot = %d" % (k, t["offsets"]["width"][ik]))
            out.append("    lay.texts.append(t%d^)" % k)
        elif "given" in t:
            # genfix3 (FunctionTextSpec.given_slot / given_value): lent only when given, its form word then set
            out.append("    var t%d = FunctionTextSpec(String(%s), %d, %d)" % (
                k, gen.mojo_str(t["param"]), t[at], t["length"][ik]))
            out.append("    t%d.given_slot = %d" % (k, t["given"][ik]))
            out.append("    t%d.given_value = %d" % (k, t["given"]["value"]))
            out.append("    lay.texts.append(t%d^)" % k)
        else:
            out.append("    lay.texts.append(FunctionTextSpec(String(%s), %d, %d))" % (
                gen.mojo_str(t["param"]), t[at], t["length"][ik] if "length" in t else -1))
    for c in f.get("aux_counts", []):
        out.append("    lay.aux_count_index.append(%d)" % c["address"])
        out.append("    lay.aux_count_slot.append(%d)" % c["count"]["int"])
    # W2-GEN: the entry-minted RESULT (audit-p3-f3b SN2), the size call (audit-p3-f6b SN-SIZE), a DICT's text keys
    # (p3-f2b S-DICT), an exact INTEGERS value (audit-p3-f2a S-EXACT) (FunctionLayout fields, W2-CORE)
    if f.get("entry_result"):
        out.append("    lay.entry_result = True")
    if any(isinstance(o, dict) and "none_when_result" in o for o in f.get("outputs", [])):
        out.append("    lay.has_none_word = True")  # lane core10 (mechanism 12): the presence scan after the entry
    if any(isinstance(o, dict) and o.get("entry_omits") is True for o in f.get("outputs", [])):
        out.append("    lay.has_entry_omit = True")  # lane owed-py: the entry RESULT's fields scanned for presence
    if any(isinstance(o, dict) and "digest" in o for o in f.get("outputs", [])):
        out.append("    lay.has_digest = True")  # lane core11: the digest outputs written after the call
    if any(isinstance(o, dict) and o.get("given_param") for o in f.get("outputs", [])):
        out.append("    lay.has_given = True")  # lane core-forms (R17): the given handle marked after the call
    if f.get("process_state"):
        out.append("    lay.process_state = True")  # lane fnfix: FUNCTION_PROCESS_STATE in describe's *flags
    if f.get("repeatable"):
        out.append("    lay.repeatable = True")  # lane w1260: FUNCTION_REPEATABLE in describe's *flags
    if f.get("elementwise"):
        out.append("    lay.elementwise = True")  # lane w1260: FUNCTION_ELEMENTWISE in describe's *flags
    if f.get("batched"):
        out.append("    lay.batched = True")  # lane w1301: FUNCTION_BATCHED in describe's *flags
        for text in batched_says(f):  # (what a transform asks by: core/function_call.mojo `_batched_says`)
            out.append("    lay.batched_says.append(String(%s))" % gen.mojo_str(text))
    if unseeded_fixed(f):
        out.append("    lay.unseeded_fixed = True")  # lane w1453: FUNCTION_UNSEEDED_FIXED in describe's *flags
    if "sizes" in f:
        out.append("    lay.sizes_slot = %d" % f["sizes"]["address"])
    if "device_answers" in f:
        out.append("    lay.answers_slot = %d" % f["device_answers"]["int"])  # lane w998 (FunctionLayout.answers_slot)
    if "kept_output" in f:  # lane w1026 (FunctionLayout.kept_slot / kept_field)
        out.append("    lay.kept_slot = %d" % f["kept_output"]["int"])
        out.append("    lay.kept_field = String(%s)" % json.dumps(f["kept_output"]["field"]))
    if isinstance(f.get("python_dict_data"), dict):
        # lane thin5-core (D3; was python_capi `_per_key`): a dict of arrays given for this array is ONE CALL PER KEY,
        # looped by the core (core/function_call.mojo `_per_key_call`), its names param selecting keys
        # (FunctionLayout.per_key / per_key_names)
        dd = f["python_dict_data"]
        out.append("    lay.per_key = %d" % [a["name"] for a in f["arrays"]].index(dd["array"]))
        out.append("    lay.per_key_names = String(%s)" % json.dumps(dd.get("names") or ""))
    # lane w885: the reference's signature, which a caller's positional and named arguments are bound by
    # (FunctionLayout.signature, autograd/function_bind.mojo)
    out.append("    lay.signature = %s" % texts.add(tname + "_SIGNATURE", signature_text(f)))
    for c in f.get("aux_keys", []):
        out.append("    lay.aux_keys_index.append(%d)" % c["address"])
        out.append("    lay.aux_keys_slot.append(%d)" % c["keys"]["address"])
        out.append("    lay.aux_keys_length.append(%d)" % c["length"]["int"])
    for c in f.get("aux_exact", []):
        out.append("    lay.aux_exact_index.append(%d)" % c["address"])
        out.append("    lay.aux_exact_slot.append(%d)" % c["flag"]["int"])
    for v in f.get("_device_values") or []:
        # lane w1277 (FunctionLayout.value_there_*; `check_device_values`): the stand-in as the Int64 bits of its float64
        out.append("    lay.value_there_param.append(String(%s))" % gen.mojo_str(v["param"]))
        out.append("    lay.value_there_slot.append(%d)" % v["address"])
        out.append("    lay.value_there_dtype.append(%d)" % v["dtype"]["int"])
        out.append("    lay.value_there_count.append(%d)" % (v["count"]["int"] if "count" in v else -1))
        out.append("    lay.value_there_reads.append(%s)" % array_mask(v.get("dtypes", ["F32"])))
        out.append("    lay.value_there_stand.append(%d)" % struct.unpack("<q", struct.pack("<d", device_value_stand(
            params_by_name[v["param"]], v)))[0])
    out.append("    return lay^")
    return out


def output_code(gen, abi, dtype):
    """An output dtype's code (THE ONE dtype table: core/member_abi.mojo's MEMBER_ word when declared; "as_item" -1)."""
    if dtype in abi:
        return abi[dtype]
    return OUTPUT_CODES[dtype]


def rank_word(rank):
    """An array spec's rank as the table writes it: the number, or F0's FUNCTION_RANK_1_OR_2 for "[n] or [n,k]"
    (W2-GEN: FUNCTION_RANK_2_OR_3, FUNCTION_RANK_ANY)."""
    return {RANK_1_OR_2: "FUNCTION_RANK_1_OR_2", RANK_2_OR_3: "FUNCTION_RANK_2_OR_3",
            RANK_ANY: "FUNCTION_RANK_ANY", RANK_LEAD: "FUNCTION_RANK_LEAD"}.get(rank, str(rank))


def axes_lines(v, symbols, dims):
    """An array's / output's axis symbols as F0's fields: dim0, dim1, then `axes` for every axis past the second (a
    rank > 2 shape; lane RECONCILE, ABI 9 ranks)."""
    out = []
    for k, sym in enumerate(symbols):
        if k == 0:
            out.append("    %s.dim0 = %d" % (v, dims.index(sym)))
        elif k == 1:
            out.append("    %s.dim1 = %d" % (v, dims.index(sym)))
        else:
            out.append("    %s.axes.append(%d)" % (v, dims.index(sym)))
    return out


def path_name(gen, f):
    """The constant suffix of a function's public path ("metrics.r2_score" -> METRICS_R2_SCORE)."""
    return gen._what(f["_path"])


def path_names(gen, functions):
    """Every function's `path_name`, refused when two paths give one name (raises SchemaError)."""
    names = [path_name(gen, f) for f in functions]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise gen.SchemaError("two public paths give one constant name: %s" % twice)
    return names


# ---- THE PACKED FUNCTION TABLE, PER UNIT (lane w55-fn-verify-tables, 2026-12-13)
#
# The table was CODE: for each of 563 functions a `_params_<i>` and a `_layout_<i>` function of statements
# (`params_lines`, `layout_lines`), 58,395 lines compiled into the front (and the single library). It is DATA now, by
# the shared packing pair of lane w55-schema-tables (tools/ops/packed_rows.py, core/packed_rows.mojo):
#
#   core/function_schema_rows_<owner>.mojo  ONE ROWS MODULE PER UNIT of tools/ops/capi_units.json that has function
#                                           rows files (`function_owners`: a function belongs to the unit whose rows
#                                           file routes its entry table), and one for the front (a table the front's
#                                           own rows route, or no unit's): per function TWO packed rows beside the
#                                           group's pool, its PARAMS (a packed SchemaEstimator: the estimator schema's
#                                           own layout and decoder, tools/ops/gen_member_schema.py `schema_layout`,
#                                           core/member_schema_decode.mojo `schema_decode_estimator`) and its LAYOUT
#                                           (a packed FunctionLayout: `FunctionPacking.layout`, the structs of
#                                           core/function_call.mojo), and `function_schema_rows_<owner>(index, params)`
#   core/function_schema_rows.mojo          the single library's form: `function_schema_row(index, params)` over every
#                                           rows module; capi/split/front/core/function_schema_rows.mojo is its split
#                                           form (the unit that owns the function answers:
#                                           core/seam_ids_function.mojo SEAM_FUNCTION_SCHEMA_ROWS)
#   core/function_layout_decode.mojo        the ONE decoder of a layout row, generated from the same layout as the rows
#                                           (`Layout.decoder_lines`): a field's number is its position in its struct
#   core/function_schema_table.mojo         the INDEX: the count, the hash, each function's index, the paths (one
#                                           text and a fixed-width directory), `function_schema_path`,
#                                           `function_schema_find`, `function_schema_params`, `function_schema_layout`
#
# A function's rows are made of the SAME statements `params_lines` and `layout_lines` write (the tool tests read those
# lines; they are no longer compiled). WHEN A ROW IS READ: once per function per process per library, at its plan's
# build (core/function_route.mojo `_plan_build`), exactly where the statements ran before; a call of a built plan
# reads neither.

UNITS_JSON = REPO / "tools" / "ops" / "capi_units.json"
FUNCTION_CALL = SRC / "core" / "function_call.mojo"
ROWS_PREFIX = "function_schema_rows_"
ROWS_OUT = SRC / "core" / "function_schema_rows.mojo"
ROWS_SPLIT_OUT = SRC / "capi" / "split" / "front" / "core" / "function_schema_rows.mojo"
LAYOUT_DECODE_OUT = SRC / "core" / "function_layout_decode.mojo"
#: the owner of the functions whose entry table no unit's rows file routes (the front's own table, an unrouted one)
FRONT_OWNER = "front"
#: the packed records of a call layout and their constructors' arguments (s text, i int), core/function_call.mojo's
LAYOUT_CTORS = {"FunctionLayout": "sssiiiii", "FunctionArraySpec": "siiii", "FunctionOutputSpec": "siiii",
                "FunctionTextSpec": "sii"}
LAYOUT_DECODERS = {"FunctionLayout": "_layout", "FunctionArraySpec": "_array_spec",
                   "FunctionOutputSpec": "_output_spec", "FunctionTextSpec": "_text_spec"}
#: a function rows file's tables (tools/ops/capi_split.py TABLES_RE; tools/ops/gen_verify_table.py ROUTE_TABLES_RE)
ROUTE_TABLES_RE = re.compile(r'^comptime FN_\w+_ROUTE_TABLES\s*=\s*"([^"]*)"', re.M)
#: a float64 written by its int64 word in a params statement (`bits_value`): a fixed int word, the mode words
FLOAT_WORD_APPEND_RE = re.compile(r"^(\w+)\.(\w+)\.append\(bitcast\[DType\.float64\]\(Int64\((-?\d+)\)\)\)$")
FLOAT_WORD_ASSIGN_RE = re.compile(r"^(\w+)\.(\w+) = bitcast\[DType\.float64\]\(Int64\((-?\d+)\)\)$")
#: the directory of the paths: per function its path's byte offset in the paths text (6 digits) and byte count (3)
PATH_PLACE_WIDTH = 9
GENERATED_LINE = ("# GENERATED by tools/ops/gen_function_schema.py from core/schema/functions/*.json; do not edit (edit "
                  "the JSON and rerun).")


def packed_statements():
    """tools/ops/packed_statements.py (and through it tools/ops/packed_rows.py), loaded once by path."""
    found = sys.modules.get("packed_statements")
    if found is not None:
        return found
    spec = importlib.util.spec_from_file_location("packed_statements",
                                                  Path(__file__).resolve().parent / "packed_statements.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["packed_statements"] = module
    spec.loader.exec_module(module)
    return module


def function_owners(gen, functions, units=None):
    """[(owner, [function indexes])]: FRONT_OWNER first, then every unit of tools/ops/capi_units.json that has function
    rows files, in the map's order. A function belongs to the unit whose rows file routes its entry table (the
    file's FN_*_ROUTE_TABLES words: the same reading as the split build's route, tools/ops/capi_split.py), else to the
    front. A unit with rows files and no function still has its (empty) rows module: every such unit's root answers
    the same seam."""
    if units is None:
        units = json.loads(UNITS_JSON.read_text())["units"]
    by_table, order = {}, [FRONT_OWNER]
    for u in units:
        rows = u.get("function_rows") or []
        if not rows:
            continue
        name = str(u.get("unit"))
        if not re.match(r"^[a-z][a-z0-9]*$", name) or name == FRONT_OWNER:
            raise gen.SchemaError("tools/ops/capi_units.json: unit %r cannot name a function rows module" % (name,))
        order.append(name)
        for rel in rows:
            try:
                found = ROUTE_TABLES_RE.search((SRC / rel).read_text())
            except OSError as problem:
                raise gen.SchemaError("tools/ops/capi_units.json unit %s: its function rows file %s: %s"
                                      % (name, rel, problem))
            for table in (found.group(1).split(",") if found else []):
                if table.strip():
                    by_table.setdefault(table.strip(), name)
    members = {name: [] for name in order}
    for i, f in enumerate(functions):
        members[by_table.get(f["_request"]["table"], FRONT_OWNER)].append(i)
    return [(name, members[name]) for name in order]


class FunctionPacking:
    """The function table's packed form: the layout of a call layout's records (core/function_call.mojo), its
    stamp, the named integers a layout statement may hold, the estimator schema's layout for the params, and a
    function's two rows. One per generator run."""

    def __init__(self, gen):
        self.gen = gen
        self.ps = packed_statements()
        self.pr = self.ps.packed_rows
        source = FUNCTION_CALL.read_text()
        self.layout = self.pr.Layout(self.pr.parse_structs(source), LAYOUT_CTORS)
        self.stamp = self.layout.stamp()
        # the dtype mask words and rank words a layout statement names, with core/function_call.mojo's own values (the
        # statement table named them and the compiler read them there; a word that module does not declare is refused)
        self.names = {name: int(value) for name, value in re.findall(
            r"^comptime (FUNCTION_(?:DTYPE|RANK)_\w+) = (\d+)\s*(?:#.*)?$", source, re.M)}
        self.schema_layout = gen.schema_layout()
        self.schema_stamp = self.schema_layout.stamp()
        self.words = gen.schema_words({})  # a function's params name no fit flag

    def _float_word(self, packer, args):
        """`_float_word(<record>, <field>, <int64>)`: the field's float64 by its IEEE word (`bits_value`: an int word
        of the request seen through the float64 words; a NaN's payload travels whole, which no float literal holds)."""
        if len(args) != 3:
            raise self.pr.PackedError("_float_word takes the record, the field and the int64 word")
        word = struct.unpack("<Q", struct.pack("<q", int(args[2])))[0]  # the int64's bits as the float64's
        packer.add_special(args[0], args[1], self.pr.cell_float_bits(word))

    @staticmethod
    def _float_word_statement(line):
        """A params statement, its `bitcast[DType.float64](Int64(n))` value turned into the `_float_word` call."""
        s = line.strip()
        found = FLOAT_WORD_APPEND_RE.match(s) or FLOAT_WORD_ASSIGN_RE.match(s)
        if found:
            return "_float_word(%s, %s, %s)" % found.groups()
        return line

    def params_row(self, lines, named, pool):
        """A function's packed PARAMS row from `params_lines`: the estimator schema's stamp, then its SchemaEstimator
        record, packed as tools/ops/gen_member_schema.py `pack_estimator` packs an estimator's (the same layout, value
        packer and kind-text rows; plus `_float_word`, a form only a function's params write)."""
        gen, pr = self.gen, self.pr
        packer = pr.StatementPacker(self.schema_layout, self.words, named, pool, custom={"SchemaValue": gen.pack_value},
                                    calls={"schema_kind_texts": gen.pack_kind_texts, "_float_word": self._float_word})
        for line in gen.builder_statements(lines):
            packer.feed(self._float_word_statement(line))
        return pr.cell_int(self.schema_stamp) + packer.record("e")

    def layout_row(self, lines, named, pool):
        """A function's packed LAYOUT row from `layout_lines`: this layout's stamp, then its FunctionLayout record."""
        pr, ps = self.pr, self.ps
        packer = pr.StatementPacker(self.layout, {}, named, pool)
        feeder = ps.Statements(packer, ps.Expressions(names=self.names, named=named), records=tuple(LAYOUT_CTORS))
        for line in self.gen.builder_statements(lines):
            feeder.feed(line)
        return pr.cell_int(self.stamp) + packer.record("lay")

    def unpacked_layout(self, row, pool_text):
        """The record tree of a packed layout row (packed_rows.Layout.unpack), read with the Python mirror of the Mojo
        reader: the generator's own read-back of every row, and the tool tests' reading."""
        pr = self.pr
        reader = pr.Reader(row, pool_text)
        if reader.next_int() != self.stamp:
            raise pr.PackedError("a packed layout row does not start with the layout's stamp %d" % self.stamp)
        tree = self.layout.unpack(reader, "FunctionLayout")
        if reader.at != len(reader.data):
            raise pr.PackedError("a packed layout row holds %d bytes after its end mark" % (len(reader.data) - reader.at))
        return tree

    def decoder_text(self):
        """core/function_layout_decode.mojo: the decoder of this layout and `function_layout_decode`."""
        out = [
            "# SPDX-License-Identifier: Apache-2.0",
            "# GENERATED by tools/ops/gen_function_schema.py from the structs of core/function_call.mojo (their fields,",
            "# in declaration order) through tools/ops/packed_rows.py `Layout`; do not edit (edit the struct and rerun).",
            '"""THE FUNCTION LAYOUT DECODER (lane w55-fn-verify-tables, 2026-12-13): a function\'s packed LAYOUT row',
            "(core/function_schema_rows_<owner>.mojo, core/packed_rows.mojo's cells) read into the `FunctionLayout` the",
            "call reads (core/function_call.mojo), field for field what the table's generated statements built before. A",
            "record is its constructor's cells, then (field number, value) pairs to its end mark; a field's number is its",
            "position among its struct's packed fields, so a new field changes this file and every row together (the",
            "stamp below is the layout's hash: a row of another layout is refused in words, never misread).",
            "",
            "WHEN. Once per function per process per library: core/function_route.mojo `_plan_build` reads the layout at",
            "the function's first use and keeps the plan; a call of a built plan reads nothing here. Serial by nature: one",
            'row is one stream of a few dozen cells. No state. Imports no family."""',
            "from core.packed_rows import PackedReader, PackedText",
            "from core.function_call import FunctionLayout, FunctionArraySpec, FunctionOutputSpec, FunctionTextSpec",
            "",
            "#: the layout's stamp (tools/ops/packed_rows.py `Layout.stamp`): first in every layout row",
            "comptime FUNCTION_LAYOUT_STAMP = %d" % self.stamp]
        out += self.layout.decoder_lines(lambda name: LAYOUT_DECODERS[name])
        out += [
            "", "",
            "def function_layout_decode(row: PackedText) raises -> FunctionLayout:",
            '    """The call layout of one packed row, built fresh (its own lists)."""',
            "    var r = PackedReader(row)",
            "    var stamp = r.next_int()",
            "    if stamp != FUNCTION_LAYOUT_STAMP:",
            '        raise Error("RuntimeError: mojolearn core: a function\'s layout row was written for another reader (row "',
            '            + String(stamp) + ", reader " + String(FUNCTION_LAYOUT_STAMP)',
            '            + "): install the library\'s units built together")',
            '    return _layout(r, String(""))',
            ""]
        return "\n".join(out) + "\n"


# A FUNCTION IS NUMBERED WITHIN ITS ROWS MODULE (lane w755, 2026-12-23; AGENTS.md part 5 "Compilation and verification
# are untangled"). A rows module named and answered its rows by TABLE index, so a function added anywhere moved the
# index of every function after it and rewrote the rows module of every unit holding one: between 40ce570fb2 and
# 9e8965a429 seven functions of the decomposition unit rewrote the rows modules of 13 units and the front's, eleven of
# the units (evidence, formats, linear, lmbyte, lmcausal, lmtok, meta, nnsession, recipe, series, stats) in nothing but
# these numbers (their row texts are equal, compared line by line). Now `_E<n>` / `_L<n>` and the
# argument of `function_schema_rows_<owner>` are the function's place among its OWN module's functions (table order),
# and only the two index modules (core/function_schema_rows.mojo and its split form, in the front and the evidence
# unit) hold table index -> (owner, number): `_OWNERS`, OWNER_WIDTH digits a function, and `_ROWS_AT`, ROW_NUMBER_WIDTH digits a
# function. A function added rebuilds its own unit and the two that hold the index. The function's path, which its
# layout row carries, is compared with the index's when the layout is decoded (`function_schema_layout`): a rows module
# of another tree is refused in words, as an unknown table index was.
ROW_NUMBER_WIDTH = 4  # (was 3: the metricsfn rows module passed 1,000 functions on 2026-12-23)


def rows_path(owner):
    return SRC / "core" / ("%s%s.mojo" % (ROWS_PREFIX, owner))


def rows_text(pr, owner, groups, functions, indexes):
    """core/function_schema_rows_<owner>.mojo: the owner's pools and each of its functions' two rows as string
    constants, and `function_schema_rows_<owner>(index, params)`. `groups`: packed_statements.packed_groups' answer
    for `indexes` (per function [params row, layout row])."""
    what = ("the functions whose entry table no unit of tools/ops/capi_units.json routes" if owner == FRONT_OWNER
            else "the functions whose entry tables the `%s` unit's rows files route (tools/ops/capi_units.json)" % owner)
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""THE FUNCTION SCHEMA ROWS, PACKED (lane w55-fn-verify-tables), of %s.' % what,
           "Two string constants per function, named by its number among THIS module's functions (never its table index: a",
           "function added to another unit changes nothing here): `_E<n>` its params (a packed SchemaEstimator, read by",
           "core/member_schema_decode.mojo) and `_L<n>` its call layout (a packed FunctionLayout, read by",
           "core/function_layout_decode.mojo), and one per pool (`_P<n>`: the texts its rows share). Both are read once per",
           "function per process per library, at its plan's build (core/function_route.mojo). Constants and one pure",
           'function: no state (a second binary compiling this file in holds none). Imports no family."""']
    place = []
    for g, (_pool_text, held) in enumerate(groups):
        place += [g] * len(held)
    if indexes:
        out += ["from core.packed_rows import PackedText, packed_text", ""]
        at = 0
        for g, (pool_text, held) in enumerate(groups):
            out.append("comptime _P%d: StaticString = %s" % (g, pr.mojo_literal(pool_text)))
            for params_row, layout_row in held:
                out.append("# %s" % functions[indexes[at]]["_path"])
                out.append("comptime _E%d: StaticString = %s" % (at, pr.mojo_literal(params_row)))
                out.append("comptime _L%d: StaticString = %s" % (at, pr.mojo_literal(layout_row)))
                at += 1
    else:
        out.append("from core.packed_rows import PackedText")
    out += ["", "", "def %s%s(row: Int, params: Bool) raises -> PackedText:" % (ROWS_PREFIX, owner),
            '    """The packed params row (`params`) or layout row, and its pool, of function number `row` of this module (the',
            "    index modules hold each function's number); a number it does not hold is refused in words. Called twice per",
            '    function per process per library (its plan\'s build)."""']
    for k in range(len(indexes)):
        out += ["    if row == %d:" % k,
                "        if params:",
                "            return packed_text(_E%d, _P%d)" % (k, place[k]),
                "        return packed_text(_L%d, _P%d)" % (k, place[k])]
    out.append('    raise Error("RuntimeError: mojolearn core: the %s function rows hold no row " + String(row) + '
               '" (an internal error: the tables of this build disagree; please report it)")'
               % owner)
    return "\n".join(out) + "\n"


#: digits of a function's rows module in `_OWNERS` (one byte held 70 modules; the wave of 2026-01 passed that: three digits
#: hold 1000, read like `_ROWS_AT`'s row numbers)
OWNER_WIDTH = 3


def _owner_letters(gen, owners, count):
    if len(owners) > 10 ** OWNER_WIDTH:
        raise gen.SchemaError("%d function rows modules: an owner holds %d digits" % (len(owners), OWNER_WIDTH))
    place = {}
    for g, (_owner, indexes) in enumerate(owners):
        for i in indexes:
            place[i] = g
    return "".join("%0*d" % (OWNER_WIDTH, place[i]) for i in range(count))


def _row_numbers(gen, owners, count):
    """`_ROWS_AT`: per function, its number among its rows module's functions, ROW_NUMBER_WIDTH digits."""
    number = {}
    for owner, indexes in owners:
        if len(indexes) > 10 ** ROW_NUMBER_WIDTH:
            raise gen.SchemaError("%d functions in the %s rows module: a row number holds %d digits"
                                  % (len(indexes), owner, ROW_NUMBER_WIDTH))
        for n, i in enumerate(indexes):
            number[i] = n
    return "".join("%0*d" % (ROW_NUMBER_WIDTH, number[i]) for i in range(count))


def _row_lines(gen, pr, owners, count):
    """The index modules' second directory (`_ROWS_AT`) and its reader, one text for the single and the split form."""
    return ["#: per function %d digits: its number among its rows module's functions" % ROW_NUMBER_WIDTH,
            "comptime _ROWS_AT: StaticString = %s" % pr.mojo_literal(_row_numbers(gen, owners, count)),
            "", "",
            "def _row_at(rows: StaticString, index: Int) -> Int:",
            "    var digits = rows.as_bytes()",
            "    var row = 0",
            "    for i in range(%d):  # small-loop(the digits of one row number)" % ROW_NUMBER_WIDTH,
            "        row = row * 10 + (Int(digits[%d * index + i]) - 48)" % ROW_NUMBER_WIDTH,
            "    return row"]


def rows_single_text(gen, pr, owners, count):
    """core/function_schema_rows.mojo, the single library's form: `function_schema_row(index, params)` over every rows
    module, by one byte per function naming its module."""
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""THE FUNCTION SCHEMA ROWS, THE SINGLE LIBRARY\'S FORM (lane w55-fn-verify-tables): `function_schema_row`, a',
           "function's packed params row or layout row from the rows module that holds it",
           "(core/function_schema_rows_<owner>.mojo: one per unit of tools/ops/capi_units.json that has function rows",
           "files, and the front's). The single library and the in-place checks compile this form: every rows module is",
           "in it. In a split build capi/split/front/core/function_schema_rows.mojo is staged over this file: the same",
           "name, answered by the unit that owns the function (core/seam_ids_function.mojo), so the front compiles the",
           'rows of no unit. Constants and one pure function: no state. Imports no family."""',
           "from core.packed_rows import PackedText"]
    for owner, _indexes in owners:
        out.append("from core.%s%s import %s%s" % (ROWS_PREFIX, owner, ROWS_PREFIX, owner))
    out += ["",
            "#: per function, the rows module that holds its rows: %d digits, the module's place in the imports above" % OWNER_WIDTH,
            "comptime _OWNERS: StaticString = %s" % pr.mojo_literal(_owner_letters(gen, owners, count))]
    out += _row_lines(gen, pr, owners, count)
    out += ["", "",
            "def _owner_at(owners: StaticString, index: Int) -> Int:",
            "    var p = owners.unsafe_ptr()",
            "    var owner = 0",
            "    for i in range(%d):  # small-loop(the digits of one rows module's place)" % OWNER_WIDTH,
            "        owner = owner * 10 + (Int(p[unsafe_offset=%d * index + i]) - 48)" % OWNER_WIDTH,
            "    return owner",
            "", "",
            "def function_schema_row(index: Int, params: Bool) raises -> PackedText:",
            '    """Function `index`\'s packed params row (`params`) or layout row, and its pool. Twice per function per',
            '    process per library, at its plan\'s build (core/function_route.mojo keeps the plan)."""',
            "    if index < 0 or index >= %d:" % count,
            '        raise Error("mojolearn core: no function " + String(index) + " in the function schema table")',
            "    var owner = _owner_at(_OWNERS, index)",
            "    var row = _row_at(_ROWS_AT, index)"]
    for g, (owner, _indexes) in enumerate(owners):
        out += ["    if owner == %d:" % g, "        return %s%s(row, params)" % (ROWS_PREFIX, owner)]
    out.append('    raise Error("mojolearn core: function " + String(index) + " has no rows module")')
    return "\n".join(out) + "\n"


def rows_split_text(gen, pr, owners, count):
    """capi/split/front/core/function_schema_rows.mojo: the split build's form of core/function_schema_rows.mojo (the
    owning unit's entry, SEAM_FUNCTION_SCHEMA_ROWS; the front's own rows directly)."""
    units = [owner for owner, _indexes in owners if owner != FRONT_OWNER]
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""core/function_schema_rows.mojo IN A SPLIT BUILD (lane w55-fn-verify-tables; staged over it by',
           "tools/ops/capi_split.py, tools/ops/capi_units.json front.overlay): the same name, `function_schema_row`,",
           "answered by the unit that owns the function (core/seam_ids_function.mojo SEAM_FUNCTION_SCHEMA_ROWS; the unit's",
           "root answers with its own core/function_schema_rows_<unit>.mojo through core/member_schema_seam.mojo",
           "`schema_rows_put`: the four words of a PackedText), so the front compiles the rows of no unit: only",
           "core/function_schema_rows_front.mojo. The asker decodes the row with its own decoders. Twice per function per",
           "process per library, at its plan's build: one acquire load and one indirect call each. No state. Imports no",
           'family module."""',
           "from core.packed_rows import PackedText",
           "from core.split_unit import split_unit_seam",
           "from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS",
           "from core.%s%s import %s%s" % (ROWS_PREFIX, FRONT_OWNER, ROWS_PREFIX, FRONT_OWNER)]
    if units:
        out.append("from core.split_unit_names import (")
        out += ["    SPLIT_UNIT_%s," % unit.upper() for unit in units]
        out.append(")")
    out += ["",
            "#: per function, its owner in %d digits: 0 (the front) or the unit's place below" % OWNER_WIDTH,
            "comptime _OWNERS: StaticString = %s" % pr.mojo_literal(_owner_letters(gen, owners, count))]
    out += _row_lines(gen, pr, owners, count)
    out += ["", "",
            "def _owner_at(owners: StaticString, index: Int) -> Int:",
            "    var p = owners.unsafe_ptr()",
            "    var owner = 0",
            "    for i in range(%d):  # small-loop(the digits of one rows module's place)" % OWNER_WIDTH,
            "        owner = owner * 10 + (Int(p[unsafe_offset=%d * index + i]) - 48)" % OWNER_WIDTH,
            "    return owner",
            "", "",
            "def _ask(unit: Int, row: Int, params: Bool) raises -> PackedText:",
            '    """THE ASK: the packed row of function number `row` of unit `unit`: ints [seam, row, 1 its params / 0 its',
            '    layout], addresses [an Int[4] the unit fills: row address, row bytes, pool address, pool bytes]."""',
            "    var words = List[Int](length=4, fill=0)",
            "    var addresses: List[Int] = [Int(words.unsafe_ptr())]",
            "    var ints: List[Int] = [row, 1 if params else 0]",
            "    _ = split_unit_seam(unit, SEAM_FUNCTION_SCHEMA_ROWS, addresses, ints^)",
            "    var text = PackedText(words[0], words[1], words[2], words[3])",
            "    _ = len(words)  # the unit wrote through its address above",
            "    if text.size <= 0:",
            '        raise Error("RuntimeError: mojolearn core: unit " + String(unit) + " answered no schema row for its function "',
            '            + String(row) + ": install the library\'s units built together")',
            "    return text",
            "", "",
            "def function_schema_row(index: Int, params: Bool) raises -> PackedText:",
            '    """Function `index`\'s packed params row (`params`) or layout row, and its pool, from the unit that owns',
            '    it. Twice per function per process per library, at its plan\'s build."""',
            "    if index < 0 or index >= %d:" % count,
            '        raise Error("mojolearn core: no function " + String(index) + " in the function schema table")',
            "    var owner = _owner_at(_OWNERS, index)",
            "    var row = _row_at(_ROWS_AT, index)"]
    for g, (owner, _indexes) in enumerate(owners):
        if owner == FRONT_OWNER:
            out += ["    if owner == %d:" % g, "        return %s%s(row, params)" % (ROWS_PREFIX, FRONT_OWNER)]
        else:
            out += ["    if owner == %d:" % g, "        return _ask(SPLIT_UNIT_%s, row, params)" % owner.upper()]
    out.append('    raise Error("mojolearn core: function " + String(index) + " has no rows module")')
    return "\n".join(out) + "\n"


def mojo_text(gen, functions):
    """core/function_schema_table.mojo: THE INDEX of the packed function table (the note above): the count, each
    function's index, the paths, and the four readers core/function_route.mojo calls."""
    pr = packed_statements().packed_rows
    paths = [f["_path"] for f in functions]
    if any("\n" in p for p in paths):
        raise gen.SchemaError("a function's public path holds a newline")
    names_text = "\n".join(paths)
    places, at = [], 0
    for p in paths:
        size = len(p.encode("utf-8"))
        if at > 999999 or size > 999:
            raise gen.SchemaError("the paths' directory holds six digits of offset and three of length: %s" % p)
        places.append("%06d%03d" % (at, size))
        at += size + 1
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""The function schema table\'s INDEX (docs/plans/C_LIBRARY_PASS3_SPEC.md section 4; read by',
           "core/function_route.mojo): the count, each function's index, its public path, and per",
           "function its params (an ordinary SchemaEstimator, packed into the request's words) and its call layout",
           "(core/function_call.mojo FunctionLayout). Lane w55-fn-verify-tables (2026-12-13): the table itself is PACKED",
           "DATA, one rows module per library unit (core/function_schema_rows_<owner>.mojo, reached through",
           "core/function_schema_rows.mojo); `function_schema_params` and `function_schema_layout` decode a function's",
           "row (core/member_schema_decode.mojo, core/function_layout_decode.mojo) ONCE per function per process per",
           "library, at its plan's build, where the statement table's builders ran before. Constants and pure readers: no",
           'state; it imports no entry file."""',
           "from core.member_schema_types import SchemaEstimator",
           "from core.member_schema_decode import schema_decode_estimator",
           "from core.function_call import FunctionLayout",
           "from core.function_layout_decode import function_layout_decode",
           "from core.function_schema_rows import function_schema_row",
           "",
           "comptime FUNCTION_SCHEMA_COUNT = %d" % len(functions),
           "# The table index of each function (by its public path)."]
    for i, name in enumerate(path_names(gen, functions)):
        out.append("comptime FUNCTION_INDEX_%s = %d" % (name, i))
    out += ["#: REACH LINES (read by tools/ops/capi_split.py FUNCTION_LAYOUT_RE, the verify reuse key's reading of each",
            "#: function's path and route table; the layouts themselves are packed rows): one a function."]
    for f in functions:
        out.append('# FunctionLayout(String(%s), String(%s), String(%s)' % (
            json.dumps(f["name"]), json.dumps(f["_path"]), json.dumps(f["_request"]["table"])))
    out += ["#: the public paths, one a line, in table order",
            "comptime _PATHS: StaticString = %s" % pr.mojo_literal(names_text),
            "#: per function %d digits: its path's byte offset in _PATHS (6) and its byte count (3)" % PATH_PLACE_WIDTH,
            "comptime _PATH_PLACES: StaticString = %s" % pr.mojo_literal("".join(places)),
            "", "",
            "def _digits(text: StaticString, start: Int, width: Int) -> Int:",
            '    """The decimal number of `width` digits at byte `start` of a directory text."""',
            "    var bytes = text.as_bytes()",
            "    var value = 0",
            "    for i in range(width):  # small-loop(the digits of one directory word)",
            "        value = value * 10 + (Int(bytes[start + i]) - 48)",
            "    return value",
            "", "",
            "def function_schema_path(index: Int) -> String:",
            '    """The public path of function `index` ("metrics.r2_score"; a top-level function its name; "" past the',
            '    end). One small String a call."""',
            "    if index < 0 or index >= FUNCTION_SCHEMA_COUNT:",
            '        return String("")',
            "    var start = _digits(_PATH_PLACES, %d * index, 6)" % PATH_PLACE_WIDTH,
            "    var count = _digits(_PATH_PLACES, %d * index + 6, 3)" % PATH_PLACE_WIDTH,
            "    var bytes = _PATHS.as_bytes()",
            "    var text = List[UInt8](capacity=max(count, 1))",
            "    for i in range(count):  # small-loop(the bytes of one path)",
            "        text.append(bytes[start + i])",
            "    return String(StringSlice(unsafe_from_utf8=Span(text)))",
            "", "",
            "def function_schema_find(name: String) -> Int:",
            '    """The index of the function whose public path is `name`, -1 none: one pass over the directory, a path',
            '    compared byte for byte only when its length is the name\'s (no String is built). Once per name a caller',
            '    resolves."""',
            "    var want = name.as_bytes()",
            "    var n = len(want)",
            "    var bytes = _PATHS.as_bytes()",
            "    for index in range(FUNCTION_SCHEMA_COUNT):  # small-loop(the table's functions, once per name)",
            "        if _digits(_PATH_PLACES, %d * index + 6, 3) != n:" % PATH_PLACE_WIDTH,
            "            continue",
            "        var start = _digits(_PATH_PLACES, %d * index, 6)" % PATH_PLACE_WIDTH,
            "        var same = True",
            "        for k in range(n):  # small-loop(the bytes of one path of the name's length)",
            "            if bytes[start + k] != want[k]:",
            "                same = False",
            "                break",
            "        if same:",
            "            return index",
            "    return -1",
            "", "",
            "def function_schema_params(index: Int) raises -> SchemaEstimator:",
            '    """Function `index`\'s params: an ordinary SchemaEstimator packing into its request\'s words, decoded from',
            '    its packed row (once per function per process per library: its plan\'s build)."""',
            "    return schema_decode_estimator(function_schema_row(index, True))",
            "", "",
            "def function_schema_layout(index: Int) raises -> FunctionLayout:",
            '    """Function `index`\'s call layout, decoded from its packed row (once per function per process per',
            "    library: its plan's build). The row carries the function's public path: one that is not this index's came from",
            '    a rows module of another build and is refused (one compare, here only)."""',
            "    var layout = function_layout_decode(function_schema_row(index, False))",
            "    if layout.path != function_schema_path(index):",
            '        raise Error("RuntimeError: mojolearn core: the schema row of " + function_schema_path(index) + " is "',
            '            + layout.path + "\'s: install the library\'s units built together")',
            "    return layout^",
            ""]
    return "\n".join(out) + "\n"


def packed_outputs(gen, functions, abi):
    """{path: text} of every module of the packed function table (the note above). Serial by nature: one text pool
    and one group pool per rows module are single streams (563 functions, well under a second)."""
    ps = packed_statements()
    pr = ps.packed_rows
    texts = gen.Texts("_T")  # the statements' text pool (lane schema-compact): resolved to the texts when packed
    bodies = [(params_lines(gen, i, f, texts), layout_lines(gen, i, f, abi, texts)) for i, f in enumerate(functions)]
    texts.prove()
    named = gen.text_resolver(texts)
    try:
        packing = FunctionPacking(gen)
    except pr.PackedError as problem:
        raise gen.SchemaError("the function table's packed layout: %s" % problem)
    owners = function_owners(gen, functions)
    outputs = {}
    for owner, indexes in owners:
        try:
            groups = ps.packed_groups(
                indexes,
                lambda i, pool: [packing.params_row(bodies[i][0], named, pool),
                                 packing.layout_row(bodies[i][1], named, pool)],
                lambda i: "function %s" % functions[i]["_path"])
            for pool_text, held in groups:
                for _params_row, layout_row in held:
                    packing.unpacked_layout(layout_row, pool_text)  # every layout row reads back to its end
            outputs[rows_path(owner)] = rows_text(pr, owner, groups, functions, indexes)
        except pr.PackedError as problem:
            raise gen.SchemaError("the %s function rows: %s" % (owner, problem))
    try:
        outputs[ROWS_OUT] = rows_single_text(gen, pr, owners, len(functions))
        outputs[ROWS_SPLIT_OUT] = rows_split_text(gen, pr, owners, len(functions))
        outputs[LAYOUT_DECODE_OUT] = packing.decoder_text()
        outputs[MOJO_OUT] = mojo_text(gen, functions)
    except pr.PackedError as problem:
        raise gen.SchemaError("the function table's index: %s" % problem)
    return outputs


def stale_rows(outputs):
    """The function rows modules in the tree this run does not write (a unit removed from the map or renamed)."""
    return sorted(p for p in (SRC / "core").glob(ROWS_PREFIX + "*.mojo") if p not in outputs)


# ---- THE C DOCUMENTATION (capi/mojolearn_functions.h)


def c_text(gen, functions, digest):
    out = ["/* SPDX-License-Identifier: Apache-2.0",
           " * GENERATED by tools/ops/gen_function_schema.py from core/schema/functions/*.json; do not edit.",
           " * The public functions of the C library (docs/plans/C_LIBRARY_PASS3_SPEC.md 4.2): find one ONCE by its",
           " * public path (mojolearn_function_find), then call it with its named values, arrays and outputs as",
           " * documented below. No symbol per function. */",
           "#ifndef MOJOLEARN_FUNCTIONS_H", "#define MOJOLEARN_FUNCTIONS_H", "",
           "#define MOJOLEARN_FUNCTION_COUNT %d" % len(functions),
           "#define MOJOLEARN_FUNCTION_SCHEMA_HASH %dLL" % digest, ""]
    for f, n in zip(functions, path_names(gen, functions)):
        out.append('#define MOJOLEARN_FN_%s "%s"' % (n, f["_path"]))
        out.append("/* %s: %s" % (f["_path"], f["doc"].replace("*/", "* /")))
        if "c_pending" in f:
            out.append(" *   (not served by the C library yet: %s)" % f["c_pending"].replace("*/", "* /"))
        out.append(" *   devices %s, modes %s%s%s" % (", ".join(f["devices"]), ", ".join(f["modes"]),
                                                     "; takes estimator handles" if f.get("takes_estimator") else "",
                                                     "; every output in the RESULT" if f.get("result_object") else ""))
        for a in f["arrays"]:
            out.append(" *   array  %-20s %-10s %s %s%s" % (a["name"], a["role"], "/".join(a["dtypes"]), a["shape"],
                                                          " (optional; one number may be a named value)" if a.get("or_number")
                                                          else " (optional)" if a.get("optional") else ""))
        for p in f["params"]:
            out.append(" *   value  %-20s %-22s %-9s default %s" % (p["name"], p["type"], p["stage"],
                                                                    json.dumps(p.get("default_number",
                                                                                     p.get("default")))))
        for o in f["outputs"]:
            if not o.get("hidden"):
                out.append(" *   output %-20s %-6s %s %s" % (o["name"], o["kind"], o["dtype"], o.get("shape") or ""))
        out.append(" */")
        out.append("")
    out.append("#endif /* MOJOLEARN_FUNCTIONS_H */")
    return "\n".join(out) + "\n"


# ---- THE GENERIC CASES (capi/tests/conformance.d' X records; spec 4.5)


def verify_lane_case(f, lanes):
    """w5-glcm (the runners' "LEFT: <fn>: its stated refusal needs values no succeeding case gives"): the call of the
    function's first core-verify FUNCTION lane (core/schema/verify_lanes.d, gen_member_schema LOADED["verify_lanes"])
    as an inline SUCCEEDING case, for a function the lanes' case files give none: it is replayed as every case is (the
    call succeeds, the same call twice gives the same bits; the core verify compares its digest) and its values and
    arrays are the ones each runner passes the unknown keyword and the schema's stated refusal with, so that refusal is
    reached instead of the core's "missing N required positional arguments". None when no lane of the function is a
    plain call (a lane that makes a state, names a reference, writes under a {verify_dir} path, expects a refusal, runs
    another lane's or a resident scope's, or carries more than CASE_ELEMENTS_MAX elements); a function served on no
    CPU column replays it on a GPU library only. Once per function without a succeeding case, at generation."""
    for lane in lanes:
        if lane.get("verify") or lane.get("expect_refusal") or lane.get("same_as") or lane.get("resident"):
            continue
        values, arrays = list(lane.get("values") or []), list(lane.get("arrays") or [])
        if not all(isinstance(v, dict) and set(v) <= CASE_VALUE_KEYS and v.get("kind") in CASE_KINDS
                   and "{" not in json.dumps(v) for v in values):
            continue
        # (w10-glcm: and only a dtype of THE ONE dtype table, CASE_C_TYPES: a word no runner knows fails their load)
        if not all(isinstance(a, dict) and set(a) <= CASE_ARRAY_KEYS and isinstance(a.get("data"), list)
                   and a.get("dtype") in CASE_C_TYPES for a in arrays):
            continue
        if sum(len(a["data"]) for a in arrays) > CASE_ELEMENTS_MAX:
            continue
        case = {"source": "the core verify lane %s: its call succeeds, twice with the same bits (the core verify "
                          "compares its digest)" % lane.get("name"),
                "values": values, "arrays": arrays, "expect": [], "refusal": None}
        if "cpu" not in (f.get("devices") or ()):
            case["column"] = "gpu"
        return case
    return None


def conformance_entry(gen, f, cases=(), estimator_cases=(), lanes=()):
    """One function's generic case: its CASES INLINE (lane P3-W1B: the lanes' cases of this function, each with its
    values, its arrays AS DATA, its expectations and its refusal, so a runner in any language replays them from this
    file alone; `source` says where each expectation comes from, for a person, never a file a runner opens), or
    "owes_case" with none (property checks only: shapes, finiteness, determinism), the refusal the schema states (the
    JSON's own, else gen_member_schema.py `refusal_case`: a value refusal, met after the arrays' keys, so a replay passes
    a case's arrays with it), the unknown keyword in Python's words, the data outputs read through the RESULT handle,
    the same call twice. `source` is the schema's oracle fixture path (provenance of its expectations: a Mojo test
    reads it; no adapter does)."""
    entry = {"function": f["_path"]}
    # lane VERIFY-COVER: why the core verify has no lane for it, in one sentence (tools/ops/gen_verify_table.py)
    if (f.get("conformance") or {}).get("verify_none"):
        entry["verify_none"] = f["conformance"]["verify_none"]
    if (f.get("conformance") or {}).get("verify"):
        # lane wire-gen (nn1 W9, misc-a W-VERIFY-1): the function's own verify lane (tools/ops/gen_verify_table.py)
        entry["verify"] = f["conformance"]["verify"]
    if "c_pending" in f:
        entry["skip"] = "c_pending"
        return entry
    entry["source"] = f.get("fixture")
    entry["cases"] = [inline_case(c) for c in cases]
    if not estimator_cases and not any(not c.get("refusal") for c in entry["cases"]):
        # w5-glcm: no succeeding case among the lanes' cases: its first plain core-verify lane's call (verify_lane_case)
        from_lane = verify_lane_case(f, lanes)
        if from_lane is not None:
            entry["cases"].append(from_lane)
    if estimator_cases:
        # p1a W3 (lane wire-gen; WIRE_WAVE1_CONTRACT.md G3): the cases that MAKE an estimator state first, resolved
        # (arrays as data), replayed by capi/tests/function_smoke.c from the case file's X records
        # (MOJOLEARN_FUNCTION_ESTIMATOR_CASES, function_cases_load.h) and by tools/ops/gen_verify_table.py as the function's lane
        entry["estimator_cases"] = list(estimator_cases)
    entry["owes_case"] = len(entry["cases"]) == 0 and not estimator_cases
    given = (f.get("conformance") or {}).get("refusal")
    if given is not None:
        entry["refusal"] = dict(given)
        entry["refusal"]["text"] = gen.classed(given.get("text"))  # lane core9: as the C library records it
    else:
        try:
            entry["refusal"] = gen.refusal_case(dict(as_estimator(f), name=f["name"]))
        except gen.SchemaError:
            entry["refusal"] = None
    # lane core9: a function with its own unknown-keyword words ("unknown_text") refuses in them
    entry["unknown_keyword"] = (f["unknown_text"].replace("{key}", "bogus") if f.get("unknown_text")
                                else "TypeError: %s() got an unexpected keyword argument 'bogus'" % f["name"])
    entry["data_outputs"] = [o["name"] for o in f["outputs"] if o["kind"] == "data" and not o.get("hidden")]
    # lane AUDIT-ADAPTERS2 (lane fnfix's open doubt): a function that reads or writes PROCESS STATE (the schema's
    # "process_state": set_numeric_profile answers the default it replaces; activity_begin / _end start and read one
    # record) answers differently by definition when called twice, and a second call changes the process for every
    # later case: such a function is called ONCE. Every adapter's replay reads this word (C: describe's
    # MOJOLEARN_FUNCTION_PROCESS_STATE, capi/tests/function_smoke.c replay_case), so no template keeps its own list.
    entry["twice"] = not f.get("process_state")
    return entry


def inline_case(c):
    """A lane's case as data (lane P3-W1B): its values, its arrays with their elements, its expectations and refusal,
    and `source` (where the expectations come from: an oracle fixture or a source file:line, for a person)."""
    # lane core9: the expected refusal as the C library records it (the default class word, gen_member_schema.classed)
    out = {"source": c["fixture"], "values": c.get("values", []), "arrays": c.get("arrays", []),
           "expect": c.get("expect", []), "refusal": member_schema().classed(c.get("refusal"))}
    if c.get("column", "any") != "any":
        out["column"] = c["column"]  # p1a W4 (lane wire-gen): replayed by a GPU library only
    return out


def conformance_text(gen, functions, digest, cases=(), estimator_cases=()):
    """The function conformance document (its text, read in memory into capi/tests/conformance.d' X records;
    lane cases-one: no file): one entry per function, each with its lanes' cases inline (`cases`: the
    [(file, case)] of `load_cases`, bounded by CASE_ELEMENTS_MAX; `estimator_cases`: `load_estimator_cases`')."""
    by_function = {}
    for _name, c in cases:
        by_function.setdefault(c["function"], []).append(c)
    by_estimator = {}
    for _name, c in estimator_cases:
        by_estimator.setdefault(c["function"], []).append(c)
    # w5-glcm: the core verify's FUNCTION lanes by function path, in the files' order (`verify_lane_case`; gen_member_schema
    # `load_all` set LOADED["verify_lanes"]: none when it did not run)
    lanes = {}
    for lane in (getattr(gen, "LOADED", None) or {}).get("verify_lanes") or ():
        if isinstance(lane, dict) and isinstance(lane.get("function"), str):
            lanes.setdefault(lane["function"], []).append(lane)
    out = {"generated": "tools/ops/gen_function_schema.py from core/schema/functions/*.json and "
                        "capi/tests/function_conformance_<lane>.json; do not edit",
           "schema_hash": digest, "case_elements_max": CASE_ELEMENTS_MAX,
           "functions": [conformance_entry(gen, f, by_function.get(f["_path"], ()), by_estimator.get(f["_path"], ()),
                                           lanes.get(f["_path"], ()))
                         for f in functions]}
    # lane json-compact: compact, one function per line (gen_member_schema.record_lines_json; was indent=2)
    return gen.record_lines_json(out)


# ---- THE LANES' CASES (function_conformance_<lane>.json -> function conformance in memory -> conformance.d)


def load_cases(gen, functions):
    """Every case of capi/tests/function_conformance_<lane>.json (F0 SHARED NEEDS "R2"), rule zero applied: [(file,
    case)] in file order. A case names a function of the schema; its arrays and values are the call's."""
    paths = {f["_path"] for f in functions}
    by_path = {f["_path"]: f for f in functions}  # lane adapters-thin: `nested_expect` reads the function's outputs
    out = []
    # (lane wire-gen, p1a W4: capi/tests/function_gpu_cases_<lane>.json, the same case form, every case "column":
    # "gpu": a GPU library replays it, a CPU library skips it, counted)
    files = [(p, "any") for p in sorted(CASES_DIR.glob("function_conformance_*.json"))] + \
            [(p, "gpu") for p in sorted(CASES_DIR.glob("function_gpu_cases_*.json"))]
    for path, column in files:
        doc = gen.parse_json(path)
        where = "capi/tests/" + path.name
        if doc is None or not gen._keys(doc, CASE_FILE_KEYS, where):
            continue
        wrong = []
        doc = function_schema_file.expand_cases(doc, wrong)
        for text in wrong:
            gen.problem(where, text)
        if not isinstance(doc.get("cases"), list):
            gen.problem(where, "cases is a list")
            continue
        for k, c in enumerate(doc["cases"]):
            w = "%s case %d" % (where, k)
            if column == "gpu" and isinstance(c, dict):
                if c.get("column", "gpu") not in ("gpu", "gpu_identical", "gpu_fast", "gpu_fast_cuda_hip"):
                    # a GPU library's, or one mode's (lane wire6), or the fast NVIDIA / AMD one's
                    gen.problem(w, "a case of a function_gpu_cases file is a GPU library's (\"column\": \"gpu\")")
                # lane wire6: the case's own GPU word kept (was overwritten with "gpu", losing gpu_identical)
                c = dict(c, column=c.get("column", "gpu"))
            if check_case(gen, c, w, paths):
                out.append((path.name, nested_expect(by_path.get(c.get("function")), c)))
    return out


def nested_expect(f, c):
    """lane adapters-thin (rows 2, 20; core/function_call.mojo `_nest_outputs`): a case's expectations named as the core
    now answers its RESULT: an output cut by "split_by" expected as its parts "<out>.<j>" (the stated flat values cut by
    the sizes expectation, lengths / ends / offsets, less split_minus) with the sizes output's expectation dropped; an
    unnamed ARRAY LIST's per-item "<list>_<out>_<i>" and an entry list's "<out>_<i>" expected as "<out>.<i>". The lane
    files keep Python's flat words (their source); this is the layout the runners read. Layout only."""
    if f is None or not c.get("expect"):
        return c
    outs = {o["name"]: o for o in f.get("outputs") or [] if isinstance(o, dict)}
    lists = {a["name"] for a in f.get("arrays") or [] if isinstance(a, dict) and a.get("list") and not a.get("named")}
    per_item = {o["name"]: o["per_item"] for o in outs.values() if o.get("per_item") in lists}
    entry_lists = {n for n, o in outs.items() if o.get("list") and o.get("entry")}
    by_name = {x.get("name"): x for x in c["expect"] if isinstance(x, dict)}
    dropped, expect = set(), []
    for x in c["expect"]:
        name = x.get("name", "") if isinstance(x, dict) else ""
        o = outs.get(name)
        sizes = by_name.get(o.get("split_by")) if o is not None and isinstance(o.get("split_by"), str) else None
        if sizes is not None and "values" in x:
            marks = [int(v) for v in sizes.get("values") or []]
            ends = o.get("split_ends")
            if ends == "offsets":
                marks = marks[1:]
            at, part = 0, 0
            for m in marks:
                n = (m - at) if ends else (m - int(o.get("split_minus") or 0))
                expect.append(dict(x, name="%s.%d" % (name, part), values=list(x["values"][at:at + n])))
                at += n
                part += 1
            dropped.add(o["split_by"])
            continue
        renamed = name
        for out_name, lst in per_item.items():
            prefix = "%s_%s_" % (lst, out_name)
            if name.startswith(prefix) and name[len(prefix):].isdigit():
                renamed = "%s.%s" % (out_name, name[len(prefix):])
        for out_name in entry_lists:
            prefix = out_name + "_"
            if name.startswith(prefix) and name[len(prefix):].isdigit():
                renamed = "%s.%s" % (out_name, name[len(prefix):])
        expect.append(dict(x, name=renamed) if renamed != name else x)
    return dict(c, expect=[x for x in expect if not (isinstance(x, dict) and x.get("name") in dropped)])


def load_estimator_cases(gen, functions, estimators=None):
    """p1a W3 (lane wire-gen): every case of capi/tests/function_estimator_cases_<lane>.json, rule zero applied,
    resolved: each array given as {"key", "fixture": <a name of the file's "fixtures">} becomes the case array form
    {key, dtype, rows, cols, data}. [(file, case)] in file order. A case MAKES a state (make: estimator, construct
    values as the E records'), fits it first when it gives "prefit", calls the function with the state as the value
    of its estimator param, and compares with a SECOND state made the same way running the plain method `same_as`."""
    by_path = {f["_path"]: f for f in functions}
    # genfix (rounds 5-6): the estimators of the load these cases belong to: the ones the caller passes; else this
    # instance's own (load_functions filled them, or a test set them); only when this instance has none (it is a
    # second instance of the one load_functions filled: its __main__) gen_member_schema's record of its last load
    if estimators is not None:
        _ESTIMATORS.clear()
        _ESTIMATORS.update({e["name"]: e for e in estimators if isinstance(e, dict) and isinstance(e.get("name"), str)})
    elif not _ESTIMATORS:
        _ESTIMATORS.update({e["name"]: e for e in getattr(gen, "LOADED", {}).get("estimators", [])
                            if isinstance(e, dict) and isinstance(e.get("name"), str)})
    out = []
    for path in sorted(CASES_DIR.glob("function_estimator_cases_*.json")):
        doc = gen.parse_json(path)
        where = "capi/tests/" + path.name
        if doc is None or not gen._keys(doc, ESTIMATOR_CASE_FILE_KEYS, where):
            continue
        fixtures = doc.get("fixtures") or {}
        if not isinstance(fixtures, dict) or not isinstance(doc.get("cases"), list):
            gen.problem(where, "fixtures is {name: {dtype, rows, cols, data}} and cases a list")
            continue
        named = {}
        for name, a in fixtures.items():
            fa = dict(a, key=name) if isinstance(a, dict) else a
            if check_case_arrays(gen, [fa], "%s fixture %s" % (where, name)):
                named[name] = fa
        for k, c in enumerate(doc["cases"]):
            w = "%s case %d" % (where, k)
            resolved = check_estimator_case(gen, c, w, by_path, named)
            if resolved is not None:
                out.append((path.name, resolved))
    return out


def _resolve_arrays(gen, arrays, w, named):
    """[{key, fixture}] -> the case array form (None on a problem)."""
    if not isinstance(arrays, list):
        gen.problem(w, "arrays is a list of {\"key\", \"fixture\"}")
        return None
    out = []
    for a in arrays:
        if not isinstance(a, dict) or set(a) != {"key", "fixture"} or a.get("fixture") not in named \
                or not isinstance(a.get("key"), str):
            gen.problem(w, "an array is {\"key\": <the call's key>, \"fixture\": <a name of the file's fixtures>}")
            return None
        out.append(dict(named[a["fixture"]], key=a["key"]))
    return out


def check_estimator_case(gen, c, w, by_path, named):
    """One estimator case (p1a W3), checked and resolved (None on a problem)."""
    if not isinstance(c, dict) or not gen._keys(c, ESTIMATOR_CASE_KEYS, w):
        return None
    f = by_path.get(c.get("function"))
    if f is None:
        gen.problem(w, "function %r is not a public path of the function schema" % (c.get("function"),))
        return None
    est_params = [p["name"] for p in f["params"] if isinstance(p, dict) and p.get("type") == "estimator"]
    if not f.get("takes_estimator") or len(est_params) != 1:
        gen.problem(w, "an estimator case's function takes ONE estimator param (it receives the made state)")
        return None
    if not isinstance(c.get("fixture"), str) or not c["fixture"]:
        gen.problem(w, "fixture names where the expectation comes from (the source file:line)")
    column = c.get("column", "any")
    if column not in CASE_COLUMNS:
        gen.problem(w, "column is %s" % " / ".join(CASE_COLUMNS))
        return None
    make = c.get("make")
    if not isinstance(make, dict) or not gen._keys(make, ESTIMATOR_MAKE_KEYS, w + " make"):
        if not isinstance(make, dict):
            gen.problem(w, "make is {\"estimator\": <a schema estimator>, \"construct\": [values]}")
        return None
    est = _ESTIMATORS.get(make.get("estimator"))
    if est is None or "c_pending" in est:
        gen.problem(w, "make.estimator %r is no served schema estimator" % (make.get("estimator"),))
        return None
    pnames = [p.get("name") for p in est.get("params", []) if isinstance(p, dict)]
    construct = make.get("construct", [])
    if not isinstance(construct, list):
        gen.problem(w, "make.construct is a list")
        return None
    for v in construct:
        if not isinstance(v, dict) or not gen._keys(v, ESTIMATOR_CONSTRUCT_KEYS, w + " construct") \
                or v.get("param") not in pnames or v.get("kind") not in gen.CONSTRUCT_KINDS \
                or (v.get("kind") == "array" and not gen._is_int(v.get("cols"))):
            gen.problem(w, "a construct value is {param: a param of %s, kind (%s), value, cols (an array's)}" % (
                make.get("estimator"), " / ".join(gen.CONSTRUCT_KINDS)))
            return None
    # a make constructs the estimator by name with exactly these values (no conformance_construct is merged in), so
    # every REQUIRED constructor parameter is given here; was not checked, and parallel_ensemble.fit_feature_freq's
    # make of ExperimentalTwoLevelFeatureFreq without its required sources reached the GPU column's verify as
    # "missing 1 required positional argument: 'sources'" (AMD core verify, 2026-12-17)
    given = {v.get("param") for v in construct}
    missing = [p.get("name") for p in est.get("params", [])
               if isinstance(p, dict) and p.get("required") and p.get("name") not in given]
    if missing:
        gen.problem(w, "make.construct gives no value of %s's required %s" % (
            make.get("estimator"), ", ".join(str(m) for m in missing)))
        return None
    values = c.get("values", [])
    if not check_case_values(gen, values, w):
        return None
    if any(v.get("key") == est_params[0] for v in values):
        gen.problem(w, "the value %r is the made state (the case gives no value of that key)" % est_params[0])
    arrays = _resolve_arrays(gen, c.get("arrays", []), w, named)
    prefit = None
    if "prefit" in c:
        if not isinstance(c["prefit"], dict) or set(c["prefit"]) != {"arrays"}:
            gen.problem(w, "prefit is {\"arrays\": [{key, fixture}]} (the plain fit the state gets first)")
            return None
        prefit = _resolve_arrays(gen, c["prefit"]["arrays"], w + " prefit", named)
        if prefit is None:
            return None
    if "same_as_function" in c:
        # genfix (round 4): the twin is ANOTHER FUNCTION given the second made state (p1b2: the multi-GPU
        # parallel_model_selection.cross_val_score against model_selection.cross_val_score): {"function": a public
        # path, "values", "arrays", "outputs" (optional {<this function's output>: <the twin's output>}; default every
        # visible output against the twin's output of that name)}; capi/tests/function_smoke.c `same_function`
        sf = c["same_as_function"]
        if "same_as" in c or not isinstance(sf, dict) or not set(sf) <= {"function", "values", "arrays", "outputs"}:
            gen.problem(w, "same_as_function is {\"function\", \"values\", \"arrays\", \"outputs\"}, instead of same_as")
            return None
        twin = by_path.get(sf.get("function"))
        if twin is None:
            gen.problem(w, "same_as_function.function %r is no public path of the function schema" % (
                sf.get("function"),))
            return None
        if not check_case_values(gen, sf.get("values", []), w + " same_as_function values"):
            return None
        twin_arrays = _resolve_arrays(gen, sf.get("arrays", []), w + " same_as_function", named)
        outs = [o.get("name") for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
        touts = [o.get("name") for o in twin["outputs"] if isinstance(o, dict) and not o.get("hidden")]
        pairs = sf.get("outputs") or {o: o for o in outs}
        if not isinstance(pairs, dict) or not all(k in outs and v in touts for k, v in pairs.items()):
            gen.problem(w, "same_as_function.outputs pairs an output of %s with an output of %s" % (
                f["name"], sf.get("function")))
            return None
        if arrays is None or twin_arrays is None:
            return None
        return {"function": f["_path"], "source": c["fixture"], "column": column, "estimator_key": est_params[0],
                "make": {"estimator": make["estimator"], "construct": list(construct)},
                "prefit": prefit, "values": list(values), "arrays": arrays,
                "same_as": {"method": "", "arrays": twin_arrays, "keywords": list(sf.get("values", [])),
                            "outputs": dict(pairs)},
                "same_function": sf["function"], "compare": "outputs"}
    same = c.get("same_as")
    if not isinstance(same, dict) or not gen._keys(same, ESTIMATOR_SAME_KEYS, w + " same_as"):
        if not isinstance(same, dict):
            gen.problem(w, "same_as is {\"method\", \"arrays\", \"keywords\", \"outputs\"}")
        return None
    methods = [m.get("name") for m in est.get("methods", []) if isinstance(m, dict)]
    if same.get("method") not in methods:
        gen.problem(w, "same_as.method %r is no method of %s" % (same.get("method"), make["estimator"]))
        return None
    same_arrays = _resolve_arrays(gen, same.get("arrays", []), w + " same_as", named)
    keywords = same.get("keywords", [])
    if not check_case_values(gen, keywords, w + " same_as keywords"):
        return None
    outs = [o.get("name") for o in f["outputs"] if isinstance(o, dict) and not o.get("hidden")]
    pairs = same.get("outputs", {})
    if not isinstance(pairs, dict) or not all(k in outs and v in methods for k, v in pairs.items()):
        gen.problem(w, "same_as.outputs is {<an output of %s>: <the method of %s whose output it equals>}" % (
            f["name"], make["estimator"]))
        return None
    if arrays is None or same_arrays is None:
        return None
    if not pairs and same["method"] not in ("fit", "partial_fit"):
        # lane wire-gen2 (contract A10.5: function_smoke refuses compare 1 with no listed outputs): every visible
        # output of the function by name, each against the twin method's output of that name
        pairs = {o: same["method"] for o in outs}
    return {"function": f["_path"], "source": c["fixture"], "column": column, "estimator_key": est_params[0],
            "make": {"estimator": make["estimator"], "construct": list(construct)},
            "prefit": prefit, "values": list(values), "arrays": arrays,
            "same_as": {"method": same["method"], "arrays": same_arrays, "keywords": list(keywords),
                        "outputs": dict(pairs)},
            # a fit function's state is compared by its digest (mojolearn_member_digest); a prediction's outputs
            # bit for bit with the plain method's
            "compare": "digest" if same["method"] in ("fit", "partial_fit") else "outputs"}


def check_case(gen, c, w, paths):
    if not gen._keys(c, CASE_KEYS, w):
        return False
    ok = True
    if c.get("function") not in paths:
        gen.problem(w, "function %r is not a public path of the function schema" % (c.get("function"),))
        ok = False
    if not isinstance(c.get("fixture"), str) or not c["fixture"]:
        gen.problem(w, "fixture names where the expectations come from (an oracle fixture, or the source file:line)")
    if c.get("column", "any") not in CASE_COLUMNS:
        # p1a W4 (lane wire-gen): "gpu" a case a GPU library replays (a CPU library skips it, counted)
        gen.problem(w, "column is %s" % " / ".join(CASE_COLUMNS))
        ok = False
    ok = check_case_values(gen, c.get("values", []), w) and ok
    ok = check_case_arrays(gen, c.get("arrays", []), w) and ok
    return check_case_tail(gen, c, w) and ok


def check_case_values(gen, values, w):
    """A case's values (and an estimator case's make / call values): {key, kind, number | integer | text | tuple |
    texts | integers}."""
    ok = True
    if not isinstance(values, list):
        gen.problem(w, "values is a list")
        return False
    for v in values:
        if not gen._keys(v, CASE_VALUE_KEYS, w + " value") or v.get("kind") not in CASE_KINDS \
                or not isinstance(v.get("key"), str):
            gen.problem(w, "a value is {key, kind (%s), number | integer | text | tuple | texts | integers | dict}"
                        % " / ".join(CASE_KINDS))
            ok = False
        elif v["kind"] == "numbers" and not (isinstance(v.get("tuple"), list) and all(gen._is_num(x)
                                                                                     for x in v["tuple"])):
            gen.problem(w, "a numbers value gives its tuple")
            ok = False
        elif v["kind"] == "texts" and not (isinstance(v.get("texts"), list) and all(isinstance(x, str)
                                                                                   for x in v["texts"])):
            # W2-GEN (audit-p3-f4 S-SIG-CASE): MOJOLEARN_VALUE_TEXTS
            gen.problem(w, "a texts value gives its texts (a list of strings)")
            ok = False
        elif v["kind"] == "integers" and not (isinstance(v.get("integers"), list) and all(gen._is_int(x)
                                                                                         for x in v["integers"])):
            # W2-GEN (audit-p3-f6b SN-INTS): MOJOLEARN_VALUE_INTEGERS
            gen.problem(w, "an integers value gives its integers (a list of ints)")
            ok = False
        elif v["kind"] == "dict" and not (isinstance(v.get("dict"), dict) and v["dict"] and all(
                isinstance(k, str) and (isinstance(x, (bool, str)) or gen._is_num(x)) for k, x in v["dict"].items())):
            # audit w530-t3a: MOJOLEARN_VALUE_DICT, the member cases' form (text keys; number, bool or text values)
            gen.problem(w, "a dict value gives its dict (a non-empty object of text keys and number / bool / text "
                           "values)")
            ok = False
        elif ("shape" in v or "dtype" in v) and not _shaped_case_value(gen, v):
            # lane w560-array-params: a numbers / integers value of a stated shape and element type
            gen.problem(w, "a shaped value is a numbers / integers value with shape (1 .. 8 extents holding its "
                           "elements) and dtype (%s)" % " / ".join(SHAPED_CASE_DTYPES))
            ok = False
    return ok


#: the element types of a shaped case value (lane w560-array-params; capi/tests/function_cases_load.h `fcl_shaped`)
SHAPED_CASE_DTYPES = ("F32", "F64", "I8", "U8", "I16", "U16", "I32", "U32", "I64", "BOOL")


def _shaped_case_value(gen, v):
    """A numbers / integers case value's shape and dtype hold (lane w560-array-params)."""
    items = v.get("tuple") if v.get("kind") == "numbers" else v.get("integers")
    shape = v.get("shape")
    if v.get("kind") not in ("numbers", "integers") or not isinstance(items, list) or not isinstance(shape, list):
        return False
    if not 1 <= len(shape) <= 8 or not all(gen._is_int(e) and e >= 0 for e in shape):
        return False
    count = 1
    for e in shape:  # small-loop(the axes of one case value)
        count *= e
    return count == len(items) and v.get("dtype", "F64") in SHAPED_CASE_DTYPES


def check_case_arrays(gen, arrays, w):
    """A case's arrays as data: {key, dtype, rows, cols, data, shape}."""
    ok = True
    if not isinstance(arrays, list):
        gen.problem(w, "arrays is a list")
        return False
    for a in arrays:
        if not gen._keys(a, CASE_ARRAY_KEYS, w + " array") or a.get("dtype") not in CASE_C_TYPES \
                or not gen._is_int(a.get("rows")) or not gen._is_int(a.get("cols", 0)) \
                or not isinstance(a.get("data"), list) or not isinstance(a.get("key"), str):
            gen.problem(w, "an array is {key, dtype (%s), rows, cols (0: a vector), data, shape}"
                        % " / ".join(CASE_C_TYPES))
            ok = False
            continue
        shape = a.get("shape")
        if shape is not None and (not isinstance(shape, list) or len(shape) > RANK_MAX
                                  or not all(gen._is_int(x) and x >= 0 for x in shape)):
            # W2-GEN (audit-p3-f6b SN-CASE-RANK): the extents, rank 0 .. 8; rows / cols stay the flat view
            gen.problem(w, "array %s's shape is a list of at most %d extents" % (a["key"], RANK_MAX))
            ok = False
        if a["dtype"] == "TEXT":
            # audit-p3-f6b SN-TEXT: rows values; cols their UTF-8 bytes with each NUL
            nbytes = sum(len(s.encode("utf-8")) + 1 for s in a["data"] if isinstance(s, str))
            if not all(isinstance(s, str) for s in a["data"]) or len(a["data"]) != a["rows"] or a.get("cols") != nbytes:
                gen.problem(w, "a TEXT array's data are its rows strings and its cols their bytes with each NUL (%d)"
                            % nbytes)
                ok = False
            continue
        parts = CASE_DTYPE_PARTS.get(a["dtype"], 1)
        if len(a["data"]) != parts * a["rows"] * max(a.get("cols", 0), 1):
            gen.problem(w, "array %s holds %d elements, rows x cols%s is %d" % (
                a["key"], len(a["data"]), " x 2 (re, im)" if parts == 2 else "",
                parts * a["rows"] * max(a.get("cols", 0), 1)))
            ok = False
        elif not all(gen._is_number_word(x) for x in a["data"]):
            gen.problem(w, "array %s's data are numbers (\"inf\" / \"-inf\" / \"nan\" for those)" % a["key"])
            ok = False
        elif a["dtype"] in ("I32", "I64", "U8", "U32", "I8", "BF16", "BOOL", "DATETIME_NS") and not all(
                gen._is_int(x) for x in a["data"]):
            gen.problem(w, "array %s's data are integers (dtype %s)" % (a["key"], a["dtype"]))
            ok = False
    return ok


def check_case_tail(gen, c, w):
    """A case's size bound, expectations and refusal."""
    ok = True
    elements = sum(len(a.get("data") or []) for a in c.get("arrays", []) if isinstance(a, dict))
    elements += sum(len(x.get("values") or []) for x in c.get("expect", []) if isinstance(x, dict))
    if elements > CASE_ELEMENTS_MAX:
        # lane P3-W1B: the cases travel inline in capi/tests/conformance.d for every language's runner
        gen.problem(w, "a conformance case carries its arrays and expectations inline: at most %d elements, this one "
                    "%d (a larger fixture belongs in the function's Mojo test)" % (CASE_ELEMENTS_MAX, elements))
        ok = False
    for x in c.get("expect", []):
        if not gen._keys(x, CASE_EXPECT_KEYS, w + " expect") or not isinstance(x.get("name"), str) \
                or not isinstance(x.get("values", []), list) \
                or not all(gen._is_number_word(v) for v in x.get("values", [])) \
                or not gen._is_num(x.get("tolerance", 0)) or not gen._is_num(x.get("rtol", 0)) or ("values" not in x and "text" not in x
                                                              and "contains" not in x):
            gen.problem(w, "an expectation is {name, values and / or text or contains, tolerance (0: the same bits), "
                        "dtype, shape}")
            ok = False
            continue
        if "text" in x and not isinstance(x["text"], str):
            gen.problem(w, "an expectation's text is the TEXT field's exact value")
            ok = False
        if "contains" in x and (not isinstance(x["contains"], str) or not x["contains"] or "text" in x):
            gen.problem(w, "an expectation's contains is a nonempty text the TEXT field holds (not beside text)")
            ok = False
        if "dtype" in x and x["dtype"] not in CASE_C_TYPES:
            gen.problem(w, "an expectation's dtype is the field's dtype name (%s)" % " / ".join(CASE_C_TYPES))
            ok = False
        if "shape" in x and (not isinstance(x["shape"], list) or len(x["shape"]) > RANK_MAX
                             or not all(gen._is_int(e) and e >= 0 for e in x["shape"])):
            gen.problem(w, "an expectation's shape is a list of at most %d extents" % RANK_MAX)
            ok = False
    if c.get("refusal") is not None and not isinstance(c["refusal"], str):
        gen.problem(w, "refusal is the exact text, or null (the call succeeds)")
        ok = False
    if c.get("refusal") and c.get("expect"):
        gen.problem(w, "a refused case expects no outputs")
    return ok


# (lane thin2-core, 2026-12-09: the C copy of the lanes' cases, capi/tests/function_conformance.h, and its writers
# cases_c_text / _c_values / _c_arrays / _c_case_tail / estimator_cases_c_lines / _c_number / _text_bytes /
# _array_data are deleted: capi/tests/function_smoke.c reads the X records of capi/tests/conformance.d at startup
# (capi/tests/function_cases_load.h, the same field rules). The last commit with them: c647e7a0cd.)


# ---- THE COMMAND LINE CANNOT DRIFT: a command-line function against the shipped adapter's commands
# (lane old-python-core r3 G, 2026-12-08: the comparison of each function's signature and defaults with the old
# package's Python def (bindings/mojolearn/*.py, read with ast) is gone with that package; the schema is the one
# source of the signature. Lane legacy-py, 2026-12-10: the provenance "python" key is retired; the command-line form
# is the "command" key)


def cli_problems(functions):
    """Each function with a `command` ("python -m mojolearn <words> [--flag]"): its words and flag are the shipped
    adapter's (`_cli_words`); one text per difference."""
    problems = []
    commands = None  # genfix3: the shipped adapter's command words (`_cli_words`), read once when a CLI form needs them
    for f in functions:
        cli = COMMAND_RE.match(f["command"]) if isinstance(f.get("command"), str) else None
        if cli:
            if commands is None:
                commands = _cli_words()
            if commands is None:
                problems.append("%s: command %r: no CLI_COMMANDS in %s to read the command from" % (
                    f["_path"], f["command"], CLI_TEMPLATE.relative_to(REPO)))
                continue
            parsers, flags = commands
            for word in cli.group(1).split():
                if word not in parsers:
                    problems.append("%s: command %r: no command %r in the shipped adapter's CLI_COMMANDS (%s)" % (
                        f["_path"], f["command"], word, CLI_TEMPLATE.relative_to(REPO)))
            if cli.group(2) and cli.group(2).strip() not in flags:
                problems.append("%s: command %r: no flag %r in the shipped adapter's CLI_SELECTORS (%s)" % (
                    f["_path"], f["command"], cli.group(2).strip(), CLI_TEMPLATE.relative_to(REPO)))
    return problems


#: lane verify-in-core round 2: the SHIPPED adapter's command line, read from its template (the generated
#: python_capi/mojolearn_capi/__main__.py is written from these): the old package's argparse (bindings/mojolearn/
#: __main__.py, _verify*.py) is deleted with the old Python verify
CLI_TEMPLATE = REPO / "tools" / "ops" / "adapter_templates" / "python_template.py"


def _cli_words():
    """(subcommand words, flags) of the shipped Python adapter's command line (`python -m mojolearn ...`): the words of
    the template's CLI_COMMANDS (each command's words, "conformance export" both) and `verify`, and the flags of its
    CLI_SELECTORS, CLI_PROFILE_SWITCHES and `--coverage`, read as literals from the template's source (never imported:
    it imports the adapter plan); None when the template has none."""
    if not CLI_TEMPLATE.exists():
        return None
    tree = ast.parse(CLI_TEMPLATE.read_text())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("CLI_COMMANDS", "CLI_SELECTORS", "CLI_PROFILE_SWITCHES"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    if "CLI_COMMANDS" not in found:
        return None
    parsers = {"verify"}
    for command, _path in found["CLI_COMMANDS"]:
        parsers.update(command.split())
    flags = {"--coverage"} | {s[0] for s in found.get("CLI_SELECTORS", ())} | set(found.get("CLI_PROFILE_SWITCHES", ()))
    return parsers, flags


def outputs_of(gen, functions, abi, digest, estimators=None):
    """Every generated file's text; the lanes' cases are loaded (rule zero) here (raises SchemaError on a problem).
    `estimators` (gen_member_schema `load_all`'s) gives the member conformance records of capi/tests/conformance.d;
    without them the case file is not among the outputs."""
    # lane cases-one (2026-12-10; json-compact-PLAN-B step 2): the member conformance document, built in memory before
    # anything below reads the estimators (gen_member_schema.py's own `main` built it from the freshly loaded schema
    # too; it was read back here from capi/tests/conformance.json, which is no file any more). It passes through its
    # JSON TEXT (record_lines_json, then json.loads in `cases_from_texts`), so every value reaches the case file as
    # the type the file held (a tuple a list, a key a string): the same bytes as before. `load_all` set what
    # `conformance_text` reads (LOADED["verify_lanes"]), so gen_member_schema.py need not run first.
    member_doc = None if estimators is None else gen.conformance_text(estimators, digest)
    del gen._PROBLEMS[:]
    cases = load_cases(gen, functions)
    estimator_cases = load_estimator_cases(gen, functions, estimators)  # lane wire-gen (p1a W3); genfix round 6: that load
    if gen._PROBLEMS:
        raise gen.SchemaError("%d rule-zero problems:\n" % len(gen._PROBLEMS) + "\n".join(
            "RULE ZERO " + x for x in gen._PROBLEMS))
    function_doc = conformance_text(gen, functions, digest, cases, estimator_cases)
    # lane w55-fn-verify-tables: the table is the packed modules of `packed_outputs` (the rows per unit, their single
    # and split forms, the layout decoder, the index MOJO_OUT)
    out = dict(packed_outputs(gen, functions, abi))
    out[C_OUT] = c_text(gen, functions, digest)
    if member_doc is not None:
        # lane adapters-thin (Layer 3): THE ONE SET OF CASES the C program and every tool reads (tools/ops/
        # conformance_cases.py), from gen_member_schema.py's member conformance document and this generator's function
        # document (lane cases-one: both in memory; function_conformance.json is no file either)
        # (2026-12-15) and the default-settings cases, one per public function and method (conformance_cases.py
        # `default_records`): each function's outputs present or absent at its defaults, read from the schema here
        # (lane w1285: one file a unit, and the index)
        out.update(case_outputs(gen, estimators, functions, member_doc, function_doc))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write-order", action="store_true",
                    help="write core/schema/function_table_order.txt once, from today's order (THE FUNCTION TABLE'S ORDER "
                         "IS APPEND-ONLY); refused when the file is there: a function added is appended to it by hand")
    args = ap.parse_args()
    gen = member_schema()
    order = function_order_path()
    if args.write_order and order.exists():
        print("gen_function_schema: %s is there: append the path of a function added to its end" % order.relative_to(SRC))
        return 1
    try:
        _estimators, functions, _constants, digest = gen.load_all()
        outputs = outputs_of(gen, functions, gen.abi_numbers(), digest, _estimators)
    except (gen.SchemaError, ValueError, KeyError, StopIteration) as e:
        print("gen_function_schema: %s" % e)
        return 1
    if args.write_order:
        order.write_text(function_order_text(len(functions)), encoding="utf-8")
        print("gen_function_schema: wrote %s (base %d: no index moves)" % (order.relative_to(SRC), len(functions)))
    drift = cli_problems(functions)
    if not order.exists() and FUNCTION_DIR.exists():
        # (the order is then the schema files': a function added moves every index after it. Said, not failed, here: a
        # test's schema directory has no such file; tools/tests/test_gen_function_schema.py holds the checkout to it)
        print("gen_function_schema: no %s: run python3 tools/ops/gen_function_schema.py --write-order once and commit it"
              % FUNCTION_ORDER_NAME)
    for text in drift:
        print("CLI %s" % text)
    # (2026-12-15) the default-settings cases: every public operation has one or a listed reason
    # (capi/tests/default_cases_listed.json); the problems fail the run (the files are written all the same, so the
    # cases that were made can be replayed)
    report = conformance_cases().DEFAULT_REPORT
    for text in report.get("lines", ()):
        print("gen_function_schema: %s" % text)
    for text in report.get("not_made", ()):
        print("gen_function_schema: construction not made: %s" % text)
    for kind in ("functions", "methods"):
        for op, mark in sorted((report.get("ops") or {}).get(kind, {}).items()):
            if mark[0] == "listed":
                print("gen_function_schema: listed %s %s: %s" % (kind[:-1], op, mark[1]))
    for text in report.get("problems", ()):
        print(text)
    drift = drift + list(report.get("problems", ()))
    differ = 0
    for path, text in outputs.items():
        old = path.read_text(encoding="utf-8") if path.exists() else None
        if args.check:
            if old != text:
                print("FUNCTIONS %s differs from core/schema/functions/*.json: run python3 "
                      "tools/ops/gen_function_schema.py" % path.relative_to(SRC))
                differ += 1
        elif old != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")  # (a part's size and sha256 in the index are of these bytes)
            print("gen_function_schema: wrote %s" % path.relative_to(SRC))
    # a rows module of a unit the map no longer has (or renamed): removed by a run, a difference for --check
    for path in stale_rows(outputs):
        if args.check:
            print("FUNCTIONS %s is of no unit of tools/ops/capi_units.json: run python3 "
                  "tools/ops/gen_function_schema.py" % path.relative_to(SRC))
            differ += 1
        else:
            path.unlink()
            print("gen_function_schema: removed %s (no unit of tools/ops/capi_units.json)" % path.relative_to(SRC))
    for path in stale_cases(outputs):
        if args.check:
            print("FUNCTIONS %s holds no case of this schema: run python3 tools/ops/gen_function_schema.py"
                  % path.relative_to(SRC))
            differ += 1
        else:
            path.unlink()
            print("gen_function_schema: removed %s (it holds no case of this schema)" % path.relative_to(SRC))
    print("gen_function_schema: %d functions, %d files differ, %d command-line and default-case problems"
          % (len(functions), differ, len(drift)))
    return 1 if differ or drift else 0


if __name__ == "__main__":
    sys.exit(main())
