# SPDX-License-Identifier: Apache-2.0
"""FACTS OF AN OPERATION THAT NO ONE SOURCE STATES IN ONE WORD, each read here for tools/ops/gen_catalog.py (the facets
optimizer_declared, program_capturable and gradient_owed; the entry's `gradient_reason`), which tools/ops/capability_coverage.py
counts; and the two that a function's own row does state (`function_declares`: repeatable, elementwise):

  gradient_reason      why an operation without a gradient has none: a word of REASONS, or OWED. From the row of the table
                       src/core/schema/gradient_reasons.tsv that names it, else from its name, for a function that is itself the
                       derivative of another (`reason_of_name`: one rule for every family's _vjp and _backward), else from the kinds
                       of what it answers and takes, as the schema states them (`reason_of_function`, `reason_of_class`), else OWED:
                       nothing says why, so it is work
  program_capturable   whether a saved Program can hold a call of it (`class_capturable`; of a function: plan.py `in_session`)
  optimizer_declared   whether the planner of a Program is told what such a call does to its operands' storage (`node_declares`:
                       src/autograd/op_declared.mojo, run as Python by tools/ops/rule_readers.py)
  residency            which of five classes an operation is in when its arrays lie on the GPU (RESIDENCY; `function_residency`,
                       `class_residency`): from the verify tests that count copies and the record of those that passed on a GPU (PASSED), else
                       from its schema row and its own doc. That a test is WRITTEN and that it PASSED are two classes. `missing` is a lack
                       of evidence, not a copy that was seen. Of an object that one call makes: `object_residency`; of a layer that runs
                       inside a model: `layers_within`
  transfers            what crosses between host and device in one call of it, one word of TRANSFERS and the count (`transfers_of`): no copy,
                       counted copies, a host operation, no array, not known. The class above says what is proven; this, what is copied

A FACT NEVER OUTVOTES THE TABLE: a row is somebody's reading of that operation, and it may say `owed` where the facts would excuse it.
"""
import fnmatch
import functools
import hashlib
import json
import re

import gen_member_schema  # tools/ops, as this file: SEED_PARAMS, the names a seed is given by
import rule_readers

#: where the reasons stand that the schema does not decide
TABLE = "src/core/schema/gradient_reasons.tsv"
#: THE FIXED LIST: a word, and what it says of an operation
REASONS = {
    "integer": "what it answers, or all it could be differentiated in, is whole numbers, categories or places",
    "decision": "it answers a decision or a verdict: constant between the values at which it changes",
    "order": "it answers through a sort order or a nearest-first search: constant between two orders",
    "draw": "it answers a random draw",
    "text": "it answers text, an object or a container, or it declares what another operation runs",
    "undefined": "no derivative is defined: it takes no real number, or its answer is no function of what it takes",
    "second": "it is itself the derivative of another operation: its own is a second derivative, and has no rule",
}
#: the reason of an operation that is a derivative: a second derivative IS defined, so it is counted apart from the other reasons
SECOND = "second"
#: how such an operation's name ends, in every family (dae.solve_dae_vjp, pde.heat_backward, sparse.linalg.operator_args_gradient)
DERIVATIVES = ("_vjp", "_backward", "_args_gradient")
#: the derivative is defined and its rule is not written
OWED = "owed"

INTEGER_DTYPES = {"I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL"}
REAL_DTYPES = {"F16", "BF16", "F32", "F64", "C64", "C128", "SPARSE"}
OBJECT_KINDS = {"state", "self", "object", "estimator", "none"}
#: the words of a value's kinds that hold no real number
WHOLE_KINDS = {"int", "bool", "str", "None"}


class TableError(Exception):
    """A line of the table that is no row of it."""


# ---- the table

def read_table(path):
    """{a path, or a pattern with stars: (its reason, why)} of the table; a line is path, reason and why, a tab between."""
    rows = {}
    for number, line in enumerate(path.read_text().split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != 3 or not all(c.strip() for c in columns):
            raise TableError("%s:%d: a row is a path, a reason and why, a tab between" % (TABLE, number))
        name, reason, why = columns
        if reason not in REASONS and reason != OWED:
            raise TableError("%s:%d: %r is no reason (%s, %s)" % (TABLE, number, reason, ", ".join(REASONS), OWED))
        if name in rows:
            raise TableError("%s:%d: a second row of %s" % (TABLE, number, name))
        rows[name] = (reason, why)
    return rows


def row_of(rows, *paths):
    """The name of the row that speaks of an operation known as `paths` (its own, then its class's): the one that names it, else the
    longest pattern it fits; None for none."""
    for path in paths:
        if path in rows:
            return path
    fits = [name for name in rows if "*" in name and any(fnmatch.fnmatchcase(path, name) for path in paths)]
    return max(fits, key=lambda name: (len(name), name)) if fits else None


def reason_of_name(path):
    """SECOND for a function that is itself a derivative, by its name; None for any other."""
    return SECOND if path.endswith(DERIVATIVES) else None


# ---- the kinds of what an operation answers and takes

def answer_sort(o):
    """What an output holds: "text" (words, bytes of a text, an object), "integer", "real", or None where the schema does not say."""
    kind, dtype = o.get("kind_word") or o.get("kind"), o.get("dtype")
    # (a scalar's "text" is the word of a flag, "bool"; an array's, that its bytes are a text)
    if (kind in OBJECT_KINDS or o.get("kind_name") or o.get("estimator") or o.get("state") or dtype == "TEXT"
            or (o.get("text") and kind != "scalar")):
        return "text"
    if dtype in INTEGER_DTYPES or kind in ("int", "bool") or o.get("positions"):
        return "integer"
    return "real" if dtype in REAL_DTYPES else None


def reason_of_answers(sorts):
    """The reason that the sorts of all an operation's answers give; None where one of them is real or not stated."""
    sorts = set(sorts)
    if sorts <= {"text"}:
        return "text"
    return "integer" if sorts <= {"text", "integer"} else None


def takes_real(arrays, params):
    """Whether an operation takes a real number, as an array or as a value: what a derivative could be asked in. A seed is none."""
    return (any(set(a.get("dtypes") or ["F32"]) & REAL_DTYPES for a in arrays)
            or any(not set((p.get("value") or "value").split("|")) <= WHOLE_KINDS for p in params
                   if p["name"] not in gen_member_schema.SEED_PARAMS))


def reason_of_function(answers, arrays, params):
    """The reason the schema decides of a function; None: it decides none."""
    return reason_of_answers(map(answer_sort, answers)) or (None if takes_real(arrays, params) else "undefined")


def method_sorts(m):
    """The sorts of what a method answers; [] for one that answers its object."""
    if m["outputs"]:
        return [answer_sort(o) for o in m["outputs"]]
    if m["output_form"] == "self":
        return []
    return [answer_sort({"dtype": m["output_dtype"], "positions": m["output_positions"]})]


def reason_of_class(e):
    """The same of a class, by its methods and its fitted attributes: a class that answers nothing (a law's or a kernel's
    declaration, a schedule, the settings of a test) is an object that another operation reads."""
    sorts = [s for m in shown_methods(e) for s in method_sorts(m)]
    sorts += [answer_sort(dict(a, dtype=a.get("as") or a.get("dtype"))) for a in e["offered_attributes"] or e["attributes"]]
    return reason_of_answers(sorts)


def shown_methods(e):
    """The methods a user has; all of them where Python offers none of the class."""
    return e["offered_methods"] or e["methods"]


# ---- where its arrays are

RESIDENT, WRITTEN, HOST_STATED, INAPPLICABLE, MISSING = "resident", "written", "host_stated", "inapplicable", "missing"
#: THE FIVE CLASSES of an operation whose arrays lie on the GPU, asked in this order (`residency`): the word, and what it says
RESIDENCY = {
    RESIDENT: "its verify tests count no copy between host and device in it, and passed on a GPU",
    WRITTEN: "a verify test states that no copy is made in it, and no GPU has passed that test as it stands",
    INAPPLICABLE: "no array crosses: it takes none and answers none",
    HOST_STATED: "its schema row or its doc states what it does on the host",
    MISSING: "none of these: no verify test counts its copies, and nothing states one",
}
#: how a doc states work on the host ("Computed on the CPU whatever device is given", "a step that reads A's structure on the host"). The
#: contract's own sentence, "the same bits on the CPU and on every GPU", states none
STATED_HOST = re.compile(r"\b(?:runs|computed|made|written out|small computation in float64) on the CPU\b(?! and (?:on )?(?:every|a|any))"
                         r"|\bany other on the CPU\b|\bon the host\b", re.I)


def stated_host(doc):
    """The sentence of a doc that states work on the host, "" for none."""
    return next((s.strip() for s in re.split(r"(?<=[.;]) ", doc or "") if STATED_HOST.search(s)), "")


def is_array(o):
    """Whether an output is an array of numbers (a dtype that is not stated is the input's)."""
    return o.get("kind") != "scalar" and answer_sort(o) != "text"


def no_axis(o):
    """Whether an output that is no text is still no array: an object's state, or numbers whose schema row states that they have no
    axis ("shape": "[]": an order, a count, one number). Audit w1302 (lane w1277's request, for_the_merge.txt section 5): a function that
    takes no array and answers these alone crosses nothing, and stood as `missing` for ever, since no test can be generated of a call
    that is lent nothing and whose answer no operation reads. An output whose extents are not stated is an array."""
    return o.get("kind") == "state" or str(o.get("shape")) == "[]"


def is_text(x):
    """Whether an array, taken or answered, is a text and nothing else (one whose bytes are a text says "text")."""
    return (x.get("dtypes") or [x.get("dtype")]) == ["TEXT"] or bool(x.get("text") and x.get("kind") != "scalar")


#: THE RECORD OF WHAT PASSED (capability_coverage.py --record writes it, from the evidence document of a verify run on a GPU): a line a test
#: and vendor, vendor, test, the key of the test's text, commit, a tab between. Only what passed is in it
PASSED = "docs/tests/latest/residency_passed.tsv"
#: the vendors, by the words of the verify columns (tools/ops/release_targets.py), and their names in the report
VENDORS = {"cuda": "nvidia", "hip": "amd", "metal": "apple"}


def test_key(lane):
    """The key of a verify test's text: a test that is changed has not passed."""
    return hashlib.sha256(json.dumps(lane, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def read_passed(path):
    """{(vendor, a verify test): (the key of the text that passed, the commit)} of the record; {} for none."""
    rows = {}
    for number, line in enumerate(path.read_text().split("\n") if path.is_file() else [], 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != 4 or columns[0] not in VENDORS or not all(columns):
            raise TableError("%s:%d: a row is a vendor (%s), a test, its key and a commit, a tab between" % (
                PASSED, number, ", ".join(VENDORS)))
        rows[columns[0], columns[1]] = (columns[2], columns[3])
    return rows


def passed_on(passed, keys, tests):
    """The vendors on which every one of `tests` passed as it stands (`keys`: {a test: the key of its text}); [] for no test."""
    return [v for v in VENDORS if tests and all(passed.get((v, t), ("",))[0] == keys[t] for t in tests)]


def function_residency(f, answers, stays, process_state=False, on=(), array_host=""):
    """(the class of RESIDENCY of the function plan `f`, why). `stays`: a verify test states no copy of it; `on`: the vendors on which those
    tests passed; `process_state`: the word of its schema row; `answers`: its visible outputs; `array_host`: what the schema row of a required
    array of it states of the host (`stated_host`)."""
    if stays:
        return RESIDENT if on else WRITTEN, ""
    if not f["arrays"] and not any(not no_axis(o) and is_array(o) for o in answers):
        return INAPPLICABLE, "it takes no array and answers none"
    if "gpu" not in f["devices"]:
        return HOST_STATED, "it runs on the CPU alone (its schema's devices)"
    if process_state:
        return HOST_STATED, "it reads or writes a file or the process (its schema's process_state)"
    if any(is_text(a) and not a.get("optional") for a in f["arrays"]):
        return HOST_STATED, "it reads a text, which the host holds (its schema's dtypes)"
    if answers and all(map(is_text, answers)):
        return HOST_STATED, "it answers a text, which the host holds (its schema's dtypes)"
    said = stated_host(f["doc"]) or array_host
    return (HOST_STATED, said) if said else (MISSING, "")


def class_residency(e, stays, on=()):
    """The same of a class (its plan `e`): one whose methods take no array and answer none declares what another operation runs."""
    if stays:
        return RESIDENT if on else WRITTEN, ""
    methods = shown_methods(e)
    if not any(m["inputs"] or m["arrays"] or (m["output_form"] != "scalar" and any(s != "text" for s in method_sorts(m)))
               for m in methods):
        return INAPPLICABLE, "its methods take no array and answer none"
    if "gpu" not in e["devices"]:
        return HOST_STATED, "it runs on the CPU alone (its schema's devices)"
    said = stated_host(e["doc"])
    return (HOST_STATED, said) if said else (MISSING, "")


def object_residency(own, parts):
    """The class of an object that one call makes (integrate.BDF, stats.Normal). `own`: what its own doc and its maker's tests say of it
    (`function_residency`); `parts`: [(a method's name, what `function_residency` says of the function it is)], its maker's first under the
    name "". Where its own words decide nothing, the first of its functions that states its work on the host says it for the object."""
    if own[0] != MISSING:
        return own
    return next(((HOST_STATED, "%s: %s" % (name, why) if name else why) for name, (word, why) in parts if word == HOST_STATED), own)


def layers_within(calls):
    """The classes that a model of a verify test holds, by name: a layer (Conv2d, BatchNorm2d) runs inside the model that is made with it
    ({"@make": <class>} in the "layers" of a Sequential), whose row of the session's report is the model's. `calls`: [(a node's path, its
    arguments as the text that the test gives)]. What the report states of the model's calls it states of them."""
    held = set()
    for path, arguments in calls:
        if path == "Sequential":
            held |= set(re.findall(r'"@make": "(\w+)"', arguments))
    return sorted(held)


ZERO_COPY, COUNTED, HOST, NO_ARRAY, UNCOUNTED = "zero_copy", "counted", "host", "no_array", "uncounted"
#: WHAT CROSSES between host and device in one call on tensors that lie on the GPU, one word an operation (`transfers_of`): an operation
#: that makes a copy is never said to be resident, and one that makes none is not put with those that count theirs
TRANSFERS = {
    ZERO_COPY: "no copy: every verify test that counts its copies states none",
    COUNTED: "copies, and how many: a verify test states them",
    HOST: "a host operation, or one whose arrays the host reads: its schema or its doc says it, and no verify test counts a copy",
    NO_ARRAY: "no array crosses: it takes none and answers none",
    UNCOUNTED: "not known: no verify test counts its copies, and nothing states one",
}


def transfers_of(residency, rows, given=()):
    """What an agent reads of an operation's copies, as the entry's "transfers": {"word": one of TRANSFERS}; with copies also "to_device" and
    "from_device", the most that one call of a test makes, "test", which states them, and "some_calls_make_none", whether another call (without
    an optional argument, or given numbers) is stated to make none. `residency`: its class of RESIDENCY; `rows`: [(uploads, downloads, the
    test)], what the tests state of its calls; `given`: [(an argument that the host reads, uploads, downloads, the test)], the copies that giving
    that argument as a tensor makes and the call without it does not: they stand under "arguments", and change no word."""
    crossed = [row for row in rows if row[0] or row[1]]
    word = (COUNTED if crossed else ZERO_COPY if rows else NO_ARRAY if residency == INAPPLICABLE else HOST if residency == HOST_STATED
            else UNCOUNTED)
    out = {"word": word}
    if crossed:
        up, down, test = max(crossed, key=lambda row: (row[0] + row[1], row[1], row[2]))
        out.update(to_device=up, from_device=down, test=test, some_calls_make_none=len(crossed) < len(rows))
    held = {}
    for argument, up, down, test in given:
        held.setdefault(argument, {"argument": argument, "to_device": up, "from_device": down, "test": test})
    if held:
        out["arguments"] = [held[name] for name in sorted(held)]
    return out


# ---- a saved Program

def class_capturable(e):
    """Whether a Program can hold a call of the class: a Session makes any of them (autograd/member_node.mojo), so it is one that has a
    method which answers numbers; the Session itself, whose calls a Program is made of, is none."""
    return (any(s != "text" for m in shown_methods(e) for s in method_sorts(m))
            and not any(m.get("calls_functions") for m in e["methods"]))


#: the two words a function's schema row declares to the planner (tools/ops/gen_function_schema.py `check_declared`)
FUNCTION_WORDS = ("repeatable", "elementwise")


def function_declares(f):
    """Which of FUNCTION_WORDS the row of the function `f` (its manifest entry, or its plan) declares."""
    return tuple(word for word in FUNCTION_WORDS if f.get(word) is True)


DECLARED = "autograd.op_declared"
#: the mark of an argument that is an object's state, and the check's one name for the calls that carry it (every method of a class)
STATE_MARK = "@state"


@functools.lru_cache(maxsize=None)
def node_declares(name="", takes_state=False):
    """Whether the planner is told what a call of `name` does to its operands' storage: src/autograd/op_declared.mojo
    `op_function_lifetime` of the words of such a call (autograd/function_node_words.mojo `fn_words_of`: [format 1, key low,
    key high, the path's byte count, its bytes, the arguments' byte count, the bytes of their JSON object]; the key is
    not read). `takes_state`: the call is a method of a class, which takes the object's state (STATE_MARK): such a call may write
    that state, and is not declared. A function's call and a class's constructor carry no mark. (A function that has to write an
    array of its caller's is no node at all: plan.py `in_session`.)"""
    path = name.encode()
    arguments = b'{"%s": {"@input": 0}}' % STATE_MARK.encode() if takes_state else b"{}"
    words = [1, 0, 0, len(path), *path, len(arguments), *arguments]
    lifetime = rule_readers.constant(DECLARED, "op_function_lifetime")(words, 0, len(words))
    return lifetime != rule_readers.constant(DECLARED, "OPL_UNDECLARED")
