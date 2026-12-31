# SPDX-License-Identifier: Apache-2.0
"""THREE FACTS OF AN OPERATION THAT NO ONE SOURCE STATES IN ONE WORD, each read here for tools/ops/gen_catalog.py (the facets
optimizer_declared, program_capturable and gradient_owed; the entry's `gradient_reason`), which tools/ops/capability_coverage.py
counts:

  gradient_reason      why an operation without a gradient has none: a word of REASONS, or OWED. From the row of the table
                       src/core/schema/gradient_reasons.tsv that names it, else from the kinds of what it answers and takes, as the
                       schema states them (`reason_of_function`, `reason_of_class`), else OWED: nothing says why, so it is work
  program_capturable   whether a saved Program can hold a call of it (`class_capturable`; of a function: plan.py `in_session`)
  optimizer_declared   whether the planner of a Program is told anything of such a call (`node_declares`:
                       src/autograd/op_declared.mojo, run as Python by tools/ops/rule_readers.py)

A FACT NEVER OUTVOTES THE TABLE: a row is somebody's reading of that operation, and it may say `owed` where the facts would excuse it.
"""
import fnmatch
import functools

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
}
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


# ---- a saved Program

def class_capturable(e):
    """Whether a Program can hold a call of the class: a Session makes any of them (autograd/member_node.mojo), so it is one that has a
    method which answers numbers; the Session itself, whose calls a Program is made of, is none."""
    return (any(s != "text" for m in shown_methods(e) for s in method_sorts(m))
            and not any(m.get("calls_functions") for m in e["methods"]))


DECLARED = "autograd.op_declared"
NODES = "autograd.function_node_words"


def of_mojo(module, name):
    rule_readers.brought(module, name)
    if rule_readers.SPACES[module].get(name) is None:
        raise rule_readers.Unread("%s has no %s that this reads" % (module, name))
    return rule_readers.SPACES[module][name]


@functools.lru_cache(maxsize=None)
def node_code():
    """The operation code of a public function, or of a method of a class, in a Program."""
    return of_mojo(NODES, "OPS_FUNCTION")


@functools.lru_cache(maxsize=None)
def node_declares():
    """Whether the planner is told anything of a node that calls a public function or a method: a property (`op_declares`), or how
    long it needs its operands' storage (`op_lifetime`). EVERY SUCH CALL HAS THE ONE CODE, so the answer is one for all of them, until
    op_declared.mojo answers by the function's name: this is the place that then takes the name."""
    code = node_code()
    return (of_mojo(DECLARED, "op_declares")(code) != 0
            or of_mojo(DECLARED, "op_lifetime")(code, 1, 0, 0) != of_mojo(DECLARED, "OPL_UNDECLARED"))
